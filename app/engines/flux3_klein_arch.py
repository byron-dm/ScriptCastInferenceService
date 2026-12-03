import logging
import math
import time
from typing import Any, List

from einops import rearrange
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from torch.nn import functional

logger = logging.getLogger(__name__)


def _flush_vram() -> None:
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def rope_1d(pos: torch.Tensor, dim: int, theta: float) -> torch.Tensor:
    assert dim % 2 == 0
    scale = torch.linspace(
        0, (dim - 2) / dim, steps=dim // 2, dtype=torch.float64, device=pos.device
    )
    omega = 1.0 / (theta**scale)
    out = torch.einsum("...n,d->...nd", pos.to(dtype=torch.float32), omega)
    out = torch.stack(
        [torch.cos(out), -torch.sin(out), torch.sin(out), torch.cos(out)],
        dim=-1,
    )
    return rearrange(out, "b n d (i j) -> b n 1 d i j", i=2, j=2).float()


def apply_rope_1(x: torch.Tensor, freqs_cis: torch.Tensor) -> torch.Tensor:
    x_ = x.to(dtype=freqs_cis.dtype).reshape(*x.shape[:-1], -1, 1, 2)
    if x_.shape[2] != 1 and freqs_cis.shape[2] != 1 and x_.shape[2] != freqs_cis.shape[2]:
        freqs_cis = freqs_cis[:, :, : x_.shape[2]]
    x_out = freqs_cis[..., 0] * x_[..., 0] + freqs_cis[..., 1] * x_[..., 1]
    return x_out.reshape(*x.shape).type_as(x)


class EmbedND(nn.Module):
    def __init__(self, dim: int, theta: float, axes_dim: tuple[int, ...]) -> None:
        super().__init__()
        self.dim = dim
        self.theta = theta
        self.axes_dim = axes_dim

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return torch.cat(
            [rope_1d(ids[..., i], self.axes_dim[i], self.theta) for i in range(ids.shape[-1])],
            dim=-3,
        )


def timestep_embedding(
    t: torch.Tensor,
    dim: int,
    max_period: float = 10000.0,
    time_factor: float = 1000.0,
) -> torch.Tensor:
    t = time_factor * t
    half = dim // 2
    freqs = torch.exp(
        -math.log(max_period)
        * torch.arange(start=0, end=half, dtype=torch.float32, device=t.device)
        / half
    )
    args = t[:, None].float() * freqs[None]
    embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
    if torch.is_floating_point(t):
        embedding = embedding.to(t)
    return embedding


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_float = x.float()
        rrms = torch.rsqrt(x_float.pow(2).mean(-1, keepdim=True) + self.eps)
        return (x_float * rrms).to(x.dtype) * self.scale


class QKNorm(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.query_norm = RMSNorm(dim, eps=1e-6)
        self.key_norm = RMSNorm(dim, eps=1e-6)

    def forward(
        self, q: torch.Tensor, k: torch.Tensor, pe: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return apply_rope_1(self.query_norm(q), pe), apply_rope_1(self.key_norm(k), pe)


class MLPEmbedder(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, bias: bool = False) -> None:
        super().__init__()
        self.in_layer = nn.Linear(in_dim, hidden_dim, bias=bias)
        self.silu = nn.SiLU()
        self.out_layer = nn.Linear(hidden_dim, hidden_dim, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out_layer(self.silu(self.in_layer(x)))


class Modulation(nn.Module):
    def __init__(self, dim: int, double: bool = False, bias: bool = False) -> None:
        super().__init__()
        self.is_double = double
        self.multiplier = 6 if double else 3
        self.lin = nn.Linear(dim, self.multiplier * dim, bias=bias)

    def forward(
        self, vec: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if vec.ndim == 2:
            vec = vec[:, None, :]
        shift, scale, gate = self.lin(functional.silu(vec)).chunk(3, dim=-1)
        return shift, scale, gate


class LastLayer(nn.Module):
    def __init__(
        self, hidden_size: int, patch_size: int, out_channels: int, bias: bool = False
    ) -> None:
        super().__init__()
        self.norm_final = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(
            hidden_size, patch_size * patch_size * out_channels, bias=bias
        )
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 2 * hidden_size, bias=bias),
        )

    def forward(self, x: torch.Tensor, vec: torch.Tensor) -> torch.Tensor:
        if vec.ndim == 2:
            vec = vec[:, None, :]
        shift, scale = self.adaLN_modulation(vec).chunk(2, dim=-1)
        x = torch.addcmul(shift, self.norm_final(x), 1.0 + scale)
        return self.linear(x)


class Flux3Block(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        mlp_ratio: float = 3.0,
        fused_qkv: bool = True,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.fused_qkv = fused_qkv
        mlp_hidden_dim = int(hidden_size * mlp_ratio)

        if fused_qkv:
            self.qkv = nn.Linear(hidden_size, 3 * hidden_size, bias=False)
        else:
            self.q_proj = nn.Linear(hidden_size, hidden_size, bias=False)
            self.k_proj = nn.Linear(hidden_size, hidden_size, bias=False)
            self.v_proj = nn.Linear(hidden_size, hidden_size, bias=False)

        self.mlp_in = nn.Linear(hidden_size, 2 * mlp_hidden_dim, bias=False)
        self.attn_out = nn.Linear(hidden_size, hidden_size, bias=False)
        self.mlp_out = nn.Linear(mlp_hidden_dim, hidden_size, bias=False)
        self.norm = QKNorm(hidden_size // num_heads)
        self.pre_norm = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)

    def forward(
            self,
            x: torch.Tensor,
            spans: list[tuple[int, int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]],
            pe: torch.Tensor,
    ) -> torch.Tensor:
        b, n, _ = x.shape
        shift0, scale0, _ = spans[0][2]
        x_mod = torch.addcmul(shift0, self.pre_norm(x), 1.0 + scale0)
        for start, end, (shift, scale, _) in spans[1:]:
            x_mod[:, start:end] = torch.addcmul(
                shift, self.pre_norm(x[:, start:end]), 1.0 + scale
            )

        if self.fused_qkv:
            q, k, v = self.qkv(x_mod).chunk(3, dim=-1)
        else:
            q, k, v = self.q_proj(x_mod), self.k_proj(x_mod), self.v_proj(x_mod)

        mlp = self.mlp_in(x_mod)
        del x_mod

        q, k = self.norm(
            q.view(b, n, self.num_heads, -1),
            k.view(b, n, self.num_heads, -1),
            pe,
        )
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.view(b, n, self.num_heads, -1).transpose(1, 2)

        attn = functional.scaled_dot_product_attention(q, k, v)
        attn = attn.transpose(1, 2).reshape(b, n, -1)
        out = self.attn_out(attn)

        # FIX: la activacion SiLU va sobre la PRIMERA mitad (antes estaba sobre la segunda)
        mlp_gate, mlp_val = mlp.chunk(2, dim=-1)
        out = out + self.mlp_out(functional.silu(mlp_gate) * mlp_val)
        del mlp

        for start, end, (_, _, gate) in spans:
            x[:, start:end].addcmul_(out[:, start:end], gate)
        return x


class Flux3KleinTransformer(nn.Module):
    def __init__(
        self,
        hidden_size: int = 3072,
        num_heads: int = 24,
        depth: int = 5,
        depth_single_blocks: int = 28,
        fused_qkv: bool = True,
        flow_map: bool = False,
    ) -> None:
        super().__init__()
        self.in_channels = 128
        self.image_rope_scale = 0.5
        self.flow_map = flow_map
        content_modes = ("image", "image_cond")

        self.pe_embedder = EmbedND(
            dim=hidden_size // num_heads,
            theta=10000.0,
            axes_dim=(32, 32, 32, 32),
        )
        self.emb_in = nn.ModuleDict(
            {
                m: nn.Linear(self.in_channels, hidden_size, bias=False)
                for m in content_modes
            }
        )
        self.txt_in = nn.Linear(20480, hidden_size, bias=False)
        self.time_in = MLPEmbedder(256, hidden_size, bias=False)
        if flow_map:
            self.ref_time_in = MLPEmbedder(256, hidden_size, bias=False)

        self.early_stream_modulations = nn.ModuleDict(
            {m: Modulation(hidden_size, double=False, bias=False) for m in content_modes + ("txt",)}
        )
        self.single_stream_modulations = nn.ModuleDict(
            {m: Modulation(hidden_size, double=False, bias=False) for m in content_modes + ("txt",)}
        )

        self.content_mode_blocks = nn.ModuleDict(
            {
                m: nn.ModuleList(
                    [
                        Flux3Block(hidden_size, num_heads, 3.0, fused_qkv=fused_qkv)
                        for _ in range(depth)
                    ]
                )
                for m in content_modes
            }
        )
        self.txt_mode_blocks = nn.ModuleList(
            [
                Flux3Block(hidden_size, num_heads, 3.0, fused_qkv=fused_qkv)
                for _ in range(depth)
            ]
        )
        self.single_blocks = nn.ModuleList(
            [
                Flux3Block(hidden_size, num_heads, 3.0, fused_qkv=fused_qkv)
                for _ in range(depth_single_blocks)
            ]
        )
        self.final_layer = nn.ModuleDict(
            {"image": LastLayer(hidden_size, 1, self.in_channels, bias=False)}
        )

    def move_small_heads_to(self, device: str) -> None:
        self.emb_in.to(device)
        self.txt_in.to(device)
        self.time_in.to(device)
        if hasattr(self, "ref_time_in"):
            self.ref_time_in.to(device)
        self.early_stream_modulations.to(device)
        self.single_stream_modulations.to(device)
        self.final_layer.to(device)

    def image_ids(
        self, h: int, w: int, index: float, device: torch.device
    ) -> torch.Tensor:
        ids = torch.zeros(h, w, 4, device=device, dtype=torch.float32)
        ids[..., 1] = (
            torch.arange(h, device=device, dtype=torch.float32)[:, None]
            * self.image_rope_scale
        )
        ids[..., 2] = (
            torch.arange(w, device=device, dtype=torch.float32)[None, :]
            * self.image_rope_scale
        )
        ids[..., 3] = float(index)
        return ids.flatten(0, 1)

    def ref_ids(
        self, ref_shapes: list[tuple[int, int]], device: torch.device
    ) -> torch.Tensor:
        return torch.cat(
            [
                self.image_ids(h, w, -1 - i, device)
                for i, (h, w) in enumerate(ref_shapes)
            ],
            dim=0,
        )

    @staticmethod
    def text_ids(length: int, device: torch.device) -> torch.Tensor:
        ids = torch.zeros(length, 4, device=device, dtype=torch.float32)
        ids[:, 3] = torch.arange(length, device=device, dtype=torch.float32)
        return ids

    def rope(self, ids: torch.Tensor) -> torch.Tensor:
        return self.pe_embedder(ids.unsqueeze(0))

    def preprocess_conds(
        self,
        context: torch.Tensor,
        ref_latents: list[torch.Tensor] | None = None,
        vec_target: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        device = context.device
        stream_blocks = device.type == "cuda"

        vec = self.time_in(timestep_embedding(context.new_zeros(1), 256))
        if vec_target is not None:
            vec = vec + vec_target

        txt = self.txt_in(context)
        streams: list[tuple[torch.Tensor | None, str, torch.Tensor, nn.ModuleList]] = [
            (txt, "txt", self.text_ids(txt.shape[1], device), self.txt_mode_blocks)
        ]

        refs: torch.Tensor | None = None
        if ref_latents:
            refs = self.emb_in["image_cond"](
                torch.cat(
                    [ref.flatten(2).transpose(1, 2) for ref in ref_latents],
                    dim=1,
                )
            )
            ref_shapes = [(ref.shape[-2], ref.shape[-1]) for ref in ref_latents]
            ref_blocks = self.content_mode_blocks["image_cond"]
            assert isinstance(ref_blocks, nn.ModuleList)
            streams.append(
                (refs, "image_cond", self.ref_ids(ref_shapes, device), ref_blocks)
            )

        for tokens, mode, ids, blocks in streams:
            if tokens is None:
                continue
            mod = self.early_stream_modulations[mode](vec)
            pe = self.rope(ids)
            for block in blocks:
                assert isinstance(block, Flux3Block)
                if stream_blocks:
                    block.to(device)
                try:
                    tokens = block(tokens, [(0, tokens.shape[1], mod)], pe)
                finally:
                    if stream_blocks:
                        block.to("cpu")
            if mode == "txt":
                txt = tokens
            else:
                refs = tokens

        return txt, refs

    def forward(
            self,
            x: torch.Tensor,
            timestep: torch.Tensor,
            context: torch.Tensor,
            ref_latents: list[torch.Tensor] | None = None,
            next_timestep: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b, _, h, w = x.shape
        dtype, device = x.dtype, x.device
        stream_blocks = device.type == "cuda"

        # FIX: el embedding del timestep se calcula en fp32 y solo después se castea
        vec_target: torch.Tensor | None = None
        if self.flow_map and hasattr(self, "ref_time_in") and next_timestep is not None:
            target = next_timestep.reshape(1).to(device=device, dtype=torch.float32)
            vec_target = self.ref_time_in(timestep_embedding(target, 256).to(dtype))

        txt_states, ref_states = self.preprocess_conds(
            context=context,
            ref_latents=ref_latents,
            vec_target=vec_target,
        )
        ref_shapes = (
            [(ref.shape[-2], ref.shape[-1]) for ref in ref_latents]
            if ref_latents
            else None
        )

        t_all = torch.cat(
            [
                timestep.to(device=device, dtype=torch.float32).reshape(-1),
                torch.zeros(1, device=device, dtype=torch.float32),
            ]
        )
        vec = self.time_in(timestep_embedding(t_all, 256).to(dtype))
        if vec_target is not None:
            vec = vec + vec_target
        vec_img, vec_zero = vec[:-1], vec[-1:]
        early = self.early_stream_modulations["image"](vec_img)

        img = self.emb_in["image"](x.flatten(2).transpose(1, 2))
        parts: list[tuple[torch.Tensor, str, torch.Tensor]] = [
            (img, "image", self.image_ids(h, w, 0, device))
        ]
        if ref_states is not None and ref_shapes is not None:
            parts.append((ref_states, "image_cond", self.ref_ids(ref_shapes, device)))
        parts.append((txt_states, "txt", self.text_ids(txt_states.shape[1], device)))

        pe = self.rope(torch.cat([ids for _, _, ids in parts], dim=0))
        spans: list[tuple[int, int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]] = []
        start = 0
        for tokens, mode, _ in parts:
            mod = self.single_stream_modulations[mode](
                vec_img if mode == "image" else vec_zero
            )
            spans.append((start, start + tokens.shape[1], mod))
            start += tokens.shape[1]

        img_blocks = self.content_mode_blocks["image"]
        assert isinstance(img_blocks, nn.ModuleList)
        for block in img_blocks:
            assert isinstance(block, Flux3Block)
            if stream_blocks:
                block.to(device)
            try:
                img = block(img, [(0, h * w, early)], pe[:, : h * w])
            finally:
                if stream_blocks:
                    block.to("cpu")

        seq = torch.cat([img] + [tokens for tokens, _, _ in parts[1:]], dim=1)
        del img, parts

        for block in self.single_blocks:
            assert isinstance(block, Flux3Block)
            if stream_blocks:
                block.to(device)
            try:
                seq = block(seq, spans, pe)
            finally:
                if stream_blocks:
                    block.to("cpu")

        out = self.final_layer["image"](seq[:, : h * w], vec_img)
        return out.transpose(1, 2).reshape(b, self.in_channels, h, w)


def encode_qwen3vl_prompt(
    text_encoder: Any,
    tokenizer: Any,
    prompt: str,
    device: str,
    dtype: torch.dtype,
) -> torch.Tensor:
    pad_token_id = 151643
    formatted = f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
    token_ids = tokenizer.encode(formatted, add_special_tokens=False)
    real_len = len(token_ids)
    pad_len = (-real_len) % 80
    if pad_len > 0:
        token_ids = token_ids + [pad_token_id] * pad_len

    input_ids = torch.tensor([token_ids], dtype=torch.long, device=device)
    attention_mask = torch.tensor(
        [[1] * real_len + [0] * pad_len], dtype=torch.long, device=device
    )
    position_ids = (attention_mask.cumsum(-1) - 1).masked_fill(attention_mask == 0, 1)

    with torch.inference_mode():
        outputs = text_encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            output_hidden_states=True,
            return_dict=True,
        )

    hidden_states = outputs.hidden_states
    selected_layers = (4, 8, 12, 16, 20, 24, 28, 32)
    selected = [hidden_states[idx].to(dtype=dtype) for idx in selected_layers]
    return torch.cat(selected, dim=-1)


def get_flux3_schedule(num_steps: int, shift: float = 1.15) -> list[float]:
    timesteps = torch.linspace(1.0, 0.0, num_steps + 1)
    exp_mu = math.exp(shift)
    shifted = torch.where(
        timesteps >= 1.0,
        torch.ones_like(timesteps),
        torch.where(
            timesteps <= 0.0,
            torch.zeros_like(timesteps),
            exp_mu / (exp_mu + (1.0 / timesteps.clamp(min=1e-6) - 1.0)),
        ),
    )
    return shifted.tolist()


def _vae_bn_stats(vae: Any, device: str) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Media y desviación del BatchNorm del VAE Flux 2 (None si el VAE no lo tiene)."""
    bn = getattr(vae, "bn", None)
    if bn is None:
        return None
    mean = bn.running_mean.view(1, -1, 1, 1).to(device=device, dtype=torch.float32)
    var = bn.running_var.view(1, -1, 1, 1).to(device=device, dtype=torch.float32)
    return mean, torch.sqrt(var + getattr(bn, "eps", 1e-4))


def encode_reference_latent(
    vae: Any,
    image: Image.Image,
    width: int,
    height: int,
    device: str,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Codifica una imagen de referencia al espacio latente normalizado del transformer."""
    resized = image.resize((width, height), Image.Resampling.LANCZOS)
    arr = (
        torch.from_numpy(np.array(resized, dtype="float32"))
        .permute(2, 0, 1)
        .unsqueeze(0)
        .to(device=device, dtype=torch.float32)
        / 127.5
        - 1.0
    )
    lat = vae.encode(arr)
    if hasattr(lat, "latent_dist"):
        lat = lat.latent_dist.mode()
    if lat.shape[1] == 32:
        lat = rearrange(lat, "b c (h ph) (w pw) -> b (c ph pw) h w", ph=2, pw=2)
    stats = _vae_bn_stats(vae, device)
    if stats is not None:
        mean, std = stats
        lat = (lat.float() - mean) / std
    return lat.to(dtype=dtype)


def decode_latents_to_image(vae: Any, latents: torch.Tensor, device: str) -> Image.Image:
    """Desnormaliza los latents del transformer y los decodifica a una imagen PIL."""
    z = latents.float()
    stats = _vae_bn_stats(vae, device)
    if stats is not None:
        mean, std = stats
        z = z * std + mean
    if z.shape[1] == 128 and hasattr(vae, "post_quant_conv"):
        z = rearrange(z, "b (c ph pw) h w -> b c (h ph) (w pw)", ph=2, pw=2)
    decoded = vae.decode(z)
    if hasattr(decoded, "sample"):
        decoded = decoded.sample
    decoded = ((decoded.clamp(-1.0, 1.0) + 1.0) * 127.5).round().to(torch.uint8)
    return Image.fromarray(decoded[0].permute(1, 2, 0).cpu().numpy())


def _predict_velocity(
    transformer: Flux3KleinTransformer,
    latents: torch.Tensor,
    t_curr: float,
    t_next: float,
    context: torch.Tensor,
    ref_latents: list[torch.Tensor] | None,
    dtype: torch.dtype,
    device: str,
) -> torch.Tensor:
    """Una evaluación del transformer; el timestep va en fp32."""
    return transformer(
        x=latents.to(dtype),
        timestep=torch.full((1,), t_curr, device=device, dtype=torch.float32),
        context=context,
        ref_latents=ref_latents,
        next_timestep=torch.full((1,), t_next, device=device, dtype=torch.float32),
    ).float()


def sample_flux3_klein(
    transformer: Flux3KleinTransformer,
    text_encoder: Any,
    tokenizer: Any,
    vae: Any,
    prompt: str,
    width: int,
    height: int,
    steps: int,
    cfg_scale: float,
    ref_images: List[Image.Image],
    seed: int,
    device: str,
) -> Image.Image:
    dtype = torch.bfloat16 if device == "cuda" else torch.float32

    # 1) Texto
    t0 = time.perf_counter()
    logger.info("FLUX 3 Klein [1/4]: encoding prompt...")
    text_encoder.to(device)
    try:
        context = encode_qwen3vl_prompt(text_encoder, tokenizer, prompt, device, dtype)
        neg_context = (
            encode_qwen3vl_prompt(text_encoder, tokenizer, "", device, dtype)
            if cfg_scale > 1.0
            else None
        )
    finally:
        text_encoder.to("cpu")
        _flush_vram()
    logger.info("FLUX 3 Klein [1/4]: prompt encoded in %.2fs", time.perf_counter() - t0)

    # Los latents viven en fp32; solo se castean al entrar al transformer
    generator = torch.Generator(device=device).manual_seed(seed)
    latents = torch.randn(
        (1, 128, height // 16, width // 16),
        generator=generator,
        device=device,
        dtype=torch.float32,
    )

    # 2) Imágenes de referencia
    ref_latents: list[torch.Tensor] | None = None
    if ref_images:
        logger.info("FLUX 3 Klein [2/4]: encoding %d reference images...", len(ref_images))
        vae.to(device=device, dtype=torch.float32)
        try:
            ref_latents = [
                encode_reference_latent(vae, img, width, height, device, dtype)
                for img in ref_images
            ]
        finally:
            vae.to("cpu")
            _flush_vram()

    # 3) Denoising (Euler)
    sigmas = get_flux3_schedule(steps)
    logger.info("FLUX 3 Klein [3/4]: running %d denoising steps...", steps)
    transformer.move_small_heads_to(device)
    t_loop = time.perf_counter()
    try:
        for i in range(steps):
            t_curr, t_next = sigmas[i], sigmas[i + 1]
            pred = _predict_velocity(
                transformer, latents, t_curr, t_next, context, ref_latents, dtype, device
            )
            if neg_context is not None:
                uncond = _predict_velocity(
                    transformer, latents, t_curr, t_next, neg_context, ref_latents, dtype, device
                )
                pred = uncond + cfg_scale * (pred - uncond)
            latents = latents + (t_next - t_curr) * pred
            logger.info("FLUX 3 Klein step %d/%d", i + 1, steps)
        if str(device).startswith("cuda"):
            torch.cuda.synchronize()
    finally:
        transformer.to("cpu")
        _flush_vram()
    logger.info("FLUX 3 Klein [3/4]: denoising finished in %.2fs", time.perf_counter() - t_loop)

    # 4) Decodificación
    logger.info("FLUX 3 Klein [4/4]: decoding latent with VAE...")
    vae.to(device=device, dtype=torch.float32)
    try:
        image = decode_latents_to_image(vae, latents, device)
    finally:
        vae.to("cpu")
        _flush_vram()

    return image