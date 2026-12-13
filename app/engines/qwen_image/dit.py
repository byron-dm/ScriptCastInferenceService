import logging
from pathlib import Path
import time
from typing import Any

from PIL import Image
import torch
import torch.nn as nn
from torch.nn import functional

from app.engines.qwen_image.text_encoder import Qwen3VLTextEncoder, Qwen3VLVisionEncoder
from app.engines.qwen_image.vae import QwenImageVAE
from app.utils.gguf_quant import (
    GGUFLinear,
    dequantize_gguf_tensor,
    read_gguf_tensors,
)
from app.utils.torch_utils import RMSNorm, flush_vram, timestep_embedding

logger = logging.getLogger(__name__)


class _ZeroCenteredRMSNorm(nn.Module):
    """Zero-centered RMSNorm matching QwenImage21 ZeroCenteredRMSNorm (stored weight is scale - 1)."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_fp32 = x.float()
        w = self.weight.float() + 1.0
        norm = torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_fp32 * norm * w).to(dtype=x.dtype)


def _rope_1d_complex(pos: torch.Tensor, dim: int, theta: float = 10000.0) -> tuple[torch.Tensor, torch.Tensor]:
    half = dim // 2
    scale = torch.linspace(0, (dim - 2) / dim, steps=half, dtype=torch.float64, device=pos.device)
    omega = (1.0 / (theta ** scale)).float()
    angles = torch.outer(pos.float(), omega)
    return angles.cos(), angles.sin()


def _apply_multimodal_rope(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    x_pairs = x.float().reshape(*x.shape[:-1], -1, 2)
    x_re, x_im = x_pairs[..., 0], x_pairs[..., 1]
    out_re = x_re * cos - x_im * sin
    out_im = x_re * sin + x_im * cos
    return torch.stack([out_re, out_im], dim=-1).reshape_as(x).to(dtype=x.dtype)


class _TextProjection(nn.Module):
    """Matches QwenImage21 TextProjection: ZeroCenteredRMSNorm -> Linear -> GELU(tanh) -> Linear."""

    def __init__(self, in_dim: int = 4096, hidden_size: int = 4096, eps: float = 1e-6) -> None:
        super().__init__()
        self.text_norm = _ZeroCenteredRMSNorm(in_dim, eps=eps)
        self.in_layer = nn.Linear(in_dim, hidden_size, bias=False)
        self.out_layer = nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out_layer(functional.gelu(self.in_layer(self.text_norm(x)), approximate="tanh"))


class _TimestepProjEmbeddings(nn.Module):
    def __init__(self, embedding_dim: int = 4096) -> None:
        super().__init__()
        self.linear_1 = GGUFLinear(256, embedding_dim, has_bias=False)
        self.linear_2 = GGUFLinear(embedding_dim, embedding_dim, has_bias=False)

    def forward(self, timestep: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        emb = timestep_embedding(timestep.float(), 256).to(dtype=dtype)
        return self.linear_2(functional.silu(self.linear_1(emb)))


class _PrefixKVCache:
    """Host-RAM cache storing step-independent prefix K/V tensors across denoising steps."""

    def __init__(self, num_blocks: int) -> None:
        self._slots: dict[tuple[Any, ...], list[tuple[torch.Tensor, torch.Tensor] | None]] = {}
        self._num_blocks = num_blocks
        self._active_key: tuple[Any, ...] | None = None
        self._is_hit: bool = False

    def select(self, key: tuple[Any, ...]) -> bool:
        self._active_key = key
        entries = self._slots.get(key)
        if entries is None:
            empty_entries: list[tuple[torch.Tensor, torch.Tensor] | None] = [None] * self._num_blocks
            self._slots[key] = empty_entries
            self._is_hit = False
        else:
            self._is_hit = all(item is not None for item in entries)
        return self._is_hit

    @property
    def is_hit(self) -> bool:
        return self._is_hit

    def put(self, block_idx: int, k_prefix: torch.Tensor, v_prefix: torch.Tensor) -> None:
        assert self._active_key is not None
        self._slots[self._active_key][block_idx] = (
            k_prefix.detach().to("cpu"),
            v_prefix.detach().to("cpu"),
        )

    def get(
        self, block_idx: int, device: torch.device, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert self._active_key is not None
        entry = self._slots[self._active_key][block_idx]
        assert entry is not None
        k_cpu, v_cpu = entry
        return k_cpu.to(device=device, dtype=dtype), v_cpu.to(device=device, dtype=dtype)

    def clear(self) -> None:
        self._slots.clear()
        self._active_key = None
        self._is_hit = False


class _QwenImage21TransformerBlock(nn.Module):
    """Sequential multimodal DiT block matching QwenImage21TransformerBlock in ComfyUI."""

    def __init__(self, dim: int = 4096, num_heads: int = 32, head_dim: int = 128) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim

        self.img_norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.attn_q = GGUFLinear(dim, dim, has_bias=False)
        self.attn_k = GGUFLinear(dim, dim, has_bias=False)
        self.attn_v = GGUFLinear(dim, dim, has_bias=False)
        self.norm_q = RMSNorm(head_dim, eps=1e-6, param_name="weight")
        self.norm_k = RMSNorm(head_dim, eps=1e-6, param_name="weight")
        self.attn_out = GGUFLinear(dim, dim, has_bias=False)

        self.img_norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.img_mlp_gate_up = GGUFLinear(dim, dim * 6, has_bias=False)
        self.img_mlp_out = GGUFLinear(dim * 3, dim, has_bias=False)

    @staticmethod
    def _modulated_norm(
        norm: nn.LayerNorm,
        x: torch.Tensor,
        scale_pair: tuple[torch.Tensor, torch.Tensor],
        prefix_len: int,
    ) -> torch.Tensor:
        s_prefix, s_target = scale_pair
        out = norm(x)
        if prefix_len > 0:
            return torch.cat(
                [out[:, :prefix_len] * (1.0 + s_prefix), out[:, prefix_len:] * (1.0 + s_target)],
                dim=1,
            )
        return out * (1.0 + s_target)

    @staticmethod
    def _gated_residual(
        x: torch.Tensor,
        y: torch.Tensor,
        gate_pair: tuple[torch.Tensor, torch.Tensor],
        prefix_len: int,
    ) -> torch.Tensor:
        g_prefix, g_target = gate_pair
        x[:, prefix_len:].addcmul_(y[:, prefix_len:], g_target)
        if prefix_len > 0:
            x[:, :prefix_len].addcmul_(y[:, :prefix_len], g_prefix)
        return x

    @staticmethod
    def _block_causal_attention(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        segments: list[tuple[int, int, torch.Tensor | None]],
    ) -> torch.Tensor:
        outs: list[torch.Tensor] = []
        for start, end, mask in segments:
            q_seg = q[:, :, start:end, :]
            k_seg = k[:, :, :end, :]
            v_seg = v[:, :, :end, :]
            attn_seg = functional.scaled_dot_product_attention(q_seg, k_seg, v_seg, attn_mask=mask)
            outs.append(attn_seg)
        return torch.cat(outs, dim=2) if len(outs) > 1 else outs[0]

    def forward(
        self,
        x: torch.Tensor,
        mod: tuple[
            tuple[torch.Tensor, torch.Tensor],
            tuple[torch.Tensor, torch.Tensor],
            tuple[torch.Tensor, torch.Tensor],
            tuple[torch.Tensor, torch.Tensor],
        ],
        cos: torch.Tensor,
        sin: torch.Tensor,
        segments: list[tuple[int, int, torch.Tensor | None]],
        prefix_len: int,
        cached_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        store_prefix_kv: tuple[_PrefixKVCache, int] | None = None,
    ) -> torch.Tensor:
        scale1, gate1, scale2, gate2 = mod
        b, n, _ = x.shape

        h1 = self._modulated_norm(self.img_norm1, x, scale1, prefix_len)
        q = self.attn_q(h1).view(b, n, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.attn_k(h1).view(b, n, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.attn_v(h1).view(b, n, self.num_heads, self.head_dim).transpose(1, 2)

        q = _apply_multimodal_rope(self.norm_q(q), cos, sin)
        k = _apply_multimodal_rope(self.norm_k(k), cos, sin)

        if store_prefix_kv is not None and prefix_len > 0:
            kv_cache, block_idx = store_prefix_kv
            kv_cache.put(block_idx, k[:, :, :prefix_len, :], v[:, :, :prefix_len, :])

        if cached_kv is not None:
            prefix_k, prefix_v = cached_kv
            full_k = torch.cat([prefix_k, k], dim=2)
            full_v = torch.cat([prefix_v, v], dim=2)
            attn = functional.scaled_dot_product_attention(q, full_k, full_v)
            del full_k, full_v
        else:
            attn = self._block_causal_attention(q, k, v, segments)

        attn = attn.transpose(1, 2).reshape(b, n, 4096)
        x = self._gated_residual(x, self.attn_out(attn), gate1, prefix_len)

        h2 = self._modulated_norm(self.img_norm2, x, scale2, prefix_len)
        gate_part, up_part = self.img_mlp_gate_up(h2).chunk(2, dim=-1)
        mlp_out = self.img_mlp_out(functional.silu(gate_part) * up_part)
        x = self._gated_residual(x, mlp_out, gate2, prefix_len)

        return x


class QwenImage21Transformer(nn.Module):
    """Qwen Image 2.1 Turbo 32-block DiT matching ComfyUI QwenImage21Transformer2DModel."""

    NUM_BLOCKS = 32
    IN_CHANNELS = 64

    def __init__(self) -> None:
        super().__init__()
        self.img_in = nn.Linear(64, 4096, bias=False)
        self.txt_in = _TextProjection(4096, 4096, eps=1e-6)
        self.time_text_embed = _TimestepProjEmbeddings(4096)
        self.modulation = GGUFLinear(4096, 16384, has_bias=False)
        self.blocks = nn.ModuleList([_QwenImage21TransformerBlock() for _ in range(self.NUM_BLOCKS)])
        self.norm_out = nn.LayerNorm(4096, elementwise_affine=False, eps=1e-6)
        self.norm_out_linear = nn.Linear(4096, 4096, bias=False)
        self.proj_out = GGUFLinear(4096, 64, has_bias=False)
        self._prefix_cache: _PrefixKVCache | None = None

    def enable_prefix_cache(self, enabled: bool) -> None:
        """Enable or clear the step-level prefix K/V cache across denoising steps."""
        if self._prefix_cache is not None:
            self._prefix_cache.clear()
        self._prefix_cache = _PrefixKVCache(num_blocks=len(self.blocks)) if enabled else None

    @classmethod
    def from_gguf(
        cls, unet_path: Path, dtype: torch.dtype = torch.bfloat16
    ) -> "QwenImage21Transformer":
        model = cls()
        raw = read_gguf_tensors(unet_path)
        loaded_keys: set[str] = set()
        prefix = "model.diffusion_model"

        def _load_dense(param: torch.Tensor, name: str) -> None:
            loaded_keys.add(name)
            buf, shape, qtype = raw[name]
            with torch.no_grad():
                param.copy_(dequantize_gguf_tensor(buf, shape, qtype, dtype=dtype))

        def _load_quant(linear: GGUFLinear, name: str) -> None:
            loaded_keys.add(name)
            buf, _, qtype = raw[name]
            linear.set_quantized_weight(buf, qtype)

        _load_dense(model.img_in.weight, f"{prefix}.img_in.weight")
        _load_dense(model.txt_in.text_norm.weight, f"{prefix}.txt_in.text_norm.weight")
        _load_dense(model.txt_in.in_layer.weight, f"{prefix}.txt_in.in_layer.weight")
        _load_dense(model.txt_in.out_layer.weight, f"{prefix}.txt_in.out_layer.weight")

        _load_quant(
            model.time_text_embed.linear_1,
            f"{prefix}.time_text_embed.timestep_embedder.linear_1.weight",
        )
        _load_quant(
            model.time_text_embed.linear_2,
            f"{prefix}.time_text_embed.timestep_embedder.linear_2.weight",
        )
        _load_quant(model.modulation, f"{prefix}.modulation.1.weight")

        for i, blk in enumerate(model.blocks):
            assert isinstance(blk, _QwenImage21TransformerBlock)
            bp = f"{prefix}.transformer_blocks.{i}"
            _load_dense(getattr(blk.norm_q, "weight"), f"{bp}.attn.norm_q.weight")
            _load_dense(getattr(blk.norm_k, "weight"), f"{bp}.attn.norm_k.weight")
            _load_quant(blk.attn_q, f"{bp}.attn.to_q.weight")
            _load_quant(blk.attn_k, f"{bp}.attn.to_k.weight")
            _load_quant(blk.attn_v, f"{bp}.attn.to_v.weight")
            _load_quant(blk.attn_out, f"{bp}.attn.to_out.0.weight")
            _load_quant(blk.img_mlp_gate_up, f"{bp}.img_mlp.gate_up.weight")
            _load_quant(blk.img_mlp_out, f"{bp}.img_mlp.out.weight")

        _load_dense(model.norm_out_linear.weight, f"{prefix}.norm_out.linear.weight")
        _load_quant(model.proj_out, f"{prefix}.proj_out.weight")

        unloaded = set(raw.keys()) - loaded_keys
        if unloaded:
            raise RuntimeError(f"Unloaded GGUF tensors in DiT: {sorted(unloaded)}")

        model.to(device="cpu", dtype=dtype)
        model.eval()
        return model

    def move_heads_to(self, device: str) -> None:
        self.img_in.to(device)
        self.txt_in.to(device)
        self.time_text_embed.to(device)
        self.modulation.to(device)
        self.norm_out.to(device)
        self.norm_out_linear.to(device)
        self.proj_out.to(device)

    def _build_sequence_and_rope(
        self,
        x: torch.Tensor,
        txt_embeds: torch.Tensor,
        ref_latents: list[torch.Tensor],
        image_slots: list[int],
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        list[tuple[int, int, torch.Tensor | None]],
    ]:
        device = x.device
        target_h, target_w = x.shape[-2:]
        txt = self.txt_in(txt_embeds)
        txt_len = txt.shape[1]

        slots = (image_slots + [txt_len] * len(ref_latents))[: len(ref_latents)]
        bounds = [0] + slots + [txt_len]

        parts: list[torch.Tensor] = []
        pos_f: list[torch.Tensor] = []
        pos_h: list[torch.Tensor] = []
        pos_w: list[torch.Tensor] = []
        segments: list[tuple[int, int, torch.Tensor | None]] = []

        pos = 0
        length = 0

        for (start, end), img in zip(zip(bounds[:-1], bounds[1:]), ref_latents + [x]):
            n = end - start
            if n > 0:
                parts.append(txt[:, start:end])
                t_pos = torch.arange(pos, pos + n, device=device, dtype=torch.float32)
                pos_f.append(t_pos)
                pos_h.append(t_pos)
                pos_w.append(t_pos)
                causal_mask = torch.ones((n, length + n), dtype=torch.bool, device=device).tril(length)
                segments.append((length, length + n, causal_mask))
                pos += n
                length += n

            h, w = img.shape[-2:]
            parts.append(self.img_in(img.flatten(2).transpose(1, 2)))
            hh = (
                torch.arange(h, device=device, dtype=torch.float32)
                - (h - h // 2)
                + 0.5 * (h % 2 - target_h % 2)
            )
            ww = (
                torch.arange(w, device=device, dtype=torch.float32)
                - (w - w // 2)
                + 0.5 * (w % 2 - target_w % 2)
            )
            n_img = h * w
            pos_f.append(torch.full((n_img,), float(pos), device=device, dtype=torch.float32))
            pos_h.append(hh[:, None].expand(h, w).reshape(-1))
            pos_w.append(ww[None, :].expand(h, w).reshape(-1))
            segments.append((length, length + n_img, None))
            pos += max(h, w)
            length += n_img

        all_f = torch.cat(pos_f, dim=0)
        all_h = torch.cat(pos_h, dim=0)
        all_w = torch.cat(pos_w, dim=0)

        cos_f, sin_f = _rope_1d_complex(all_f, 16)
        cos_h, sin_h = _rope_1d_complex(all_h, 56)
        cos_w, sin_w = _rope_1d_complex(all_w, 56)

        cos = torch.cat([cos_f, cos_h, cos_w], dim=-1).unsqueeze(0).unsqueeze(0)
        sin = torch.cat([sin_f, sin_h, sin_w], dim=-1).unsqueeze(0).unsqueeze(0)

        return torch.cat(parts, dim=1), cos, sin, segments

    @staticmethod
    def _split_rows(p: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return p[-1:].unsqueeze(1), p[:-1].unsqueeze(1)

    def forward(
        self,
        x: torch.Tensor,
        timestep: torch.Tensor,
        txt_embeds: torch.Tensor,
        ref_latents: list[torch.Tensor] | None = None,
        image_slots: list[int] | None = None,
    ) -> torch.Tensor:
        b, c, h, w = x.shape
        dtype = x.dtype
        device = x.device
        stream_blocks = device.type == "cuda"
        refs = list(ref_latents or [])
        slots = list(image_slots or [])

        hidden_states, cos, sin, segments = self._build_sequence_and_rope(x, txt_embeds, refs, slots)
        prefix_len = hidden_states.shape[1] - h * w

        prefix_cache = self._prefix_cache
        use_prefix_cache = prefix_cache is not None and prefix_len > 0
        cache_hit = False
        if use_prefix_cache:
            assert prefix_cache is not None
            ref_shapes = tuple((int(r.shape[-2]), int(r.shape[-1])) for r in refs)
            cache_key = (id(txt_embeds), h, w, ref_shapes, tuple(slots))
            cache_hit = prefix_cache.select(cache_key)
            if cache_hit:
                hidden_states = hidden_states[:, prefix_len:, :]
                cos = cos[:, :, prefix_len:, :]
                sin = sin[:, :, prefix_len:, :]
                prefix_len = 0

        t = ((timestep * 1000.0).to(dtype=dtype) / 1000.0).to(dtype=dtype)
        time_emb = self.time_text_embed(torch.cat([t, t.new_zeros(1)]), dtype=dtype)
        scale1, gate1, scale2, gate2 = self.modulation(functional.silu(time_emb)).chunk(4, dim=-1)
        mod = (
            self._split_rows(scale1),
            self._split_rows(gate1.tanh()),
            self._split_rows(scale2),
            self._split_rows(gate2.tanh()),
        )

        for idx, blk in enumerate(self.blocks):
            assert isinstance(blk, _QwenImage21TransformerBlock)
            if stream_blocks:
                blk.to(device)
            try:
                cached_kv = (
                    prefix_cache.get(idx, device, dtype)
                    if use_prefix_cache and cache_hit and prefix_cache is not None
                    else None
                )
                store_kv = (
                    (prefix_cache, idx)
                    if use_prefix_cache and not cache_hit and prefix_cache is not None
                    else None
                )
                hidden_states = blk(
                    hidden_states,
                    mod,
                    cos,
                    sin,
                    segments,
                    prefix_len,
                    cached_kv=cached_kv,
                    store_prefix_kv=store_kv,
                )
                if cached_kv is not None:
                    del cached_kv
            finally:
                if stream_blocks:
                    blk.to("cpu")

        img_out = hidden_states[:, prefix_len:, :]
        final_scale = self.norm_out_linear(functional.silu(time_emb[:-1])).unsqueeze(1)
        img_out = self.norm_out(img_out) * (1.0 + final_scale)
        return self.proj_out(img_out).transpose(1, 2).reshape(b, c, h, w)


def _get_qwen_flow_schedule(num_steps: int, shift: float = 3.0) -> list[float]:
    timesteps = torch.linspace(1.0, 0.0, num_steps + 1)
    shifted = torch.where(
        timesteps >= 1.0,
        torch.ones_like(timesteps),
        torch.where(
            timesteps <= 0.0,
            torch.zeros_like(timesteps),
            (shift * timesteps) / (1.0 + (shift - 1.0) * timesteps),
        ),
    )
    return shifted.tolist()


def sample_qwen_image_21(
    transformer: QwenImage21Transformer,
    text_encoder: Qwen3VLTextEncoder,
    vision_encoder: Qwen3VLVisionEncoder | None,
    vae: QwenImageVAE,
    prompt: str,
    negative_prompt: str | None,
    width: int,
    height: int,
    steps: int,
    cfg_scale: float,
    ref_images: list[Image.Image],
    seed: int,
    device: str,
) -> Image.Image:
    """Run 4-stage Qwen Image 2.1 inference (multimodal encode, ref VAE, Euler denoising, decode)."""
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    latent_h = height // QwenImageVAE.SPATIAL_DOWNSAMPLE
    latent_w = width // QwenImageVAE.SPATIAL_DOWNSAMPLE

    # 1) Multimodal Text + Reference Vision Encoding
    t0 = time.perf_counter()
    logger.info("Qwen Image 2.1 [1/4]: encoding prompt (refs=%d)...", len(ref_images))
    pos_embeds, pos_slots = text_encoder.encode(
        prompt=prompt,
        vision_encoder=vision_encoder,
        ref_images=ref_images,
        device=device,
        dtype=dtype,
    )
    neg_embeds: torch.Tensor | None = None
    neg_slots: list[int] | None = None
    if cfg_scale > 1.0:
        neg_embeds, neg_slots = text_encoder.encode(
            prompt=(negative_prompt or "").strip(),
            vision_encoder=vision_encoder,
            ref_images=ref_images,
            device=device,
            dtype=dtype,
        )
    logger.info("Qwen Image 2.1 [1/4]: conditioning encoded in %.2fs", time.perf_counter() - t0)

    # 2) Reference Latent Encoding (preserve exact client-supplied dimensions)
    ref_latents: list[torch.Tensor] | None = None
    if ref_images:
        logger.info("Qwen Image 2.1 [2/4]: encoding %d reference latents with VAE...", len(ref_images))
        vae.to(device=device, dtype=dtype)
        try:
            ref_latents = [
                vae.encode_image(img, img.width, img.height, device, dtype, normalize=True)
                for img in ref_images
            ]
        finally:
            vae.to("cpu")
            flush_vram()

    # 3) Euler Flow-Matching Denoising Loop
    generator = torch.Generator(device=device).manual_seed(seed)
    latents = torch.randn(
        (1, QwenImageVAE.LATENT_CHANNELS, latent_h, latent_w),
        generator=generator,
        device=device,
        dtype=torch.float32,
    )

    sigmas = _get_qwen_flow_schedule(steps, shift=3.0)
    logger.info("Qwen Image 2.1 [3/4]: running %d denoising steps...", steps)
    transformer.enable_prefix_cache(True)
    transformer.move_heads_to(device)
    t_loop = time.perf_counter()
    try:
        for i in range(steps):
            t_curr, t_next = sigmas[i], sigmas[i + 1]
            t_tensor = torch.full((1,), t_curr, device=device, dtype=torch.float32)

            pred = transformer(
                x=latents.to(dtype=dtype),
                timestep=t_tensor,
                txt_embeds=pos_embeds,
                ref_latents=ref_latents,
                image_slots=pos_slots,
            ).float()

            if neg_embeds is not None:
                unconditional = transformer(
                    x=latents.to(dtype=dtype),
                    timestep=t_tensor,
                    txt_embeds=neg_embeds,
                    ref_latents=ref_latents,
                    image_slots=neg_slots,
                ).float()
                pred = unconditional + cfg_scale * (pred - unconditional)

            latents = latents + (t_next - t_curr) * pred
            logger.info("Qwen Image 2.1 step %d/%d", i + 1, steps)

        if str(device).startswith("cuda"):
            torch.cuda.synchronize()
    finally:
        transformer.enable_prefix_cache(False)
        transformer.to("cpu")
        flush_vram()
    logger.info("Qwen Image 2.1 [3/4]: denoising finished in %.2fs", time.perf_counter() - t_loop)

    # 4) VAE Decode
    logger.info("Qwen Image 2.1 [4/4]: decoding latents with VAE...")
    vae.to(device=device, dtype=dtype)
    try:
        image = vae.decode_latents(latents, normalized=True)
    finally:
        vae.to("cpu")
        flush_vram()

    return image