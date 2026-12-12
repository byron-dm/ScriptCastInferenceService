from collections import OrderedDict
from collections.abc import Callable, Iterable
import logging
import math
import time
from typing import Any

from einops import rearrange
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from torch.nn import functional

from app.config import settings
from app.utils.convrot_quant import int8_matmul_enabled
from app.utils.torch_utils import (
    OffloadedWeights,
    RMSNorm,
    flush_vram,
    free_vram_bytes,
    timestep_embedding,
)

logger = logging.getLogger(__name__)

MIB = 1024 ** 2
GIB = 1024 ** 3
PROMPT_CACHE_SIZE = 16
# Empirical upper bound of fp32 VAE encode/decode activation memory per output pixel.
VAE_BYTES_PER_PIXEL = 2048


def _offload_mode() -> str:
    """settings.FLUX3_OFFLOAD_MODE: auto (default) | resident | stream."""
    mode = str(settings.FLUX3_OFFLOAD_MODE).strip().lower()
    return mode if mode in {"auto", "resident", "stream"} else "auto"


def _activation_margin(n_tokens: int) -> int:
    per_token = (300 if int8_matmul_enabled() else 220) * 1024
    return 256 * MIB + n_tokens * per_token


def _ensure_room(needed: int, evictors: Iterable[Callable[[], None]]) -> bool:
    """Evict (for free, weights are kept on CPU) until `needed` bytes of VRAM are available."""
    if free_vram_bytes() >= needed:
        return True
    for evict in evictors:
        evict()
        if free_vram_bytes() >= needed:
            return True
    return False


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


def apply_rope_1(x: torch.Tensor, frequencies_cis: torch.Tensor) -> torch.Tensor:
    x_ = x.to(dtype=frequencies_cis.dtype).reshape(*x.shape[:-1], -1, 1, 2)
    if x_.shape[2] != 1 and frequencies_cis.shape[2] != 1 and x_.shape[2] != frequencies_cis.shape[2]:
        frequencies_cis = frequencies_cis[:, :, : x_.shape[2]]
    x_out = frequencies_cis[..., 0] * x_[..., 0] + frequencies_cis[..., 1] * x_[..., 1]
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


class QKNorm(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.query_norm = RMSNorm(dim, eps=1e-6, param_name="scale")
        self.key_norm = RMSNorm(dim, eps=1e-6, param_name="scale")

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

        # Offload state (see setup_offload).
        self.stream_blocks: bool = False
        self._heads_offload: OffloadedWeights | None = None
        self._block_offloads: dict[int, OffloadedWeights] = {}

    # ------------------------------------------------------------------
    # Offload management
    # ------------------------------------------------------------------
    def _all_blocks(self) -> list[nn.Module]:
        blocks: list[nn.Module] = []
        for group in (
            self.content_mode_blocks["image"],
            self.content_mode_blocks["image_cond"],
            self.txt_mode_blocks,
            self.single_blocks,
        ):
            assert isinstance(group, nn.ModuleList)
            blocks.extend(group)
        return blocks

    def setup_offload(self) -> None:
        """Create CPU master copies. Call once after loading, while all weights are on CPU."""
        head_modules: list[nn.Module] = [
            self.emb_in,
            self.txt_in,
            self.time_in,
            self.early_stream_modulations,
            self.single_stream_modulations,
            self.final_layer,
        ]
        if hasattr(self, "ref_time_in"):
            head_modules.append(self.ref_time_in)
        self._heads_offload = OffloadedWeights(*head_modules)
        self._block_offloads = {id(b): OffloadedWeights(b) for b in self._all_blocks()}
        self.stream_blocks = False

    @property
    def offload_ready(self) -> bool:
        return self._heads_offload is not None

    def bytes_off_gpu(self) -> int:
        assert self._heads_offload is not None
        total = 0 if self._heads_offload.on_gpu else self._heads_offload.nbytes
        for swap in self._block_offloads.values():
            if not swap.on_gpu:
                total += swap.nbytes
        return total

    def make_resident(self, device: str | torch.device) -> None:
        """Upload the whole model once (one transfer per image instead of one per step)."""
        assert self._heads_offload is not None
        self._heads_offload.to_gpu(device)
        for swap in self._block_offloads.values():
            swap.to_gpu(device)
        self.stream_blocks = False

    def prepare_streaming(self, device: str | torch.device) -> None:
        """Low-VRAM fallback: only the small heads stay on GPU, blocks are uploaded on demand."""
        assert self._heads_offload is not None
        self.evict()
        self._heads_offload.to_gpu(device)
        self.stream_blocks = True

    def evict(self) -> None:
        """Free all GPU copies instantly (weights remain on CPU, nothing is copied back)."""
        if self._heads_offload is None:
            return
        self._heads_offload.to_cpu()
        for swap in self._block_offloads.values():
            swap.to_cpu()
        flush_vram()

    def _run_block(
        self, block: nn.Module, device: torch.device, *args: Any
    ) -> torch.Tensor:
        swap = self._block_offloads.get(id(block))
        streaming = self.stream_blocks and swap is not None and device.type == "cuda"
        if streaming:
            assert swap is not None
            swap.to_gpu(device)
        try:
            return block(*args)
        finally:
            if streaming:
                assert swap is not None
                swap.to_cpu()

    # ------------------------------------------------------------------
    # Token ids / rope
    # ------------------------------------------------------------------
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

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------
    def preprocess_conds(
        self,
        context: torch.Tensor,
        ref_latents: list[torch.Tensor] | None = None,
        vec_target: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        device = context.device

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
                tokens = self._run_block(
                    block, device, tokens, [(0, tokens.shape[1], mod)], pe
                )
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
        cond_cache: dict[Any, Any] | None = None,
    ) -> torch.Tensor:
        b, _, h, w = x.shape
        dtype, device = x.dtype, x.device

        # Compute timestep embeddings in float32 before casting to model dtype.
        vec_target: torch.Tensor | None = None
        if self.flow_map and hasattr(self, "ref_time_in") and next_timestep is not None:
            target = next_timestep.reshape(1).to(device=device, dtype=torch.float32)
            vec_target = self.ref_time_in(timestep_embedding(target, 256).to(dtype))

        # Text/reference streams do not depend on the step unless flow_map is active.
        use_cache = cond_cache is not None and not self.flow_map
        cond_key = ("cond", id(context))
        if use_cache and cond_key in cond_cache:  # type: ignore[operator]
            txt_states, ref_states = cond_cache[cond_key]  # type: ignore[index]
        else:
            txt_states, ref_states = self.preprocess_conds(
                context=context,
                ref_latents=ref_latents,
                vec_target=vec_target,
            )
            if use_cache:
                cond_cache[cond_key] = (txt_states, ref_states)  # type: ignore[index]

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
        token_parts: list[tuple[torch.Tensor, str]] = [(img, "image")]
        has_refs = ref_states is not None and ref_shapes is not None
        if has_refs:
            assert ref_states is not None
            token_parts.append((ref_states, "image_cond"))
        token_parts.append((txt_states, "txt"))

        pe_key = ("pe", h, w, txt_states.shape[1], tuple(ref_shapes) if has_refs and ref_shapes else ())
        pe: torch.Tensor | None = cond_cache.get(pe_key) if cond_cache is not None else None
        if pe is None:
            ids_list = [self.image_ids(h, w, 0, device)]
            if has_refs and ref_shapes is not None:
                ids_list.append(self.ref_ids(ref_shapes, device))
            ids_list.append(self.text_ids(txt_states.shape[1], device))
            pe = self.rope(torch.cat(ids_list, dim=0))
            if cond_cache is not None:
                cond_cache[pe_key] = pe

        assert pe is not None

        spans: list[tuple[int, int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]] = []
        start = 0
        for tokens, mode in token_parts:
            mod = self.single_stream_modulations[mode](
                vec_img if mode == "image" else vec_zero
            )
            spans.append((start, start + tokens.shape[1], mod))
            start += tokens.shape[1]

        img_blocks = self.content_mode_blocks["image"]
        assert isinstance(img_blocks, nn.ModuleList)
        for block in img_blocks:
            assert isinstance(block, Flux3Block)
            img = self._run_block(block, device, img, [(0, h * w, early)], pe[:, : h * w])

        seq = torch.cat([img] + [tokens for tokens, _ in token_parts[1:]], dim=1)
        del img, token_parts

        for block in self.single_blocks:
            assert isinstance(block, Flux3Block)
            seq = self._run_block(block, device, seq, spans, pe)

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


def _vae_dtype(vae: Any) -> torch.dtype:
    params = list(vae.parameters())
    return params[0].dtype if params else torch.float32


def _vae_bn_stats(vae: Any, device: str) -> tuple[torch.Tensor, torch.Tensor] | None:
    bn = getattr(vae, "bn", None)
    if bn is None:
        return None
    mean = bn.running_mean.view(1, -1, 1, 1).to(device=device, dtype=torch.float32)
    var = bn.running_var.view(1, -1, 1, 1).to(device=device, dtype=torch.float32)
    return mean, torch.sqrt(var + getattr(bn, "eps", 1e-4))


def _fit_reference_dimensions(
    orig_w: int,
    orig_h: int,
    target_area: int,
    multiple: int = 16,
    minimum: int = 256,
) -> tuple[int, int]:
    """Scale (orig_w, orig_h) to match target_area while preserving aspect ratio and alignment."""
    scale = math.sqrt(target_area / float(orig_w * orig_h))
    new_w = max(minimum, int(round((orig_w * scale) / multiple)) * multiple)
    new_h = max(minimum, int(round((orig_h * scale) / multiple)) * multiple)
    return new_w, new_h


def encode_reference_latent(
    vae: Any,
    image: Image.Image,
    target_area: int,
    device: str,
    dtype: torch.dtype,
) -> torch.Tensor:
    ref_w, ref_h = _fit_reference_dimensions(image.width, image.height, target_area)
    if (image.width, image.height) != (ref_w, ref_h):
        resized = image.resize((ref_w, ref_h), Image.Resampling.LANCZOS)
    else:
        resized = image

    arr = (
        torch.from_numpy(np.array(resized, dtype="float32"))
        .permute(2, 0, 1)
        .unsqueeze(0)
        .to(device=device, dtype=_vae_dtype(vae))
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
    z = latents.float()
    stats = _vae_bn_stats(vae, device)
    if stats is not None:
        mean, std = stats
        z = z * std + mean
    if z.shape[1] == 128 and hasattr(vae, "post_quant_conv"):
        z = rearrange(z, "b (c ph pw) h w -> b c (h ph) (w pw)", ph=2, pw=2)
    decoded = vae.decode(z.to(_vae_dtype(vae)))
    if hasattr(decoded, "sample"):
        decoded = decoded.sample
    if not bool(torch.isfinite(decoded).all()):
        logger.warning(
            "VAE produced non-finite values (the image may be black). "
            "Set FLUX3_VAE_DTYPE = \"fp32\" in app/config.py and restart the service."
        )
    decoded = ((decoded.float().clamp(-1.0, 1.0) + 1.0) * 127.5).round().to(torch.uint8)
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
    cond_cache: dict[Any, Any] | None = None,
) -> torch.Tensor:
    return transformer(
        x=latents.to(dtype),
        timestep=torch.full((1,), t_curr, device=device, dtype=torch.float32),
        context=context,
        ref_latents=ref_latents,
        next_timestep=torch.full((1,), t_next, device=device, dtype=torch.float32),
        cond_cache=cond_cache,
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
    ref_images: list[Image.Image],
    seed: int,
    device: str,
    text_offload: OffloadedWeights | None = None,
    vae_offload: OffloadedWeights | None = None,
    prompt_cache: "OrderedDict[str, torch.Tensor] | None" = None,
) -> Image.Image:
    """Run 4-stage FLUX 3 Klein inference (text encode, ref encode, Euler denoising, VAE decode).

    VRAM policy: weights always live on CPU (master copy). A model is uploaded to the
    GPU only when needed and evicted (for free) only when something else needs the room.
    """
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    cuda = str(device).startswith("cuda")
    if cuda and (text_offload is None or vae_offload is None or not transformer.offload_ready):
        raise RuntimeError("Offload managers are not configured for CUDA inference.")

    n_img_tokens = (height // 16) * (width // 16)
    n_tokens = n_img_tokens * (1 + len(ref_images)) + 512
    margin = _activation_margin(n_tokens)
    vae_need = (vae_offload.nbytes if vae_offload is not None else 0) + (
        width * height * VAE_BYTES_PER_PIXEL * _vae_dtype(vae).itemsize // 4
    )

    def evict_text() -> None:
        if text_offload is not None:
            text_offload.to_cpu()

    def evict_vae() -> None:
        if vae_offload is not None:
            vae_offload.to_cpu()

    # 1) Text conditioning (cached per prompt, like ComfyUI)
    t0 = time.perf_counter()
    logger.info("FLUX 3 Klein [1/4]: encoding prompt...")

    def encode_prompt(text: str) -> torch.Tensor:
        if prompt_cache is not None and text in prompt_cache:
            prompt_cache.move_to_end(text)
            return prompt_cache[text].to(device)
        if cuda:
            assert text_offload is not None
            t_up = time.perf_counter()
            _ensure_room(text_offload.nbytes + GIB, [transformer.evict, evict_vae])
            text_offload.to_gpu(device)
            torch.cuda.synchronize()
            logger.info("FLUX 3 Klein [1/4]: text encoder on GPU in %.2fs", time.perf_counter() - t_up)
        t_enc = time.perf_counter()
        ctx = encode_qwen3vl_prompt(text_encoder, tokenizer, text, device, dtype)
        if cuda:
            torch.cuda.synchronize()
        logger.info("FLUX 3 Klein [1/4]: encoder forward %.2fs", time.perf_counter() - t_enc)
        if prompt_cache is not None:
            prompt_cache[text] = ctx.detach().cpu()
            while len(prompt_cache) > PROMPT_CACHE_SIZE:
                prompt_cache.popitem(last=False)
        return ctx

    context = encode_prompt(prompt)
    neg_context = encode_prompt("") if cfg_scale > 1.0 else None
    logger.info("FLUX 3 Klein [1/4]: prompt ready in %.2fs", time.perf_counter() - t0)

    # 2) Reference images
    ref_latents: list[torch.Tensor] | None = None
    if ref_images:
        logger.info("FLUX 3 Klein [2/4]: encoding %d reference images...", len(ref_images))
        if cuda:
            assert vae_offload is not None
            _ensure_room(vae_need, [evict_text, transformer.evict])
            vae_offload.to_gpu(device)
        target_area = width * height
        ref_latents = [
            encode_reference_latent(vae, img, target_area, device, dtype)
            for img in ref_images
        ]

    # 3) Euler denoising
    sigmas = get_flux3_schedule(steps)
    cond_cache: dict[Any, Any] = {}

    t_prep = time.perf_counter()
    if cuda:
        mode = _offload_mode()
        missing = transformer.bytes_off_gpu()
        fits = mode == "resident"
        if mode == "auto":
            fits = _ensure_room(missing + margin, [evict_text, evict_vae])
        if fits:
            try:
                transformer.make_resident(device)
            except torch.cuda.OutOfMemoryError:
                logger.warning("OOM while uploading transformer; switching to streaming mode.")
                transformer.prepare_streaming(device)
        else:
            evict_text()
            evict_vae()
            flush_vram()
            transformer.prepare_streaming(device)
        logger.info(
            "FLUX 3 Klein [3/4]: %s mode (needed=%.2f GiB, margin=%.2f GiB, free=%.2f GiB)",
            "streaming" if transformer.stream_blocks else "resident",
            missing / GIB,
            margin / GIB,
            free_vram_bytes() / GIB,
        )
        torch.cuda.synchronize()
        logger.info("FLUX 3 Klein [3/4]: transformer ready in %.2fs", time.perf_counter() - t_prep)

    def denoise() -> torch.Tensor:
        generator = torch.Generator(device=device).manual_seed(seed)
        z = torch.randn(
            (1, 128, height // 16, width // 16),
            generator=generator,
            device=device,
            dtype=torch.float32,
        )
        for i in range(steps):
            t_curr, t_next = sigmas[i], sigmas[i + 1]
            pred = _predict_velocity(
                transformer, z, t_curr, t_next, context, ref_latents, dtype, device, cond_cache
            )
            if neg_context is not None:
                unconditional = _predict_velocity(
                    transformer, z, t_curr, t_next, neg_context, ref_latents, dtype, device, cond_cache
                )
                pred = unconditional + cfg_scale * (pred - unconditional)
            z = z + (t_next - t_curr) * pred
            logger.info("FLUX 3 Klein step %d/%d", i + 1, steps)
        if cuda:
            torch.cuda.synchronize()
        return z

    t_loop = time.perf_counter()
    logger.info("FLUX 3 Klein [3/4]: running %d denoising steps...", steps)
    oom = False
    latents: torch.Tensor | None = None
    try:
        latents = denoise()
    except torch.cuda.OutOfMemoryError:
        if not cuda or transformer.stream_blocks:
            raise
        oom = True
    if oom:
        logger.warning("OOM during denoising in resident mode; retrying in streaming mode.")
        cond_cache.clear()
        flush_vram()
        transformer.prepare_streaming(device)
        latents = denoise()
    assert latents is not None
    logger.info("FLUX 3 Klein [3/4]: denoising finished in %.2fs", time.perf_counter() - t_loop)

    # 4) VAE decode
    logger.info("FLUX 3 Klein [4/4]: decoding latent with VAE...")
    cond_cache.clear()
    t_dec = time.perf_counter()
    if cuda:
        assert vae_offload is not None
        _ensure_room(vae_need, [evict_text, transformer.evict])
        vae_offload.to_gpu(device)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        logger.info(
            "FLUX 3 Klein [4/4]: VAE ready in %.2fs (dtype=%s, free=%.2f GiB, estimated need=%.2f GiB)",
            time.perf_counter() - t_dec, _vae_dtype(vae), free_vram_bytes() / GIB, vae_need / GIB,
        )
    t_dec = time.perf_counter()
    image = decode_latents_to_image(vae, latents, device)
    if cuda:
        torch.cuda.synchronize()
        logger.info(
            "FLUX 3 Klein [4/4]: decode %.2fs (peak allocated %.2f GiB)",
            time.perf_counter() - t_dec, torch.cuda.max_memory_allocated() / GIB,
        )
    flush_vram()

    return image
