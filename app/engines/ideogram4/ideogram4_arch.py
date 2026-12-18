import logging
import math
import time
from typing import Any, cast

from einops import rearrange
import numpy as np
from PIL import Image
import scipy.ndimage
import torch
import torch.nn as nn
from torch.nn import functional

from app.engines.qwen_image.text_encoder import Qwen3VLTextEncoder
from app.utils.torch_utils import RMSNorm, flush_vram

logger = logging.getLogger(__name__)

IDEOGRAM4_TAP_LAYERS = (1, 4, 7, 10, 13, 16, 19, 22, 25, 28, 31, 34, 36)
IMAGE_POSITION_OFFSET = 65536
ASSISTANT_PROMPT_TOKENS = 3
_LOGSNR_MIN = -15.0
_LOGSNR_MAX = 18.0


def _sinusoidal_embedding(t: torch.Tensor, dim: int, scale: float = 1e4) -> torch.Tensor:
    t = t.to(torch.float32)
    half = dim // 2
    freq = math.log(scale) / (half - 1)
    freq_t = torch.exp(torch.arange(half, dtype=torch.float32, device=t.device) * -freq)
    emb = t.unsqueeze(-1) * freq_t
    emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
    if dim % 2 == 1:
        emb = functional.pad(emb, (0, 1))
    return emb


def _precompute_mrope(
    head_dim: int,
    position_ids: torch.Tensor,
    theta: float = 5000000.0,
    mrope_section: tuple[int, int, int] = (24, 20, 20),
) -> torch.Tensor:
    device = position_ids.device
    theta_num = torch.arange(0, head_dim, 2, device=device, dtype=torch.float32)
    inv_freq = 1.0 / (theta ** (theta_num / head_dim))
    freqs = (inv_freq[None, :, None].expand(3, -1, 1) @ position_ids[:, None, :].float()).transpose(1, 2)
    inter = freqs[0].clone()
    for axis_idx, offset in ((1, 1), (2, 2)):
        end = mrope_section[axis_idx] * 3
        inter[..., offset:end:3] = freqs[axis_idx, ..., offset:end:3]
    return inter


def _apply_split_half_rope(x: torch.Tensor, freqs: torch.Tensor) -> torch.Tensor:
    emb = torch.cat((freqs, freqs), dim=-1)
    cos = emb.cos().unsqueeze(0).unsqueeze(2)
    sin = emb.sin().unsqueeze(0).unsqueeze(2)
    x_fp32 = x.float()
    x1, x2 = x_fp32.chunk(2, dim=-1)
    rotated = torch.cat([-x2, x1], dim=-1)
    return (x_fp32 * cos + rotated * sin).to(dtype=x.dtype)


def ideogram4_sigmas(
    num_steps: int,
    width: int,
    height: int,
    mu: float = 1.25,
    std: float = 2.25,
    alpha: float = 0.25,
) -> list[float]:
    """Compute descending Ideogram 4.6 logit-normal sigmas (length num_steps + 1)."""
    mean = mu + alpha * math.log((width * height) / (512 * 512))
    u = torch.linspace(0.0, 1.0, num_steps + 1, dtype=torch.float64)
    t = 1.0 - torch.special.expit(mean + std * torch.special.ndtri(u))
    t_min = 1.0 / (1.0 + math.exp(0.5 * _LOGSNR_MAX))
    t_max = 1.0 / (1.0 + math.exp(0.5 * _LOGSNR_MIN))
    sigmas = (1.0 - t.clamp(t_min, t_max)).flip(0)
    sigmas[-1] = 0.0
    return sigmas.to(torch.float32).tolist()


def _srgb_to_lab(rgb: torch.Tensor) -> torch.Tensor:
    """Convert [H, W, 3] sRGB tensor in [0, 1] to CIE Lab (D65)."""
    rgb_c = rgb.float().clamp(0.0, 1.0)
    lin = torch.where(
        rgb_c <= 0.04045,
        rgb_c / 12.92,
        torch.pow((rgb_c + 0.055) / 1.055, 2.4),
    )
    r, g, b = lin[..., 0], lin[..., 1], lin[..., 2]
    x = (0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / 0.95047
    y = 0.2126729 * r + 0.7151522 * g + 0.0721750 * b
    z = (0.0193339 * r + 0.1191920 * g + 0.9503041 * b) / 1.08883

    eps = 0.008856
    kappa = 903.3
    fx = torch.where(x > eps, torch.pow(x.clamp(min=eps), 1.0 / 3.0), (kappa * x + 16.0) / 116.0)
    fy = torch.where(y > eps, torch.pow(y.clamp(min=eps), 1.0 / 3.0), (kappa * y + 16.0) / 116.0)
    fz = torch.where(z > eps, torch.pow(z.clamp(min=eps), 1.0 / 3.0), (kappa * z + 16.0) / 116.0)

    l_ch = 116.0 * fy - 16.0
    a_ch = 500.0 * (fx - fy)
    b_ch = 200.0 * (fy - fz)
    return torch.stack([l_ch, a_ch, b_ch], dim=-1)


def _lab_to_srgb(lab: torch.Tensor) -> torch.Tensor:
    """Convert [H, W, 3] CIE Lab (D65) tensor to sRGB in [0, 1]."""
    l_ch, a_ch, b_ch = lab[..., 0], lab[..., 1], lab[..., 2]
    fy = (l_ch + 16.0) / 116.0
    fx = fy + a_ch / 500.0
    fz = fy - b_ch / 200.0

    eps = 0.20689655
    x = torch.where(fx > eps, fx * fx * fx, (fx - 16.0 / 116.0) / 7.787) * 0.95047
    y = torch.where(fy > eps, fy * fy * fy, (fy - 16.0 / 116.0) / 7.787)
    z = torch.where(fz > eps, fz * fz * fz, (fz - 16.0 / 116.0) / 7.787) * 1.08883

    r = 3.2404542 * x - 1.5371385 * y - 0.4985314 * z
    g = -0.9692660 * x + 1.8760108 * y + 0.0415560 * z
    b = 0.0556434 * x - 0.2040259 * y + 1.0572252 * z
    lin = torch.stack([r, g, b], dim=-1).clamp(min=0.0)
    srgb = torch.where(
        lin <= 0.0031308,
        12.92 * lin,
        1.055 * torch.pow(lin, 1.0 / 2.4) - 0.055,
    )
    return srgb.clamp(0.0, 1.0)


def snapback_image(
    image: Image.Image,
    reference: Image.Image,
    change_threshold: float = 15.0,
    blur: float = 8.0,
    feather: float = 60.0,
    shade_match: bool = True,
) -> Image.Image:
    """Restore unchanged pixels from reference with feathered blending and optional Lab shade matching."""
    ref_w, ref_h = reference.size
    if image.size == (ref_w // 32 * 32, ref_h // 32 * 32) and image.size != (ref_w, ref_h):
        image = image.resize((ref_w, ref_h), Image.Resampling.BICUBIC)
    if image.size != (ref_w, ref_h):
        return image

    img_t = torch.from_numpy(np.array(image.convert("RGB"), dtype=np.float32) / 255.0)
    ref_t = torch.from_numpy(np.array(reference.convert("RGB"), dtype=np.float32) / 255.0)

    diff = (img_t - ref_t).abs().mean(dim=-1) * 255.0
    if blur > 0:
        diff_np = scipy.ndimage.gaussian_filter(diff.numpy(), sigma=blur, mode="reflect")
        diff = torch.from_numpy(diff_np)

    core = diff >= change_threshold
    if not bool(core.any()):
        return reference.convert("RGB")

    dist_np = cast(
        np.ndarray,
        scipy.ndimage.distance_transform_edt((~core).numpy(), return_indices=False),
    )
    dist = torch.from_numpy(dist_np.astype(np.float32))
    if feather > 0:
        alpha = (1.0 - dist / feather).clamp(0.0, 1.0)
        alpha = alpha * alpha * (3.0 - 2.0 * alpha)
    else:
        alpha = core.to(torch.float32)

    if shade_match:
        ring = (dist > 0) & (dist <= max(round(feather), 1))
        if int(ring.sum().item()) > 50:
            lab_img = _srgb_to_lab(img_t)
            lab_ref = _srgb_to_lab(ref_t)
            shift = (lab_ref - lab_img)[ring].mean(dim=0)
            img_t = _lab_to_srgb(lab_img + shift)

    blended = torch.lerp(ref_t, img_t, alpha.unsqueeze(-1))
    arr = (blended.clamp(0.0, 1.0) * 255.0).round().to(torch.uint8).numpy()
    return Image.fromarray(arr)


class _Ideogram4FeedForward(nn.Module):
    def __init__(self, dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.w1 = nn.Linear(dim, hidden_dim, bias=False)
        self.w2 = nn.Linear(hidden_dim, dim, bias=False)
        self.w3 = nn.Linear(dim, hidden_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(functional.silu(self.w1(x)) * self.w3(x))


class _Ideogram4Attention(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.qkv = nn.Linear(hidden_size, hidden_size * 3, bias=False)
        self.norm_q = RMSNorm(self.head_dim, eps=eps, param_name="weight")
        self.norm_k = RMSNorm(self.head_dim, eps=eps, param_name="weight")
        self.o = nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor, freqs: torch.Tensor) -> torch.Tensor:
        b, n, _ = x.shape
        qkv = self.qkv(x).view(b, n, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = _apply_split_half_rope(self.norm_q(q), freqs).transpose(1, 2)
        k = _apply_split_half_rope(self.norm_k(k), freqs).transpose(1, 2)
        v = v.transpose(1, 2)
        out = functional.scaled_dot_product_attention(q, k, v)
        return self.o(out.transpose(1, 2).reshape(b, n, -1))


class _Ideogram4Block(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        num_heads: int,
        norm_eps: float,
        adaln_dim: int,
    ) -> None:
        super().__init__()
        self.attention = _Ideogram4Attention(hidden_size, num_heads, eps=1e-5)
        self.feed_forward = _Ideogram4FeedForward(hidden_size, intermediate_size)
        self.attention_norm1 = RMSNorm(hidden_size, eps=norm_eps, param_name="weight")
        self.ffn_norm1 = RMSNorm(hidden_size, eps=norm_eps, param_name="weight")
        self.attention_norm2 = RMSNorm(hidden_size, eps=norm_eps, param_name="weight")
        self.ffn_norm2 = RMSNorm(hidden_size, eps=norm_eps, param_name="weight")
        self.adaln_modulation = nn.Linear(adaln_dim, 4 * hidden_size, bias=True)

    def forward(self, x: torch.Tensor, freqs: torch.Tensor, adaln_input: torch.Tensor) -> torch.Tensor:
        scale_msa, gate_msa, scale_mlp, gate_mlp = self.adaln_modulation(adaln_input).chunk(4, dim=-1)
        attn_out = self.attention(self.attention_norm1(x) * (1.0 + scale_msa), freqs)
        x = x + torch.tanh(gate_msa) * self.attention_norm2(attn_out)
        mlp_out = self.feed_forward(self.ffn_norm1(x) * (1.0 + scale_mlp))
        x = x + torch.tanh(gate_mlp) * self.ffn_norm2(mlp_out)
        return x


class _Ideogram4EmbedScalar(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim
        self.mlp_in = nn.Linear(dim, dim, bias=True)
        self.mlp_out = nn.Linear(dim, dim, bias=True)

    def forward(self, x: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        emb = _sinusoidal_embedding(1e4 * x.to(torch.float32), self.dim).to(dtype)
        return self.mlp_out(functional.silu(self.mlp_in(emb)))


class _Ideogram4FinalLayer(nn.Module):
    def __init__(self, hidden_size: int, out_channels: int, adaln_dim: int) -> None:
        super().__init__()
        self.norm_final = nn.LayerNorm(hidden_size, eps=1e-6, elementwise_affine=False)
        self.linear = nn.Linear(hidden_size, out_channels, bias=True)
        self.adaln_modulation = nn.Linear(adaln_dim, hidden_size, bias=True)

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        scale = 1.0 + self.adaln_modulation(functional.silu(c))
        return self.linear(self.norm_final(x) * scale)


class Ideogram4Transformer(nn.Module):
    """Ideogram 4.6 single-stream DiT (T2I and I2I with reference latents)."""

    IN_CHANNELS = 128

    def __init__(
        self,
        num_layers: int = 34,
        num_heads: int = 18,
        head_dim: int = 256,
        intermediate_size: int = 12288,
        adaln_dim: int = 512,
        llm_features_dim: int = 53248,
        ref_in_channels: int | None = 512,
        rope_theta: float = 5000000.0,
        mrope_section: tuple[int, int, int] = (24, 20, 20),
        norm_eps: float = 1e-5,
    ) -> None:
        super().__init__()
        emb_dim = num_heads * head_dim
        self.head_dim = head_dim
        self.rope_theta = rope_theta
        self.mrope_section = mrope_section
        self.patch_size = 2
        self.ae_channels = self.IN_CHANNELS // 4

        self.input_proj = nn.Linear(self.IN_CHANNELS, emb_dim, bias=True)
        self.llm_cond_norm = RMSNorm(llm_features_dim, eps=1e-6, param_name="weight")
        self.llm_cond_proj = nn.Linear(llm_features_dim, emb_dim, bias=True)
        self.t_embedding = _Ideogram4EmbedScalar(emb_dim)
        self.adaln_proj = nn.Linear(emb_dim, adaln_dim, bias=True)
        self.embed_image_indicator = nn.Embedding(2, emb_dim)

        self.ref_latent_proj: nn.Linear | None = None
        self.reference_latent_indicator: nn.Embedding | None = None
        if ref_in_channels is not None:
            self.ref_latent_proj = nn.Linear(ref_in_channels, emb_dim, bias=True)
            self.reference_latent_indicator = nn.Embedding(2, emb_dim)

        self.layers = nn.ModuleList(
            [
                _Ideogram4Block(emb_dim, intermediate_size, num_heads, norm_eps, adaln_dim)
                for _ in range(num_layers)
            ]
        )
        self.final_layer = _Ideogram4FinalLayer(emb_dim, self.IN_CHANNELS, adaln_dim)

    def _img_to_tokens(self, x: torch.Tensor) -> torch.Tensor:
        b, c, gh, gw = x.shape
        x = x.view(b, self.ae_channels, self.patch_size, self.patch_size, gh, gw)
        return x.permute(0, 4, 5, 2, 3, 1).reshape(b, gh * gw, c)

    def _tokens_to_img(self, tokens: torch.Tensor, gh: int, gw: int) -> torch.Tensor:
        b, _, c = tokens.shape
        x = tokens.reshape(b, gh, gw, self.patch_size, self.patch_size, self.ae_channels)
        return x.permute(0, 5, 3, 4, 1, 2).reshape(b, c, gh, gw)

    def _ref_to_tokens(self, ref: torch.Tensor) -> tuple[torch.Tensor, int, int]:
        # Reference token is a 4x4 patch of the /8 VAE latent (2x2 cells of packed latent).
        _, _, h, w = ref.shape
        pad_h = (2 - h % 2) % 2
        pad_w = (2 - w % 2) % 2
        if pad_h or pad_w:
            ref = functional.pad(ref, (0, pad_w, 0, pad_h))
        b, c, ph, pw = ref.shape
        ref = ref.view(b, self.ae_channels, self.patch_size, self.patch_size, ph // 2, 2, pw // 2, 2)
        ref = ref.permute(0, 4, 6, 5, 2, 7, 3, 1)
        return ref.reshape(b, (ph // 2) * (pw // 2), c * 4), ph // 2, pw // 2

    @staticmethod
    def _grid_position_ids(gh: int, gw: int, offset: int, device: torch.device) -> torch.Tensor:
        h_idx = torch.arange(gh, device=device).view(-1, 1).expand(gh, gw).reshape(-1)
        w_idx = torch.arange(gw, device=device).view(1, -1).expand(gh, gw).reshape(-1)
        t_idx = torch.zeros_like(h_idx)
        return torch.stack([t_idx, h_idx, w_idx], dim=1) + offset

    def move_heads_to(self, device: str) -> None:
        mods: list[nn.Module] = [
            self.input_proj,
            self.llm_cond_norm,
            self.llm_cond_proj,
            self.t_embedding,
            self.adaln_proj,
            self.embed_image_indicator,
            self.final_layer,
        ]
        if self.ref_latent_proj is not None:
            mods.append(self.ref_latent_proj)
        if self.reference_latent_indicator is not None:
            mods.append(self.reference_latent_indicator)
        for mod in mods:
            mod.to(device)

    def forward(
        self,
        x: torch.Tensor,
        timestep: torch.Tensor,
        context: torch.Tensor,
        ref_latents: list[torch.Tensor] | None = None,
    ) -> torch.Tensor:
        _, _, gh, gw = x.shape
        device = x.device
        stream_blocks = device.type == "cuda"
        use_refs = bool(ref_latents) and self.ref_latent_proj is not None

        t_cond = self.t_embedding(1.0 - timestep, dtype=x.dtype).unsqueeze(1)
        adaln_input = functional.silu(self.adaln_proj(t_cond))

        if use_refs and context.shape[1] > ASSISTANT_PROMPT_TOKENS:
            context = context[:, :-ASSISTANT_PROMPT_TOKENS]

        l_text = context.shape[1]
        positions = [torch.arange(l_text, device=device).view(-1, 1).expand(l_text, 3)]
        parts: list[torch.Tensor] = [self.llm_cond_proj(self.llm_cond_norm(context))]

        if use_refs and ref_latents is not None and self.ref_latent_proj is not None:
            ref_tokens_list: list[torch.Tensor] = []
            start = l_text
            for ref in ref_latents:
                tokens, rh, rw = self._ref_to_tokens(ref)
                ref_tokens_list.append(tokens)
                positions.append(self._grid_position_ids(rh, rw, start, device))
                start += max(rh, rw) + 1
            parts.append(self.ref_latent_proj(torch.cat(ref_tokens_list, dim=1)))

        img_tokens = self._img_to_tokens(x)
        parts.append(self.input_proj(img_tokens))
        h = torch.cat(parts, dim=1)
        del parts
        l_cond = h.shape[1] - img_tokens.shape[1]

        is_image = torch.zeros(h.shape[1], dtype=torch.long, device=device)
        is_image[l_cond:] = 1
        h = h + self.embed_image_indicator(is_image).to(dtype=h.dtype)

        if self.reference_latent_indicator is not None:
            is_ref = torch.zeros(h.shape[1], dtype=torch.long, device=device)
            is_ref[l_text:l_cond] = 1
            h = h + self.reference_latent_indicator(is_ref).to(dtype=h.dtype)

        positions.append(self._grid_position_ids(gh, gw, IMAGE_POSITION_OFFSET, device))
        pos_ids = torch.cat(positions, dim=0).transpose(0, 1)
        freqs = _precompute_mrope(self.head_dim, pos_ids, self.rope_theta, self.mrope_section)

        for layer in self.layers:
            if stream_blocks:
                layer.to(device)
            try:
                h = layer(h, freqs, adaln_input)
            finally:
                if stream_blocks:
                    layer.to("cpu")

        out = self.final_layer(h[:, l_cond:], adaln_input)
        return -self._tokens_to_img(out, gh, gw)


def _flux2_bn_stats(vae: Any, device: str) -> tuple[torch.Tensor, torch.Tensor] | None:
    bn = getattr(vae, "bn", None)
    if bn is None:
        return None
    mean = bn.running_mean.view(1, -1, 1, 1).to(device=device, dtype=torch.float32)
    std = torch.sqrt(
        bn.running_var.view(1, -1, 1, 1).to(device=device, dtype=torch.float32)
        + getattr(bn, "eps", 1e-4)
    )
    return mean, std


def _encode_flux2_latent(
    vae: Any,
    image: Image.Image,
    device: str,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Encode an RGB PIL image into a normalized 128-channel FLUX.2 latent [1, 128, H/16, W/16]."""
    params = list(vae.parameters())
    vae_dtype = params[0].dtype if params else torch.float32
    arr = (
        torch.from_numpy(np.array(image.convert("RGB"), dtype=np.float32))
        .permute(2, 0, 1)
        .unsqueeze(0)
        .to(device=device, dtype=vae_dtype)
        / 127.5
        - 1.0
    )
    lat = vae.encode(arr)
    if hasattr(lat, "latent_dist"):
        lat = lat.latent_dist.mode()
    if lat.shape[1] == 32:
        lat = rearrange(lat, "b c (h ph) (w pw) -> b (c ph pw) h w", ph=2, pw=2)
    stats = _flux2_bn_stats(vae, device)
    if stats is not None:
        mean, std = stats
        lat = (lat.float() - mean) / std
    return lat.to(dtype=dtype)


def _decode_flux2_latents(vae: Any, latents: torch.Tensor, device: str) -> Image.Image:
    z = latents.float()
    stats = _flux2_bn_stats(vae, device)
    if stats is not None:
        mean, std = stats
        z = z * std + mean
    if z.shape[1] == 128 and hasattr(vae, "post_quant_conv"):
        z = rearrange(z, "b (c ph pw) h w -> b c (h ph) (w pw)", ph=2, pw=2)
    params = list(vae.parameters())
    vae_dtype = params[0].dtype if params else torch.float32
    decoded = vae.decode(z.to(vae_dtype))
    if hasattr(decoded, "sample"):
        decoded = decoded.sample
    decoded = ((decoded.float().clamp(-1.0, 1.0) + 1.0) * 127.5).round().to(torch.uint8)
    return Image.fromarray(decoded[0].permute(1, 2, 0).cpu().numpy())

def sample_ideogram4(
    transformer: Ideogram4Transformer,
    text_encoder: Qwen3VLTextEncoder,
    vae: Any,
    prompt: str,
    width: int,
    height: int,
    steps: int,
    seed: int,
    device: str,
    ref_images: list[Image.Image] | None = None,
    snapback_change_threshold: float = 15.0,
    snapback_blur: float = 8.0,
    snapback_feather: float = 60.0,
    snapback_shade_match: bool = True,
) -> Image.Image:
    """Run Ideogram 4.6 T2I or I2I inference (optional reference encode, Euler denoising, VAE decode, snapback)."""
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    refs = ref_images or []

    ref_latents: list[torch.Tensor] | None = None
    if refs:
        logger.info("Ideogram 4.6 [1/4]: encoding %d reference image(s) with FLUX.2 VAE...", len(refs))
        vae.to(device=device)
        try:
            encoded_refs = [_encode_flux2_latent(vae, img, device, dtype) for img in refs]
        finally:
            vae.to("cpu")
            flush_vram()
        first_ref = encoded_refs[0]
        latent_shape = (1, Ideogram4Transformer.IN_CHANNELS, first_ref.shape[-2], first_ref.shape[-1])
        sched_w, sched_h = refs[0].size
        ref_latents = encoded_refs
    else:
        latent_shape = (1, Ideogram4Transformer.IN_CHANNELS, height // 16, width // 16)
        sched_w, sched_h = width, height

    t0 = time.perf_counter()
    logger.info("Ideogram 4.6 [2/4]: encoding prompt (13-layer taps)...")
    context = text_encoder.encode_taps(prompt, IDEOGRAM4_TAP_LAYERS, device, dtype)
    logger.info("Ideogram 4.6 [2/4]: prompt encoded in %.2fs", time.perf_counter() - t0)

    sigmas = ideogram4_sigmas(steps, sched_w, sched_h, mu=1.25, std=2.25, alpha=0.25)
    generator = torch.Generator(device=device).manual_seed(seed)
    latents = torch.randn(latent_shape, generator=generator, device=device, dtype=torch.float32)

    logger.info("Ideogram 4.6 [3/4]: running %d Euler steps...", steps)
    transformer.move_heads_to(device)
    t_loop = time.perf_counter()
    try:
        for i in range(steps):
            t_curr, t_next = sigmas[i], sigmas[i + 1]
            t_tensor = torch.full((1,), t_curr, device=device, dtype=torch.float32)
            pred = transformer(
                x=latents.to(dtype),
                timestep=t_tensor,
                context=context,
                ref_latents=ref_latents,
            ).float()
            latents = latents + (t_next - t_curr) * pred
            logger.info("Ideogram 4.6 step %d/%d", i + 1, steps)
        if str(device).startswith("cuda"):
            torch.cuda.synchronize()
    finally:
        transformer.to("cpu")
        del context, ref_latents
        flush_vram()
    logger.info("Ideogram 4.6 [3/4]: denoising finished in %.2fs", time.perf_counter() - t_loop)

    logger.info("Ideogram 4.6 [4/4]: decoding latents with FLUX.2 VAE...")
    vae.to(device=device)
    try:
        image = _decode_flux2_latents(vae, latents, device)
    finally:
        vae.to("cpu")
        flush_vram()

    if refs:
        image = snapback_image(
            image=image,
            reference=refs[0],
            change_threshold=snapback_change_threshold,
            blur=snapback_blur,
            feather=snapback_feather,
            shade_match=snapback_shade_match,
        )
    return image