"""Qwen-Image 2.1 VAE (Wan 2.2 layout, 64 latent channels, 16x spatial).

Self-contained PyTorch port of WanVAE used by ComfyUI
(comfy/ldm/wan/vae2_2.py + comfy/sd.py configuration branch
"Qwen Image 2.1 VAE: Wan 2.2 layout, temporal kernel 1, no patchify, RGBA").

Covers only the single-image path (T=1, without temporal caching), which is
what ComfyUI runs when given a 4D tensor. Along this path `time_conv` layers
are not executed, but are retained as parameters so checkpoints load with
strict=True.

Module names match the `.safetensors` state_dict keys.
"""

from collections.abc import Iterable
import logging
from pathlib import Path
import re

import numpy as np
from PIL import Image
from safetensors.torch import load_file
import torch
import torch.nn as nn
from torch.nn import functional

logger = logging.getLogger(__name__)

LATENTS_MEAN = (
    0.5126, 0.7721, -0.0631, 1.3506, -0.7855, -2.1025, -0.3458, 1.3722,
    1.8873, -1.7177, -0.6510, 0.2732, 0.7562, -0.6163, -1.0277, 3.8363,
    2.0210, 0.0472, 0.9320, 2.0087, 2.4954, -0.1391, -1.4249, 1.8464,
    -0.5236, 1.2826, 3.7046, -1.3035, 2.7286, -1.4518, -1.9036, -1.9955,
    -0.0342, -1.0265, -0.7636, 3.0555, 0.0746, -3.0751, -0.1076, 1.7376,
    -1.0914, -1.9435, -0.2784, -1.3680, 0.4809, -0.4433, 0.3764, 0.5729,
    -2.0595, 1.0960, -1.3260, -2.0211, -5.0179, 0.5275, 4.0162, 1.8505,
    0.3026, 1.9373, 1.4937, 0.2632, 0.5547, -1.7121, -0.1562, 0.0304,
)
LATENTS_STD = (
    3.2001, 3.2936, 3.4321, 3.0091, 3.1061, 4.0379, 4.0705, 3.7910,
    3.0785, 3.6500, 3.9308, 3.0904, 2.8778, 3.7675, 3.7320, 5.0756,
    3.2864, 4.0397, 3.1317, 4.0443, 2.9249, 3.9454, 3.0988, 4.2489,
    3.4896, 3.8513, 3.9323, 3.4719, 3.7498, 4.2830, 3.5694, 4.2467,
    3.9037, 3.2947, 5.0770, 3.5075, 3.2700, 3.4767, 2.8063, 5.1125,
    3.5327, 4.7833, 3.1286, 4.1819, 3.8527, 3.8312, 3.5605, 4.3875,
    3.9624, 4.0168, 3.5643, 4.0550, 5.5614, 4.2963, 4.4080, 3.4959,
    3.8747, 3.7608, 3.5735, 3.1490, 3.7662, 3.6746, 3.4563, 3.8161,
)


_ANCHORS = (
    "decoder.conv_in.weight",  # diffusers layout
    "decoder.head.2.weight",   # native Wan layout
    "decoder.conv1.weight",
    "encoder.conv1.weight",
)

NUM_RES_BLOCKS = 2


def detect_key_prefix(keys: Iterable[str]) -> str | None:
    """Return common VAE key prefix ('' if none), or None if format is unrecognized."""
    key_list = list(keys)
    for anchor in _ANCHORS:
        for k in key_list:
            if k.endswith(anchor):
                return k[: -len(anchor)]
    return None


def strip_key_prefix(sd: dict[str, torch.Tensor], prefix: str) -> dict[str, torch.Tensor]:
    return {k[len(prefix):]: v for k, v in sd.items() if k.startswith(prefix)}


def describe_keys(keys: Iterable[str], limit: int = 40) -> str:
    sorted_keys = sorted(keys)
    return (
        f"{len(sorted_keys)} keys. First {min(limit, len(sorted_keys))}:\n  "
        + "\n  ".join(sorted_keys[:limit])
    )


_RES_PART = (
    (re.compile(r"^norm1\.gamma$"), "residual.0.gamma"),
    (re.compile(r"^conv1\.(weight|bias)$"), r"residual.2.\1"),
    (re.compile(r"^norm2\.gamma$"), "residual.3.gamma"),
    (re.compile(r"^conv2\.(weight|bias)$"), r"residual.6.\1"),
    (re.compile(r"^conv_shortcut\.(weight|bias)$"), r"shortcut.\1"),
)


def _res_part(rest: str) -> str | None:
    for pat, repl in _RES_PART:
        if pat.match(rest):
            return pat.sub(repl, rest)
    return None


def convert_diffusers_key(key: str) -> str | None:
    """Map a diffusers key name (AutoencoderKLWan, is_residual) to this module's key name."""
    for old, new in (("quant_conv.", "conv1."), ("post_quant_conv.", "conv2.")):
        if key.startswith(old):
            return new + key[len(old):]

    m = re.match(r"^(encoder|decoder)\.(.+)$", key)
    if not m:
        return None
    side, rest = m.groups()

    if rest.startswith("conv_in."):
        return f"{side}.conv1." + rest[len("conv_in."):]
    if rest.startswith("conv_out."):
        return f"{side}.head.2." + rest[len("conv_out."):]
    if rest.startswith("norm_out."):
        return f"{side}.head.0." + rest[len("norm_out."):]

    m = re.match(r"^mid_block\.resnets\.(\d+)\.(.+)$", rest)
    if m:
        part = _res_part(m.group(2))
        idx = {"0": 0, "1": 2}.get(m.group(1))
        return None if part is None or idx is None else f"{side}.middle.{idx}.{part}"
    m = re.match(r"^mid_block\.attentions\.0\.(.+)$", rest)
    if m:
        return f"{side}.middle.1.{m.group(1)}"

    if side == "encoder":
        m = re.match(r"^down_blocks\.(\d+)\.resnets\.(\d+)\.(.+)$", rest)
        if m:
            part = _res_part(m.group(3))
            return None if part is None else f"encoder.downsamples.{m.group(1)}.downsamples.{m.group(2)}.{part}"
        m = re.match(r"^down_blocks\.(\d+)\.downsampler\.(.+)$", rest)
        if m:
            return f"encoder.downsamples.{m.group(1)}.downsamples.{NUM_RES_BLOCKS}.{m.group(2)}"
    else:
        m = re.match(r"^up_blocks\.(\d+)\.resnets\.(\d+)\.(.+)$", rest)
        if m:
            part = _res_part(m.group(3))
            return None if part is None else f"decoder.upsamples.{m.group(1)}.upsamples.{m.group(2)}.{part}"
        m = re.match(r"^up_blocks\.(\d+)\.upsampler\.(.+)$", rest)
        if m:
            return f"decoder.upsamples.{m.group(1)}.upsamples.{NUM_RES_BLOCKS + 1}.{m.group(2)}"
    return None


def is_diffusers_layout(keys: Iterable[str]) -> bool:
    return "decoder.conv_in.weight" in keys


def convert_diffusers_keys(sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    unmapped: list[str] = []
    for k, v in sd.items():
        nk = convert_diffusers_key(k)
        if nk is None:
            unmapped.append(k)
        else:
            out[nk] = v
    if unmapped:
        raise RuntimeError(
            f"{len(unmapped)} checkpoint keys could not be mapped. First keys: {unmapped[:15]}"
        )
    return out


def fix_conv_shape(shape: tuple[int, ...], target: tuple[int, ...]) -> tuple[int, ...]:
    """Expand a 4D conv2d shape [o, i, k, k] to 5D conv3d [o, i, 1, k, k] with temporal kernel 1."""
    if len(shape) == len(target) - 1 and len(shape) >= 2:
        return shape[:2] + (1,) + shape[2:]
    return shape


class RMSNorm(nn.Module):
    """Wan channel-wise RMSNorm."""

    def __init__(self, dim: int, images: bool = True) -> None:
        super().__init__()
        shape = (dim, 1, 1) if images else (dim, 1, 1, 1)
        self.scale = dim ** 0.5
        self.gamma = nn.Parameter(torch.ones(shape))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return functional.normalize(x, dim=1) * self.scale * self.gamma.to(x)


def _conv3x3(in_dim: int, out_dim: int) -> nn.Conv3d:
    # temporal_kernel=1: (1, 3, 3) kernel without temporal padding.
    return nn.Conv3d(in_dim, out_dim, (1, 3, 3), padding=(0, 1, 1))


class ResidualBlock(nn.Module):
    def __init__(self, in_dim: int, out_dim: int) -> None:
        super().__init__()
        self.residual = nn.Sequential(
            RMSNorm(in_dim, images=False),
            nn.SiLU(),
            _conv3x3(in_dim, out_dim),
            RMSNorm(out_dim, images=False),
            nn.SiLU(),
            nn.Dropout(0.0),
            _conv3x3(out_dim, out_dim),
        )
        self.shortcut = nn.Conv3d(in_dim, out_dim, 1) if in_dim != out_dim else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.residual(x) + self.shortcut(x)


class AttentionBlock(nn.Module):
    """Single-head spatial self-attention applied per frame."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.norm = RMSNorm(dim, images=True)
        self.to_qkv = nn.Conv2d(dim, dim * 3, 1)
        self.proj = nn.Conv2d(dim, dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        b, c, t, h, w = x.shape
        x = x.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
        x = self.norm(x)
        q, k, v = self.to_qkv(x).chunk(3, dim=1)
        q, k, v = (a.reshape(b * t, 1, c, h * w).transpose(2, 3) for a in (q, k, v))
        out = functional.scaled_dot_product_attention(q, k, v)
        out = out.transpose(2, 3).reshape(b * t, c, h, w)
        out = self.proj(out)
        out = out.reshape(b, t, c, h, w).permute(0, 2, 1, 3, 4)
        return out + identity


class Resample(nn.Module):
    def __init__(self, dim: int, mode: str) -> None:
        super().__init__()
        assert mode in ("upsample2d", "upsample3d", "downsample2d", "downsample3d")
        self.mode = mode
        if mode in ("upsample2d", "upsample3d"):
            self.resample = nn.Sequential(
                nn.Upsample(scale_factor=(2.0, 2.0), mode="nearest-exact"),
                nn.Conv2d(dim, dim, 3, padding=1),
            )
            if mode == "upsample3d":
                # Unused for single images, but retained to match checkpoint weights.
                self.time_conv = nn.Conv3d(dim, dim * 2, (1, 1, 1))
        else:
            self.resample = nn.Sequential(
                nn.ZeroPad2d((0, 1, 0, 1)),
                nn.Conv2d(dim, dim, 3, stride=(2, 2)),
            )
            if mode == "downsample3d":
                # Unused for single images, but retained to match checkpoint weights.
                self.time_conv = nn.Conv3d(dim, dim, (1, 1, 1), stride=(2, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, t, h, w = x.shape
        x = x.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
        x = self.resample(x)
        _, c2, h2, w2 = x.shape
        return x.reshape(b, t, c2, h2, w2).permute(0, 2, 1, 3, 4)


class AvgDown3D(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, factor_t: int, factor_s: int = 1) -> None:
        super().__init__()
        self.out_channels = out_channels
        self.factor_t = factor_t
        self.factor_s = factor_s
        self.factor = factor_t * factor_s * factor_s
        assert in_channels * self.factor % out_channels == 0
        self.group_size = in_channels * self.factor // out_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pad_t = (self.factor_t - x.shape[2] % self.factor_t) % self.factor_t
        x = functional.pad(x, (0, 0, 0, 0, pad_t, 0))
        b, c, t, h, w = x.shape
        x = x.view(
            b, c,
            t // self.factor_t, self.factor_t,
            h // self.factor_s, self.factor_s,
            w // self.factor_s, self.factor_s,
        )
        x = x.permute(0, 1, 3, 5, 7, 2, 4, 6).contiguous()
        x = x.view(b, c * self.factor, t // self.factor_t, h // self.factor_s, w // self.factor_s)
        x = x.view(
            b, self.out_channels, self.group_size,
            t // self.factor_t, h // self.factor_s, w // self.factor_s,
        )
        return x.mean(dim=2)


class DupUp3D(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, factor_t: int, factor_s: int = 1) -> None:
        super().__init__()
        self.out_channels = out_channels
        self.factor_t = factor_t
        self.factor_s = factor_s
        self.factor = factor_t * factor_s * factor_s
        assert out_channels * self.factor % in_channels == 0
        self.repeats = out_channels * self.factor // in_channels

    def forward(self, x: torch.Tensor, first_chunk: bool = False) -> torch.Tensor:
        x = x.repeat_interleave(self.repeats, dim=1)
        x = x.view(
            x.size(0), self.out_channels, self.factor_t, self.factor_s, self.factor_s,
            x.size(2), x.size(3), x.size(4),
        )
        x = x.permute(0, 1, 5, 2, 6, 3, 7, 4).contiguous()
        x = x.view(
            x.size(0), self.out_channels,
            x.size(2) * self.factor_t, x.size(4) * self.factor_s, x.size(6) * self.factor_s,
        )
        if first_chunk:
            x = x[:, :, self.factor_t - 1:, :, :]
        return x


class DownResidualBlock(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, mult: int, temporal_down: bool, down_flag: bool) -> None:
        super().__init__()
        self.avg_shortcut = AvgDown3D(
            in_dim, out_dim,
            factor_t=2 if temporal_down else 1,
            factor_s=2 if down_flag else 1,
        )
        layers: list[nn.Module] = []
        for _ in range(mult):
            layers.append(ResidualBlock(in_dim, out_dim))
            in_dim = out_dim
        if down_flag:
            layers.append(Resample(out_dim, "downsample3d" if temporal_down else "downsample2d"))
        self.downsamples = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shortcut = self.avg_shortcut(x)
        for m in self.downsamples:
            x = m(x)
        return x + shortcut


class UpResidualBlock(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, mult: int, temporal_up: bool, up_flag: bool) -> None:
        super().__init__()
        self.avg_shortcut = (
            DupUp3D(in_dim, out_dim, factor_t=2 if temporal_up else 1, factor_s=2)
            if up_flag else None
        )
        layers: list[nn.Module] = []
        for _ in range(mult):
            layers.append(ResidualBlock(in_dim, out_dim))
            in_dim = out_dim
        if up_flag:
            layers.append(Resample(out_dim, "upsample3d" if temporal_up else "upsample2d"))
        self.upsamples = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor, first_chunk: bool = False) -> torch.Tensor:
        main = x
        for m in self.upsamples:
            main = m(main)
        if self.avg_shortcut is not None:
            main = main + self.avg_shortcut(x, first_chunk)
        return main


class Encoder3d(nn.Module):
    def __init__(
        self,
        dim: int,
        z_dim: int,
        dim_mult: list[int],
        num_res_blocks: int,
        temporal_down: list[bool],
        in_channels: int,
    ) -> None:
        super().__init__()
        dims = [dim * u for u in [1] + dim_mult]
        self.conv1 = _conv3x3(in_channels, dims[0])
        blocks: list[nn.Module] = []
        for i, (i_dim, o_dim) in enumerate(zip(dims[:-1], dims[1:])):
            blocks.append(
                DownResidualBlock(
                    i_dim,
                    o_dim,
                    num_res_blocks,
                    temporal_down=temporal_down[i] if i < len(temporal_down) else False,
                    down_flag=i != len(dim_mult) - 1,
                )
            )
        final_dim = dims[-1]
        self.downsamples = nn.Sequential(*blocks)
        self.middle = nn.Sequential(
            ResidualBlock(final_dim, final_dim),
            AttentionBlock(final_dim),
            ResidualBlock(final_dim, final_dim),
        )
        self.head = nn.Sequential(RMSNorm(final_dim, images=False), nn.SiLU(), _conv3x3(final_dim, z_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        for layer in self.downsamples:
            x = layer(x)
        for layer in self.middle:
            x = layer(x)
        for layer in self.head:
            x = layer(x)
        return x


class Decoder3d(nn.Module):
    def __init__(
        self,
        dim: int,
        z_dim: int,
        dim_mult: list[int],
        num_res_blocks: int,
        temporal_up: list[bool],
        out_channels: int,
    ) -> None:
        super().__init__()
        dims = [dim * u for u in [dim_mult[-1]] + dim_mult[::-1]]
        self.conv1 = _conv3x3(z_dim, dims[0])
        self.middle = nn.Sequential(
            ResidualBlock(dims[0], dims[0]), AttentionBlock(dims[0]), ResidualBlock(dims[0], dims[0]),
        )
        blocks: list[nn.Module] = []
        for i, (i_dim, o_dim) in enumerate(zip(dims[:-1], dims[1:])):
            blocks.append(
                UpResidualBlock(
                    i_dim,
                    o_dim,
                    num_res_blocks + 1,
                    temporal_up=temporal_up[i] if i < len(temporal_up) else False,
                    up_flag=i != len(dim_mult) - 1,
                )
            )
        final_dim = dims[-1]
        self.upsamples = nn.Sequential(*blocks)
        self.head = nn.Sequential(
            RMSNorm(final_dim, images=False), nn.SiLU(), _conv3x3(final_dim, out_channels)
        )

    def forward(self, x: torch.Tensor, first_chunk: bool = True) -> torch.Tensor:
        x = self.conv1(x)
        for layer in self.middle:
            x = layer(x)
        for layer in self.upsamples:
            x = layer(x, first_chunk=first_chunk)
        for layer in self.head:
            x = layer(x)
        return x


class WanVAE(nn.Module):
    """Qwen-Image 2.1 VAE configuration matching ComfyUI (comfy/sd.py)."""

    def __init__(self, dim: int, dec_dim: int, z_dim: int = 64, image_channels: int = 4) -> None:
        super().__init__()
        dim_mult = [1, 2, 4, 8, 8]
        temporal_down = [False, True, True, True]
        self.encoder = Encoder3d(dim, z_dim * 2, dim_mult, 2, temporal_down, image_channels)
        self.conv1 = nn.Conv3d(z_dim * 2, z_dim * 2, 1)
        self.conv2 = nn.Conv3d(z_dim, z_dim, 1)
        self.decoder = Decoder3d(dec_dim, z_dim, dim_mult, 2, temporal_down[::-1], image_channels)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Encode [B, C(4), H, W] in [-1, 1] -> unnormalized mu [B, 64, H/16, W/16]."""
        x = self.encoder(x.unsqueeze(2))
        return self.conv1(x).chunk(2, dim=1)[0].squeeze(2)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Decode unnormalized z [B, 64, h, w] -> [B, C(4), 16h, 16w] in ~[-1, 1]."""
        out = self.decoder(self.conv2(z.unsqueeze(2)), first_chunk=True)
        return out.squeeze(2)


class QwenImageVAE(nn.Module):
    """Qwen-Image 2.1 VAE: 64 latent channels, 16x spatial compression."""

    LATENT_CHANNELS = 64
    SPATIAL_DOWNSAMPLE = 16

    latents_mean: torch.Tensor
    latents_std: torch.Tensor

    def __init__(self, wan_vae: WanVAE) -> None:
        super().__init__()
        self.vae = wan_vae
        self.register_buffer("latents_mean", torch.tensor(LATENTS_MEAN).view(1, 64, 1, 1), persistent=False)
        self.register_buffer("latents_std", torch.tensor(LATENTS_STD).view(1, 64, 1, 1), persistent=False)

    @classmethod
    def from_safetensors(cls, vae_path: Path, dtype: torch.dtype = torch.bfloat16) -> "QwenImageVAE":
        sd = load_file(str(vae_path), device="cpu")
        prefix = detect_key_prefix(sd.keys())
        if prefix is None:
            raise RuntimeError("Unrecognized VAE checkpoint format. " + describe_keys(sd.keys()))
        if prefix:
            logger.info("Stripping VAE key prefix: %r", prefix)
            sd = strip_key_prefix(sd, prefix)
        if is_diffusers_layout(sd.keys()):
            logger.info("Diffusers checkpoint layout detected: converting key names.")
            sd = convert_diffusers_keys(sd)

        head = sd["decoder.head.2.weight"]
        if head.ndim == 5 and head.shape[2] != 1:
            raise RuntimeError(
                f"Unexpected checkpoint: decoder.head.2.weight has shape {tuple(head.shape)}; "
                "expected temporal kernel size 1."
            )
        image_channels = int(head.shape[0])
        dim = int(sd["encoder.conv1.weight"].shape[0])
        dec_dim = int(sd["decoder.head.0.gamma"].shape[0])
        z_dim = int(sd["decoder.conv1.weight"].shape[1])
        logger.info("VAE config: dim=%d dec_dim=%d z_dim=%d image_channels=%d", dim, dec_dim, z_dim, image_channels)

        wan = WanVAE(dim=dim, dec_dim=dec_dim, z_dim=z_dim, image_channels=image_channels)
        target = wan.state_dict()
        for k, v in list(sd.items()):
            if k in target and v.ndim == target[k].ndim - 1:
                sd[k] = v.unsqueeze(2)  # 4D -> 5D (temporal kernel 1)
        # strict=True ensures any missing or unexpected key fails fast with a clear error.
        wan.load_state_dict(sd, strict=True)
        wan.to(device="cpu", dtype=dtype)
        wan.eval()
        return cls(wan)

    # --- Latent normalization (matches ComfyUI QwenImage21.process_in / process_out) ---

    def normalize_latents(self, mu: torch.Tensor) -> torch.Tensor:
        """Convert raw VAE latent into normalized latent expected by the DiT."""
        return (mu - self.latents_mean.to(mu)) / self.latents_std.to(mu)

    def denormalize_latents(self, z: torch.Tensor) -> torch.Tensor:
        """Convert normalized DiT latent back into raw latent expected by the VAE decoder."""
        return z * self.latents_std.to(z) + self.latents_mean.to(z)

    @torch.inference_mode()
    def encode_image(
        self,
        image: Image.Image,
        target_width: int,
        target_height: int,
        device: str,
        dtype: torch.dtype,
        normalize: bool = False,
    ) -> torch.Tensor:
        """Encode PIL RGB image -> latent [1, 64, H/16, W/16].

        normalize=False returns raw latent (for VAE roundtrip checks).
        normalize=True returns normalized latent (for DiT conditioning).
        """
        rgb_image = image.convert("RGB")
        if rgb_image.size != (target_width, target_height):
            rgb_image = rgb_image.resize((target_width, target_height), Image.Resampling.LANCZOS)
        rgb = (
            torch.from_numpy(np.array(rgb_image, dtype=np.float32))
            .permute(2, 0, 1)
            .unsqueeze(0)
            .to(device=device, dtype=dtype)
            / 127.5
            - 1.0
        )
        alpha = torch.ones_like(rgb[:, :1])  # opaque alpha channel (pad_channel_value=1.0 in ComfyUI)
        mu = self.vae.encode(torch.cat([rgb, alpha], dim=1))
        return self.normalize_latents(mu) if normalize else mu

    @torch.inference_mode()
    def decode_latents(self, latents: torch.Tensor, normalized: bool = False) -> Image.Image:
        """Decode latent [1, 64, h, w] -> PIL RGB image.

        Pass normalized=True when decoding DiT outputs so latents are denormalized first.
        """
        z = latents.to(dtype=next(self.vae.parameters()).dtype)
        if normalized:
            z = self.denormalize_latents(z)
        out = self.vae.decode(z)[:, :3].float()
        out = ((out.clamp(-1.0, 1.0) + 1.0) * 127.5).round().to(torch.uint8)
        return Image.fromarray(out[0].permute(1, 2, 0).cpu().numpy())