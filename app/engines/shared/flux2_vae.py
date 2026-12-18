import importlib
import logging
from pathlib import Path
from typing import Any

from safetensors.torch import load_file
import torch

from app.config import settings

logger = logging.getLogger(__name__)


from einops import rearrange
import numpy as np
from PIL import Image


def flux2_vae_dtype(vae: Any) -> torch.dtype:
    params = list(vae.parameters())
    return params[0].dtype if params else torch.float32


def encode_flux2_latent(
    vae: Any,
    image: Image.Image,
    device: str,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Encode an RGB PIL image into a normalized 128-channel FLUX.2 latent [1, 128, H/16, W/16]."""
    arr = (
        torch.from_numpy(np.array(image.convert("RGB"), dtype=np.float32))
        .permute(2, 0, 1)
        .unsqueeze(0)
        .to(device=device, dtype=flux2_vae_dtype(vae))
        / 127.5
        - 1.0
    )
    lat = vae.encode(arr)
    if hasattr(lat, "latent_dist"):
        lat = lat.latent_dist.mode()
    if lat.shape[1] == 32:
        lat = rearrange(lat, "b c (h ph) (w pw) -> b (c ph pw) h w", ph=2, pw=2)
    stats = flux2_bn_stats(vae, device)
    if stats is not None:
        mean, std = stats
        lat = (lat.float() - mean) / std
    return lat.to(dtype=dtype)


def decode_flux2_latents(
    vae: Any,
    latents: torch.Tensor,
    device: str,
) -> Image.Image:
    """Decode a normalized 128-channel FLUX.2 latent into an RGB PIL image."""
    z = latents.float()
    stats = flux2_bn_stats(vae, device)
    if stats is not None:
        mean, std = stats
        z = z * std + mean
    if z.shape[1] == 128 and hasattr(vae, "post_quant_conv"):
        z = rearrange(z, "b (c ph pw) h w -> b c (h ph) (w pw)", ph=2, pw=2)
    decoded = vae.decode(z.to(flux2_vae_dtype(vae)))
    if hasattr(decoded, "sample"):
        decoded = decoded.sample
    if not bool(torch.isfinite(decoded).all()):
        logger.warning(
            "VAE produced non-finite values (the image may be black). "
            "Set FLUX3_VAE_DTYPE = \"fp32\" in app/config.py and restart the service."
        )
    decoded = ((decoded.float().clamp(-1.0, 1.0) + 1.0) * 127.5).round().to(torch.uint8)
    return Image.fromarray(decoded[0].permute(1, 2, 0).cpu().numpy())

def flux2_bn_stats(vae: Any, device: str) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Return (mean, std) tensors from a FLUX.2 VAE batch-norm layer, or None."""
    bn = getattr(vae, "bn", None)
    if bn is None:
        return None
    mean = bn.running_mean.view(1, -1, 1, 1).to(device=device, dtype=torch.float32)
    std = torch.sqrt(
        bn.running_var.view(1, -1, 1, 1).to(device=device, dtype=torch.float32)
        + getattr(bn, "eps", 1e-4)
    )
    return mean, std


def _convert_comfy_flux2_vae_to_diffusers(
    sd: dict[str, torch.Tensor],
    target_keys: set[str],
) -> dict[str, torch.Tensor]:
    if any(k.startswith("encoder.down_blocks.") for k in sd):
        return sd

    conv_map: list[tuple[str, str]] = [
        ("nin_shortcut", "conv_shortcut"),
        ("norm_out", "conv_norm_out"),
        ("mid.attn_1.", "mid_block.attentions.0."),
        ("encoder.quant_conv.", "quant_conv."),
        ("decoder.post_quant_conv.", "post_quant_conv."),
    ]
    for i in range(4):
        for j in range(2):
            conv_map.append(
                (
                    f"encoder.down.{i}.block.{j}.",
                    f"encoder.down_blocks.{i}.resnets.{j}.",
                )
            )
        if i < 3:
            conv_map.append(
                (f"down.{i}.downsample.", f"down_blocks.{i}.downsamplers.0.")
            )
            conv_map.append(
                (f"up.{3 - i}.upsample.", f"up_blocks.{i}.upsamplers.0.")
            )
        for j in range(3):
            conv_map.append(
                (
                    f"decoder.up.{3 - i}.block.{j}.",
                    f"decoder.up_blocks.{i}.resnets.{j}.",
                )
            )
    for i in range(2):
        conv_map.append((f"mid.block_{i + 1}.", f"mid_block.resnets.{i}."))

    attn_suffix_map: tuple[tuple[str, str], ...] = (
        ("norm.", "group_norm."),
        ("q.", "to_q."),
        ("k.", "to_k."),
        ("v.", "to_v."),
        ("proj_out.", "to_out.0."),
    )

    converted: dict[str, torch.Tensor] = {}
    for orig_key, tensor in sd.items():
        new_key = orig_key
        for sd_part, hf_part in conv_map:
            new_key = new_key.replace(sd_part, hf_part)

        marker = "mid_block.attentions.0."
        if marker in new_key:
            prefix, suffix = new_key.split(marker, 1)
            for sd_part, hf_part in attn_suffix_map:
                if suffix.startswith(sd_part):
                    suffix = hf_part + suffix[len(sd_part):]
                    break
            new_key = prefix + marker + suffix

            if new_key.endswith(".weight") and any(
                tag in new_key for tag in (".to_q.", ".to_k.", ".to_v.", ".to_out.0.")
            ):
                if tensor.ndim == 4 and tensor.shape[-2:] == (1, 1):
                    tensor = tensor.squeeze(-1).squeeze(-1)

        if new_key in target_keys:
            converted[new_key] = tensor

    return converted


def load_flux2_vae(vae_path: Path, device: str, dtype: torch.dtype | None = None) -> Any:
    """Load the FLUX 2 VAE checkpoint with ComfyUI-to-Diffusers key conversion."""
    diffusers_mod = importlib.import_module("diffusers")
    vae_cls = getattr(
        diffusers_mod,
        "AutoencoderKLFlux2",
        diffusers_mod.AutoencoderKL,
    )
    vae = vae_cls()
    raw_vae_sd = {
        k: v.to(dtype=torch.float32) if v.is_floating_point() else v
        for k, v in load_file(str(vae_path), device="cpu").items()
    }
    vae_sd = _convert_comfy_flux2_vae_to_diffusers(
        raw_vae_sd, set(vae.state_dict().keys())
    )
    missing, unexpected = vae.load_state_dict(
        vae_sd, strict=False, assign=True
    )
    if missing or unexpected:
        logger.warning(
            "FLUX 2 VAE state_dict mismatch: missing=%s unexpected=%s",
            missing,
            unexpected,
        )
    if dtype is None:
        dtype = {
            "fp16": torch.float16,
            "bf16": torch.bfloat16,
            "fp32": torch.float32,
        }.get(str(settings.FLUX3_VAE_DTYPE).strip().lower(), torch.float16)
    if device != "cuda":
        dtype = torch.float32
    vae.to(device="cpu", dtype=dtype)
    if hasattr(vae, "bn"):
        vae.bn.float()
    vae.eval()
    logger.info("FLUX 2 VAE dtype: %s", dtype)
    return vae