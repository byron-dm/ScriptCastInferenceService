import json
import logging
from pathlib import Path
from typing import Any

from safetensors import safe_open
import torch
import torch.nn as nn
from torch.nn import functional

from app.utils.quant.convrot_quant import (
    ConvRotInt8Linear,
    apply_convrot,
    int8_matmul_enabled,
    int8_mm_linear,
)

logger = logging.getLogger(__name__)

_SUPPORTED_BITS = (3, 4, 5, 6)


def _resolve_module(root: nn.Module, dotted_path: str) -> nn.Module | None:
    target: object = root
    for part in dotted_path.split("."):
        if not hasattr(target, part):
            return None
        target = getattr(target, part)
    return target if isinstance(target, nn.Module) else None


def _read_comfy_quant_configs(f: Any, all_keys: set[str]) -> dict[str, dict[str, Any]]:
    configs: dict[str, dict[str, Any]] = {}
    meta = f.metadata() or {}
    raw_qmeta = meta.get("_quantization_metadata")
    if isinstance(raw_qmeta, str):
        parsed = json.loads(raw_qmeta)
        layers_meta = parsed.get("layers", {}) if isinstance(parsed, dict) else {}
        if isinstance(layers_meta, dict):
            configs.update(layers_meta)
    for key in all_keys:
        if key.endswith(".comfy_quant"):
            prefix = key[: -len(".comfy_quant")]
            configs[prefix] = json.loads(bytes(f.get_tensor(key).tolist()).decode("utf-8"))
    return configs


def unpack_w4a8_codes(qdata: torch.Tensor, k: int, bits: int) -> torch.Tensor:
    """Unpack bit-plane INT8 storage [N, K*bits/8] into integer codes [N, K]."""
    n = qdata.shape[0]
    raw = qdata.view(torch.uint8)
    if bits == 4:
        return torch.stack((raw & 0x0F, (raw >> 4) & 0x0F), dim=-1).reshape(n, k).to(torch.long)

    if bits == 6:
        nibble = raw[:, : k // 2]
        top2 = raw[:, k // 2 : (3 * k) // 4]
        lo4 = torch.stack((nibble & 0x0F, (nibble >> 4) & 0x0F), dim=-1).reshape(n, k)
        hi2 = torch.stack([(top2 >> (2 * i)) & 0x03 for i in range(4)], dim=-1).reshape(n, k)
        return (lo4 | (hi2 << 4)).to(torch.long)

    if bits == 5:
        nibble = raw[:, : k // 2]
        top1 = raw[:, k // 2 : (5 * k) // 8]
        lo4 = torch.stack((nibble & 0x0F, (nibble >> 4) & 0x0F), dim=-1).reshape(n, k)
        hi1 = torch.stack([(top1 >> b) & 0x01 for b in range(8)], dim=-1).reshape(n, k)
        return (lo4 | (hi1 << 4)).to(torch.long)

    if bits == 3:
        lo2_plane = raw[:, : k // 4]
        top1 = raw[:, k // 4 : (3 * k) // 8]
        lo2 = torch.stack([(lo2_plane >> (2 * i)) & 0x03 for i in range(4)], dim=-1).reshape(n, k)
        hi1 = torch.stack([(top1 >> b) & 0x01 for b in range(8)], dim=-1).reshape(n, k)
        return (lo2 | (hi1 << 2)).to(torch.long)

    raise ValueError(f"Unsupported W4A8 bit width: {bits}. Expected one of {_SUPPORTED_BITS}.")


def infer_w4a8_geometry(qdata: torch.Tensor, s_rel: torch.Tensor, group_size: int) -> tuple[int, int, int]:
    """Infer and validate (N, K, bits) from packed qdata and group scale shape."""
    n, cols = qdata.shape
    k = s_rel.shape[1] * group_size
    bits = (cols * 8) // k if k > 0 else 0
    if k <= 0 or bits not in _SUPPORTED_BITS or k * bits != cols * 8:
        raise ValueError(f"Packed row width {cols} does not match K={k} at 3, 4, 5, or 6 bits.")
    return n, k, bits


def dequant_w4a8_to_int8(
    qdata: torch.Tensor,
    s_rel: torch.Tensor,
    codebook: torch.Tensor | None,
    group_size: int,
) -> torch.Tensor:
    """Decode grouped W3/W4/W5/W6 storage onto the signed INT8 grid [N, K]."""
    n, k, bits = infer_w4a8_geometry(qdata, s_rel, group_size)
    groups = k // group_size
    codes = unpack_w4a8_codes(qdata, k, bits)
    if codebook is not None:
        values = codebook.to(device=qdata.device, dtype=torch.float32)[codes]
    else:
        values = codes.float() - float(1 << (bits - 1))
    values = values.view(n, groups, group_size) * s_rel.float().unsqueeze(-1)
    return values.view(n, k).round_().clamp_(-127, 127).to(torch.int8)


class AsymW4A8Int8Linear(nn.Module):
    """Portable PyTorch linear layer for grouped W3A8/W4A8/W5A8/W6A8 ConvRot weights."""

    bias: torch.Tensor | None
    correction: torch.Tensor | None
    codebook: torch.Tensor | None

    def __init__(
        self,
        in_features: int,
        out_features: int,
        has_bias: bool = False,
        group_size: int = 16,
        convrot_groupsize: int = 256,
        bits: int = 4,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.group_size = group_size
        self.convrot_groupsize = convrot_groupsize
        self.bits = bits

        packed_cols = (in_features * bits) // 8
        groups = in_features // group_size
        self.register_buffer("weight", torch.empty((out_features, packed_cols), dtype=torch.int8))
        self.register_buffer("weight_s_rel", torch.ones((out_features, groups), dtype=torch.float8_e4m3fn))
        self.register_buffer("weight_s_channel", torch.ones((out_features,), dtype=torch.float32))
        self.register_buffer("correction", None)
        self.register_buffer("codebook", None)
        if has_bias:
            self.register_buffer("bias", torch.zeros((out_features,), dtype=torch.bfloat16))
        else:
            self.bias = None

    def _apply(self, fn: Any, recurse: bool = True) -> "AsymW4A8Int8Linear":
        w_dtype = self.weight.dtype
        s_rel_dtype = self.weight_s_rel.dtype
        s_ch_dtype = self.weight_s_channel.dtype
        super()._apply(fn, recurse=recurse)
        if self.weight.dtype != w_dtype:
            self.weight = self.weight.to(dtype=w_dtype)
        if self.weight_s_rel.dtype != s_rel_dtype:
            self.weight_s_rel = self.weight_s_rel.to(dtype=s_rel_dtype)
        if self.weight_s_channel.dtype != s_ch_dtype:
            self.weight_s_channel = self.weight_s_channel.to(dtype=s_ch_dtype)
        return self

    def _add_bias(self, out: torch.Tensor, orig_dtype: torch.dtype) -> torch.Tensor:
        if self.bias is not None:
            return out + self.bias.to(orig_dtype)
        return out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        int8_w = dequant_w4a8_to_int8(
            self.weight, self.weight_s_rel, self.codebook, self.group_size
        )

        if self.correction is not None:
            n, k = int8_w.shape
            groups = k // self.group_size
            w_rot = int8_w.float().view(n, groups, self.group_size)
            w_rot = w_rot * self.weight_s_channel.float().view(n, 1, 1)
            w_rot = w_rot + self.correction.t().unsqueeze(-1).float()
            w_phys = apply_convrot(w_rot.view(n, k), self.convrot_groupsize).to(orig_dtype)
            bias = self.bias.to(orig_dtype) if self.bias is not None else None
            out = functional.linear(x, w_phys, bias)
            del int8_w, w_rot, w_phys
            return out

        x_rot = apply_convrot(x, self.convrot_groupsize)
        if x_rot.is_cuda and int8_matmul_enabled():
            out = int8_mm_linear(
                x_rot, int8_w, self.weight_s_channel, orig_dtype, self.out_features
            )
            if out is not None:
                del int8_w
                return self._add_bias(out, orig_dtype)

        out = functional.linear(x_rot, int8_w.to(orig_dtype))
        out = out.to(torch.float32).mul_(
            self.weight_s_channel.reshape(-1).to(device=out.device, dtype=torch.float32)
        ).to(orig_dtype)
        del int8_w
        return self._add_bias(out, orig_dtype)


def load_w4a8_quant_checkpoint(
    model: nn.Module,
    checkpoint_path: Path,
    device: str = "cpu",
    default_dtype: torch.dtype = torch.bfloat16,
) -> None:
    """Replace quantized Linear modules using .comfy_quant metadata or scale keys and load weights."""
    with safe_open(str(checkpoint_path), framework="pt", device="cpu") as f:
        all_keys = set(f.keys())
        quant_configs = _read_comfy_quant_configs(f, all_keys)

        w4a8_prefixes = {
            k[: -len(".weight_s_rel")] for k in all_keys if k.endswith(".weight_s_rel")
        }
        int8_prefixes = {
            k[: -len(".weight_scale")] for k in all_keys if k.endswith(".weight_scale")
        }
        all_prefixes = w4a8_prefixes | int8_prefixes | set(quant_configs.keys())

        for prefix in sorted(all_prefixes):
            parent_path, _, leaf_name = prefix.rpartition(".")
            parent = _resolve_module(model, parent_path) if parent_path else model
            if parent is None or not hasattr(parent, leaf_name):
                continue
            orig_mod = getattr(parent, leaf_name)
            if not isinstance(orig_mod, nn.Linear):
                continue

            qcfg = quant_configs.get(prefix, {})
            raw_convrot = qcfg.get("convrot_groupsize")
            convrot_groupsize = int(raw_convrot) if raw_convrot is not None else 256

            if prefix in w4a8_prefixes:
                s_rel_key = f"{prefix}.weight_s_rel"
                w_shape = f.get_slice(f"{prefix}.weight").get_shape()
                s_shape = f.get_slice(s_rel_key).get_shape()
                in_features = orig_mod.in_features
                raw_group_size = qcfg.get("group_size")
                group_size = int(raw_group_size) if raw_group_size is not None else in_features // s_shape[1]
                bits = (w_shape[1] * 8) // in_features
                setattr(
                    parent,
                    leaf_name,
                    AsymW4A8Int8Linear(
                        in_features=in_features,
                        out_features=orig_mod.out_features,
                        has_bias=orig_mod.bias is not None,
                        group_size=group_size,
                        convrot_groupsize=convrot_groupsize,
                        bits=bits,
                    ),
                )
            elif prefix in int8_prefixes:
                setattr(
                    parent,
                    leaf_name,
                    ConvRotInt8Linear(
                        in_features=orig_mod.in_features,
                        out_features=orig_mod.out_features,
                        has_bias=orig_mod.bias is not None,
                        convrot=bool(qcfg.get("convrot", False)),
                        group_size=convrot_groupsize,
                    ),
                )

        model.to_empty(device="cpu")
        for mod in model.modules():
            if isinstance(mod, (AsymW4A8Int8Linear, ConvRotInt8Linear)):
                continue
            reset_fn = getattr(mod, "reset_parameters", None)
            if callable(reset_fn):
                reset_fn()
        model.to(dtype=default_dtype)

        state_dict: dict[str, torch.Tensor] = {}
        extra_suffixes = (
            (".weight_correction", "correction"),
            (".weight_codebook", "codebook"),
            (".weight_s_rel", "weight_s_rel"),
            (".weight_s_channel", "weight_s_channel"),
            (".weight_scale", "weight_scale"),
        )
        for key in all_keys:
            if key.endswith((".comfy_quant", ".comfy_attention.config")):
                continue
            tensor = f.get_tensor(key)
            if key.endswith(tuple(s for s, _ in extra_suffixes)):
                for suffix, attr in extra_suffixes:
                    if key.endswith(suffix):
                        target = _resolve_module(model, key[: -len(suffix)])
                        if isinstance(target, (AsymW4A8Int8Linear, ConvRotInt8Linear)):
                            target.register_buffer(attr, tensor)
                        break
            elif tensor.dtype not in (torch.int8, torch.uint8, torch.int32, torch.int64):
                state_dict[key] = tensor.to(dtype=default_dtype)
            else:
                state_dict[key] = tensor

        missing, unexpected = model.load_state_dict(state_dict, strict=False, assign=True)
        if missing:
            logger.warning("Missing keys loading %s (%d): %s", checkpoint_path.name, len(missing), missing[:15])
        if unexpected:
            logger.warning("Unexpected keys loading %s (%d): %s", checkpoint_path.name, len(unexpected), unexpected[:15])

        model.to(device=device, dtype=default_dtype)
        model.eval()