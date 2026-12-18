import json
import logging
import math
from pathlib import Path

from safetensors import safe_open
import torch
import torch.nn as nn
from torch.nn import functional

from app.config import settings

logger = logging.getLogger(__name__)

_HADAMARD_CACHE: dict[tuple[int, str, torch.dtype], torch.Tensor] = {}

# Real INT8 tensor-core matmul (W8A8, per-token activation scale), similar in spirit
# to ComfyUI's int8 kernels. Controlled by settings.FLUX3_INT8_MATMUL (app/config.py).
_int8_mm_ok = True


def int8_matmul_enabled() -> bool:
    return bool(settings.FLUX3_INT8_MATMUL) and _int8_mm_ok and hasattr(torch, "_int_mm")

def int8_mm_linear(
    x: torch.Tensor,
    weight_int8: torch.Tensor,
    weight_scale: torch.Tensor,
    orig_dtype: torch.dtype,
    out_features: int,
) -> torch.Tensor | None:
    """Run W8A8 matmul via torch._int_mm. Returns None when shapes are unsupported."""
    global _int8_mm_ok
    lead = x.shape[:-1]
    x2 = x.reshape(-1, x.shape[-1])
    if x2.shape[0] <= 16 or x2.shape[-1] % 8 != 0 or out_features % 8 != 0:
        return None
    try:
        x32 = x2.to(torch.float32, copy=True)
        sx = x32.abs().amax(dim=-1, keepdim=True).clamp_(min=1e-6).div_(127.0)
        xq = x32.div_(sx).round_().clamp_(-127, 127).to(torch.int8)
        del x32
        acc = torch._int_mm(xq, weight_int8.t())
    except (RuntimeError, NotImplementedError) as exc:
        logger.warning("torch._int_mm unavailable (%s); falling back to bf16 matmul.", exc)
        _int8_mm_ok = False
        return None

    out = acc.to(torch.float32)
    del acc
    out.mul_(sx)
    out.mul_(weight_scale.reshape(1, -1).to(device=out.device, dtype=torch.float32))
    return out.to(orig_dtype).reshape(*lead, out_features)

def _hadamard_matrix(
    size: int, device: torch.device, dtype: torch.dtype
) -> torch.Tensor:
    """Build normalized Regular Hadamard matrix matching comfy_kitchen.tensor.int8_utils._build_hadamard."""
    cache_key = (size, str(device), dtype)
    cached = _HADAMARD_CACHE.get(cache_key)
    if cached is not None:
        return cached

    if size < 4 or (size & (size - 1)) != 0 or math.log(size, 4) % 1 != 0:
        raise ValueError(f"Regular Hadamard size must be a power of 4, got {size}")

    h4 = torch.tensor(
        [[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]],
        dtype=torch.float32,
        device=device,
    )
    h = h4
    current_size = 4
    while current_size < size:
        h = torch.kron(h, h4)
        current_size *= 4

    h_norm = (h / math.sqrt(size)).to(dtype=dtype)
    _HADAMARD_CACHE[cache_key] = h_norm
    return h_norm


def apply_convrot(x: torch.Tensor, group_size: int = 256) -> torch.Tensor:
    """Apply block-wise Regular Hadamard rotation on the last dim (matches _rotate_activation)."""
    in_features = x.shape[-1]
    if group_size <= 1:
        return x
    if in_features % group_size != 0:
        raise ValueError(f"in_features {in_features} not divisible by group_size {group_size}")

    h = _hadamard_matrix(group_size, x.device, x.dtype)
    orig_shape = x.shape
    x_grouped = x.reshape(-1, in_features // group_size, group_size)
    rotated = torch.matmul(x_grouped, h)
    return rotated.reshape(orig_shape)


class _Int8QuantModuleBase(nn.Module):
    """Base module preserving INT8 weight and FP32 weight_scale dtypes across .to() calls."""

    weight: torch.Tensor
    weight_scale: torch.Tensor

    def _apply(self, fn, recurse: bool = True):
        w_dtype = self.weight.dtype
        scale = self.weight_scale
        super()._apply(fn, recurse=recurse)
        if self.weight.dtype != w_dtype:
            self.weight = self.weight.to(dtype=w_dtype)
        self.weight_scale = scale.to(device=self.weight.device)
        return self


class ConvRotInt8Linear(_Int8QuantModuleBase):
    """INT8 tensorwise/rowwise linear layer with ConvRot activation rotation."""

    bias: torch.Tensor | None
    use_int8_mm: bool = False

    def __init__(
        self,
        in_features: int,
        out_features: int,
        has_bias: bool = False,
        convrot: bool = True,
        group_size: int = 256,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.convrot = convrot
        self.group_size = group_size

        self.register_buffer(
            "weight",
            torch.empty((out_features, in_features), dtype=torch.int8),
        )
        self.register_buffer(
            "weight_scale",
            torch.ones((out_features, 1), dtype=torch.float32),
        )
        if has_bias:
            self.register_buffer(
                "bias",
                torch.zeros((out_features,), dtype=torch.bfloat16),
            )
        else:
            self.bias = None

    def _forward_int8(self, x: torch.Tensor, orig_dtype: torch.dtype) -> torch.Tensor | None:
        """W8A8 path using torch._int_mm. Returns None when it cannot be used."""
        out = int8_mm_linear(x, self.weight, self.weight_scale, orig_dtype, self.out_features)
        if out is None:
            return None
        if self.bias is not None:
            out = out + self.bias.to(orig_dtype)
        return out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        if self.convrot:
            x = apply_convrot(x, self.group_size)

        scale = self.weight_scale
        per_channel = scale.numel() in (1, self.out_features)

        if per_channel and self.use_int8_mm and x.is_cuda and int8_matmul_enabled():
            out = self._forward_int8(x, orig_dtype)
            if out is not None:
                return out

        if per_channel:
            # Per-output-channel scale commutes with the matmul, so we avoid
            # materializing a dequantized fp32 copy of the whole weight.
            # int8 values are exactly representable in bf16/fp16.
            out = functional.linear(x, self.weight.to(orig_dtype))
            out = out.to(torch.float32).mul_(
                scale.reshape(-1).to(device=out.device, dtype=torch.float32)
            ).to(orig_dtype)
            if self.bias is not None:
                out = out + self.bias.to(orig_dtype)
            return out

        # Generic fallback (unexpected scale layout): original dequantization path.
        w_dequant = self.weight.to(torch.float32) * scale.to(torch.float32)
        bias = self.bias.to(orig_dtype) if self.bias is not None else None
        out = functional.linear(x, w_dequant.to(orig_dtype), bias)
        del w_dequant
        return out


class ConvRotInt8Embedding(_Int8QuantModuleBase):
    """INT8 quantized embedding layer compatible with comfy_quant checkpoints."""

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        convrot: bool = True,
        group_size: int = 256,
    ) -> None:
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.convrot = convrot
        self.group_size = group_size
        self.register_buffer(
            "weight",
            torch.empty((num_embeddings, embedding_dim), dtype=torch.int8),
        )
        self.register_buffer(
            "weight_scale",
            torch.ones((num_embeddings, 1), dtype=torch.float32),
        )

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        emb_int8 = functional.embedding(input_ids, self.weight)
        out = emb_int8.to(torch.float32)
        if self.weight_scale.ndim >= 2 and self.weight_scale.shape[0] == self.num_embeddings:
            scale_view = self.weight_scale.reshape(self.num_embeddings, -1)
            out = out * functional.embedding(input_ids, scale_view).to(torch.float32)
        else:
            out = out * self.weight_scale.to(torch.float32)
        if self.convrot and self.group_size > 0:
            out = apply_convrot(out, self.group_size)
        return out.to(torch.bfloat16)


def enable_int8_matmul(model: nn.Module) -> int:
    """Turn on the W8A8 INT8 matmul path for every ConvRotInt8Linear of ``model``.

    No-op unless settings.FLUX3_INT8_MATMUL is True. Returns the number of layers
    switched.
    """
    if not int8_matmul_enabled():
        return 0
    count = 0
    for module in model.modules():
        if isinstance(module, ConvRotInt8Linear):
            module.use_int8_mm = True
            count += 1
    logger.info("INT8 tensor-core matmul enabled on %d layers.", count)
    return count


def load_comfy_quant_checkpoint(
    model: nn.Module,
    checkpoint_path: Path,
    device: str = "cpu",
    default_dtype: torch.dtype = torch.bfloat16,
) -> None:
    """Replace quantized modules using .comfy_quant descriptors and load weights."""
    with safe_open(str(checkpoint_path), framework="pt", device="cpu") as f:
        all_keys = set(f.keys())
        quant_configs: dict[str, dict] = {}

        for key in all_keys:
            if key.endswith(".comfy_quant"):
                prefix = key[: -len(".comfy_quant")]
                raw_bytes = bytes(f.get_tensor(key).tolist()).decode("utf-8")
                quant_configs[prefix] = json.loads(raw_bytes)

        for prefix, qcfg in quant_configs.items():
            parts = prefix.split(".")
            parent: object = model
            for part in parts[:-1]:
                if not hasattr(parent, part):
                    parent = None
                    break
                parent = getattr(parent, part)
            if parent is None or not hasattr(parent, parts[-1]):
                continue

            leaf_name = parts[-1]
            orig_mod = getattr(parent, leaf_name)
            convrot = bool(qcfg.get("convrot", False))
            group_size = int(qcfg.get("convrot_groupsize", 256))

            if isinstance(orig_mod, nn.Linear):
                setattr(
                    parent,
                    leaf_name,
                    ConvRotInt8Linear(
                        in_features=orig_mod.in_features,
                        out_features=orig_mod.out_features,
                        has_bias=orig_mod.bias is not None,
                        convrot=convrot,
                        group_size=group_size,
                    ),
                )
            elif isinstance(orig_mod, nn.Embedding):
                setattr(
                    parent,
                    leaf_name,
                    ConvRotInt8Embedding(
                        num_embeddings=orig_mod.num_embeddings,
                        embedding_dim=orig_mod.embedding_dim,
                        convrot=convrot,
                        group_size=group_size,
                    ),
                )

        model.to_empty(device="cpu")
        for mod in model.modules():
            reset_fn = getattr(mod, "reset_parameters", None)
            if callable(reset_fn) and not isinstance(
                mod, (ConvRotInt8Linear, ConvRotInt8Embedding)
            ):
                reset_fn()
            elif hasattr(mod, "scale") and isinstance(mod.scale, nn.Parameter):
                nn.init.ones_(mod.scale)

        model.to(dtype=default_dtype)

        state_dict: dict[str, torch.Tensor] = {}
        for key in all_keys:
            if key.endswith(".comfy_quant") or key.endswith(".comfy_attention.config"):
                continue
            tensor = f.get_tensor(key)
            if tensor.dtype not in (torch.int8, torch.uint8, torch.int32, torch.int64):
                if not key.endswith(".weight_scale"):
                    tensor = tensor.to(dtype=default_dtype)
            state_dict[key] = tensor

        for key, tensor in state_dict.items():
            if key.endswith(".weight_scale"):
                parts = key.split(".")
                target: object = model
                for part in parts[:-1]:
                    if not hasattr(target, part):
                        target = None
                        break
                    target = getattr(target, part)
                if isinstance(target, nn.Module) and hasattr(target, "weight_scale"):
                    target.register_buffer(
                        "weight_scale",
                        torch.empty_like(tensor, device="cpu"),
                    )

        missing, unexpected = model.load_state_dict(
            state_dict, strict=False, assign=True
        )
        if missing:
            logger.warning(
                "Missing keys loading %s (%d): %s",
                checkpoint_path.name,
                len(missing),
                missing[:15],
            )
        if unexpected:
            logger.warning(
                "Unexpected keys loading %s (%d): %s",
                checkpoint_path.name,
                len(unexpected),
                unexpected[:15],
            )

        model.to(device=device, dtype=default_dtype)
        model.eval()