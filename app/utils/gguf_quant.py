import logging
from pathlib import Path
from typing import Any

from gguf import GGMLQuantizationType, GGUFReader
import numpy as np
import torch
import torch.nn as nn
from torch.nn import functional

logger = logging.getLogger(__name__)

# Lookup table for IQ4_XS (16 non-linear quantization values)
_IQ4_NL_VALUES = torch.tensor(
    [
        -127, -104, -83, -65, -49, -35, -22, -10,
        1, 13, 25, 38, 53, 69, 89, 113,
    ],
    dtype=torch.float32,
)


def _dequantize_q8_0(raw: torch.Tensor, num_elements: int) -> torch.Tensor:
    # Block size: 32 elements -> 2 bytes (fp16 scale) + 32 bytes (int8) = 34 bytes
    n_blocks = num_elements // 32
    blocks = raw[: n_blocks * 34].view(n_blocks, 34)
    d = blocks[:, :2].contiguous().view(torch.float16).to(torch.float32)  # [n_blocks, 1]
    qs = blocks[:, 2:].view(torch.int8).to(torch.float32)  # [n_blocks, 32]
    return (d * qs).reshape(num_elements)


def _dequantize_q4_k(raw: torch.Tensor, num_elements: int) -> torch.Tensor:
    # Super-block size: 256 elements -> 144 bytes
    # [d: fp16 (2B), dmin: fp16 (2B), scales: 12B, qs: 128B]
    n_blocks = num_elements // 256
    blocks = raw[: n_blocks * 144].view(n_blocks, 144)

    d = blocks[:, 0:2].contiguous().view(torch.float16).to(torch.float32)
    dmin = blocks[:, 2:4].contiguous().view(torch.float16).to(torch.float32)
    sc = blocks[:, 4:16].to(torch.int32)
    qs = blocks[:, 16:144]

    # Unpack 8 6-bit scales and 8 6-bit mins from 12 bytes
    scales = torch.empty((n_blocks, 8), dtype=torch.float32, device=raw.device)
    mins = torch.empty((n_blocks, 8), dtype=torch.float32, device=raw.device)

    scales[:, 0:4] = (sc[:, 0:4] & 0x3F).to(torch.float32)
    mins[:, 0:4] = (sc[:, 4:8] & 0x3F).to(torch.float32)
    scales[:, 4:8] = ((sc[:, 8:12] & 0x0F) | ((sc[:, 0:4] >> 6) << 4)).to(torch.float32)
    mins[:, 4:8] = ((sc[:, 8:12] >> 4) | ((sc[:, 4:8] >> 6) << 4)).to(torch.float32)

    dl = d * scales  # [n_blocks, 8]
    ml = dmin * mins  # [n_blocks, 8]

    # 4 chunks of 64 elements (each chunk uses 32 bytes: low nibbles -> 32 elems, high nibbles -> 32 elems)
    qs_chunks = qs.view(n_blocks, 4, 32)
    q_low = (qs_chunks & 0x0F).to(torch.float32)
    q_high = (qs_chunks >> 4).to(torch.float32)

    # Interleave pairs of sub-blocks [n_blocks, 4, 2, 32] -> [n_blocks, 8, 32]
    q_sub = torch.stack([q_low, q_high], dim=2).view(n_blocks, 8, 32)
    out = dl.unsqueeze(-1) * q_sub - ml.unsqueeze(-1)
    return out.reshape(num_elements)


def _dequantize_q5_k(raw: torch.Tensor, num_elements: int) -> torch.Tensor:
    # Super-block size: 256 elements -> 176 bytes
    # [d: fp16 (2B), dmin: fp16 (2B), scales: 12B, qh: 32B, qs: 128B]
    n_blocks = num_elements // 256
    blocks = raw[: n_blocks * 176].view(n_blocks, 176)

    d = blocks[:, 0:2].contiguous().view(torch.float16).to(torch.float32)
    dmin = blocks[:, 2:4].contiguous().view(torch.float16).to(torch.float32)
    sc = blocks[:, 4:16].to(torch.int32)
    qh = blocks[:, 16:48]
    qs = blocks[:, 48:176]

    scales = torch.empty((n_blocks, 8), dtype=torch.float32, device=raw.device)
    mins = torch.empty((n_blocks, 8), dtype=torch.float32, device=raw.device)

    scales[:, 0:4] = (sc[:, 0:4] & 0x3F).to(torch.float32)
    mins[:, 0:4] = (sc[:, 4:8] & 0x3F).to(torch.float32)
    scales[:, 4:8] = ((sc[:, 8:12] & 0x0F) | ((sc[:, 0:4] >> 6) << 4)).to(torch.float32)
    mins[:, 4:8] = ((sc[:, 8:12] >> 4) | ((sc[:, 4:8] >> 6) << 4)).to(torch.float32)

    dl = d * scales  # [n_blocks, 8]
    ml = dmin * mins  # [n_blocks, 8]

    qs_chunks = qs.view(n_blocks, 4, 32)
    q_low = (qs_chunks & 0x0F).to(torch.int32)
    q_high = (qs_chunks >> 4).to(torch.int32)

    # Extract 5th bit from qh [n_blocks, 32] (bits 0..7 correspond to sub-blocks 0..7)
    bit_indices = torch.arange(8, device=raw.device, dtype=torch.int32).view(1, 8, 1)
    high_bits = ((qh.unsqueeze(1).to(torch.int32) >> bit_indices) & 1) << 4  # [n_blocks, 8, 32]

    q_sub = (torch.stack([q_low, q_high], dim=2).view(n_blocks, 8, 32) | high_bits).to(
        torch.float32
    )
    out = dl.unsqueeze(-1) * q_sub - ml.unsqueeze(-1)
    return out.reshape(num_elements)


def _dequantize_q6_k(raw: torch.Tensor, num_elements: int) -> torch.Tensor:
    # Super-block size: 256 elements -> 210 bytes
    # [ql: 128B, qh: 64B, scales: 16B (int8), d: fp16 (2B)]
    n_blocks = num_elements // 256
    blocks = raw[: n_blocks * 210].view(n_blocks, 210)

    ql = blocks[:, 0:128].view(n_blocks, 2, 64).to(torch.int32)
    qh = blocks[:, 128:192].view(n_blocks, 2, 32).to(torch.int32)
    scales = blocks[:, 192:208].view(torch.int8).to(torch.float32).view(n_blocks, 16, 1)
    d = blocks[:, 208:210].contiguous().view(torch.float16).to(torch.float32).view(n_blocks, 1, 1)

    ql_0 = ql[:, :, 0:32]
    ql_1 = ql[:, :, 32:64]

    q1 = (ql_0 & 0x0F) | (((qh >> 0) & 0x03) << 4)
    q2 = (ql_1 & 0x0F) | (((qh >> 2) & 0x03) << 4)
    q3 = (ql_0 >> 4) | (((qh >> 4) & 0x03) << 4)
    q4 = (ql_1 >> 4) | (((qh >> 6) & 0x03) << 4)

    # [n_blocks, 2, 4, 32] -> [n_blocks, 16, 16]
    q_all = (torch.stack([q1, q2, q3, q4], dim=2).reshape(n_blocks, 16, 16) - 32).to(
        torch.float32
    )
    out = (d * scales) * q_all
    return out.reshape(num_elements)


def _dequantize_iq4_xs(raw: torch.Tensor, num_elements: int) -> torch.Tensor:
    # Super-block size: 256 elements -> 136 bytes
    # [d: fp16 (2B), scales_h: uint16 (2B), scales_l: 4B, qs: 128B]
    n_blocks = num_elements // 256
    blocks = raw[: n_blocks * 136].view(n_blocks, 136)

    d = blocks[:, 0:2].contiguous().view(torch.float16).to(torch.float32)
    scales_h = blocks[:, 2:4].contiguous().view(torch.uint16).to(torch.int32)
    scales_l = blocks[:, 4:8].to(torch.int32)
    qs = blocks[:, 8:136].view(n_blocks, 8, 16)

    # Unpack 8 6-bit scales (offset by -32) keeping shape [n_blocks, 8]
    idx = torch.arange(8, device=raw.device, dtype=torch.long)
    low_4 = (scales_l[:, idx // 2] >> ((idx % 2) * 4).to(torch.int32)) & 0x0F
    high_2 = ((scales_h >> (idx * 2).to(torch.int32)) & 0x03) << 4
    ls = (low_4 | high_2) - 32
    dl = d * ls.to(torch.float32)  # [n_blocks, 8]

    # Each sub-block of 32 elements uses 16 bytes: low nibbles -> 0..15, high nibbles -> 16..31
    idx_low = (qs & 0x0F).to(torch.long)
    idx_high = (qs >> 4).to(torch.long)
    indices = torch.cat([idx_low, idx_high], dim=-1)  # [n_blocks, 8, 32]

    lut = _IQ4_NL_VALUES.to(device=raw.device)
    values = lut[indices]
    out = dl.unsqueeze(-1) * values
    return out.reshape(num_elements)


def dequantize_gguf_tensor(
    raw_bytes: torch.Tensor,
    shape: tuple[int, ...],
    qtype: GGMLQuantizationType,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Dequantize a raw uint8 GGUF buffer into a PyTorch tensor of the requested dtype."""
    num_elements = 1
    for dim in shape:
        num_elements *= dim

    if qtype == GGMLQuantizationType.F32:
        t = raw_bytes.contiguous().view(torch.float32).reshape(shape)
    elif qtype == GGMLQuantizationType.F16:
        t = raw_bytes.contiguous().view(torch.float16).reshape(shape)
    elif qtype == GGMLQuantizationType.BF16:
        t = raw_bytes.contiguous().view(torch.bfloat16).reshape(shape)
    elif qtype == GGMLQuantizationType.Q8_0:
        t = _dequantize_q8_0(raw_bytes, num_elements).reshape(shape)
    elif qtype == GGMLQuantizationType.Q4_K:
        t = _dequantize_q4_k(raw_bytes, num_elements).reshape(shape)
    elif qtype == GGMLQuantizationType.Q5_K:
        t = _dequantize_q5_k(raw_bytes, num_elements).reshape(shape)
    elif qtype == GGMLQuantizationType.Q6_K:
        t = _dequantize_q6_k(raw_bytes, num_elements).reshape(shape)
    elif qtype == GGMLQuantizationType.IQ4_XS:
        t = _dequantize_iq4_xs(raw_bytes, num_elements).reshape(shape)
    else:
        raise NotImplementedError(f"Unsupported GGUF quantization type: {qtype.name}")

    return t.to(dtype=dtype)


class _GGUFQuantModuleBase(nn.Module):
    """Preserves raw uint8 quantized payload across .to(device, dtype) transitions."""

    q_weight: torch.Tensor

    def _apply(self, fn: Any, recurse: bool = True) -> "_GGUFQuantModuleBase":
        q_dtype = self.q_weight.dtype
        super()._apply(fn, recurse=recurse)
        if self.q_weight.dtype != q_dtype:
            self.q_weight = self.q_weight.to(dtype=q_dtype)
        return self


class GGUFLinear(_GGUFQuantModuleBase):
    """Memory-efficient Linear layer storing GGUF quantized bytes and dequantizing on-the-fly."""

    bias: torch.Tensor | None

    def __init__(
        self,
        in_features: int,
        out_features: int,
        has_bias: bool = False,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.qtype: GGMLQuantizationType = GGMLQuantizationType.F32
        self.register_buffer("q_weight", torch.empty(0, dtype=torch.uint8))
        if has_bias:
            self.register_buffer(
                "bias", torch.zeros((out_features,), dtype=torch.float32)
            )
        else:
            self.bias = None

    def set_quantized_weight(
        self, raw_bytes: torch.Tensor, qtype: GGMLQuantizationType
    ) -> None:
        self.qtype = qtype
        self.register_buffer("q_weight", raw_bytes.contiguous())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = dequantize_gguf_tensor(
            self.q_weight,
            (self.out_features, self.in_features),
            self.qtype,
            dtype=x.dtype,
        )
        bias = self.bias.to(dtype=x.dtype) if self.bias is not None else None
        out = functional.linear(x, w, bias)
        del w
        return out


class GGUFEmbedding(_GGUFQuantModuleBase):
    """Memory-efficient Embedding layer dequantizing only requested token rows."""

    def __init__(self, num_embeddings: int, embedding_dim: int) -> None:
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.qtype: GGMLQuantizationType = GGMLQuantizationType.F32
        self.register_buffer("q_weight", torch.empty(0, dtype=torch.uint8))

    def set_quantized_weight(
        self, raw_bytes: torch.Tensor, qtype: GGMLQuantizationType
    ) -> None:
        self.qtype = qtype
        self.register_buffer("q_weight", raw_bytes.contiguous())

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        # Slice only the rows needed for input_ids before dequantizing
        flat_ids = input_ids.reshape(-1)
        row_bytes = self.q_weight.numel() // self.num_embeddings
        weight_rows = self.q_weight.view(self.num_embeddings, row_bytes)
        selected_bytes = weight_rows.index_select(0, flat_ids).reshape(-1)

        selected_weights = dequantize_gguf_tensor(
            selected_bytes,
            (flat_ids.numel(), self.embedding_dim),
            self.qtype,
            dtype=torch.bfloat16,
        )
        return selected_weights.view(*input_ids.shape, self.embedding_dim)


def read_gguf_tensors(gguf_path: Path) -> dict[str, tuple[torch.Tensor, tuple[int, ...], GGMLQuantizationType]]:
    """Read all tensors from a GGUF file as zero-copy uint8 buffers + reversed PyTorch shapes."""
    reader = GGUFReader(str(gguf_path), mode="r")
    tensors: dict[str, tuple[torch.Tensor, tuple[int, ...], GGMLQuantizationType]] = {}
    for t in reader.tensors:
        # GGUF stores dimensions in reverse order compared to PyTorch [in, out] -> [out, in]
        pt_shape = tuple(int(d) for d in reversed(t.shape))
        raw_np = np.frombuffer(t.data, dtype=np.uint8).copy()
        tensors[t.name] = (torch.from_numpy(raw_np), pt_shape, t.tensor_type)
    return tensors