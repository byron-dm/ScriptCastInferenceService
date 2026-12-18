import logging
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from torch.nn import functional
from transformers import AutoTokenizer

from app.utils.quant.gguf_quant import (
    GGUFEmbedding,
    GGUFLinear,
    dequantize_gguf_tensor,
    read_gguf_tensors,
)

logger = logging.getLogger(__name__)


class _Qwen3VLTokenizerWrapper:
    """Official Qwen3-VL tokenizer via HuggingFace transformers matching ComfyUI QwenImage21Tokenizer."""

    TOKENIZER_ID = "Qwen/Qwen3-VL-8B-Instruct"
    IM_START_ID = 151644
    VISION_START_ID = 151652
    IMAGE_PAD_ID = 151655
    VISION_END_ID = 151653

    def __init__(self) -> None:
        try:
            self._tok: Any = AutoTokenizer.from_pretrained(
                self.TOKENIZER_ID,
                local_files_only=True,
            )
        except OSError:
            self._tok = AutoTokenizer.from_pretrained(self.TOKENIZER_ID)

    def encode_text(self, text: str) -> list[int]:
        """Encode plain text into token IDs without special tokens."""
        if not text:
            return []
        return list(self._tok.encode(text, add_special_tokens=False))

    def encode_multimodal(
        self, prompt: str, image_token_counts: list[int]
    ) -> tuple[list[int], list[tuple[int, int]], int]:
        """Build Qwen-Image 2.1 token sequence matching ComfyUI qwen_image21.py (T2I_TEMPLATE)."""
        system_turn = "<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n"
        ids = self.encode_text(system_turn)

        second_im_start = len(ids)
        ids.extend(self.encode_text("<|im_start|>user\n"))

        image_spans: list[tuple[int, int]] = []
        if image_token_counts:
            for idx, count in enumerate(image_token_counts):
                if idx > 0:
                    ids.extend(self.encode_text(" "))
                ids.extend(self.encode_text(f"<image{idx + 1}>"))
                ids.append(self.VISION_START_ID)
                span_start = len(ids)
                ids.extend([self.IMAGE_PAD_ID] * count)
                span_end = len(ids)
                image_spans.append((span_start, span_end))
                ids.append(self.VISION_END_ID)

        ids.extend(self.encode_text(f"{prompt}<|im_end|>\n<|im_start|>assistant\n"))
        return ids, image_spans, second_im_start


def _apply_rotary_split_half(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply split-half rotary embedding matching ComfyUI apply_rope_split_half."""
    x_fp32 = x.float()
    x1, x2 = x_fp32.chunk(2, dim=-1)
    rotated = torch.cat([-x2, x1], dim=-1)
    return ((x_fp32 * cos) + (rotated * sin)).to(dtype=x.dtype)


class _VisionBlock(nn.Module):
    def __init__(self, dim: int = 1152, num_heads: int = 16, mlp_dim: int = 4304) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.ln1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn_qkv = nn.Linear(dim, dim * 3, bias=True)
        self.attn_out = nn.Linear(dim, dim, bias=True)
        self.ln2 = nn.LayerNorm(dim, eps=1e-6)
        self.ffn_up = nn.Linear(dim, mlp_dim, bias=True)
        self.ffn_down = nn.Linear(mlp_dim, dim, bias=True)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        b, n, c = x.shape
        h = self.ln1(x)
        q, k, v = self.attn_qkv(h).chunk(3, dim=-1)
        q = q.view(b, n, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(b, n, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(b, n, self.num_heads, self.head_dim).transpose(1, 2)

        q = _apply_rotary_split_half(q, cos, sin)
        k = _apply_rotary_split_half(k, cos, sin)

        attn = functional.scaled_dot_product_attention(q, k, v)
        attn = attn.transpose(1, 2).reshape(b, n, c)
        x = x + self.attn_out(attn)
        x = x + self.ffn_down(functional.gelu(self.ffn_up(self.ln2(x))))
        return x


class _DeepStackBranch(nn.Module):
    def __init__(self, in_dim: int = 4608, out_dim: int = 4096) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(in_dim, eps=1e-6)
        self.fc1 = nn.Linear(in_dim, in_dim, bias=True)
        self.fc2 = nn.Linear(in_dim, out_dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(functional.gelu(self.fc1(self.norm(x))))


class Qwen3VLVisionEncoder(nn.Module):
    """Qwen3-VL ViT + 2x2 spatial merger + DeepStack (layers 8, 16, 24) loaded from multimodal projector GGUF."""

    DEEPSTACK_LAYERS = (8, 16, 24)

    def __init__(self) -> None:
        super().__init__()
        self.patch_embd_0 = nn.Conv2d(3, 1152, kernel_size=16, stride=16, bias=True)
        self.patch_embd_1 = nn.Conv2d(3, 1152, kernel_size=16, stride=16, bias=False)
        self.position_embd = nn.Parameter(torch.zeros(2304, 1152))
        self.blocks = nn.ModuleList([_VisionBlock(1152, 16, 4304) for _ in range(27)])
        self.post_ln = nn.LayerNorm(1152, eps=1e-6)
        self.mm_0 = nn.Linear(4608, 4608, bias=True)
        self.mm_2 = nn.Linear(4608, 4096, bias=True)
        self.deepstack = nn.ModuleDict(
            {str(idx): _DeepStackBranch(4608, 4096) for idx in self.DEEPSTACK_LAYERS}
        )

    @classmethod
    def from_vision_proj_gguf(
        cls, vision_proj_path: Path, dtype: torch.dtype = torch.bfloat16
    ) -> "Qwen3VLVisionEncoder":
        model = cls()
        raw = read_gguf_tensors(vision_proj_path)

        def _get(name: str) -> torch.Tensor:
            buf, shape, qtype = raw[name]
            return dequantize_gguf_tensor(buf, shape, qtype, dtype=dtype)

        def _load_affine(mod: nn.Linear | nn.LayerNorm | nn.Conv2d, prefix: str) -> None:
            mod.weight.copy_(_get(f"{prefix}.weight"))
            if mod.bias is not None:
                mod.bias.copy_(_get(f"{prefix}.bias"))

        with torch.no_grad():
            _load_affine(model.patch_embd_0, "v.patch_embd")
            model.patch_embd_1.weight.copy_(_get("v.patch_embd.weight.1"))
            model.position_embd.copy_(_get("v.position_embd.weight"))

            for i, blk in enumerate(model.blocks):
                assert isinstance(blk, _VisionBlock)
                p = f"v.blk.{i}"
                _load_affine(blk.ln1, f"{p}.ln1")
                _load_affine(blk.attn_qkv, f"{p}.attn_qkv")
                _load_affine(blk.attn_out, f"{p}.attn_out")
                _load_affine(blk.ln2, f"{p}.ln2")
                _load_affine(blk.ffn_up, f"{p}.ffn_up")
                _load_affine(blk.ffn_down, f"{p}.ffn_down")

            _load_affine(model.post_ln, "v.post_ln")
            _load_affine(model.mm_0, "mm.0")
            _load_affine(model.mm_2, "mm.2")

            for idx in cls.DEEPSTACK_LAYERS:
                branch = model.deepstack[str(idx)]
                assert isinstance(branch, _DeepStackBranch)
                dp = f"v.deepstack.{idx}"
                _load_affine(branch.norm, f"{dp}.norm")
                _load_affine(branch.fc1, f"{dp}.fc1")
                _load_affine(branch.fc2, f"{dp}.fc2")

        model.to(device="cpu", dtype=dtype)
        model.eval()
        return model

    @staticmethod
    def _compute_2d_rope(
        grid_h: int, grid_w: int, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        head_dim = 72
        half_dim = head_dim // 4
        inv_freq = 1.0 / (
            10000.0 ** (torch.arange(0, half_dim, device=device, dtype=torch.float32) / half_dim)
        )
        pos_h = torch.arange(grid_h, device=device, dtype=torch.float32)
        pos_w = torch.arange(grid_w, device=device, dtype=torch.float32)

        gh_m, gw_m = grid_h // 2, grid_w // 2
        grid_y = pos_h.view(gh_m, 2, 1, 1).expand(gh_m, 2, gw_m, 2).reshape(-1)
        grid_x = pos_w.view(1, 1, gw_m, 2).expand(gh_m, 2, gw_m, 2).reshape(-1)

        frequencies_y = torch.outer(grid_y, inv_freq)
        frequencies_x = torch.outer(grid_x, inv_freq)
        frequencies = torch.cat([frequencies_y, frequencies_x, frequencies_y, frequencies_x], dim=-1)
        cos = frequencies.cos().unsqueeze(0).unsqueeze(0)
        sin = frequencies.sin().unsqueeze(0).unsqueeze(0)
        return cos, sin

    @staticmethod
    def _spatial_merge(tokens: torch.Tensor) -> torch.Tensor:
        n = tokens.shape[1]
        return tokens.reshape(1, n // 4, 4608)

    @torch.inference_mode()
    def encode_image(
        self, image: Image.Image, device: str, dtype: torch.dtype
    ) -> tuple[torch.Tensor, list[torch.Tensor], tuple[int, int, int]]:
        """Encode a single reference image into (vision_embeds, deepstack_embeds, grid_thw)."""
        w, h = image.size
        scale = min(768.0 / max(w, h), 1.0)
        new_w = max(32, int(round((w * scale) / 32.0)) * 32)
        new_h = max(32, int(round((h * scale) / 32.0)) * 32)
        resized = image.resize((new_w, new_h), Image.Resampling.BICUBIC)

        arr = (
            torch.from_numpy(np.array(resized, dtype=np.float32))
            .permute(2, 0, 1)
            .unsqueeze(0)
            .to(device=device, dtype=dtype)
            / 127.5
            - 1.0
        )

        patches = self.patch_embd_0(arr) + self.patch_embd_1(arr)
        _, c, gh, gw = patches.shape

        pos_2d = self.position_embd.transpose(0, 1).reshape(1, 1152, 48, 48)
        pos_interp = functional.interpolate(pos_2d, size=(gh, gw), mode="bilinear", align_corners=False)
        patches = patches + pos_interp

        x = (
            patches.permute(0, 2, 3, 1)
            .reshape(1, gh // 2, 2, gw // 2, 2, c)
            .permute(0, 1, 3, 2, 4, 5)
            .reshape(1, gh * gw, c)
        )

        cos, sin = self._compute_2d_rope(gh, gw, torch.device(device))
        deepstack_outputs: list[torch.Tensor] = []

        for idx, blk in enumerate(self.blocks):
            x = blk(x, cos, sin)
            if idx in self.DEEPSTACK_LAYERS:
                merged_ds = self._spatial_merge(x)
                deepstack_outputs.append(self.deepstack[str(idx)](merged_ds))

        merged = self._spatial_merge(self.post_ln(x))
        vision_embeds = self.mm_2(functional.gelu(self.mm_0(merged)))
        return vision_embeds, deepstack_outputs, (1, gh, gw)


class _Qwen3VLRMSNorm(nn.Module):
    def __init__(self, dim: int = 4096, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_fp32 = x.float()
        norm = torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_fp32 * norm).to(dtype=x.dtype) * self.weight


class _Qwen3VLDecoderBlock(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.num_heads = 32
        self.num_kv_heads = 8
        self.head_dim = 128

        self.attn_norm = _Qwen3VLRMSNorm(4096, eps=1e-6)
        self.attn_q = GGUFLinear(4096, 4096, has_bias=False)
        self.attn_k = GGUFLinear(4096, 1024, has_bias=False)
        self.attn_v = GGUFLinear(4096, 1024, has_bias=False)
        self.attn_q_norm = _Qwen3VLRMSNorm(128, eps=1e-6)
        self.attn_k_norm = _Qwen3VLRMSNorm(128, eps=1e-6)
        self.attn_output = GGUFLinear(4096, 4096, has_bias=False)

        self.ffn_norm = _Qwen3VLRMSNorm(4096, eps=1e-6)
        self.ffn_gate = GGUFLinear(4096, 12288, has_bias=False)
        self.ffn_up = GGUFLinear(4096, 12288, has_bias=False)
        self.ffn_down = GGUFLinear(12288, 4096, has_bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        b, n, _ = x.shape
        h = self.attn_norm(x)

        q = self.attn_q(h).view(b, n, self.num_heads, self.head_dim)
        k = self.attn_k(h).view(b, n, self.num_kv_heads, self.head_dim)
        v = self.attn_v(h).view(b, n, self.num_kv_heads, self.head_dim)

        q = _apply_rotary_split_half(self.attn_q_norm(q).transpose(1, 2), cos, sin)
        k = _apply_rotary_split_half(self.attn_k_norm(k).transpose(1, 2), cos, sin)
        v = v.transpose(1, 2)

        k = k.repeat_interleave(self.num_heads // self.num_kv_heads, dim=1)
        v = v.repeat_interleave(self.num_heads // self.num_kv_heads, dim=1)

        attn = functional.scaled_dot_product_attention(q, k, v, is_causal=True)
        attn = attn.transpose(1, 2).reshape(b, n, 4096)
        x = x + self.attn_output(attn)

        h_ffn = self.ffn_norm(x)
        x = x + self.ffn_down(functional.silu(self.ffn_gate(h_ffn)) * self.ffn_up(h_ffn))
        return x


class Qwen3VLTextEncoder(nn.Module):
    """Qwen3-VL-8B GGUF text/multimodal encoder matching ComfyUI QwenImage21TEModel."""

    ROPE_THETA = 5000000.0
    ROPE_DIMS = (24, 20, 20)

    def __init__(self, tokenizer: _Qwen3VLTokenizerWrapper) -> None:
        super().__init__()
        self.tokenizer = tokenizer
        self.token_embd = GGUFEmbedding(151936, 4096)
        self.blocks = nn.ModuleList([_Qwen3VLDecoderBlock() for _ in range(36)])
        self.output_norm = _Qwen3VLRMSNorm(4096, eps=1e-6)
        self._last_cache_key: tuple[str, int] | None = None
        self._last_cache_embed: torch.Tensor | None = None

    @classmethod
    def from_gguf(
        cls, te_path: Path, dtype: torch.dtype = torch.bfloat16
    ) -> "Qwen3VLTextEncoder":
        tokenizer = _Qwen3VLTokenizerWrapper()
        model = cls(tokenizer=tokenizer)
        raw = read_gguf_tensors(te_path)

        def _load_quant(linear: GGUFLinear | GGUFEmbedding, name: str) -> None:
            buf, _, qtype = raw[name]
            linear.set_quantized_weight(buf, qtype)

        def _load_norm(norm: _Qwen3VLRMSNorm, name: str) -> None:
            buf, shape, qtype = raw[name]
            with torch.no_grad():
                norm.weight.copy_(dequantize_gguf_tensor(buf, shape, qtype, dtype=dtype))

        _load_quant(model.token_embd, "token_embd.weight")
        _load_norm(model.output_norm, "output_norm.weight")

        for i, blk in enumerate(model.blocks):
            assert isinstance(blk, _Qwen3VLDecoderBlock)
            p = f"blk.{i}"
            _load_norm(blk.attn_norm, f"{p}.attn_norm.weight")
            _load_quant(blk.attn_q, f"{p}.attn_q.weight")
            _load_quant(blk.attn_k, f"{p}.attn_k.weight")
            _load_quant(blk.attn_v, f"{p}.attn_v.weight")
            _load_norm(blk.attn_q_norm, f"{p}.attn_q_norm.weight")
            _load_norm(blk.attn_k_norm, f"{p}.attn_k_norm.weight")
            _load_quant(blk.attn_output, f"{p}.attn_output.weight")

            _load_norm(blk.ffn_norm, f"{p}.ffn_norm.weight")
            _load_quant(blk.ffn_gate, f"{p}.ffn_gate.weight")
            _load_quant(blk.ffn_up, f"{p}.ffn_up.weight")
            _load_quant(blk.ffn_down, f"{p}.ffn_down.weight")

        model.to(device="cpu", dtype=dtype)
        model.eval()
        return model

    @classmethod
    def _build_multimodal_rope_position_ids(
        cls,
        seq_len: int,
        image_spans: list[tuple[int, int]],
        image_grids: list[tuple[int, int, int]],
        device: torch.device,
    ) -> torch.Tensor:
        """Build 3D multimodal rotary position_ids [3, seq_len] matching qwen2vl_mrope_position_ids."""
        if not image_spans:
            pos = torch.arange(seq_len, device=device, dtype=torch.float32)
            return pos.unsqueeze(0).expand(3, seq_len)

        pos_ids = torch.zeros((3, seq_len), device=device, dtype=torch.float32)
        cur_tok = 0
        cur_pos = 0
        for (start, end), (gt, gh, gw) in zip(image_spans, image_grids):
            text_len = start - cur_tok
            if text_len > 0:
                t_range = torch.arange(cur_pos, cur_pos + text_len, device=device, dtype=torch.float32)
                pos_ids[:, cur_tok:start] = t_range.unsqueeze(0)
                cur_pos += text_len

            mh, mw = gh // 2, gw // 2
            pos_ids[0, start:end] = float(cur_pos)
            pos_ids[1, start:end] = (
                torch.arange(mh, device=device, dtype=torch.float32)[:, None].expand(mh, mw).reshape(-1)
                + cur_pos
            )
            pos_ids[2, start:end] = (
                torch.arange(mw, device=device, dtype=torch.float32)[None, :].expand(mh, mw).reshape(-1)
                + cur_pos
            )
            cur_pos += max(gt, mh, mw)
            cur_tok = end

        rem = seq_len - cur_tok
        if rem > 0:
            t_range = torch.arange(cur_pos, cur_pos + rem, device=device, dtype=torch.float32)
            pos_ids[:, cur_tok:seq_len] = t_range.unsqueeze(0)
        return pos_ids

    @classmethod
    def _compute_interleaved_multimodal_rope(
        cls, position_ids: torch.Tensor, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute interleaved multimodal rotary cos/sin in fp32 matching llama.py precompute_freqs_cis."""
        head_dim = 128
        theta_num = torch.arange(0, head_dim, 2, device=device, dtype=torch.float32)
        inv_freq = 1.0 / (cls.ROPE_THETA ** (theta_num / head_dim))

        inv_freq_exp = inv_freq[None, :, None].expand(3, -1, 1)
        pos_exp = position_ids[:, None, :].float()
        frequencies = (inv_freq_exp @ pos_exp).transpose(1, 2)

        frequencies_inter = frequencies[0].clone()
        for axis_idx, offset in ((1, 1), (2, 2)):
            length = cls.ROPE_DIMS[axis_idx] * 3
            idx = slice(offset, length, 3)
            frequencies_inter[..., idx] = frequencies[axis_idx, ..., idx]

        emb = torch.cat((frequencies_inter, frequencies_inter), dim=-1)
        cos = emb.cos().unsqueeze(0).unsqueeze(0)
        sin = emb.sin().unsqueeze(0).unsqueeze(0)
        return cos, sin

    def _run_transformer_blocks(
        self,
        input_ids: torch.Tensor,
        torch_device: torch.device,
        dtype: torch.dtype,
        image_spans: list[tuple[int, int]],
        vision_embeds_list: list[torch.Tensor],
        deepstack_per_image: list[list[torch.Tensor]],
        image_grids: list[tuple[int, int, int]],
        tap_layers: tuple[int, ...] | None = None,
    ) -> tuple[torch.Tensor, dict[int, torch.Tensor]]:
        use_cuda = torch_device.type == "cuda"
        tap_set = set(tap_layers) if tap_layers else set()
        captured: dict[int, torch.Tensor] = {}

        full_on_gpu = False
        if use_cuda:
            free_bytes, _ = torch.cuda.mem_get_info(torch_device)
            full_on_gpu = free_bytes > int(4.3 * (1024 ** 3))

        try:
            if full_on_gpu:
                self.to(torch_device)
            elif use_cuda:
                self.token_embd.to(torch_device)

            hidden = self.token_embd(input_ids).to(dtype=dtype)
            if use_cuda and not full_on_gpu:
                self.token_embd.to("cpu")

            for (start, end), v_emb in zip(image_spans, vision_embeds_list):
                hidden[:, start:end, :] = v_emb.to(device=torch_device, dtype=dtype)

            position_ids = self._build_multimodal_rope_position_ids(
                hidden.shape[1], image_spans, image_grids, torch_device
            )
            cos, sin = self._compute_interleaved_multimodal_rope(position_ids, torch_device)

            for layer_idx, blk in enumerate(self.blocks):
                assert isinstance(blk, _Qwen3VLDecoderBlock)
                if (layer_idx + 1) in tap_set:
                    captured[layer_idx + 1] = hidden.detach().to("cpu", dtype=dtype)
                if use_cuda and not full_on_gpu:
                    blk.to(torch_device)
                try:
                    hidden = blk(hidden, cos, sin)
                finally:
                    if use_cuda and not full_on_gpu:
                        blk.to("cpu")

                if deepstack_per_image and layer_idx < 3:
                    for (start, end), ds_list in zip(image_spans, deepstack_per_image):
                        hidden[:, start:end, :] = hidden[:, start:end, :] + ds_list[layer_idx].to(
                            device=torch_device, dtype=dtype
                        )

            return hidden, captured
        finally:
            if use_cuda:
                self.to("cpu")
                torch.cuda.empty_cache()

    @torch.inference_mode()
    def encode(
        self,
        prompt: str,
        vision_encoder: Qwen3VLVisionEncoder | None,
        ref_images: list[Image.Image] | None,
        device: str,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, list[int]]:
        """Encode text + optional reference images into (context [1, seq_len, 4096], image_slots)."""
        cache_key = (prompt, len(ref_images) if ref_images else 0)
        if not ref_images and self._last_cache_key == cache_key and self._last_cache_embed is not None:
            return self._last_cache_embed.to(device=device, dtype=dtype), []

        torch_device = torch.device(device)
        use_cuda = torch_device.type == "cuda"

        vision_embeds_list: list[torch.Tensor] = []
        deepstack_per_image: list[list[torch.Tensor]] = []
        image_token_counts: list[int] = []
        image_grids: list[tuple[int, int, int]] = []

        if ref_images:
            if vision_encoder is None:
                raise RuntimeError("Vision encoder is required when reference images are provided.")
            if use_cuda:
                vision_encoder.to(torch_device)
            try:
                for img in ref_images:
                    v_emb, ds_list, grid_thw = vision_encoder.encode_image(img, device, dtype)
                    vision_embeds_list.append(v_emb)
                    deepstack_per_image.append(ds_list)
                    image_token_counts.append(v_emb.shape[1])
                    image_grids.append(grid_thw)
            finally:
                if use_cuda:
                    vision_encoder.to("cpu")
                    torch.cuda.empty_cache()

        token_ids, image_spans, second_im_start = self.tokenizer.encode_multimodal(
            prompt, image_token_counts
        )
        input_ids = torch.tensor([token_ids], dtype=torch.long, device=torch_device)

        out, _ = self._run_transformer_blocks(
            input_ids=input_ids,
            torch_device=torch_device,
            dtype=dtype,
            image_spans=image_spans,
            vision_embeds_list=vision_embeds_list,
            deepstack_per_image=deepstack_per_image,
            image_grids=image_grids,
        )

        keep = torch.ones(out.shape[1], dtype=torch.bool)
        keep[:second_im_start] = False

        image_slots: list[int] = []
        for start, end in image_spans:
            keep[start:end] = False
            image_slots.append(int(keep[:start].sum()))

        result = out[:, keep.to(out.device), :]

        if not ref_images:
            self._last_cache_key = cache_key
            self._last_cache_embed = result.detach().cpu()

        return result, image_slots

    @torch.inference_mode()
    def encode_taps(
        self,
        prompt: str,
        tap_layers: tuple[int, ...],
        device: str,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Encode prompt and concatenate specified hidden-state layers into [1, seq_len, 4096 * len(tap_layers)]."""
        torch_device = torch.device(device)
        formatted = f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
        token_ids = self.tokenizer.encode_text(formatted)
        input_ids = torch.tensor([token_ids], dtype=torch.long, device=torch_device)

        _, captured = self._run_transformer_blocks(
            input_ids=input_ids,
            torch_device=torch_device,
            dtype=dtype,
            image_spans=[],
            vision_embeds_list=[],
            deepstack_per_image=[],
            image_grids=[],
            tap_layers=tap_layers,
        )

        ordered = torch.stack([captured[idx] for idx in sorted(tap_layers)], dim=1)
        b, n, seq, h = ordered.shape
        return ordered.permute(0, 2, 3, 1).reshape(b, seq, h * n).to(device=torch_device, dtype=dtype)