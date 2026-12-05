import math

import torch
import torch.nn as nn


def flush_vram() -> None:
    """Release cached CUDA memory when a GPU device is available."""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def timestep_embedding(
    t: torch.Tensor,
    dim: int = 256,
    max_period: float = 10000.0,
    time_factor: float = 1000.0,
) -> torch.Tensor:
    """Create sinusoidal timestep embeddings in float32."""
    scaled = time_factor * t
    half = dim // 2
    frequencies = torch.exp(
        -math.log(max_period)
        * torch.arange(start=0, end=half, dtype=torch.float32, device=t.device)
        / half
    )
    args = scaled[:, None].float() * frequencies[None]
    embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
    if torch.is_floating_point(t):
        embedding = embedding.to(t)
    return embedding


class RMSNorm(nn.Module):
    """Root-mean-square layer normalization with configurable parameter attribute name."""

    def __init__(
        self,
        dim: int,
        eps: float = 1e-6,
        param_name: str = "weight",
    ) -> None:
        super().__init__()
        self._param_name = param_name
        self.register_parameter(param_name, nn.Parameter(torch.ones(dim)))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_fp32 = x.float()
        norm = torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        scale: torch.Tensor = getattr(self, self._param_name)
        return (x_fp32 * norm).to(dtype=x.dtype) * scale