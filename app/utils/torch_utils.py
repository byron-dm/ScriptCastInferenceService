import math

import torch
import torch.nn as nn


def flush_vram() -> None:
    """Release cached CUDA memory when a GPU device is available."""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def free_vram_bytes() -> int:
    """Return truly free VRAM in bytes (cached allocator blocks are released first)."""
    if not torch.cuda.is_available():
        return 0
    torch.cuda.empty_cache()
    free, _ = torch.cuda.mem_get_info()
    return int(free)


class OffloadedWeights:
    """Keeps a CPU master copy of every parameter/buffer of the given modules.

    - ``to_gpu`` creates disposable GPU copies and points the modules at them.
    - ``to_cpu`` simply points the modules back to the CPU masters. Nothing is
      copied back (the weights never change), so evicting is free and instant.

    This replaces ``module.to("cpu")``, which re-copied unchanged weights from
    GPU to pageable CPU memory on every call.
    """

    def __init__(self, *modules: nn.Module) -> None:
        self._entries: list[tuple[nn.Module, str, str, torch.Tensor]] = []
        seen_slots: set[tuple[int, str, str]] = set()
        unique: dict[int, torch.Tensor] = {}

        for root in modules:
            for mod in root.modules():
                for name, param in mod._parameters.items():
                    if param is None:
                        continue
                    slot = (id(mod), "p", name)
                    if slot in seen_slots:
                        continue
                    seen_slots.add(slot)
                    self._check_cpu(param, name)
                    self._entries.append((mod, "p", name, param))
                    unique[id(param)] = param.data
                for name, buf in mod._buffers.items():
                    if buf is None:
                        continue
                    slot = (id(mod), "b", name)
                    if slot in seen_slots:
                        continue
                    seen_slots.add(slot)
                    self._check_cpu(buf, name)
                    self._entries.append((mod, "b", name, buf))
                    unique[id(buf)] = buf

        self.nbytes: int = sum(t.numel() * t.element_size() for t in unique.values())
        self.on_gpu: bool = False

    @staticmethod
    def _check_cpu(tensor: torch.Tensor, name: str) -> None:
        if tensor.device.type != "cpu":
            raise RuntimeError(
                f"OffloadedWeights must be built while weights are on CPU (found {tensor.device} for '{name}')."
            )

    def to_gpu(self, device: str | torch.device) -> None:
        if self.on_gpu:
            return
        cache: dict[int, torch.Tensor] = {}
        try:
            # Normal (non-inference) tensors so they can be wrapped in Parameters safely.
            with torch.inference_mode(False), torch.no_grad():
                for mod, kind, name, orig in self._entries:
                    moved = cache.get(id(orig))
                    if moved is None:
                        if kind == "p":
                            moved = nn.Parameter(orig.data.to(device), requires_grad=False)
                        else:
                            moved = orig.to(device)
                        cache[id(orig)] = moved
                    (mod._parameters if kind == "p" else mod._buffers)[name] = moved
        except BaseException:
            self.to_cpu()
            raise
        self.on_gpu = True

    def to_cpu(self) -> None:
        for mod, kind, name, orig in self._entries:
            (mod._parameters if kind == "p" else mod._buffers)[name] = orig
        self.on_gpu = False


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