from collections.abc import Iterator
from contextlib import contextmanager
import random

import numpy as np
import torch

MAX_SEED_EXCLUSIVE = 2**32


def resolve_seed(seed: int | None) -> int:
    """Return a concrete 32-bit unsigned seed, generating one when seed is None or -1."""
    if seed is None or seed == -1:
        return random.randint(0, MAX_SEED_EXCLUSIVE - 1)
    return seed


@contextmanager
def isolated_seed(seed: int | None, device: str = "cpu") -> Iterator[None]:
    """Temporarily seed Python, NumPy, and PyTorch RNGs, restoring global state on exit."""
    if seed is None:
        yield
        return

    py_state = random.getstate()
    np_state = np.random.get_state()
    torch_state = torch.get_rng_state()
    cuda_states = (
        torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    )

    try:
        random.seed(seed)
        np.random.seed(seed % MAX_SEED_EXCLUSIVE)
        torch.manual_seed(seed)
        if device == "cuda" and torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        yield
    finally:
        random.setstate(py_state)
        np.random.set_state(np_state)
        torch.set_rng_state(torch_state)
        if cuda_states is not None:
            torch.cuda.set_rng_state_all(cuda_states)