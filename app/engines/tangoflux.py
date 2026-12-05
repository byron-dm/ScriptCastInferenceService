import importlib
import threading

import numpy as np
import torch

from app.config import settings
from app.engines.base import AudioCueProducer, BaseInferenceEngine
from app.utils.io_utils import (
    normalize_audio_peaks,
    prepare_output_path,
    write_audio_atomically,
)
from app.utils.seeding import isolated_seed
from app.utils.torch_utils import flush_vram


class TangoFluxEngine(BaseInferenceEngine, AudioCueProducer):
    """TangoFlux engine for fast sound effect generation (max 30s, 44.1kHz stereo)."""

    MAX_DURATION_SECONDS = 30.0
    SAMPLE_RATE = 44100

    def __init__(self, model_id: str = "declare-lab/TangoFlux") -> None:
        self.model_id = model_id
        self._model = None
        self._device: str = settings.DEVICE
        # `_lock` protects load/unload; `_infer_lock` serializes generation.
        self._lock = threading.Lock()
        self._infer_lock = threading.Lock()

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def load_model(self) -> None:
        if self.is_loaded:
            return

        with self._lock:
            if self.is_loaded:
                return

            try:
                tangoflux_mod = importlib.import_module("tangoflux")
            except ImportError as exc:
                raise ImportError(
                    f"Failed to import TangoFlux. Ensure it is installed: "
                    f"pip install git+https://github.com/declare-lab/TangoFlux --no-deps. "
                    f"Original error: {exc}"
                ) from exc

            self._model = tangoflux_mod.TangoFluxInference(name=self.model_id)

    def unload_model(self) -> None:
        with self._lock:
            self._model = None
            flush_vram()

    def generate_cue(
        self,
        prompt: str,
        duration_seconds: float,
        output_file_path: str,
        steps: int = 50,
        cfg_scale: float = 4.0,
        sampler_type: str = "pingpong",
        seed: int | None = None,
    ) -> str:
        if not prompt or not prompt.strip():
            raise ValueError("prompt cannot be empty")

        if duration_seconds <= 0:
            raise ValueError("duration_seconds must be > 0")

        if duration_seconds > self.MAX_DURATION_SECONDS:
            raise ValueError(
                f"TangoFlux supports a maximum of {self.MAX_DURATION_SECONDS}s. "
                f"Received {duration_seconds}s."
            )

        dest_path = prepare_output_path(output_file_path)

        with self._infer_lock:
            if not self.is_loaded:
                self.load_model()

            if self._model is None:
                raise RuntimeError("Model not loaded after load_model()")

            with isolated_seed(
                None if seed is None or seed == -1 else seed,
                device=self._device,
            ):
                audio = self._model.generate(
                    prompt,
                    steps=steps,
                    duration=duration_seconds,
                )

            if isinstance(audio, torch.Tensor):
                audio_np = audio.detach().cpu().numpy()
            else:
                audio_np = np.asarray(audio, dtype=np.float32)

            if audio_np.ndim == 2 and audio_np.shape[0] == 2:
                audio_np = audio_np.T

            audio_np = normalize_audio_peaks(audio_np)
            write_audio_atomically(dest_path, audio_np, samplerate=self.SAMPLE_RATE)

        return str(dest_path)