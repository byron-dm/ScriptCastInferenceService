import threading

from einops import rearrange
import numpy as np
from stable_audio_tools import get_pretrained_model
from stable_audio_tools.inference.generation import (
    generate_diffusion_cond_inpaint,
)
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

SUPPORTED_SAMPLERS = frozenset(
    {"pingpong", "euler", "heun", "dpmpp-2m-sde", "dpmpp-3m-sde", "rk4"}
)


class StableAudioEngine(BaseInferenceEngine, AudioCueProducer):
    """Inference engine implementing Stable Audio 3 for cue/soundtrack generation."""

    def __init__(self, model_id: str | None = None) -> None:
        self.model_id: str = model_id or settings.STABLE_AUDIO_MODEL_ID
        self._model = None
        self._model_config: dict | None = None
        self._device: str = settings.DEVICE
        # `_lock` protects load/unload; `_infer_lock` serializes generation.
        self._lock = threading.Lock()
        self._infer_lock = threading.Lock()

    @property
    def is_loaded(self) -> bool:
        return self._model is not None and self._model_config is not None

    def load_model(self) -> None:
        if self.is_loaded:
            return

        with self._lock:
            if self.is_loaded:
                return

            model, model_config = get_pretrained_model(self.model_id)
            model = model.to(self._device)
            if self._device == "cuda":
                model = model.to(torch.float16)

            self._model = model
            self._model_config = model_config

    def unload_model(self) -> None:
        with self._lock:
            self._model = None
            self._model_config = None
            flush_vram()

    def generate_cue(
        self,
        prompt: str,
        duration_seconds: float,
        output_file_path: str,
        steps: int = 8,
        cfg_scale: float = 1.0,
        sampler_type: str = "pingpong",
        seed: int | None = None,
    ) -> str:
        if not prompt or not prompt.strip():
            raise ValueError("prompt cannot be empty")

        if sampler_type not in SUPPORTED_SAMPLERS:
            raise ValueError(
                f"sampler_type '{sampler_type}' is not supported. "
                f"Use: {', '.join(sorted(SUPPORTED_SAMPLERS))}"
            )

        dest_path = prepare_output_path(output_file_path)

        with self._infer_lock:
            if not self.is_loaded:
                self.load_model()

            if self._model is None or self._model_config is None:
                raise RuntimeError("Model not loaded after load_model()")

            sample_rate = self._model_config["sample_rate"]
            max_sample_size = self._model_config["sample_size"]
            max_seconds = max_sample_size / sample_rate

            if duration_seconds <= 0:
                raise ValueError("duration_seconds must be > 0")

            if duration_seconds > max_seconds:
                raise ValueError(
                    f"duration_seconds={duration_seconds} exceeds the model "
                    f"maximum ({max_seconds:.2f}s)"
                )

            requested_samples = int(duration_seconds * sample_rate)
            sample_size = min(requested_samples, max_sample_size)

            conditioning = [{
                "prompt": prompt,
                "seconds_start": 0,
                "seconds_total": int(duration_seconds),
            }]

            if seed is None:
                seed = int(np.random.randint(0, 2147483647))

            with isolated_seed(seed, device=self._device):
                output = generate_diffusion_cond_inpaint(
                    model=self._model,
                    steps=steps,
                    cfg_scale=cfg_scale,
                    conditioning=conditioning,  # type: ignore[arg-type]
                    sample_size=sample_size,
                    sampler_type=sampler_type,
                    device=self._device,
                    seed=seed,
                )

            output = rearrange(output, "b d n -> d (b n)")
            output = output[:, :requested_samples]
            audio_np = normalize_audio_peaks(output.to(torch.float32).cpu().numpy().T)

            write_audio_atomically(
                dest_path=dest_path,
                data=audio_np,
                samplerate=sample_rate,
            )

        return str(dest_path)