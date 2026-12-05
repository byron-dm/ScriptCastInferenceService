import importlib
from pathlib import Path
import threading

import numpy as np
import torch

from app.config import settings
from app.engines.base import BaseInferenceEngine, VoiceProducer
from app.utils.io_utils import (
    normalize_audio_peaks,
    prepare_output_path,
    write_audio_atomically,
)
from app.utils.seeding import isolated_seed
from app.utils.torch_utils import flush_vram

SUPPORTED_LANGUAGES = frozenset(
    {
        "english", "spanish", "chinese", "japanese", "korean",
        "german", "french", "russian", "portuguese", "italian",
        "arabic", "hindi", "dutch", "polish", "turkish",
    }
)


class OmniVoiceEngine(BaseInferenceEngine, VoiceProducer):
    """OmniVoice voice cloning engine (zero-shot, no style instruction)."""

    def __init__(self, model_path: str | None = None) -> None:
        self._model_path: str = model_path or str(settings.OMNIVOICE_MODEL_PATH)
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

            model_path = Path(self._model_path)
            if not model_path.is_dir() or not any(model_path.iterdir()):
                raise RuntimeError(
                    f"OmniVoice checkpoint not found at {model_path}. "
                    f"Download it with: huggingface-cli download "
                    f"k2-fsa/OmniVoice --local-dir {model_path}"
                )

            try:
                omnivoice_mod = importlib.import_module("omnivoice")
            except ImportError as exc:
                raise ImportError(
                    f"Failed to import OmniVoice. Ensure it is installed "
                    f"in the active environment: {exc}"
                ) from exc

            self._model = omnivoice_mod.OmniVoice.from_pretrained(
                str(model_path),
                device_map=self._device,
                dtype=torch.float16 if self._device == "cuda" else torch.float32,
            )

    def unload_model(self) -> None:
        with self._lock:
            self._model = None
            flush_vram()

    def generate_voice(
        self,
        text: str,
        output_file_path: str,
        reference_audio_path: str | None = None,
        reference_text: str | None = None,
        instruction: str | None = None,
        cfg_scale: float = 4.0,
        speed: float = 1.0,
        language: str | None = None,
        seed: int | None = None,
    ) -> str:
        if not text or not text.strip():
            raise ValueError("text cannot be empty")

        if not reference_audio_path:
            raise ValueError("reference_audio_path is required for OmniVoice")
        if not Path(reference_audio_path).is_file():
            raise ValueError(f"Reference audio not found: {reference_audio_path}")

        if language is not None and language.lower() not in SUPPORTED_LANGUAGES:
            raise ValueError(
                f"Unsupported language '{language}'. "
                f"Use one of: {', '.join(sorted(SUPPORTED_LANGUAGES))}"
            )

        dest_path = prepare_output_path(output_file_path)

        with self._infer_lock:
            if not self.is_loaded:
                self.load_model()

            if self._model is None:
                raise RuntimeError("Model not loaded after load_model()")

            generate_kwargs = {
                "text": text.strip(),
                "ref_audio": reference_audio_path,
            }
            if reference_text and reference_text.strip():
                generate_kwargs["ref_text"] = reference_text.strip()
            if language:
                generate_kwargs["language"] = language.lower()

            with isolated_seed(
                None if seed is None or seed == -1 else seed,
                device=self._device,
            ):
                audio = self._model.generate(**generate_kwargs)

            if isinstance(audio, list):
                audio_np = np.concatenate(
                    [np.asarray(a, dtype=np.float32).squeeze() for a in audio]
                )
            elif isinstance(audio, torch.Tensor):
                audio_np = audio.detach().cpu().numpy().squeeze()
            else:
                audio_np = np.asarray(audio, dtype=np.float32).squeeze()

            if audio_np.size == 0:
                raise RuntimeError("OmniVoice produced no audio")

            audio_np = normalize_audio_peaks(audio_np)
            sample_rate = getattr(self._model, "sample_rate", 24000)
            write_audio_atomically(dest_path, audio_np, samplerate=sample_rate)

        return str(dest_path)