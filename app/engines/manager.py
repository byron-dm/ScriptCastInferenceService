from typing import TypeVar

from app.engines.base import BaseInferenceEngine
from app.engines.breeze import BreezeEngine
from app.engines.flux3_klein.flux3_klein import Flux3KleinEngine
from app.engines.omnivoice import OmniVoiceEngine
from app.engines.qwen_image import QwenImageEngine
from app.engines.stable_audio import StableAudioEngine
from app.engines.tangoflux import TangoFluxEngine
from app.engines.upscaler import SpandrelUpscalerEngine
from app.engines.ideogram4.engine import Ideogram4Engine

T = TypeVar("T")


class EngineManager:
    """Manages lifecycle and routing for registered inference engines."""

    def __init__(self) -> None:
        self._engines: dict[str, BaseInferenceEngine] = {
            "stable-audio-3": StableAudioEngine(),
            "tangoflux": TangoFluxEngine(),
            "breeze": BreezeEngine(),
            "omnivoice": OmniVoiceEngine(),
            "flux3-klein": Flux3KleinEngine(),
            "ideogram4": Ideogram4Engine(),
            "qwen-image": QwenImageEngine(),
            "spandrel": SpandrelUpscalerEngine(),
        }

    def _require_engine(self, engine_name: str) -> BaseInferenceEngine:
        if engine_name not in self._engines:
            available = ", ".join(self._engines.keys())
            raise ValueError(
                f"Engine '{engine_name}' not registered. Available: {available}"
            )
        return self._engines[engine_name]

    def get_engine_by_type(self, engine_name: str, expected_type: type[T]) -> T:
        """Return a registered engine verified to implement expected_type."""
        engine = self._require_engine(engine_name)
        if not isinstance(engine, expected_type):
            supported = ", ".join(self.get_engines_by_interface(expected_type))
            raise TypeError(
                f"Engine '{engine_name}' does not support {expected_type.__name__}. "
                f"Supported engines: {supported}"
            )
        return engine

    def get_engines_by_interface(self, expected_type: type[T]) -> list[str]:
        """Return registered engine names implementing expected_type."""
        return [
            name for name, engine in self._engines.items()
            if isinstance(engine, expected_type)
        ]

    def get_status(self) -> dict[str, bool]:
        """Return load status keyed by registered engine name."""
        return {
            name: engine.is_loaded for name, engine in self._engines.items()
        }

    def unload_engine(self, engine_name: str) -> None:
        """Unload a specific engine to free VRAM."""
        self._require_engine(engine_name).unload_model()

    def unload_all(self) -> None:
        """Unload all registered engines to free VRAM."""
        for engine in self._engines.values():
            engine.unload_model()


engine_manager = EngineManager()