from abc import ABC, abstractmethod


class BaseInferenceEngine(ABC):
    """Base lifecycle contract for all inference engines."""

    @property
    @abstractmethod
    def is_loaded(self) -> bool:
        """Return True when model weights or runtime processes are ready in memory."""

    @abstractmethod
    def load_model(self) -> None:
        """Initialize model weights onto the target compute device."""

    @abstractmethod
    def unload_model(self) -> None:
        """Release model references and free device VRAM."""


class AudioCueProducer(ABC):
    """Contract for text-to-audio and sound-design synthesis engines."""

    @abstractmethod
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
        """Generate an audio cue or soundtrack and write it to output_file_path."""


class VoiceProducer(ABC):
    """Contract for single-speaker TTS and voice-cloning synthesis engines."""

    @abstractmethod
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
        """Synthesize speech from text, optionally cloning a reference voice."""


class VoiceDesignProducer(ABC):
    """Contract for engines that synthesize a novel voice from a text description."""

    @abstractmethod
    def generate_voice_design(
        self,
        text: str,
        instruction: str,
        output_file_path: str,
        cfg_scale: float = 4.0,
        seed: int | None = None,
    ) -> str:
        """Synthesize speech using a voice profile described by instruction."""


class ImageProducer(ABC):
    """Contract for text-to-image and image-editing synthesis engines."""

    @abstractmethod
    def generate_image(
        self,
        prompt: str,
        output_file_path: str,
        width: int = 1344,
        height: int = 768,
        steps: int = 8,
        cfg_scale: float = 1.0,
        reference_image_paths: list[str] | None = None,
        seed: int | None = None,
        negative_prompt: str | None = None,
    ) -> str:
        """Generate or edit an image and save it atomically to output_file_path."""


class ImageUpscaler(ABC):
    """Contract for image super-resolution and upscaling engines."""

    @abstractmethod
    def upscale_image(
        self,
        input_file_path: str,
        output_file_path: str,
        width: int,
        height: int,
        model_filename: str | None = None,
    ) -> str:
        """Upscale input_file_path to width x height and write it atomically to output_file_path."""