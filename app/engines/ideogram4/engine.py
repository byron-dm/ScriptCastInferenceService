from app.config import settings
from app.engines.base import BaseInferenceEngine, ImageProducer
from app.engines.flux3_klein.flux3_klein import load_flux2_vae
from app.engines.ideogram4.ideogram4_arch import Ideogram4Transformer, sample_ideogram4
from app.engines.qwen_image.text_encoder import Qwen3VLTextEncoder
from app.utils.io_utils import (
    SUPPORTED_IMAGE_EXTENSIONS,
    download_hf_artifacts,
    load_reference_images,
    prepare_output_path,
    validate_image_dimensions,
    write_image_atomically,
)
from app.utils.seeding import resolve_seed
from app.utils.torch_utils import flush_vram
from app.utils.w4a8_quant import load_w4a8_quant_checkpoint
from pathlib import Path
from typing import Any
import logging
import threading
import torch


logger = logging.getLogger(__name__)



class Ideogram4Engine(BaseInferenceEngine, ImageProducer):
    """Ideogram 4.6 T2I engine using W4A8/W6A8 ConvRot DiT, Qwen3-VL-8B GGUF, and FLUX.2 VAE."""

    DIMENSION_MINIMUM = 512
    DIMENSION_MULTIPLE = 64
    MAX_REFERENCE_IMAGES = 10

    def __init__(self, model_dir: str | None = None) -> None:
        self._model_dir = Path(model_dir) if model_dir else settings.IDEOGRAM4_MODEL_DIR
        self._device: str = settings.DEVICE
        self._transformer: Ideogram4Transformer | None = None
        self._text_encoder: Qwen3VLTextEncoder | None = None
        self._vae: Any = None
        self._lock = threading.Lock()
        self._infer_lock = threading.Lock()

    @property
    def is_loaded(self) -> bool:
        return (
            self._transformer is not None
            and self._text_encoder is not None
            and self._vae is not None
        )

    def _resolve_artifacts(self) -> tuple[Path, Path, Path]:
        (unet_path,) = download_hf_artifacts(
            self._model_dir,
            (
                (
                    settings.IDEOGRAM4_REPO_ID,
                    settings.IDEOGRAM4_UNET_FILENAME,
                    settings.IDEOGRAM4_UNET_HF_PATH,
                    None,
                ),
            ),
            token=settings.HF_TOKEN,
        )
        (te_path,) = download_hf_artifacts(
            settings.QWEN_IMAGE_MODEL_DIR,
            (
                (
                    settings.QWEN_IMAGE_TE_REPO_ID,
                    settings.QWEN_IMAGE_TE_FILENAME,
                    None,
                    settings.QWEN_IMAGE_TE_QUANT_PATTERN,
                ),
            ),
            token=settings.HF_TOKEN,
        )
        (vae_path,) = download_hf_artifacts(
            settings.FLUX3_MODEL_DIR,
            (
                (
                    settings.FLUX3_REPO_ID,
                    settings.FLUX3_VAE_FILENAME,
                    settings.FLUX3_VAE_HF_PATH,
                    None,
                ),
            ),
            token=settings.HF_TOKEN,
        )
        return unet_path, te_path, vae_path

    def load_model(self) -> None:
        if self.is_loaded:
            return
        with self._lock:
            if self.is_loaded:
                return
            unet_path, te_path, vae_path = self._resolve_artifacts()
            dtype = torch.bfloat16 if self._device == "cuda" else torch.float32

            logger.info("Loading Qwen3-VL-8B GGUF text encoder for Ideogram 4.6...")
            text_encoder = Qwen3VLTextEncoder.from_gguf(te_path, dtype=dtype)

            logger.info("Loading Ideogram 4.6 W4A8/GPTQ DiT...")
            with torch.device("meta"):
                transformer = Ideogram4Transformer()
            load_w4a8_quant_checkpoint(transformer, unet_path, device="cpu", default_dtype=dtype)

            logger.info("Loading FLUX 2 VAE for Ideogram 4.6...")
            vae_dtype = torch.float16 if self._device == "cuda" else torch.float32
            vae = load_flux2_vae(vae_path, self._device, dtype=vae_dtype)

            self._text_encoder = text_encoder
            self._transformer = transformer
            self._vae = vae

    def unload_model(self) -> None:
        with self._infer_lock, self._lock:
            self._transformer = None
            self._text_encoder = None
            self._vae = None
            flush_vram()

    def generate_image(
        self,
        prompt: str,
        output_file_path: str,
        width: int = 832,
        height: int = 1216,
        steps: int = 12,
        cfg_scale: float = 1.0,
        reference_image_paths: list[str] | None = None,
        seed: int | None = None,
        negative_prompt: str | None = None,
    ) -> str:
        if not prompt or not prompt.strip():
            raise ValueError("prompt cannot be empty")
        ref_images = load_reference_images(reference_image_paths, self.MAX_REFERENCE_IMAGES)
        if not ref_images:
            validate_image_dimensions(width, height, self.DIMENSION_MINIMUM, self.DIMENSION_MULTIPLE)
        dest_path = prepare_output_path(output_file_path, allowed_extensions=SUPPORTED_IMAGE_EXTENSIONS)

        with self._infer_lock:
            if not self.is_loaded:
                self.load_model()
            if self._transformer is None or self._text_encoder is None or self._vae is None:
                raise RuntimeError("Ideogram 4.6 components not loaded")

            resolved_seed = resolve_seed(seed)
            logger.info(
                "Ideogram 4.6 %s: size=%dx%d steps=%d refs=%d seed=%d",
                "I2I" if ref_images else "T2I",
                ref_images[0].width if ref_images else width,
                ref_images[0].height if ref_images else height,
                steps,
                len(ref_images),
                resolved_seed,
            )
            with torch.inference_mode():
                image = sample_ideogram4(
                    transformer=self._transformer,
                    text_encoder=self._text_encoder,
                    vae=self._vae,
                    prompt=prompt.strip(),
                    width=width,
                    height=height,
                    steps=steps,
                    seed=resolved_seed,
                    device=self._device,
                    ref_images=ref_images,
                )
            write_image_atomically(dest_path, image)
        return str(dest_path)

