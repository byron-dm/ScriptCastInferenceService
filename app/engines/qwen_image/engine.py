import importlib
import logging
from pathlib import Path
import shutil
import threading
from typing import Any

import torch

from app.config import settings
from app.engines.base import BaseInferenceEngine, ImageProducer
from app.engines.qwen_image.dit import QwenImage21Transformer, sample_qwen_image_21
from app.engines.qwen_image.text_encoder import Qwen3VLTextEncoder, Qwen3VLVisionEncoder
from app.engines.qwen_image.vae import QwenImageVAE
from app.utils.io_utils import (
    SUPPORTED_IMAGE_EXTENSIONS,
    load_reference_images,
    prepare_output_path,
    validate_image_dimensions,
    write_image_atomically,
)
from app.utils.seeding import resolve_seed
from app.utils.upscale import maybe_upscale_image

logger = logging.getLogger(__name__)


class QwenImageEngine(BaseInferenceEngine, ImageProducer):
    """Qwen Image 2.1 Turbo GGUF engine running natively in Python with low-RAM offloading."""

    MAX_REFERENCE_IMAGES = 10
    DIMENSION_MINIMUM = 512
    DIMENSION_MULTIPLE = 16

    def __init__(self, model_dir: str | None = None) -> None:
        self._model_dir = Path(model_dir) if model_dir else settings.QWEN_IMAGE_MODEL_DIR
        self._device: str = settings.DEVICE

        self._transformer: QwenImage21Transformer | None = None
        self._text_encoder: Qwen3VLTextEncoder | None = None
        self._vision_encoder: Qwen3VLVisionEncoder | None = None
        self._vae: QwenImageVAE | None = None

        self._lock = threading.Lock()
        self._infer_lock = threading.Lock()

    @property
    def is_loaded(self) -> bool:
        return (
            self._transformer is not None
            and self._text_encoder is not None
            and self._vae is not None
        )

    @staticmethod
    def _download_matching_artifact(
        hf_hub: Any,
        api: Any,
        repo_id: str,
        pattern: str,
        dest_path: Path,
        staging_dir: Path,
    ) -> None:
        if dest_path.is_file() and dest_path.stat().st_size > 0:
            return

        repo_files = api.list_repo_files(repo_id=repo_id)
        matches = [f for f in repo_files if pattern.lower() in f.lower()]
        if not matches:
            raise FileNotFoundError(
                f"No file matching '{pattern}' found in '{repo_id}'. Available: {repo_files}"
            )

        hf_filename = sorted(matches, key=len)[0]
        logger.info("Downloading %s (%s) -> %s...", repo_id, hf_filename, dest_path)
        downloaded = hf_hub.hf_hub_download(
            repo_id=repo_id,
            filename=hf_filename,
            local_dir=str(staging_dir),
        )
        shutil.move(downloaded, str(dest_path))

    def _ensure_artifacts(self) -> tuple[Path, Path, Path, Path]:
        self._model_dir.mkdir(parents=True, exist_ok=True)
        unet_path = self._model_dir / settings.QWEN_IMAGE_UNET_FILENAME
        te_path = self._model_dir / settings.QWEN_IMAGE_TE_FILENAME
        vision_proj_path = self._model_dir / settings.QWEN_IMAGE_MMPROJ_FILENAME
        vae_path = self._model_dir / settings.QWEN_IMAGE_VAE_FILENAME

        required_paths = (unet_path, te_path, vision_proj_path, vae_path)
        if all(p.is_file() and p.stat().st_size > 0 for p in required_paths):
            return unet_path, te_path, vision_proj_path, vae_path

        hf_hub = importlib.import_module("huggingface_hub")
        api = hf_hub.HfApi(token=settings.HF_TOKEN)
        staging_dir = self._model_dir / ".hf_staging"

        try:
            self._download_matching_artifact(
                hf_hub,
                api,
                settings.QWEN_IMAGE_UNET_REPO_ID,
                settings.QWEN_IMAGE_UNET_QUANT_PATTERN,
                unet_path,
                staging_dir,
            )
            self._download_matching_artifact(
                hf_hub,
                api,
                settings.QWEN_IMAGE_TE_REPO_ID,
                settings.QWEN_IMAGE_TE_QUANT_PATTERN,
                te_path,
                staging_dir,
            )
            self._download_matching_artifact(
                hf_hub,
                api,
                settings.QWEN_IMAGE_TE_REPO_ID,
                settings.QWEN_IMAGE_MMPROJ_PATTERN,
                vision_proj_path,
                staging_dir,
            )
            self._download_matching_artifact(
                hf_hub,
                api,
                settings.QWEN_IMAGE_VAE_REPO_ID,
                settings.QWEN_IMAGE_VAE_PATTERN,
                vae_path,
                staging_dir,
            )
        finally:
            if staging_dir.exists():
                shutil.rmtree(staging_dir, ignore_errors=True)

        return unet_path, te_path, vision_proj_path, vae_path

    def load_model(self) -> None:
        if self.is_loaded:
            return

        with self._lock:
            if self.is_loaded:
                return

            unet_path, te_path, vision_proj_path, vae_path = self._ensure_artifacts()
            dtype = torch.bfloat16 if self._device == "cuda" else torch.float32

            logger.info("Loading Qwen3-VL-8B GGUF text encoder...")
            text_encoder = Qwen3VLTextEncoder.from_gguf(te_path, dtype=dtype)

            logger.info("Loading Qwen3-VL-8B multimodal projector vision encoder...")
            vision_encoder = Qwen3VLVisionEncoder.from_vision_proj_gguf(vision_proj_path, dtype=dtype)

            logger.info("Loading Qwen Image 2.1 Turbo GGUF DiT...")
            transformer = QwenImage21Transformer.from_gguf(unet_path, dtype=dtype)

            logger.info("Loading Qwen Image 2.1 BF16 VAE...")
            vae = QwenImageVAE.from_safetensors(vae_path, dtype=dtype)

            self._text_encoder = text_encoder
            self._vision_encoder = vision_encoder
            self._transformer = transformer
            self._vae = vae

    def unload_model(self) -> None:
        with self._lock:
            self._transformer = None
            self._text_encoder = None
            self._vision_encoder = None
            self._vae = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def generate_image(
        self,
        prompt: str,
        output_file_path: str,
        width: int = 1024,
        height: int = 1024,
        steps: int = 8,
        cfg_scale: float = 1.0,
        reference_image_paths: list[str] | None = None,
        seed: int | None = None,
        negative_prompt: str | None = None,
        upscale: bool = False,
        upscale_width: int | None = None,
        upscale_height: int | None = None,
    ) -> str:
        if not prompt or not prompt.strip():
            raise ValueError("prompt cannot be empty")

        validate_image_dimensions(
            width, height, self.DIMENSION_MINIMUM, self.DIMENSION_MULTIPLE
        )
        ref_images = load_reference_images(
            reference_image_paths, self.MAX_REFERENCE_IMAGES
        )
        dest_path = prepare_output_path(
            output_file_path,
            allowed_extensions=SUPPORTED_IMAGE_EXTENSIONS,
        )

        with self._infer_lock:
            if not self.is_loaded:
                self.load_model()

            if (
                self._transformer is None
                or self._text_encoder is None
                or self._vae is None
            ):
                raise RuntimeError("Qwen Image 2.1 components not loaded")

            resolved_seed = resolve_seed(seed)
            logger.info(
                "Qwen Image 2.1 Turbo: size=%dx%d steps=%d cfg=%s refs=%d seed=%d",
                width,
                height,
                steps,
                cfg_scale,
                len(ref_images),
                resolved_seed,
            )

            with torch.inference_mode():
                image = sample_qwen_image_21(
                    transformer=self._transformer,
                    text_encoder=self._text_encoder,
                    vision_encoder=self._vision_encoder,
                    vae=self._vae,
                    prompt=prompt.strip(),
                    negative_prompt=negative_prompt,
                    width=width,
                    height=height,
                    steps=steps,
                    cfg_scale=cfg_scale,
                    ref_images=ref_images,
                    seed=resolved_seed,
                    device=self._device,
                )

            image = maybe_upscale_image(
                image=image,
                upscale=upscale,
                upscale_width=upscale_width,
                upscale_height=upscale_height,
                models_dir=settings.MODELS_DIR,
                device=self._device,
            )
            write_image_atomically(dest_path, image)

        return str(dest_path)