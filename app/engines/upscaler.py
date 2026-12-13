import logging
import math
from pathlib import Path
import threading

import numpy as np
from PIL import Image
from spandrel import ImageModelDescriptor, ModelLoader
import torch

from app.config import settings
from app.engines.base import BaseInferenceEngine, ImageUpscaler
from app.utils.io_utils import (
    SUPPORTED_IMAGE_EXTENSIONS,
    prepare_output_path,
    write_image_atomically,
)
from app.utils.torch_utils import flush_vram

logger = logging.getLogger(__name__)

SUPPORTED_UPSCALE_EXTENSIONS = (".pth", ".safetensors")
DEFAULT_UPSCALE_MODEL = "4x-UltraSharp.pth"


def _resolve_model_path(models_dir: Path, model_filename: str | None) -> Path:
    upscalers_dir = models_dir / "upscalers"
    upscalers_dir.mkdir(parents=True, exist_ok=True)

    if model_filename:
        candidate = upscalers_dir / model_filename
        if candidate.is_file():
            return candidate

    available_models = sorted(
        p
        for p in upscalers_dir.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_UPSCALE_EXTENSIONS
    )
    if available_models:
        if model_filename:
            logger.warning(
                "Specified upscale model '%s' not found. Falling back to: %s",
                model_filename,
                available_models[0].name,
            )
        return available_models[0]

    raise FileNotFoundError(
        f"No upscale model found in '{upscalers_dir}'. "
        f"Please place at least one .pth or .safetensors file inside this directory."
    )


def _tiled_upscale(
    descriptor: ImageModelDescriptor,
    img_tensor: torch.Tensor,
    tile_size: int = 512,
    tile_overlap: int = 32,
) -> torch.Tensor:
    batch, channel, height, width = img_tensor.shape
    scale = descriptor.scale
    output_shape = (batch, channel, height * scale, width * scale)
    output = img_tensor.new_zeros(output_shape)

    tiles_x = math.ceil(width / tile_size)
    tiles_y = math.ceil(height / tile_size)

    for y in range(tiles_y):
        for x in range(tiles_x):
            ofs_x = x * tile_size
            ofs_y = y * tile_size

            input_start_x = max(ofs_x - tile_overlap, 0)
            input_end_x = min(ofs_x + tile_size + tile_overlap, width)
            input_start_y = max(ofs_y - tile_overlap, 0)
            input_end_y = min(ofs_y + tile_size + tile_overlap, height)

            input_tile = img_tensor[:, :, input_start_y:input_end_y, input_start_x:input_end_x]
            output_tile = descriptor(input_tile)

            output_start_x = ofs_x * scale
            output_end_x = min((ofs_x + tile_size) * scale, width * scale)
            output_start_y = ofs_y * scale
            output_end_y = min((ofs_y + tile_size) * scale, height * scale)

            output_start_x_tile = (ofs_x - input_start_x) * scale
            output_end_x_tile = output_start_x_tile + (output_end_x - output_start_x)
            output_start_y_tile = (ofs_y - input_start_y) * scale
            output_end_y_tile = output_start_y_tile + (output_end_y - output_start_y)

            output[:, :, output_start_y:output_end_y, output_start_x:output_end_x] = output_tile[
                :, :, output_start_y_tile:output_end_y_tile, output_start_x_tile:output_end_x_tile
            ]

    return output


class SpandrelUpscalerEngine(BaseInferenceEngine, ImageUpscaler):
    """Super-resolution engine backed by Spandrel image-to-image models."""

    MIN_DIMENSION = 64
    MAX_DIMENSION = 8192

    def __init__(
        self,
        models_dir: Path | None = None,
        default_model_filename: str = DEFAULT_UPSCALE_MODEL,
    ) -> None:
        self._models_dir = models_dir if models_dir is not None else settings.MODELS_DIR
        self._default_model_filename = default_model_filename
        self._device: str = settings.DEVICE
        self._descriptor: ImageModelDescriptor | None = None
        self._loaded_model_path: Path | None = None
        self._lock = threading.Lock()
        self._infer_lock = threading.Lock()

    @property
    def is_loaded(self) -> bool:
        return self._descriptor is not None

    def _load_descriptor(self, model_filename: str | None) -> ImageModelDescriptor:
        target_name = model_filename or self._default_model_filename
        model_path = _resolve_model_path(self._models_dir, target_name)

        if self._descriptor is not None and self._loaded_model_path == model_path:
            return self._descriptor

        with self._lock:
            if self._descriptor is not None and self._loaded_model_path == model_path:
                return self._descriptor

            if self._descriptor is not None:
                self._descriptor = None
                self._loaded_model_path = None
                flush_vram()

            logger.info("Loading neural upscale model from %s", model_path)
            loader = ModelLoader(device=torch.device("cpu"))
            descriptor = loader.load_from_file(str(model_path))
            if not isinstance(descriptor, ImageModelDescriptor):
                raise TypeError(
                    f"Model '{model_path.name}' is not an image-to-image super-resolution model "
                    f"(loaded {type(descriptor).__name__})."
                )
            descriptor.eval()
            descriptor.to(device=torch.device(self._device), dtype=torch.float32)

            self._descriptor = descriptor
            self._loaded_model_path = model_path
            return descriptor

    def load_model(self) -> None:
        self._load_descriptor(self._default_model_filename)

    def unload_model(self) -> None:
        with self._infer_lock, self._lock:
            self._descriptor = None
            self._loaded_model_path = None
            flush_vram()

    @classmethod
    def _validate_target_dimensions(cls, width: int | None, height: int | None) -> tuple[int, int]:
        if width is None or height is None:
            logger.error(
                "Upscale target dimensions are required (received width=%s, height=%s).",
                width,
                height,
            )
            raise ValueError("width and height are required for image upscaling.")
        if (
            width < cls.MIN_DIMENSION
            or height < cls.MIN_DIMENSION
            or width > cls.MAX_DIMENSION
            or height > cls.MAX_DIMENSION
        ):
            logger.error(
                "Invalid upscale dimensions %dx%d: must be between %d and %d pixels.",
                width,
                height,
                cls.MIN_DIMENSION,
                cls.MAX_DIMENSION,
            )
            raise ValueError(
                f"width and height must be between {cls.MIN_DIMENSION} and {cls.MAX_DIMENSION}px. "
                f"Received {width}x{height}."
            )
        return width, height

    @staticmethod
    def _load_input_image(input_file_path: str) -> Image.Image:
        if not input_file_path:
            raise ValueError("input_file_path cannot be empty")
        in_path = Path(input_file_path)
        if not in_path.is_absolute():
            raise ValueError(f"input_file_path must be an absolute path: {input_file_path}")
        if not in_path.is_file():
            raise ValueError(f"Input image not found: {input_file_path}")
        if in_path.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
            raise ValueError(
                f"Unsupported input image extension '{in_path.suffix}'. "
                f"Use: {', '.join(sorted(SUPPORTED_IMAGE_EXTENSIONS))}"
            )
        with Image.open(in_path) as opened:
            return opened.convert("RGB")

    def upscale_image(
        self,
        input_file_path: str,
        output_file_path: str,
        width: int,
        height: int,
        model_filename: str | None = None,
    ) -> str:
        target_w, target_h = self._validate_target_dimensions(width, height)
        source_image = self._load_input_image(input_file_path)
        dest_path = prepare_output_path(
            output_file_path,
            allowed_extensions=SUPPORTED_IMAGE_EXTENSIONS,
        )

        with self._infer_lock:
            descriptor = self._load_descriptor(model_filename)
            img_np = np.array(source_image, dtype=np.float32) / 255.0
            tensor_img = torch.from_numpy(img_np).permute(2, 0, 1).unsqueeze(0).to(self._device)

            try:
                logger.info(
                    "Running %s (%dx) neural upscale pass (%dx%d -> %dx%d)...",
                    descriptor.architecture.name,
                    descriptor.scale,
                    source_image.width,
                    source_image.height,
                    target_w,
                    target_h,
                )
                with torch.inference_mode():
                    upscaled_tensor = _tiled_upscale(
                        descriptor, tensor_img, tile_size=512, tile_overlap=32
                    )

                decoded = (
                    upscaled_tensor[0]
                    .permute(1, 2, 0)
                    .clamp(0.0, 1.0)
                    .mul(255.0)
                    .round()
                    .to(torch.uint8)
                    .cpu()
                    .numpy()
                )
                large_img = Image.fromarray(decoded)
            finally:
                del tensor_img
                flush_vram()

            if (large_img.width, large_img.height) != (target_w, target_h):
                logger.info(
                    "Resizing neural upscaled output (%dx%d) to target (%dx%d) via Lanczos...",
                    large_img.width,
                    large_img.height,
                    target_w,
                    target_h,
                )
                final_img = large_img.resize((target_w, target_h), Image.Resampling.LANCZOS)
            else:
                final_img = large_img

            write_image_atomically(dest_path, final_img)

        return str(dest_path)