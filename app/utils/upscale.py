import logging
import math
from pathlib import Path

import numpy as np
from PIL import Image
from spandrel import ImageModelDescriptor, ModelLoader
import torch

logger = logging.getLogger(__name__)

SUPPORTED_UPSCALE_EXTENSIONS = (".pth", ".safetensors")


def _resolve_model_path(models_dir: Path, model_filename: str | None) -> Path:
    upscalers_dir = models_dir / "upscalers"
    upscalers_dir.mkdir(parents=True, exist_ok=True)

    if model_filename:
        candidate = upscalers_dir / model_filename
        if candidate.is_file():
            return candidate

    available_models = sorted(
        p for p in upscalers_dir.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_UPSCALE_EXTENSIONS
    )
    if available_models:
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


def _load_upscale_descriptor(model_path: Path, device: str) -> ImageModelDescriptor:
    loader = ModelLoader(device=torch.device("cpu"))
    descriptor = loader.load_from_file(str(model_path))

    if not isinstance(descriptor, ImageModelDescriptor):
        raise TypeError(
            f"Model '{model_path.name}' is not an image-to-image super-resolution model "
            f"(loaded {type(descriptor).__name__})."
        )

    descriptor.eval()
    descriptor.to(device=torch.device(device), dtype=torch.float32)
    return descriptor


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


def apply_image_upscale(
    image: Image.Image,
    models_dir: Path,
    upscale_width: int,
    upscale_height: int,
    model_filename: str | None = "4x-UltraSharp.pth",
    device: str = "cuda",
) -> Image.Image:
    """Apply a tiled super-resolution pass via Spandrel followed by Lanczos resize if needed."""
    model_path = _resolve_model_path(models_dir, model_filename)
    logger.info("Loading neural upscale model from %s", model_path)

    descriptor = _load_upscale_descriptor(model_path, device=device)

    img_np = np.array(image.convert("RGB"), dtype=np.float32) / 255.0
    tensor_img = torch.from_numpy(img_np).permute(2, 0, 1).unsqueeze(0).to(device)

    try:
        logger.info(
            "Running %s (%dx) neural upscale pass...",
            descriptor.architecture.name,
            descriptor.scale,
        )
        with torch.inference_mode():
            upscaled_tensor = _tiled_upscale(descriptor, tensor_img, tile_size=512, tile_overlap=32)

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
        del descriptor
        if str(device).startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()

    if (large_img.width, large_img.height) == (upscale_width, upscale_height):
        return large_img

    logger.info(
        "Resizing neural upscaled output (%dx%d) to target (%dx%d) via Lanczos...",
        large_img.width,
        large_img.height,
        upscale_width,
        upscale_height,
    )
    return large_img.resize((upscale_width, upscale_height), Image.Resampling.LANCZOS)


def maybe_upscale_image(
    image: Image.Image,
    upscale: bool,
    upscale_width: int | None,
    upscale_height: int | None,
    models_dir: Path,
    device: str,
) -> Image.Image:
    """Conditionally upscale image when enabled and target dimensions are provided."""
    if not upscale:
        return image
    if upscale_width is None or upscale_height is None:
        logger.warning(
            "Upscale requested but upscale_width or upscale_height is missing. "
            "Returning base generated image."
        )
        return image
    return apply_image_upscale(
        image=image,
        models_dir=models_dir,
        upscale_width=upscale_width,
        upscale_height=upscale_height,
        device=device,
    )