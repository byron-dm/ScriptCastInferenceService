import os
from pathlib import Path
import tempfile

import numpy as np
from PIL import Image
import soundfile as sf

SUPPORTED_AUDIO_EXTENSIONS = frozenset({".wav", ".flac"})
SUPPORTED_IMAGE_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg", ".webp"})


def prepare_output_path(
    output_file_path: str,
    allowed_extensions: frozenset[str] = SUPPORTED_AUDIO_EXTENSIONS,
) -> Path:
    """Validate and prepare an absolute, writable output path for generated media."""
    if not output_file_path:
        raise ValueError("output_file_path cannot be empty")

    dest_path = Path(output_file_path)

    if not dest_path.is_absolute():
        raise ValueError("output_file_path must be an absolute path")

    if dest_path.suffix.lower() not in allowed_extensions:
        raise ValueError(
            f"Unsupported extension: '{dest_path.suffix}'. "
            f"Use: {', '.join(sorted(allowed_extensions))}"
        )

    parent = dest_path.parent
    try:
        parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise ValueError(f"Cannot create directory {parent}: {exc}") from exc

    if not os.access(parent, os.W_OK):
        raise ValueError(f"No write permission for {parent}")

    if dest_path.exists() and not os.access(dest_path, os.W_OK):
        raise ValueError(f"Existing file is not writable: {dest_path}")

    return dest_path


def validate_image_dimensions(
    width: int,
    height: int,
    minimum: int,
    multiple: int,
) -> None:
    """Validate that image width and height meet minimum size and alignment constraints."""
    if width < minimum or height < minimum:
        raise ValueError(
            f"width and height must be at least {minimum}px. Received {width}x{height}."
        )
    if width % multiple != 0 or height % multiple != 0:
        raise ValueError(
            f"width and height must be multiples of {multiple}. Received {width}x{height}."
        )


def load_reference_images(
    reference_image_paths: list[str] | None,
    max_images: int,
) -> list[Image.Image]:
    """Validate absolute reference image paths and load them as RGB PIL images."""
    if not reference_image_paths:
        return []

    if len(reference_image_paths) > max_images:
        raise ValueError(
            f"At most {max_images} reference images are supported. "
            f"Received {len(reference_image_paths)}."
        )

    images: list[Image.Image] = []
    for raw_path in reference_image_paths:
        img_path = Path(raw_path)
        if not img_path.is_absolute():
            raise ValueError(f"Reference image path must be absolute: {raw_path}")
        if not img_path.is_file():
            raise ValueError(f"Reference image not found: {raw_path}")
        with Image.open(img_path) as opened:
            images.append(opened.convert("RGB"))
    return images


def _create_temp_sibling(dest_path: Path) -> str:
    fd, tmp_name = tempfile.mkstemp(
        dir=str(dest_path.parent),
        prefix=f".{dest_path.stem}.",
        suffix=dest_path.suffix,
    )
    os.close(fd)
    return tmp_name


def write_audio_atomically(
    dest_path: Path,
    data: np.ndarray,
    samplerate: int,
    output_format: str | None = None,
) -> None:
    """Write audio data to a temporary file and atomically replace destination."""
    resolved_format = output_format or (
        "FLAC" if dest_path.suffix.lower() == ".flac" else "WAV"
    )
    tmp_name = _create_temp_sibling(dest_path)
    try:
        sf.write(
            file=tmp_name,
            data=data,
            samplerate=samplerate,
            format=resolved_format,
            subtype="PCM_16",
        )
        os.replace(tmp_name, dest_path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def write_image_atomically(dest_path: Path, image: Image.Image) -> None:
    """Write a PIL Image to a temporary file and atomically replace destination."""
    ext = dest_path.suffix.lower()
    format_map = {
        ".png": "PNG",
        ".jpg": "JPEG",
        ".jpeg": "JPEG",
        ".webp": "WEBP",
    }
    resolved_format = format_map.get(ext, "PNG")
    tmp_name = _create_temp_sibling(dest_path)
    try:
        image_to_save = image.convert("RGB") if resolved_format == "JPEG" else image
        image_to_save.save(tmp_name, format=resolved_format)
        os.replace(tmp_name, dest_path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise