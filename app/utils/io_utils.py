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
    """Validate and prepare an absolute output path for generated media."""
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
    fd, tmp_name = tempfile.mkstemp(
        dir=str(dest_path.parent),
        prefix=f".{dest_path.stem}.",
        suffix=dest_path.suffix,
    )
    os.close(fd)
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

    fd, tmp_name = tempfile.mkstemp(
        dir=str(dest_path.parent),
        prefix=f".{dest_path.stem}.",
        suffix=dest_path.suffix,
    )
    os.close(fd)
    try:
        image_to_save = image.convert("RGB") if resolved_format == "JPEG" else image
        image_to_save.save(tmp_name, format=resolved_format)
        os.replace(tmp_name, dest_path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise