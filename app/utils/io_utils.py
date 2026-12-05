import importlib
import logging
import os
from pathlib import Path
import shutil
import tempfile

import numpy as np
from collections.abc import Iterable
from PIL import Image
import soundfile as sf

logger = logging.getLogger(__name__)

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


def download_hf_artifact(
    repo_id: str,
    dest_path: Path,
    *,
    filename: str | None = None,
    pattern: str | None = None,
    token: str | None = None,
) -> Path:
    """Download a Hugging Face Hub file (by exact path or substring pattern) into dest_path."""
    if dest_path.is_file() and dest_path.stat().st_size > 0:
        return dest_path

    if filename is None and pattern is None:
        raise ValueError("Either 'filename' or 'pattern' must be provided.")

    hf_hub = importlib.import_module("huggingface_hub")
    resolved_filename = filename
    if resolved_filename is None:
        assert pattern is not None
        api = hf_hub.HfApi(token=token)
        repo_files = api.list_repo_files(repo_id=repo_id)
        matches = [f for f in repo_files if pattern.lower() in f.lower()]
        if not matches:
            raise FileNotFoundError(
                f"No file matching '{pattern}' found in '{repo_id}'. Available: {repo_files}"
            )
        resolved_filename = sorted(matches, key=len)[0]

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    staging_dir = dest_path.parent / ".hf_staging"
    logger.info("Downloading %s (%s) -> %s...", repo_id, resolved_filename, dest_path)
    try:
        downloaded = hf_hub.hf_hub_download(
            repo_id=repo_id,
            filename=resolved_filename,
            local_dir=str(staging_dir),
            token=token,
        )
        shutil.move(downloaded, str(dest_path))
    finally:
        if staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)

    return dest_path

def download_hf_artifacts(
    model_dir: Path,
    artifacts: Iterable[tuple[str, str, str | None, str | None]],
    *,
    token: str | None = None,
) -> tuple[Path, ...]:
    """Ensure model_dir exists and download a sequence of (repo_id, local_name, filename, pattern) specs."""
    model_dir.mkdir(parents=True, exist_ok=True)
    return tuple(
        download_hf_artifact(
            repo_id,
            model_dir / local_name,
            filename=filename,
            pattern=pattern,
            token=token,
        )
        for repo_id, local_name, filename, pattern in artifacts
    )

def normalize_audio_peaks(audio: np.ndarray) -> np.ndarray:
    """Peak-normalize a float32 audio array and clamp samples to [-1.0, 1.0]."""
    max_val = float(np.max(np.abs(audio)))
    if max_val > 0.0:
        audio = audio / max_val
    return np.clip(audio, -1.0, 1.0)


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