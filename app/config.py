import argparse
import os
from pathlib import Path
import sys

import torch


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Local Audio & Image Inference Service",
    )
    default_base = Path(__file__).resolve().parent.parent
    default_cache = default_base / "models"

    parser.add_argument(
        "--host",
        type=str,
        default=os.getenv("INFERENCE_HOST", "127.0.0.1"),
        help="Host address to bind the service",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.getenv("INFERENCE_PORT", "8000")),
        help="Port to bind the service",
    )
    parser.add_argument(
        "--cache-dir",
        type=str,
        default=os.getenv("INFERENCE_MODELS_CACHE", str(default_cache)),
        help="Base directory where model weights are stored",
    )
    parser.add_argument(
        "--hf-token",
        type=str,
        default=os.getenv("HF_TOKEN", None),
        help="Hugging Face personal access token",
    )

    args, _ = parser.parse_known_args(sys.argv[1:])
    return args


def _resolve_models_dir(raw_cache_dir: str) -> Path:
    """Resolve and validate the models cache directory.

    On Windows, ``Path.mkdir(parents=True)`` cannot create a drive root
    (e.g. ``E:\\\\``); if the drive is not mounted, ``mkdir`` fails with a
    cryptic ``FileNotFoundError``. We validate the path here and raise a
    clear ``RuntimeError`` instead.
    """
    clean_cache_dir = raw_cache_dir.strip('\'"').rstrip("\\/")
    if not clean_cache_dir:
        raise RuntimeError(
            "The --cache-dir value is empty. Pass a valid directory, "
            "e.g. --cache-dir C:\\scriptcast"
        )

    models_dir = Path(clean_cache_dir).resolve()

    if os.name == "nt":
        drive = models_dir.drive
        if drive and not Path(drive + os.sep).exists():
            raise RuntimeError(
                f"Cannot use --cache-dir '{models_dir}': drive "
                f"'{drive}' is not available. Check that the drive is "
                f"mounted or pass a different --cache-dir."
            )

    try:
        models_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise RuntimeError(
            f"Cannot create --cache-dir '{models_dir}': {exc}. "
            f"Check the path and permissions, or pass a different "
            f"--cache-dir."
        ) from exc

    return models_dir


class Settings:

    def __init__(self) -> None:
        args = parse_arguments()
        self.HOST: str = args.host
        self.PORT: int = args.port

        self.MODELS_DIR: Path = _resolve_models_dir(args.cache_dir)
        self.HF_TOKEN: str | None = args.hf_token

        self.DEVICE: str = "cuda" if torch.cuda.is_available() else "cpu"
        self.STABLE_AUDIO_MODEL_ID: str = "stabilityai/stable-audio-3-medium"
        self.TANGOFLUX_MODEL_ID: str = "declare-lab/TangoFlux"

        self.BREEZE_CODE_PATH: Path = self.MODELS_DIR / "breeze-tts"
        self.BREEZE_MODEL_PATH: Path = self.MODELS_DIR / "breeze-tts-2"

        self.OMNIVOICE_MODEL_PATH: Path = self.MODELS_DIR / "omnivoice"

        self.FLUX3_MODEL_DIR: Path = self.MODELS_DIR / "flux3-klein"
        self.FLUX3_REPO_ID: str = "black-forest-labs/flux-3-image-klein-comfy"
        self.FLUX3_UNET_HF_PATH: str = (
            "diffusion_models/flux3-image-klein-int8-convrot.safetensors"
        )
        self.FLUX3_TEXT_ENCODER_HF_PATH: str = (
            "text_encoders/qwen3vl_4b_int8_convrot.safetensors"
        )
        self.FLUX3_VAE_HF_PATH: str = "vae/flux2-vae.safetensors"

        self.FLUX3_UNET_FILENAME: str = "flux3-image-klein-int8-convrot.safetensors"
        self.FLUX3_TEXT_ENCODER_FILENAME: str = "qwen3vl_4b_int8_convrot.safetensors"
        self.FLUX3_VAE_FILENAME: str = "flux2-vae.safetensors"

        # --- Flux 3 Klein performance options (edit here) ---
        # VRAM policy for the transformer: "auto" (resident if it fits, otherwise
        # block streaming), "resident" (always keep it on the GPU) or "stream".
        self.FLUX3_OFFLOAD_MODE: str = "auto"
        # True: real INT8 tensor-core matmul in the transformer (W8A8, per-token
        # activation scale), much faster than bf16 on RTX 30 series. It quantizes
        # activations, so results can differ slightly; set False to compare.
        self.FLUX3_INT8_MATMUL: bool = True
        # Dtype of the FLUX.2 VAE on the GPU: "fp16" (like ComfyUI), "bf16" or "fp32".
        self.FLUX3_VAE_DTYPE: str = "fp16"

        # --- Ideogram 4.6 T2I ---
        self.IDEOGRAM4_MODEL_DIR: Path = self.MODELS_DIR / "ideogram4"
        self.IDEOGRAM4_REPO_ID: str = "tsolful/Ideogram_4.6_INT4tailmixGPTQ"
        self.IDEOGRAM4_UNET_HF_PATH: str = "ideogram_4.6_W4A8tailmix_GPTQ.safetensors"
        self.IDEOGRAM4_UNET_FILENAME: str = "ideogram_4.6_W4A8tailmix_GPTQ.safetensors"

        # --- Qwen Image 2.1 Turbo ---
        self.QWEN_IMAGE_MODEL_DIR: Path = self.MODELS_DIR / "qwen-image-2.1-turbo"
        self.QWEN_IMAGE_UNET_REPO_ID: str = "unsloth/Qwen-Image-2.1-Turbo-GGUF"
        self.QWEN_IMAGE_UNET_QUANT_PATTERN: str = "Q4_K_M"
        self.QWEN_IMAGE_UNET_FILENAME: str = "qwen-image-2.1-turbo-Q4_K_M.gguf"

        self.QWEN_IMAGE_TE_REPO_ID: str = "unsloth/Qwen3-VL-8B-Instruct-GGUF"
        self.QWEN_IMAGE_TE_QUANT_PATTERN: str = "UD-Q4_K_XL"
        self.QWEN_IMAGE_TE_FILENAME: str = "Qwen3-VL-8B-Instruct-UD-Q4_K_XL.gguf"
        self.QWEN_IMAGE_MMPROJ_PATTERN: str = "mmproj-F16"
        self.QWEN_IMAGE_MMPROJ_FILENAME: str = "Qwen3-VL-8B-Instruct-mmproj-F16.gguf"

        self.QWEN_IMAGE_VAE_REPO_ID: str = "unsloth/Qwen-Image-2.1-FP8"
        self.QWEN_IMAGE_VAE_PATTERN: str = "vae_bf16.safetensors"
        self.QWEN_IMAGE_VAE_FILENAME: str = "qwen_image_2.1_vae_bf16.safetensors"

        os.environ["HF_HOME"] = str(self.MODELS_DIR)
        os.environ["HUGGINGFACE_HUB_CACHE"] = str(self.MODELS_DIR)
        if self.HF_TOKEN:
            os.environ["HF_TOKEN"] = self.HF_TOKEN


settings = Settings()