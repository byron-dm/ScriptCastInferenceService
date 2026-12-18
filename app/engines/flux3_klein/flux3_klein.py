from collections import OrderedDict
import importlib
import logging
from pathlib import Path
import threading
from typing import Any

from safetensors import safe_open
import torch

from app.config import settings
from app.engines.base import BaseInferenceEngine, ImageProducer
from app.engines.flux3_klein.flux3_klein_arch import (
    Flux3KleinTransformer,
    sample_flux3_klein,
)
from app.engines.shared.flux2_vae import load_flux2_vae
from app.utils.io_utils import (
    SUPPORTED_IMAGE_EXTENSIONS,
    download_hf_artifacts,
    load_reference_images,
    prepare_output_path,
    validate_image_dimensions,
    write_image_atomically,
)
from app.utils.quant.convrot_quant import enable_int8_matmul, load_comfy_quant_checkpoint
from app.utils.seeding import resolve_seed
from app.utils.torch_utils import OffloadedWeights, flush_vram

logger = logging.getLogger(__name__)


def _rebuild_rope_modules(model: torch.nn.Module) -> None:
    # Rotary inv_freq buffers are omitted from checkpoints and left uninitialized after to_empty().
    for parent in model.modules():
        for name, child in list(parent.named_children()):
            if hasattr(child, "inv_freq") and hasattr(child, "config"):
                try:
                    new_mod = type(child)(config=child.config, device="cpu")
                except TypeError:
                    new_mod = type(child)(child.config)
                setattr(parent, name, new_mod)
                logger.info("Rotary rebuilt: %s.%s", type(parent).__name__, name)


class Flux3KleinEngine(BaseInferenceEngine, ImageProducer):
    """FLUX 3 Image Klein INT8-ConvRot engine running natively in Python 3.10."""

    MAX_REFERENCE_IMAGES = 10
    DIMENSION_MINIMUM = 512
    DIMENSION_MULTIPLE = 16
    COMFY_REPO_ID = settings.FLUX3_REPO_ID
    QWEN3VL_CONFIG_ID = "Qwen/Qwen3-VL-4B-Instruct"

    def __init__(self, model_dir: str | None = None) -> None:
        self._model_dir = Path(model_dir) if model_dir else settings.FLUX3_MODEL_DIR
        self._device: str = settings.DEVICE

        self._transformer: Flux3KleinTransformer | None = None
        self._text_encoder: Any = None
        self._tokenizer: Any = None
        self._vae: Any = None

        # CPU master copies + disposable GPU copies (see OffloadedWeights).
        self._text_offload: OffloadedWeights | None = None
        self._vae_offload: OffloadedWeights | None = None
        self._prompt_cache: OrderedDict[str, torch.Tensor] = OrderedDict()

        self._lock = threading.Lock()
        self._infer_lock = threading.Lock()

    @property
    def is_loaded(self) -> bool:
        return (
            self._transformer is not None
            and self._text_encoder is not None
            and self._vae is not None
        )

    def _ensure_artifacts(self) -> tuple[Path, Path, Path]:
        unet_path, te_path, vae_path = download_hf_artifacts(
            self._model_dir,
            (
                (self.COMFY_REPO_ID, settings.FLUX3_UNET_FILENAME, settings.FLUX3_UNET_HF_PATH, None),
                (self.COMFY_REPO_ID, settings.FLUX3_TEXT_ENCODER_FILENAME, settings.FLUX3_TEXT_ENCODER_HF_PATH, None),
                (self.COMFY_REPO_ID, settings.FLUX3_VAE_FILENAME, settings.FLUX3_VAE_HF_PATH, None),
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

            unet_path, te_path, vae_path = self._ensure_artifacts()
            transformers_mod = importlib.import_module("transformers")
            dtype = torch.bfloat16 if self._device == "cuda" else torch.float32

            # 1) Qwen3-VL-4B INT8-ConvRot text encoder
            logger.info("Loading Qwen3-VL-4B INT8-ConvRot text encoder...")
            te_config = transformers_mod.AutoConfig.from_pretrained(
                self.QWEN3VL_CONFIG_ID
            )
            with torch.device("meta"):
                text_encoder = transformers_mod.Qwen3VLForConditionalGeneration(
                    te_config
                )
            load_comfy_quant_checkpoint(
                text_encoder,
                te_path,
                device="cpu",
                default_dtype=dtype,
            )
            _rebuild_rope_modules(text_encoder)
            meta_left = [
                n
                for n, t in list(text_encoder.named_parameters())
                + list(text_encoder.named_buffers())
                if t.is_meta
            ]
            if meta_left:
                raise RuntimeError(f"Text encoder has uninitialized meta tensors: {meta_left[:10]}")

            tokenizer = transformers_mod.AutoTokenizer.from_pretrained(
                self.QWEN3VL_CONFIG_ID
            )

            # 2) FLUX 3 Klein INT8-ConvRot transformer
            with safe_open(str(unet_path), framework="pt", device="cpu") as f:
                has_flow_map = any("ref_time_in" in k for k in f.keys())
                has_fused_qkv = any(".qkv." in k for k in f.keys())

            with torch.device("meta"):
                transformer = Flux3KleinTransformer(
                    fused_qkv=has_fused_qkv,
                    flow_map=has_flow_map,
                )
            load_comfy_quant_checkpoint(
                transformer,
                unet_path,
                device="cpu",
                default_dtype=dtype,
            )

            # 3) FLUX 2 VAE in float32 with ComfyUI -> Diffusers key mapping
            logger.info("Loading FLUX 2 VAE...")
            vae = load_flux2_vae(vae_path, self._device)

            # 4) CPU master copies for cheap GPU upload/eviction (everything is on CPU here).
            transformer.setup_offload()
            enable_int8_matmul(transformer)  # no-op when settings.FLUX3_INT8_MATMUL is False
            text_offload = OffloadedWeights(text_encoder)
            vae_offload = OffloadedWeights(vae)
            logger.info(
                "Offload sizes: transformer=%.2f GiB, text_encoder=%.2f GiB, vae=%.2f GiB",
                (transformer.bytes_off_gpu()) / 1024**3,
                text_offload.nbytes / 1024**3,
                vae_offload.nbytes / 1024**3,
            )

            self._text_encoder = text_encoder
            self._tokenizer = tokenizer
            self._transformer = transformer
            self._vae = vae
            self._text_offload = text_offload
            self._vae_offload = vae_offload

    def unload_model(self) -> None:
        # Same lock order as generate_image (infer -> load) to avoid deadlocks.
        with self._infer_lock, self._lock:
            if self._transformer is not None:
                self._transformer.evict()
            if self._text_offload is not None:
                self._text_offload.to_cpu()
            if self._vae_offload is not None:
                self._vae_offload.to_cpu()
            self._transformer = None
            self._text_encoder = None
            self._tokenizer = None
            self._vae = None
            self._text_offload = None
            self._vae_offload = None
            self._prompt_cache.clear()
            flush_vram()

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
        if not prompt or not prompt.strip():
            raise ValueError("prompt cannot be empty")

        validate_image_dimensions(
            width, height, self.DIMENSION_MINIMUM, self.DIMENSION_MULTIPLE
        )
        dest_path = prepare_output_path(
            output_file_path,
            allowed_extensions=SUPPORTED_IMAGE_EXTENSIONS,
        )
        ref_images = load_reference_images(
            reference_image_paths, self.MAX_REFERENCE_IMAGES
        )

        with self._infer_lock:
            if not self.is_loaded:
                self.load_model()

            if (
                self._transformer is None
                or self._text_encoder is None
                or self._tokenizer is None
                or self._vae is None
            ):
                raise RuntimeError("FLUX 3 Klein components not loaded")

            resolved_seed = resolve_seed(seed)
            logger.info(
                "FLUX 3 Klein INT8-ConvRot: size=%dx%d steps=%d cfg=%s refs=%d seed=%d",
                width,
                height,
                steps,
                cfg_scale,
                len(ref_images),
                resolved_seed,
            )

            with torch.inference_mode():
                image = sample_flux3_klein(
                    transformer=self._transformer,
                    text_encoder=self._text_encoder,
                    tokenizer=self._tokenizer,
                    vae=self._vae,
                    prompt=prompt.strip(),
                    width=width,
                    height=height,
                    steps=steps,
                    cfg_scale=cfg_scale,
                    ref_images=ref_images,
                    seed=resolved_seed,
                    device=self._device,
                    text_offload=self._text_offload,
                    vae_offload=self._vae_offload,
                    prompt_cache=self._prompt_cache,
                )

            write_image_atomically(dest_path, image)

        return str(dest_path)