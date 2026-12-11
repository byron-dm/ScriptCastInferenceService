import logging
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.config import settings
from app.engines.base import (
    AudioCueProducer,
    ImageProducer,
    VoiceDesignProducer,
    VoiceProducer,
)
from app.engines.manager import engine_manager
from app.utils.io_utils import (
    SUPPORTED_AUDIO_EXTENSIONS,
    SUPPORTED_IMAGE_EXTENSIONS,
)

logger = logging.getLogger(__name__)

app = FastAPI(
    title="Multimodal Inference Service",
    version="1.7.0",
    description=(
        "Multi-engine synthesis microservice "
        "(Audio, Voice Cloning, Voice Design, Image Generation)"
    ),
)

MAX_AUDIO_DURATION_SECONDS = 300.0


def _validate_output_file_path(
    raw_path: str, allowed_extensions: frozenset[str]
) -> str:
    path = Path(raw_path)
    if not path.is_absolute():
        raise ValueError("output_file_path must be an absolute path")
    if path.suffix.lower() not in allowed_extensions:
        raise ValueError(
            f"output_file_path must end with {', '.join(sorted(allowed_extensions))}"
        )
    return raw_path


# --- Exception Handlers ---


@app.exception_handler(ValueError)
@app.exception_handler(TypeError)
def handle_client_error(_request: Request, exc: Exception) -> JSONResponse:
    return JSONResponse(status_code=400, content={"detail": str(exc)})


@app.exception_handler(Exception)
def handle_internal_error(request: Request, exc: Exception) -> JSONResponse:
    logger.exception("Unhandled error on %s %s", request.method, request.url.path)
    return JSONResponse(status_code=500, content={"detail": str(exc)})


# --- DTOs ---


class _StrictRequestModel(BaseModel):
    """Base request DTO rejecting unknown fields to catch typos early."""

    model_config = ConfigDict(extra="forbid")


class _AudioOutputRequest(_StrictRequestModel):
    output_file_path: str = Field(
        ..., description="Target file path (.flac or .wav)"
    )

    @field_validator("output_file_path")
    @classmethod
    def validate_output_path(cls, v: str) -> str:
        return _validate_output_file_path(v, SUPPORTED_AUDIO_EXTENSIONS)


class RenderAudioRequest(_AudioOutputRequest):
    engine_name: str = Field(
        default="stable-audio-3", description="Target sound/cue engine"
    )
    prompt: str = Field(
        ..., min_length=1, description="Prompt describing sound or music"
    )
    duration_seconds: float = Field(
        ...,
        gt=0.0,
        le=MAX_AUDIO_DURATION_SECONDS,
        description="Duration in seconds",
    )
    seed: int | None = Field(default=None, description="Signed 32-bit seed")
    steps: int = Field(default=8, ge=1, le=250, description="Inference steps")
    cfg_scale: float = Field(default=1.0, ge=1.0, le=15.0)
    sampler_type: str = Field(default="pingpong")


class RenderVoiceCloneRequest(_AudioOutputRequest):
    engine_name: str = Field(
        default="breeze",
        description="Voice cloning engine. Available engines are derived dynamically.",
    )
    text: str = Field(..., min_length=1, description="Speech content to synthesize")
    reference_audio_path: str = Field(
        ..., description="Absolute path to the reference audio to clone"
    )
    reference_text: str | None = Field(
        default=None,
        description=(
            "Exact transcript of the reference audio. "
            "Required for breeze; optional for omnivoice (Whisper transcribes)."
        ),
    )
    instruction: str | None = Field(
        default=None,
        description="Voice direction instruction (used by breeze; ignored by omnivoice)",
    )
    cfg_scale: float = Field(
        default=4.0,
        ge=0.1,
        le=10.0,
        description=(
            "CFG scale for Voice Direction. Ignored (forced to 1.0) when "
            "'instruction' is not provided, because Breeze Voice Clone has no "
            "negative prompt."
        ),
    )
    speed: float = Field(
        default=1.0,
        gt=0.2,
        le=3.0,
        description="Speech rate (currently unused by both engines)",
    )
    language: str | None = Field(
        default=None,
        description=(
            "Language of the text to synthesize (e.g. 'spanish'). "
            "Used by omnivoice; ignored by breeze."
        ),
    )
    seed: int | None = Field(default=None, description="Seed; -1 or null = random")


class RenderVoiceDesignRequest(_AudioOutputRequest):
    engine_name: str = Field(
        default="breeze",
        description="Voice design engine. Available engines are derived dynamically.",
    )
    text: str = Field(..., min_length=1, description="Speech content to synthesize")
    instruction: str = Field(
        ...,
        min_length=1,
        description="Description of the target voice and delivery style",
    )
    cfg_scale: float = Field(
        default=4.0, ge=0.1, le=10.0, description="CFG scale for instruction adherence"
    )
    seed: int | None = Field(
        default=None,
        description="Seed; -1 or null = random. Different seeds yield different voices.",
    )


class RenderImageRequest(_StrictRequestModel):
    engine_name: str = Field(
        default="flux3-klein",
        description="Image generation engine. Available engines are derived dynamically.",
    )
    prompt: str = Field(
        ..., min_length=1, description="Detailed scene caption or edit instruction"
    )
    negative_prompt: str | None = Field(
        default=None, description="Optional negative prompt"
    )
    output_file_path: str = Field(
        ..., description="Target image file path (.png, .jpg, .jpeg, or .webp)"
    )
    width: int = Field(
        default=1344,
        ge=64,
        le=4096,
        description="Output width in pixels",
    )
    height: int = Field(
        default=768,
        ge=64,
        le=4096,
        description="Output height in pixels",
    )
    steps: int = Field(
        default=8, ge=1, le=100, description="Denoising inference steps"
    )
    cfg_scale: float = Field(
        default=1.0, ge=0.1, le=20.0, description="Guidance scale"
    )
    reference_image_paths: list[str] | None = Field(
        default=None,
        description="Optional list of absolute reference image paths",
    )
    seed: int | None = Field(
        default=None, description="Seed; -1 or null = random"
    )
    upscale: bool = Field(
        default=False, description="Optional post-generation upscale flag"
    )
    upscale_width: int | None = Field(
        default=None, description="Target width after upscale"
    )
    upscale_height: int | None = Field(
        default=None, description="Target height after upscale"
    )

    @field_validator("output_file_path")
    @classmethod
    def validate_output_path(cls, v: str) -> str:
        return _validate_output_file_path(v, SUPPORTED_IMAGE_EXTENSIONS)


class RenderResponse(BaseModel):
    status: str
    file_path: str


# --- Endpoints ---


@app.get("/health")
def health_check() -> dict:
    return {
        "status": "healthy",
        "engines": engine_manager.get_status(),
        "device": settings.DEVICE,
        "cache_dir": str(settings.MODELS_DIR),
    }


@app.post("/unload/{engine_name}")
def unload_engine(engine_name: str) -> dict[str, str]:
    engine_manager.unload_engine(engine_name)
    return {"status": "success", "message": f"Engine '{engine_name}' unloaded."}


@app.post("/unload_all")
def unload_all_engines() -> dict[str, str]:
    engine_manager.unload_all()
    return {"status": "success", "message": "All engines unloaded."}


@app.post("/render_audio", response_model=RenderResponse)
def render_audio(request: RenderAudioRequest) -> RenderResponse:
    engine = engine_manager.get_engine_by_type(
        request.engine_name, AudioCueProducer
    )
    saved_path = engine.generate_cue(
        prompt=request.prompt,
        duration_seconds=request.duration_seconds,
        output_file_path=request.output_file_path,
        steps=request.steps,
        cfg_scale=request.cfg_scale,
        sampler_type=request.sampler_type,
        seed=request.seed,
    )
    return RenderResponse(status="success", file_path=saved_path)


@app.post("/render_voice_clone", response_model=RenderResponse)
def render_voice_clone(request: RenderVoiceCloneRequest) -> RenderResponse:
    engine = engine_manager.get_engine_by_type(
        request.engine_name, VoiceProducer
    )
    saved_path = engine.generate_voice(
        text=request.text,
        output_file_path=request.output_file_path,
        reference_audio_path=request.reference_audio_path,
        reference_text=request.reference_text,
        instruction=request.instruction,
        cfg_scale=request.cfg_scale,
        speed=request.speed,
        language=request.language,
        seed=request.seed,
    )
    return RenderResponse(status="success", file_path=saved_path)


@app.post("/render_voice_design", response_model=RenderResponse)
def render_voice_design(request: RenderVoiceDesignRequest) -> RenderResponse:
    engine = engine_manager.get_engine_by_type(
        request.engine_name, VoiceDesignProducer
    )
    saved_path = engine.generate_voice_design(
        text=request.text,
        instruction=request.instruction,
        output_file_path=request.output_file_path,
        cfg_scale=request.cfg_scale,
        seed=request.seed,
    )
    return RenderResponse(status="success", file_path=saved_path)


@app.post("/render_image", response_model=RenderResponse)
def render_image(request: RenderImageRequest) -> RenderResponse:
    engine = engine_manager.get_engine_by_type(
        request.engine_name, ImageProducer
    )
    saved_path = engine.generate_image(
        prompt=request.prompt,
        output_file_path=request.output_file_path,
        width=request.width,
        height=request.height,
        steps=request.steps,
        cfg_scale=request.cfg_scale,
        reference_image_paths=request.reference_image_paths,
        seed=request.seed,
        negative_prompt=request.negative_prompt,
        upscale=request.upscale,
        upscale_width=request.upscale_width,
        upscale_height=request.upscale_height,
    )
    return RenderResponse(status="success", file_path=saved_path)