import logging
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator

from app.config import settings
from app.engines.base import (
    AudioCueProducer,
    ImageProducer,
    VoiceDesignProducer,
    VoiceProducer,
)
from app.engines.manager import engine_manager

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
SUPPORTED_AUDIO_EXTENSIONS = {".wav", ".flac"}
SUPPORTED_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}


# --- DTOs ---


class RenderAudioRequest(BaseModel):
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
    output_file_path: str = Field(
        ..., description="Target file path (.flac or .wav)"
    )
    seed: int | None = Field(default=None, description="Signed 32-bit seed")
    steps: int = Field(default=8, ge=1, le=250, description="Inference steps")
    cfg_scale: float = Field(default=1.0, ge=1.0, le=15.0)
    sampler_type: str = Field(default="pingpong")

    @field_validator("output_file_path")
    @classmethod
    def validate_output_path(cls, v: str) -> str:
        p = Path(v)
        if not p.is_absolute():
            raise ValueError("output_file_path must be an absolute path")
        if p.suffix.lower() not in SUPPORTED_AUDIO_EXTENSIONS:
            raise ValueError("output_file_path must end with .wav or .flac")
        return v


class RenderVoiceCloneRequest(BaseModel):
    engine_name: str = Field(
        default="breeze",
        description="Voice cloning engine. Available engines are derived dynamically.",
    )
    text: str = Field(..., min_length=1, description="Speech content to synthesize")
    output_file_path: str = Field(
        ..., description="Target file path (.flac or .wav)"
    )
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


class RenderVoiceDesignRequest(BaseModel):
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
    output_file_path: str = Field(
        ..., description="Target file path (.flac or .wav)"
    )
    cfg_scale: float = Field(
        default=4.0, ge=0.1, le=10.0, description="CFG scale for instruction adherence"
    )
    seed: int | None = Field(
        default=None,
        description="Seed; -1 or null = random. Different seeds yield different voices.",
    )


class RenderImageRequest(BaseModel):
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
        p = Path(v)
        if not p.is_absolute():
            raise ValueError("output_file_path must be an absolute path")
        if p.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
            raise ValueError(
                "output_file_path must end with .png, .jpg, .jpeg, or .webp"
            )
        return v


class RenderResponse(BaseModel):
    status: str
    file_path: str


# --- Endpoints ---


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "engines": engine_manager.get_status(),
        "device": settings.DEVICE,
        "cache_dir": str(settings.MODELS_DIR),
    }


@app.post("/unload/{engine_name}")
def unload_engine(engine_name: str):
    """Unload a specific engine to free VRAM."""
    try:
        engine_manager.unload_engine(engine_name)
        return {"status": "success", "message": f"Engine '{engine_name}' unloaded."}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        logger.exception("Unhandled error while unloading engine '%s'", engine_name)
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/unload_all")
def unload_all_engines():
    """Unload all registered engines to free VRAM."""
    try:
        for name in engine_manager.get_status().keys():
            engine_manager.unload_engine(name)
        return {"status": "success", "message": "All engines unloaded."}
    except Exception as exc:
        logger.exception("Unhandled error while unloading all engines")
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/render_audio", response_model=RenderResponse)
def render_audio(request: RenderAudioRequest):
    try:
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
    except (ValueError, TypeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        logger.exception(
            "Unhandled error during audio rendering (engine='%s')",
            request.engine_name,
        )
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/render_voice_clone", response_model=RenderResponse)
def render_voice_clone(request: RenderVoiceCloneRequest):
    try:
        available_engines = engine_manager.get_engines_by_interface(VoiceProducer)
        if request.engine_name not in available_engines:
            raise ValueError(
                f"Unsupported voice cloning engine '{request.engine_name}'. "
                f"Available: {', '.join(available_engines)}"
            )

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
    except (ValueError, TypeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        logger.exception(
            "Unhandled error during voice clone rendering (engine='%s')",
            request.engine_name,
        )
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/render_voice_design", response_model=RenderResponse)
def render_voice_design(request: RenderVoiceDesignRequest):
    try:
        available_engines = engine_manager.get_engines_by_interface(VoiceDesignProducer)
        if request.engine_name not in available_engines:
            raise ValueError(
                f"Voice design is only supported by: "
                f"{', '.join(available_engines)}. "
                f"Received engine_name='{request.engine_name}'."
            )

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
    except (ValueError, TypeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        logger.exception(
            "Unhandled error during voice design rendering (engine='%s')",
            request.engine_name,
        )
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/render_image", response_model=RenderResponse)
def render_image(request: RenderImageRequest):
    try:
        available_engines = engine_manager.get_engines_by_interface(ImageProducer)
        if request.engine_name not in available_engines:
            raise ValueError(
                f"Unsupported image generation engine '{request.engine_name}'. "
                f"Available: {', '.join(available_engines)}"
            )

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
    except (ValueError, TypeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        logger.exception(
            "Unhandled error during image rendering (engine='%s')",
            request.engine_name,
        )
        raise HTTPException(status_code=500, detail=str(exc))