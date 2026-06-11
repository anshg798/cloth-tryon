"""
Virtual Try-On Backend Service
Uses yisol/IDM-VTON via HuggingFace Space (ZeroGPU)
Result image is returned as base64 directly in the JSON response.
No files are written to disk.
"""

import io
import uuid
import time
import base64
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, UploadFile, HTTPException, Request, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.tryon import TryOnPipeline
from app.schemas import TryOnResponse, HealthResponse, ErrorResponse
from app.config import settings
from app.middleware import RateLimitMiddleware

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("virtual-tryon")
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)

pipeline: TryOnPipeline | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global pipeline
    logger.info("Starting Virtual Try-On Service...")
    pipeline = TryOnPipeline(
        device=settings.DEVICE,
        model_id=settings.HF_SPACE,
        mixed_precision=settings.MIXED_PRECISION,
    )
    pipeline.load()
    yield
    if pipeline:
        pipeline.unload()


app = FastAPI(
    title="Virtual Try-On API",
    description="Upload a person image and garment image. Get back a base64 try-on result.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.add_middleware(
    RateLimitMiddleware,
    requests_per_minute=settings.RATE_LIMIT_RPM,
)


def get_pipeline() -> TryOnPipeline:
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Pipeline not initialised yet.")
    return pipeline


@app.get("/", tags=["Meta"])
async def root():
    return {"service": "Virtual Try-On API", "version": "1.0.0", "status": "running", "docs": "/docs"}


@app.get("/health", response_model=HealthResponse, tags=["Meta"])
async def health(pipe: TryOnPipeline = Depends(get_pipeline)):
    return HealthResponse(
        status="healthy",
        model=settings.HF_SPACE,
        device=settings.DEVICE,
        pipeline_ready=pipe.is_ready,
    )


@app.post(
    "/try-on",
    response_model=TryOnResponse,
    tags=["Try-On"],
    summary="Virtual Clothing Try-On",
    description=(
        "Upload a **person image** and a **garment image**. "
        "Returns the try-on result as a **base64-encoded PNG** inside the JSON response. "
        "No files are stored on the server."
    ),
)
async def virtual_try_on(
    person_image:  UploadFile = File(..., description="Photo of the person (JPEG/PNG, ≤10 MB)"),
    garment_image: UploadFile = File(..., description="Photo of the garment (JPEG/PNG, ≤10 MB)"),
    garment_type:  str = "upper",   # upper | lower | full
    num_steps:     int = 20,
    guidance_scale: float = 2.0,
    seed:          int = -1,
    pipe: TryOnPipeline = Depends(get_pipeline),
):
    _validate_upload(person_image,  "person_image")
    _validate_upload(garment_image, "garment_image")

    if garment_type not in ("upper", "lower", "full"):
        raise HTTPException(status_code=422, detail="garment_type must be 'upper', 'lower', or 'full'.")

    num_steps      = max(10, min(num_steps, 50))
    guidance_scale = max(1.0, min(guidance_scale, 5.0))

    request_id = str(uuid.uuid4())
    logger.info(f"[{request_id}] Try-on | garment_type={garment_type} steps={num_steps}")
    start = time.time()

    try:
        person_bytes  = await person_image.read()
        garment_bytes = await garment_image.read()

        result_image = pipe.run(
            person_bytes=person_bytes,
            garment_bytes=garment_bytes,
            garment_type=garment_type,
            num_inference_steps=num_steps,
            guidance_scale=guidance_scale,
            seed=seed,
        )

        # Encode result image as base64 PNG — no disk I/O
        buf = io.BytesIO()
        result_image.save(buf, format="PNG")
        image_b64 = base64.b64encode(buf.getvalue()).decode("utf-8")

        elapsed = round(time.time() - start, 2)
        logger.info(f"[{request_id}] Done in {elapsed}s")

        return TryOnResponse(
            request_id=request_id,
            status="success",
            image_base64=image_b64,
            processing_time_seconds=elapsed,
        )

    except Exception as exc:
        logger.exception(f"[{request_id}] Failed: {exc}")
        raise HTTPException(status_code=500, detail=f"Try-on failed: {str(exc)}")


@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    return JSONResponse(
        status_code=exc.status_code,
        content=ErrorResponse(error=exc.detail, status_code=exc.status_code).model_dump(),
    )


def _validate_upload(upload: UploadFile, field: str):
    allowed = {"image/jpeg", "image/png", "image/webp"}
    if upload.content_type not in allowed:
        raise HTTPException(
            status_code=422,
            detail=f"'{field}' must be JPEG, PNG, or WebP. Got: {upload.content_type}",
        )
    if upload.size and upload.size > 10 * 1024 * 1024:
        raise HTTPException(status_code=413, detail=f"'{field}' exceeds 10 MB limit.")
