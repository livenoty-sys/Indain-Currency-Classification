"""FastAPI server for Indian Currency Classification."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app.model_service import (
    CLASS_NAMES,
    IMAGE_SIZE,
    MAX_IMAGE_BYTES,
    NUM_CHANNELS,
    CurrencyClassifierService,
    InvalidImageError,
    ModelLoadError,
)

logger = logging.getLogger("indian_currency_app")

APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parent
STATIC_DIR = APP_DIR / "static"

ALLOWED_EXTENSIONS: frozenset[str] = frozenset(
    {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".tif", ".tiff"}
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the saved TensorFlow/Keras model once when the server starts."""
    service = CurrencyClassifierService(PROJECT_ROOT)
    app.state.classifier = service
    app.state.model_error = None
    try:
        service.load()
        logger.info("Loaded currency classification model from %s", service.model_dir)
    except ModelLoadError as exc:
        app.state.model_error = str(exc)
        logger.error("Model failed to load at startup: %s", exc)
    yield


app = FastAPI(
    title="Indian Currency Classification",
    description=(
        "Experimental web interface for classifying Indian Rupee banknote images "
        "using the repository's pre-trained TensorFlow/Keras CNN model."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", include_in_schema=False)
async def index() -> FileResponse:
    """Serve the frontend single-page application."""
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
async def health(request: Request) -> dict[str, Any]:
    """Report server readiness, model status, and verified class mapping."""
    classifier: CurrencyClassifierService = request.app.state.classifier
    model_error: str | None = request.app.state.model_error
    loaded = classifier.model is not None and model_error is None
    return {
        "status": "ok" if loaded else "degraded",
        "model_loaded": loaded,
        "model_directory": classifier.model_dir_label,
        "classes": [f"₹{c}" for c in CLASS_NAMES],
        "class_names": list(CLASS_NAMES),
        "input_shape": [IMAGE_SIZE[0], IMAGE_SIZE[1], NUM_CHANNELS],
        "max_upload_mb": MAX_IMAGE_BYTES // (1024 * 1024),
        "error": model_error,
    }


@app.post("/api/predict")
async def predict(request: Request, file: UploadFile = File(...)) -> JSONResponse:
    """Classify an uploaded banknote image in memory without persisting it."""
    classifier: CurrencyClassifierService = request.app.state.classifier
    model_error: str | None = request.app.state.model_error

    if model_error or classifier.model is None:
        raise HTTPException(
            status_code=503,
            detail=model_error or "The classification model is not available.",
        )

    filename = file.filename or ""
    suffix = Path(filename).suffix.lower()
    content_type = (file.content_type or "").lower()

    if content_type and not content_type.startswith("image/"):
        raise HTTPException(
            status_code=400,
            detail=(
                f"Invalid file type '{content_type}'. "
                "Please upload a valid image file (JPG, PNG, WEBP, BMP, or GIF)."
            ),
        )
    if suffix and suffix not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Unsupported file extension '{suffix}'. "
                "Supported formats: JPG, JPEG, PNG, WEBP, BMP, GIF."
            ),
        )

    try:
        raw_bytes = await file.read(MAX_IMAGE_BYTES + 1)
    finally:
        await file.close()

    if len(raw_bytes) > MAX_IMAGE_BYTES:
        raise HTTPException(
            status_code=413,
            detail=(
                f"File exceeds the maximum allowed size of "
                f"{MAX_IMAGE_BYTES // (1024 * 1024)} MB."
            ),
        )

    try:
        result = await run_in_threadpool(classifier.predict, raw_bytes)
    except InvalidImageError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Prediction failed for uploaded image")
        raise HTTPException(
            status_code=500,
            detail="Prediction failed due to an internal inference error.",
        ) from exc

    return JSONResponse(
        content={
            "denomination": result.denomination,
            "display_label": result.display_label,
            "class_index": result.class_index,
            "confidence": result.confidence,
            "probabilities": result.probabilities,
            "model_info": {
                "model_directory": result.model_directory,
                "input_size": [IMAGE_SIZE[0], IMAGE_SIZE[1], NUM_CHANNELS],
                "preprocessing": (
                    "RGB, Keras smart_resize (bicubic, crop_to_aspect_ratio=True) "
                    "to 128x128, normalized to [0, 1] float32"
                ),
            },
        }
    )
