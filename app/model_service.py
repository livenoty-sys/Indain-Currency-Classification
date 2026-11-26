"""Model loading, exact notebook preprocessing, and in-memory inference."""

from __future__ import annotations

import io
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import tensorflow as tf
from PIL import Image, ImageOps, UnidentifiedImageError

# Verified against Currency_Classification.ipynb (Cells 6 and 29) and train/ subdirectories:
# image_dataset_from_directory(..., class_names=['10', '20', '50', '100', '200', '500', '2000'])
CLASS_NAMES: tuple[str, ...] = ("10", "20", "50", "100", "200", "500", "2000")
IMAGE_SIZE: tuple[int, int] = (128, 128)
NUM_CHANNELS: int = 3
INTERPOLATION: str = "bicubic"
MAX_IMAGE_BYTES: int = 10 * 1024 * 1024  # 10 MB

SUPPORTED_PIL_FORMATS: frozenset[str] = frozenset(
    {"JPEG", "PNG", "BMP", "GIF", "WEBP", "TIFF"}
)

if hasattr(tf.keras.utils, "smart_resize"):
    _smart_resize = tf.keras.utils.smart_resize
else:
    _smart_resize = tf.keras.preprocessing.image.smart_resize


class InvalidImageError(ValueError):
    """Raised when uploaded bytes cannot be decoded as a supported image."""


class ModelLoadError(RuntimeError):
    """Raised when the saved TensorFlow/Keras model cannot be loaded or verified."""


@dataclass(frozen=True)
class PredictionResult:
    """Structured prediction output for a single banknote image."""

    denomination: str
    display_label: str
    class_index: int
    confidence: float
    probabilities: list[dict[str, Any]]
    model_directory: str


def _resolve_model_dir(project_root: Path) -> Path:
    env_path = os.environ.get("CURRENCY_MODEL_DIR", "").strip()
    if env_path:
        candidate = Path(env_path)
        return candidate if candidate.is_absolute() else (project_root / candidate)
    return project_root / "model"


def preprocess_image_bytes(raw_bytes: bytes) -> tf.Tensor:
    """Decode and preprocess raw image bytes in memory to match the notebook pipeline.

    Notebook preprocessing (Currency_Classification.ipynb Cells 6-8, 23-25):
      - color_mode='rgb' (3 channels)
      - image_size=(128, 128)
      - interpolation='bicubic'
      - crop_to_aspect_ratio=True (uses Keras smart_resize)
      - normalization: tf.cast(image / 255., tf.float32)
    """
    if not raw_bytes:
        raise InvalidImageError("The uploaded file is empty.")
    if len(raw_bytes) > MAX_IMAGE_BYTES:
        raise InvalidImageError(
            f"Image exceeds the {MAX_IMAGE_BYTES // (1024 * 1024)} MB size limit."
        )

    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            if img.format not in SUPPORTED_PIL_FORMATS:
                raise InvalidImageError(
                    f"Unsupported image format ({img.format or 'unknown'}). "
                    "Please upload a JPG, PNG, WEBP, BMP, or GIF image."
                )
            exif = img.getexif()
            orientation = exif.get(274, 1) if exif else 1
            pil_rgb = ImageOps.exif_transpose(img).convert("RGB")
            pil_rgb.load()
            np_rgb = np.asarray(pil_rgb, dtype=np.uint8)
            pil_format = img.format
    except InvalidImageError:
        raise
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise InvalidImageError(
            "The uploaded file is not a valid or readable image."
        ) from exc

    # Use tf.image.decode_image directly when the file format is natively supported
    # and no EXIF rotation is needed so decoding matches image_dataset_from_directory byte-for-byte.
    if pil_format in {"JPEG", "PNG", "BMP", "GIF"} and orientation == 1:
        try:
            image_tensor = tf.image.decode_image(
                raw_bytes, channels=NUM_CHANNELS, expand_animations=False
            )
            if image_tensor.shape.rank != 3:
                raise InvalidImageError("Expected a 2D color image.")
        except tf.errors.InvalidArgumentError:
            image_tensor = tf.convert_to_tensor(np_rgb, dtype=tf.uint8)
    else:
        image_tensor = tf.convert_to_tensor(np_rgb, dtype=tf.uint8)

    resized = _smart_resize(image_tensor, IMAGE_SIZE, interpolation=INTERPOLATION)
    normalized = tf.cast(resized / 255.0, tf.float32)
    return tf.expand_dims(normalized, axis=0)


class CurrencyClassifierService:
    """Holds a loaded Keras SavedModel and runs in-memory banknote classification."""

    def __init__(self, project_root: Path) -> None:
        self.project_root = project_root
        self.model_dir = _resolve_model_dir(project_root)
        self.model: tf.keras.Model | None = None
        self.model_dir_label = self.model_dir.name

    def load(self) -> None:
        """Load and validate the saved TensorFlow/Keras model once at startup."""
        if not self.model_dir.exists():
            raise ModelLoadError(
                f"Saved model directory not found at '{self.model_dir}'."
            )

        try:
            loaded = tf.keras.models.load_model(str(self.model_dir))
        except Exception as exc:
            raise ModelLoadError(
                f"Failed to load TensorFlow/Keras model from '{self.model_dir}': {exc}"
            ) from exc

        output_shape = getattr(loaded, "output_shape", None)
        if not output_shape or output_shape[-1] != len(CLASS_NAMES):
            raise ModelLoadError(
                f"Unexpected model output shape {output_shape}; expected last dimension "
                f"{len(CLASS_NAMES)} for classes {list(CLASS_NAMES)}."
            )

        input_shape = getattr(loaded, "input_shape", None)
        expected_tail = (IMAGE_SIZE[0], IMAGE_SIZE[1], NUM_CHANNELS)
        if not input_shape or tuple(input_shape[1:]) != expected_tail:
            raise ModelLoadError(
                f"Unexpected model input shape {input_shape}; expected (*, {expected_tail})."
            )

        # Warm up once with a zero tensor so the first HTTP request is fast.
        dummy = tf.zeros((1, IMAGE_SIZE[0], IMAGE_SIZE[1], NUM_CHANNELS), dtype=tf.float32)
        warmup_out = loaded(dummy, training=False)
        if tuple(warmup_out.shape) != (1, len(CLASS_NAMES)):
            raise ModelLoadError(
                f"Model inference check returned shape {tuple(warmup_out.shape)}, "
                f"expected (1, {len(CLASS_NAMES)})."
            )

        self.model = loaded

    def predict(self, raw_bytes: bytes) -> PredictionResult:
        """Run preprocessing and classification entirely in memory."""
        if self.model is None:
            raise ModelLoadError("Classifier model is not loaded.")

        batch = preprocess_image_bytes(raw_bytes)
        probs_tensor = self.model(batch, training=False)
        probs = probs_tensor.numpy()[0].astype(float)

        if probs.shape != (len(CLASS_NAMES),) or not np.all(np.isfinite(probs)):
            raise RuntimeError("Model returned invalid probability values.")

        best_idx = int(np.argmax(probs))
        best_denom = CLASS_NAMES[best_idx]
        best_conf = float(probs[best_idx])

        breakdown = [
            {
                "denomination": denom,
                "display_label": f"₹{denom}",
                "class_index": idx,
                "probability": float(probs[idx]),
            }
            for idx, denom in enumerate(CLASS_NAMES)
        ]
        breakdown.sort(key=lambda item: item["probability"], reverse=True)

        return PredictionResult(
            denomination=best_denom,
            display_label=f"₹{best_denom}",
            class_index=best_idx,
            confidence=best_conf,
            probabilities=breakdown,
            model_directory=self.model_dir_label,
        )
