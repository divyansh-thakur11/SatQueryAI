"""
image_processor.py — Utilities for loading, validating, and preparing images
before they are sent to a vision model.

Keeping this logic separate means the vision service stays simple and we can
add spectral/normalisation pre-processing here later without touching the model
integration.
"""
from __future__ import annotations

import io
from pathlib import Path
from typing import Tuple

from PIL import Image, UnidentifiedImageError


# Supported input MIME types (extend for multispectral/SAR later)
SUPPORTED_TYPES = {
    "image/jpeg", "image/png", "image/webp", "image/tiff", "image/bmp", "image/gif"
}

# Maximum dimension for inference (larger images are resized proportionally)
MAX_INFERENCE_DIM = 1024


class ImageProcessingError(Exception):
    """Raised when an image cannot be loaded or validated."""


def validate_content_type(content_type: str) -> None:
    """Raise ImageProcessingError if the MIME type is not supported."""
    if content_type not in SUPPORTED_TYPES:
        raise ImageProcessingError(
            f"Unsupported image type '{content_type}'. "
            f"Supported types: {', '.join(sorted(SUPPORTED_TYPES))}"
        )


def load_image(path: Path) -> Image.Image:
    """Load an image from disk, raising ImageProcessingError on failure."""
    try:
        img = Image.open(path)
        img.load()  # force decode so errors surface early
        return img
    except (UnidentifiedImageError, OSError) as exc:
        raise ImageProcessingError(f"Cannot open image at {path}: {exc}") from exc


def prepare_for_inference(path: Path) -> Tuple[bytes, str]:
    """
    Load an image, optionally resize it, convert to JPEG bytes, and return
    (image_bytes, mime_type) ready for the vision model.

    Returns:
        A tuple of (raw_bytes, mime_type_string).
    """
    img = load_image(path)

    # Convert palette/RGBA modes to RGB for broad model compatibility
    if img.mode not in ("RGB", "L"):
        img = img.convert("RGB")

    # Resize if either dimension exceeds MAX_INFERENCE_DIM
    w, h = img.size
    if max(w, h) > MAX_INFERENCE_DIM:
        scale = MAX_INFERENCE_DIM / max(w, h)
        new_w, new_h = int(w * scale), int(h * scale)
        img = img.resize((new_w, new_h), Image.LANCZOS)

    buffer = io.BytesIO()
    img.save(buffer, format="JPEG", quality=90)
    return buffer.getvalue(), "image/jpeg"


def get_image_metadata(path: Path) -> dict:
    """Return basic metadata about a stored image (size, mode, format)."""
    try:
        img = load_image(path)
        return {
            "width": img.width,
            "height": img.height,
            "mode": img.mode,
            "format": img.format,
        }
    except ImageProcessingError:
        return {}
