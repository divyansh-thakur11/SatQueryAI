"""
demo.py — Demo/Sample Dataset API.

Provides a backend endpoint that 'uploads' the bundled test_satellite.jpg
so that the frontend's 'Load Sample' button can get a real image_id without
requiring the user to manually pick a file.
"""
from __future__ import annotations

import hashlib
import mimetypes
import shutil
import time
from pathlib import Path

from fastapi import APIRouter, HTTPException, status

from api.upload import build_upload_response_with_metadata
from config import settings
from models.schemas import UploadResponse

router = APIRouter(prefix="/api/demo", tags=["Demo"])

# Resolve the project root so we can find the bundled sample images
_BACKEND_DIR = Path(__file__).resolve().parent.parent          # backend/
_PROJECT_ROOT = _BACKEND_DIR.parent                            # SatQueryAI/

# Prefer authentic remote-sensing samples in data/samples/, falling back to test_satellite.jpg
_AUTHENTIC_SINGLE = _PROJECT_ROOT / "data" / "samples" / "optical_sar" / "sentinel2_optical_river.png"
_AUTHENTIC_SAR = _PROJECT_ROOT / "data" / "samples" / "optical_sar" / "sentinel1_sar_river.png"
_AUTHENTIC_BEFORE = _PROJECT_ROOT / "data" / "samples" / "change_detection" / "levir_t1_before.png"
_AUTHENTIC_AFTER = _PROJECT_ROOT / "data" / "samples" / "change_detection" / "levir_t2_after.png"
_FALLBACK_SINGLE = _PROJECT_ROOT / "test_satellite.jpg"


def _ensure_demo_image(source: Path, label: str, original_name: str | None = None) -> UploadResponse:
    """
    Copy the source image into the uploads folder (if not already present)
    and return an UploadResponse with full raster metadata and a deterministic image_id.
    """
    if not source.exists() and _FALLBACK_SINGLE.exists():
        source = _FALLBACK_SINGLE

    if not source.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Demo image '{source.name}' not found in project.",
        )

    stable_key = f"demo-{label}-{source.name}"
    image_id = hashlib.sha1(stable_key.encode()).hexdigest()[:16]
    ext = source.suffix.lower() or ".png"
    dest_name = f"{image_id}{ext}"
    dest = settings.upload_path / dest_name

    if not dest.exists():
        settings.upload_path.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, dest)

    size_bytes = dest.stat().st_size
    ctype = mimetypes.guess_type(str(source))[0] or ("image/png" if ext == ".png" else "image/jpeg")

    return build_upload_response_with_metadata(
        image_id=image_id,
        file_path=dest,
        original_filename=original_name or source.name,
        content_type=ctype,
        size_bytes=size_bytes,
    )


@router.get("/sample/single", response_model=UploadResponse)
async def get_demo_single():
    """Return an UploadResponse for the bundled single-image Sentinel-2 remote-sensing sample."""
    return _ensure_demo_image(_AUTHENTIC_SINGLE, "single", "sentinel2_optical_river.png")


@router.get("/sample/before", response_model=UploadResponse)
async def get_demo_before():
    """Return an UploadResponse for the T1 (before) LEVIR-CD bi-temporal demo image."""
    return _ensure_demo_image(_AUTHENTIC_BEFORE, "before", "levir_t1_before.png")


@router.get("/sample/after", response_model=UploadResponse)
async def get_demo_after():
    """Return an UploadResponse for the T2 (after) LEVIR-CD bi-temporal demo image."""
    return _ensure_demo_image(_AUTHENTIC_AFTER, "after", "levir_t2_after.png")


@router.get("/sample/optical", response_model=UploadResponse)
async def get_demo_optical():
    """Return an UploadResponse for the Optical (Sentinel-2) cross-modal sample."""
    return _ensure_demo_image(_AUTHENTIC_SINGLE, "optical", "sentinel2_optical_river.png")


@router.get("/sample/sar", response_model=UploadResponse)
async def get_demo_sar():
    """Return an UploadResponse for the SAR (Sentinel-1) cross-modal sample."""
    return _ensure_demo_image(_AUTHENTIC_SAR, "sar", "sentinel1_sar_river.png")
