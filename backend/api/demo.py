"""
demo.py — Demo/Sample Dataset API.

Provides a backend endpoint that 'uploads' the bundled test_satellite.jpg
so that the frontend's 'Load Sample' button can get a real image_id without
requiring the user to manually pick a file.
"""
from __future__ import annotations

import hashlib
import shutil
import time
from pathlib import Path

from fastapi import APIRouter, HTTPException, status

from config import settings
from models.schemas import UploadResponse

router = APIRouter(prefix="/api/demo", tags=["Demo"])

# Resolve the project root so we can find the bundled test images
_BACKEND_DIR = Path(__file__).resolve().parent.parent          # backend/
_PROJECT_ROOT = _BACKEND_DIR.parent                            # SatQueryAI/

# Two sample images we ship with the repo. We fall back gracefully if missing.
_SAMPLE_SINGLE = _PROJECT_ROOT / "test_satellite.jpg"

# For bi-temporal we re-use the same image for both T1 and T2 (demo only).
# A real pair would be two distinct acquisitions.
_SAMPLE_BEFORE = _PROJECT_ROOT / "test_satellite.jpg"
_SAMPLE_AFTER  = _PROJECT_ROOT / "test_satellite.jpg"


def _ensure_demo_image(source: Path, label: str) -> UploadResponse:
    """
    Copy the source image into the uploads folder (if not already present)
    and return an UploadResponse with a deterministic image_id.
    """
    if not source.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Demo image '{source.name}' not found in project root. "
                   f"Please add a file named '{source.name}' to the project root.",
        )

    # Deterministic ID so we don't keep copying on every request
    stable_key = f"demo-{label}-{source.name}"
    image_id = hashlib.sha1(stable_key.encode()).hexdigest()[:16]
    dest_name = f"{image_id}.jpg"
    dest = settings.upload_path / dest_name

    if not dest.exists():
        settings.upload_path.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, dest)

    size_bytes = dest.stat().st_size

    return UploadResponse(
        image_id=image_id,
        filename=dest_name,
        url=f"/api/images/{image_id}",
        size_bytes=size_bytes,
        content_type="image/jpeg",
    )


@router.get("/sample/single", response_model=UploadResponse)
async def get_demo_single():
    """Return an UploadResponse for the bundled single-image demo dataset."""
    return _ensure_demo_image(_SAMPLE_SINGLE, "single")


@router.get("/sample/before", response_model=UploadResponse)
async def get_demo_before():
    """Return an UploadResponse for the T1 (before) bi-temporal demo image."""
    return _ensure_demo_image(_SAMPLE_BEFORE, "before")


@router.get("/sample/after", response_model=UploadResponse)
async def get_demo_after():
    """Return an UploadResponse for the T2 (after) bi-temporal demo image."""
    return _ensure_demo_image(_SAMPLE_AFTER, "after")
