"""
upload.py — POST /api/upload endpoint.

Accepts a multipart image upload, validates it, saves it to disk, and
returns a structured UploadResponse.
"""
from __future__ import annotations

import hashlib
import mimetypes
import time
from pathlib import Path

import aiofiles
from fastapi import APIRouter, File, HTTPException, UploadFile, status
from fastapi.responses import FileResponse

from config import settings
from models.schemas import UploadResponse
from services.image_processor import SUPPORTED_TYPES, ImageProcessingError

router = APIRouter()


def _generate_image_id(filename: str) -> str:
    """Generate a unique image ID from filename + current timestamp."""
    raw = f"{filename}-{time.time_ns()}"
    return hashlib.sha1(raw.encode()).hexdigest()[:16]


def _safe_filename(original: str, image_id: str) -> str:
    """Return a collision-safe filename preserving the original extension."""
    suffix = Path(original).suffix.lower() or ".jpg"
    return f"{image_id}{suffix}"


@router.post(
    "/upload",
    response_model=UploadResponse,
    summary="Upload a satellite/remote-sensing image",
    status_code=status.HTTP_201_CREATED,
)
async def upload_image(file: UploadFile = File(...)) -> UploadResponse:
    """
    Accept an image file, validate it, store it, and return its ID and URL.

    - **file**: The image to upload (JPEG, PNG, WebP, TIFF, BMP, GIF).
    """
    # ── Content-type guard ──────────────────────────────────────────────────
    content_type = file.content_type or mimetypes.guess_type(file.filename or "")[0] or ""
    if content_type not in SUPPORTED_TYPES:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=f"Unsupported file type '{content_type}'. "
                   f"Accepted: {', '.join(sorted(SUPPORTED_TYPES))}",
        )

    # ── Size guard (read in chunks) ─────────────────────────────────────────
    image_id = _generate_image_id(file.filename or "upload")
    safe_name = _safe_filename(file.filename or "upload", image_id)
    dest: Path = settings.upload_path / safe_name

    total_bytes = 0
    chunk_size = 1024 * 64  # 64 KB chunks

    try:
        async with aiofiles.open(dest, "wb") as out:
            while True:
                chunk = await file.read(chunk_size)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > settings.max_upload_size:
                    dest.unlink(missing_ok=True)
                    raise HTTPException(
                        status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                        detail=f"File exceeds maximum size of "
                               f"{settings.max_upload_size // 1024 // 1024} MB.",
                    )
                await out.write(chunk)
    except HTTPException:
        raise
    except Exception as exc:
        dest.unlink(missing_ok=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to save file: {exc}",
        ) from exc

    return UploadResponse(
        image_id=image_id,
        filename=safe_name,
        url=f"/api/images/{image_id}",
        size_bytes=total_bytes,
        content_type=content_type,
    )


@router.get(
    "/images/{image_id}",
    summary="Retrieve a stored image by its ID",
    response_class=FileResponse,
)
async def get_image(image_id: str) -> FileResponse:
    """Serve a previously uploaded image by its image_id."""
    # Find the file (extension may vary)
    matches = list(settings.upload_path.glob(f"{image_id}.*"))
    if not matches:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No image found with id '{image_id}'.",
        )
    return FileResponse(path=str(matches[0]))


@router.get(
    "/outputs/{filename}",
    summary="Retrieve a generated output file (e.g. change mask) by filename",
    response_class=FileResponse,
)
async def get_output_file(filename: str) -> FileResponse:
    """Serve a generated output file (such as a change detection mask) by filename."""
    out_dir = settings.changeformer_output_path.resolve()
    target = (out_dir / filename).resolve()
    if not target.is_file() or target.parent != out_dir:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Output file '{filename}' not found.",
        )
    return FileResponse(path=str(target), media_type="image/png")

