"""
upload.py — POST /api/upload endpoint.

Accepts a multipart image upload, validates it, saves it to disk, and
returns a structured UploadResponse.
"""
from __future__ import annotations

import hashlib
import json
import mimetypes
import time
from pathlib import Path

import aiofiles
from fastapi import APIRouter, File, HTTPException, UploadFile, status
from fastapi.responses import FileResponse

from config import settings
from models.schemas import UploadResponse
from services.geospatial_raster import SingleRasterValidator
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


def build_upload_response_with_metadata(
    image_id: str,
    file_path: Path,
    original_filename: str,
    content_type: str,
    size_bytes: int,
) -> UploadResponse:
    """Inspect raster metadata on disk, persist sidecar .meta.json, and build UploadResponse."""
    val_res = SingleRasterValidator.validate(file_path, original_filename=original_filename)
    meta = val_res.metadata
    sidecar = settings.upload_path / f"{image_id}.meta.json"
    sidecar_payload = {
        "image_id": image_id,
        "stored_filename": file_path.name,
        "original_filename": original_filename,
        "content_type": content_type,
        "size_bytes": size_bytes,
        "valid": val_res.valid,
        "warnings": val_res.warnings,
        "errors": val_res.errors,
        "raster_meta": meta.to_dict() if meta else None,
    }
    try:
        sidecar.write_text(json.dumps(sidecar_payload, indent=2, default=str), encoding="utf-8")
    except Exception:
        pass

    return UploadResponse(
        image_id=image_id,
        filename=file_path.name,
        original_filename=original_filename,
        url=f"/api/images/{image_id}",
        size_bytes=size_bytes,
        content_type=content_type,
        width=meta.width if meta else None,
        height=meta.height if meta else None,
        band_count=meta.band_count if meta else None,
        dtype=meta.dtype if meta else None,
        driver=meta.driver if meta else None,
        crs=meta.crs if meta else None,
        transform=meta.transform if meta else None,
        bounds=meta.bounds if meta else None,
        nodata=meta.nodata if meta else None,
        has_nodata_pixels=meta.has_nodata_pixels if meta else None,
        nodata_pixel_count=meta.nodata_pixel_count if meta else None,
        nodata_pct=meta.nodata_pct if meta else None,
        inferred_modality=meta.inferred_modality if meta else None,
        modality_confidence=meta.modality_confidence if meta else None,
        requires_modality_confirmation=bool(meta.requires_modality_confirmation) if meta else True,
        acquisition_timestamp=meta.acquisition_timestamp if meta else None,
        warnings=val_res.warnings,
    )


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

    return build_upload_response_with_metadata(
        image_id=image_id,
        file_path=dest,
        original_filename=file.filename or safe_name,
        content_type=content_type,
        size_bytes=total_bytes,
    )


@router.get(
    "/images/{image_id}",
    summary="Retrieve a stored image by its ID",
    response_class=FileResponse,
)
async def get_image(image_id: str) -> FileResponse:
    """Serve a previously uploaded image by its image_id."""
    matches = [
        p for p in settings.upload_path.glob(f"{image_id}.*")
        if not p.name.endswith(".meta.json")
    ]
    if not matches:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No image found with id '{image_id}'.",
        )
    return FileResponse(path=str(matches[0]))


@router.get(
    "/images/{image_id}/metadata",
    response_model=UploadResponse,
    summary="Retrieve extracted geospatial and raster metadata for an uploaded image",
)
async def get_image_metadata_endpoint(image_id: str) -> UploadResponse:
    """Inspect and return real raster metadata (bands, dimensions, dtype, CRS, NoData, modality) for an uploaded image."""
    matches = [
        p for p in settings.upload_path.glob(f"{image_id}.*")
        if not p.name.endswith(".meta.json")
    ]
    if not matches:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No image found with id '{image_id}'.",
        )
    file_path = matches[0]
    sidecar = settings.upload_path / f"{image_id}.meta.json"
    orig_name = file_path.name
    if sidecar.exists():
        try:
            sc_data = json.loads(sidecar.read_text(encoding="utf-8"))
            orig_name = sc_data.get("original_filename") or file_path.name
        except Exception:
            pass
    content_type = mimetypes.guess_type(str(file_path))[0] or "image/jpeg"
    return build_upload_response_with_metadata(
        image_id=image_id,
        file_path=file_path,
        original_filename=orig_name,
        content_type=content_type,
        size_bytes=file_path.stat().st_size,
    )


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

