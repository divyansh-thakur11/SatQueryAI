"""
schemas.py — Pydantic models for all API request/response bodies.

Extended for Phase 2A backward-compatible multi-asset queries.
image_id and image_ids serve as API ingress compatibility fields that are
immediately normalized into canonical InputBundle objects by the application layer.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field, model_validator


# ── Upload ──────────────────────────────────────────────────────────────────

class UploadResponse(BaseModel):
    image_id: str = Field(..., description="Unique identifier for the uploaded image")
    filename: str = Field(..., description="Stored filename on disk")
    original_filename: Optional[str] = Field(None, description="Original uploaded filename")
    url: str = Field(..., description="URL to retrieve/display the image")
    size_bytes: int = Field(..., description="File size in bytes")
    content_type: str = Field(..., description="Detected MIME type")
    width: Optional[int] = Field(None, description="Raster width in pixels")
    height: Optional[int] = Field(None, description="Raster height in pixels")
    band_count: Optional[int] = Field(None, description="Actual number of raster bands")
    dtype: Optional[str] = Field(None, description="Raster band data type (e.g. uint8, uint16, float32)")
    driver: Optional[str] = Field(None, description="GDAL/Rasterio format driver (e.g. GTiff, PNG, JPEG)")
    crs: Optional[str] = Field(None, description="Coordinate Reference System (e.g. EPSG:4326), null if uncalibrated")
    transform: Optional[List[float]] = Field(None, description="6-element affine geospatial transform")
    bounds: Optional[Dict[str, float]] = Field(None, description="Geospatial bounding box {left, bottom, right, top}")
    nodata: Optional[float] = Field(None, description="Configured NoData value if present")
    has_nodata_pixels: Optional[bool] = Field(None, description="Whether NoData pixels were detected in band 1")
    nodata_pixel_count: Optional[int] = Field(None, description="Count of NoData pixels in band 1")
    nodata_pct: Optional[float] = Field(None, description="Percentage of NoData pixels in band 1")
    inferred_modality: Optional[str] = Field(None, description="Inferred modality: optical, multispectral, sar, or unknown")
    modality_confidence: Optional[str] = Field(None, description="Confidence of modality inference: high, medium, unreliable")
    requires_modality_confirmation: bool = Field(False, description="True when user should confirm modality explicitly")
    acquisition_timestamp: Optional[str] = Field(None, description="Extracted acquisition date/timestamp if available")
    warnings: List[str] = Field(default_factory=list, description="Validation and metadata warnings")


# ── Personalization ──────────────────────────────────────────────────────────

class PersonalizationConfig(BaseModel):
    expertise_level: str = Field(..., description="beginner, intermediate, or advanced")
    preferred_detail: str = Field(..., description="simple, balanced, or technical")
    domain: str = Field(..., description="User's domain context (e.g. agriculture, general)")


# ── Query ────────────────────────────────────────────────────────────────────

class QueryRequest(BaseModel):
    # Backward compatibility: existing frontend sends `image_id`
    image_id: Optional[str] = Field(None, description="Single image ID (legacy compatibility)")
    # Future/multi-image: send list of image IDs (e.g. bi-temporal pair, cross-modal pair)
    image_ids: Optional[List[str]] = Field(None, description="List of image IDs for multi-asset queries")
    input_type: Optional[str] = Field(None, description="Input configuration: SINGLE, BI_TEMPORAL, CROSS_MODAL")
    task_hint: Optional[str] = Field(None, description="Optional explicit task hint (vqa, captioning, grounding, land_cover_classification)")
    query: str = Field(..., min_length=1, max_length=2000, description="Natural-language question about the image(s)")
    asset_metadata: Optional[Dict[str, Any]] = Field(default_factory=dict, description="Optional metadata per asset (modalities, timestamps)")
    personalization: Optional[PersonalizationConfig] = Field(None, description="Optional profile for tailoring the response")

    @model_validator(mode="before")
    @classmethod
    def check_at_least_one_id(cls, data: Any) -> Any:
        if isinstance(data, dict):
            img_id = data.get("image_id")
            img_ids = data.get("image_ids")
            if not img_id and not img_ids:
                raise ValueError("Either 'image_id' or 'image_ids' must be provided.")
            # Normalize single image_id into image_ids if image_ids not given
            if img_id and not img_ids:
                data["image_ids"] = [img_id]
            q = data.get("query")
            if q is not None and not str(q).strip():
                raise ValueError("Query cannot be empty or whitespace only.")
        return data


class QueryResponse(BaseModel):
    answer: str = Field(..., description="Model's natural-language answer")
    query_type: str = Field(..., description="Classified query / task category")
    confidence: Optional[float] = Field(None, description="Confidence score (null when unavailable)")
    detections: List[Any] = Field(default_factory=list, description="Object detections (null/empty when unavailable)")
    classifications: List[Any] = Field(default_factory=list, description="Classification predictions with probabilities")
    spatial_evidence: Optional[Dict[str, Any]] = Field(None, description="Structured spatial and specialist evidence")
    visual_evidence: Optional[Dict[str, Any]] = Field(None, description="Structured visual evidence payload for UI rendering")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Extra metadata and execution trace")
    execution_trace: Optional[Dict[str, Any]] = Field(None, description="Auditable execution trace for ISRO compliance")


# ── Report ───────────────────────────────────────────────────────────────────

class ReportRequest(BaseModel):
    query: str = Field(..., description="The user query associated with the analysis")
    response: Dict[str, Any] = Field(..., description="The QueryResponse dictionary to audit")
    format: Optional[str] = Field("pdf", description="Report format: 'pdf' or 'json'")
    asset_info: Optional[List[Dict[str, Any]]] = Field(default_factory=list, description="Optional input asset metadata")


# ── Error ────────────────────────────────────────────────────────────────────

class ErrorResponse(BaseModel):
    detail: str
    code: Optional[str] = None
