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
    filename: str = Field(..., description="Original filename as stored")
    url: str = Field(..., description="URL to retrieve/display the image")
    size_bytes: int = Field(..., description="File size in bytes")
    content_type: str = Field(..., description="Detected MIME type")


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
