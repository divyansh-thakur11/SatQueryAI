"""
schemas.py — Pydantic models for all API request/response bodies.

Centralising schemas here keeps the rest of the codebase clean and makes
it easy to evolve the API contract in one place.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


# ── Upload ──────────────────────────────────────────────────────────────────

class UploadResponse(BaseModel):
    image_id: str = Field(..., description="Unique identifier for the uploaded image")
    filename: str = Field(..., description="Original filename as stored")
    url: str = Field(..., description="URL to retrieve/display the image")
    size_bytes: int = Field(..., description="File size in bytes")
    content_type: str = Field(..., description="Detected MIME type")


# ── Query ────────────────────────────────────────────────────────────────────

class QueryRequest(BaseModel):
    image_id: str = Field(..., description="ID returned by /api/upload")
    query: str = Field(..., min_length=1, max_length=2000, description="Natural-language question about the image")


class QueryResponse(BaseModel):
    answer: str = Field(..., description="Model's natural-language answer")
    query_type: str = Field(..., description="Classified query category")
    confidence: Optional[float] = Field(None, description="Confidence score (null when unavailable)")
    detections: List[Any] = Field(default_factory=list, description="Object detections (reserved for future use)")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Extra metadata from the model")


# ── Error ────────────────────────────────────────────────────────────────────

class ErrorResponse(BaseModel):
    detail: str
    code: Optional[str] = None
