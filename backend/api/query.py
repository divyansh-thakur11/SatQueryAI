"""
query.py — POST /api/query endpoint.

Receives an image_id + natural-language query, runs the QueryRouter to
classify intent, then calls VisionService to obtain an answer from the
configured vision-language model.
"""
from __future__ import annotations

import logging
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, status

from config import settings
from models.schemas import QueryRequest, QueryResponse
from services.query_router import QueryRouter
from services.vision import VisionService, create_vision_service

logger = logging.getLogger(__name__)
router = APIRouter()

# Singletons
_query_router = QueryRouter()


def _get_vision_service() -> VisionService:
    """FastAPI dependency — returns a cached VisionService instance."""
    return _vision_service_singleton


# Created once at import time so the provider is only initialised once.
_vision_service_singleton: VisionService = create_vision_service()


@router.post(
    "/query",
    response_model=QueryResponse,
    summary="Ask a natural-language question about an uploaded image",
)
async def query_image(
    request: QueryRequest,
    vision: VisionService = Depends(_get_vision_service),
) -> QueryResponse:
    """
    Analyse an uploaded image with a natural-language question.

    - **image_id**: ID returned by `POST /api/upload`.
    - **query**: Your question about the image (max 2 000 characters).
    """
    # ── Resolve image path ──────────────────────────────────────────────────
    matches = list(settings.upload_path.glob(f"{request.image_id}.*"))
    if not matches:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No image found with id '{request.image_id}'. "
                   "Please upload an image first.",
        )
    image_path: Path = matches[0]

    # ── Classify query intent ───────────────────────────────────────────────
    query_type = _query_router.route(request.query)
    logger.info(
        "Query classified as '%s' for image_id='%s'",
        query_type.value,
        request.image_id,
    )

    # ── Call vision model ───────────────────────────────────────────────────
    try:
        result = await vision.answer_query(
            image_path=image_path,
            query=request.query,
            query_type=query_type.value,
        )
    except Exception as exc:
        logger.exception("Vision service error for image_id='%s'", request.image_id)
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Vision model error: {exc}",
        ) from exc

    return QueryResponse(
        answer=result["answer"],
        query_type=query_type.value,
        confidence=result.get("confidence"),
        detections=result.get("detections", []),
        metadata=result.get("metadata", {}),
    )
