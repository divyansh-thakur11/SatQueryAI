"""
query.py — POST /api/query endpoint.

Normalizes incoming API requests into canonical InputBundle objects,
then invokes the deterministic AgentController to coordinate validation,
task planning, specialist selection, execution, and trace generation.
Preserves 100% backward compatibility with single-image frontend requests.
"""
from __future__ import annotations

import json
import logging
import mimetypes
import os
from datetime import datetime
from pathlib import Path
from typing import List

from fastapi import APIRouter, Depends, HTTPException, status

from config import settings
from models.assets import GeospatialBounds, InputAsset, InputBundle, InputType, Modality
from models.schemas import QueryRequest, QueryResponse
from services.agent_controller import AgentController
from services.gemini_specialist import GeminiSpecialist
from services.geospatial_raster import SingleRasterValidator
from services.image_processor import get_image_metadata
from services.personalization_service import PersonalizationService
from services.specialist_registry import SpecialistRegistry
from services.vision import VisionService, create_vision_service

logger = logging.getLogger(__name__)
router = APIRouter()

# ── Singleton Services ────────────────────────────────────────────────────────
_vision_service_singleton: VisionService = create_vision_service()
_registry_singleton: SpecialistRegistry = SpecialistRegistry()
_registry_singleton.register(GeminiSpecialist(_vision_service_singleton))

# Phase 2B-2: Register ChangeDetectionSpecialist (ChangeFormerV6 / LEVIR-CD)
try:
    from services.change_detection_specialist import ChangeDetectionSpecialist
    _registry_singleton.register(ChangeDetectionSpecialist())
except Exception as _cd_exc:
    logger.warning("ChangeDetectionSpecialist registration failed: %s", _cd_exc)

# Phase 3B: Register ChangeVQASpecialist
try:
    from services.change_vqa_specialist import ChangeVQASpecialist
    _registry_singleton.register(ChangeVQASpecialist())
except Exception as _vqa_exc:
    logger.warning("ChangeVQASpecialist registration failed: %s", _vqa_exc)

# Phase 5: Register SingleImageVQASpecialist
try:
    from services.single_image_vqa_specialist import SingleImageVQASpecialist
    use_mock = os.environ.get("USE_MOCK_SINGLE_IMAGE_VQA", "false").lower() == "true"
    _registry_singleton.register(SingleImageVQASpecialist(use_mock=use_mock))
except Exception as _svqa_exc:
    logger.warning("SingleImageVQASpecialist registration failed: %s", _svqa_exc)

# Phase 5.4: Register OpticalSARSpecialist
try:
    from services.optical_sar_specialist import OpticalSARSpecialist
    _registry_singleton.register(OpticalSARSpecialist(_vision_service_singleton))
except Exception as _osar_exc:
    logger.warning("OpticalSARSpecialist registration failed: %s", _osar_exc)

# Stage 2: Register LandCoverSpecialist (EuroSAT-adapted ResNet18)
try:
    from services.landcover_specialist import LandCoverSpecialist
    _registry_singleton.register(LandCoverSpecialist())
except Exception as _lc_exc:
    logger.warning("LandCoverSpecialist registration failed: %s", _lc_exc)

_agent_controller_singleton: AgentController = AgentController(registry=_registry_singleton)
_personalization_service_singleton: PersonalizationService = PersonalizationService(_vision_service_singleton)

def get_agent_controller() -> AgentController:
    """FastAPI dependency providing the agent orchestration controller."""
    return _agent_controller_singleton

def get_personalization_service() -> PersonalizationService:
    """FastAPI dependency providing the personalization service."""
    return _personalization_service_singleton


def _resolve_asset(image_id: str, asset_idx: int, meta_override: dict) -> InputAsset:
    """Resolve an image_id on disk and construct an InputAsset with authentic raster metadata."""
    matches = [
        p for p in settings.upload_path.glob(f"{image_id}.*")
        if not p.name.endswith(".meta.json")
    ]
    if not matches:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No image found with id '{image_id}'. Please upload the image first.",
        )
    file_path = matches[0]

    # Check sidecar .meta.json for original uploaded filename
    sidecar = settings.upload_path / f"{image_id}.meta.json"
    orig_filename = meta_override.get("filename") or file_path.name
    if sidecar.exists() and not meta_override.get("filename"):
        try:
            sc_data = json.loads(sidecar.read_text(encoding="utf-8"))
            orig_filename = sc_data.get("original_filename") or file_path.name
        except Exception:
            pass

    # Inspect raster & image metadata on disk
    geo_val = SingleRasterValidator.validate(file_path, original_filename=orig_filename)
    r_meta = geo_val.metadata
    img_meta = get_image_metadata(file_path)
    mime_type = mimetypes.guess_type(str(file_path))[0] or "image/jpeg"
    fmt = (r_meta.driver if r_meta and r_meta.driver else None) or img_meta.get("format") or file_path.suffix.lstrip(".").upper() or "JPEG"

    # Modality: explicit request override > raster inferred modality > UNKNOWN
    modality_str = (meta_override.get("modality") or "").strip().lower()
    if modality_str:
        try:
            modality = Modality(modality_str)
        except ValueError:
            modality = Modality.UNKNOWN
    elif r_meta and r_meta.inferred_modality:
        try:
            modality = Modality(r_meta.inferred_modality.lower())
        except ValueError:
            modality = Modality.UNKNOWN
    else:
        modality = Modality.OPTICAL

    # Timestamp: from request metadata or extracted raster metadata
    timestamp_val = (
        meta_override.get("acquisition_timestamp")
        or meta_override.get("timestamp")
        or (r_meta.acquisition_timestamp if r_meta else None)
    )
    timestamp = None
    if timestamp_val:
        try:
            timestamp = datetime.fromisoformat(str(timestamp_val))
        except ValueError:
            pass

    # Bounds: from request metadata or georeferenced raster metadata
    bounds_val = meta_override.get("bounds")
    bounds = None
    if isinstance(bounds_val, dict):
        try:
            bounds = GeospatialBounds(
                min_lat=float(bounds_val["min_lat"]),
                min_lon=float(bounds_val["min_lon"]),
                max_lat=float(bounds_val["max_lat"]),
                max_lon=float(bounds_val["max_lon"]),
                crs=bounds_val.get("crs", (r_meta.crs if r_meta and r_meta.crs else "EPSG:4326")),
            )
        except (KeyError, ValueError, TypeError):
            pass
    elif r_meta and r_meta.bounds and r_meta.crs:
        try:
            bounds = GeospatialBounds(
                min_lat=float(r_meta.bounds["bottom"]),
                min_lon=float(r_meta.bounds["left"]),
                max_lat=float(r_meta.bounds["top"]),
                max_lon=float(r_meta.bounds["right"]),
                crs=r_meta.crs,
            )
        except (KeyError, ValueError, TypeError):
            pass

    actual_width = (r_meta.width if r_meta and r_meta.width else None) or img_meta.get("width")
    actual_height = (r_meta.height if r_meta and r_meta.height else None) or img_meta.get("height")
    actual_bands = (r_meta.band_count if r_meta and r_meta.band_count else None) or (3 if img_meta.get("mode") == "RGB" else 1)
    actual_crs = (bounds.crs if bounds else None) or (r_meta.crs if r_meta else None)

    combined_meta = dict(meta_override)
    if r_meta:
        combined_meta["raster_meta"] = r_meta.to_dict()
        combined_meta["original_filename"] = orig_filename

    return InputAsset(
        asset_id=image_id,
        file_path=file_path,
        filename=orig_filename,
        mime_type=mime_type,
        format=fmt,
        modality=modality,
        acquisition_timestamp=timestamp,
        crs=actual_crs,
        bounds=bounds,
        width=actual_width,
        height=actual_height,
        bands=actual_bands,
        metadata=combined_meta,
    )


def _build_input_bundle(request: QueryRequest) -> InputBundle:
    """
    Canonical transformation: normalize incoming query parameters into an InputBundle.
    """
    image_ids: List[str] = request.image_ids or ([request.image_id] if request.image_id else [])
    if not image_ids:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="At least one image_id must be provided.",
        )

    meta_dict = request.asset_metadata or {}
    assets = [
        _resolve_asset(img_id, idx, meta_dict.get(str(idx), meta_dict.get(img_id, {})))
        for idx, img_id in enumerate(image_ids)
    ]

    # Determine input type
    if request.input_type:
        try:
            input_type = InputType(request.input_type.upper())
        except ValueError:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Invalid input_type '{request.input_type}'. Valid: SINGLE, BI_TEMPORAL, CROSS_MODAL.",
            )
    else:
        if len(assets) == 1:
            input_type = InputType.SINGLE
        elif len(assets) == 2:
            # Infer cross-modal if complementary modalities are present, otherwise bi-temporal
            modalities = {a.modality for a in assets}
            if Modality.OPTICAL in modalities and Modality.SAR in modalities:
                input_type = InputType.CROSS_MODAL
            else:
                input_type = InputType.BI_TEMPORAL
        else:
            input_type = InputType.SINGLE

    return InputBundle(
        assets=assets,
        input_type=input_type,
        validation_metadata={"source": "api_request"},
    )


@router.post(
    "/query",
    response_model=QueryResponse,
    summary="Ask a natural-language question about remote-sensing image(s)",
)
async def query_image(
    request: QueryRequest,
    agent: AgentController = Depends(get_agent_controller),
    personalizer: PersonalizationService = Depends(get_personalization_service),
) -> QueryResponse:
    """
    Analyse remote-sensing image(s) using the agentic multi-specialist architecture.

    - **image_id** / **image_ids**: Asset ID(s) returned by `POST /api/upload`.
    - **query**: Natural-language question about the scene.
    - **input_type**: Optional configuration (SINGLE, BI_TEMPORAL, CROSS_MODAL).
    """
    # ── 1. Normalize into canonical InputBundle ─────────────────────────────
    bundle = _build_input_bundle(request)
    logger.info(
        "Processing query for bundle type=%s with %d asset(s)",
        bundle.input_type.value,
        len(bundle.assets),
    )

    # ── 2. Run agent orchestration pipeline ─────────────────────────────────
    result = await agent.process_query(bundle=bundle, query=request.query, task_hint=request.task_hint)

    # ── 3. Personalization Layer ────────────────────────────────────────────
    if request.personalization and result.get("query_type") != "error":
        logger.info("Applying personalization layer for expertise=%s, domain=%s", 
                    request.personalization.expertise_level, request.personalization.domain)
        personalized_answer = await personalizer.personalize_response(result, request.personalization)
        result["answer"] = personalized_answer

    return QueryResponse(
        answer=result["answer"],
        query_type=result.get("query_type", "general_analysis"),
        confidence=result.get("confidence"),
        detections=result.get("detections", []),
        classifications=result.get("classifications", []),
        spatial_evidence=result.get("spatial_evidence"),
        visual_evidence=result.get("visual_evidence"),
        metadata=result.get("metadata", {}),
        execution_trace=result.get("execution_trace"),
    )
