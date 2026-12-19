"""
change_detection_specialist.py — ChangeDetectionSpecialist for SatQuery AI Phase 2B-2.

Implements the Specialist ABC and routes bi-temporal change detection queries to
the ChangeFormerV6 LEVIR-CD pretrained model via the ChangeFormerAdapter.

Design principles
-----------------
- Follows the Specialist ABC exactly — no new abstract methods or properties.
- Accepts exactly 2 assets (before / after) via InputType.BI_TEMPORAL.
- Does NOT fabricate confidence; confidence is explicitly None with a documented reason.
- On runtime unavailability or checkpoint absence, returns a clean SpecialistOutput
  with a clear error message instead of raising — allowing AgentController to log
  the failure gracefully without crashing the pipeline.
- All geospatial claims are suppressed unless valid calibrated metadata exists.
  'changed_pixels %' refers to model-output pixels only, not real-world area.
"""
from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any, Dict, Optional, Set, Tuple

from models.assets import InputBundle, Modality
from models.execution import SpecialistOutput
from models.tasks import TaskType
from services.specialist_base import Specialist
from services.changeformer_adapter import (
    ChangeFormerAdapter,
    ChangeFormerResult,
    ChangeFormerRuntimeUnavailable,
    ChangeFormerCheckpointNotFound,
    ChangeFormerDimensionError,
    ChangeFormerInferenceError,
)

logger = logging.getLogger(__name__)

# ── Model identifier constants ────────────────────────────────────────────────
_MODEL_NAME    = "ChangeFormerV6"
_MODEL_VERSION = "ChangeFormerV6-LEVIR-CD-pretrained"
_SPECIALIST_NAME = "changeformer_v6"


class ChangeDetectionSpecialist(Specialist):
    """
    Specialist that performs real binary change detection using ChangeFormerV6.

    Input
    -----
    Exactly two temporal images (InputType.BI_TEMPORAL):
    - assets[0] = 'before' image
    - assets[1] = 'after' image

    Output
    ------
    SpecialistOutput with:
    - answer: grounded natural-language sentence based ONLY on actual model statistics.
    - masks: list containing the binary change mask PNG reference.
    - spatial_evidence: detailed statistics and model metadata.
    - confidence: None (explicitly uncalibrated — model outputs argmax, not probability).
    - model_info: includes calibrated_confidence=False to document this explicitly.
    """

    def __init__(self, adapter: Optional[ChangeFormerAdapter] = None) -> None:
        self._adapter = adapter or ChangeFormerAdapter()

    # ── Specialist ABC properties ──────────────────────────────────────────────

    @property
    def name(self) -> str:
        return _SPECIALIST_NAME

    @property
    def version(self) -> str:
        return _MODEL_VERSION

    @property
    def supported_tasks(self) -> Set[TaskType]:
        return {TaskType.CHANGE_DETECTION}

    @property
    def supported_modalities(self) -> Set[Modality]:
        # Accepts optical, multispectral, and untagged (UNKNOWN) imagery.
        # SAR is NOT listed — the model was trained on optical LEVIR-CD imagery.
        return {Modality.OPTICAL, Modality.MULTISPECTRAL, Modality.UNKNOWN}

    @property
    def required_input_count(self) -> Tuple[int, int]:
        return (2, 2)

    @property
    def output_type(self) -> str:
        return "mask"

    # ── Specialist execution ───────────────────────────────────────────────────

    async def execute(
        self,
        bundle: InputBundle,
        query: str,
        task: TaskType,
        context: Optional[Dict[str, Any]] = None,
    ) -> SpecialistOutput:
        """
        Run ChangeFormerV6 inference on the bi-temporal image pair.

        Never raises — errors are captured into SpecialistOutput.answer
        so the AgentController can handle them gracefully.
        """
        exec_start = time.perf_counter()

        # ── 1. Input sanity check ────────────────────────────────────────────
        if len(bundle.assets) != 2:
            return self._error_output(
                f"ChangeDetectionSpecialist requires exactly 2 images (before + after), "
                f"but received {len(bundle.assets)}.",
                "INPUT_COUNT_ERROR",
            )

        before_asset = bundle.assets[0]
        after_asset  = bundle.assets[1]

        before_path = before_asset.file_path
        after_path  = after_asset.file_path

        if not before_path.exists():
            return self._error_output(
                f"'Before' image not found on disk: {before_path}",
                "FILE_NOT_FOUND",
            )
        if not after_path.exists():
            return self._error_output(
                f"'After' image not found on disk: {after_path}",
                "FILE_NOT_FOUND",
            )

        # ── 2. Invoke adapter ────────────────────────────────────────────────
        try:
            result: ChangeFormerResult = self._adapter.run_inference(
                before_path=before_path,
                after_path=after_path,
            )
        except ChangeFormerRuntimeUnavailable as exc:
            logger.warning("ChangeFormer runtime unavailable: %s", exc)
            return self._unavailable_output(str(exc))

        except ChangeFormerCheckpointNotFound as exc:
            logger.error("ChangeFormer checkpoint not found: %s", exc)
            return self._error_output(
                f"ChangeFormer model checkpoint not found. "
                f"Please verify CHANGEFORMER_WSL_CHECKPOINT_DIR and "
                f"CHANGEFORMER_CHECKPOINT_NAME in your .env. Detail: {exc}",
                "CHECKPOINT_NOT_FOUND",
            )

        except ChangeFormerDimensionError as exc:
            logger.error("ChangeFormer dimension error: %s", exc)
            return self._error_output(str(exc), "DIMENSION_ERROR")

        except ChangeFormerInferenceError as exc:
            logger.error("ChangeFormer inference failed: %s", exc)
            return self._error_output(
                f"ChangeFormer inference failed. Detail: {exc}",
                "INFERENCE_ERROR",
            )

        except Exception as exc:
            logger.exception("Unexpected error during ChangeFormer inference")
            return self._error_output(
                f"Unexpected error during change detection: {exc}",
                "UNKNOWN_ERROR",
            )

        # ── 3. Build grounded natural-language answer ────────────────────────
        # Answer is based STRICTLY on what the model computed.
        # We do NOT claim to know what the detected changes represent.
        pct   = result.changed_pct
        n_chg = result.changed_pixels
        n_tot = result.total_pixels

        answer = (
            f"ChangeFormerV6 detected changes in approximately {pct:.2f}% of the "
            f"analyzed image area ({n_chg:,} of {n_tot:,} pixels in the "
            f"{result.img_size}×{result.img_size} model input). "
            f"The binary change mask has been saved and is available as visual evidence. "
            f"Note: pixel percentages refer to the model's {result.img_size}px input resolution, "
            f"not real-world area (no calibrated geospatial resolution is available)."
        )

        total_elapsed_ms = (time.perf_counter() - exec_start) * 1000.0

        # ── 4. Build SpecialistOutput ─────────────────────────────────────────
        masks = [
            {
                "type": "binary_change_mask",
                "path": str(result.mask_path),
                "url": f"/api/outputs/{result.mask_path.name}",
                "format": "PNG",
                "representation": "pixel_value_255=changed, pixel_value_0=unchanged",
                "model_input_size": f"{result.img_size}x{result.img_size}",
                "note": (
                    "Mask is at model input resolution. "
                    "Real-world spatial coverage requires calibrated GSD metadata."
                ),
            }
        ]

        change_regions = self._extract_change_regions(result.mask_path)

        prob_map_path = getattr(result, "prob_map_path", None)
        prob_map_url = f"/api/outputs/{prob_map_path.name}" if prob_map_path else None
        mean_change_prob = getattr(result, "mean_change_prob", None)
        max_change_prob = getattr(result, "max_change_prob", None)

        visual_evidence = {
            "evidence_type": "binary_change_mask",
            "mask_url": f"/api/outputs/{result.mask_path.name}",
            "mask_filename": result.mask_path.name,
            "mask_path": str(result.mask_path),
            "prob_map_url": prob_map_url,
            "prob_map_path": str(prob_map_path) if prob_map_path else None,
            "mean_change_prob": mean_change_prob,
            "max_change_prob": max_change_prob,
            "width": result.img_size,
            "height": result.img_size,
            "changed_pixels": n_chg,
            "total_pixels": n_tot,
            "changed_pct": pct,
            "source_model": _MODEL_NAME,
            "provenance_status": "AUTHENTIC_DATA_TRAINED",
            "dataset": "LEVIR-CD",
            "regions": change_regions,
            "regions_count": len(change_regions),
            "geospatial_disclaimer": (
                "Real-world area in m²/hectares is unavailable because calibrated GSD/georeferencing metadata was not provided."
            ),
        }

        spatial_evidence = {
            "task": "CHANGE_DETECTION",
            "changed_pixels": n_chg,
            "total_pixels": n_tot,
            "changed_pct": pct,
            "mask_path": str(result.mask_path),
            "prob_map_path": str(prob_map_path) if prob_map_path else None,
            "prob_map_url": prob_map_url,
            "mean_change_prob": mean_change_prob,
            "max_change_prob": max_change_prob,
            "model_img_size": result.img_size,
            "preprocessing": {
                "resize": f"{result.img_size}x{result.img_size}",
                "normalization": "ImageNet (mean=[0.485,0.456,0.406] std=[0.229,0.224,0.225])",
                "source": "CDDataset(is_train=False) transforms — identical to validated LEVIR pipeline",
            },
            "geospatial_area_estimate": None,
            "geospatial_area_note": (
                "Area in m² / ha is NOT computed. No calibrated GSD is available "
                "for the uploaded images."
            ),
            "provenance_status": "AUTHENTIC_DATA_TRAINED",
            "regions": change_regions,
            "visual_evidence": visual_evidence,
        }

        return SpecialistOutput(
            answer=answer,
            confidence=None,  # explicitly uncalibrated — argmax output, not probability
            detections=change_regions,
            masks=masks,
            bounding_boxes=[r["bbox"] for r in change_regions],
            classifications=[],
            spatial_evidence=spatial_evidence,
            metadata={
                "task_type": task.value,
                "before_asset": before_asset.asset_id,
                "after_asset": after_asset.asset_id,
                "inference_duration_ms": result.inference_duration_ms,
                "total_specialist_duration_ms": round(total_elapsed_ms, 2),
                "execution_status": "completed",
                "permitted_parameters": {
                    "img_size": result.img_size,
                    "embed_dim": result.embed_dim,
                    "min_region_area_pixels": 16,
                    "max_regions": 8,
                },
            },
            model_info={
                "name": _MODEL_NAME,
                "version": _MODEL_VERSION,
                "checkpoint_name": result.checkpoint_name,
                "checkpoint_dir": result.checkpoint_dir,
                "embed_dim": result.embed_dim,
                "img_size": result.img_size,
                "dataset_pretrained_on": "LEVIR-CD",
                "provenance_status": "AUTHENTIC_DATA_TRAINED",
                "calibrated_confidence": False,
                "confidence_note": (
                    "ChangeFormerV6 is evaluated via argmax prediction. "
                    "Raw class probabilities are not exposed by the standard inference API. "
                    "Confidence score is therefore unavailable/uncalibrated."
                ),
                "runtime": self._adapter._settings.changeformer_runtime,
            },
        )

    @staticmethod
    def _extract_change_regions(mask_path: Path, min_area: int = 16, max_regions: int = 8) -> List[Dict[str, Any]]:
        """
        Extract genuine connected component change regions from the authentic
        ChangeFormer binary mask without fabricating synthetic coordinates.
        """
        try:
            from PIL import Image
            import numpy as np
            import scipy.ndimage as ndi

            if not mask_path.exists():
                return []

            with Image.open(mask_path) as img:
                arr = (np.array(img.convert("L")) > 127).astype(np.uint8)

            labeled, num_features = ndi.label(arr)
            if num_features == 0:
                return []

            total_changed = int(np.sum(arr))
            slices = ndi.find_objects(labeled)

            regions: List[Dict[str, Any]] = []
            for idx, sl in enumerate(slices, start=1):
                if sl is None:
                    continue
                region_mask = (labeled[sl] == idx)
                area = int(np.sum(region_mask))
                if area < min_area:
                    continue

                y1, y2 = int(sl[0].start), int(sl[0].stop)
                x1, x2 = int(sl[1].start), int(sl[1].stop)
                pct_contrib = round((area / total_changed) * 100.0, 2) if total_changed > 0 else 0.0

                regions.append({
                    "region_id": idx,
                    "name": f"Change Region #{idx}",
                    "bbox": [x1, y1, x2, y2],  # [x_min, y_min, x_max, y_max] in model grid
                    "area_pixels": area,
                    "contribution_pct": pct_contrib,
                })

            regions.sort(key=lambda r: r["area_pixels"], reverse=True)
            for rank, r in enumerate(regions[:max_regions], start=1):
                r["rank"] = rank
                r["name"] = f"Change Region #{rank}"
            return regions[:max_regions]
        except Exception as e:
            logger.warning("Could not extract change regions from mask: %s", e)
            return []

    @staticmethod
    def _error_output(message: str, error_code: str) -> SpecialistOutput:
        """Return a structured failure output — never raises."""
        return SpecialistOutput(
            answer=f"Change detection could not be completed. {message}",
            confidence=None,
            detections=[],
            masks=[],
            bounding_boxes=[],
            classifications=[],
            spatial_evidence=None,
            metadata={"error_code": error_code, "error_detail": message, "execution_status": "failed"},
            model_info={
                "name": _MODEL_NAME,
                "version": _MODEL_VERSION,
                "calibrated_confidence": False,
                "status": "failed",
                "execution_status": "failed",
                "error_code": error_code,
            },
        )

    @staticmethod
    def _unavailable_output(detail: str) -> SpecialistOutput:
        """Return a clean 'runtime unavailable' output."""
        return SpecialistOutput(
            answer=(
                "The ChangeFormer change detection model is currently unavailable. "
                "Please verify the runtime configuration "
                "(CHANGEFORMER_RUNTIME, CHANGEFORMER_LOCAL_PYTHON, etc.) in your .env file."
            ),
            confidence=None,
            detections=[],
            masks=[],
            bounding_boxes=[],
            classifications=[],
            spatial_evidence=None,
            metadata={"error_code": "RUNTIME_UNAVAILABLE", "error_detail": detail, "execution_status": "failed"},
            model_info={
                "name": _MODEL_NAME,
                "version": _MODEL_VERSION,
                "calibrated_confidence": False,
                "status": "unavailable",
                "execution_status": "failed",
                "error_code": "RUNTIME_UNAVAILABLE",
            },
        )
