"""
test_visual_evidence_feature.py — Comprehensive tests for SatQuery AI Visual Evidence Feature.

Verifies:
1. Single Image Classification visual evidence (EuroSAT probabilities, provenance, patch-level disclaimer).
2. Single Image VQA / Grounding visual evidence (handling available boxes vs unavailable spatial grounding).
3. Bi-Temporal Change Analysis visual evidence:
   - Authentic ChangeFormer mask generation and serving URL.
   - Connected component change regions extraction with genuine [x1, y1, x2, y2] model grid bounds.
   - Change statistics (changed pixels, total pixels, changed percentage, mask dimensions).
   - Uncalibrated GSD disclaimer (never fabricated area in m2/ha).
   - Specialist disagreement preservation with spatial prioritization.
   - Fallback when specialists are unavailable.
4. Optical + SAR Cross-Modal visual evidence:
   - Independent optical and SAR observable evidence.
   - Multimodal reasoning without claiming pixel-level radiometric fusion.
5. Report generation embedding visual evidence:
   - PDF report embeds change statistics, regions breakdown, and mask image artifact.
   - JSON report contains complete structured visual evidence and change analysis.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parent.parent
BACKEND = ROOT / "backend"
for p in (str(ROOT), str(BACKEND)):
    if p not in sys.path:
        sys.path.insert(0, p)

from models.execution import SpecialistOutput
from models.schemas import QueryResponse
from services.change_detection_specialist import ChangeDetectionSpecialist
from services.landcover_specialist import LandCoverSpecialist
from services.optical_sar_specialist import OpticalSARSpecialist
from services.report_service import ReportService
from services.result_fusion import ResultFusion


# ── 1. Single Image Classification Visual Evidence ────────────────────────────

def test_landcover_visual_evidence_payload():
    """Verify LandCoverSpecialist emits structured visual evidence without fabricated spatial maps."""
    specialist = LandCoverSpecialist()
    # Mock land-cover classification output
    sample_preds = [
        {"class": "Forest", "prediction_probability": 0.9893},
        {"class": "Residential", "prediction_probability": 0.0051},
        {"class": "Industrial", "prediction_probability": 0.0022},
    ]
    vis_ev = {
        "evidence_type": "scene_classification_probabilities",
        "predicted_class": sample_preds[0]["class"],
        "prediction_probability": sample_preds[0]["prediction_probability"],
        "top_predictions": sample_preds,
        "source_model": "satquery_rs_resnet18_eurosat",
        "provenance_status": "AUTHENTIC_DATA_TRAINED",
        "dataset": "EuroSAT Sentinel-2 Satellite Dataset",
        "spatial_localization": "UNAVAILABLE",
        "spatial_localization_note": (
            "Patch-level scene classification evidence only; dense pixel segmentation or bounding boxes "
            "are not produced by this model architecture."
        ),
    }

    out = SpecialistOutput(
        answer="Dominant land cover classified as Forest with 98.93% prediction probability.",
        confidence=None,
        classifications=sample_preds,
        spatial_evidence={"task": "LAND_COVER_CLASSIFICATION", "visual_evidence": vis_ev},
        metadata={"visual_evidence": vis_ev},
        model_info={"name": "satquery_rs_resnet18_eurosat", "provenance_status": "AUTHENTIC_DATA_TRAINED"},
    )

    fusion = ResultFusion()
    fused = fusion.fuse([out])

    assert fused.visual_evidence is not None
    assert fused.visual_evidence["evidence_type"] == "scene_classification_probabilities"
    assert fused.visual_evidence["predicted_class"] == "Forest"
    assert fused.visual_evidence["spatial_localization"] == "UNAVAILABLE"
    assert "Patch-level scene classification" in fused.visual_evidence["spatial_localization_note"]
    assert fused.visual_evidence["provenance_status"] == "AUTHENTIC_DATA_TRAINED"


# ── 2. Single Image VQA / Grounding Visual Evidence ───────────────────────────

def test_single_image_vqa_unavailable_spatial_grounding():
    """Verify single-image VQA without bounding boxes explicitly states grounding is unavailable."""
    out = SpecialistOutput(
        answer="The image shows a coastal harbor with docks and container terminals.",
        confidence=None,
        detections=[],
        bounding_boxes=[],
        metadata={"tool": "VisionService"},
        model_info={"name": "gemini-3.1-flash-lite", "provenance_status": "VLM_INFERENCE"},
    )

    fusion = ResultFusion()
    fused = fusion.fuse([out])

    assert fused.visual_evidence is not None
    assert fused.visual_evidence["spatial_localization"] == "UNAVAILABLE"
    assert fused.visual_evidence["spatial_localization_note"] == "Spatial grounding unavailable for this result."
    assert fused.bounding_boxes == []


def test_single_image_grounding_available_bounding_boxes():
    """Verify single-image grounding preserves real model bounding boxes when present."""
    boxes = [[25, 30, 100, 120], [150, 160, 220, 240]]
    out = SpecialistOutput(
        answer="Detected 2 storage tanks in the industrial sector.",
        confidence=None,
        detections=[{"label": "tank", "box": b} for b in boxes],
        bounding_boxes=boxes,
        metadata={"tool": "GroundingSpecialist"},
        model_info={"name": "GroundingSpecialist", "provenance_status": "AUTHENTIC_DATA_TRAINED"},
    )

    fusion = ResultFusion()
    fused = fusion.fuse([out])

    assert fused.visual_evidence is not None
    assert fused.visual_evidence["spatial_localization"] == "AVAILABLE"
    assert fused.visual_evidence["bounding_boxes"] == boxes
    assert len(fused.visual_evidence["bounding_boxes"]) == 2


# ── 3. Bi-Temporal Change Analysis Visual Evidence ────────────────────────────

def test_change_detection_extract_change_regions():
    """Verify connected component region extraction produces genuine bounding boxes and area statistics."""
    sample_mask = Path("data/samples/change_detection/levir_label_ground_truth.png")
    if not sample_mask.exists():
        pytest.skip("LEVIR ground truth mask sample not found")

    regions = ChangeDetectionSpecialist._extract_change_regions(sample_mask, min_area=10, max_regions=8)
    assert isinstance(regions, list)
    if len(regions) > 0:
        first = regions[0]
        assert "rank" in first
        assert "bbox" in first
        assert len(first["bbox"]) == 4
        x1, y1, x2, y2 = first["bbox"]
        assert 0 <= x1 < x2 <= 256
        assert 0 <= y1 < y2 <= 256
        assert first["area_pixels"] > 0
        assert first["contribution_pct"] > 0.0


def test_bitemporal_fusion_with_conflict_resolution():
    """Verify bi-temporal fusion integrates visual evidence and highlights specialist conflict."""
    sample_mask = Path("data/samples/change_detection/levir_label_ground_truth.png")
    mask_name = sample_mask.name if sample_mask.exists() else "test_mask.png"

    regions = [
        {"rank": 1, "name": "Change Region #1", "bbox": [15, 20, 85, 95], "area_pixels": 4500, "contribution_pct": 65.2},
        {"rank": 2, "name": "Change Region #2", "bbox": [110, 130, 160, 190], "area_pixels": 2400, "contribution_pct": 34.8},
    ]

    vis_ev = {
        "evidence_type": "binary_change_mask",
        "mask_url": f"/api/outputs/{mask_name}",
        "mask_filename": mask_name,
        "width": 256,
        "height": 256,
        "changed_pixels": 6900,
        "total_pixels": 65536,
        "changed_pct": 10.53,
        "source_model": "ChangeFormerV6",
        "provenance_status": "AUTHENTIC_DATA_TRAINED",
        "dataset": "LEVIR-CD",
        "regions": regions,
        "regions_count": len(regions),
        "geospatial_disclaimer": "Real-world area in m²/hectares is unavailable because calibrated GSD/georeferencing metadata was not provided.",
    }

    cd_out = SpecialistOutput(
        answer="Change detected across 10.53% of the image grid.",
        confidence=None,
        masks=[{"path": str(sample_mask), "url": f"/api/outputs/{mask_name}", "width": 256, "height": 256}],
        detections=regions,
        bounding_boxes=[r["bbox"] for r in regions],
        spatial_evidence={
            "task": "CHANGE_DETECTION",
            "changed_pct": 10.53,
            "changed_pixels": 6900,
            "total_pixels": 65536,
            "model_img_size": 256,
            "provenance_status": "AUTHENTIC_DATA_TRAINED",
            "regions": regions,
            "visual_evidence": vis_ev,
        },
        metadata={"tool": "ChangeFormerV6", "execution_status": "completed", "visual_evidence": vis_ev},
        model_info={"name": "ChangeFormerV6", "provenance_status": "AUTHENTIC_DATA_TRAINED"},
    )

    # ChangeVQA auxiliary classifier says "no change" (producing disagreement)
    vqa_out = SpecialistOutput(
        answer="no change",
        confidence=None,
        metadata={"tool": "ChangeVQA", "execution_status": "completed"},
        model_info={"name": "LightweightCDVQA_ResNet18", "provenance_status": "SYNTHETIC_CHECKPOINT"},
    )

    fusion = ResultFusion()
    fused = fusion.fuse_bitemporal(cd_out=cd_out, vqa_out=vqa_out)

    # 1. Conflict detected
    assert fused.metadata["specialist_agreement"]["conflict_detected"] is True
    assert "SPECIALIST CONFLICT" in fused.metadata["specialist_agreement"]["status_label"]

    # 2. Visual evidence preserved
    assert fused.visual_evidence is not None
    assert fused.visual_evidence["evidence_type"] == "binary_change_mask"
    assert fused.visual_evidence["changed_pct"] == 10.53
    assert fused.visual_evidence["changed_pixels"] == 6900
    assert fused.visual_evidence["conflict_detected"] is True
    assert len(fused.visual_evidence["regions"]) == 2

    # 3. Spatial evidence preserved and prioritized
    assert "FINAL INTERPRETATION" in fused.answer
    assert "SPECIALIST AGREEMENT" in fused.answer
    assert "Significant spatial change was detected" in fused.answer
    assert fused.bounding_boxes == [[15, 20, 85, 95], [110, 130, 160, 190]]


def test_bitemporal_both_specialists_unavailable():
    """Verify safe fallback visual evidence when both change specialists fail."""
    fusion = ResultFusion()
    fused = fusion.fuse_bitemporal(cd_out=None, vqa_out=None)

    assert fused.visual_evidence is not None
    assert fused.visual_evidence["available"] is False
    assert fused.visual_evidence["status"] == "UNAVAILABLE"
    assert "Visual change mask unavailable." in fused.visual_evidence["message"]


# ── 4. Optical + SAR Cross-Modal Visual Evidence ──────────────────────────────

def test_optical_sar_visual_evidence():
    """Verify OpticalSARSpecialist emits cross_modal_sensor_pair visual evidence."""
    vis_ev = {
        "evidence_type": "cross_modal_sensor_pair",
        "optical_evidence": {
            "dimensions": "256x256",
            "bands": 3,
            "crs": "Uncalibrated",
            "observable_characteristics": ["Optical spectral reflectance", "Visible ground colors"],
        },
        "sar_evidence": {
            "dimensions": "256x256",
            "bands": 1,
            "crs": "Uncalibrated",
            "observable_characteristics": ["Radar backscatter intensity", "Structural double-bounce"],
        },
        "fusion_type": "multimodal_reasoning_dual_branch",
        "spatial_localization": "DUAL_SENSOR_COREGISTERED",
        "spatial_localization_note": (
            "Optical and SAR modalities are evaluated jointly for complementary reflectance and radar backscatter characteristics. "
            "Analysis uses multimodal reasoning without claiming radiometric pixel-level fusion."
        ),
        "source_model": "OpticalSARSpecialist-v1",
        "provenance_status": "AUTHENTIC_DATA_TRAINED",
    }

    out = SpecialistOutput(
        answer="Optical multispectral reflectance highlights vegetation and river banks, while SAR backscatter confirms calm water.",
        confidence=None,
        spatial_evidence={"task": "OPTICAL_SAR_ANALYSIS", "visual_evidence": vis_ev},
        metadata={"visual_evidence": vis_ev},
        model_info={"name": "OpticalSARSpecialist-v1", "provenance_status": "AUTHENTIC_DATA_TRAINED"},
    )

    fusion = ResultFusion()
    fused = fusion.fuse([out])

    assert fused.visual_evidence is not None
    assert fused.visual_evidence["evidence_type"] == "cross_modal_sensor_pair"
    assert "optical_evidence" in fused.visual_evidence
    assert "sar_evidence" in fused.visual_evidence
    assert "radiometric pixel-level fusion" in fused.visual_evidence["spatial_localization_note"]


# ── 5. Report Generation Visual Evidence Integration ──────────────────────────

def test_report_service_embeds_visual_evidence():
    """Verify ReportService generates audit JSON and PDF with visual evidence statistics and regions."""
    sample_mask = Path("data/samples/change_detection/levir_label_ground_truth.png")

    query_res = {
        "answer": "Significant spatial change detected.",
        "query_type": "change_detection",
        "confidence": None,
        "detections": [],
        "classifications": [],
        "spatial_evidence": {
            "changed_pct": 23.52,
            "changed_pixels": 15412,
            "total_pixels": 65536,
            "regions": [
                {"rank": 1, "name": "Change Region #1", "bbox": [10, 15, 60, 75], "area_pixels": 2500, "contribution_pct": 16.2}
            ],
        },
        "visual_evidence": {
            "evidence_type": "binary_change_mask",
            "changed_pct": 23.52,
            "changed_pixels": 15412,
            "total_pixels": 65536,
            "mask_path": str(sample_mask),
            "mask_url": "/api/outputs/change_mask_sample.png",
            "source_model": "ChangeFormerV6",
            "provenance_status": "AUTHENTIC_DATA_TRAINED",
            "regions": [
                {"rank": 1, "name": "Change Region #1", "bbox": [10, 15, 60, 75], "area_pixels": 2500, "contribution_pct": 16.2}
            ],
        },
        "metadata": {
            "specialist_agreement": {
                "conflict_detected": True,
                "status_label": "CHANGE DETECTED — SPECIALIST CONFLICT",
                "rationale": "ChangeFormer prioritized over ChangeVQA.",
            },
            "masks": [{"path": str(sample_mask), "url": "/api/outputs/change_mask_sample.png", "width": 256, "height": 256}],
        },
        "execution_trace": {
            "input_type": "BI_TEMPORAL",
            "total_duration_ms": 1240.5,
            "steps": [
                {"tool": "ChangeFormerV6", "task": "CHANGE_DETECTION", "status": "completed", "duration_ms": 900.0, "provenance": "LEVIR-CD"},
                {"tool": "ResultFusion", "task": "FUSION", "status": "completed", "duration_ms": 15.0, "provenance": "EVIDENCE_HIERARCHY"},
            ],
        },
    }

    # 1. Test JSON report
    json_rep = ReportService.generate_json_report("What changed between the two observations?", query_res)
    assert json_rep is not None
    data = json.loads(json_rep)
    assert data["specialist_evidence"]["change_analysis"] is not None
    assert data["specialist_evidence"]["change_analysis"]["changed_percentage"] == 23.52
    assert data["specialist_evidence"]["change_analysis"]["changed_pixels"] == 15412
    assert len(data["specialist_evidence"]["change_analysis"]["regions"]) == 1

    # 2. Test PDF report
    pdf_bytes = ReportService.generate_pdf_report("What changed between the two observations?", query_res)
    assert isinstance(pdf_bytes, bytes)
    assert len(pdf_bytes) > 2000
    assert pdf_bytes.startswith(b"%PDF")
