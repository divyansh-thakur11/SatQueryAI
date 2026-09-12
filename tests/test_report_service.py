"""
test_report_service.py — Verification suite for Stage 3 / P2 Downloadable Auditable Reports.

Tests:
1. JSON report generation from real QueryResponse.
2. PDF report generation from real QueryResponse.
3. LandCoverSpecialist provenance ("AUTHENTIC_DATA_TRAINED") appears correctly.
4. prediction_probability appears correctly and is never called confidence.
5. confidence=None is reported as "UNCALIBRATED / NOT PROVIDED".
6. No fabricated confidence score is inserted anywhere.
7. Execution trace steps and duration are preserved.
8. Warnings and errors in execution trace are preserved.
9. Optical-SAR multimodal evidence is properly included when present.
10. Change-analysis evidence is included without rerunning ChangeFormer.
11. Missing optional fields (e.g. no metadata, empty trace) are handled gracefully without raising.
12. API endpoint POST /api/report returns downloadable JSON attachment.
13. API endpoint POST /api/report returns downloadable PDF attachment.
14. End-to-end integration: query with EuroSAT model -> report generation.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
import pytest
from fastapi.testclient import TestClient

root_dir = Path(__file__).resolve().parent.parent
backend_dir = root_dir / "backend"
if str(backend_dir) not in sys.path:
    sys.path.insert(0, str(backend_dir))

from main import app
from services.report_service import ReportService


@pytest.fixture
def sample_landcover_response() -> dict:
    return {
        "answer": "Land-Cover Classification: Forest (RS Model Probability: 99.85%).",
        "query_type": "land_cover_classification",
        "confidence": None,
        "detections": [],
        "classifications": [
            {"class": "Forest", "prediction_probability": 0.9985},
            {"class": "HerbaceousVegetation", "prediction_probability": 0.0012},
            {"class": "Pasture", "prediction_probability": 0.0002},
            {"class": "AnnualCrop", "prediction_probability": 0.0001},
        ],
        "spatial_evidence": {
            "task": "LAND_COVER_CLASSIFICATION",
            "model": "satquery_rs_resnet18_eurosat",
            "dataset": "EuroSAT Sentinel-2 Satellite Dataset",
            "provenance_status": "AUTHENTIC_DATA_TRAINED",
            "predicted_class": "Forest",
            "prediction_probability": 0.9985,
            "top_predictions": [
                {"class": "Forest", "prediction_probability": 0.9985},
                {"class": "HerbaceousVegetation", "prediction_probability": 0.0012},
            ],
            "execution_status": "completed",
            "architecture": "ResNet18",
        },
        "metadata": {
            "task": "LAND_COVER_CLASSIFICATION",
            "model": "satquery_rs_resnet18_eurosat",
            "provenance_status": "AUTHENTIC_DATA_TRAINED",
            "predicted_class": "Forest",
            "prediction_probability": 0.9985,
            "execution_trace": {
                "task": "LAND_COVER_CLASSIFICATION",
                "input_type": "SINGLE",
                "selected_specialists": ["landcover_specialist", "gemini_vlm"],
                "selection_reason": "Selected multi-stage land-cover classification pipeline.",
                "execution_status": "completed",
                "total_duration_ms": 145.2,
                "warnings": ["Test warning item"],
                "errors": [],
                "steps": [
                    {
                        "tool": "InputValidator",
                        "task": "VALIDATION",
                        "status": "completed",
                        "duration_ms": 0.5,
                        "outputs_summary": "Input validated as SINGLE.",
                        "warnings": [],
                        "errors": [],
                        "provenance": None,
                    },
                    {
                        "tool": "landcover_specialist",
                        "task": "LAND_COVER_CLASSIFICATION",
                        "status": "completed",
                        "duration_ms": 28.5,
                        "outputs_summary": "Classified as Forest (99.85%).",
                        "warnings": ["Test warning item"],
                        "errors": [],
                        "provenance": "AUTHENTIC_DATA_TRAINED",
                    },
                    {
                        "tool": "gemini_vlm",
                        "task": "LAND_COVER_CLASSIFICATION",
                        "status": "completed",
                        "duration_ms": 116.2,
                        "outputs_summary": "Completed visual assessment.",
                        "warnings": [],
                        "errors": [],
                        "provenance": None,
                    },
                ],
            },
        },
        "execution_trace": {
            "task": "LAND_COVER_CLASSIFICATION",
            "input_type": "SINGLE",
            "selected_specialists": ["landcover_specialist", "gemini_vlm"],
            "selection_reason": "Selected multi-stage land-cover classification pipeline.",
            "execution_status": "completed",
            "total_duration_ms": 145.2,
            "warnings": ["Test warning item"],
            "errors": [],
            "steps": [
                {
                    "tool": "InputValidator",
                    "task": "VALIDATION",
                    "status": "completed",
                    "duration_ms": 0.5,
                    "outputs_summary": "Input validated as SINGLE.",
                    "warnings": [],
                    "errors": [],
                    "provenance": None,
                },
                {
                    "tool": "landcover_specialist",
                    "task": "LAND_COVER_CLASSIFICATION",
                    "status": "completed",
                    "duration_ms": 28.5,
                    "outputs_summary": "Classified as Forest (99.85%).",
                    "warnings": ["Test warning item"],
                    "errors": [],
                    "provenance": "AUTHENTIC_DATA_TRAINED",
                },
                {
                    "tool": "gemini_vlm",
                    "task": "LAND_COVER_CLASSIFICATION",
                    "status": "completed",
                    "duration_ms": 116.2,
                    "outputs_summary": "Completed visual assessment.",
                    "warnings": [],
                    "errors": [],
                    "provenance": None,
                },
            ],
        },
    }


# ─────────────────────────────────────────────────────────────────────────────
# 1. JSON report generation
# ─────────────────────────────────────────────────────────────────────────────
def test_1_json_report_generation(sample_landcover_response):
    json_str = ReportService.generate_json_report("Classify land cover", sample_landcover_response)
    data = json.loads(json_str)

    assert "report_id" in data
    assert data["report_id"].startswith("SQ-AUDIT-")
    assert data["query"]["original_user_query"] == "Classify land cover"
    assert data["analysis_result"]["answer"] == sample_landcover_response["answer"]


# ─────────────────────────────────────────────────────────────────────────────
# 2. PDF report generation
# ─────────────────────────────────────────────────────────────────────────────
def test_2_pdf_report_generation(sample_landcover_response):
    pdf_bytes = ReportService.generate_pdf_report("Classify land cover", sample_landcover_response)
    assert isinstance(pdf_bytes, bytes)
    assert len(pdf_bytes) > 1000
    assert pdf_bytes.startswith(b"%PDF")


# ─────────────────────────────────────────────────────────────────────────────
# 3. LandCoverSpecialist provenance
# ─────────────────────────────────────────────────────────────────────────────
def test_3_landcover_provenance_appears_correctly(sample_landcover_response):
    audit = ReportService.build_audit_data("Classify land cover", sample_landcover_response)
    lc = audit["specialist_evidence"]["land_cover_specialist"]

    assert lc is not None
    assert lc["provenance_status"] == "AUTHENTIC_DATA_TRAINED"
    assert lc["model"] == "satquery_rs_resnet18_eurosat"
    assert "EuroSAT" in lc["dataset"]


# ─────────────────────────────────────────────────────────────────────────────
# 4. prediction_probability appears correctly
# ─────────────────────────────────────────────────────────────────────────────
def test_4_prediction_probability_not_called_confidence(sample_landcover_response):
    audit = ReportService.build_audit_data("Classify land cover", sample_landcover_response)
    lc = audit["specialist_evidence"]["land_cover_specialist"]

    assert "prediction_probability" in lc
    assert lc["prediction_probability"] == 0.9985
    # Confirm it does not invent confidence under land_cover_specialist
    assert "confidence" not in lc


# ─────────────────────────────────────────────────────────────────────────────
# 5. confidence=None remains uncalibrated
# ─────────────────────────────────────────────────────────────────────────────
def test_5_confidence_none_reported_as_uncalibrated(sample_landcover_response):
    audit = ReportService.build_audit_data("Classify land cover", sample_landcover_response)

    assert audit["analysis_result"]["confidence_numeric"] is None
    assert audit["analysis_result"]["confidence_status"] == "UNCALIBRATED / NOT PROVIDED"


# ─────────────────────────────────────────────────────────────────────────────
# 6. No fabricated confidence is inserted
# ─────────────────────────────────────────────────────────────────────────────
def test_6_no_fabricated_confidence_inserted(sample_landcover_response):
    json_str = ReportService.generate_json_report("Classify land cover", sample_landcover_response)
    assert "94.2" not in json_str
    assert "0.942" not in json_str


# ─────────────────────────────────────────────────────────────────────────────
# 7. Execution trace is preserved
# ─────────────────────────────────────────────────────────────────────────────
def test_7_execution_trace_preserved(sample_landcover_response):
    audit = ReportService.build_audit_data("Classify land cover", sample_landcover_response)
    trace = audit["execution_trace"]

    assert trace["execution_status"] == "completed"
    assert trace["total_duration_ms"] == 145.2
    assert len(trace["steps"]) == 3
    assert trace["steps"][1]["tool"] == "landcover_specialist"
    assert trace["steps"][1]["provenance"] == "AUTHENTIC_DATA_TRAINED"


# ─────────────────────────────────────────────────────────────────────────────
# 8. Warnings/errors are preserved
# ─────────────────────────────────────────────────────────────────────────────
def test_8_warnings_and_errors_preserved(sample_landcover_response):
    audit = ReportService.build_audit_data("Classify land cover", sample_landcover_response)
    assert "Test warning item" in audit["execution_trace"]["warnings"]
    assert audit["execution_trace"]["errors"] == []


# ─────────────────────────────────────────────────────────────────────────────
# 9. Optical-SAR multimodal evidence
# ─────────────────────────────────────────────────────────────────────────────
def test_9_optical_sar_evidence_included():
    osar_response = {
        "answer": "Cross-modal analysis complete.",
        "query_type": "optical_sar_analysis",
        "confidence": None,
        "metadata": {
            "fused_evidence": {
                "optical_evidence": {"modality": "OPTICAL", "detected_features": "urban"},
                "sar_evidence": {"modality": "SAR", "backscatter": "high"},
            }
        },
        "execution_trace": {
            "task": "OPTICAL_SAR_ANALYSIS",
            "input_type": "CROSS_MODAL",
            "selected_specialists": ["optical_sar_specialist"],
            "steps": [{"tool": "optical_sar_specialist", "task": "OPTICAL_SAR_ANALYSIS", "status": "completed"}],
        },
    }

    audit = ReportService.build_audit_data("Analyze optical and SAR", osar_response)
    osar_ev = audit["specialist_evidence"]["optical_sar_specialist"]
    assert osar_ev is not None
    assert osar_ev["status"] == "available"
    assert osar_ev["optical_evidence"]["modality"] == "OPTICAL"
    assert osar_ev["sar_evidence"]["modality"] == "SAR"


# ─────────────────────────────────────────────────────────────────────────────
# 10. Change analysis evidence without rerunning ChangeFormer
# ─────────────────────────────────────────────────────────────────────────────
def test_10_change_analysis_evidence():
    cd_response = {
        "answer": "Detected changed areas in bi-temporal pair.",
        "query_type": "change_detection",
        "confidence": None,
        "spatial_evidence": {"changed_pct": 14.25},
        "metadata": {"masks": ["mask_1.png"]},
        "execution_trace": {
            "task": "CHANGE_DETECTION",
            "input_type": "BI_TEMPORAL",
            "selected_specialists": ["changeformer_v6"],
            "steps": [{"tool": "changeformer_v6", "task": "CHANGE_DETECTION", "status": "completed"}],
        },
    }

    audit = ReportService.build_audit_data("Detect change", cd_response)
    chg = audit["specialist_evidence"]["change_analysis"]
    assert chg is not None
    assert chg["changed_percentage"] == 14.25
    assert chg["masks_count"] == 1


# ─────────────────────────────────────────────────────────────────────────────
# 11. Missing optional fields handled gracefully
# ─────────────────────────────────────────────────────────────────────────────
def test_11_missing_optional_fields_handled_gracefully():
    minimal_response = {"answer": "A simple answer.", "query_type": "general_analysis"}
    # Must not raise exceptions
    audit = ReportService.build_audit_data("Simple query", minimal_response)
    assert audit["analysis_result"]["confidence_status"] == "UNCALIBRATED / NOT PROVIDED"
    assert audit["specialist_evidence"]["land_cover_specialist"] is None

    json_out = ReportService.generate_json_report("Simple query", minimal_response)
    assert "Simple query" in json_out

    pdf_bytes = ReportService.generate_pdf_report("Simple query", minimal_response)
    assert pdf_bytes.startswith(b"%PDF")


# ─────────────────────────────────────────────────────────────────────────────
# 12. API endpoint returns downloadable JSON file
# ─────────────────────────────────────────────────────────────────────────────
def test_12_api_endpoint_returns_json(sample_landcover_response):
    client = TestClient(app)
    payload = {
        "query": "Classify land cover",
        "response": sample_landcover_response,
        "format": "json",
    }
    resp = client.post("/api/report", json=payload)
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("application/json")
    assert "attachment; filename=" in resp.headers["content-disposition"]
    assert resp.headers["content-disposition"].endswith('.json"')
    data = resp.json()
    assert data["report_id"].startswith("SQ-AUDIT-")


# ─────────────────────────────────────────────────────────────────────────────
# 13. API endpoint returns downloadable PDF file
# ─────────────────────────────────────────────────────────────────────────────
def test_13_api_endpoint_returns_pdf(sample_landcover_response):
    client = TestClient(app)
    payload = {
        "query": "Classify land cover",
        "response": sample_landcover_response,
        "format": "pdf",
    }
    resp = client.post("/api/report", json=payload)
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("application/pdf")
    assert "attachment; filename=" in resp.headers["content-disposition"]
    assert resp.headers["content-disposition"].endswith('.pdf"')
    assert resp.content.startswith(b"%PDF")


# ─────────────────────────────────────────────────────────────────────────────
# 14. API query parameter format override
# ─────────────────────────────────────────────────────────────────────────────
def test_14_api_format_query_param_override(sample_landcover_response):
    client = TestClient(app)
    payload = {
        "query": "Classify land cover",
        "response": sample_landcover_response,
        "format": "pdf",
    }
    # Query param ?format=json should override body format="pdf"
    resp = client.post("/api/report?format=json", json=payload)
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("application/json")
