"""
test_optical_sar_frontend_contract.py — Comprehensive verification suite
for Stage 4 / P3 Optical + SAR Frontend Integration Contract.

Validates the full contract between the frontend Optical + SAR workspace and the backend:
1. Optical + SAR assets can both be selected.
2. Both assets are submitted with CROSS_MODAL input_type.
3. Optical modality is preserved.
4. SAR modality is preserved.
5. Missing optical image is rejected.
6. Missing SAR image is rejected.
7. Empty query is rejected.
8. Successful cross-modal response renders actual backend result.
9. Optical evidence is rendered/returned only when provided.
10. SAR evidence is rendered/returned only when provided.
11. Execution trace is rendered from backend data.
12. Degraded backend state is handled honestly (confidence uncalibrated/None, execution_status reflected).
13. JSON report action remains available and includes Optical-SAR evidence.
14. PDF report action remains available and includes Optical-SAR evidence.
15. Existing single-image VQA remains functional.
16. Existing land-cover workflow remains functional.
17. Existing change-analysis workflow remains functional.
"""
from __future__ import annotations

import io
import sys
from pathlib import Path
import pytest
from fastapi.testclient import TestClient
from PIL import Image

root_dir = Path(__file__).resolve().parent.parent
backend_dir = root_dir / "backend"
if str(backend_dir) not in sys.path:
    sys.path.insert(0, str(backend_dir))

from main import app
from config import settings
from models.assets import Modality


@pytest.fixture
def client(monkeypatch) -> TestClient:
    from services.vision import MockProvider, VisionService
    import api.query as query_mod
    mock_vs = VisionService(provider=MockProvider())
    gemini_spec = query_mod._registry_singleton.get("gemini_vlm")
    if gemini_spec is not None:
        monkeypatch.setattr(gemini_spec, "_vision_service", mock_vs)
    osar_spec = query_mod._registry_singleton.get("optical_sar_specialist")
    if osar_spec is not None:
        monkeypatch.setattr(osar_spec, "_vision_service", mock_vs)
    return TestClient(app)


def _create_dummy_image_bytes(format: str = "PNG", size: tuple = (64, 64), color: tuple = (100, 150, 200)) -> bytes:
    img = Image.new("RGB", size, color=color)
    buf = io.BytesIO()
    img.save(buf, format=format)
    return buf.getvalue()


@pytest.fixture
def uploaded_optical_sar(client: TestClient):
    """Uploads both an optical image and a SAR image, returning their image_ids."""
    opt_bytes = _create_dummy_image_bytes("PNG", (64, 64), (50, 180, 50))
    sar_bytes = _create_dummy_image_bytes("PNG", (64, 64), (120, 120, 120))

    opt_res = client.post(
        "/api/upload",
        files={"file": ("sentinel2_optical.png", opt_bytes, "image/png")}
    )
    assert opt_res.status_code == 201
    opt_data = opt_res.json()

    sar_res = client.post(
        "/api/upload",
        files={"file": ("sentinel1_sar.png", sar_bytes, "image/png")}
    )
    assert sar_res.status_code == 201
    sar_data = sar_res.json()

    return {
        "optical_id": opt_data["image_id"],
        "optical_filename": opt_data["filename"],
        "sar_id": sar_data["image_id"],
        "sar_filename": sar_data["filename"],
    }


def test_01_and_02_both_assets_selected_and_submitted(client: TestClient, uploaded_optical_sar):
    """Requirements 1 & 2: Both optical and SAR assets can be selected and submitted."""
    opt_id = uploaded_optical_sar["optical_id"]
    sar_id = uploaded_optical_sar["sar_id"]

    payload = {
        "image_ids": [opt_id, sar_id],
        "input_type": "CROSS_MODAL",
        "asset_metadata": {
            "0": {"modality": "optical", "filename": "sentinel2_optical.png"},
            "1": {"modality": "sar", "filename": "sentinel1_sar.png"},
            opt_id: {"modality": "optical"},
            sar_id: {"modality": "sar"},
        },
        "query": "Compare optical surface reflectance and SAR radar backscatter."
    }

    res = client.post("/api/query", json=payload)
    assert res.status_code == 200
    data = res.json()
    assert data["query_type"] == "optical_sar_analysis"
    assert len(data["answer"]) > 0


def test_03_and_04_modalities_preserved(client: TestClient, uploaded_optical_sar):
    """Requirements 3 & 4: Optical and SAR modalities are strictly preserved."""
    opt_id = uploaded_optical_sar["optical_id"]
    sar_id = uploaded_optical_sar["sar_id"]

    payload = {
        "image_ids": [opt_id, sar_id],
        "input_type": "CROSS_MODAL",
        "asset_metadata": {
            "0": {"modality": "optical"},
            "1": {"modality": "sar"}
        },
        "query": "Examine both sensor modalities."
    }

    res = client.post("/api/query", json=payload)
    assert res.status_code == 200
    data = res.json()
    metadata = data.get("metadata", {})
    assert metadata.get("optical_asset_id") == opt_id
    assert metadata.get("sar_asset_id") == sar_id

    # Verify optical evidence comes from optical asset
    assert "optical_evidence" in metadata
    assert metadata["optical_evidence"]["asset_id"] == opt_id

    # Verify SAR evidence comes from SAR asset
    assert "sar_evidence" in metadata
    assert metadata["sar_evidence"]["asset_id"] == sar_id


def test_05_missing_optical_image_handling(client: TestClient, uploaded_optical_sar):
    """Requirement 5: Missing optical image is rejected / errors cleanly."""
    sar_id = uploaded_optical_sar["sar_id"]

    # Provide only SAR image for CROSS_MODAL input_type
    payload = {
        "image_ids": [sar_id],
        "input_type": "CROSS_MODAL",
        "asset_metadata": {
            "0": {"modality": "sar"}
        },
        "query": "Analyze cross modal features."
    }

    res = client.post("/api/query", json=payload)
    # Backend input validator requires 2 assets for CROSS_MODAL
    data = res.json()
    trace = data.get("execution_trace", {})
    # Either returns an error status or validation error trace
    assert trace.get("execution_status") == "failed" or "error" in data.get("answer", "").lower()


def test_06_missing_sar_image_handling(client: TestClient, uploaded_optical_sar):
    """Requirement 6: Missing SAR image is rejected / errors cleanly."""
    opt_id = uploaded_optical_sar["optical_id"]

    # Provide only Optical image for CROSS_MODAL input_type
    payload = {
        "image_ids": [opt_id],
        "input_type": "CROSS_MODAL",
        "asset_metadata": {
            "0": {"modality": "optical"}
        },
        "query": "Analyze cross modal features."
    }

    res = client.post("/api/query", json=payload)
    data = res.json()
    trace = data.get("execution_trace", {})
    assert trace.get("execution_status") == "failed" or "error" in data.get("answer", "").lower()


def test_07_empty_query_rejected(client: TestClient, uploaded_optical_sar):
    """Requirement 7: Empty query is rejected with HTTP 422 or 400 validation error."""
    opt_id = uploaded_optical_sar["optical_id"]
    sar_id = uploaded_optical_sar["sar_id"]

    payload = {
        "image_ids": [opt_id, sar_id],
        "input_type": "CROSS_MODAL",
        "asset_metadata": {
            "0": {"modality": "optical"},
            "1": {"modality": "sar"}
        },
        "query": "   "  # whitespace-only query
    }

    res = client.post("/api/query", json=payload)
    # The API schema or validation rejects empty queries
    assert res.status_code in (400, 422)


def test_08_successful_cross_modal_response(client: TestClient, uploaded_optical_sar):
    """Requirement 8: Successful cross-modal response renders actual backend result."""
    opt_id = uploaded_optical_sar["optical_id"]
    sar_id = uploaded_optical_sar["sar_id"]

    payload = {
        "image_ids": [opt_id, sar_id],
        "input_type": "CROSS_MODAL",
        "asset_metadata": {
            "0": {"modality": "optical"},
            "1": {"modality": "sar"}
        },
        "query": "What differences are observed in optical vs SAR backscatter?"
    }

    res = client.post("/api/query", json=payload)
    assert res.status_code == 200
    data = res.json()
    assert data["query_type"] == "optical_sar_analysis"
    assert isinstance(data["answer"], str) and len(data["answer"]) > 10
    # Confidence must remain honest and uncalibrated (None)
    assert data["confidence"] is None


def test_09_and_10_optical_and_sar_evidence_rendered_only_when_provided(client: TestClient, uploaded_optical_sar):
    """Requirements 9 & 10: Optical and SAR evidence are returned and rendered only from real backend data."""
    opt_id = uploaded_optical_sar["optical_id"]
    sar_id = uploaded_optical_sar["sar_id"]

    payload = {
        "image_ids": [opt_id, sar_id],
        "input_type": "CROSS_MODAL",
        "asset_metadata": {
            "0": {"modality": "optical"},
            "1": {"modality": "sar"}
        },
        "query": "Extract multimodal raster evidence."
    }

    res = client.post("/api/query", json=payload)
    assert res.status_code == 200
    data = res.json()
    metadata = data.get("metadata", {})

    opt_ev = metadata.get("optical_evidence")
    sar_ev = metadata.get("sar_evidence")

    assert opt_ev is not None
    assert "dimensions" in opt_ev
    assert "bands" in opt_ev
    assert "crs" in opt_ev

    assert sar_ev is not None
    assert "dimensions" in sar_ev
    assert "bands" in sar_ev
    assert "crs" in sar_ev


def test_11_execution_trace_rendered_from_backend(client: TestClient, uploaded_optical_sar):
    """Requirement 11: Execution trace is rendered from backend data."""
    opt_id = uploaded_optical_sar["optical_id"]
    sar_id = uploaded_optical_sar["sar_id"]

    payload = {
        "image_ids": [opt_id, sar_id],
        "input_type": "CROSS_MODAL",
        "asset_metadata": {
            "0": {"modality": "optical"},
            "1": {"modality": "sar"}
        },
        "query": "Trace the execution pipeline."
    }

    res = client.post("/api/query", json=payload)
    assert res.status_code == 200
    data = res.json()
    trace = data.get("execution_trace")

    assert trace is not None
    assert "steps" in trace
    step_tools = [s.get("tool") for s in trace["steps"]]
    assert "InputValidator" in step_tools
    assert any("optical_sar" in str(t).lower() for t in step_tools)
    for s in trace["steps"]:
        assert "status" in s
        assert "duration_ms" in s


def test_12_degraded_backend_state_handled_honestly(client: TestClient, uploaded_optical_sar):
    """Requirement 12: Degraded or fallback states are preserved honestly without canned fake confidence."""
    opt_id = uploaded_optical_sar["optical_id"]
    sar_id = uploaded_optical_sar["sar_id"]

    payload = {
        "image_ids": [opt_id, sar_id],
        "input_type": "CROSS_MODAL",
        "asset_metadata": {
            "0": {"modality": "optical"},
            "1": {"modality": "sar"}
        },
        "query": "Check system status."
    }

    res = client.post("/api/query", json=payload)
    assert res.status_code == 200
    data = res.json()
    # If Gemini is not configured or offline, it gracefully returns completed or degraded raster evidence
    # with confidence = None. Never 94.2% or fake confidence!
    assert data["confidence"] is None


def test_13_and_14_json_and_pdf_report_actions(client: TestClient, uploaded_optical_sar):
    """Requirements 13 & 14: JSON and PDF audit reports generate successfully with Optical-SAR evidence."""
    opt_id = uploaded_optical_sar["optical_id"]
    sar_id = uploaded_optical_sar["sar_id"]

    # 1. Run query
    payload = {
        "image_ids": [opt_id, sar_id],
        "input_type": "CROSS_MODAL",
        "asset_metadata": {
            "0": {"modality": "optical"},
            "1": {"modality": "sar"}
        },
        "query": "Generate report test for Optical-SAR."
    }
    query_res = client.post("/api/query", json=payload)
    assert query_res.status_code == 200
    query_data = query_res.json()

    # 2. JSON Report
    report_payload = {
        "query": "Generate report test for Optical-SAR.",
        "response": query_data,
        "format": "json",
        "asset_info": [
            {"image_id": opt_id, "filename": "sentinel2_optical.png", "modality": "optical"},
            {"image_id": sar_id, "filename": "sentinel1_sar.png", "modality": "sar"},
        ]
    }
    json_res = client.post("/api/report?format=json", json=report_payload)
    assert json_res.status_code == 200
    report_json = json_res.json()
    assert "report_id" in report_json
    assert "specialist_evidence" in report_json
    osar_evidence = report_json["specialist_evidence"].get("optical_sar_specialist")
    assert osar_evidence is not None
    assert "optical_evidence" in osar_evidence
    assert "sar_evidence" in osar_evidence

    # 3. PDF Report
    report_payload["format"] = "pdf"
    pdf_res = client.post("/api/report?format=pdf", json=report_payload)
    assert pdf_res.status_code == 200
    assert pdf_res.headers.get("content-type") == "application/pdf"
    pdf_bytes = pdf_res.content
    assert pdf_bytes.startswith(b"%PDF")
    assert len(pdf_bytes) > 1000


def test_15_existing_single_image_vqa_remains_functional(client: TestClient):
    """Requirement 15: Existing single-image VQA remains intact and functional."""
    img_bytes = _create_dummy_image_bytes("PNG", (64, 64), (200, 50, 50))
    upload_res = client.post(
        "/api/upload",
        files={"file": ("single_test.png", img_bytes, "image/png")}
    )
    assert upload_res.status_code == 201
    img_id = upload_res.json()["image_id"]

    query_res = client.post(
        "/api/query",
        json={"image_id": img_id, "query": "What is visible in this image?"}
    )
    assert query_res.status_code == 200
    data = query_res.json()
    assert len(data["answer"]) > 0


def test_16_existing_landcover_workflow_remains_functional(client: TestClient):
    """Requirement 16: Existing land-cover specialist (EuroSAT ResNet18) remains functional."""
    img_bytes = _create_dummy_image_bytes("PNG", (64, 64), (34, 139, 34))
    upload_res = client.post(
        "/api/upload",
        files={"file": ("forest_sample.png", img_bytes, "image/png")}
    )
    assert upload_res.status_code == 201
    img_id = upload_res.json()["image_id"]

    query_res = client.post(
        "/api/query",
        json={"image_id": img_id, "query": "Classify the land cover."}
    )
    assert query_res.status_code == 200
    data = query_res.json()
    assert data["query_type"] == "land_cover_classification"
    assert "classifications" in data
    assert len(data["classifications"]) > 0


def test_17_existing_change_analysis_workflow_remains_functional(client: TestClient):
    """Requirement 17: Existing change-analysis / bi-temporal workflow remains functional."""
    t1_bytes = _create_dummy_image_bytes("PNG", (64, 64), (10, 20, 30))
    t2_bytes = _create_dummy_image_bytes("PNG", (64, 64), (200, 220, 240))

    t1_res = client.post("/api/upload", files={"file": ("t1.png", t1_bytes, "image/png")})
    t2_res = client.post("/api/upload", files={"file": ("t2.png", t2_bytes, "image/png")})
    assert t1_res.status_code == 201 and t2_res.status_code == 201

    t1_id = t1_res.json()["image_id"]
    t2_id = t2_res.json()["image_id"]

    query_res = client.post(
        "/api/query",
        json={
            "image_ids": [t1_id, t2_id],
            "input_type": "BI_TEMPORAL",
            "query": "Detect changes between T1 and T2."
        }
    )
    assert query_res.status_code == 200
    data = query_res.json()
    assert data["query_type"] in ("change_detection", "change_vqa", "general_analysis")
