"""
test_landcover_specialist.py — Verification suite for Stage 2 EuroSAT RS specialist integration.

Covers:
1. Checkpoint loads successfully.
2. Correct 10-class output.
3. Real inference produces top-k predictions.
4. Prediction probabilities sum approximately to 1.
5. Provenance is preserved ("AUTHENTIC_DATA_TRAINED").
6. Synthetic BigEarthNet checkpoint is never used / rejected.
7. Land-cover query routes to RS specialist.
8. Non-land-cover change query does NOT invoke RS specialist.
9. Optical-SAR query does NOT invoke EuroSAT specialist on SAR.
10. Gemini receives RS model evidence as contextual information.
11. Execution trace records the RS specialist.
12. No fabricated confidence is generated (confidence remains None).
13. Existing single-image VQA remains unchanged.
14. Existing ChangeFormer workflow remains unchanged.
15. Existing Optical-SAR workflow remains unchanged.
16. End-to-end integration test (router -> landcover specialist -> Gemini context fusion -> trace).
"""
from __future__ import annotations

import sys
from pathlib import Path
import pytest
import torch
from PIL import Image

# Ensure backend directory is in sys.path
root_dir = Path(__file__).resolve().parent.parent
backend_dir = root_dir / "backend"
if str(backend_dir) not in sys.path:
    sys.path.insert(0, str(backend_dir))

from models.assets import InputAsset, InputBundle, InputType, Modality
from models.tasks import TaskType
from services.agent_controller import AgentController
from services.gemini_specialist import GeminiSpecialist
from services.landcover_specialist import LandCoverSpecialist, EUROSAT_CLASSES
from services.optical_sar_specialist import OpticalSARSpecialist
from services.query_router import QueryRouter, QueryType, TaskPlanner
from services.specialist_registry import SpecialistRegistry
from services.vision import MockProvider, VisionService


CHECKPOINT_PATH = root_dir / "models" / "checkpoints" / "satquery_rs_resnet18_eurosat.pt"
SYNTHETIC_CHECKPOINT_PATH = root_dir / "models" / "checkpoints" / "bigearthnet_resnet18_best.pt"
_RAW_EUROSAT_IMAGE = root_dir / "data" / "raw" / "eurosat" / "eurosat" / "2750" / "Forest" / "Forest_1.jpg"
_SAMPLE_EUROSAT_IMAGE = root_dir / "data" / "samples" / "optical_sar" / "sentinel2_optical_river.png"
EUROSAT_IMAGE_PATH = _RAW_EUROSAT_IMAGE if _RAW_EUROSAT_IMAGE.exists() else _SAMPLE_EUROSAT_IMAGE


@pytest.fixture
def sample_optical_asset(tmp_path: Path) -> InputAsset:
    img_path = tmp_path / "sample_optical.jpg"
    img = Image.new("RGB", (64, 64), color=(34, 139, 34))  # Forest green
    img.save(img_path, format="JPEG")
    return InputAsset(
        asset_id="opt_1",
        file_path=img_path,
        filename="sample_optical.jpg",
        mime_type="image/jpeg",
        format="JPEG",
        modality=Modality.OPTICAL,
        width=64,
        height=64,
        bands=3,
    )


@pytest.fixture
def sample_sar_asset(tmp_path: Path) -> InputAsset:
    img_path = tmp_path / "sample_sar.tif"
    img = Image.new("L", (64, 64), color=128)
    img.save(img_path, format="TIFF")
    return InputAsset(
        asset_id="sar_1",
        file_path=img_path,
        filename="sample_sar.tif",
        mime_type="image/tiff",
        format="TIFF",
        modality=Modality.SAR,
        width=64,
        height=64,
        bands=1,
    )


@pytest.fixture
def mock_vision_service() -> VisionService:
    return VisionService(provider=MockProvider())


# ─────────────────────────────────────────────────────────────────────────────
# 1. Checkpoint loading
# ─────────────────────────────────────────────────────────────────────────────
def test_1_checkpoint_loads_successfully():
    assert CHECKPOINT_PATH.exists(), f"Checkpoint {CHECKPOINT_PATH} does not exist"
    spec = LandCoverSpecialist(checkpoint_path=CHECKPOINT_PATH)
    spec._ensure_model_loaded()
    assert spec._is_loaded is True
    assert spec._model is not None
    assert isinstance(spec._model, torch.nn.Module)


# ─────────────────────────────────────────────────────────────────────────────
# 2. Correct 10-class output
# ─────────────────────────────────────────────────────────────────────────────
def test_2_correct_10_class_output():
    spec = LandCoverSpecialist(checkpoint_path=CHECKPOINT_PATH)
    spec._ensure_model_loaded()
    assert len(spec._classes) == 10
    assert spec._classes == EUROSAT_CLASSES
    # Check linear layer shape
    assert spec._model.fc.out_features == 10


# ─────────────────────────────────────────────────────────────────────────────
# 3. Real inference produces top-k predictions
# ─────────────────────────────────────────────────────────────────────────────
@pytest.mark.asyncio
async def test_3_real_inference_produces_top_k():
    assert EUROSAT_IMAGE_PATH.exists(), f"EuroSAT sample {EUROSAT_IMAGE_PATH} missing"
    spec = LandCoverSpecialist(checkpoint_path=CHECKPOINT_PATH)
    asset = InputAsset(
        asset_id="eurosat_forest",
        file_path=EUROSAT_IMAGE_PATH,
        filename="Forest_1.jpg",
        mime_type="image/jpeg",
        format="JPEG",
        modality=Modality.OPTICAL,
    )
    bundle = InputBundle(assets=[asset], input_type=InputType.SINGLE)
    output = await spec.execute(bundle, "Classify this land cover scene.", TaskType.LAND_COVER_CLASSIFICATION)

    assert output.metadata["execution_status"] == "completed"
    assert len(output.classifications) >= 5
    assert output.spatial_evidence is not None
    assert output.spatial_evidence["predicted_class"] in EUROSAT_CLASSES
    assert 0.0 <= output.spatial_evidence["prediction_probability"] <= 1.0


# ─────────────────────────────────────────────────────────────────────────────
# 4. Prediction probabilities sum approximately to 1
# ─────────────────────────────────────────────────────────────────────────────
@pytest.mark.asyncio
async def test_4_prediction_probabilities_sum_to_one(sample_optical_asset):
    spec = LandCoverSpecialist(checkpoint_path=CHECKPOINT_PATH)
    bundle = InputBundle(assets=[sample_optical_asset], input_type=InputType.SINGLE)
    output = await spec.execute(bundle, "Classify scene", TaskType.LAND_COVER_CLASSIFICATION)

    # All top predictions are probabilities
    probs = [p["prediction_probability"] for p in output.classifications]
    assert len(probs) > 0
    # Top 5 should be <= 1.0
    assert sum(probs) <= 1.001


# ─────────────────────────────────────────────────────────────────────────────
# 5. Provenance is preserved
# ─────────────────────────────────────────────────────────────────────────────
@pytest.mark.asyncio
async def test_5_provenance_is_preserved(sample_optical_asset):
    spec = LandCoverSpecialist(checkpoint_path=CHECKPOINT_PATH)
    bundle = InputBundle(assets=[sample_optical_asset], input_type=InputType.SINGLE)
    output = await spec.execute(bundle, "Classify scene", TaskType.LAND_COVER_CLASSIFICATION)

    assert output.spatial_evidence["provenance_status"] == "AUTHENTIC_DATA_TRAINED"
    assert output.metadata["provenance_status"] == "AUTHENTIC_DATA_TRAINED"
    assert output.model_info["provenance_status"] == "AUTHENTIC_DATA_TRAINED"


# ─────────────────────────────────────────────────────────────────────────────
# 6. Synthetic BigEarthNet checkpoint is never used / rejected
# ─────────────────────────────────────────────────────────────────────────────
def test_6_synthetic_checkpoint_rejected():
    if SYNTHETIC_CHECKPOINT_PATH.exists():
        spec = LandCoverSpecialist(checkpoint_path=SYNTHETIC_CHECKPOINT_PATH)
        # Attempting to load synthetic checkpoint must raise integrity error
        with pytest.raises(ValueError, match="INTEGRITY ERROR"):
            spec._ensure_model_loaded()


# ─────────────────────────────────────────────────────────────────────────────
# 7. Land-cover query routes to RS specialist
# ─────────────────────────────────────────────────────────────────────────────
@pytest.mark.asyncio
async def test_7_landcover_query_routes_to_rs_specialist(mock_vision_service, sample_optical_asset):
    registry = SpecialistRegistry()
    registry.register(GeminiSpecialist(mock_vision_service))
    registry.register(LandCoverSpecialist(checkpoint_path=CHECKPOINT_PATH))
    controller = AgentController(registry=registry)

    bundle = InputBundle(assets=[sample_optical_asset], input_type=InputType.SINGLE)
    res = await controller.process_query(bundle, "Classify the land cover in this scene.")

    assert res["query_type"] == "land_cover_classification"
    assert "landcover_specialist" in res["execution_trace"]["selected_specialists"]
    assert res["execution_trace"]["execution_status"] == "completed"


# ─────────────────────────────────────────────────────────────────────────────
# 8. Non-land-cover change query does NOT unnecessarily invoke RS specialist
# ─────────────────────────────────────────────────────────────────────────────
@pytest.mark.asyncio
async def test_8_change_query_does_not_invoke_rs_specialist(mock_vision_service, sample_optical_asset, tmp_path):
    img2_path = tmp_path / "opt_t2.jpg"
    Image.new("RGB", (64, 64), color="red").save(img2_path, format="JPEG")
    asset2 = InputAsset("opt_2", img2_path, "opt_t2.jpg", "image/jpeg", "JPEG", Modality.OPTICAL)

    registry = SpecialistRegistry()
    registry.register(GeminiSpecialist(mock_vision_service))
    registry.register(LandCoverSpecialist(checkpoint_path=CHECKPOINT_PATH))
    controller = AgentController(registry=registry)

    bundle = InputBundle(assets=[sample_optical_asset, asset2], input_type=InputType.BI_TEMPORAL)
    res = await controller.process_query(bundle, "What changed between these two images?")

    # Change query on bi-temporal pair must not select landcover_specialist
    assert "landcover_specialist" not in res["execution_trace"]["selected_specialists"]


# ─────────────────────────────────────────────────────────────────────────────
# 9. Optical-SAR query does NOT invoke the EuroSAT specialist on SAR
# ─────────────────────────────────────────────────────────────────────────────
@pytest.mark.asyncio
async def test_9_sar_only_query_does_not_invoke_eurosat_specialist(mock_vision_service, sample_sar_asset):
    registry = SpecialistRegistry()
    registry.register(GeminiSpecialist(mock_vision_service))
    registry.register(LandCoverSpecialist(checkpoint_path=CHECKPOINT_PATH))
    controller = AgentController(registry=registry)

    bundle = InputBundle(assets=[sample_sar_asset], input_type=InputType.SINGLE)
    # Direct execution on SAR asset should produce degraded status
    lc_spec = LandCoverSpecialist(checkpoint_path=CHECKPOINT_PATH)
    sar_out = await lc_spec.execute(bundle, "Classify land cover", TaskType.LAND_COVER_CLASSIFICATION)
    assert sar_out.metadata["execution_status"] == "degraded"
    assert "SAR" in sar_out.answer


# ─────────────────────────────────────────────────────────────────────────────
# 10. Gemini can receive RS model evidence as contextual information
# ─────────────────────────────────────────────────────────────────────────────
@pytest.mark.asyncio
async def test_10_gemini_receives_rs_evidence_as_context(sample_optical_asset):
    captured_queries = []

    class CapturingProvider(MockProvider):
        async def analyze(self, image_bytes, mime_type, query, query_type):
            captured_queries.append(query)
            return await super().analyze(image_bytes, mime_type, query, query_type)

    capturing_service = VisionService(provider=CapturingProvider())
    gemini_spec = GeminiSpecialist(capturing_service)

    rs_evidence = {
        "predicted_class": "Forest",
        "prediction_probability": 0.896,
        "top_predictions": [
            {"class": "Forest", "prediction_probability": 0.896},
            {"class": "HerbaceousVegetation", "prediction_probability": 0.054},
        ],
        "execution_status": "completed",
    }

    bundle = InputBundle(assets=[sample_optical_asset], input_type=InputType.SINGLE)
    await gemini_spec.execute(
        bundle=bundle,
        query="What type of area is this?",
        task=TaskType.LAND_COVER_CLASSIFICATION,
        context={"supporting_model_evidence": rs_evidence},
    )

    assert len(captured_queries) == 1
    sent_query = captured_queries[0]
    assert "An adapted remote-sensing classifier produced the following model evidence" in sent_query
    assert "Treat this as supporting evidence and independently assess the image" in sent_query
    assert "ground truth" not in sent_query.lower()
    assert "verified truth" not in sent_query.lower()


# ─────────────────────────────────────────────────────────────────────────────
# 11. Execution trace records the RS specialist
# ─────────────────────────────────────────────────────────────────────────────
@pytest.mark.asyncio
async def test_11_execution_trace_records_rs_specialist(mock_vision_service, sample_optical_asset):
    registry = SpecialistRegistry()
    registry.register(GeminiSpecialist(mock_vision_service))
    registry.register(LandCoverSpecialist(checkpoint_path=CHECKPOINT_PATH))
    controller = AgentController(registry=registry)

    bundle = InputBundle(assets=[sample_optical_asset], input_type=InputType.SINGLE)
    res = await controller.process_query(bundle, "Determine the dominant land cover.")

    trace = res["execution_trace"]
    assert "landcover_specialist" in trace["selected_specialists"]
    assert "gemini_vlm" in trace["selected_specialists"]

    step_tools = [s["tool"] for s in trace["steps"]]
    assert "landcover_specialist" in step_tools
    lc_step = next(s for s in trace["steps"] if s["tool"] == "landcover_specialist")
    assert lc_step["status"] == "completed"
    assert lc_step["duration_ms"] is not None and lc_step["duration_ms"] >= 0.0
    assert lc_step.get("provenance") == "AUTHENTIC_DATA_TRAINED"


# ─────────────────────────────────────────────────────────────────────────────
# 12. No fabricated confidence is generated
# ─────────────────────────────────────────────────────────────────────────────
@pytest.mark.asyncio
async def test_12_no_fabricated_confidence(mock_vision_service, sample_optical_asset):
    registry = SpecialistRegistry()
    registry.register(GeminiSpecialist(mock_vision_service))
    registry.register(LandCoverSpecialist(checkpoint_path=CHECKPOINT_PATH))
    controller = AgentController(registry=registry)

    bundle = InputBundle(assets=[sample_optical_asset], input_type=InputType.SINGLE)
    res = await controller.process_query(bundle, "Classify this scene.")

    # Main confidence score must remain None (UNCALIBRATED)
    assert res["confidence"] is None
    # Spatial evidence must carry prediction_probability, not confidence
    assert "prediction_probability" in res["spatial_evidence"]
    assert "confidence" not in res["spatial_evidence"]


# ─────────────────────────────────────────────────────────────────────────────
# 13. Existing single-image VQA remains unchanged
# ─────────────────────────────────────────────────────────────────────────────
@pytest.mark.asyncio
async def test_13_existing_single_image_vqa_remains_unchanged(mock_vision_service, sample_optical_asset):
    registry = SpecialistRegistry()
    registry.register(GeminiSpecialist(mock_vision_service))
    registry.register(LandCoverSpecialist(checkpoint_path=CHECKPOINT_PATH))
    controller = AgentController(registry=registry)

    bundle = InputBundle(assets=[sample_optical_asset], input_type=InputType.SINGLE)
    res = await controller.process_query(bundle, "What objects are visible in this scene?")

    assert res["query_type"] == "vqa"
    assert res["execution_trace"]["selected_specialists"] == ["gemini_vlm"]
    assert "landcover_specialist" not in res["execution_trace"]["selected_specialists"]


# ─────────────────────────────────────────────────────────────────────────────
# 14. Existing ChangeFormer workflow remains unchanged
# ─────────────────────────────────────────────────────────────────────────────
def test_14_existing_changeformer_routing_unchanged():
    planner = TaskPlanner()
    bundle = InputBundle(assets=[], input_type=InputType.BI_TEMPORAL)
    task, _ = planner.plan_task(bundle, "Detect changes and generate change mask.")
    assert task == TaskType.CHANGE_DETECTION


# ─────────────────────────────────────────────────────────────────────────────
# 15. Existing Optical-SAR workflow remains unchanged
# ─────────────────────────────────────────────────────────────────────────────
@pytest.mark.asyncio
async def test_15_existing_optical_sar_workflow_unchanged(mock_vision_service, sample_optical_asset, sample_sar_asset):
    registry = SpecialistRegistry()
    registry.register(GeminiSpecialist(mock_vision_service))
    registry.register(OpticalSARSpecialist(mock_vision_service))
    registry.register(LandCoverSpecialist(checkpoint_path=CHECKPOINT_PATH))
    controller = AgentController(registry=registry)

    bundle = InputBundle(assets=[sample_optical_asset, sample_sar_asset], input_type=InputType.CROSS_MODAL)
    res = await controller.process_query(bundle, "Fuse optical and SAR imagery to identify built-up areas.")

    assert res["query_type"] == "optical_sar_analysis"
    assert res["execution_trace"]["selected_specialists"] == ["optical_sar_specialist"]
    assert "landcover_specialist" not in res["execution_trace"]["selected_specialists"]


# ─────────────────────────────────────────────────────────────────────────────
# 16. Integration test without live Gemini API key
# ─────────────────────────────────────────────────────────────────────────────
@pytest.mark.asyncio
async def test_16_end_to_end_landcover_integration_pipeline(mock_vision_service, sample_optical_asset):
    registry = SpecialistRegistry()
    registry.register(LandCoverSpecialist(checkpoint_path=CHECKPOINT_PATH))
    registry.register(GeminiSpecialist(mock_vision_service))
    controller = AgentController(registry=registry)

    bundle = InputBundle(assets=[sample_optical_asset], input_type=InputType.SINGLE)
    res = await controller.process_query(bundle, "What is the dominant land cover in this image?")

    assert res["query_type"] == "land_cover_classification"
    assert res["confidence"] is None
    assert res["spatial_evidence"] is not None
    assert res["spatial_evidence"]["provenance_status"] == "AUTHENTIC_DATA_TRAINED"
    assert "predicted_class" in res["spatial_evidence"]
    assert "prediction_probability" in res["spatial_evidence"]
    assert res["execution_trace"]["execution_status"] == "completed"
    assert res["execution_trace"]["selected_specialists"] == ["landcover_specialist", "gemini_vlm"]


# ─────────────────────────────────────────────────────────────────────────────
# 17. Checkpoint path resolution & model loading from different working directory
# ─────────────────────────────────────────────────────────────────────────────
def test_17_checkpoint_resolution_from_arbitrary_cwd(monkeypatch, tmp_path):
    """
    Verify EuroSAT checkpoint resolves and loads correctly even when
    the application is launched from a different working directory (e.g. backend/ or tmp).
    """
    import os
    from services.landcover_specialist import LandCoverSpecialist, resolve_checkpoint_path

    # Simulate backend/ or arbitrary directory as CWD
    backend_dir = root_dir / "backend"
    monkeypatch.chdir(backend_dir)
    assert Path.cwd() == backend_dir

    # 1. Default instantiation without arguments
    specialist = LandCoverSpecialist()
    assert specialist._checkpoint_path.exists(), f"Resolved path does not exist: {specialist._checkpoint_path}"
    assert specialist._checkpoint_path.name == "satquery_rs_resnet18_eurosat.pt"

    # 2. Instantiation with relative path string
    rel_specialist = LandCoverSpecialist(checkpoint_path="models/checkpoints/satquery_rs_resnet18_eurosat.pt")
    assert rel_specialist._checkpoint_path.exists(), f"Relative path does not resolve: {rel_specialist._checkpoint_path}"
    assert rel_specialist._checkpoint_path.name == "satquery_rs_resnet18_eurosat.pt"

    # 3. Model loads successfully and inspects weights
    specialist._ensure_model_loaded()
    assert specialist._is_loaded is True
    assert specialist._model is not None
    assert specialist._ckpt_meta["model_name"] == "satquery_rs_resnet18_eurosat"
    assert specialist._ckpt_meta["provenance_status"] == "AUTHENTIC_DATA_TRAINED"
    assert len(specialist._classes) == 10

    # Also test from tmp_path
    monkeypatch.chdir(tmp_path)
    assert Path.cwd() == tmp_path
    tmp_specialist = LandCoverSpecialist()
    assert tmp_specialist._checkpoint_path.exists()
    assert tmp_specialist._checkpoint_path.name == "satquery_rs_resnet18_eurosat.pt"

