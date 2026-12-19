import pytest
import sys
from pathlib import Path

# Ensure backend is on sys.path
root_dir = Path(__file__).resolve().parent.parent
backend_dir = root_dir / "backend"
if str(backend_dir) not in sys.path:
    sys.path.insert(0, str(backend_dir))

from models.assets import InputAsset, InputBundle, InputType, Modality
from models.tasks import TaskType
from services.optical_sar_specialist import OpticalSARSpecialist
from services.specialist_registry import SpecialistRegistry


@pytest.fixture
def dummy_optical_asset(tmp_path) -> InputAsset:
    img_path = tmp_path / "optical.jpg"
    img_path.write_bytes(b"\xFF\xD8\xFF\xE0" + b"\x00" * 100)  # dummy JPEG header
    return InputAsset(
        asset_id="opt_1",
        file_path=img_path,
        filename="optical.jpg",
        mime_type="image/jpeg",
        format="JPEG",
        modality=Modality.OPTICAL,
        width=512,
        height=512,
        bands=3,
        crs="EPSG:4326"
    )


@pytest.fixture
def dummy_sar_asset(tmp_path) -> InputAsset:
    img_path = tmp_path / "sar.tif"
    img_path.write_bytes(b"II*\x00" + b"\x00" * 100)  # dummy TIFF header
    return InputAsset(
        asset_id="sar_1",
        file_path=img_path,
        filename="sar.tif",
        mime_type="image/tiff",
        format="TIFF",
        modality=Modality.SAR,
        width=512,
        height=512,
        bands=1,
        crs="EPSG:4326"
    )


def test_optical_sar_specialist_properties():
    spec = OpticalSARSpecialist()
    assert spec.name == "optical_sar_specialist"
    assert spec.version == "1.0.0"
    assert TaskType.OPTICAL_SAR_ANALYSIS in spec.supported_tasks
    assert Modality.OPTICAL in spec.supported_modalities
    assert Modality.SAR in spec.supported_modalities
    assert spec.required_input_count == (2, 2)
    assert spec.output_type == "fused"


def test_specialist_registry_registration():
    registry = SpecialistRegistry()
    spec = OpticalSARSpecialist()
    registry.register(spec)

    retrieved = registry.get("optical_sar_specialist")
    assert retrieved is spec

    found = registry.find_specialists(
        task=TaskType.OPTICAL_SAR_ANALYSIS,
        modalities={Modality.OPTICAL, Modality.SAR},
        input_count=2
    )
    assert len(found) == 1
    assert found[0] is spec


@pytest.mark.asyncio
async def test_optical_sar_execution_success(dummy_optical_asset, dummy_sar_asset):
    spec = OpticalSARSpecialist()
    bundle = InputBundle(
        assets=[dummy_optical_asset, dummy_sar_asset],
        input_type=InputType.CROSS_MODAL
    )

    query = "Use the optical and SAR images together to identify built-up and water-covered regions."
    output = await spec.execute(bundle=bundle, query=query, task=TaskType.OPTICAL_SAR_ANALYSIS)

    assert output is not None
    assert output.answer is not None
    assert "Optical" in output.answer
    assert "SAR" in output.answer
    assert output.confidence is None  # Uncalibrated confidence
    assert output.spatial_evidence is not None
    assert output.spatial_evidence["evidence_available"] is True

    # Verify optical and SAR evidence separation
    opt_ev = output.spatial_evidence["optical_evidence"]
    sar_ev = output.spatial_evidence["sar_evidence"]

    assert opt_ev["modality"] == "OPTICAL"
    assert opt_ev["asset_id"] == "opt_1"
    assert sar_ev["modality"] == "SAR"
    assert sar_ev["asset_id"] == "sar_1"
    assert output.metadata["execution_status"] == "completed"


@pytest.mark.asyncio
async def test_optical_sar_execution_modality_mismatch(dummy_optical_asset):
    spec = OpticalSARSpecialist()
    # Create two optical assets (invalid cross-modal Optical+SAR pair)
    opt_asset2 = InputAsset(
        asset_id="opt_2",
        file_path=dummy_optical_asset.file_path,
        filename="optical2.jpg",
        mime_type="image/jpeg",
        format="JPEG",
        modality=Modality.OPTICAL
    )
    bundle = InputBundle(
        assets=[dummy_optical_asset, opt_asset2],
        input_type=InputType.CROSS_MODAL
    )

    output = await spec.execute(bundle=bundle, query="Test query", task=TaskType.OPTICAL_SAR_ANALYSIS)
    assert output.metadata.get("error_code") == "MODALITY_MISMATCH"
    assert "Optical-SAR processing error" in output.answer
    assert "optical" in output.metadata.get("error_detail", "").lower()


@pytest.mark.asyncio
async def test_optical_sar_execution_missing_optical_input_rejected(dummy_sar_asset):
    spec = OpticalSARSpecialist()
    # Create two SAR assets (missing optical)
    sar_asset2 = InputAsset(
        asset_id="sar_2",
        file_path=dummy_sar_asset.file_path,
        filename="sar2.tif",
        mime_type="image/tiff",
        format="TIFF",
        modality=Modality.SAR
    )
    bundle = InputBundle(
        assets=[dummy_sar_asset, sar_asset2],
        input_type=InputType.CROSS_MODAL
    )

    output = await spec.execute(bundle=bundle, query="Test query", task=TaskType.OPTICAL_SAR_ANALYSIS)
    assert output.metadata.get("error_code") == "MODALITY_MISMATCH"
    assert "Optical-SAR processing error" in output.answer
    assert "sar" in output.metadata.get("error_detail", "").lower()


@pytest.mark.asyncio
async def test_optical_sar_execution_invalid_input_count(dummy_optical_asset):
    spec = OpticalSARSpecialist()
    bundle = InputBundle(
        assets=[dummy_optical_asset],
        input_type=InputType.SINGLE
    )

    output = await spec.execute(bundle=bundle, query="Test query", task=TaskType.OPTICAL_SAR_ANALYSIS)
    assert output.metadata.get("error_code") == "MODALITY_MISMATCH"
    assert "exactly 2 assets" in output.metadata.get("error_detail", "")


# ── Call Boundary & Multi-Image Ingestion Verification ─────────────────────────

from PIL import Image
from typing import List, Tuple, Dict, Any
from services.vision import MockProvider, VisionService
from services.agent_controller import AgentController


class RecordingMockProvider(MockProvider):
    """Spy provider that records calls to inspect boundaries without live APIs."""
    def __init__(self):
        super().__init__()
        self.single_calls = []
        self.multiple_calls = []

    async def analyze(self, image_bytes: bytes, mime_type: str, query: str, query_type: str) -> Dict[str, Any]:
        self.single_calls.append({
            "image_bytes": image_bytes,
            "mime_type": mime_type,
            "query": query,
            "query_type": query_type
        })
        return await super().analyze(image_bytes, mime_type, query, query_type)

    async def analyze_multiple(self, images: List[Tuple[bytes, str]], query: str, query_type: str) -> Dict[str, Any]:
        self.multiple_calls.append({
            "images": images,
            "query": query,
            "query_type": query_type
        })
        return await super().analyze_multiple(images, query, query_type)


class FailingMockProvider(MockProvider):
    """Mock provider that simulates hard runtime failure."""
    async def analyze_multiple(self, images: List[Tuple[bytes, str]], query: str, query_type: str) -> Dict[str, Any]:
        raise RuntimeError("Google Gemini API connection reset or invalid payload")


@pytest.fixture
def valid_optical_asset(tmp_path) -> InputAsset:
    img_path = tmp_path / "valid_optical.jpg"
    img = Image.new("RGB", (64, 64), color="blue")
    img.save(img_path, format="JPEG")
    return InputAsset(
        asset_id="opt_valid",
        file_path=img_path,
        filename="valid_optical.jpg",
        mime_type="image/jpeg",
        format="JPEG",
        modality=Modality.OPTICAL,
        width=64,
        height=64,
        bands=3,
        crs="EPSG:4326"
    )


@pytest.fixture
def valid_sar_asset(tmp_path) -> InputAsset:
    img_path = tmp_path / "valid_sar.png"
    img = Image.new("L", (64, 64), color=128)
    img.save(img_path, format="PNG")
    return InputAsset(
        asset_id="sar_valid",
        file_path=img_path,
        filename="valid_sar.png",
        mime_type="image/png",
        format="PNG",
        modality=Modality.SAR,
        width=64,
        height=64,
        bands=1,
        crs="EPSG:4326"
    )


@pytest.mark.asyncio
async def test_optical_sar_both_images_reach_multimodal_layer(valid_optical_asset, valid_sar_asset):
    """Verify that Optical + SAR query sends BOTH image inputs to the multimodal layer."""
    spy_provider = RecordingMockProvider()
    vision_service = VisionService(provider=spy_provider)
    spec = OpticalSARSpecialist(vision_service=vision_service)

    bundle = InputBundle(
        assets=[valid_optical_asset, valid_sar_asset],
        input_type=InputType.CROSS_MODAL
    )
    query = "Detect flooded regions using optical multispectral and SAR backscatter."
    output = await spec.execute(bundle=bundle, query=query, task=TaskType.OPTICAL_SAR_ANALYSIS)

    # 1. Verify single image analyze was NOT called
    assert len(spy_provider.single_calls) == 0

    # 2. Verify analyze_multiple was called exactly once
    assert len(spy_provider.multiple_calls) == 1
    call = spy_provider.multiple_calls[0]

    # 3. Verify BOTH images reached the multimodal provider
    assert len(call["images"]) == 2
    for img_bytes, mime_type in call["images"]:
        assert isinstance(img_bytes, bytes)
        assert len(img_bytes) > 0
        assert mime_type == "image/jpeg"

    # 4. Verify prompt delineates IMAGE 1 (Optical) and IMAGE 2 (SAR)
    prompt_text = call["query"]
    assert "IMAGE 1 = Optical" in prompt_text
    assert "IMAGE 2 = SAR" in prompt_text
    assert valid_optical_asset.filename in prompt_text
    assert valid_sar_asset.filename in prompt_text
    assert "Reason jointly" in prompt_text

    # 5. Output metadata checks
    assert output.metadata["execution_status"] == "completed"
    assert output.confidence is None


@pytest.mark.asyncio
async def test_optical_only_behavior_remains_unchanged(valid_optical_asset):
    """Verify single-image optical workflow continues calling single-image analyze without regression."""
    spy_provider = RecordingMockProvider()
    vision_service = VisionService(provider=spy_provider)

    result = await vision_service.answer_query(
        image_path=valid_optical_asset.file_path,
        query="What is visible here?",
        query_type="captioning"
    )

    assert len(spy_provider.single_calls) == 1
    assert len(spy_provider.multiple_calls) == 0
    assert result["metadata"]["provider"] == "mock"


@pytest.mark.asyncio
async def test_optical_sar_multimodal_failure_handled_honestly(valid_optical_asset, valid_sar_asset):
    """Verify that if multimodal inference fails, an explicit failure is returned rather than fabricated text."""
    failing_provider = FailingMockProvider()
    vision_service = VisionService(provider=failing_provider)
    spec = OpticalSARSpecialist(vision_service=vision_service)

    bundle = InputBundle(
        assets=[valid_optical_asset, valid_sar_asset],
        input_type=InputType.CROSS_MODAL
    )
    query = "Analyze flood risk"
    output = await spec.execute(bundle=bundle, query=query, task=TaskType.OPTICAL_SAR_ANALYSIS)

    assert output.metadata["execution_status"] == "failed"
    assert output.model_info["status"] == "failed"
    assert "failed" in output.answer.lower()
    assert "Google Gemini API connection reset" in output.metadata["error"]


@pytest.mark.asyncio
async def test_cross_modal_task_routing_and_execution_trace(valid_optical_asset, valid_sar_asset):
    """Verify cross-modal routing and execution trace preservation."""
    spy_provider = RecordingMockProvider()
    vision_service = VisionService(provider=spy_provider)
    spec = OpticalSARSpecialist(vision_service=vision_service)

    registry = SpecialistRegistry()
    registry.register(spec)
    controller = AgentController(registry=registry)

    bundle = InputBundle(
        assets=[valid_optical_asset, valid_sar_asset],
        input_type=InputType.CROSS_MODAL
    )
    query = "Assess changes in vegetation and surface roughness"
    res = await controller.process_query(bundle=bundle, query=query)

    assert res["query_type"] == "optical_sar_analysis"
    assert res["execution_trace"]["selected_specialists"] == ["optical_sar_specialist"]
    assert res["execution_trace"]["execution_status"] == "completed"
    assert res["metadata"]["fused_evidence"]["evidence_available"] is True
    assert res["metadata"]["fused_evidence"]["optical_evidence"]["modality"] == "OPTICAL"
    assert res["metadata"]["fused_evidence"]["sar_evidence"]["modality"] == "SAR"
