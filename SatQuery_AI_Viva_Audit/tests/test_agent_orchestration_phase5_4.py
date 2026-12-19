import pytest
import sys
from pathlib import Path
from PIL import Image

# Ensure backend directory is on sys.path
root_dir = Path(__file__).resolve().parent.parent
backend_dir = root_dir / "backend"
if str(backend_dir) not in sys.path:
    sys.path.insert(0, str(backend_dir))

from models.assets import InputAsset, InputBundle, InputType, Modality
from models.tasks import TaskType
from services.agent_controller import AgentController
from services.gemini_specialist import GeminiSpecialist
from services.optical_sar_specialist import OpticalSARSpecialist
from services.specialist_registry import SpecialistRegistry
from services.vision import MockProvider, VisionService


@pytest.fixture
def mock_vision_service() -> VisionService:
    return VisionService(provider=MockProvider())


@pytest.fixture
def agent_controller(mock_vision_service) -> AgentController:
    registry = SpecialistRegistry()
    registry.register(GeminiSpecialist(mock_vision_service))
    registry.register(OpticalSARSpecialist(mock_vision_service))
    return AgentController(registry=registry)


@pytest.fixture
def sample_optical_asset(tmp_path) -> InputAsset:
    img_path = tmp_path / "sample_opt.jpg"
    img = Image.new("RGB", (32, 32), color="blue")
    img.save(img_path, format="JPEG")
    return InputAsset(
        asset_id="opt_1",
        file_path=img_path,
        filename="sample_opt.jpg",
        mime_type="image/jpeg",
        format="JPEG",
        modality=Modality.OPTICAL,
        width=32,
        height=32,
        bands=3
    )


@pytest.fixture
def sample_sar_asset(tmp_path) -> InputAsset:
    img_path = tmp_path / "sample_sar.tif"
    img = Image.new("L", (32, 32), color=128)
    img.save(img_path, format="TIFF")
    return InputAsset(
        asset_id="sar_1",
        file_path=img_path,
        filename="sample_sar.tif",
        mime_type="image/tiff",
        format="TIFF",
        modality=Modality.SAR,
        width=32,
        height=32,
        bands=1
    )


@pytest.mark.asyncio
async def test_flow_1_single_image_captioning(agent_controller, sample_optical_asset):
    bundle = InputBundle(assets=[sample_optical_asset], input_type=InputType.SINGLE)
    res = await agent_controller.process_query(bundle=bundle, query="Describe this image.")

    assert res["query_type"] == "captioning"
    assert res["execution_trace"]["selected_specialists"] == ["gemini_vlm"]
    assert res["execution_trace"]["execution_status"] == "completed"


@pytest.mark.asyncio
async def test_flow_2_single_image_vqa(agent_controller, sample_optical_asset):
    bundle = InputBundle(assets=[sample_optical_asset], input_type=InputType.SINGLE)
    res = await agent_controller.process_query(bundle=bundle, query="What objects are visible in this image?")

    assert res["query_type"] == "vqa"
    assert res["execution_trace"]["selected_specialists"] == ["gemini_vlm"]
    assert res["execution_trace"]["execution_status"] == "completed"


@pytest.mark.asyncio
async def test_flow_3_single_image_grounding(agent_controller, sample_optical_asset):
    bundle = InputBundle(assets=[sample_optical_asset], input_type=InputType.SINGLE)
    res = await agent_controller.process_query(bundle=bundle, query="Where is the river in this image?")

    assert res["query_type"] == "grounding"
    assert res["execution_trace"]["selected_specialists"] == ["gemini_vlm"]
    assert res["execution_trace"]["execution_status"] == "completed"


@pytest.mark.asyncio
async def test_flow_4_optical_sar_analysis(agent_controller, sample_optical_asset, sample_sar_asset):
    bundle = InputBundle(assets=[sample_optical_asset, sample_sar_asset], input_type=InputType.CROSS_MODAL)
    query = "Use the optical and SAR images together to identify built-up and water-covered regions."
    res = await agent_controller.process_query(bundle=bundle, query=query)

    assert res["query_type"] == "optical_sar_analysis"
    assert res["execution_trace"]["selected_specialists"] == ["optical_sar_specialist"]
    assert res["execution_trace"]["execution_status"] == "completed"
    assert res["metadata"]["fused_evidence"]["evidence_available"] is True
    assert res["metadata"]["fused_evidence"]["optical_evidence"]["modality"] == "OPTICAL"
    assert res["metadata"]["fused_evidence"]["sar_evidence"]["modality"] == "SAR"
