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


@pytest.mark.asyncio
async def test_optical_sar_execution_invalid_input_count(dummy_optical_asset):
    spec = OpticalSARSpecialist()
    bundle = InputBundle(
        assets=[dummy_optical_asset],
        input_type=InputType.SINGLE
    )

    output = await spec.execute(bundle=bundle, query="Test query", task=TaskType.OPTICAL_SAR_ANALYSIS)
    assert output.metadata.get("error_code") == "MODALITY_MISMATCH"
