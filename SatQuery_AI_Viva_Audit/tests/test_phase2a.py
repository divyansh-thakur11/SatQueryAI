"""
test_phase2a.py — Test suite for Phase 2A Agentic Architecture Foundation.

Covers all 13 specified test requirements:
1. Single optical image
2. Single SAR image
3. Single multispectral image
4. Bi-temporal pair
5. Cross-modal optical + SAR pair
6. Invalid input count
7. Unsupported format
8. Missing/unavailable metadata (no fabrication)
9. Specialist registration
10. Specialist lookup
11. Task routing (intent + configuration)
12. Agent execution trace (auditable, selection_reason, no hidden CoT)
13. Existing Gemini single-image query path
"""
from __future__ import annotations

import io
import os
import sys
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional, Set, Tuple
from PIL import Image

# Add backend directory to path
backend_dir = Path(__file__).resolve().parent.parent / "backend"
if str(backend_dir) not in sys.path:
    sys.path.insert(0, str(backend_dir))

from models.assets import GeospatialBounds, InputAsset, InputBundle, InputType, Modality
from models.execution import ExecutionTrace, SpecialistOutput
from models.tasks import TaskType
from services.agent_controller import AgentController
from services.gemini_specialist import GeminiSpecialist
from services.input_validator import InputValidator
from services.query_router import QueryRouter, QueryType, TaskPlanner
from services.result_fusion import ResultFusion
from services.specialist_base import Specialist
from services.specialist_registry import SpecialistRegistry


class DummySpecialist(Specialist):
    """Mock specialist for testing registration and lookup."""

    def __init__(
        self,
        name: str = "mock_specialist",
        tasks: Optional[Set[TaskType]] = None,
        modalities: Optional[Set[Modality]] = None,
        input_count: Tuple[int, int] = (1, 1),
    ) -> None:
        self._name = name
        self._tasks = tasks or {TaskType.CHANGE_DETECTION}
        self._modalities = modalities or {Modality.OPTICAL}
        self._input_count = input_count

    @property
    def name(self) -> str:
        return self._name

    @property
    def version(self) -> str:
        return "1.0.0-test"

    @property
    def supported_tasks(self) -> Set[TaskType]:
        return self._tasks

    @property
    def supported_modalities(self) -> Set[Modality]:
        return self._modalities

    @property
    def required_input_count(self) -> Tuple[int, int]:
        return self._input_count

    @property
    def output_type(self) -> str:
        return "test_output"

    async def execute(
        self,
        bundle: InputBundle,
        query: str,
        task: TaskType,
        context: Optional[Dict[str, Any]] = None,
    ) -> SpecialistOutput:
        return SpecialistOutput(
            answer="Dummy specialist answer.",
            confidence=0.88,
            detections=[{"label": "test_object"}],
            model_info={"name": self.name, "version": self.version},
        )


class MockVisionService:
    """Mock VisionService to test the GeminiSpecialist adapter without external API calls."""

    async def answer_query(self, image_path: Path, query: str, query_type: str) -> Dict[str, Any]:
        return {
            "answer": f"Mocked Gemini answer for query: '{query}'",
            "metadata": {
                "provider": "mock_gemini",
                "model": "gemini-3.1-flash-lite",
            },
        }


class TestPhase2AArchitecture(unittest.IsolatedAsyncioTestCase):

    @classmethod
    def setUpClass(cls) -> None:
        cls.temp_dir = tempfile.TemporaryDirectory()
        cls.temp_path = Path(cls.temp_dir.name)

        # 1. Create a dummy optical RGB image
        cls.optical_path = cls.temp_path / "optical.jpg"
        img_opt = Image.new("RGB", (100, 100), color=(120, 150, 80))
        img_opt.save(cls.optical_path, format="JPEG")

        # 2. Create a dummy SAR image (grayscale single channel)
        cls.sar_path = cls.temp_path / "sar.png"
        img_sar = Image.new("L", (100, 100), color=100)
        img_sar.save(cls.sar_path, format="PNG")

        # 3. Create a dummy multispectral image (TIFF)
        cls.ms_path = cls.temp_path / "multispectral.tif"
        img_ms = Image.new("RGB", (100, 100), color=(50, 200, 100))
        img_ms.save(cls.ms_path, format="TIFF")

        # 4. Create an unreadable / unsupported file
        cls.corrupt_path = cls.temp_path / "corrupted.jpg"
        with open(cls.corrupt_path, "wb") as f:
            f.write(b"this is not an image file content")

    @classmethod
    def tearDownClass(cls) -> None:
        cls.temp_dir.cleanup()

    # ──────────────────────────────────────────────────────────────────────────
    # Test 1: Single Optical Image
    # ──────────────────────────────────────────────────────────────────────────
    def test_01_single_optical_image(self) -> None:
        asset = InputAsset(
            asset_id="opt-1",
            file_path=self.optical_path,
            filename="optical.jpg",
            mime_type="image/jpeg",
            format="JPEG",
            modality=Modality.OPTICAL,
        )
        bundle = InputBundle.from_single_asset(asset)
        validator = InputValidator()
        result = validator.validate(bundle)

        self.assertTrue(result.valid)
        self.assertEqual(result.input_type, InputType.SINGLE)
        self.assertEqual(len(result.errors), 0)

    # ──────────────────────────────────────────────────────────────────────────
    # Test 2: Single SAR Image
    # ──────────────────────────────────────────────────────────────────────────
    def test_02_single_sar_image(self) -> None:
        asset = InputAsset(
            asset_id="sar-1",
            file_path=self.sar_path,
            filename="sar.png",
            mime_type="image/png",
            format="PNG",
            modality=Modality.SAR,
        )
        bundle = InputBundle.from_single_asset(asset)
        validator = InputValidator()
        result = validator.validate(bundle)

        self.assertTrue(result.valid)
        self.assertEqual(result.input_type, InputType.SINGLE)
        self.assertEqual(len(result.errors), 0)

    # ──────────────────────────────────────────────────────────────────────────
    # Test 3: Single Multispectral Image
    # ──────────────────────────────────────────────────────────────────────────
    def test_03_single_multispectral_image(self) -> None:
        asset = InputAsset(
            asset_id="ms-1",
            file_path=self.ms_path,
            filename="multispectral.tif",
            mime_type="image/tiff",
            format="TIFF",
            modality=Modality.MULTISPECTRAL,
        )
        bundle = InputBundle.from_single_asset(asset)
        validator = InputValidator()
        result = validator.validate(bundle)

        self.assertTrue(result.valid)
        self.assertEqual(result.input_type, InputType.SINGLE)
        self.assertEqual(len(result.errors), 0)

    # ──────────────────────────────────────────────────────────────────────────
    # Test 4: Bi-temporal Pair Validation & Planning
    # ──────────────────────────────────────────────────────────────────────────
    def test_04_bi_temporal_pair(self) -> None:
        t1 = datetime(2023, 1, 1, tzinfo=timezone.utc)
        t2 = datetime(2025, 1, 1, tzinfo=timezone.utc)

        before = InputAsset(
            asset_id="t1",
            file_path=self.optical_path,
            filename="before.jpg",
            mime_type="image/jpeg",
            format="JPEG",
            modality=Modality.OPTICAL,
            acquisition_timestamp=t1,
        )
        after = InputAsset(
            asset_id="t2",
            file_path=self.optical_path,
            filename="after.jpg",
            mime_type="image/jpeg",
            format="JPEG",
            modality=Modality.OPTICAL,
            acquisition_timestamp=t2,
        )
        bundle = InputBundle.from_bitemporal_pair(before, after)
        validator = InputValidator()
        result = validator.validate(bundle)

        self.assertTrue(result.valid)
        self.assertEqual(result.input_type, InputType.BI_TEMPORAL)

        # Verify task planning for change-oriented vs descriptive queries
        planner = TaskPlanner()
        task_change, _ = planner.plan_task(bundle, "What changes occurred between these dates?")
        self.assertEqual(task_change, TaskType.CHANGE_VQA)

        task_desc, _ = planner.plan_task(bundle, "Describe this region.")
        self.assertEqual(task_desc, TaskType.CAPTIONING)

    # ──────────────────────────────────────────────────────────────────────────
    # Test 5: Cross-modal Optical + SAR Pair
    # ──────────────────────────────────────────────────────────────────────────
    def test_05_cross_modal_pair(self) -> None:
        optical = InputAsset(
            asset_id="opt-pair",
            file_path=self.optical_path,
            filename="optical.jpg",
            mime_type="image/jpeg",
            format="JPEG",
            modality=Modality.OPTICAL,
        )
        sar = InputAsset(
            asset_id="sar-pair",
            file_path=self.sar_path,
            filename="sar.png",
            mime_type="image/png",
            format="PNG",
            modality=Modality.SAR,
        )
        bundle = InputBundle.from_cross_modal_pair(optical, sar)
        validator = InputValidator()
        result = validator.validate(bundle)

        self.assertTrue(result.valid)
        self.assertEqual(result.input_type, InputType.CROSS_MODAL)

        planner = TaskPlanner()
        task, _ = planner.plan_task(bundle, "Analyze building footprints combining optical and SAR radar penetration.")
        self.assertEqual(task, TaskType.OPTICAL_SAR_ANALYSIS)

    # ──────────────────────────────────────────────────────────────────────────
    # Test 6: Invalid Input Count
    # ──────────────────────────────────────────────────────────────────────────
    def test_06_invalid_input_count(self) -> None:
        asset1 = InputAsset("a1", self.optical_path, "a1.jpg", "image/jpeg", "JPEG")
        asset2 = InputAsset("a2", self.optical_path, "a2.jpg", "image/jpeg", "JPEG")

        # SINGLE type but given 2 assets
        invalid_single = InputBundle(assets=[asset1, asset2], input_type=InputType.SINGLE)
        res_single = InputValidator().validate(invalid_single)
        self.assertFalse(res_single.valid)
        self.assertTrue(any("requires exactly 1 asset" in err for err in res_single.errors))

        # BI_TEMPORAL type but given 1 asset
        invalid_bitemporal = InputBundle(assets=[asset1], input_type=InputType.BI_TEMPORAL)
        res_bi = InputValidator().validate(invalid_bitemporal)
        self.assertFalse(res_bi.valid)
        self.assertTrue(any("requires exactly 2 assets" in err for err in res_bi.errors))

    # ──────────────────────────────────────────────────────────────────────────
    # Test 7: Unsupported Format
    # ──────────────────────────────────────────────────────────────────────────
    def test_07_unsupported_format(self) -> None:
        bad_asset = InputAsset(
            asset_id="corrupt",
            file_path=self.corrupt_path,
            filename="corrupt.jpg",
            mime_type="application/octet-stream",
            format="UNKNOWN",
        )
        bundle = InputBundle.from_single_asset(bad_asset)
        result = InputValidator().validate(bundle)
        self.assertFalse(result.valid)
        self.assertTrue(len(result.errors) > 0)

    # ──────────────────────────────────────────────────────────────────────────
    # Test 8: Missing / Unavailable Metadata Handling (No Fabrication)
    # ──────────────────────────────────────────────────────────────────────────
    def test_08_missing_metadata(self) -> None:
        asset = InputAsset(
            asset_id="no-meta",
            file_path=self.optical_path,
            filename="optical.jpg",
            mime_type="image/jpeg",
            format="JPEG",
            modality=Modality.UNKNOWN,
            acquisition_timestamp=None,
            crs=None,
            bounds=None,
        )
        bundle = InputBundle.from_single_asset(asset)
        result = InputValidator().validate(bundle)

        # Missing metadata should generate warnings, not hard validation errors
        self.assertTrue(result.valid)
        self.assertTrue(any("bounds" in w for w in result.warnings))
        self.assertTrue(any("timestamp" in w for w in result.warnings))
        self.assertIsNone(asset.bounds)
        self.assertIsNone(asset.acquisition_timestamp)

    # ──────────────────────────────────────────────────────────────────────────
    # Test 9: Specialist Registration
    # ──────────────────────────────────────────────────────────────────────────
    def test_09_specialist_registration(self) -> None:
        registry = SpecialistRegistry()
        specialist = DummySpecialist(name="rs_change_detector_v1")
        registry.register(specialist)

        retrieved = registry.get("rs_change_detector_v1")
        self.assertIsNotNone(retrieved)
        self.assertEqual(retrieved.name, "rs_change_detector_v1")

        caps = registry.list_capabilities()
        self.assertEqual(len(caps), 1)
        self.assertEqual(caps[0]["name"], "rs_change_detector_v1")

    # ──────────────────────────────────────────────────────────────────────────
    # Test 10: Specialist Lookup
    # ──────────────────────────────────────────────────────────────────────────
    def test_10_specialist_lookup(self) -> None:
        registry = SpecialistRegistry()
        s_change = DummySpecialist(
            name="change_model",
            tasks={TaskType.CHANGE_DETECTION},
            modalities={Modality.OPTICAL},
            input_count=(2, 2),
        )
        s_vqa = DummySpecialist(
            name="vqa_model",
            tasks={TaskType.VQA},
            modalities={Modality.OPTICAL, Modality.SAR},
            input_count=(1, 1),
        )
        registry.register(s_change)
        registry.register(s_vqa)

        # Find change specialist
        matches_change = registry.find_specialists(TaskType.CHANGE_DETECTION, input_count=2)
        self.assertEqual(len(matches_change), 1)
        self.assertEqual(matches_change[0].name, "change_model")

        # Find VQA specialist
        matches_vqa = registry.find_specialists(TaskType.VQA, input_count=1)
        self.assertEqual(len(matches_vqa), 1)
        self.assertEqual(matches_vqa[0].name, "vqa_model")

        # Non-existent task
        matches_none = registry.find_specialists(TaskType.GROUNDING)
        self.assertEqual(len(matches_none), 0)

    # ──────────────────────────────────────────────────────────────────────────
    # Test 11: Task Routing (Intent + Configuration)
    # ──────────────────────────────────────────────────────────────────────────
    def test_11_task_routing(self) -> None:
        planner = TaskPlanner()
        asset = InputAsset("a", self.optical_path, "a.jpg", "image/jpeg", "JPEG", Modality.OPTICAL)
        single_bundle = InputBundle.from_single_asset(asset)

        # Single + Captioning
        task1, _ = planner.plan_task(single_bundle, "Describe this satellite scene in detail.")
        self.assertEqual(task1, TaskType.CAPTIONING)

        # Single + Grounding
        task2, _ = planner.plan_task(single_bundle, "Locate the primary runway and give coordinates.")
        self.assertEqual(task2, TaskType.GROUNDING)

        # Single + Land cover
        task3, _ = planner.plan_task(single_bundle, "Classify this area into land cover categories.")
        self.assertEqual(task3, TaskType.LAND_COVER_CLASSIFICATION)

        # Legacy query router backward compatibility check
        legacy_router = QueryRouter()
        legacy_type = legacy_router.route("Describe this scene.")
        self.assertEqual(legacy_type, QueryType.DESCRIPTION)

    # ──────────────────────────────────────────────────────────────────────────
    # Test 12: Agent Execution Trace
    # ──────────────────────────────────────────────────────────────────────────
    async def test_12_agent_execution_trace(self) -> None:
        registry = SpecialistRegistry()
        dummy_specialist = DummySpecialist(
            name="dummy_vqa",
            tasks={TaskType.VQA, TaskType.CAPTIONING},
            modalities={Modality.OPTICAL},
            input_count=(1, 1),
        )
        registry.register(dummy_specialist)

        agent = AgentController(registry=registry)
        asset = InputAsset("a", self.optical_path, "a.jpg", "image/jpeg", "JPEG", Modality.OPTICAL)
        bundle = InputBundle.from_single_asset(asset)

        result = await agent.process_query(bundle, "Describe this image.")
        self.assertIn("execution_trace", result)
        trace = result["execution_trace"]

        self.assertEqual(trace["task"], TaskType.CAPTIONING.value)
        self.assertEqual(trace["input_type"], InputType.SINGLE.value)
        self.assertIn("dummy_vqa", trace["selected_specialists"])
        self.assertTrue(len(trace["selection_reason"]) > 0)
        self.assertIn("steps", trace)
        self.assertGreaterEqual(trace["total_duration_ms"], 0.0)

        # Ensure no hidden chain-of-thought is present
        self.assertNotIn("thought", trace)
        self.assertNotIn("chain_of_thought", trace)

        # Verify steps
        step_tools = [s["tool"] for s in trace["steps"]]
        self.assertIn("InputValidator", step_tools)
        self.assertIn("dummy_vqa", step_tools)

    # ──────────────────────────────────────────────────────────────────────────
    # Test 13: Existing Gemini Single-Image Query Path
    # ──────────────────────────────────────────────────────────────────────────
    async def test_13_existing_gemini_single_image_query_path(self) -> None:
        mock_vision = MockVisionService()
        gemini_spec = GeminiSpecialist(vision_service=mock_vision)  # type: ignore

        registry = SpecialistRegistry()
        registry.register(gemini_spec)

        agent = AgentController(registry=registry)
        asset = InputAsset("gemini-test", self.optical_path, "optical.jpg", "image/jpeg", "JPEG", Modality.OPTICAL)
        bundle = InputBundle.from_single_asset(asset)

        response = await agent.process_query(bundle, "What objects are visible in this scene?")
        self.assertIn("Mocked Gemini answer", response["answer"])
        self.assertEqual(response["query_type"], "vqa")
        self.assertIsNone(response["confidence"])
        self.assertEqual(response["detections"], [])
        self.assertIn("execution_trace", response)
        self.assertEqual(response["execution_trace"]["selected_specialists"], ["gemini_vlm"])
        self.assertEqual(response["execution_trace"]["execution_status"], "completed")


if __name__ == "__main__":
    unittest.main()
