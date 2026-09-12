import os
from pathlib import Path
import sys
import unittest

backend_dir = Path(__file__).resolve().parent.parent / "backend"
if str(backend_dir) not in sys.path:
    sys.path.insert(0, str(backend_dir))

from models.assets import InputBundle, InputAsset, Modality, InputType
from models.tasks import TaskType
from services.query_router import TaskPlanner, QueryType
from services.single_image_vqa_adapter import SingleImageVQAAdapter, ModelNotConfiguredError
from services.single_image_vqa_specialist import SingleImageVQASpecialist

class TestSingleImageVQA(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.temp_dir = Path(__file__).parent / "temp_mock"
        self.temp_dir.mkdir(exist_ok=True)
        self.temp_image = self.temp_dir / "test_image.tif"
        self.temp_image.write_bytes(b"dummy")
        
        asset = InputAsset(
            asset_id="img1",
            file_path=self.temp_image,
            filename="test_image.tif",
            mime_type="image/tiff",
            format="TIFF",
            modality=Modality.OPTICAL,
        )
        self.mock_bundle = InputBundle.from_single_asset(asset)

    def tearDown(self):
        if self.temp_image.exists():
            self.temp_image.unlink()
        if self.temp_dir.exists():
            self.temp_dir.rmdir()

    def test_specialist_initialization(self):
        spec = SingleImageVQASpecialist()
        self.assertEqual(spec.name, "SingleImageVQA")
        self.assertEqual(spec.required_input_count, (1, 1))
        self.assertIn(TaskType.VQA, spec.supported_tasks)

    async def test_missing_model_behavior(self):
        # use_mock=False and no env var means MODEL_NOT_CONFIGURED
        spec = SingleImageVQASpecialist(use_mock=False)
        res = await spec.execute(self.mock_bundle, "What is this?", TaskType.VQA)
        self.assertEqual(res.metadata["provenance"]["status"], "MODEL_NOT_CONFIGURED")
        self.assertIn("not configured", res.answer.lower())

    async def test_mock_inference(self):
        spec = SingleImageVQASpecialist(use_mock=True)
        res = await spec.execute(self.mock_bundle, "Is there water here?", TaskType.VQA)
        self.assertEqual(res.metadata["provenance"]["status"], "MOCK_MODEL")
        self.assertEqual(res.answer, "Yes, there is a water body visible.")
        self.assertEqual(res.confidence, 0.95)

    async def test_empty_question(self):
        spec = SingleImageVQASpecialist(use_mock=True)
        with self.assertRaisesRegex(ValueError, "question must be provided"):
            await spec.execute(self.mock_bundle, "   ", TaskType.VQA)

    async def test_multiple_images_rejected(self):
        asset1 = InputAsset(asset_id="1", file_path=self.temp_image, filename="1.tif", mime_type="image/tiff", format="TIFF")
        asset2 = InputAsset(asset_id="2", file_path=self.temp_image, filename="2.tif", mime_type="image/tiff", format="TIFF")
        bundle = InputBundle.from_bitemporal_pair(asset1, asset2)
        
        spec = SingleImageVQASpecialist(use_mock=True)
        with self.assertRaisesRegex(ValueError, "exactly 1 image"):
            await spec.execute(bundle, "What is this?", TaskType.VQA)

    def test_routing_safety_single_image_change(self):
        planner = TaskPlanner()
        # Single image but asking about change
        task_type, reason = planner.plan_task(self.mock_bundle, "what changed?")
        # Should NOT route to CHANGE_VQA
        self.assertEqual(task_type, TaskType.VQA)
        self.assertIn("Single images lack temporal baselines", reason)

    def test_routing_normal_single_vqa(self):
        planner = TaskPlanner()
        task_type, reason = planner.plan_task(self.mock_bundle, "what buildings are visible?")
        self.assertEqual(task_type, TaskType.VQA)

    def test_change_vqa_specialist_supported_tasks_regression(self):
        from services.change_vqa_specialist import ChangeVQASpecialist
        from services.specialist_registry import SpecialistRegistry

        spec = ChangeVQASpecialist()
        # Verify supported_tasks can be accessed without AttributeError
        tasks = spec.supported_tasks
        self.assertIn(TaskType.CHANGE_VQA, tasks)
        self.assertNotIn("GENERAL_QA", [t.value for t in tasks if hasattr(t, "value")])

        # Verify SpecialistRegistry.find_specialists does not crash when registered
        registry = SpecialistRegistry()
        registry.register(spec)
        candidates = registry.find_specialists(task=TaskType.VQA, modalities={Modality.OPTICAL}, input_count=1)
        self.assertIsInstance(candidates, list)
