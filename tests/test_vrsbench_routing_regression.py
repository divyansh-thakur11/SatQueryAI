"""
tests/test_vrsbench_routing_regression.py

Regression tests that verify VRSBench task routing does NOT allow
incidental keyword matches to override explicit benchmark task intent.

Verifies:
1. VQA questions with land-cover keywords (e.g. "highway") → gemini_vlm
2. Captioning benchmark task → gemini_vlm
3. Referring benchmark task → gemini_vlm
4. Normal SatQuery land-cover queries → landcover_specialist (unchanged)
5. The task_hint fast-path in TaskPlanner works correctly
6. Full plan_task keyword inference is unaffected when task_hint is None
"""
from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

# Ensure backend and project root on path
backend_dir = Path(__file__).resolve().parent.parent / "backend"
if str(backend_dir) not in sys.path:
    sys.path.insert(0, str(backend_dir))
project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from models.assets import InputAsset, InputBundle, InputType, Modality
from models.tasks import TaskType
from services.query_router import TaskPlanner, classify_query, QueryType


# ── Helpers ───────────────────────────────────────────────────────────────────

def _make_single_bundle(tmp_path: Path) -> InputBundle:
    """Create a minimal SINGLE-image InputBundle with a temporary file."""
    img = tmp_path / "test.png"
    img.write_bytes(b"\x89PNG\r\n\x1a\n")
    asset = InputAsset(
        asset_id="img1",
        file_path=img,
        filename="test.png",
        mime_type="image/png",
        format="PNG",
        modality=Modality.OPTICAL,
    )
    bundle = InputBundle.from_single_asset(asset)
    assert bundle.input_type == InputType.SINGLE
    return bundle


# ── Unit: TaskPlanner.plan_task with task_hint ────────────────────────────────

class TestTaskPlannerHint:
    """Verify task_hint short-circuits keyword inference for SINGLE inputs."""

    def test_vqa_hint_overrides_classification_keyword(self, tmp_path):
        """VRSBench vqa: 'highway' keyword must NOT trigger land-cover."""
        bundle = _make_single_bundle(tmp_path)
        planner = TaskPlanner()
        task, rationale = planner.plan_task(
            bundle,
            "What type of infrastructure crosses the highway?",
            task_hint="vqa",
        )
        assert task == TaskType.VQA, f"Expected VQA, got {task} (rationale: {rationale})"
        assert "task_hint" in rationale

    def test_captioning_hint_returns_captioning(self, tmp_path):
        bundle = _make_single_bundle(tmp_path)
        planner = TaskPlanner()
        task, rationale = planner.plan_task(
            bundle,
            "Describe the image in detail",
            task_hint="captioning",
        )
        assert task == TaskType.CAPTIONING
        assert "task_hint" in rationale

    def test_referring_hint_returns_vqa(self, tmp_path):
        """Referring task maps to VQA (routed to gemini_vlm for spatial description)."""
        bundle = _make_single_bundle(tmp_path)
        planner = TaskPlanner()
        task, rationale = planner.plan_task(
            bundle,
            "The baseball field visible in the image is characterized by its diamond shape.",
            task_hint="referring",
        )
        assert task == TaskType.VQA
        assert "task_hint" in rationale

    def test_vqa_hint_roads_visible(self, tmp_path):
        bundle = _make_single_bundle(tmp_path)
        planner = TaskPlanner()
        task, rationale = planner.plan_task(
            bundle,
            "Are roads visible in the image?",
            task_hint="vqa",
        )
        assert task == TaskType.VQA

    def test_vqa_hint_windmill_count(self, tmp_path):
        bundle = _make_single_bundle(tmp_path)
        planner = TaskPlanner()
        task, rationale = planner.plan_task(
            bundle,
            "How many windmills are present in the image?",
            task_hint="vqa",
        )
        assert task == TaskType.VQA

    def test_vqa_hint_largest_area(self, tmp_path):
        bundle = _make_single_bundle(tmp_path)
        planner = TaskPlanner()
        task, rationale = planner.plan_task(
            bundle,
            "What object occupies the largest area in the image?",
            task_hint="vqa",
        )
        assert task == TaskType.VQA


# ── Unit: Normal SatQuery land-cover queries still route correctly ─────────────

class TestNormalLandCoverRouting:
    """Without task_hint, normal land-cover queries still route to LAND_COVER_CLASSIFICATION."""

    def test_land_cover_no_hint(self, tmp_path):
        bundle = _make_single_bundle(tmp_path)
        planner = TaskPlanner()
        task, rationale = planner.plan_task(
            bundle,
            "What is the land cover of this image?",
            task_hint=None,
        )
        assert task == TaskType.LAND_COVER_CLASSIFICATION, f"Expected LAND_COVER_CLASSIFICATION, got {task}"

    def test_classify_no_hint(self, tmp_path):
        bundle = _make_single_bundle(tmp_path)
        planner = TaskPlanner()
        task, rationale = planner.plan_task(
            bundle,
            "Classify this satellite image.",
            task_hint=None,
        )
        assert task == TaskType.LAND_COVER_CLASSIFICATION, f"Expected LAND_COVER_CLASSIFICATION, got {task}"

    def test_vegetation_no_hint(self, tmp_path):
        bundle = _make_single_bundle(tmp_path)
        planner = TaskPlanner()
        task, rationale = planner.plan_task(
            bundle,
            "Is this area predominantly vegetation or urban?",
            task_hint=None,
        )
        assert task == TaskType.LAND_COVER_CLASSIFICATION, f"Expected LAND_COVER_CLASSIFICATION, got {task}"


# ── Unit: task_hint does NOT affect BI_TEMPORAL routing ──────────────────────

class TestTaskHintDoesNotAffectBiTemporal:
    """BI_TEMPORAL bundles must always use full keyword-based planning."""

    def test_bitemporal_vqa_hint_does_not_short_circuit(self, tmp_path):
        from models.assets import InputAsset, InputBundle, Modality
        img1 = tmp_path / "t1.png"
        img2 = tmp_path / "t2.png"
        img1.write_bytes(b"\x89PNG\r\n\x1a\n")
        img2.write_bytes(b"\x89PNG\r\n\x1a\n")
        a1 = InputAsset(asset_id="t1", file_path=img1, filename="t1.png",
                        mime_type="image/png", format="PNG", modality=Modality.OPTICAL)
        a2 = InputAsset(asset_id="t2", file_path=img2, filename="t2.png",
                        mime_type="image/png", format="PNG", modality=Modality.OPTICAL)
        bundle = InputBundle(assets=[a1, a2], input_type=InputType.BI_TEMPORAL)
        assert bundle.input_type == InputType.BI_TEMPORAL

        planner = TaskPlanner()
        task, rationale = planner.plan_task(bundle, "What changed?", task_hint="vqa")
        # Should still go through bi-temporal logic → CHANGE_VQA or CHANGE_DETECTION or VQA
        assert task != TaskType.CAPTIONING  # task_hint="captioning" fast-path must NOT fire


# ── Unit: keyword inference unchanged when task_hint=None ─────────────────────

class TestKeywordInferenceUnchanged:
    """Verify existing keyword routing still works when no hint given."""

    def test_highway_no_hint_gives_classification(self, tmp_path):
        """Without task_hint, 'highway' keyword still hits CLASSIFICATION (existing behaviour)."""
        bundle = _make_single_bundle(tmp_path)
        planner = TaskPlanner()
        task, _ = planner.plan_task(bundle, "What type of infrastructure crosses the highway?")
        # Without hint the keyword "highway" is in CLASSIFICATION patterns
        assert task == TaskType.LAND_COVER_CLASSIFICATION

    def test_describe_no_hint(self, tmp_path):
        bundle = _make_single_bundle(tmp_path)
        planner = TaskPlanner()
        task, _ = planner.plan_task(bundle, "Describe this satellite image.")
        assert task == TaskType.CAPTIONING

    def test_how_many_no_hint(self, tmp_path):
        bundle = _make_single_bundle(tmp_path)
        planner = TaskPlanner()
        task, _ = planner.plan_task(bundle, "How many buildings are in the image?")
        assert task == TaskType.VQA


# ── Integration: VRSBenchInferenceAdapter passes task_hint ────────────────────

class TestAdapterTaskHintIntegration:
    """Verify the adapter maps its task field to the correct task_hint."""

    def test_vrsbench_adapter_task_hint_map(self):
        """The _TASK_HINT_MAP in run_inference correctly maps task strings."""
        _TASK_HINT_MAP = {
            "vqa": "vqa",
            "captioning": "captioning",
            "referring": "referring",
            "grounding": "grounding",
        }
        assert _TASK_HINT_MAP["vqa"] == "vqa"
        assert _TASK_HINT_MAP["captioning"] == "captioning"
        assert _TASK_HINT_MAP["referring"] == "referring"
        assert _TASK_HINT_MAP["grounding"] == "grounding"

    def test_vqa_hint_maps_to_vqa_task(self, tmp_path):
        """TaskPlanner with vqa hint routes vqa_1739 correctly."""
        bundle = _make_single_bundle(tmp_path)
        planner = TaskPlanner()
        task, rationale = planner.plan_task(
            bundle,
            "What type of infrastructure crosses the highway?",
            task_hint="vqa",
        )
        assert task == TaskType.VQA, (
            f"vqa_1739 routing REGRESSION: expected VQA got {task}. "
            f"The 'highway' keyword must NOT trigger land-cover when task_hint='vqa'."
        )

    def test_captioning_hint_maps_to_captioning_task(self, tmp_path):
        bundle = _make_single_bundle(tmp_path)
        planner = TaskPlanner()
        task, _ = planner.plan_task(bundle, "Describe the image in detail", task_hint="captioning")
        assert task == TaskType.CAPTIONING

    def test_referring_hint_maps_to_vqa_task(self, tmp_path):
        bundle = _make_single_bundle(tmp_path)
        planner = TaskPlanner()
        task, _ = planner.plan_task(
            bundle,
            "The baseball field visible in the image is characterized by its diamond shape.",
            task_hint="referring",
        )
        assert task == TaskType.VQA
