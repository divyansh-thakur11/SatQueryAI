"""
tests/test_query_router_variations.py

Comprehensive unit tests verifying natural-language variations in query routing
and task planning for SatQuery AI.

Verifies:
1. LAND COVER variations:
   - "land cover", "land-cover", "classify land", "classify land cover"
   - "agricultural", "agriculture", "farming", "farmland", "cropland"
   - "forest", "woodland", "residential", "urban", "built-up", "built up"
   - "industrial", "water body", "vegetation"
   - "What type of land is this?"
   - "Is this area mainly agricultural?"
   - "Is there farmland in this scene?"
   - "Classify the land cover"
2. DESCRIPTION / CAPTIONING variations:
   - "describe", "description", "scene description", "caption", "what is shown"
   - "Describe this satellite image"
3. CHANGE variations:
   - "change", "changed", "difference", "before and after", "compare", "temporal"
   - "construction", "development", "destruction"
   - "What changed between these two images?" (Bi-temporal -> CHANGE_VQA)
4. VQA / GENERAL QUESTION variations:
   - "is there", "are there", "what", "where", "how", "does"
   - "What can you see in this image?" -> VQA / General Analysis
"""
from __future__ import annotations

import sys
from pathlib import Path
import pytest

# Ensure backend and root are in sys.path
backend_dir = Path(__file__).resolve().parent.parent / "backend"
if str(backend_dir) not in sys.path:
    sys.path.insert(0, str(backend_dir))
project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from models.assets import InputAsset, InputBundle, InputType, Modality
from models.tasks import TaskType
from services.query_router import QueryRouter, QueryType, TaskPlanner, classify_query


def _make_single_bundle(tmp_path: Path) -> InputBundle:
    """Create a minimal SINGLE optical InputBundle."""
    img = tmp_path / "single_test.png"
    img.write_bytes(b"\x89PNG\r\n\x1a\n")
    asset = InputAsset(
        asset_id="opt_1",
        file_path=img,
        filename="single_test.png",
        mime_type="image/png",
        format="PNG",
        modality=Modality.OPTICAL,
    )
    return InputBundle.from_single_asset(asset)


def _make_bitemporal_bundle(tmp_path: Path) -> InputBundle:
    """Create a minimal BI_TEMPORAL optical InputBundle."""
    t1 = tmp_path / "t1.png"
    t2 = tmp_path / "t2.png"
    t1.write_bytes(b"\x89PNG\r\n\x1a\n")
    t2.write_bytes(b"\x89PNG\r\n\x1a\n")
    a1 = InputAsset(asset_id="t1", file_path=t1, filename="t1.png", mime_type="image/png", format="PNG", modality=Modality.OPTICAL)
    a2 = InputAsset(asset_id="t2", file_path=t2, filename="t2.png", mime_type="image/png", format="PNG", modality=Modality.OPTICAL)
    return InputBundle(assets=[a1, a2], input_type=InputType.BI_TEMPORAL)


# ── Required Core Test Cases ──────────────────────────────────────────────────

class TestRequiredCoreWorkflows:
    """Explicit tests for the exact required test cases."""

    def test_classify_the_land_cover(self, tmp_path):
        bundle = _make_single_bundle(tmp_path)
        planner = TaskPlanner()
        task, rationale = planner.plan_task(bundle, "Classify the land cover")
        assert task == TaskType.LAND_COVER_CLASSIFICATION
        assert classify_query("Classify the land cover") == QueryType.CLASSIFICATION

    def test_what_type_of_land_is_this(self, tmp_path):
        bundle = _make_single_bundle(tmp_path)
        planner = TaskPlanner()
        task, rationale = planner.plan_task(bundle, "What type of land is this?")
        assert task == TaskType.LAND_COVER_CLASSIFICATION
        assert classify_query("What type of land is this?") == QueryType.CLASSIFICATION

    def test_is_this_area_mainly_agricultural(self, tmp_path):
        bundle = _make_single_bundle(tmp_path)
        planner = TaskPlanner()
        task, rationale = planner.plan_task(bundle, "Is this area mainly agricultural?")
        assert task == TaskType.LAND_COVER_CLASSIFICATION
        assert classify_query("Is this area mainly agricultural?") == QueryType.CLASSIFICATION

    def test_is_there_farmland_in_this_scene(self, tmp_path):
        bundle = _make_single_bundle(tmp_path)
        planner = TaskPlanner()
        task, rationale = planner.plan_task(bundle, "Is there farmland in this scene?")
        assert task == TaskType.LAND_COVER_CLASSIFICATION
        assert classify_query("Is there farmland in this scene?") == QueryType.CLASSIFICATION

    def test_describe_this_satellite_image(self, tmp_path):
        bundle = _make_single_bundle(tmp_path)
        planner = TaskPlanner()
        task, rationale = planner.plan_task(bundle, "Describe this satellite image")
        assert task == TaskType.CAPTIONING
        assert classify_query("Describe this satellite image") == QueryType.DESCRIPTION

    def test_what_can_you_see_in_this_image(self, tmp_path):
        """Must route to appropriate VQA/general visual analysis task."""
        bundle = _make_single_bundle(tmp_path)
        planner = TaskPlanner()
        task, rationale = planner.plan_task(bundle, "What can you see in this image?")
        assert task in (TaskType.VQA, TaskType.GENERAL_ANALYSIS)
        assert classify_query("What can you see in this image?") in (QueryType.OBJECT_QUESTION, QueryType.GENERAL_QUESTION)

    def test_what_changed_between_these_two_images(self, tmp_path):
        """Must route to appropriate change task (CHANGE_VQA for conversational change query)."""
        bundle = _make_bitemporal_bundle(tmp_path)
        planner = TaskPlanner()
        task, rationale = planner.plan_task(bundle, "What changed between these two images?")
        assert task in (TaskType.CHANGE_VQA, TaskType.CHANGE_DETECTION)
        assert classify_query("What changed between these two images?") == QueryType.CHANGE_DETECTION


# ── Land Cover Natural Language Variations ────────────────────────────────────

class TestLandCoverVariations:
    """Verify all required land cover natural-language variations."""

    @pytest.mark.parametrize("query", [
        "land cover analysis",
        "Determine the land-cover of this area.",
        "Please classify land in this sector.",
        "Can you classify land cover?",
        "Is this region agricultural?",
        "The primary activity is agriculture.",
        "Is there any farming happening here?",
        "Show me the farmland.",
        "Is this cropland or grassland?",
        "Dense forest is visible.",
        "Check if this is woodland.",
        "This looks like a residential area.",
        "High density urban area.",
        "Noticeable built-up infrastructure.",
        "Noticeable built up zone.",
        "Heavy industrial facilities.",
        "Identify the dominant water body land cover.",
        "Multiple water bodies are present here.",
        "Identify the vegetation density.",
    ])
    def test_land_cover_queries(self, tmp_path, query):
        bundle = _make_single_bundle(tmp_path)
        planner = TaskPlanner()
        task, _ = planner.plan_task(bundle, query)
        assert task == TaskType.LAND_COVER_CLASSIFICATION
        assert classify_query(query) == QueryType.CLASSIFICATION


# ── Description / Captioning Natural Language Variations ──────────────────────

class TestDescriptionVariations:
    """Verify description and captioning variations."""

    @pytest.mark.parametrize("query", [
        "Describe this image in detail.",
        "Provide a detailed description.",
        "Scene description of the harbor.",
        "Caption this satellite snapshot.",
        "What is shown in this satellite photo?",
        "Provide an overview of the region.",
        "Summarize the scene.",
    ])
    def test_description_queries(self, tmp_path, query):
        bundle = _make_single_bundle(tmp_path)
        planner = TaskPlanner()
        task, _ = planner.plan_task(bundle, query)
        assert task == TaskType.CAPTIONING
        assert classify_query(query) == QueryType.DESCRIPTION


# ── Change Detection Natural Language Variations ──────────────────────────────

class TestChangeVariations:
    """Verify change detection and change VQA variations."""

    @pytest.mark.parametrize("query", [
        "What is the difference between these two dates?",
        "Compare the before and after captures.",
        "Analyze the temporal evolution of this area.",
        "Was there new construction between these timestamps?",
        "Observe the urban development over time.",
        "Check for disaster destruction between the images.",
    ])
    def test_bitemporal_change_queries(self, tmp_path, query):
        bundle = _make_bitemporal_bundle(tmp_path)
        planner = TaskPlanner()
        task, _ = planner.plan_task(bundle, query)
        assert task in (TaskType.CHANGE_VQA, TaskType.CHANGE_DETECTION)
        assert classify_query(query) == QueryType.CHANGE_DETECTION


# ── VQA / General Question Variations ─────────────────────────────────────────

class TestVQAQuestionVariations:
    """Verify question words route to VQA for single-image inputs."""

    @pytest.mark.parametrize("query", [
        "Is there an airport terminal?",
        "Are there any cargo ships docked?",
        "What is visible near the pier?",
        "How many storage tanks are present?",
        "Does this site contain a runway?",
    ])
    def test_vqa_queries(self, tmp_path, query):
        bundle = _make_single_bundle(tmp_path)
        planner = TaskPlanner()
        task, _ = planner.plan_task(bundle, query)
        assert task == TaskType.VQA
