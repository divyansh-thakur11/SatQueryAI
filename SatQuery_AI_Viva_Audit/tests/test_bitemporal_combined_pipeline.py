"""
test_bitemporal_combined_pipeline.py — Unit tests for the Bi-Temporal combined change pipeline.

Verifies:
1. "What has changed between these two images?" -> routes to combined pipeline containing ChangeDetectionSpecialist.
2. "Describe the changes between T1 and T2." -> routes to combined pipeline containing ChangeDetectionSpecialist.
3. "Did any buildings appear?" -> routes to combined pipeline containing ChangeDetectionSpecialist.
4. "Detect changes and generate a change map." -> routes to pipeline containing ChangeDetectionSpecialist.
5. "What changed? Show me where." -> routes to combined pipeline containing ChangeDetectionSpecialist.
6. Non-change queries:
   - "Describe this satellite image" -> CAPTIONING
   - "Is this area mainly agricultural?" -> LAND_COVER_CLASSIFICATION
7. ResultFusion produces structured sections:
   - MODEL-DETECTED CHANGE:
   - LANGUAGE INTERPRETATION:
   - SPATIAL EVIDENCE:
"""
from __future__ import annotations

import sys
from pathlib import Path
import pytest
from unittest.mock import MagicMock, AsyncMock

ROOT = Path(__file__).resolve().parent.parent
BACKEND = ROOT / "backend"
for p in (str(ROOT), str(BACKEND)):
    if p not in sys.path:
        sys.path.insert(0, p)

from models.assets import InputAsset, InputBundle, InputType, Modality
from models.execution import SpecialistOutput
from models.tasks import TaskType
from services.agent_controller import AgentController
from services.change_detection_specialist import ChangeDetectionSpecialist
from services.change_vqa_specialist import ChangeVQASpecialist
from services.input_validator import InputValidator
from services.query_router import TaskPlanner
from services.result_fusion import ResultFusion
from services.specialist_registry import SpecialistRegistry


def _make_dummy_asset(asset_id: str, path: Path = Path("dummy.png")) -> InputAsset:
    return InputAsset(
        asset_id=asset_id,
        file_path=path,
        filename=path.name,
        mime_type="image/png",
        format="PNG",
        modality=Modality.OPTICAL,
    )


@pytest.fixture
def bitemporal_bundle(tmp_path: Path) -> InputBundle:
    from PIL import Image
    p1 = tmp_path / "t1.png"
    p2 = tmp_path / "t2.png"
    Image.new("RGB", (64, 64), color="blue").save(p1)
    Image.new("RGB", (64, 64), color="green").save(p2)
    a1 = _make_dummy_asset("t1", p1)
    a2 = _make_dummy_asset("t2", p2)
    return InputBundle.from_bitemporal_pair(a1, a2)


@pytest.fixture
def single_bundle(tmp_path: Path) -> InputBundle:
    from PIL import Image
    p = tmp_path / "single.png"
    Image.new("RGB", (64, 64), color="blue").save(p)
    a = _make_dummy_asset("single", p)
    return InputBundle.from_single_asset(a)


def test_bitemporal_task_planning(bitemporal_bundle: InputBundle):
    planner = TaskPlanner()

    # 1. "What has changed between these two images?"
    task1, reason1 = planner.plan_task(bitemporal_bundle, "What has changed between these two images?")
    assert task1 in (TaskType.CHANGE_VQA, TaskType.CHANGE_DETECTION)
    assert "combined" in reason1.lower() or task1 == TaskType.CHANGE_VQA

    # 2. "Describe the changes between T1 and T2."
    task2, reason2 = planner.plan_task(bitemporal_bundle, "Describe the changes between T1 and T2.")
    assert task2 in (TaskType.CHANGE_VQA, TaskType.CHANGE_DETECTION)

    # 3. "Did any buildings appear?"
    task3, reason3 = planner.plan_task(bitemporal_bundle, "Did any buildings appear?")
    assert task3 in (TaskType.CHANGE_VQA, TaskType.CHANGE_DETECTION)

    # 4. "Detect changes and generate a change map."
    task4, _ = planner.plan_task(bitemporal_bundle, "Detect changes and generate a change map.")
    assert task4 == TaskType.CHANGE_DETECTION

    # 5. "What changed? Show me where."
    task5, reason5 = planner.plan_task(bitemporal_bundle, "What changed? Show me where.")
    assert task5 in (TaskType.CHANGE_VQA, TaskType.CHANGE_DETECTION)


def test_single_image_routing_preserved(single_bundle: InputBundle):
    planner = TaskPlanner()

    # "Describe this satellite image" -> CAPTIONING
    task_cap, _ = planner.plan_task(single_bundle, "Describe this satellite image")
    assert task_cap == TaskType.CAPTIONING

    # "Is this area mainly agricultural?" -> LAND_COVER_CLASSIFICATION
    task_lc, _ = planner.plan_task(single_bundle, "Is this area mainly agricultural?")
    assert task_lc == TaskType.LAND_COVER_CLASSIFICATION


@pytest.mark.asyncio
async def test_agent_controller_selects_change_detection_for_all_queries(bitemporal_bundle: InputBundle, monkeypatch):
    registry = SpecialistRegistry()

    mock_cd = MagicMock(spec=ChangeDetectionSpecialist)
    mock_cd.name = "changeformer_v6"
    mock_cd.version = "1.0.0"
    mock_cd.supported_tasks = {TaskType.CHANGE_DETECTION}
    mock_cd.supported_modalities = {Modality.OPTICAL, Modality.UNKNOWN}
    mock_cd.required_input_count = (2, 2)
    mock_cd.output_type = "mask"
    mock_cd.execute = AsyncMock(return_value=SpecialistOutput(
        answer="ChangeFormer detected 15.2% changed area.",
        confidence=None,
        masks=[{"path": "dummy_mask.png", "format": "PNG"}],
        spatial_evidence={"changed_pct": 15.2, "changed_pixels": 9961, "total_pixels": 65536, "model_img_size": 256},
        metadata={"tool": "changeformer_v6"},
        model_info={"name": "ChangeFormerV6", "version": "1.0.0"}
    ))

    mock_vqa = MagicMock(spec=ChangeVQASpecialist)
    mock_vqa.name = "ChangeVQA"
    mock_vqa.version = "1.0.0"
    mock_vqa.supported_tasks = {TaskType.CHANGE_VQA}
    mock_vqa.supported_modalities = {Modality.OPTICAL}
    mock_vqa.required_input_count = (2, 2)
    mock_vqa.output_type = "text"
    mock_vqa.execute = AsyncMock(return_value=SpecialistOutput(
        answer="new building construction",
        confidence=None,
        metadata={"provider": "local"},
        model_info={"name": "ChangeVQA", "provenance_status": "SYNTHETIC_CHECKPOINT"}
    ))

    registry.register(mock_cd)
    registry.register(mock_vqa)

    agent = AgentController(
        validator=InputValidator(),
        planner=TaskPlanner(),
        registry=registry,
        fusion=ResultFusion(),
    )

    test_queries = [
        "What has changed between these two images?",
        "Describe the changes between T1 and T2.",
        "Did any buildings appear?",
        "Detect changes and generate a change map.",
        "What changed? Show me where.",
    ]

    for q in test_queries:
        res = await agent.process_query(bundle=bitemporal_bundle, query=q)
        trace = res["execution_trace"]
        selected = trace["selected_specialists"]
        assert "changeformer_v6" in selected, f"Query '{q}' failed to select changeformer_v6! Got: {selected}"
        assert trace["execution_status"] == "completed"


def test_result_fusion_structured_change_sections():
    fusion = ResultFusion()

    cd_out = SpecialistOutput(
        answer="ChangeFormerV6 detected changes in approximately 23.52% of the analyzed image area.",
        confidence=None,
        masks=[{"path": "mask.png", "format": "PNG"}],
        spatial_evidence={
            "changed_pct": 23.52,
            "changed_pixels": 15412,
            "total_pixels": 65536,
            "model_img_size": 256,
            "geospatial_area_note": "Area in m2 is not computed without GSD."
        },
        metadata={"tool": "changeformer_v6"},
        model_info={"name": "ChangeFormerV6", "provenance_status": "AUTHENTIC_DATA_TRAINED"}
    )

    vqa_out = SpecialistOutput(
        answer="residential transition",
        confidence=None,
        metadata={"provider": "local"},
        model_info={"name": "ChangeVQA", "provenance_status": "SYNTHETIC_CHECKPOINT"}
    )

    fused = fusion.fuse([cd_out, vqa_out])

    assert "FINAL INTERPRETATION:" in fused.answer
    assert "SPECIALIST AGREEMENT:" in fused.answer
    assert "MODEL-DETECTED CHANGE:" in fused.answer
    assert "LANGUAGE INTERPRETATION:" in fused.answer
    assert "SPATIAL EVIDENCE:" in fused.answer
    assert "23.52%" in fused.answer
    assert "15,412 of 65,536 pixels" in fused.answer
    assert len(fused.masks) == 1
    assert fused.spatial_evidence["changed_pct"] == 23.52


# ── Tests for Explicit Disagreement Resolution & Model Provenance ─────────────

def test_result_fusion_case1_conflict_spatial_change_vqa_no_change():
    """Case 1: ChangeFormer = change (23.52%), ChangeVQA = 'no change' (Contradiction)."""
    fusion = ResultFusion()

    cd_out = SpecialistOutput(
        answer="ChangeFormerV6 detected changes in approximately 23.52% of the analyzed image area.",
        confidence=None,
        masks=[{"path": "data/outputs/mask.png", "format": "PNG"}],
        spatial_evidence={
            "task": "CHANGE_DETECTION",
            "changed_pct": 23.52,
            "changed_pixels": 15412,
            "total_pixels": 65536,
            "model_img_size": 256,
            "provenance_status": "AUTHENTIC_DATA_TRAINED",
            "geospatial_area_note": "Area in m2 is not computed without GSD."
        },
        metadata={"tool": "changeformer_v6", "execution_status": "completed"},
        model_info={"name": "ChangeFormerV6", "provenance_status": "AUTHENTIC_DATA_TRAINED"}
    )

    vqa_out = SpecialistOutput(
        answer="no change",
        confidence=None,
        metadata={"tool": "ChangeVQA", "execution_status": "completed"},
        model_info={"name": "ChangeVQA", "provenance_status": "SYNTHETIC_CHECKPOINT"}
    )

    fused = fusion.fuse([cd_out, vqa_out])

    # 1. Contradiction explicitly detected
    agr = fused.metadata.get("specialist_agreement")
    assert agr is not None
    assert agr["conflict_detected"] is True
    assert agr["status"] == "CONFLICT_DETECTED"
    assert agr["status_label"] == "CHANGE DETECTED — SPECIALIST CONFLICT"
    assert agr["spatial_detected_change"] is True
    assert agr["semantic_detected_change"] is False
    assert fused.spatial_evidence["specialist_conflict"] is True

    # 2. Authentic spatial detection receives evidentiary priority
    assert agr["resolution_policy"] == "PROVENANCE_AND_EVIDENCE_HIERARCHY"
    assert agr["spatial_model"]["provenance_status"] == "AUTHENTIC_DATA_TRAINED"
    assert agr["semantic_model"]["provenance_status"] == "SYNTHETIC_CHECKPOINT"

    # 3. Transparent scientific wording: never claim "ChangeVQA is wrong"
    assert "ChangeVQA is wrong" not in fused.answer
    assert "conflicts with the spatial detector" in fused.answer
    assert "lower-confidence and less reliable" in fused.answer

    # 4. Structured sections preserved
    assert "FINAL INTERPRETATION:" in fused.answer
    assert "SPECIALIST AGREEMENT:" in fused.answer
    assert "⚠️ Conflict detected" in fused.answer
    assert "MODEL-DETECTED CHANGE:" in fused.answer
    assert "LANGUAGE INTERPRETATION:" in fused.answer
    assert "SPATIAL EVIDENCE:" in fused.answer
    assert "23.52%" in fused.answer
    assert len(fused.masks) == 1


def test_result_fusion_case2_both_agree_on_change():
    """Case 2: Both ChangeFormer and ChangeVQA agree on change."""
    fusion = ResultFusion()

    cd_out = SpecialistOutput(
        answer="ChangeFormerV6 detected changes in approximately 12.40% of the image area.",
        confidence=None,
        masks=[{"path": "mask.png", "format": "PNG"}],
        spatial_evidence={
            "task": "CHANGE_DETECTION",
            "changed_pct": 12.40,
            "changed_pixels": 8126,
            "total_pixels": 65536,
            "model_img_size": 256,
        },
        metadata={"tool": "changeformer_v6"},
        model_info={"name": "ChangeFormerV6", "provenance_status": "AUTHENTIC_DATA_TRAINED"}
    )

    vqa_out = SpecialistOutput(
        answer="new building construction",
        confidence=None,
        metadata={"tool": "ChangeVQA"},
        model_info={"name": "ChangeVQA", "provenance_status": "SYNTHETIC_CHECKPOINT"}
    )

    fused = fusion.fuse([cd_out, vqa_out])

    agr = fused.metadata["specialist_agreement"]
    assert agr["conflict_detected"] is False
    assert agr["status"] == "AGREEMENT"
    assert agr["status_label"] == "CHANGE DETECTED — SPECIALISTS AGREE"
    assert agr["spatial_detected_change"] is True
    assert agr["semantic_detected_change"] is True

    assert "✓ Concordant" in fused.answer
    assert "Change was concordantly confirmed" in fused.answer
    assert "new building construction" in fused.answer


def test_result_fusion_case3_both_agree_on_no_change():
    """Case 3: Both ChangeFormer and ChangeVQA agree on no change."""
    fusion = ResultFusion()

    cd_out = SpecialistOutput(
        answer="ChangeFormerV6 detected 0.00% changed area.",
        confidence=None,
        masks=[],
        spatial_evidence={
            "task": "CHANGE_DETECTION",
            "changed_pct": 0.0,
            "changed_pixels": 0,
            "total_pixels": 65536,
            "model_img_size": 256,
        },
        metadata={"tool": "changeformer_v6"},
        model_info={"name": "ChangeFormerV6", "provenance_status": "AUTHENTIC_DATA_TRAINED"}
    )

    vqa_out = SpecialistOutput(
        answer="no change",
        confidence=None,
        metadata={"tool": "ChangeVQA"},
        model_info={"name": "ChangeVQA", "provenance_status": "SYNTHETIC_CHECKPOINT"}
    )

    fused = fusion.fuse([cd_out, vqa_out])

    agr = fused.metadata["specialist_agreement"]
    assert agr["conflict_detected"] is False
    assert agr["status"] == "AGREEMENT"
    assert agr["status_label"] == "NO CHANGE DETECTED — SPECIALISTS AGREE"
    assert agr["spatial_detected_change"] is False
    assert agr["semantic_detected_change"] is False

    assert "✓ Concordant" in fused.answer
    assert "No significant change was detected" in fused.answer


def test_result_fusion_case4_changeformer_unavailable():
    """Case 4: ChangeFormer unavailable, ChangeVQA produces answer."""
    fusion = ResultFusion()

    cd_out_failed = SpecialistOutput(
        answer="Change detection could not be completed. Model runtime unavailable.",
        confidence=None,
        metadata={"error_code": "RUNTIME_UNAVAILABLE", "execution_status": "failed"},
        model_info={"name": "ChangeFormerV6", "status": "unavailable"}
    )

    vqa_out = SpecialistOutput(
        answer="residential transition",
        confidence=None,
        metadata={"tool": "ChangeVQA", "execution_status": "completed"},
        model_info={"name": "ChangeVQA", "provenance_status": "SYNTHETIC_CHECKPOINT"}
    )

    fused = fusion.fuse([cd_out_failed, vqa_out])

    agr = fused.metadata["specialist_agreement"]
    assert agr["conflict_detected"] is False
    assert agr["status"] == "SINGLE_SPECIALIST"
    assert agr["status_label"] == "SEMANTIC INTERPRETATION ONLY — SPATIAL SPECIALIST UNAVAILABLE"
    assert agr["spatial_model"]["available"] is False
    assert agr["semantic_model"]["available"] is True

    assert "Spatial change detection (ChangeFormer) was unavailable" in fused.answer
    assert "residential transition" in fused.answer


def test_result_fusion_case5_changevqa_unavailable():
    """Case 5: ChangeFormer available, ChangeVQA unavailable."""
    fusion = ResultFusion()

    cd_out = SpecialistOutput(
        answer="ChangeFormerV6 detected changes in approximately 18.50% of the image area.",
        confidence=None,
        masks=[{"path": "mask.png", "format": "PNG"}],
        spatial_evidence={
            "task": "CHANGE_DETECTION",
            "changed_pct": 18.50,
            "changed_pixels": 12124,
            "total_pixels": 65536,
            "model_img_size": 256,
        },
        metadata={"tool": "changeformer_v6", "execution_status": "completed"},
        model_info={"name": "ChangeFormerV6", "provenance_status": "AUTHENTIC_DATA_TRAINED"}
    )

    vqa_out_failed = SpecialistOutput(
        answer="Change VQA analysis unavailable: Checkpoint missing.",
        confidence=None,
        metadata={"error": "Checkpoint missing", "execution_status": "failed"},
        model_info={"name": "ChangeVQA", "status": "failed"}
    )

    fused = fusion.fuse([cd_out, vqa_out_failed])

    agr = fused.metadata["specialist_agreement"]
    assert agr["conflict_detected"] is False
    assert agr["status"] == "SINGLE_SPECIALIST"
    assert agr["status_label"] == "CHANGE DETECTED — SPATIAL SPECIALIST ONLY"
    assert agr["spatial_model"]["available"] is True
    assert agr["semantic_model"]["available"] is False

    assert "Spatial change analysis was completed by ChangeFormer" in fused.answer
    assert "Auxiliary ChangeVQA analysis was unavailable" in fused.answer
    assert "18.50%" in fused.answer


def test_result_fusion_case6_both_unavailable():
    """Case 6: Both specialists unavailable."""
    fusion = ResultFusion()

    cd_out_failed = SpecialistOutput(
        answer="Change detection could not be completed.",
        confidence=None,
        metadata={"error_code": "RUNTIME_ERROR", "execution_status": "failed"},
        model_info={"name": "ChangeFormerV6", "status": "failed"}
    )

    vqa_out_failed = SpecialistOutput(
        answer="Change VQA analysis unavailable.",
        confidence=None,
        metadata={"error": "Failed", "execution_status": "failed"},
        model_info={"name": "ChangeVQA", "status": "failed"}
    )

    fused = fusion.fuse([cd_out_failed, vqa_out_failed])

    agr = fused.metadata["specialist_agreement"]
    assert agr["conflict_detected"] is False
    assert agr["status"] == "UNAVAILABLE"
    assert agr["status_label"] == "SPECIALISTS UNAVAILABLE"
    assert agr["spatial_model"]["available"] is False
    assert agr["semantic_model"]["available"] is False

    assert "Bi-temporal change analysis could not be completed" in fused.answer
    assert "⚠️ Unavailable" in fused.answer

    # Also verify empty bitemporal call
    fused_empty = fusion.fuse([], is_bitemporal=True)
    assert fused_empty.metadata["specialist_agreement"]["status"] == "UNAVAILABLE"

