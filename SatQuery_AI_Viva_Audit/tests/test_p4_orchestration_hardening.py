"""
tests/test_p4_orchestration_hardening.py — Test suite for Stage 5 / P4 Agentic Orchestration & Trace Hardening.

Covers:
1. test_trace_records_task_planner_step
2. test_trace_records_result_fusion_step
3. test_trace_partial_failure_status
4. test_trace_degraded_status
5. test_change_vqa_specialist_contract
6. test_combined_change_pipeline_routing
7. test_result_fusion_metadata_isolation
8. test_trace_provenance_propagation
9. test_vqa_routing_is_deterministic
10. test_grounding_fallback_is_explicit
11. test_all_specialist_failure_is_failed
12. test_validation_failure_is_failed
13. test_success_plus_degraded_plus_failure_is_partial
14. test_selection_rationale_is_traceable
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple
from unittest.mock import MagicMock, patch

import pytest
from PIL import Image

# Ensure backend directory is on sys.path
root_dir = Path(__file__).resolve().parent.parent
backend_dir = root_dir / "backend"
if str(backend_dir) not in sys.path:
    sys.path.insert(0, str(backend_dir))

from models.assets import InputAsset, InputBundle, InputType, Modality
from models.execution import SpecialistOutput
from models.tasks import TaskType
from services.agent_controller import AgentController
from services.change_vqa_specialist import ChangeVQASpecialist
from services.gemini_specialist import GeminiSpecialist
from services.optical_sar_specialist import OpticalSARSpecialist
from services.result_fusion import ResultFusion
from services.specialist_base import Specialist
from services.specialist_registry import SpecialistRegistry
from services.vision import MockProvider, VisionService


# ── Fixtures & Mock Specialists ───────────────────────────────────────────────

@pytest.fixture
def mock_vision_service() -> VisionService:
    return VisionService(provider=MockProvider())


@pytest.fixture
def sample_optical_asset(tmp_path: Path) -> InputAsset:
    img_path = tmp_path / "sample_opt.jpg"
    img = Image.new("RGB", (64, 64), color="blue")
    img.save(img_path, format="JPEG")
    return InputAsset(
        asset_id="opt_1",
        file_path=img_path,
        filename="sample_opt.jpg",
        mime_type="image/jpeg",
        format="JPEG",
        modality=Modality.OPTICAL,
        width=64,
        height=64,
        bands=3,
    )


@pytest.fixture
def sample_optical_asset_2(tmp_path: Path) -> InputAsset:
    img_path = tmp_path / "sample_opt_2.jpg"
    img = Image.new("RGB", (64, 64), color="green")
    img.save(img_path, format="JPEG")
    return InputAsset(
        asset_id="opt_2",
        file_path=img_path,
        filename="sample_opt_2.jpg",
        mime_type="image/jpeg",
        format="JPEG",
        modality=Modality.OPTICAL,
        width=64,
        height=64,
        bands=3,
    )


@pytest.fixture
def standard_controller(mock_vision_service: VisionService) -> AgentController:
    registry = SpecialistRegistry()
    registry.register(GeminiSpecialist(mock_vision_service))
    registry.register(OpticalSARSpecialist(mock_vision_service))
    return AgentController(registry=registry)


class DummyCustomSpecialist(Specialist):
    def __init__(
        self,
        name: str,
        task: TaskType,
        modalities: Set[Modality],
        input_count: Tuple[int, int] = (1, 1),
        behavior: str = "success",
        provenance: Optional[str] = None,
        custom_metadata: Optional[Dict[str, Any]] = None,
    ):
        super().__init__()
        self._name = name
        self._task = task
        self._modalities = modalities
        self._input_count = input_count
        self.behavior = behavior  # "success", "failed", "degraded", "exception"
        self.provenance = provenance
        self.custom_metadata = custom_metadata or {}

    @property
    def name(self) -> str:
        return self._name

    @property
    def version(self) -> str:
        return "1.0.0"

    @property
    def supported_tasks(self) -> Set[TaskType]:
        return {self._task}

    @property
    def supported_modalities(self) -> Set[Modality]:
        return self._modalities

    @property
    def required_input_count(self) -> Tuple[int, int]:
        return self._input_count

    @property
    def output_type(self) -> str:
        return "text"

    async def execute(
        self,
        bundle: InputBundle,
        query: str,
        task: TaskType,
        context: Optional[Dict[str, Any]] = None,
    ) -> SpecialistOutput:
        if self.behavior == "exception":
            raise RuntimeError(f"Specialist '{self.name}' crashed during execution.")

        meta = dict(self.custom_metadata)
        if self.behavior == "degraded":
            meta["execution_status"] = "degraded"
            status = "degraded"
        elif self.behavior == "failed":
            meta["execution_status"] = "failed"
            meta["error"] = "Internal specialist calculation error"
            status = "failed"
        else:
            meta["execution_status"] = "completed"
            status = "completed"

        return SpecialistOutput(
            answer=f"Answer from {self.name} ({self.behavior})" if status != "failed" else "",
            confidence=None,
            metadata=meta,
            model_info={
                "name": self.name,
                "version": self.version,
                "provenance_status": self.provenance,
                "execution_status": status,
            },
        )


# ── Test 1: TaskPlanner in ExecutionTrace ─────────────────────────────────────

@pytest.mark.asyncio
async def test_trace_records_task_planner_step(standard_controller: AgentController, sample_optical_asset: InputAsset):
    bundle = InputBundle(assets=[sample_optical_asset], input_type=InputType.SINGLE)
    res = await standard_controller.process_query(bundle=bundle, query="Describe this satellite image.")

    trace = res["execution_trace"]
    steps = trace["steps"]

    planner_steps = [s for s in steps if s["tool"] == "TaskPlanner"]
    assert len(planner_steps) == 1, "Expected exactly one TaskPlanner step in trace"

    p_step = planner_steps[0]
    assert p_step["status"] == "completed"
    assert p_step["duration_ms"] is not None
    assert p_step["duration_ms"] >= 0.0
    assert "Planned task:" in p_step["outputs_summary"]
    assert "Rationale:" in p_step["outputs_summary"]
    assert p_step["task"] == "CAPTIONING"


# ── Test 2: ResultFusion in ExecutionTrace ────────────────────────────────────

@pytest.mark.asyncio
async def test_trace_records_result_fusion_step(standard_controller: AgentController, sample_optical_asset: InputAsset):
    bundle = InputBundle(assets=[sample_optical_asset], input_type=InputType.SINGLE)
    res = await standard_controller.process_query(bundle=bundle, query="Describe this satellite image.")

    trace = res["execution_trace"]
    steps = trace["steps"]

    fusion_steps = [s for s in steps if s["tool"] == "ResultFusion"]
    assert len(fusion_steps) == 1, "Expected exactly one ResultFusion step in trace"

    f_step = fusion_steps[0]
    assert f_step["status"] == "completed"
    assert f_step["duration_ms"] is not None
    assert f_step["duration_ms"] >= 0.0
    assert "Fused 1 specialist output(s)" in f_step["outputs_summary"]


# ── Test 3: Partial Failure Status ────────────────────────────────────────────

@pytest.mark.asyncio
async def test_trace_partial_failure_status(sample_optical_asset: InputAsset):
    registry = SpecialistRegistry()
    spec_a = DummyCustomSpecialist("spec_a", TaskType.CAPTIONING, {Modality.OPTICAL}, behavior="success")
    spec_b = DummyCustomSpecialist("spec_b", TaskType.CAPTIONING, {Modality.OPTICAL}, behavior="exception")
    registry.register(spec_a)
    registry.register(spec_b)

    controller = AgentController(registry=registry)

    # Patch planner and registry to return both specialists in multi-specialist mode
    with patch.object(controller.planner, "plan_task", return_value=(TaskType.CAPTIONING, "multi-specialist ensemble")), \
         patch.object(registry, "find_specialists", return_value=[spec_a, spec_b]):
        bundle = InputBundle(assets=[sample_optical_asset], input_type=InputType.SINGLE)
        res = await controller.process_query(bundle=bundle, query="Describe this image.")

    trace = res["execution_trace"]
    assert trace["execution_status"] == "partial", f"Expected 'partial', got {trace['execution_status']}"
    assert "Answer from spec_a" in res["answer"]
    assert any("Specialist 'spec_b' execution failed" in err for err in trace["errors"])

    # Confirm step for spec_b is failed, spec_a is completed
    steps = {s["tool"]: s for s in trace["steps"]}
    assert steps["spec_a"]["status"] == "completed"
    assert steps["spec_b"]["status"] == "failed"


# ── Test 4: Degraded Execution Status ─────────────────────────────────────────

@pytest.mark.asyncio
async def test_trace_degraded_status(sample_optical_asset: InputAsset):
    registry = SpecialistRegistry()
    spec_degraded = DummyCustomSpecialist(
        "spec_degraded",
        TaskType.CAPTIONING,
        {Modality.OPTICAL},
        behavior="degraded",
        provenance="OFFLINE_FALLBACK",
    )
    registry.register(spec_degraded)
    controller = AgentController(registry=registry)

    bundle = InputBundle(assets=[sample_optical_asset], input_type=InputType.SINGLE)
    res = await controller.process_query(bundle=bundle, query="Describe this image.")

    trace = res["execution_trace"]
    assert trace["execution_status"] == "degraded", f"Expected 'degraded', got {trace['execution_status']}"
    assert res["confidence"] is None, "Confidence must remain None for uncalibrated/degraded execution"

    spec_steps = [s for s in trace["steps"] if s["tool"] == "spec_degraded"]
    assert len(spec_steps) == 1
    assert spec_steps[0]["status"] == "degraded"


# ── Test 5: ChangeVQASpecialist Contract ─────────────────────────────────────

@pytest.mark.asyncio
async def test_change_vqa_specialist_contract(sample_optical_asset: InputAsset, sample_optical_asset_2: InputAsset):
    specialist = ChangeVQASpecialist()
    mock_adapter = MagicMock()
    mock_adapter.analyze.return_value = {
        "answer": "Significant urban construction observed on the western sector.",
        "metadata": {
            "model": "LightweightCDVQA_ResNet18",
            "real_dataset_trained": False,
        },
    }
    specialist.adapter = mock_adapter

    bundle = InputBundle(
        assets=[sample_optical_asset, sample_optical_asset_2],
        input_type=InputType.BI_TEMPORAL,
    )

    out = await specialist.execute(bundle=bundle, query="What changed?", task=TaskType.CHANGE_VQA)

    assert isinstance(out, SpecialistOutput)
    assert out.answer == "Significant urban construction observed on the western sector."
    assert out.confidence is None
    assert out.metadata["model"] == "LightweightCDVQA_ResNet18"
    assert out.metadata["execution_status"] == "completed"
    assert out.model_info["name"] == "ChangeVQA"
    assert out.model_info["execution_status"] == "completed"


# ── Test 6: Combined Change Pipeline Routing ─────────────────────────────────

@pytest.mark.asyncio
async def test_combined_change_pipeline_routing(sample_optical_asset: InputAsset, sample_optical_asset_2: InputAsset):
    registry = SpecialistRegistry()

    # Register change detection specialist
    mock_cd = DummyCustomSpecialist(
        "changeformer_v6",
        TaskType.CHANGE_DETECTION,
        {Modality.OPTICAL},
        input_count=(2, 2),
        behavior="success",
    )
    # Register change vqa specialist
    mock_vqa = DummyCustomSpecialist(
        "changevqa",
        TaskType.CHANGE_VQA,
        {Modality.OPTICAL},
        input_count=(2, 2),
        behavior="success",
    )
    registry.register(mock_cd)
    registry.register(mock_vqa)

    controller = AgentController(registry=registry)
    bundle = InputBundle(
        assets=[sample_optical_asset, sample_optical_asset_2],
        input_type=InputType.BI_TEMPORAL,
    )

    # Query matching combined change keywords
    res = await controller.process_query(bundle=bundle, query="What changed and where?")

    trace = res["execution_trace"]
    selected = trace["selected_specialists"]
    assert "changeformer_v6" in selected, "Expected changeformer_v6 in selected specialists"
    assert "changevqa" in selected, "Expected changevqa in selected specialists"
    assert len(selected) == 2

    step_tools = [s["tool"] for s in trace["steps"]]
    assert "changeformer_v6" in step_tools
    assert "changevqa" in step_tools
    assert trace["execution_status"] == "completed"


# ── Test 7: ResultFusion Metadata Isolation ──────────────────────────────────

def test_result_fusion_metadata_isolation():
    fusion = ResultFusion()

    out1 = SpecialistOutput(
        answer="Land cover is Forest.",
        confidence=None,
        metadata={
            "tool": "landcover_spec",
            "resolution": "10m",
            "common_key": "spec1_value",
            "raw_scores": [0.9, 0.1],
        },
        model_info={"name": "landcover_spec", "provenance_status": "AUTHENTIC_DATA_TRAINED"},
    )
    out2 = SpecialistOutput(
        answer="Visual confirmation of tree canopy.",
        confidence=None,
        metadata={
            "tool": "gemini_spec",
            "resolution": "variable",
            "common_key": "spec2_value",
            "reasoning": "dense green vegetation",
        },
        model_info={"name": "gemini_spec", "provenance_status": "GENERALIST_UNVERIFIED"},
    )

    fused = fusion.fuse([out1, out2])

    assert "specialists" in fused.metadata
    specialists_meta = fused.metadata["specialists"]

    # Independent namespaces
    assert "landcover_spec" in specialists_meta
    assert "gemini_spec" in specialists_meta
    assert specialists_meta["landcover_spec"]["metadata"]["common_key"] == "spec1_value"
    assert specialists_meta["gemini_spec"]["metadata"]["common_key"] == "spec2_value"
    assert specialists_meta["landcover_spec"]["provenance_status"] == "AUTHENTIC_DATA_TRAINED"
    assert specialists_meta["gemini_spec"]["provenance_status"] == "GENERALIST_UNVERIFIED"

    # Top-level preservation
    assert "specialist_models" in fused.metadata or "specialists" in fused.metadata


# ── Test 8: Execution Trace Provenance Propagation ───────────────────────────

@pytest.mark.asyncio
async def test_trace_provenance_propagation(sample_optical_asset: InputAsset):
    registry = SpecialistRegistry()
    spec_rs = DummyCustomSpecialist(
        "rs_specialist",
        TaskType.LAND_COVER_CLASSIFICATION,
        {Modality.OPTICAL},
        provenance="AUTHENTIC_DATA_TRAINED",
    )
    spec_vlm = DummyCustomSpecialist(
        "gemini_vlm",
        TaskType.LAND_COVER_CLASSIFICATION,
        {Modality.OPTICAL},
        provenance="GENERALIST_UNVERIFIED",
    )
    registry.register(spec_rs)
    registry.register(spec_vlm)

    controller = AgentController(registry=registry)

    # Patch planner and registry to return both specialists
    with patch.object(controller.planner, "plan_task", return_value=(TaskType.LAND_COVER_CLASSIFICATION, "multi-specialist land cover pipeline")), \
         patch.object(registry, "find_specialists", return_value=[spec_rs, spec_vlm]):
        bundle = InputBundle(assets=[sample_optical_asset], input_type=InputType.SINGLE)
        res = await controller.process_query(bundle=bundle, query="Classify the land cover.")

    trace = res["execution_trace"]
    steps_by_tool = {s["tool"]: s for s in trace["steps"]}

    assert steps_by_tool["rs_specialist"]["provenance"] == "AUTHENTIC_DATA_TRAINED"
    assert steps_by_tool["gemini_vlm"]["provenance"] == "GENERALIST_UNVERIFIED"


# ── Test 9: VQA Routing Is Deterministic ──────────────────────────────────────

@pytest.mark.asyncio
async def test_vqa_routing_is_deterministic(standard_controller: AgentController, sample_optical_asset: InputAsset):
    bundle = InputBundle(assets=[sample_optical_asset], input_type=InputType.SINGLE)
    query = "Is there any water reservoir present?"

    first_run = await standard_controller.process_query(bundle=bundle, query=query)
    for _ in range(3):
        repeat_run = await standard_controller.process_query(bundle=bundle, query=query)
        assert repeat_run["execution_trace"]["selected_specialists"] == first_run["execution_trace"]["selected_specialists"]
        assert repeat_run["execution_trace"]["task"] == first_run["execution_trace"]["task"]
        assert repeat_run["query_type"] == first_run["query_type"]


# ── Test 10: Grounding Fallback Is Explicit ───────────────────────────────────

@pytest.mark.asyncio
async def test_grounding_fallback_is_explicit(standard_controller: AgentController, sample_optical_asset: InputAsset):
    bundle = InputBundle(assets=[sample_optical_asset], input_type=InputType.SINGLE)
    res = await standard_controller.process_query(bundle=bundle, query="Where is the river in this image?")

    trace = res["execution_trace"]
    assert trace["task"] == "GROUNDING"
    assert trace["selected_specialists"] == ["gemini_vlm"]
    assert "No dedicated grounding specialist registered" in trace["selection_reason"]
    assert "falling back to generalist provider" in trace["selection_reason"]
    assert all(s["tool"] != "grounding_model" for s in trace["steps"])


# ── Test 11: All Specialist Failure Is Failed ─────────────────────────────────

@pytest.mark.asyncio
async def test_all_specialist_failure_is_failed(sample_optical_asset: InputAsset):
    registry = SpecialistRegistry()
    spec_fail1 = DummyCustomSpecialist("spec_fail1", TaskType.CAPTIONING, {Modality.OPTICAL}, behavior="exception")
    spec_fail2 = DummyCustomSpecialist("spec_fail2", TaskType.CAPTIONING, {Modality.OPTICAL}, behavior="failed")
    registry.register(spec_fail1)
    registry.register(spec_fail2)

    controller = AgentController(registry=registry)

    with patch.object(controller.planner, "plan_task", return_value=(TaskType.CAPTIONING, "multi-specialist test")), \
         patch.object(registry, "find_specialists", return_value=[spec_fail1, spec_fail2]):
        bundle = InputBundle(assets=[sample_optical_asset], input_type=InputType.SINGLE)
        res = await controller.process_query(bundle=bundle, query="Describe this image.")

    trace = res["execution_trace"]
    assert trace["execution_status"] == "failed"
    assert len(trace["errors"]) > 0


# ── Test 12: Validation Failure Is Failed ─────────────────────────────────────

@pytest.mark.asyncio
async def test_validation_failure_is_failed(standard_controller: AgentController):
    empty_bundle = InputBundle(assets=[], input_type=InputType.SINGLE)
    res = await standard_controller.process_query(bundle=empty_bundle, query="What is in this empty bundle?")

    trace = res["execution_trace"]
    assert trace["execution_status"] == "failed"
    assert trace["selected_specialists"] == []
    validator_steps = [s for s in trace["steps"] if s["tool"] == "InputValidator"]
    assert len(validator_steps) == 1
    assert validator_steps[0]["status"] == "failed"


# ── Test 13: Success + Degraded + Failure Is Partial ──────────────────────────

@pytest.mark.asyncio
async def test_success_plus_degraded_plus_failure_is_partial(sample_optical_asset: InputAsset):
    registry = SpecialistRegistry()
    s_success = DummyCustomSpecialist("s_success", TaskType.CAPTIONING, {Modality.OPTICAL}, behavior="success")
    s_degraded = DummyCustomSpecialist("s_degraded", TaskType.CAPTIONING, {Modality.OPTICAL}, behavior="degraded")
    s_failure = DummyCustomSpecialist("s_failure", TaskType.CAPTIONING, {Modality.OPTICAL}, behavior="exception")
    registry.register(s_success)
    registry.register(s_degraded)
    registry.register(s_failure)

    controller = AgentController(registry=registry)

    with patch.object(controller.planner, "plan_task", return_value=(TaskType.CAPTIONING, "multi-specialist test")), \
         patch.object(registry, "find_specialists", return_value=[s_success, s_degraded, s_failure]):
        bundle = InputBundle(assets=[sample_optical_asset], input_type=InputType.SINGLE)
        res = await controller.process_query(bundle=bundle, query="Describe this image.")

    trace = res["execution_trace"]
    assert trace["execution_status"] == "partial"

    steps_by_tool = {s["tool"]: s for s in trace["steps"]}
    assert steps_by_tool["s_success"]["status"] == "completed"
    assert steps_by_tool["s_degraded"]["status"] == "degraded"
    assert steps_by_tool["s_failure"]["status"] == "failed"


# ── Test 14: Selection Rationale Is Traceable ─────────────────────────────────

@pytest.mark.asyncio
async def test_selection_rationale_is_traceable(standard_controller: AgentController, sample_optical_asset: InputAsset):
    bundle = InputBundle(assets=[sample_optical_asset], input_type=InputType.SINGLE)
    res = await standard_controller.process_query(bundle=bundle, query="What is the dominant landscape feature?")

    trace = res["execution_trace"]
    assert isinstance(trace["selection_reason"], str)
    assert len(trace["selection_reason"]) > 0
    assert "candidates_considered" in trace
    assert isinstance(trace["candidates_considered"], list)
    assert "required_modalities" in trace
    assert "provided_modalities" in trace
    assert "optical" in trace["provided_modalities"]
