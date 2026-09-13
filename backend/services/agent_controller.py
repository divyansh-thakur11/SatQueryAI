"""
agent_controller.py — Deterministic, auditable orchestration controller for SatQuery AI.

Orchestrates:
1. Input validation (InputValidator)
2. Task planning based on bundle configuration + query intent (TaskPlanner)
3. Deterministic specialist selection with concise selection_reason (SpecialistRegistry)
4. Specialist execution and timing
5. Result fusion (ResultFusion)
6. Auditable execution trace generation without internal chain-of-thought
"""
from __future__ import annotations

import logging
import os
import time
from typing import Any, Dict, List, Optional, Set

from models.assets import InputBundle, InputType, Modality
from models.execution import ExecutionStep, ExecutionTrace, SpecialistOutput
from models.tasks import TaskType
from services.input_validator import InputValidator, ValidationResult
from services.query_router import TaskPlanner
from services.result_fusion import FusedResult, ResultFusion
from services.specialist_base import Specialist
from services.specialist_registry import SpecialistRegistry

logger = logging.getLogger(__name__)


def _compute_execution_status(
    selected_count: int,
    specialist_outputs: List[SpecialistOutput],
    steps: List[ExecutionStep],
    errors: List[str],
) -> str:
    """
    Deterministically compute execution status:
    - "failed": 0 usable outputs produced out of selected specialists, or validation failed.
    - "partial": At least one specialist succeeded and at least one failed (or errors captured).
    - "degraded": At least one specialist executed in degraded mode, and no failures.
    - "completed": All selected specialists succeeded without degradation or errors.
    """
    specialist_steps = [
        s for s in steps
        if s.tool not in ("InputValidator", "TaskPlanner", "ResultFusion")
    ]
    failed_specialists = [
        s for s in specialist_steps
        if s.status == "failed"
    ]
    successful_specialists = [
        s for s in specialist_steps
        if s.status in ("completed", "degraded")
    ]

    if not successful_specialists:
        return "failed"

    has_failures = len(failed_specialists) > 0 or len(errors) > 0 or len(specialist_outputs) < selected_count

    has_degraded = any(
        s.status == "degraded" for s in specialist_steps
    ) or any(
        out.metadata.get("execution_status") == "degraded" or
        out.model_info.get("execution_status") == "degraded" or
        (out.spatial_evidence and out.spatial_evidence.get("execution_status") == "degraded")
        for out in specialist_outputs
    )

    if has_failures:
        return "partial"
    elif has_degraded:
        return "degraded"
    else:
        return "completed"


class AgentController:
    """Predictable, deterministic orchestration engine."""

    def __init__(
        self,
        registry: SpecialistRegistry,
        validator: Optional[InputValidator] = None,
        planner: Optional[TaskPlanner] = None,
        fusion: Optional[ResultFusion] = None,
    ) -> None:
        self.registry = registry
        self.validator = validator or InputValidator()
        self.planner = planner or TaskPlanner()
        self.fusion = fusion or ResultFusion()

    async def process_query(
        self,
        bundle: InputBundle,
        query: str,
        task_hint: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Execute the end-to-end multi-stage pipeline on the InputBundle and query.

        Args:
            bundle: The validated input asset bundle.
            query: Natural-language query string.
            task_hint: Optional explicit task type string (e.g. "vqa", "captioning",
                "referring", "land_cover_classification"). When provided, bypasses
                keyword-based intent inference in TaskPlanner for SINGLE-image inputs.
                Benchmark adapters should pass this to prevent incidental keyword
                matches from overriding the known benchmark task intent.

        Returns a dictionary compatible with QueryResponse containing answer,
        metadata, detections, confidence, and execution_trace.
        """
        start_time = time.perf_counter()
        steps: List[ExecutionStep] = []
        warnings: List[str] = []
        errors: List[str] = []

        # ── 1. Input Validation ─────────────────────────────────────────────
        step_start = time.perf_counter()
        val_result: ValidationResult = self.validator.validate(bundle)
        step_duration = (time.perf_counter() - step_start) * 1000.0

        warnings.extend(val_result.warnings)
        if not val_result.valid:
            errors.extend(val_result.errors)
            steps.append(
                ExecutionStep(
                    tool="InputValidator",
                    task="VALIDATION",
                    status="failed",
                    duration_ms=step_duration,
                    outputs_summary="Validation failed with errors.",
                    warnings=val_result.warnings,
                    errors=val_result.errors,
                )
            )
            total_duration = (time.perf_counter() - start_time) * 1000.0
            trace = ExecutionTrace(
                task=TaskType.GENERAL_ANALYSIS,
                input_type=bundle.input_type,
                selected_specialists=[],
                selection_reason="Execution halted during input validation.",
                steps=steps,
                execution_status="failed",
                total_duration_ms=total_duration,
                warnings=warnings,
                errors=errors,
                candidates_considered=[],
                required_modalities=[],
                provided_modalities=[a.modality.value for a in bundle.assets] if bundle.assets else [],
            )
            return {
                "answer": f"Input validation error: {'; '.join(val_result.errors)}",
                "query_type": "error",
                "confidence": None,
                "detections": [],
                "metadata": {"execution_trace": trace.to_dict()},
                "execution_trace": trace.to_dict(),
            }

        steps.append(
            ExecutionStep(
                tool="InputValidator",
                task="VALIDATION",
                status="completed",
                duration_ms=step_duration,
                outputs_summary=f"Input validated as {bundle.input_type.value}.",
                warnings=val_result.warnings,
                errors=[],
            )
        )

        # ── 2. Task Planning ────────────────────────────────────────────────
        plan_start = time.perf_counter()
        try:
            task, plan_rationale = self.planner.plan_task(bundle, query, task_hint=task_hint)
            plan_duration = (time.perf_counter() - plan_start) * 1000.0
            logger.info("Planned task: %s (%s)", task.value, plan_rationale)
            steps.append(
                ExecutionStep(
                    tool="TaskPlanner",
                    task=task.value,
                    status="completed",
                    duration_ms=plan_duration,
                    outputs_summary=f"Planned task: {task.value}. Rationale: {plan_rationale}. Input: {bundle.input_type.value} ({len(bundle.assets)} asset(s)).",
                    warnings=[],
                    errors=[],
                )
            )
        except Exception as plan_exc:
            plan_duration = (time.perf_counter() - plan_start) * 1000.0
            logger.exception("Task planning failed: %s", plan_exc)
            steps.append(
                ExecutionStep(
                    tool="TaskPlanner",
                    task="UNKNOWN",
                    status="failed",
                    duration_ms=plan_duration,
                    outputs_summary=f"Task planning failed: {plan_exc}",
                    warnings=[],
                    errors=[str(plan_exc)],
                )
            )
            errors.append(f"Task planning failed: {plan_exc}")
            total_duration = (time.perf_counter() - start_time) * 1000.0
            trace = ExecutionTrace(
                task=TaskType.GENERAL_ANALYSIS,
                input_type=bundle.input_type,
                selected_specialists=[],
                selection_reason="Execution halted due to task planning failure.",
                steps=steps,
                execution_status="failed",
                total_duration_ms=total_duration,
                warnings=warnings,
                errors=errors,
                candidates_considered=[],
                required_modalities=[],
                provided_modalities=[a.modality.value for a in bundle.assets] if bundle.assets else [],
            )
            return {
                "answer": f"Task planning error: {plan_exc}",
                "query_type": "error",
                "confidence": None,
                "detections": [],
                "metadata": {"execution_trace": trace.to_dict()},
                "execution_trace": trace.to_dict(),
            }

        # ── 3. Specialist Selection ─────────────────────────────────────────
        modalities: Set[Modality] = {a.modality for a in bundle.assets}
        provided_modalities: List[str] = [m.value for m in modalities]
        required_modalities: List[str] = [m.value for m in modalities]
        candidates_considered: List[str] = []
        selected_specialists: List[Specialist] = []
        selection_reason: str = ""

        # Multi-specialist combined change pipeline:
        if "combined" in plan_rationale.lower() or (bundle.input_type == InputType.BI_TEMPORAL and task == TaskType.CHANGE_VQA):
            candidates_considered = ["changeformer_v6", "changevqa"]
            required_modalities = ["optical"]
            cd_spec = self.registry.get("changeformer_v6") or self.registry.get("changedetectionspecialist")
            vqa_spec = self.registry.get("changevqa") or self.registry.get("changevqaspecialist")
            if cd_spec and vqa_spec:
                selected_specialists = [cd_spec, vqa_spec]
                selection_reason = (
                    "Selected multi-specialist pipeline (ChangeDetectionSpecialist + ChangeVQASpecialist) "
                    "for combined spatial change mapping and semantic Change VQA."
                )
            elif cd_spec:
                selected_specialists = [cd_spec]
                selection_reason = (
                    "Selected ChangeDetectionSpecialist for spatial change mapping on bi-temporal pair."
                )
            elif vqa_spec:
                selected_specialists = [vqa_spec]
                selection_reason = (
                    "Selected ChangeVQASpecialist for conversational change analysis on bi-temporal pair."
                )

        # Multi-specialist Land Cover Classification Pipeline:
        if not selected_specialists and task == TaskType.LAND_COVER_CLASSIFICATION:
            candidates_considered = ["landcover_specialist", "gemini_vlm"]
            required_modalities = ["optical"]
            lc_spec = self.registry.get("landcover_specialist")
            if lc_spec and (not modalities or modalities.issubset(lc_spec.supported_modalities) or Modality.UNKNOWN in lc_spec.supported_modalities):
                gemini_spec = self.registry.get("gemini_vlm")
                if gemini_spec:
                    selected_specialists = [lc_spec, gemini_spec]
                    selection_reason = (
                        "Selected multi-stage land-cover classification pipeline "
                        "(LandCoverSpecialist + GeminiSpecialist) for remote-sensing domain prediction "
                        "and visual verification."
                    )
                else:
                    selected_specialists = [lc_spec]
                    selection_reason = (
                        "Selected specialized provider 'landcover_specialist' "
                        "matching task LAND_COVER_CLASSIFICATION for SINGLE input."
                    )

        # Grounding task routing (preserves Gemini fallback with explicit explanation):
        if not selected_specialists and task == TaskType.GROUNDING:
            candidates_considered = ["gemini_vlm"]
            required_modalities = ["optical"]
            generalist = self.registry.get("gemini_vlm")
            if generalist and len(bundle.assets) == 1:
                selected_specialists = [generalist]
                selection_reason = (
                    "No dedicated grounding specialist registered; falling back to generalist provider "
                    f"'{generalist.name}' for spatial localization/grounding."
                )

        # VQA deterministic priority:
        if not selected_specialists and task == TaskType.VQA and len(bundle.assets) == 1:
            single_vqa = self.registry.get("singleimagevqa") or self.registry.get("SingleImageVQA")
            gemini = self.registry.get("gemini_vlm")
            candidates_considered = [s.name for s in [single_vqa, gemini] if s]
            required_modalities = ["optical"]
            if single_vqa and (getattr(single_vqa, "use_mock", False) or os.environ.get("PREFER_SPECIALIST_VQA", "").lower() == "true"):
                selected_specialists = [single_vqa]
                selection_reason = (
                    f"Selected dedicated specialist '{single_vqa.name}' for single-image visual question answering."
                )
            else:
                if gemini:
                    selected_specialists = [gemini]
                    selection_reason = (
                        f"Selected generalist provider '{gemini.name}' for single-image visual question answering."
                    )

        # General candidate matching fallback:
        if not selected_specialists:
            candidates = self.registry.find_specialists(
                task=task,
                modalities=modalities,
                input_count=len(bundle.assets),
            )
            candidates_considered = [c.name for c in candidates]
            required_modalities = [m.value for m in modalities]
            if candidates:
                if "multi" in plan_rationale.lower() or "ensemble" in plan_rationale.lower() or "all" in plan_rationale.lower():
                    selected_specialists = list(candidates)
                    selection_reason = (
                        f"Selected multi-specialist ensemble ({', '.join(c.name for c in candidates)}) "
                        f"matching task {task.value} for {bundle.input_type.value} input."
                    )
                else:
                    selected_specialists = [candidates[0]]
                    selection_reason = (
                        f"Selected specialized provider '{candidates[0].name}' "
                        f"matching task {task.value} for {bundle.input_type.value} input."
                    )
            else:
                generalist = self.registry.get("gemini_vlm")
                if generalist and len(bundle.assets) == 1:
                    if generalist.name not in candidates_considered:
                        candidates_considered.append(generalist.name)
                    selected_specialists = [generalist]
                    selection_reason = (
                        f"Selected generalist provider '{generalist.name}' as fallback "
                        f"for task {task.value} on single image (no dedicated specialist registered)."
                    )
                else:
                    selection_reason = (
                        f"No registered specialist available for task {task.value} "
                        f"with {bundle.input_type.value} input configuration."
                    )

        if not selected_specialists:
            total_duration = (time.perf_counter() - start_time) * 1000.0
            trace = ExecutionTrace(
                task=task,
                input_type=bundle.input_type,
                selected_specialists=[],
                selection_reason=selection_reason,
                steps=steps,
                execution_status="failed",
                total_duration_ms=total_duration,
                warnings=warnings,
                errors=["No suitable specialist found for the requested task and input configuration."],
                candidates_considered=candidates_considered,
                required_modalities=required_modalities,
                provided_modalities=provided_modalities,
            )
            return {
                "answer": (
                    f"Cannot process query: No specialist model is currently registered for "
                    f"task '{task.value}' with {bundle.input_type.value} input. "
                    f"Pluggable models can be registered in the SpecialistRegistry."
                ),
                "query_type": task.value.lower(),
                "confidence": None,
                "detections": [],
                "metadata": {"execution_trace": trace.to_dict()},
                "execution_trace": trace.to_dict(),
            }

        # ── 4. Specialist Execution ─────────────────────────────────────────
        specialist_outputs: List[SpecialistOutput] = []
        context: Dict[str, Any] = {"plan_rationale": plan_rationale}

        for specialist in selected_specialists:
            step_start = time.perf_counter()
            try:
                output = await specialist.execute(
                    bundle=bundle,
                    query=query,
                    task=task,
                    context=context,
                )
                step_duration = (time.perf_counter() - step_start) * 1000.0
                specialist_outputs.append(output)

                # Pass forward spatial/model evidence to subsequent specialists in pipeline
                if output.spatial_evidence:
                    context["supporting_model_evidence"] = output.spatial_evidence

                _summary_parts = []
                if output.answer:
                    _summary_parts.append(f"text answer ({len(output.answer)} chars)")
                if output.masks:
                    _summary_parts.append(f"{len(output.masks)} change mask(s)")
                if output.detections:
                    _summary_parts.append(f"{len(output.detections)} detection(s)")
                if output.classifications:
                    top_cls = output.classifications[0].get("class", "unknown")
                    top_prob = output.classifications[0].get("prediction_probability")
                    prob_text = f"{top_prob:.1%}" if top_prob is not None else "N/A"
                    _summary_parts.append(f"classification ({top_cls}: {prob_text})")
                _step_summary = f"Produced: {', '.join(_summary_parts)}." if _summary_parts else "Completed with no primary output."

                step_status = "completed"
                if output.metadata.get("execution_status") == "failed" or output.model_info.get("execution_status") == "failed":
                    step_status = "failed"
                    errors.append(f"Specialist '{specialist.name}' reported failure: {output.metadata.get('error') or 'execution failed'}")
                elif output.metadata.get("execution_status") == "degraded" or output.model_info.get("execution_status") == "degraded":
                    step_status = "degraded"

                step_provenance = (
                    output.model_info.get("provenance_status")
                    or (output.spatial_evidence.get("provenance_status") if output.spatial_evidence else None)
                )

                steps.append(
                    ExecutionStep(
                        tool=specialist.name,
                        task=task.value,
                        status=step_status,
                        duration_ms=step_duration,
                        outputs_summary=_step_summary,
                        warnings=[],
                        errors=[],
                        provenance=step_provenance,
                    )
                )
            except Exception as exc:
                step_duration = (time.perf_counter() - step_start) * 1000.0
                logger.exception("Specialist '%s' failed", specialist.name)
                steps.append(
                    ExecutionStep(
                        tool=specialist.name,
                        task=task.value,
                        status="failed",
                        duration_ms=step_duration,
                        outputs_summary=None,
                        warnings=[],
                        errors=[str(exc)],
                    )
                )
                errors.append(f"Specialist '{specialist.name}' execution failed: {exc}")

        successful_steps = [
            s for s in steps
            if s.status in ("completed", "degraded") and s.tool not in ("InputValidator", "TaskPlanner", "ResultFusion")
        ]
        if not specialist_outputs or not successful_steps:
            total_duration = (time.perf_counter() - start_time) * 1000.0
            trace = ExecutionTrace(
                task=task,
                input_type=bundle.input_type,
                selected_specialists=[s.name for s in selected_specialists],
                selection_reason=selection_reason,
                steps=steps,
                execution_status="failed",
                total_duration_ms=total_duration,
                warnings=warnings,
                errors=errors or ["All selected specialists failed to execute."],
                candidates_considered=candidates_considered,
                required_modalities=required_modalities,
                provided_modalities=provided_modalities,
            )
            return {
                "answer": f"Specialist execution failed: {'; '.join(errors) if errors else 'All specialists failed.'}",
                "query_type": task.value.lower(),
                "confidence": None,
                "detections": [],
                "metadata": {"execution_trace": trace.to_dict()},
                "execution_trace": trace.to_dict(),
            }

        # ── 5. Result Fusion ────────────────────────────────────────────────
        fusion_start = time.perf_counter()
        fused: FusedResult
        try:
            fused = self.fusion.fuse(specialist_outputs)
            fusion_duration = (time.perf_counter() - fusion_start) * 1000.0
            steps.append(
                ExecutionStep(
                    tool="ResultFusion",
                    task=task.value,
                    status="completed",
                    duration_ms=fusion_duration,
                    outputs_summary=f"Fused {len(specialist_outputs)} specialist output(s) into consolidated response.",
                    warnings=[],
                    errors=[],
                )
            )
        except Exception as fusion_exc:
            fusion_duration = (time.perf_counter() - fusion_start) * 1000.0
            logger.exception("Result fusion failed")
            steps.append(
                ExecutionStep(
                    tool="ResultFusion",
                    task=task.value,
                    status="failed",
                    duration_ms=fusion_duration,
                    outputs_summary="Result fusion failed with exception.",
                    warnings=[],
                    errors=[str(fusion_exc)],
                )
            )
            errors.append(f"Result fusion failed: {fusion_exc}")
            fused = FusedResult(answer=f"Result fusion error: {fusion_exc}")

        total_duration = (time.perf_counter() - start_time) * 1000.0
        final_execution_status = _compute_execution_status(
            selected_count=len(selected_specialists),
            specialist_outputs=specialist_outputs,
            steps=steps,
            errors=errors,
        )

        trace = ExecutionTrace(
            task=task,
            input_type=bundle.input_type,
            selected_specialists=[s.name for s in selected_specialists],
            selection_reason=selection_reason,
            steps=steps,
            execution_status=final_execution_status,
            total_duration_ms=total_duration,
            warnings=warnings,
            errors=errors,
            candidates_considered=candidates_considered,
            required_modalities=required_modalities,
            provided_modalities=provided_modalities,
        )

        combined_metadata = dict(fused.metadata)
        if fused.masks:
            combined_metadata["masks"] = fused.masks
        if fused.spatial_evidence:
            combined_metadata["spatial_evidence"] = fused.spatial_evidence
        if fused.visual_evidence:
            combined_metadata["visual_evidence"] = fused.visual_evidence
        models_info = [s.model_info for s in specialist_outputs if s.model_info]
        if models_info:
            combined_metadata["models_info"] = models_info
            combined_metadata["model_info"] = models_info[0]
        combined_metadata["execution_trace"] = trace.to_dict()

        return {
            "answer": fused.answer,
            "query_type": task.value.lower(),
            "confidence": fused.confidence,
            "detections": fused.detections,
            "classifications": fused.classifications,
            "spatial_evidence": fused.spatial_evidence,
            "visual_evidence": fused.visual_evidence,
            "metadata": combined_metadata,
            "execution_trace": trace.to_dict(),
        }
