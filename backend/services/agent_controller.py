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
import time
from typing import Any, Dict, List, Optional, Set

from models.assets import InputBundle, Modality
from models.execution import ExecutionStep, ExecutionTrace, SpecialistOutput
from models.tasks import TaskType
from services.input_validator import InputValidator, ValidationResult
from services.query_router import TaskPlanner
from services.result_fusion import FusedResult, ResultFusion
from services.specialist_base import Specialist
from services.specialist_registry import SpecialistRegistry

logger = logging.getLogger(__name__)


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

    async def process_query(self, bundle: InputBundle, query: str) -> Dict[str, Any]:
        """
        Execute the end-to-end multi-stage pipeline on the InputBundle and query.
        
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
        task, plan_rationale = self.planner.plan_task(bundle, query)
        logger.info("Planned task: %s (%s)", task.value, plan_rationale)

        # ── 3. Specialist Selection ─────────────────────────────────────────
        modalities: Set[Modality] = {a.modality for a in bundle.assets}
        selected_specialists: List[Specialist] = []
        selection_reason: str = ""

        if "combined" in plan_rationale.lower():
            cd_spec = self.registry.get("changeformer_v6") or self.registry.get("changedetectionspecialist")
            vqa_spec = self.registry.get("changevqaspecialist")
            if cd_spec and vqa_spec:
                selected_specialists = [cd_spec, vqa_spec]
                selection_reason = (
                    "Selected multi-specialist pipeline (ChangeDetectionSpecialist + ChangeVQASpecialist) "
                    "for combined spatial change mapping and semantic Change VQA."
                )

        # Multi-specialist Land Cover Classification Pipeline:
        # LandCoverSpecialist (EuroSAT ResNet18) executes first to produce model evidence.
        # GeminiSpecialist follows to provide independent visual verification with RS context.
        if not selected_specialists and task == TaskType.LAND_COVER_CLASSIFICATION:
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

        if not selected_specialists:
            candidates = self.registry.find_specialists(
                task=task,
                modalities=modalities,
                input_count=len(bundle.assets),
            )
            if candidates:
                selected_specialists = [candidates[0]]
                selection_reason = (
                    f"Selected specialized provider '{candidates[0].name}' "
                    f"matching task {task.value} for {bundle.input_type.value} input."
                )
            else:
                # Fallback to generalist VLM (e.g. Gemini) for single-image general queries
                generalist = self.registry.get("gemini_vlm")
                if generalist and len(bundle.assets) == 1:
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
                if output.metadata.get("execution_status") == "degraded":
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

        if not specialist_outputs:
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
                errors=errors,
            )
            return {
                "answer": f"Specialist execution failed: {'; '.join(errors)}",
                "query_type": task.value.lower(),
                "confidence": None,
                "detections": [],
                "metadata": {"execution_trace": trace.to_dict()},
                "execution_trace": trace.to_dict(),
            }

        # ── 5. Result Fusion ────────────────────────────────────────────────
        fused: FusedResult = self.fusion.fuse(specialist_outputs)

        total_duration = (time.perf_counter() - start_time) * 1000.0
        trace = ExecutionTrace(
            task=task,
            input_type=bundle.input_type,
            selected_specialists=[s.name for s in selected_specialists],
            selection_reason=selection_reason,
            steps=steps,
            execution_status="completed",
            total_duration_ms=total_duration,
            warnings=warnings,
            errors=errors,
        )

        combined_metadata = dict(fused.metadata)
        if fused.masks:
            combined_metadata["masks"] = fused.masks
        if fused.spatial_evidence:
            combined_metadata["spatial_evidence"] = fused.spatial_evidence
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
            "metadata": combined_metadata,
            "execution_trace": trace.to_dict(),
        }
