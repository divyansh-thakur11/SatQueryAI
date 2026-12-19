"""
eval/vrsbench_adapter.py — Real VRSBench Benchmark Inference Adapter.

Bridges the authentic SatQuery AI multi-stage agentic orchestration pipeline
(AgentController -> TaskPlanner/QueryRouter -> SpecialistRegistry -> Specialists -> ResultFusion)
to the VRSBench evaluation benchmark.

Loads authentic VRSBench imagery from data/benchmarks/vrsbench/Images_val/
and executes genuine model inference without hardcoding or fabricating answers.
"""
from __future__ import annotations

import asyncio
import logging
import sys
import time
from pathlib import Path
from typing import Dict, Any, Optional, List

backend_dir = Path(__file__).resolve().parent.parent / "backend"
if str(backend_dir) not in sys.path:
    sys.path.insert(0, str(backend_dir))

project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from models.assets import InputAsset, InputBundle, Modality
from services.agent_controller import AgentController

logger = logging.getLogger(__name__)


class VRSBenchInferenceAdapter:
    """
    Connects authentic SatQuery AI agent orchestration to VRSBench benchmark evaluation.
    
    Pipeline:
        VRSBench image on disk + question
            ↓
        InputAsset + InputBundle
            ↓
        AgentController.process_query()
            ↓
        TaskPlanner / QueryRouter
            ↓
        SpecialistRegistry -> Selected Specialist (e.g. GeminiSpecialist / SingleImageVQASpecialist)
            ↓
        ResultFusion -> Final Answer & ExecutionTrace
    """

    def __init__(
        self,
        agent_controller: Optional[AgentController] = None,
        images_dir: Path = Path("data/benchmarks/vrsbench/Images_val"),
    ) -> None:
        self.images_dir = Path(images_dir)
        self.name = "SatQueryAgent_VRSBenchAdapter"
        self.checkpoint = None
        self.grounding_coord_format = "normalized_100"
        self._loop: Optional[asyncio.AbstractEventLoop] = None

        if agent_controller is not None:
            self.agent_controller = agent_controller
        else:
            # Construct standard agent controller with registered specialists
            from services.specialist_registry import SpecialistRegistry
            from services.vision import create_vision_service
            from services.gemini_specialist import GeminiSpecialist
            from services.single_image_vqa_specialist import SingleImageVQASpecialist

            registry = SpecialistRegistry()
            vision_service = create_vision_service()
            registry.register(GeminiSpecialist(vision_service))
            try:
                registry.register(SingleImageVQASpecialist())
            except Exception as e:
                logger.warning("Could not register SingleImageVQASpecialist: %s", e)

            try:
                from services.landcover_specialist import LandCoverSpecialist
                registry.register(LandCoverSpecialist())
            except Exception as e:
                logger.warning("Could not register LandCoverSpecialist: %s", e)

            self.agent_controller = AgentController(registry=registry)

    def _get_or_create_loop(self) -> asyncio.AbstractEventLoop:
        """
        Get or create a single persistent event loop for this adapter instance.
        Ensures that all async calls and client objects belong to the same event-loop lifecycle,
        preventing 'RuntimeError: Event loop is closed' or 'There is no current event loop' in Python 3.14+.
        """
        try:
            running = asyncio.get_running_loop()
            if running and running.is_running():
                return running
        except RuntimeError:
            pass

        if self._loop is not None and not self._loop.is_closed():
            return self._loop

        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        self._loop = loop
        return self._loop

    def _run_async(self, coro):
        """Safely execute an async coroutine synchronously on the adapter's event loop."""
        loop = self._get_or_create_loop()
        try:
            running = asyncio.get_running_loop()
            if running is loop and running.is_running():
                import nest_asyncio
                nest_asyncio.apply(loop)
                return loop.run_until_complete(coro)
        except RuntimeError:
            pass

        return loop.run_until_complete(coro)

    def close(self) -> None:
        """Clean up persistent event loop if owned by adapter."""
        if self._loop is not None and not self._loop.is_closed() and not self._loop.is_running():
            try:
                self._loop.close()
            except Exception:
                pass

    def _resolve_image_path(self, image_id: str) -> Optional[Path]:
        """Locate image raster in the authentic VRSBench images directory."""
        candidates = [
            self.images_dir / image_id,
            self.images_dir / f"{image_id}.png",
            self.images_dir / f"{image_id}.jpg",
        ]
        # Also check strip extension if image_id already has extension
        if "." in image_id:
            stem = Path(image_id).stem
            candidates.extend([
                self.images_dir / f"{stem}.png",
                self.images_dir / f"{stem}.jpg",
            ])
            
        for cand in candidates:
            if cand.is_file():
                return cand
        return None

    def _build_input_bundle(self, image_path: Path, image_id: str) -> InputBundle:
        """Create canonical InputBundle from authentic remote-sensing image on disk."""
        asset = InputAsset(
            asset_id=image_id,
            file_path=image_path,
            filename=image_path.name,
            mime_type="image/png" if image_path.suffix.lower() == ".png" else "image/jpeg",
            format=image_path.suffix.lstrip(".").upper(),
            modality=Modality.OPTICAL,
        )
        return InputBundle.from_single_asset(asset)

    async def _execute_pipeline(self, bundle: InputBundle, query: str, task_hint: Optional[str] = None) -> Dict[str, Any]:
        """Asynchronously execute the authentic AgentController query pipeline."""
        return await self.agent_controller.process_query(bundle, query, task_hint=task_hint)

    def run_inference(
        self,
        sample_id: str,
        image_id: str,
        task: str,
        question: str,
        ground_truth: Any = None,
    ) -> Dict[str, Any]:
        """Execute genuine inference for a single benchmark sample.
        
        Returns structured metadata tracking execution status, latency,
        selected specialist, and prediction.
        """
        start_time = time.perf_counter()
        image_path = self._resolve_image_path(image_id)

        if not image_path or not image_path.exists():
            return {
                "sample_id": sample_id,
                "image_id": image_id,
                "task": task,
                "question": question,
                "prediction": "",
                "ground_truth": ground_truth,
                "inference_status": "MODEL_INFERENCE_ERROR",
                "error_details": f"Image file for id '{image_id}' not found in {self.images_dir}",
                "latency_ms": (time.perf_counter() - start_time) * 1000.0,
                "selected_specialist": None,
                "execution_status": "failed",
            }

        try:
            bundle = self._build_input_bundle(image_path, image_id)

            # Map VRSBench task names to task_hint strings recognised by TaskPlanner.
            # This prevents keyword-based routing from overriding the explicit benchmark
            # task intent (e.g. 'highway' in a VQA question must NOT trigger land-cover).
            _TASK_HINT_MAP = {
                "vqa": "vqa",
                "captioning": "captioning",
                "referring": "referring",
                "grounding": "grounding",
            }
            hint = _TASK_HINT_MAP.get(task.lower().strip()) if task else None

            # Route through persistent asyncio event loop
            response = self._run_async(self._execute_pipeline(bundle, question, task_hint=hint))

            latency_ms = (time.perf_counter() - start_time) * 1000.0
            answer = response.get("answer", "")
            trace = response.get("execution_trace", {})
            exec_status = trace.get("execution_status", "completed") if trace else "completed"

            # Extract selected specialist from trace if present
            selected_specialist = None
            if trace and "steps" in trace:
                for step in trace.get("steps", []):
                    if step.get("tool") not in ("InputValidator", "TaskPlanner", "ResultFusion"):
                        selected_specialist = step.get("tool")
                        break

            # Determine inference status
            if not answer or answer.strip() == "":
                inf_status = "INVALID_MODEL_OUTPUT"
            elif exec_status == "failed":
                inf_status = "FAILED_API_CALL"
            else:
                inf_status = "SUCCESS"

            return {
                "sample_id": sample_id,
                "image_id": image_id,
                "task": task,
                "question": question,
                "prediction": answer,
                "ground_truth": ground_truth,
                "inference_status": inf_status,
                "latency_ms": latency_ms,
                "selected_specialist": selected_specialist,
                "execution_status": exec_status,
            }

        except Exception as exc:
            latency_ms = (time.perf_counter() - start_time) * 1000.0
            logger.error("VRSBench inference error on sample %s: %s", sample_id, exc)
            return {
                "sample_id": sample_id,
                "image_id": image_id,
                "task": task,
                "question": question,
                "prediction": "",
                "ground_truth": ground_truth,
                "inference_status": "FAILED_API_CALL",
                "error_details": str(exc),
                "latency_ms": latency_ms,
                "selected_specialist": None,
                "execution_status": "failed",
            }

    # ── Compatibility methods for VRSBenchEvaluator ───────────────────────────

    def predict_vqa(self, question: str, image_id: Optional[str] = None) -> str:
        """Single-question prediction."""
        img_id = image_id or "default_sample"
        res = self.run_inference(
            sample_id=img_id,
            image_id=img_id,
            task="vqa",
            question=question,
        )
        return res.get("prediction", "")

    def predict_caption(self, image_id: str) -> str:
        """Single-image captioning prediction."""
        res = self.run_inference(
            sample_id=image_id,
            image_id=image_id,
            task="captioning",
            question="Describe this satellite image in detail.",
        )
        return res.get("prediction", "")

    def predict_grounding(self, image_id: str, question: Optional[str] = None) -> Optional[str]:
        """Single-image grounding prediction.
        
        SatQuery currently outputs natural-language spatial descriptions.
        Does not invent coordinates. Returns None or raw text description.
        """
        q = question or "Locate the target features in this image."
        res = self.run_inference(
            sample_id=image_id,
            image_id=image_id,
            task="grounding",
            question=q,
        )
        # Returns text; because it lacks [x1, y1, x2, y2] coordinates,
        # the evaluator will honestly report UNSUPPORTED_BOUNDING_BOX and null mIoU.
        return res.get("prediction", None)
