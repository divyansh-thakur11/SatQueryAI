"""
scripts/run_adapter_smoke_test.py — 10-Sample Smoke Test for VRSBenchInferenceAdapter.

Verifies the authentic inference path:
VRSBench image -> VRSBenchInferenceAdapter -> AgentController -> TaskPlanner/QueryRouter -> SpecialistRegistry -> specialist -> ResultFusion -> prediction -> evaluator

DO NOT RUN 200-SAMPLE PILOT OR 1000-SAMPLE EVALUATION.
Runs exactly 10 deterministic samples using seed 42.
"""
from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path
from typing import Dict, Any, List

# Add project root and backend to sys.path
project_root = Path(__file__).resolve().parent.parent
backend_dir = project_root / "backend"
if str(backend_dir) not in sys.path:
    sys.path.insert(0, str(backend_dir))
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from eval.vrsbench_adapter import VRSBenchInferenceAdapter
from eval.vrsbench_evaluator import (
    VRSBenchEvaluator,
    exact_match_accuracy,
    normalized_answer_accuracy,
    compute_unigram_vocabulary_recall,
    parse_and_validate_bbox,
    _compute_iou_official,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("smoke_test")


def main():
    manifest_path = project_root / "data/manifests/vrsbench_sample_manifest_pilot_seed42.json"
    if not manifest_path.exists():
        logger.error("Manifest not found: %s", manifest_path)
        sys.exit(1)

    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    # Deterministically select exactly 10 samples (4 VQA, 3 Captioning, 3 Referring)
    vqa_samples = manifest["samples"]["vqa"][:4]
    cap_samples = manifest["samples"]["captioning"][:3]
    ref_samples = manifest["samples"]["referring"][:3]

    selected_samples: List[Dict[str, Any]] = vqa_samples + cap_samples + ref_samples
    logger.info("Selected %d deterministic samples from seed 42 manifest:", len(selected_samples))
    for s in selected_samples:
        logger.info("  [%s] %s (image: %s)", s["task"], s["sample_id"], s["image_id"])

    # Initialize genuine adapter
    logger.info("Initializing VRSBenchInferenceAdapter...")
    adapter = VRSBenchInferenceAdapter()

    results: List[Dict[str, Any]] = []

    # Execute genuine inference per sample
    for idx, sample in enumerate(selected_samples, start=1):
        s_id = sample["sample_id"]
        img_id = sample["image_id"]
        task = sample["task"]
        q = sample["question"]
        gt = sample.get("ground_truth", "")

        logger.info("--- Sample %d/10: [%s] %s ---", idx, task, s_id)
        logger.info("Question: %s", q)
        logger.info("Ground Truth: %s", gt)

        inf_res = adapter.run_inference(
            sample_id=s_id,
            image_id=img_id,
            task=task,
            question=q,
            ground_truth=gt,
        )

        pred = inf_res.get("prediction", "")
        inf_status = inf_res.get("inference_status", "UNKNOWN")
        specialist = inf_res.get("selected_specialist", "None")
        exec_status = inf_res.get("execution_status", "UNKNOWN")
        latency_ms = inf_res.get("latency_ms", 0.0)

        # Compute per-sample evaluator result
        eval_detail: Dict[str, Any] = {}
        if task == "vqa":
            target = str(gt).strip().lower()
            eval_detail = {
                "exact_match": exact_match_accuracy(pred, target),
                "normalized_accuracy": normalized_answer_accuracy(pred, target),
                "target_normalized": target,
            }
        elif task == "captioning":
            unigram_recall = compute_unigram_vocabulary_recall(str(gt), str(pred))
            eval_detail = {
                "diagnostic_unigram_vocabulary_recall": round(unigram_recall, 4),
            }
        elif task == "referring":
            gt_box = parse_and_validate_bbox(gt, coord_format="normalized_100")
            pred_box = parse_and_validate_bbox(pred, coord_format="normalized_100") if pred else None
            is_text_only = isinstance(pred, str) and not any(c.isdigit() for c in pred)
            
            if gt_box is not None and pred_box is not None:
                iou = _compute_iou_official(gt_box, pred_box)
                eval_detail = {"grounding_status": "COMPUTED", "iou": round(iou, 4)}
            elif is_text_only or pred_box is None:
                eval_detail = {
                    "grounding_status": "UNSUPPORTED_BOUNDING_BOX",
                    "grounding_miou": None,
                    "reason": "Natural language spatial description without bounding box coordinates"
                }

        record = {
            "index": idx,
            "sample_id": s_id,
            "image_id": img_id,
            "task": task,
            "question": q,
            "ground_truth": gt,
            "prediction": pred,
            "inference_status": inf_status,
            "selected_specialist": specialist,
            "execution_status": exec_status,
            "latency_ms": round(latency_ms, 2),
            "evaluator_result": eval_detail,
        }
        results.append(record)
        logger.info("Prediction: %s", pred[:120] + "..." if len(pred) > 120 else pred)
        logger.info("Status: %s | Specialist: %s | Latency: %.2f ms", inf_status, specialist, latency_ms)
        logger.info("Evaluator Result: %s", eval_detail)

    # Now run evaluator across subset
    logger.info("Running VRSBenchEvaluator across the 10-sample subset...")
    evaluator = VRSBenchEvaluator()
    subset_dict = {
        "vqa": vqa_samples,
        "captioning": cap_samples,
        "referring": ref_samples,
    }
    eval_result = evaluator.evaluate(
        model=adapter,
        subset_samples=subset_dict,
        protocol_label="VRSBench Adapter Smoke Test (10 samples)",
    )

    summary = {
        "samples_attempted": len(results),
        "successful_inference": sum(1 for r in results if r["inference_status"] == "SUCCESS"),
        "failed_inference": sum(1 for r in results if r["inference_status"] != "SUCCESS"),
        "api_failures": sum(1 for r in results if r["inference_status"] == "FAILED_API_CALL"),
        "invalid_outputs": sum(1 for r in results if r["inference_status"] == "INVALID_MODEL_OUTPUT"),
        "tasks_covered": sorted(list({r["task"] for r in results})),
        "specialists_selected": sorted(list({r["selected_specialist"] for r in results if r["selected_specialist"]})),
        "average_latency_ms": round(sum(r["latency_ms"] for r in results) / len(results), 2) if results else 0,
        "evaluator_summary": {
            "status": eval_result.status,
            "official_metrics": eval_result.official_metrics,
            "custom_diagnostic_metrics": eval_result.custom_diagnostic_metrics,
        },
        "sample_records": results,
    }

    output_path = project_root / "data/outputs/vrsbench_adapter_smoke_test.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    logger.info("Smoke test completed successfully! Results written to %s", output_path)
    print("\n" + "=" * 60)
    print("VRSBENCH ADAPTER SMOKE TEST RESULT SUMMARY")
    print("=" * 60)
    print(f"Samples attempted: {summary['samples_attempted']}")
    print(f"Successful inference: {summary['successful_inference']}")
    print(f"Failed inference: {summary['failed_inference']}")
    print(f"API failures: {summary['api_failures']}")
    print(f"Invalid outputs: {summary['invalid_outputs']}")
    print(f"Tasks covered: {summary['tasks_covered']}")
    print(f"Specialists selected: {summary['specialists_selected']}")
    print(f"Average latency: {summary['average_latency_ms']} ms")
    print(f"Evaluator status: {summary['evaluator_summary']['status']}")
    print("=" * 60)


if __name__ == "__main__":
    main()
