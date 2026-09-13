"""
eval/vrsbench_evaluator.py — Official VRSBench Benchmark Evaluator.

Evaluates SatQuery AI single-image capabilities on VRSBench (author-verified mirror xiang709/VRSBench):
1. Visual Question Answering (Exact Match & Normalized Accuracy, Category Breakdown)
2. Captioning (Official BLEU/CIDEr/ROUGE-L if pycocoevalcap available, plus Diagnostic Unigram Vocabulary Recall)
3. Referring Expressions / Grounding (Mathematical Box IoU when bounding boxes provided; explicit UNSUPPORTED_BOUNDING_BOX when model outputs natural language only)
"""
from __future__ import annotations

import json
import re
import string
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple, Union

from eval.common import BaseEvaluator, EvaluationResult


# ── Bounding Box & Grounding Math ─────────────────────────────────────────────

def parse_and_validate_bbox(
    box_input: Any,
    coord_format: str = "normalized_100",
    image_width: Optional[int] = None,
    image_height: Optional[int] = None,
) -> Optional[List[float]]:
    """Parse and validate bounding box coordinates.
    
    Supported formats:
        - "normalized_100": integers or floats in [0, 100] (VRSBench default scale)
        - "normalized_1": floats in [0.0, 1.0]
        - "pixel": integers or floats in [0, width/height]
        
    Validation rules:
        - Must contain at least 4 numeric values: [x1, y1, x2, y2]
        - x1 < x2 and y1 < y2
        - Coordinates must be within bounds (no negative values, normalized <= max)
        
    Returns:
        [x1, y1, x2, y2] normalized to the [0, 100] scale for official VRSBench IoU calculation,
        or None if parsing fails or coordinates violate geometric constraints.
    """
    if box_input is None:
        return None
        
    coords: List[float] = []
    
    if isinstance(box_input, str):
        # Format: {<x1><y1><x2><y2>} or [x1, y1, x2, y2] or space/comma-separated numbers
        found = re.findall(r'[-+]?\d*\.?\d+', box_input)
        if len(found) < 4:
            return None
        try:
            coords = [float(x) for x in found[:4]]
        except ValueError:
            return None
    elif isinstance(box_input, (list, tuple)):
        if len(box_input) < 4:
            return None
        try:
            coords = [float(box_input[i]) for i in range(4)]
        except (ValueError, TypeError):
            return None
    elif isinstance(box_input, dict):
        # Could be {"x1": ..., "y1": ..., "x2": ..., "y2": ...} or {"xmin": ..., ...}
        x1 = box_input.get("x1", box_input.get("xmin", box_input.get("left")))
        y1 = box_input.get("y1", box_input.get("ymin", box_input.get("top")))
        x2 = box_input.get("x2", box_input.get("xmax", box_input.get("right")))
        y2 = box_input.get("y2", box_input.get("ymax", box_input.get("bottom")))
        if None in (x1, y1, x2, y2):
            return None
        try:
            coords = [float(x1), float(y1), float(x2), float(y2)]
        except (ValueError, TypeError):
            return None
    else:
        return None

    x1, y1, x2, y2 = coords[0], coords[1], coords[2], coords[3]
    
    # Geometric validity check: positive width and height
    if x1 >= x2 or y1 >= y2:
        return None
        
    # Non-negative check
    if x1 < 0.0 or y1 < 0.0:
        return None
        
    # Format-specific range checks and normalization to 0-100 scale
    if coord_format == "normalized_1":
        if x2 > 1.05 or y2 > 1.05:  # small epsilon for rounding
            return None
        return [x1 * 100.0, y1 * 100.0, x2 * 100.0, y2 * 100.0]
    elif coord_format == "normalized_100":
        if x2 > 105.0 or y2 > 105.0:  # slight tolerance
            return None
        return [x1, y1, x2, y2]
    elif coord_format == "pixel":
        if image_width and image_height and image_width > 0 and image_height > 0:
            if x2 > image_width * 1.05 or y2 > image_height * 1.05:
                return None
            return [(x1 / image_width) * 100.0, (y1 / image_height) * 100.0,
                    (x2 / image_width) * 100.0, (y2 / image_height) * 100.0]
        # Without image dimensions, cannot reliably convert pixel to normalized
        return [x1, y1, x2, y2]
        
    return [x1, y1, x2, y2]


def _parse_vrsbench_bbox(ground_truth_str: str) -> Optional[List[int]]:
    """Parse VRSBench grounding ground_truth format: {<x1><y1><x2><y2>}."""
    box = parse_and_validate_bbox(ground_truth_str, coord_format="normalized_100")
    if box is None:
        return None
    return [int(round(x)) for x in box]


def _compute_iou_official(bbox1: List[Union[int, float]], bbox2: List[Union[int, float]]) -> float:
    """Official VRSBench IoU from eval_utils.py (computeIoU).
    
    Uses +1 pixel correction on all dimension calculations as implemented in official repository:
        intersection_area = max(0, x2 - x1 + 1) * max(0, y2 - y1 + 1)
    """
    x1, y1, x2, y2 = bbox1[0], bbox1[1], bbox1[2], bbox1[3]
    x3, y3, x4, y4 = bbox2[0], bbox2[1], bbox2[2], bbox2[3]
    ix1 = max(x1, x3)
    iy1 = max(y1, y3)
    ix2 = min(x2, x4)
    iy2 = min(y2, y4)
    inter_area = max(0.0, float(ix2 - ix1 + 1)) * max(0.0, float(iy2 - iy1 + 1))
    area1 = float(x2 - x1 + 1) * float(y2 - y1 + 1)
    area2 = float(x4 - x3 + 1) * float(y4 - y3 + 1)
    union_area = area1 + area2 - inter_area
    if union_area <= 0.0:
        return 0.0
    return inter_area / union_area


# ── Deterministic VQA Matching Functions ──────────────────────────────────────

def exact_match_accuracy(pred: str, target: str) -> bool:
    """Exact string equality after lowercasing and trimming whitespace."""
    p = str(pred).strip().lower()
    t = str(target).strip().lower()
    return p == t and p != ""


def normalized_answer_accuracy(pred: str, target: str) -> bool:
    """Normalized answer match:
    - Lowercase and strip whitespace
    - Strip punctuation
    - Collapse repeated whitespace
    - Digits and booleans require strict word equality (e.g. 'yes' matches 'yes', '3' matches '3')
    - Short phrases match if target is a clean substring of the prediction
    """
    p = str(pred).strip().lower()
    t = str(target).strip().lower()
    if not p or not t:
        return False
    if p == t:
        return True

    # Punctuation removal
    p_clean = p.translate(str.maketrans("", "", string.punctuation))
    t_clean = t.translate(str.maketrans("", "", string.punctuation))
    p_norm = re.sub(r'\s+', ' ', p_clean).strip()
    t_norm = re.sub(r'\s+', ' ', t_clean).strip()

    if p_norm == t_norm and t_norm != "":
        return True

    # Strict check for boolean and standalone numeric targets
    if t in ("yes", "no") or t.isdigit():
        p_tokens = p_norm.split()
        return t in p_tokens

    # Substring inclusion for non-trivial phrases
    if len(t) >= 3 and t in p:
        return True

    return False


# ── Captioning Diagnostic Metric ──────────────────────────────────────────────

def compute_unigram_vocabulary_recall(reference: str, candidate: str) -> float:
    """Diagnostic unigram reference recall.
    
    Calculates:
        len(unique_reference_words ∩ unique_candidate_words) / max(len(unique_reference_words), 1)
        
    Explicitly labeled as diagnostic unigram vocabulary recall; NOT BLEU-4.
    """
    if not reference:
        return 0.0
    ref_tokens = set(re.findall(r'\b\w+\b', reference.lower()))
    if not ref_tokens:
        return 0.0
    cand_tokens = set(re.findall(r'\b\w+\b', candidate.lower())) if candidate else set()
    overlap = len(ref_tokens.intersection(cand_tokens))
    return overlap / len(ref_tokens)


# ── Evaluator Implementation ──────────────────────────────────────────────────

class VRSBenchEvaluator(BaseEvaluator):
    def __init__(
        self,
        dataset_dir: Path = Path("data/benchmarks/vrsbench"),
        enable_llm_fallback: bool = False,
        llm_model: str = "gpt-4o-mini",
        coord_format: str = "normalized_100",
    ):
        super().__init__(dataset_dir=dataset_dir, dataset_name="VRSBench", dataset_version="1.0.0")
        self.enable_llm_fallback = enable_llm_fallback
        self.llm_model = llm_model
        self.coord_format = coord_format

    def check_dataset_present(self) -> bool:
        eval_vqa = self.dataset_dir / "VRSBench_EVAL_vqa.json"
        eval_cap = self.dataset_dir / "VRSBench_EVAL_Cap.json"
        eval_ref = self.dataset_dir / "VRSBench_EVAL_referring.json"
        return eval_vqa.exists() or eval_cap.exists() or eval_ref.exists()

    def evaluate(
        self,
        model: Any = None,
        split: str = "val",
        subset_samples: Optional[Dict[str, List[Dict[str, Any]]]] = None,
        protocol_label: Optional[str] = None,
    ) -> EvaluationResult:
        """Evaluate model against VRSBench.
        
        Requires a real inference model/adapter. If model is None or lacks inference
        capabilities, halts with MODEL_INFERENCE_ADAPTER_REQUIRED and returns null metrics.
        """
        if not self.check_dataset_present():
            return EvaluationResult(
                dataset=self.dataset_name,
                dataset_version=self.dataset_version,
                split=split,
                official_split=True,
                num_samples=0,
                subset_definition="Official author-verified VRSBench split (xiang709/VRSBench)",
                metrics={
                    "vqa_accuracy": None,
                    "captioning_bleu4": None,
                    "grounding_miou": None,
                },
                model="SingleImageVQASpecialist / GroundingSpecialist / CaptioningSpecialist",
                checkpoint=None,
                inference_configuration={},
                status="DATASET_NOT_PRESENT",
                provenance_notes="Official VRSBench dataset evaluation files not found in data/benchmarks/vrsbench/.",
                failure_analysis=[],
            )

        # ── Phase 3: Require Real Model Inference ────────────────────────────
        has_inference = (
            model is not None
            and (
                hasattr(model, "predict_vqa")
                or hasattr(model, "predict_caption")
                or hasattr(model, "predict_grounding")
                or hasattr(model, "run_inference")
            )
        )
        if not has_inference:
            return EvaluationResult(
                dataset=self.dataset_name,
                dataset_version=self.dataset_version,
                split=split,
                official_split=True,
                num_samples=0,
                subset_definition=protocol_label or "VRSBench Evaluation Protocol (No Model)",
                official_metrics={
                    "vqa_exact_match_accuracy": None,
                    "captioning_bleu4": None,
                    "grounding_miou": None,
                    "grounding_status": "UNSUPPORTED_BOUNDING_BOX",
                    "official_caption_status": "METRIC_DEPENDENCY_UNAVAILABLE",
                },
                custom_diagnostic_metrics={
                    "diagnostic_unigram_vocabulary_recall": None,
                    "vqa_normalized_answer_accuracy": None,
                    "vqa_samples_evaluated": 0,
                    "captioning_samples_evaluated": 0,
                    "grounding_samples_evaluated": 0,
                    "grounding_miou": None,
                    "grounding_status": "UNSUPPORTED_BOUNDING_BOX",
                },
                metrics={
                    "vqa_accuracy": None,
                    "captioning_bleu4": None,
                    "grounding_miou": None,
                },
                model="NONE",
                checkpoint=None,
                inference_configuration={},
                status="MODEL_INFERENCE_ADAPTER_REQUIRED",
                provenance_notes=(
                    "Numerical evaluation halted: model is None or lacks inference interface. "
                    "A genuine VRSBenchInferenceAdapter is required per P5-B protocol."
                ),
                failure_analysis=[],
            )

        vqa_file = self.dataset_dir / "VRSBench_EVAL_vqa.json"
        cap_file = self.dataset_dir / "VRSBench_EVAL_Cap.json"
        ref_file = self.dataset_dir / "VRSBench_EVAL_referring.json"

        official_metrics: Dict[str, Any] = {}
        custom_metrics: Dict[str, Any] = {}
        total_samples = 0
        failures: List[Dict[str, Any]] = []

        # ── 1. Evaluate VQA ──────────────────────────────────────────────────
        vqa_fallback_auth_error = False
        vqa_total_per_type: Dict[str, int] = {}
        vqa_exact_per_type: Dict[str, int] = {}
        vqa_norm_per_type: Dict[str, int] = {}

        vqa_data: List[Dict[str, Any]] = []
        if subset_samples and "vqa" in subset_samples:
            vqa_data = subset_samples["vqa"]
        elif vqa_file.exists():
            with open(vqa_file, "r", encoding="utf-8") as f:
                vqa_data = json.load(f)

        if vqa_data:
            exact_correct = 0
            norm_correct = 0
            vqa_diagnostic_correct = 0
            valid_vqa_samples = 0

            for item in vqa_data:
                target = str(item.get("ground_truth", "")).strip().lower()
                question = item.get("question", "")
                q_type = str(item.get("type", "unknown")).lower().strip()
                image_id = item.get("image_id", "")

                if not target:
                    failures.append({"sample_id": image_id, "task": "vqa", "error": "malformed target"})
                    continue

                if q_type not in vqa_total_per_type:
                    vqa_total_per_type[q_type] = 0
                    vqa_exact_per_type[q_type] = 0
                    vqa_norm_per_type[q_type] = 0
                vqa_total_per_type[q_type] += 1

                # Generate prediction from model
                pred = ""
                if hasattr(model, "run_inference"):
                    inf_res = model.run_inference(
                        sample_id=str(item.get("id", item.get("sample_id", image_id))),
                        image_id=image_id,
                        task="vqa",
                        question=question,
                        ground_truth=target,
                    )
                    pred = str(inf_res.get("prediction", "")).strip()
                elif hasattr(model, "predict_vqa"):
                    try:
                        pred = str(model.predict_vqa(question, image_id=image_id)).strip()
                    except TypeError:
                        pred = str(model.predict_vqa(question)).strip()

                is_exact = exact_match_accuracy(pred, target)
                is_norm = normalized_answer_accuracy(pred, target)

                # Optional LLM fallback
                if not is_exact and not is_norm and self.enable_llm_fallback:
                    try:
                        import os
                        from openai import OpenAI
                        if not os.environ.get("OPENAI_API_KEY") and not os.environ.get("VRSBENCH_LLM_MODEL"):
                            vqa_fallback_auth_error = True
                        else:
                            client = OpenAI()
                            prompt = (
                                f"Question: {question}\nGround Truth Answer: {target}\n"
                                f"Predicted Answer: {pred}\nDoes the predicted answer match the ground truth? "
                                "Answer 1 for match and 0 for not match. Use semantic meaning not exact match. "
                                "Do not explain the reason.\n"
                            )
                            response = client.chat.completions.create(
                                model=self.llm_model,
                                messages=[{"role": "user", "content": prompt}],
                                max_tokens=10,
                            )
                            ans = response.choices[0].message.content.strip()
                            if ans == "1":
                                is_norm = True
                    except Exception:
                        vqa_fallback_auth_error = True

                if is_exact:
                    exact_correct += 1
                    vqa_exact_per_type[q_type] += 1
                if is_norm:
                    norm_correct += 1
                    vqa_norm_per_type[q_type] += 1

                if not is_exact and not is_norm and len(failures) < 50:
                    failures.append({
                        "sample_id": image_id,
                        "task": "vqa",
                        "question": question,
                        "target": target,
                        "prediction": pred,
                    })

                # Diagnostic logic (Phase 5.14C: alphanumeric normalized exact match)
                diag_pred = re.sub(r'\s+', ' ', ''.join(c for c in pred.lower() if c.isalnum() or c.isspace())).strip()
                diag_target = re.sub(r'\s+', ' ', ''.join(c for c in target.lower() if c.isalnum() or c.isspace())).strip()
                if diag_pred == diag_target and diag_pred != "":
                    vqa_diagnostic_correct += 1

                valid_vqa_samples += 1

            # Populate VQA metrics
            exact_acc = (exact_correct / valid_vqa_samples) if valid_vqa_samples else 0.0
            norm_acc = (norm_correct / valid_vqa_samples) if valid_vqa_samples else 0.0
            diag_acc = (vqa_diagnostic_correct / valid_vqa_samples) if valid_vqa_samples else 0.0

            if self.enable_llm_fallback and not vqa_fallback_auth_error:
                official_metrics["vqa_accuracy"] = norm_acc
                for qt in vqa_total_per_type:
                    if vqa_total_per_type[qt] > 0:
                        official_metrics[f"vqa_accuracy_{qt}"] = vqa_exact_per_type[qt] / vqa_total_per_type[qt]

            official_metrics["vqa_exact_match_accuracy"] = exact_acc
            custom_metrics["vqa_normalized_answer_accuracy"] = norm_acc
            custom_metrics["vqa_samples_evaluated"] = valid_vqa_samples
            custom_metrics["custom_diagnostic_vqa_accuracy"] = diag_acc  # alphanumeric normalized match

            # Category breakdowns
            cat_accuracies: Dict[str, float] = {}
            for qt, total_count in vqa_total_per_type.items():
                if total_count > 0:
                    cat_acc = vqa_exact_per_type[qt] / total_count
                    cat_accuracies[qt] = cat_acc
            custom_metrics["vqa_category_accuracies"] = cat_accuracies

            total_samples += valid_vqa_samples
        else:
            custom_metrics["vqa_samples_evaluated"] = 0
            custom_metrics["custom_diagnostic_vqa_accuracy"] = 0.0

        # ── 2. Evaluate Captioning ───────────────────────────────────────────
        cap_data: List[Dict[str, Any]] = []
        if subset_samples and "captioning" in subset_samples:
            cap_data = subset_samples["captioning"]
        elif cap_file.exists():
            with open(cap_file, "r", encoding="utf-8") as f:
                cap_data = json.load(f)

        if cap_data:
            unigram_recalls: List[float] = []
            coco_gts: Dict[str, List[str]] = {}
            coco_res: Dict[str, List[str]] = {}

            for item in cap_data:
                img_id = str(item.get("image_id", ""))
                target = str(item.get("ground_truth", "")).strip()

                pred = ""
                if hasattr(model, "run_inference"):
                    inf_res = model.run_inference(
                        sample_id=str(item.get("id", item.get("sample_id", img_id))),
                        image_id=img_id,
                        task="captioning",
                        question=str(item.get("question", "Describe this satellite image in detail.")),
                        ground_truth=target,
                    )
                    pred = str(inf_res.get("prediction", "")).strip()
                elif hasattr(model, "predict_caption"):
                    pred = str(model.predict_caption(img_id)).strip()

                if img_id not in coco_gts:
                    coco_gts[img_id] = []
                coco_gts[img_id].append(target)
                coco_res[img_id] = [pred]

                # Explicit diagnostic unigram vocabulary recall (NOT BLEU-4)
                recall = compute_unigram_vocabulary_recall(target, pred)
                unigram_recalls.append(recall)

            mean_unigram_recall = (sum(unigram_recalls) / len(unigram_recalls)) if unigram_recalls else 0.0
            custom_metrics["diagnostic_unigram_vocabulary_recall"] = mean_unigram_recall
            custom_metrics["custom_diagnostic_captioning_overlap_score"] = mean_unigram_recall  # alias
            custom_metrics["captioning_samples_evaluated"] = len(cap_data)
            total_samples += len(cap_data)

            # Official pycocoevalcap metrics with explicit error handling (NO silent bare except)
            try:
                from pycocoevalcap.bleu.bleu import Bleu
                from pycocoevalcap.meteor.meteor import Meteor
                from pycocoevalcap.rouge.rouge import Rouge
                from pycocoevalcap.cider.cider import Cider

                scorers = [
                    (Bleu(4), ["Bleu_1", "Bleu_2", "Bleu_3", "Bleu_4"]),
                    (Meteor(), "METEOR"),
                    (Rouge(), "ROUGE_L"),
                    (Cider(), "CIDEr"),
                ]
                for scorer, method in scorers:
                    score, _ = scorer.compute_score(coco_gts, coco_res)
                    if isinstance(method, list):
                        official_metrics["captioning_bleu1"] = float(score[0])
                        official_metrics["captioning_bleu2"] = float(score[1])
                        official_metrics["captioning_bleu3"] = float(score[2])
                        official_metrics["captioning_bleu4"] = float(score[3])
                    else:
                        official_metrics[f"captioning_{method.lower()}"] = float(score)
                official_metrics["official_caption_status"] = "COMPUTED"
            except ImportError:
                official_metrics["captioning_bleu1"] = None
                official_metrics["captioning_bleu2"] = None
                official_metrics["captioning_bleu3"] = None
                official_metrics["captioning_bleu4"] = None
                official_metrics["captioning_cider"] = None
                official_metrics["captioning_rouge_l"] = None
                official_metrics["official_caption_status"] = "METRIC_DEPENDENCY_UNAVAILABLE"
            except Exception as cap_err:
                official_metrics["captioning_bleu1"] = None
                official_metrics["captioning_bleu2"] = None
                official_metrics["captioning_bleu3"] = None
                official_metrics["captioning_bleu4"] = None
                official_metrics["captioning_cider"] = None
                official_metrics["captioning_rouge_l"] = None
                official_metrics["official_caption_status"] = f"METRIC_CALCULATION_ERROR: {str(cap_err)}"
        else:
            custom_metrics["captioning_samples_evaluated"] = 0

        # ── 3. Evaluate Grounding ────────────────────────────────────────────
        ref_data: List[Dict[str, Any]] = []
        if subset_samples and "referring" in subset_samples:
            ref_data = subset_samples["referring"]
        elif ref_file.exists():
            with open(ref_file, "r", encoding="utf-8") as f:
                ref_data = json.load(f)

        if ref_data:
            iou_scores: List[float] = []
            acc_05_count = 0
            acc_07_count = 0
            skipped_malformed_gt = 0
            skipped_malformed_pred = 0
            unsupported_box_count = 0

            # Determine whether model supports grounding predictions
            model_has_grounding = hasattr(model, "predict_grounding") or (
                hasattr(model, "run_inference") and hasattr(model, "grounding_coord_format")
            )

            for item in ref_data:
                gt_raw = item.get("ground_truth", item.get("bbox", ""))
                gt_box = parse_and_validate_bbox(gt_raw, coord_format="normalized_100")
                if gt_box is None:
                    skipped_malformed_gt += 1
                    iou_scores.append(0.0)
                    continue

                raw_pred: Any = None
                pred_coord_format = getattr(model, "grounding_coord_format", self.coord_format)

                if hasattr(model, "run_inference"):
                    inf_res = model.run_inference(
                        sample_id=str(item.get("id", item.get("sample_id", item.get("image_id")))),
                        image_id=str(item.get("image_id", "")),
                        task="grounding",
                        question=str(item.get("question", "")),
                        ground_truth=gt_raw,
                    )
                    raw_pred = inf_res.get("prediction")
                elif hasattr(model, "predict_grounding"):
                    try:
                        raw_pred = model.predict_grounding(item.get("image_id"), question=item.get("question"))
                    except TypeError:
                        raw_pred = model.predict_grounding(item.get("image_id"))

                if raw_pred is None or raw_pred == "":
                    # Empty or missing prediction
                    skipped_malformed_pred += 1
                    iou_scores.append(0.0)
                    continue

                if isinstance(raw_pred, str) and not re.findall(r'[-+]?\d+', raw_pred):
                    # Pure natural language spatial description with no coordinates
                    unsupported_box_count += 1
                    iou_scores.append(0.0)
                    continue

                # Parse and strictly validate predicted box
                pred_box = parse_and_validate_bbox(raw_pred, coord_format=pred_coord_format)

                if pred_box is None:
                    skipped_malformed_pred += 1
                    iou_scores.append(0.0)
                    continue

                iou = _compute_iou_official(gt_box, pred_box)
                iou_scores.append(iou)
                if iou >= 0.5:
                    acc_05_count += 1
                if iou >= 0.7:
                    acc_07_count += 1

            n = len(iou_scores)
            has_text_fallback = unsupported_box_count > 0 and (unsupported_box_count + skipped_malformed_pred == n)

            if not model_has_grounding or has_text_fallback:
                # Model outputs natural language descriptions or lacks grounding interface
                official_metrics["grounding_miou"] = None
                official_metrics["grounding_accuracy_0.5"] = None
                official_metrics["grounding_accuracy_0.7"] = None
                official_metrics["grounding_status"] = "UNSUPPORTED_BOUNDING_BOX"
                custom_metrics["custom_diagnostic_grounding_miou_computed"] = 0.0
                custom_metrics["grounding_miou"] = None
                custom_metrics["grounding_status"] = "UNSUPPORTED_BOUNDING_BOX"
            else:
                mean_iou = sum(iou_scores) / n if n > 0 else 0.0
                acc_05 = acc_05_count / n if n > 0 else 0.0
                acc_07 = acc_07_count / n if n > 0 else 0.0
                official_metrics["grounding_miou"] = mean_iou
                official_metrics["grounding_accuracy_0.5"] = acc_05
                official_metrics["grounding_accuracy_0.7"] = acc_07
                official_metrics["grounding_status"] = "COMPUTED"
                custom_metrics["custom_diagnostic_grounding_miou_computed"] = mean_iou
                custom_metrics["grounding_miou"] = mean_iou
                custom_metrics["grounding_status"] = "COMPUTED"

            custom_metrics["grounding_samples_evaluated"] = len(ref_data)
            custom_metrics["grounding_skipped_malformed_gt"] = skipped_malformed_gt
            custom_metrics["grounding_skipped_malformed_pred"] = skipped_malformed_pred
            custom_metrics["grounding_unsupported_box_count"] = unsupported_box_count
            total_samples += len(ref_data)
        else:
            custom_metrics["grounding_samples_evaluated"] = 0
            custom_metrics["grounding_status"] = "UNSUPPORTED_BOUNDING_BOX"
            custom_metrics["grounding_miou"] = None

        # ── Overall Status ───────────────────────────────────────────────────
        eval_status = "EVALUATION_SUCCESSFUL"
        if not self.enable_llm_fallback:
            eval_status = "OFFICIAL_VQA_PROTOCOL_IMPLEMENTED_LLM_FALLBACK_DISABLED"
        elif vqa_fallback_auth_error:
            eval_status = "LLM_FALLBACK_REQUIRES_AUTHENTICATION"

        # Explicit naming: distinguish pilot vs scaled
        subset_def = protocol_label or (
            f"VRSBench Pilot Evaluation ({total_samples} samples)"
            if total_samples <= 250
            else f"VRSBench Scaled Benchmark ({total_samples} samples)"
        )

        flat_metrics = {
            "vqa_accuracy": official_metrics.get("vqa_exact_match_accuracy"),
            "captioning_bleu4": official_metrics.get("captioning_bleu4"),
            "grounding_miou": official_metrics.get("grounding_miou"),
        }

        return EvaluationResult(
            dataset=self.dataset_name,
            dataset_version=self.dataset_version,
            split=split,
            official_split=True,
            num_samples=total_samples,
            subset_definition=subset_def,
            official_metrics=official_metrics,
            custom_diagnostic_metrics=custom_metrics,
            metrics=flat_metrics,
            model=getattr(model, "name", "SatQueryInferenceModel"),
            checkpoint=getattr(model, "checkpoint", None),
            inference_configuration={
                "eval_subset_size": total_samples,
                "llm_fallback_enabled": self.enable_llm_fallback,
                "llm_model": self.llm_model if self.enable_llm_fallback else None,
                "coord_format": self.coord_format,
            },
            status=eval_status,
            provenance_notes="Evaluated against author-verified VRSBench annotations (xiang709/VRSBench on Hugging Face).",
            failure_analysis=failures[:10],
        )
