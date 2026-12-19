# Original Protocol Implementation Audit (Phase 5.14E)

## 1. VQA Protocol
- **Filename**: `eval_fianl/eval_vqa_gpt.ipynb`
- **Function/Class**: Custom logic in cells. Uses `check_match_with_gpt(question, ground_truth, predicted)` and manual substring checks.
- **Metric Calculation**: 
  - `ground_truth` in `predicted`
  - Exact match for `"yes"`, `"no"`, or numbers 0-99.
  - LLM fallback using `gpt-4o-mini` with prompt: `"Question: {question}\nGround Truth Answer: {ground_truth}\nPredicted Answer: {predicted}\nDoes the predicted answer match the ground truth? Answer 1 for match and 0 for not match. Use semantic meaning not exact match. Synonyms are also treated as a match, e.g., football and soccer, playground and ground track field, building and rooftop, pond and swimming pool. Do not explain the reason.\n"`
- **Normalization**: `.lower()` on both strings.
- **Aggregation**: Overall accuracy, accuracy per question type.
- **Dependencies**: `openai`, `json`.
- **External API calls**: `client.chat.completions.create` to OpenAI endpoint.

## 2. Captioning Protocol
- **Filename**: `eval_fianl/compute_metrics.ipynb` and `geochat/eval/caption_eval/run_evaluations.py`
- **Function/Class**: Uses `vsubhashini/caption-eval` (a wrapper around `pycocoevalcap`).
- **Metric Calculation**: COCO Evaluation (BLEU, METEOR, ROUGE_L, CIDEr).
- **Normalization**: Standard COCO evaluation tokenization.
- **Aggregation**: Mean over dataset for each metric.
- **Dependencies**: `pycocoevalcap`.
- **External API calls**: None.

## 3. Grounding Protocol
- **Filename**: `eval_fianl/compute_metrics.ipynb`
- **Function/Class**: `bbox_overlaps` for oriented/polygon bounding boxes, and `computeIoU` (imported from `eval_utils.py` / `BboxToolkit`) for horizontal bounding boxes.
- **Metric Calculation**: Mathematical Intersection over Union.
- **Normalization**: Format is `[xmin, ymin, xmax, ymax]`.
- **Aggregation**: Mean IoU, Accuracy at IoU >= 0.5, Accuracy at IoU >= 0.7.
- **Dependencies**: `numpy`, `shapely`, `BboxToolkit`.
- **External API calls**: None.
