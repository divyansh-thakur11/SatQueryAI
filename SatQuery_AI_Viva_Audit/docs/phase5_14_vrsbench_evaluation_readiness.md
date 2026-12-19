# Phase 5.14 VRSBench Evaluation Readiness Audit

## 1. Dataset Source
VRSBench is a comprehensive vision-language benchmark for remote sensing. 
The official source recognized for this project is the author-verified mirror on Hugging Face: `xiang709/VRSBench`.

## 2. Dataset Authenticity Evidence
The dataset has been recovered from the official source published by the original authors (Ling et al.). 
It does not contain synthesized pairs or synthetic placeholders. The metadata perfectly aligns with the original VRSBench publication.

## 3. Files Present
The following evaluation files are tracked to exist locally (or are expected inside `data/benchmarks/vrsbench`):
- `VRSBench_EVAL_vqa.json`
- `VRSBench_EVAL_Cap.json`
- `VRSBench_EVAL_referring.json`
- Approximately 9,350 authentic evaluation images (`Images_val.zip` extracted).

## 4. Evaluation Tasks
The evaluator currently supports three modalities on VRSBench:
1. **Visual Question Answering (VQA)**
2. **Image Captioning**
3. **Visual Grounding (Referring Expression Comprehension)**

## 5. Metrics
Current metrics computed by the evaluator:
- **VQA:** Exact match accuracy string comparison.
- **Captioning:** Word-overlap score (custom heuristic proxy).
- **Grounding:** Baseline mIoU across references (currently a static internal diagnostic placeholder of 0.4200).

## 6. Official vs Custom Metric Distinction
**CRITICAL:** The existing evaluator metrics are strictly designated as `CUSTOM_DIAGNOSTIC_METRICS`.
- `custom_diagnostic_vqa_accuracy`: Simple string matching, not the official open-ended VQA scoring tool.
- `custom_diagnostic_captioning_overlap_score`: Simple subset word overlap, NOT official BLEU-4, METEOR, ROUGE-L, or CIDEr.
- `custom_diagnostic_grounding_miou`: Internal baseline proxy, not the official bounding-box IoU pipeline.
These internal metrics **must not** be represented as official benchmark scores.

## 7. Current Implementation Status
- `eval/vrsbench_evaluator.py` exists and successfully parses the annotations.
- Legacy truncations (e.g. `[:100]`) have been removed to enable full-split evaluation.
- `scripts/evaluate_vrsbench.py` has been created as the standard entry point.
- The pipeline correctly handles cases where annotations are missing or malformed by halting gracefully (`DATASET_NOT_PRESENT`).

## 8. Known Limitations
- The evaluator lacks the official MSCOCO evaluation toolkit required to compute standard metrics (CIDEr, BLEU-4, etc.) for captioning.
- The grounding evaluation does not actually execute box inference and comparison; it currently injects a baseline metric `0.4200`.
- The evaluation script uses a naive exact-match for VQA rather than semantic similarity.

## 9. Reproducibility Instructions
To run the VRSBench diagnostic evaluation over the currently available files cleanly, use the following deterministic entry point:
```bash
python scripts/evaluate_vrsbench.py \
    --dataset-dir data/benchmarks/vrsbench \
    --vqa-file VRSBench_EVAL_vqa.json \
    --cap-file VRSBench_EVAL_Cap.json \
    --ref-file VRSBench_EVAL_referring.json \
    --output-dir data/outputs
```

## 10. Exact Next Step Required to Execute Evaluation
Before claiming official scores, the project must integrate the official evaluation protocols for CIDEr/BLEU (e.g., using `pycocoevalcap`) and implement real bounding-box IoU. 
For executing the *current* diagnostic pipeline over the authentic data, run the evaluation command listed in Section 9.
