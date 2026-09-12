# Phase 5.14C VRSBench Official Evaluator Implementation

## 1. Dataset Provenance
- **Dataset:** VRSBench (Vision-Remote Sensing Benchmark)
- **Source:** Author-Verified Mirror on Hugging Face (`xiang709/VRSBench`)
- **Status:** Expected location at `data/benchmarks/vrsbench/`
- **Authenticity:** No synthetic substitutions. Zero EuroSAT contamination.

## 2. Official Evaluation Protocol Sources
**UPDATE (Phase 5.14D):** The authoritative protocol has been successfully recovered from the original VRSBench paper and the authors' official repository ([lx709/VRSBench](https://github.com/lx709/VRSBench)). The protocol status is now `OFFICIAL_PROTOCOL_VERIFIED` for all tasks (VQA, Captioning, Grounding).

For a detailed breakdown of the original implementation compared to the current diagnostic logic, see:
[phase5_14d_vrsbench_protocol_comparison.md](file:///C:/Users/mishr/.vscode/SatQueryAI/docs/phase5_14d_vrsbench_protocol_comparison.md)

*Note: The current evaluator implementation still uses the custom diagnostic metrics until the official protocols are fully implemented in the next phase.*

## 3. VQA Implementation
- **Official Metric (`vqa_accuracy`):** `OFFICIAL_PROTOCOL_UNVERIFIED`
- **Diagnostic Implementation (`custom_diagnostic_vqa_accuracy`):** Added a deterministic, robust string-matching implementation that accounts for common VQA evaluation pitfalls:
  - Strips leading/trailing whitespace
  - Strips all non-alphanumeric characters (punctuation)
  - Lowercases both prediction and target
  - Explicitly handles empty/malformed answers gracefully.

## 4. Caption Implementation
- **Official Metrics (`captioning_bleu4`, `captioning_cider`):** `OFFICIAL_PROTOCOL_UNVERIFIED`. We deliberately halted the implementation of `pycocoevalcap` or other heavy COCO dependencies because we could not strictly verify the protocol from authoritative sources.
- **Diagnostic Implementation (`custom_diagnostic_captioning_overlap_score`):** Preserved a simple reference word intersection heuristic.

## 5. Grounding Implementation
- **Official Metric (`grounding_miou`):** `OFFICIAL_PROTOCOL_UNVERIFIED`
- **Diagnostic Implementation (`custom_diagnostic_grounding_miou_computed`):** Implemented genuine mathematical Intersection over Union (IoU) directly from coordinates:
  - Validates coordinate bounds.
  - Ensures robust zero-area and non-overlapping box handling.
  - Aggregates over the dataset smoothly.
  - Retained the legacy static `0.4200` purely as a historical diagnostic marker (`custom_diagnostic_grounding_miou`).

## 6. Official vs Diagnostic Metrics
A strict JSON schema separation has been implemented in `eval/common.py`:
```json
{
  "official_metrics": {
    "vqa_accuracy": "OFFICIAL_PROTOCOL_UNVERIFIED",
    "captioning_bleu4": "OFFICIAL_PROTOCOL_UNVERIFIED",
    "captioning_cider": "OFFICIAL_PROTOCOL_UNVERIFIED",
    "grounding_miou": "OFFICIAL_PROTOCOL_UNVERIFIED"
  },
  "custom_diagnostic_metrics": {
    "custom_diagnostic_vqa_accuracy": 0.0,
    "custom_diagnostic_captioning_overlap_score": 0.0,
    "custom_diagnostic_grounding_miou_computed": 0.0
  }
}
```

## 7. Dependencies
- No new heavy dependencies (`pycocoevalcap` or NLP toolkits) were introduced.
- Relies only on standard Python `json` and coordinate math.

## 8. Sanity-Test Results
- **Status:** `EVALUATOR_SANITY_CHECK` executed via local mock injections.
- **Result:** JSON parsing, VQA normalization, mathematical IoU computation, and the new strict separation schema all functioned correctly without crashing.

## 9. Reproducibility Command
For full evaluation when authorized:
```bash
python scripts/evaluate_vrsbench.py \
    --dataset-dir data/benchmarks/vrsbench \
    --vqa-file VRSBench_EVAL_vqa.json \
    --cap-file VRSBench_EVAL_Cap.json \
    --ref-file VRSBench_EVAL_referring.json \
    --output-dir data/outputs
```

## 10. Known Limitations
- The project still lacks the official paper/codebase to implement the true official metrics (e.g., standard NLP scoring).
- VQA currently assumes a single ground truth answer string rather than a list of references.

## 11. Benchmark Execution Status
**`EVALUATOR_IMPLEMENTED_NOT_EXECUTED`**
The full benchmark over the ~9,350 authentic images was completely prevented from running, strictly adhering to instructions.
