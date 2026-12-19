# VRSBench Official Protocol Comparison

This document compares the authoritative evaluation protocol for VRSBench against the current SatQuery AI implementation.

## Authoritative Sources
- **Paper**: *VRSBench: A Versatile Vision-Language Benchmark Dataset for Remote Sensing Image Understanding* (Xiang Li, Jian Ding, Mohamed Elhoseiny, NeurIPS 2024 Dataset and Benchmark Track). arXiv:2406.12384
- **Official Repository**: [lx709/VRSBench](https://github.com/lx709/VRSBench)
- **Evaluation Source**: [lx709/VRSBench/eval_fianl](https://github.com/lx709/VRSBench/tree/main/eval_fianl)

## Protocol Comparison

| Task | Official Protocol | Current SatQuery Implementation | Match? | Required Change |
|------|-------------------|--------------------------------|--------|-----------------|
| **VQA** | - **Normalization**: Lowercase only.<br>- **Matching**: Substring match (`gt in pred`), EXCEPT for yes/no/0-99 which require exact match.<br>- **Fallback**: GPT-4o-mini semantic matching if the above rules fail.<br>- **Metric**: Overall Accuracy & Accuracy per question type. | - **Normalization**: Lowercase, strip punctuation, collapse whitespace.<br>- **Matching**: Exact string match only.<br>- **Fallback**: None. | **NO** | Update normalizer to lowercase only. Implement the substring matching rule with exceptions for yes/no/digits. Implement an LLM fallback or a placeholder indicating LLM evaluation is required. |
| **Captioning** | - **Evaluator**: `vsubhashini/caption-eval` package.<br>- **Metrics**: Standard COCO metrics (BLEU, METEOR, ROUGE_L, CIDEr).<br>- **Aggregation**: Averaged over the dataset. | - **Evaluator**: Custom token-overlap heuristic.<br>- **Metrics**: Word overlap score. | **NO** | Replace overlap heuristic with standard COCO metrics (e.g. `pycocoevalcap` or equivalent implementation) to compute BLEU, CIDEr, etc. |
| **Grounding** | - **Format**: `[xmin, ymin, xmax, ymax]`<br>- **IoU Formula**: Intersection area / (Area1 + Area2 - Intersection).<br>- **Metrics**: Accuracy at IoU $\ge$ 0.5, Accuracy at IoU $\ge$ 0.7, and mean IoU. | - **Format**: `[xmin, ymin, xmax, ymax]`<br>- **IoU Formula**: Mathematically equivalent IoU.<br>- **Metrics**: Only computes mean IoU (mIoU). | **NO** | Implement Accuracy at IoU $\ge$ 0.5 (Acc@0.5) as the primary evaluation metric alongside mIoU. |

## Protocol Confidence

Based on the discovery of the original authors' evaluation code:
- **VQA**: `OFFICIAL_PROTOCOL_VERIFIED`
- **Captioning**: `OFFICIAL_PROTOCOL_VERIFIED`
- **Grounding**: `OFFICIAL_PROTOCOL_VERIFIED`
