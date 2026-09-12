# Phase 5.14G — VRSBench Data Provisioning

## 1. Why This Acquisition Was Required
Phase 5.14F (Full Benchmark Execution) failed its mandatory pre-flight check because the VRSBench evaluation data was not physically present on disk. The dataset had only been conceptually referenced from the Hugging Face mirror in earlier phases. This phase physically acquires and verifies the authentic data.

## 2. Exact Source
- **Repository:** `xiang709/VRSBench`
- **URL:** https://huggingface.co/datasets/xiang709/VRSBench
- **Visibility:** Public, no authentication required
- **Revision:** `6cee2968fd752a6d51c6cb2d18dded2bc0baa218`

## 3. Exact Files Acquired

| Filename | Size | SHA256 (first 16 chars) |
|----------|------|------------------------|
| `VRSBench_EVAL_vqa.json` | 9,358,245 bytes | `4a797f5fc456331a...` |
| `VRSBench_EVAL_Cap.json` | 4,809,521 bytes | `d45fea7288bd7b24...` |
| `VRSBench_EVAL_referring.json` | 10,277,680 bytes | `fd63f7c6b77a158f...` |
| `Images_val.zip` | 3,792 MB | `67f99c1dd437fdab...` |

## 4. Archive Size
- **Images_val.zip:** 3,792 MB (3.98 GB nominal)
- Downloaded in 432 seconds unauthenticated.
- Extracted in 54 seconds.

## 5. Extracted Image Count
- **9,350 PNG files** extracted into `data/benchmarks/vrsbench/Images_val/`
- All files are `.png`, uniformly 512×512 pixels.

## 6. Annotation Counts

| File | Samples | Unique Image Refs |
|------|---------|------------------|
| `VRSBench_EVAL_vqa.json` | 37,409 | 9,349 |
| `VRSBench_EVAL_Cap.json` | 9,350 | 9,350 |
| `VRSBench_EVAL_referring.json` | 16,159 | 9,318 |
| **Total unique refs (union)** | — | **9,350** |

## 7. Cross-Reference Results
- **Total unique image references:** 9,350
- **Resolved:** 9,350 ✅
- **Missing:** 0 ✅

**All annotation image references resolve to actual downloaded files.**

## 8. Integrity Checks
- 187 images sampled (every 50th): **187 valid, 0 invalid**
- 0 suspicious synthetic or fixture filenames
- Grounding `ground_truth` format: `{<x1><y1><x2><y2>}` — all 16,159 records parseable
- `obj_corner` field also present as floating-point coordinates

> [!IMPORTANT]
> The grounding annotations encode bounding boxes as normalized integer strings in format `{<x1><y1><x2><y2>}` (values 0-100 representing percentages). The evaluator must parse this format, NOT treat it as raw pixel coordinates. `obj_corner` contains raw fractional coordinates as an alternative reference.

## 9. Provenance
- Written to: `data/benchmarks/vrsbench/provenance.json`
- `verification_status`: `VERIFIED`

## 10. Git Commit
- `478cd786fc5dfc0a3c2025e68f128ec6bc6fb712`

## 11. Limitations
- Images are unauthenticated downloads (HF rate limit applies). Setting `HF_TOKEN` would improve future re-download speed.
- Only 187/9,350 images were PIL-validated (sampling). A full validate pass would take ~15 min.
- Grounding evaluator must be updated to parse the `{<x1><y1><x2><y2>}` string format before Phase 5.14F can report official grounding scores.

## 12. Current Status
**PHASE 5.14F = READY_TO_RUN** (pending grounding format fix in evaluator)
