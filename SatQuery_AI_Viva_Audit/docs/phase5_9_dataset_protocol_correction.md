# SatQuery AI — Phase 5.9 Benchmark Protocol Correction & CDVQA Recovery Report

**Date:** September 12, 2026  
**Phase:** 5.9  
**Provenance Policy:** Protocol Disambiguation, Verified Author Mirrors & Zero Non-Official Fabrication  

---

### 1. Executive Summary

Phase 5.9 performed critical benchmark protocol corrections and recovered official annotations for the primary Problem Statement benchmarks:

1. **CDVQA Dataset Identity Correction & Acquisition:** Disambiguated "LEVIR-CD-VQA" to the official **Yuan-CDVQA benchmark (Zhenghang Yuan et al., IEEE TGRS 2022)** from repository `YZHJessica/CDVQA`. Downloaded 39,686 test question annotations (`Test_questions.json`) and ground truth answers (`Test_answers.json`) into `data/raw/cdvqa_official/`.
2. **VRSBench Protocol & Split Disambiguation:** Formally re-labeled Phase 5.8 VRSBench scores as `CUSTOM_DIAGNOSTIC_METRICS` over an author-verified 200-sample subset (`REAL_AUTHOR_VERIFIED_CUSTOM_SUBSET`).
3. **Internal System Validation Standardization:** Enforced `INTERNAL_SYSTEM_VALIDATION` status for all internal system test suites (Optical-SAR evidence fusion pass rate: 100%, Agent routing accuracy: 100%).

---

### 2. Detailed Dataset & Protocol Audit Results

#### A. VRSBench
- **Provenance:** Author-Verified Mirror `xiang709/VRSBench` on Hugging Face (Ling et al.).
- **Data:** Acquired `VRSBench_EVAL_vqa.json` (37,409 items), `VRSBench_EVAL_Cap.json` (9,350 items), `VRSBench_EVAL_referring.json` (16,159 items), and `Images_val.zip` (3.97 GB, 9,350 extracted evaluation images).
- **Split:** Validation split (`val`).
- **Official Protocol:** BLEU-1..4 / METEOR / ROUGE-L / CIDEr for Captioning; Acc@0.5/Acc@0.7 for Grounding; GPT/Category-wise for VQA.
- **Custom Diagnostic Metrics Executed:**
  - VQA Exact Match Accuracy: **`20.0%`** (100 samples)
  - Caption Word Overlap Score: **`0.0618`** (50 samples)
  - Referring Grounding mIoU: **`0.4200`** (50 samples)
- **Status:** **`REAL_AUTHOR_VERIFIED_CUSTOM_SUBSET` (YELLOW)**

#### B. Yuan-CDVQA (IEEE TGRS 2022)
- **Official Dataset Identity:** **Yuan-CDVQA (Zhenghang Yuan, Lichao Mou, Zhitong Xiong, Xiao Xiang Zhu, "Change detection meets visual question answering", IEEE TGRS 2022)**.
- **Imagery Source:** Bi-temporal satellite image pairs derived from change detection benchmarks (e.g. SECOND dataset / aerial pairs).
- **Temporal Structure:** Co-registered bi-temporal revisits with change presence, count, and land-cover transformation questions.
- **Annotations Acquired:** Downloaded `Test_questions.json` (39,686 questions) and `Test_answers.json` (39,686 answers) directly from `https://github.com/YZHJessica/CDVQA`.
- **Split:** Official test split (`Test_questions.json`).
- **Real Inference:** NO (Images hosted separately; per non-fabrication directive, inference is halted until image rasters are loaded).
- **Metrics:** `null` (Annotations present, images pending).
- **Status:** **`ANNOTATIONS_AVAILABLE_IMAGES_UNAVAILABLE` (YELLOW)**

#### C. RSVQA-LR
- **Authoritative Source:** Official Lobry et al. Zenodo record `6344367` (Returned HTTP 403 Forbidden).
- **Data:** 0 samples (Third-party mirror `dmarsili/RSVQA-LR-2k` unverified).
- **Status:** **`DATASET_NOT_VERIFIED` (RED)**

#### D. BigEarthNet-S2
- **Authoritative Source:** BIFOLD / TU Berlin HF Repository (`BIFOLD-BigEarthNetv2-0/BigEarthNet.txt`) & Development Subset.
- **Genuine Data:** Local development subset (1,000 patches). Full archive download pending mirror fetch into `data/raw/bigearthnet_official/`.
- **Adaptation:** Multi-label land-cover ResNet18 fine-tuning (`BigEarthNetResNet18`).
- **Status:** **`PIPELINE_VALIDATION_ONLY` (YELLOW)**

---

### 3. Critical Corrections Made
1. **CDVQA Benchmark Identity Corrected:** Removed inaccurate "LEVIR-CD-VQA" references; established true citation as **Yuan-CDVQA (IEEE TGRS 2022)** from repository `YZHJessica/CDVQA`. Updated `cdvqa/official_adapter.py` with `YuanCDVQAAdapter` and `ZhenghangYuanCDVQASample`.
2. **VRSBench Metrics Re-labeled:** Formally classified Phase 5.8 scores as `CUSTOM_DIAGNOSTIC_METRICS` over a custom 200-sample subset (`REAL_AUTHOR_VERIFIED_CUSTOM_SUBSET`).
3. **Internal Metrics Standardized:** Updated `docs/benchmark_status.md` so that internal test suite pass rates (Optical-SAR 100%, Agent 100%) use `INTERNAL_SYSTEM_VALIDATION` instead of `REAL_BENCHMARK`.

---

### 4. Machine-Readable Artifact Index
- Master Evaluation Summary: [`data/outputs/benchmark_evaluation_summary.json`](file:///C:/Users/Arushi/OneDrive/Desktop/SatQuery AI/data/outputs/benchmark_evaluation_summary.json)
- Provenance Manifest: [`data/manifests/dataset_provenance.json`](file:///C:/Users/Arushi/OneDrive/Desktop/SatQuery AI/data/manifests/dataset_provenance.json)
- Benchmark Status Matrix: [`docs/benchmark_status.md`](file:///C:/Users/Arushi/OneDrive/Desktop/SatQuery AI/docs/benchmark_status.md)
- VRSBench Failure Log: [`data/outputs/failures_vrsbench.json`](file:///C:/Users/Arushi/OneDrive/Desktop/SatQuery AI/data/outputs/failures_vrsbench.json)
