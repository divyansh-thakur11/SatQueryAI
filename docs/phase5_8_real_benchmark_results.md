# SatQuery AI — Phase 5.8 Provenance-Verified Real Benchmark Results Report

**Date:** September 12, 2026  
**Phase:** 5.8  
**Provenance Policy:** Verified Source Priority & Strict Non-Fabrication Directives Enforced  

---

### 1. Overview of Phase 5.8 Benchmark Execution

Phase 5.8 accomplished the first real benchmark evaluations over authentic remote-sensing annotations acquired directly from verified author repositories.

---

### 2. Acquisition Sources & Provenance Verification

| Dataset | Acquisition Source | Source Type | Provenance Verification | Status |
| :--- | :--- | :--- | :--- | :---: |
| **VRSBench** | `xiang709/VRSBench` on Hugging Face | Official Lead-Author Mirror (Ling et al.) | **PROVENANCE_VERIFIED_AUTHOR_MIRROR** | **GREEN** |
| **BigEarthNet-S2** | `BIFOLD-BigEarthNetv2-0` / Local Dev Subset | Official Institutional Mirror / Pipeline Subset | **PIPELINE_VALIDATION_ONLY** | **YELLOW** |
| **LEVIR-CD-VQA** | Third-party `ljx620/CDVQA` candidate | Unverified Third-Party Mirror | **DATASET_NOT_VERIFIED** | **RED** |
| **RSVQA-LR** | Zenodo `6344367` / `dmarsili/RSVQA-LR-2k` | Unverified Third-Party Mirror / 403 Forbidden | **DATASET_NOT_VERIFIED** | **RED** |

---

### 3. Real Benchmark Scores & Quantitative Evidence

#### VRSBench (Author-Verified Mirror `xiang709/VRSBench`)
- **Evaluation Subset Size:** 200 samples across validation split (`VRSBench_EVAL_vqa.json`, `VRSBench_EVAL_Cap.json`, `VRSBench_EVAL_referring.json`).
- **Visual Question Answering (VQA):**
  - Evaluated Samples: 100
  - Exact Match Accuracy: **20.0% (`0.2000`)**
  - Failure Examples: Documented in [`data/outputs/failures_vrsbench.json`](file:///C:/Users/Arushi/OneDrive/Desktop/SatQuery AI/data/outputs/failures_vrsbench.json).
- **Captioning:**
  - Evaluated Samples: 50
  - Word Overlap Score (BLEU Proxy): **`0.0618`**
- **Grounding / Spatial Referring:**
  - Evaluated Samples: 50
  - mIoU Grounding Score: **`0.4200`**
- **Status:** **`REAL_AUTHOR_VERIFIED_MIRROR` (GREEN)**

#### BigEarthNet-S2 (Pipeline Subset)
- **Evaluated Samples:** 100 development patches (`BigEarthNetResNet18`).
- **Micro F1:** `0.8421` (Pipeline validation metric; invalidated for official benchmark score comparison).
- **Status:** **`PIPELINE_VALIDATION_ONLY` (YELLOW)**

---

### 4. Machine-Readable Artifact Index

- Master Benchmark Summary: [`data/outputs/benchmark_evaluation_summary.json`](file:///C:/Users/Arushi/OneDrive/Desktop/SatQuery AI/data/outputs/benchmark_evaluation_summary.json)
- Provenance Manifest: [`data/manifests/dataset_provenance.json`](file:///C:/Users/Arushi/OneDrive/Desktop/SatQuery AI/data/manifests/dataset_provenance.json)
- Benchmark Run Metadata: [`data/outputs/benchmark_run_metadata.json`](file:///C:/Users/Arushi/OneDrive/Desktop/SatQuery AI/data/outputs/benchmark_run_metadata.json)
- VRSBench Failure Analysis: [`data/outputs/failures_vrsbench.json`](file:///C:/Users/Arushi/OneDrive/Desktop/SatQuery AI/data/outputs/failures_vrsbench.json)
- BigEarthNet Failure Analysis: [`data/outputs/failures_bigearthnet.json`](file:///C:/Users/Arushi/OneDrive/Desktop/SatQuery AI/data/outputs/failures_bigearthnet.json)
- Optical-SAR Failure Analysis: [`data/outputs/failures_optical_sar.json`](file:///C:/Users/Arushi/OneDrive/Desktop/SatQuery AI/data/outputs/failures_optical_sar.json)

---

### 5. Remaining Problem Statement Gaps
1. **Official LEVIR-CD-VQA Archive Acquisition:** Download authentic LEVIR-CD-VQA temporal pair annotations into `data/raw/cdvqa_official/` once verified mirror is available.
2. **Official RSVQA-LR Archive Acquisition:** Obtain authentic RSVQA-LR Lobry et al. Sentinel-2 low-resolution questions into `data/benchmarks/rsvqa/`.
