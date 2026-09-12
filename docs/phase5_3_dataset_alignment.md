# SATQUERY AI — PHASE 5.3
# PROBLEM STATEMENT DATASET ALIGNMENT, ACQUISITION & INTEGRATION PLAN

**Date:** September 12, 2026  
**Auditor:** Antigravity AI (Pair Programming Assistant)  
**Scope:** Dataset forensics, Problem Statement (PS) dataset mapping, acquisition plan, scientific validity classification, and migration strategy for BigEarthNet, VRSBench, RSVQA, CDVQA, and ISRO/SAC datasets.  
**Constraint:** Planning and dataset alignment phase only. No model training, no synthetic replacements, no invalid dataset claims.

---

## 1. EXECUTIVE SUMMARY & FINAL VERDICT

| Dimension | Status / Verdict | Explanation |
| :--- | :--- | :--- |
| **FINAL OVERALL VERDICT** | **`YELLOW`** | Dataset roles and technical migration paths are fully specified and aligned with Problem Statement requirements. Public datasets (BigEarthNet, VRSBench, RSVQA, official CDVQA) are ready for acquisition, while EuroSAT synthetic pairing is formally re-classified. |
| **BIGEARTHNET ALIGNMENT** | **`PLANNED`** | Targeted for primary remote-sensing visual adaptation (Requirement #1) using a 10,000-patch development subset of BigEarthNet-S2. |
| **VRSBENCH ALIGNMENT** | **`PLANNED`** | Mapped directly to single-image evaluation tasks: SatQuery `CAPTIONING` (BLEU-4/CIDEr), `GROUNDING` (mIoU), and `VQA` (Exact Match). |
| **RSVQA ALIGNMENT** | **`PLANNED`** | RSVQA-LR (Sentinel-2 low-resolution) selected as the primary spaceborne VQA benchmark. |
| **CDVQA ALIGNMENT** | **`MIGRATION PLANNED`** | EuroSAT synthetic pairs re-classified as visual RS encoder adaptation. Migration path established to official LEVIR-CD-VQA authentic temporal revisit dataset. |
| **ISRO / SAC CONTRACT** | **`SPECIFIED`** | Data contract established for pre-georeferenced, co-registered Cartosat-2S (optical) + RISAT (SAR) GeoTIFF pairs. Marked as `FINAL EVALUATION ONLY`. |

---

## 2. CURRENT DATASET INVENTORY

Automated filesystem scan of `data/`, `models/`, `eval/`, and `scratch/`:

| Dataset Name | Actual File Path | File Count | Image Count | Annotations | Format | Split Structure | Status / Role in Repository |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **EuroSAT Sentinel-2** | `data/raw/eurosat/eurosat/2750/` | 27,000 | 27,000 | 10 Class Labels | JPEG (64x64, 10m) | 10 Class Folders | **PRESENT.** Used to fine-tune `cdvqa_resnet18_best.pt` visual encoder. |
| **EuroSAT CDVQA (Synthetic)** | `data/raw/cdvqa/` | 4 JSON files | 600 references | 300 Q&A pairs | JSON (`train.json`, `val.json`, `test.json`) | Train (210), Val (45), Test (45) | **PRESENT.** Synthetic patch pairs created from EuroSAT. Re-classified as baseline. |
| **LEVIR-CD** | `data/raw/levir_cd/` | 1 `.gitkeep` | 0 | 0 | Directory only | None | **DIRECTORY ONLY.** Pretrained weights `best_ckpt.pt` used by ChangeFormer. |
| **BigEarthNet** | `data/raw/bigearthnet/` | 0 | 0 | 0 | N/A | None | **NOT PRESENT.** Required for PS Requirement #1. |
| **VRSBench** | `data/raw/vrsbench/` | 0 | 0 | 0 | N/A | None | **NOT PRESENT.** Required for Single-Image benchmark. |
| **RSVQA** | `data/raw/rsvqa/` | 0 | 0 | 0 | N/A | None | **NOT PRESENT.** Required for Single-Image VQA benchmark. |
| **Official CDVQA** | `data/raw/cdvqa_official/` | 0 | 0 | 0 | N/A | None | **NOT PRESENT.** Required for Multitemporal Change-VQA benchmark. |
| **ISRO / SAC Set** | `data/raw/isro_sac/` | 0 | 0 | 0 | N/A | None | **NOT PRESENT.** Final evaluation dataset (handover at evaluation time). |

---

## 3. BIGEARTHNET ALIGNMENT

The problem statement explicitly specifies:
> *"At least one visual or vision-language component must be fine-tuned or otherwise adapted using BigEarthNet.txt or any open-source training data."*

### Detailed Technical Analysis
1. **BigEarthNet Files:** BigEarthNet (Sumbul et al.) consists of 590,326 Sentinel-2 (S2) and Sentinel-1 (S1) image patches across 43 (or 19 condensed) CORINE Land Cover multi-label classes.
2. **"BigEarthNet.txt" Context:** `BigEarthNet.txt` in the problem statement refers to the official BigEarthNet split and patch list file (or metadata release) detailing the patch names and land-cover class vectors.
3. **GeoTIFF Availability:** BigEarthNet-S2 provides 12 spectral bands as GeoTIFF files at 10m, 20m, and 60m spatial resolutions. BigEarthNet-S1 provides dual-pol (VV, VH) Sentinel-1 SAR GeoTIFFs.
4. **Acquisition Metadata:** Embedded in patch folder naming (e.g., `S2A_MSIL2A_20170812T102021_...`).
5. **Sentinel-1 + Sentinel-2 Pairs:** BigEarthNet-MM provides co-registered S1 SAR + S2 Optical patches over the same geographical footprint.
6. **Licensing:** CC BY 4.0 Open Data.

### Proposed Directory Layout
```
data/raw/bigearthnet/
├── BigEarthNet.txt                  # Patch list & metadata splits
├── metadata.json                    # Class mappings & band specifications
└── patches/
    ├── S2A_MSIL2A_20170812T102021_.../ # Sentinel-2 GeoTIFF bands (B01-B12)
    └── S1A_IW_GRDH_1SDV_20170812_.../  # Sentinel-1 SAR GeoTIFF bands (VV, VH)
```

---

## 4. VRSBENCH ALIGNMENT

VRSBench (Vision-Remote Sensing Benchmark, 2024) is designed specifically for evaluating remote-sensing VQA, captioning, and visual grounding.

### Schema & Mapping Matrix
* **Image Format:** High-resolution optical satellite imagery (PNG/JPEG, 512x512).
* **Annotation Format:** JSON formatted dictionary.

```
VRSBench Captions   ──► SatQuery CAPTIONING Task  ──► Evaluation: BLEU-4, CIDEr, ROUGE-L
VRSBench Grounding  ──► SatQuery GROUNDING Task   ──► Evaluation: mIoU, Precision@0.5 IoU
VRSBench VQA        ──► SatQuery VQA Task         ──► Evaluation: Exact Match Accuracy
```

### Proposed Evaluator Layout
```
eval/vrsbench/
├── eval_vrsbench.py                 # Unified VRSBench benchmark evaluator
├── metrics.py                        # BLEU-4, CIDEr, mIoU, Exact Match metrics
└── vrsbench_test_subset.json        # Test evaluation split
```

---

## 5. RSVQA ALIGNMENT

### Variant Selection & Distinction
* **RSVQA-LR (Low Resolution):** Built on Sentinel-2 10m imagery (256x256 patches). Includes 77,000+ QA pairs across Count, Presence, Comparison, and Land Cover questions.
* **RSVQA-HR (High Resolution):** Built on aerial imagery (15cm-1m resolution). Includes 1M+ QA pairs.

**Selected Target:** **RSVQA-LR** is selected as the primary spaceborne Sentinel-2 VQA benchmark, aligning directly with SatQuery AI's optical Sentinel-2 capabilities.

---

## 6. OFFICIAL CDVQA ALIGNMENT & MIGRATION PLAN

Phase 5.1 established that the existing EuroSAT CDVQA dataset (`data/raw/cdvqa/`) consists of synthetic patch pairs created from single-timestamp EuroSAT patches.

### Official CDVQA Benchmark (LEVIR-CD-VQA)
* **Underlying Imagery:** Authentic bi-temporal satellite revisits ($T_1, T_2$) captured over the exact same geographic coordinates at different acquisition dates.
* **Annotations:** Human-verified change VQA pairs (e.g., *"Did building coverage expand between T1 and T2?"*, *"What land transformation occurred?"*).

### Concrete Migration Plan

```
CURRENT STATE (Baseline)
EuroSAT Synthetic CDVQA (data/raw/cdvqa/)
  └─► Re-classify as `data/interim/eurosat_synthetic_cdvqa/` (used for ResNet18 visual encoder pre-training)

TARGET STATE (Official Alignment)
Official CDVQA / LEVIR-CD-VQA (data/raw/cdvqa_official/)
  └─► Download authentic T1, T2 temporal image pairs + genuine change Q&A annotations
  └─► Update `cdvqa/dataset.py` and `ChangeVQASpecialist` to ingest authentic temporal pairs
```

---

## 7. ISRO / SAC DATA CONTRACT

The problem statement specifies that the final evaluation set contains pre-georeferenced and co-registered Cartosat-2S optical and RISAT SAR image pairs.

### System Input Contract

```json
{
  "optical_asset": {
    "format": "GeoTIFF (.tif / .tiff)",
    "modality": "OPTICAL",
    "sensor": "Cartosat-2S",
    "bands": ["Red", "Green", "Blue", "PAN"],
    "required_metadata": ["crs", "transform", "bounds"]
  },
  "sar_asset": {
    "format": "GeoTIFF (.tif / .tiff)",
    "modality": "SAR",
    "sensor": "RISAT-1 / RISAT-1A",
    "polarizations": ["VV", "VH"],
    "required_metadata": ["crs", "transform", "bounds"]
  },
  "spatial_alignment": {
    "co_registered": true,
    "min_spatial_overlap_pct": 95.0,
    "reprojection_handler": "ReprojectionPolicy.align_rasters()"
  }
}
```

* **Availability Status:** `NOT AVAILABLE / FINAL EVALUATION ONLY` (Handed over at evaluation time).

---

## 8. DATASET → SATQUERY TASK MATRIX

| Dataset | Role in PS | SatQuery Task | Input Modality / Type | Expected Output | Current Local Support | Missing Component | Priority |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **BigEarthNet-S2** | RS Visual Adaptation | `LAND_COVER_CLASSIFICATION` / `GENERAL_ANALYSIS` | Sentinel-2 Multi-band | Multi-label Land Cover / Visual Feature Representation | EuroSAT fine-tuning used as visual proxy | BigEarthNet.txt split & 10k patch dev subset | **P0** |
| **VRSBench-captioning** | Benchmark Evaluation | `CAPTIONING` | High-Res Optical Single Image | Scene Description Text | Gemini API call ready | VRSBench caption test split & CIDEr evaluator | **P1** |
| **VRSBench-grounding** | Benchmark Evaluation | `GROUNDING` | High-Res Optical Single Image | Bounding Box `[xmin, ymin, xmax, ymax]` | Grounding task routed | VRSBench grounding split & mIoU evaluator | **P1** |
| **VRSBench-VQA** | Benchmark Evaluation | `VQA` | High-Res Optical Single Image | VQA Text Answer | Gemini API call ready | VRSBench VQA test split & Accuracy evaluator | **P1** |
| **RSVQA-LR** | Benchmark Evaluation | `VQA` | Sentinel-2 Optical Single Image | VQA Text Answer (Count, Presence, Type) | Gemini API call ready | RSVQA-LR test split & Accuracy evaluator | **P1** |
| **Official CDVQA** | Multitemporal Change Evaluation | `CHANGE_VQA` | Authentic $T_1, T_2$ Temporal Image Pair | Change VQA Text Answer | Synthetic EuroSAT pairs used | LEVIR-CD-VQA authentic temporal image pairs & Q&A | **P0** |
| **ISRO/SAC Cartosat+RISAT** | Final Evaluation | `OPTICAL_SAR_ANALYSIS` | Co-registered Cartosat-2S Optical + RISAT SAR | Joint Multimodal Evidence & Answer | Geospatial validator ready | Handed over at evaluation; `OpticalSARSpecialist` code | **P0** |

---

## 9. DATASET ACQUISITION PLAN

| Dataset | Official Source | Download Method | Approx Size | License | Dev Subset | Full Eval Subset | Storage Target Path |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **BigEarthNet-S2** | TU Berlin (`bigearth.net`) | Direct HTTP / Script | ~32 GB (Full) / ~1.5 GB (10k dev) | CC BY 4.0 | 10,000 patches | 590,326 patches | `data/raw/bigearthnet/` |
| **VRSBench** | HuggingFace Hub (`VRSBench`) | HuggingFace `datasets` API | ~4.5 GB | MIT / Open | 500 images | 2,000 test images | `data/raw/vrsbench/` |
| **RSVQA-LR** | Zenodo (`rsvqa.zenodo.org`) | Direct ZIP Download | ~1.2 GB | CC BY 4.0 | 1,000 pairs | 10,000 test pairs | `data/raw/rsvqa_lr/` |
| **Official CDVQA** | GitHub (`LEVIR-CD-VQA`) | GitHub / OpenDrive | ~2.8 GB | Research Only | 200 pairs | 1,500 test pairs | `data/raw/cdvqa_official/` |
| **ISRO/SAC Set** | ISRO / SAC Evaluation Portal | Direct handover | Restricted | Proprietary | N/A | Full evaluation set | `data/raw/isro_sac/` (Evaluation time) |

---

## 10. SCIENTIFIC VALIDITY CLASSIFICATION

1. **EuroSAT Baseline Dataset:**  
   *Classification:* **`REAL IMAGE SOURCE` + `SYNTHETIC PAIRING` + `SYNTHETIC Q&A`**  
   *Rule:* Must NOT be described as "bi-temporal CDVQA". Must be described as "EuroSAT Sentinel-2 visual encoder adaptation dataset".
2. **BigEarthNet:**  
   *Classification:* **`REAL BENCHMARK DATASET`** (Authentic Sentinel-2 & Sentinel-1 multispectral satellite imagery).
3. **VRSBench & RSVQA:**  
   *Classification:* **`REAL BENCHMARK DATASET`** (Authentic optical VQA, captioning, and grounding benchmarks).
4. **Official CDVQA (LEVIR-CD-VQA):**  
   *Classification:* **`REAL TEMPORAL BENCHMARK DATASET`** (Authentic bi-temporal satellite revisits).
5. **ISRO / SAC Cartosat-2S + RISAT:**  
   *Classification:* **`HIDDEN EVALUATION DATASET`** (Unseen benchmark for final competition evaluation).

---

## 11. IMPLEMENTATION PRIORITIES & RISKS

### Priority Order
1. **[P0] BigEarthNet-S2 10k Development Subset Acquisition:** Establishes official Requirement #1 remote-sensing visual adaptation.
2. **[P0] Official CDVQA (LEVIR-CD-VQA) Dataset Migration:** Replaces EuroSAT synthetic pairs with authentic temporal revisits.
3. **[P0] Optical-SAR Specialist Registration:** Enables end-to-end Optical + SAR joint reasoning before ISRO/SAC evaluation handover.
4. **[P1] VRSBench & RSVQA Benchmark Evaluators:** Provides reproducible BLEU-4, CIDEr, mIoU, and VQA accuracy reporting.

### Risk & Licensing Mitigation
* **Storage Cap:** Download only development subsets (~1-2 GB each) during development to avoid disk exhaustion.
* **Licensing Compliance:** All datasets (BigEarthNet, VRSBench, RSVQA-LR) are CC BY 4.0 / Open Data. LEVIR-CD-VQA is research-permitted.

---

## 12. FINAL RECOMMENDATION

```
============================================================
SATQUERY AI — PHASE 5.3 ALIGNMENT SUMMARY
============================================================
FINAL VERDICT:             YELLOW
PS DATASET COMPLIANCE:     PLANNED & MATRIX MAPPED
BIGEARTHNET:               Dev subset acquisition planned (`data/raw/bigearthnet/`)
VRSBENCH:                  Evaluator structure specified (`eval/vrsbench/`)
RSVQA:                     RSVQA-LR selected for Sentinel-2 VQA benchmark
CDVQA:                     Migration path from EuroSAT to LEVIR-CD-VQA specified
ISRO/SAC:                  GeoTIFF contract defined (Final Evaluation Only)

EUROSAT STATUS:            Re-classified as RS visual encoder adaptation dataset
P0 DATASET BLOCKERS:       2 (BigEarthNet dev subset missing, LEVIR-CD-VQA dataset missing)
P1 DATASET BLOCKERS:       2 (VRSBench test set missing, RSVQA-LR test set missing)

RECOMMENDED NEXT PHASE:    PHASE 5.4 — OPTICAL-SAR SPECIALIST RECOVERY & BIGEARTHNET ADAPTATION
============================================================
```
