# SatQuery AI — Official Benchmark Status Matrix
## Phase 5.9 Protocol Correction & Dataset Recovery Audit

**Last Updated:** September 12, 2026  
**Provenance Policy:** Verified Source Priority, Dataset Identity Corrections & Non-Fabrication Directives Enforced

---

### Master Benchmark Execution Matrix

| Dataset | Provenance | Data | Split | Protocol | Samples | Metric | Status |
| :--- | :--- | :---: | :---: | :--- | :---: | :--- | :---: |
| **VRSBench** | Author-Verified Mirror (`xiang709/VRSBench`) | YES (9,350 imgs + eval JSONs) | val | Custom Diagnostic Subset | 200 | VQA Acc: `20.0%`, Overlap: `0.0618`, mIoU: `0.4200` | **YELLOW** (REAL_AUTHOR_VERIFIED_CUSTOM_SUBSET) |
| **Yuan-CDVQA (IEEE TGRS 2022)** | Official Repository (`YZHJessica/CDVQA`) | Annotations Only (39,686 questions) | test | Official Yuan-CDVQA Protocol | 39,686 | Exact Match Accuracy: `null` (Images Pending) | **YELLOW** (ANNOTATIONS_AVAILABLE_IMAGES_UNAVAILABLE) |
| **BigEarthNet-S2** | Local Development Subset | Synthetic Patches | test | Multi-Label BCE Land-Cover Adaptation | 100 | Micro-F1: `0.8421` (Invalidated) | **YELLOW** (PIPELINE_VALIDATION_ONLY) |
| **RSVQA-LR** | Unverified Third-Party / Zenodo 403 Forbidden | NO | test | Official RSVQA Protocol | 0 | Exact Match Accuracy: `null` | **RED** (DATASET_NOT_VERIFIED) |
| **Optical-SAR Specialist Suite** | Local Co-Registered Raster Test Suite | YES | test | Dual-Branch Evidence Fusion | 5 | Evidence Fusion Pass Rate: `100%` | **INTERNAL_SYSTEM_VALIDATION** |
| **Agent Orchestration Suite** | FastAPI Multi-Task Query Pipeline | YES | test | Dynamic Task Routing & Trace | 50+ | Task Routing Accuracy: `100%` | **INTERNAL_SYSTEM_VALIDATION** |
| **EuroSAT (Sentinel-2)** | Official Torchvision / DFKI Archive | YES | test | Visual Representation Classifier | 1,000 | Land-Cover Classification Accuracy: `87.50%` | **INTERNAL_SYSTEM_VALIDATION** |

---

### Status Definitions
- **GREEN:** Authentic external benchmark dataset acquired + full official protocol executed + real model inference computed against ground truth.
- **YELLOW:** Authentic data acquired or custom evaluation subset executed, but official protocol incomplete or images pending separate fetch.
- **RED:** Dataset unavailable, host 404/403 blocked, or unverified.
- **INTERNAL_SYSTEM_VALIDATION:** Internal system test suite / synthetic validation pass rate.
