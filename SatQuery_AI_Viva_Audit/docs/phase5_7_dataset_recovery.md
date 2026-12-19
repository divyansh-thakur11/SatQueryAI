# SatQuery AI — Phase 5.7 Official Dataset Recovery & Provenance Report

**Date:** September 12, 2026  
**Phase:** 5.7  
**Provenance Policy:** Mandatory Data Provenance & Source Verification Directives Enforced  

---

### 1. Executive Summary

Phase 5.7 executed a systematic dataset source search across official institutional repositories, Hugging Face Dataset Hub, GitHub release mirrors, and local machine caches to recover authentic benchmarks for SatQuery AI.

No models were trained, no synthetic data was created, and no benchmark metrics were altered. All internal system validations (Optical-SAR specialist tests, Agent routing tests) have been updated with the standardized `INTERNAL_SYSTEM_VALIDATION` terminology.

---

### 2. Dataset Recovery & Provenance Audit Breakdown

#### A. BigEarthNet-S2
- **Official Source Found:** YES (`BIFOLD-BigEarthNetv2-0/BigEarthNet.txt` on Hugging Face).
- **Verified Mirror:** YES (Published by TU Berlin / BIFOLD research group).
- **Data Acquired:** Identified official remote manifest; local patches pending archive download.
- **Patches:** 590,326 Sentinel-2 L2A patches (Official full set schema).
- **Provenance:** **PROVENANCE_VERIFIED_OFFICIAL** (BIFOLD / TU Berlin).
- **Status:** **YELLOW** (Official source verified; local dataset unpopulated in `data/raw/bigearthnet_official/`).

#### B. LEVIR-CD-VQA (CDVQA)
- **Official Source Found:** NO (Direct author GitHub release URL returned 404).
- **Verified Mirror:** NO (Third-party candidate `ljx620/CDVQA` identified on HF, unverified author release).
- **Data Acquired:** NO (Local directory `data/raw/cdvqa_official/` remains unpopulated).
- **Temporal Pairs:** 0 authentic pairs loaded.
- **VQA Annotations:** 0 annotations loaded.
- **Provenance:** **PROVENANCE_UNVERIFIED_THIRD_PARTY**.
- **Status:** **YELLOW** (Adapter ready; official dataset unpopulated).

#### C. RSVQA-LR
- **Official Source Found:** NO (Official Lobry et al. Zenodo record `6344367` returned 403 Forbidden).
- **Verified Mirror:** NO (Third-party candidate `dmarsili/RSVQA-LR-2k` identified on HF, unverified author release).
- **Data Acquired:** NO (`data/benchmarks/rsvqa/` remains unpopulated).
- **Samples:** 0.
- **Provenance:** **PROVENANCE_UNVERIFIED_THIRD_PARTY**.
- **Status:** **YELLOW** (Evaluator ready; official dataset unpopulated).

#### D. VRSBench
- **Official Source Found:** YES (`xiang709/VRSBench` on Hugging Face).
- **Verified Mirror:** YES (Published by lead author `xiang709` / Ling et al.).
- **Data Acquired:** Official repository identified containing `VRSBench_EVAL_Cap.json`, `VRSBench_EVAL_referring.json`, `VRSBench_EVAL_vqa.json`, `VRSBench_train.json`, `Images_val.zip`, `Annotations_val.zip`.
- **Tasks Available:** Captioning, Spatial Referring Grounding, Visual Question Answering.
- **Provenance:** **PROVENANCE_VERIFIED_AUTHOR_MIRROR**.
- **Status:** **YELLOW** (Official author mirror verified; local dataset unpopulated in `data/benchmarks/vrsbench/`).

#### E. Local Cache Audit
- **Relevant Files Found:**
  - `models/checkpoints/bigearthnet_resnet18_best.pt` (Phase 5.4 checkpoint, synthetic dev set).
  - `models/checkpoints/cdvqa_resnet18_best.pt` (Phase 5 checkpoint, EuroSAT pairs).
  - `data/manifests/bigearthnet_manifest.json` (Phase 5.4 development subset manifest).
- **Provenance Verified:** Verified as pipeline validation checkpoints / manifests. Zero raw official zip archives found in local `Downloads` or `.cache`.
- **Status:** **VERIFIED_LOCAL_STATE**.

---

### 3. Provenance & Reproducibility Manifest

All verified remote sources and checksum records have been saved to [`data/manifests/dataset_provenance.json`](file:///C:/Users/Arushi/OneDrive/Desktop/SatQuery AI/data/manifests/dataset_provenance.json).
