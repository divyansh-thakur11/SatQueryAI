# SatQuery AI — Dataset & Checkpoint Provenance Register

This document records the exact provenance, local file paths, split status, preprocessing pipelines, and external blockers for all datasets and model checkpoints referenced in the official ISRO/SAC Problem Statement ID 26167 and the SatQuery AI repository.

---

## 1. Benchmark & Training Datasets

### 1.1 VRSBench (Vision-Language Remote Sensing Benchmark)
- **Official Source:** Li et al., *"VRSBench: A Versatile Vision-Language Benchmark Dataset for Remote Sensing Image Understanding"*, NeurIPS 2024 Datasets and Benchmarks Track (`https://huggingface.co/datasets/xiang709/VRSBench`).
- **Local Directory:** `data/benchmarks/vrsbench/`
- **Local Availability Status:** **COMPLETE & VERIFIED LOCALLY**
  - `data/benchmarks/vrsbench/VRSBench_EVAL_vqa.json`: **37,409** validation VQA questions across 13 categories.
  - `data/benchmarks/vrsbench/VRSBench_EVAL_Cap.json`: **9,350** validation dense scene captions.
  - `data/benchmarks/vrsbench/VRSBench_EVAL_referring.json`: **16,159** validation referring-expression bounding-box annotations.
  - `data/benchmarks/vrsbench/Images_val/`: **9,350** extracted `512×512` 3-band RGB PNG satellite images (matching 100% of validation annotations).
- **Split Integrity:** Official validation split (`Images_val`) is strictly preserved for evaluation only.
- **Reproducible Evaluation Pipeline:** [eval/vrsbench_adapter.py](file:///c:/Users/mishr/.vscode/SatQueryAI/eval/vrsbench_adapter.py) and [scripts/run_vrsbench_eval.py](file:///c:/Users/mishr/.vscode/SatQueryAI/scripts/run_vrsbench_eval.py). A 10-sample reproducible VQA pilot artifact was generated during this sprint at [vrsbench_vqa_pilot_10_samples.json](file:///c:/Users/mishr/.vscode/SatQueryAI/data/outputs/sprint_verification/vrsbench_vqa_pilot_10_samples.json).

### 1.2 LEVIR-CD (Large-Scale Bi-Temporal Building Change Detection Dataset)
- **Official Source:** Chen & Shi, *"A Spatial-Temporal Attention-Based Method and a New Dataset for Remote Sensing Image Change Detection"*, Remote Sensing 2020 (`https://justchenhao.github.io/LEVIR/` / `https://github.com/wgcban/ChangeFormer`).
- **Local Directories:**
  - `models/ChangeFormer/samples_LEVIR/` (11 authentic bi-temporal triplets `A/`, `B/`, `label/` and official author reference predictions in `predict_CD_ChangeFormerV6/`).
  - `data/raw/levir_cd/{train,val,test}/{A,B,label}/` (11 authentic triplets — 33 PNG files organized by official split prefix: 6 `train_*`, 2 `val_*`, 3 `test_*`).
  - `data/samples/bitemporal/levir_t1_before.png` and `levir_t2_after.png` (`256×256` RGB pair from `test_2`).
- **Preprocessing Pipeline:** Identical to `CDDataset(is_train=False)` in `wgcban/ChangeFormer`: bilinear resize to `256×256`, RGB tensor conversion `[0, 1]`, and ImageNet normalization (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`).

### 1.3 EuroSAT (Sentinel-2 Land Use and Land Cover Classification Dataset)
- **Official Source:** Helber et al., *"EuroSAT: A Novel Dataset and Deep Learning Benchmark for Land Use and Land Cover Classification"*, IEEE JSTARS 2019 (DFKI / ESA Sentinel-2 MSI).
- **Local Availability Status:**
  - Authentic trained checkpoint and provenance manifest are present locally:
    - Checkpoint: [models/checkpoints/satquery_rs_resnet18_eurosat.pt](file:///c:/Users/mishr/.vscode/SatQueryAI/models/checkpoints/satquery_rs_resnet18_eurosat.pt)
    - Provenance Manifest: [data/processed/rs_adaptation_provenance.json](file:///c:/Users/mishr/.vscode/SatQueryAI/data/processed/rs_adaptation_provenance.json) (records deterministic stratified 80/20 train/val split across 10 classes: `AnnualCrop`, `Forest`, `HerbaceousVegetation`, `Highway`, `Industrial`, `Pasture`, `PermanentCrop`, `Residential`, `River`, `SeaLake`).
    - Authentic Sentinel-2 sample image on disk: [data/samples/optical_sar/sentinel2_optical_river.png](file:///c:/Users/mishr/.vscode/SatQueryAI/data/samples/optical_sar/sentinel2_optical_river.png) (`64×64` 3-band RGB).
  - The raw 27,000-image archive directory (`data/raw/eurosat/eurosat/2750`) is not committed to the git repository; per project instructions, the authentic checkpoint is reused directly without unnecessary retraining.

### 1.4 BigEarthNet / BigEarthNet.txt
- **Official Source:** Sumbul et al., *"BigEarthNet: A Large-Scale Benchmark Archive for Remote Sensing Image Understanding"*, IGARSS 2019 (`https://bigearth.net/` / `https://zenodo.org/records/10891137` / `https://huggingface.co/datasets/hackash/BigEarthNet.txt`).
- **Local Availability Status:** **EXTERNAL ACCESS BLOCKER (DOCUMENTED HONESTLY)**
  - As verified in [docs/phase5_13b_bigearthnet_txt_report.md](file:///c:/Users/mishr/.vscode/SatQueryAI/docs/phase5_13b_bigearthnet_txt_report.md) and tested by [tests/test_phase5_13b_bigearthnet_txt.py](file:///c:/Users/mishr/.vscode/SatQueryAI/tests/test_phase5_13b_bigearthnet_txt.py) (8/8 tests passing), the upstream Hugging Face (`401 Unauthorized` gated repo) and Zenodo (`403 Forbidden`) endpoints require manual authenticated download.
  - **Integrity Guard Enforced:** The legacy synthetic checkpoint `models/checkpoints/bigearthnet_resnet18_best.pt` is quarantined and explicitly rejected by `LandCoverSpecialist._ensure_model_loaded()` with `ValueError("INTEGRITY ERROR: ... not 'AUTHENTIC_DATA_TRAINED'")`.

### 1.5 Yuan-CDVQA (Change Detection Visual Question Answering)
- **Official Source:** Yuan et al., *"Change Detection Meets Visual Question Answering"*, IEEE TGRS 2022 (`https://github.com/YZHJessica/CDVQA`).
- **Local Directory:** `data/raw/cdvqa_official/`
- **Local Availability Status:** **ANNOTATIONS VERIFIED; RAW AERIAL IMAGES EXTERNAL BLOCKER**
  - Provenance Manifest: [data/raw/cdvqa_official/manifest.json](file:///c:/Users/mishr\.vscode/SatQueryAI/data/raw/cdvqa_official/manifest.json)
  - Official JSON annotations (`Test_questions.json` with 39,686 questions, `Test_answers.json` with 39,686 answers, `Test_images.json` with 15,488 image records referencing 968 unique aerial PNGs) are parsed and verified by [tests/test_phase5_11_yuan_cdvqa.py](file:///c:/Users/mishr/.vscode/SatQueryAI/tests/test_phase5_11_yuan_cdvqa.py).
  - The 968 raw bi-temporal aerial PNGs require manual download from the author's external archive (`raw_images_available: false`).

---

## 2. Model Checkpoint Provenance Register

| Checkpoint Path | Architecture | Training Dataset | Provenance Status | Size (Bytes) | Verification & Usage |
| :--- | :--- | :--- | :--- | :---: | :--- |
| [models/checkpoints/satquery_rs_resnet18_eurosat.pt](file:///c:/Users/mishr/.vscode/SatQueryAI/models/checkpoints/satquery_rs_resnet18_eurosat.pt) | `ResNet-18` (10-class head) | EuroSAT Sentinel-2 (Authentic) | `AUTHENTIC_DATA_TRAINED` (`is_synthetic: false`) | `44,781,148` | Used by `LandCoverSpecialist` and `SingleImageVQAAdapter` for local PyTorch inference. |
| [models/checkpoints/ChangeFormer_LEVIR/best_ckpt.pt](file:///c:/Users/mishr/.vscode/SatQueryAI/models/checkpoints/ChangeFormer_LEVIR/best_ckpt.pt) | `ChangeFormerV6` (`embed_dim=256`, `n_class=2`, 373 tensors) | LEVIR-CD (Authentic) | `AUTHENTIC_DATA_TRAINED` | `164,251,806` | Official `wgcban/ChangeFormer` LEVIR-CD pretrained weights (`arya2323/changeformer-levir-cd`). Verified 99.50% pixel-exact match with author reference mask on `test_102_0512_0000.png`. Used by `ChangeDetectionSpecialist` via local Python runtime. |
| [models/checkpoints/bigearthnet_resnet18_best.pt](file:///c:/Users/mishr/.vscode/SatQueryAI/models/checkpoints/bigearthnet_resnet18_best.pt) | `ResNet-18` | Synthetic fixture | `SYNTHETIC_quarantined` | `44,806,541` | **Quarantined.** Explicitly blocked from production inference by `LandCoverSpecialist` integrity guard (`test_6_synthetic_checkpoint_rejected`). |
