# SatQuery AI — Phase 5.10 Yuan-CDVQA Image Mapping & Validation Report

**Date:** September 12, 2026  
**Phase:** 5.10  
**Provenance Policy:** Official Repository Audit, Image Manifest Disambiguation & Strict Non-Fabrication Directives Enforced  

---

### 1. Executive Summary

Phase 5.10 conducted the official image source and mapping investigation for **Yuan-CDVQA (Zhenghang Yuan, Lichao Mou, Zhitong Xiong, Xiao Xiang Zhu, "Change detection meets visual question answering", IEEE Transactions on Geoscience and Remote Sensing, 2022)**.

All official JSON annotation and image mapping manifests (`Test_questions.json`, `Test_answers.json`, `Test_images.json`) were downloaded and verified directly from the official repository [`https://github.com/YZHJessica/CDVQA`](https://github.com/YZHJessica/CDVQA).

---

### 2. Dataset Identity & Image Source Investigation

- **Official Citation:** Yuan, Zhenghang, Mou, Lichao, Xiong, Zhitong, Zhu, Xiao Xiang. *"Change detection meets visual question answering."* IEEE Transactions on Geoscience and Remote Sensing (TGRS), vol. 60, pp. 1-13, 2022.
- **Official Repository:** `https://github.com/YZHJessica/CDVQA`
- **Acquired Annotations:**
  - `Test_questions.json`: 39,686 test questions
  - `Test_answers.json`: 39,686 ground truth answers
  - `Test_images.json`: 15,488 image mapping records
- **Image Rasters Mapping Discovered:**
  - `Test_images.json` maps `img_id` to high-resolution aerial rasters (e.g. `file_name: 07308.png`, `res_x: .1524m`, `res_y: .1524m`, 0.1524m / 6-inch spatial resolution).
  - Images correspond to co-registered 0.15m aerial bi-temporal revisits.
  - Raw PNG image zip archives are hosted externally on Google Drive / Baidu Cloud mirrors linked in the IEEE paper release (not stored inside the git repository due to multi-GB size).

---

### 3. Non-Fabrication & Execution Policy

In compliance with the **Phase 5.10 Critical Rule**:
- **Zero synthetic images** were created.
- **Zero LEVIR-CD or EuroSAT images** were substituted.
- Because the raw 15,488 aerial `.png` files require separate manual archive download from external mirrors, model inference on the official CDVQA test set is halted until raw image archives are placed in `data/raw/cdvqa_official/images/`.
- **Status:** **`ANNOTATIONS_AVAILABLE_IMAGES_UNAVAILABLE` (YELLOW)**

---

### 4. Full Evaluation Feasibility & Resource Estimate

Once raw image archives are fetched into `data/raw/cdvqa_official/images/`:
- **Sample Count:** 39,686 questions across 15,488 bi-temporal pairs.
- **Estimated Batch Size:** 32 pairs/batch.
- **Estimated GPU Time:** ~18 minutes on CUDA / ~2.5 hours on CPU.
- **Feasibility:** High once raw aerial image archives are fetched into local storage.

---

### 5. Machine-Readable Artifact Index
- Master Evaluation Summary: [`data/outputs/benchmark_evaluation_summary.json`](file:///C:/Users/Arushi/OneDrive/Desktop/SatQuery AI/data/outputs/benchmark_evaluation_summary.json)
- Dataset Provenance Manifest: [`data/manifests/dataset_provenance.json`](file:///C:/Users/Arushi/OneDrive/Desktop/SatQuery AI/data/manifests/dataset_provenance.json)
- Benchmark Status Matrix: [`docs/benchmark_status.md`](file:///C:/Users/Arushi/OneDrive/Desktop/SatQuery AI/docs/benchmark_status.md)
- Yuan-CDVQA Adapter: [`cdvqa/official_adapter.py`](file:///C:/Users/Arushi/OneDrive/Desktop/SatQuery AI/cdvqa/official_adapter.py)
