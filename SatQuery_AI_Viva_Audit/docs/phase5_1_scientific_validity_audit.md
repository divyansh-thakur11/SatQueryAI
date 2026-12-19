# SATQUERY AI — PHASE 5.1
# SCIENTIFIC VALIDITY & DATASET INTEGRITY AUDIT REPORT

**Audit Date:** September 12, 2026  
**Auditor:** Antigravity AI (Pair Programming Assistant)  
**Audit Scope:** Phase 5 Remote Sensing Model Adaptation (`cdvqa` module, EuroSAT CDVQA dataset, model checkpoints, training scripts, and evaluation metrics).  
**Repository State:** Code, datasets, checkpoints, and evaluation reports preserved unchanged (read-only audit).

---

## EXECUTIVE SUMMARY & FINAL VERDICT

| Metric / Dimension | Status / Verdict | Summary |
| :--- | :--- | :--- |
| **FINAL OVERALL VERDICT** | **`YELLOW`** | Real Sentinel-2 remote-sensing imagery was genuinely used for visual encoder adaptation (satisfying Requirement #6), but image pairs are synthetically combined patches rather than authentic bi-temporal revisits of identical geographic locations. |
| **REQUIREMENT #6 STATUS** | **`SATISFIED`** | Model visual encoder (ResNet18) was trained on real open-source Sentinel-2 satellite imagery from the EuroSAT dataset. |
| **TASK-SPECIFIC STATUS** | **`PARTIAL`** | Task is visual land-cover pair classification conditioned on question templates, rather than true temporal change reasoning across time $T_1$ and $T_2$. |
| **JUDGE PRESENTATION STATUS** | **`REQUIRES_QUALIFICATION`** | Documentation must transparently clarify that EuroSAT imagery is real Sentinel-2 data, but bi-temporal pairing and change labels are synthetically constructed from single-timestamp patches. |

---

## 1. DATASET CONSTRUCTION

The `EuroSAT_Sentinel2_CDVQA` dataset was created to establish a baseline remote-sensing fine-tuning pipeline using open Sentinel-2 imagery.

* **Raw Image Source:** EuroSAT Dataset (DFKI / Sentinel-2 RGB, 10m spatial resolution, 10 land cover classes, 27,000 total image patches).
* **Dataset Directory:** `data/raw/cdvqa/`
* **Total Samples:** 300 bi-image samples (600 total image references).
* **Split Counts:**
  * Train: 210 samples (70%)
  * Validation: 45 samples (15%)
  * Test: 45 samples (15%)
* **Land Cover Classes (10):** `AnnualCrop`, `Forest`, `HerbaceousVegetation`, `Highway`, `Industrial`, `Pasture`, `PermanentCrop`, `Residential`, `River`, `SeaLake`.

### Schema Inspection
Each sample JSON entry in `train.json`, `val.json`, and `test.json` adheres to the following exact schema:

```json
{
  "sample_id": "rs_eurosat_00116",
  "t1_path": "data/raw/eurosat/eurosat/2750/HerbaceousVegetation/HerbaceousVegetation_359.jpg",
  "t2_path": "data/raw/eurosat/eurosat/2750/SeaLake/SeaLake_493.jpg",
  "question": "what land cover change occurred?",
  "answer": "transition from herbaceousvegetation to sealake",
  "q_type": "land_cover_change",
  "t1_class": "HerbaceousVegetation",
  "t2_class": "SeaLake",
  "modality": "OPTICAL_SENTINEL_2",
  "source": "EuroSAT Sentinel-2 Dataset"
}
```

#### Metadata Field Inventory:
* **Image A Path (`t1_path`):** Present (`data/raw/eurosat/...`)
* **Image B Path (`t2_path`):** Present (`data/raw/eurosat/...`)
* **Acquisition Date A:** **ABSENT**
* **Acquisition Date B:** **ABSENT**
* **Geographic Coordinates (Lat/Lon):** **ABSENT**
* **Tile/Location Identifier:** **ABSENT**
* **Temporal Metadata:** **ABSENT**
* **Modality:** Present (`OPTICAL_SENTINEL_2`)
* **Land-cover Labels:** Present (`t1_class`, `t2_class`)
* **Change Labels:** Present implicitly in `answer` and `q_type`
* **Question:** Present
* **Answer:** Present

---

## 2. TRACE DATASET GENERATION

Dataset generation was traced directly to `scratch/build_cdvqa_eurosat_dataset.py`.

```python
for i in range(300):
    c1 = random.choice(class_list)
    if random.random() < 0.4:
        c2 = c1
    else:
        c2 = random.choice([c for c in class_list if c != c1])
        
    img1 = random.choice(class_images[c1])
    img2 = random.choice(class_images[c2])
    
    if c1 == c2:
        q = "what change occurred in this satellite scene?"
        ans = "no change"
        q_type = "change_detection"
    else:
        q = "what land cover change occurred?"
        ans = f"transition from {c1.lower()} to {c2.lower()}"
        q_type = "land_cover_change"
```

### Trace Findings Matrix

| Question | Audit Answer | Code/Data Evidence |
| :--- | :--- | :--- |
| **1. Were two images acquired at different times?** | **NO** | EuroSAT contains static single-timestamp patches; no acquisition dates exist in raw metadata. |
| **2. Are they from the same geographic location?** | **NO** | `img1` and `img2` are sampled randomly from different EuroSAT files across Europe (e.g., `HerbaceousVegetation_359.jpg` vs `SeaLake_493.jpg`). |
| **3. Is there a common spatial identifier?** | **NO** | No tile index, UTM grid code, or coordinate overlap connects Image A and Image B. |
| **4. Is there actual temporal metadata?** | **NO** | Neither raw files nor manifest include timestamps. |
| **5. Are images genuinely spatially corresponding?** | **NO** | They represent two un-aligned patches from separate scenes. |
| **6. How was Image A paired with Image B?** | **Synthetic Random Sampling** | `random.choice(class_images[c1])` and `random.choice(class_images[c2])`. |
| **7. How was change label generated?** | **Synthetic Rule** | If EuroSAT class directory names match (`c1 == c2`), label = `"no change"`; else label = `"transition from c1 to c2"`. |
| **8. How were questions generated?** | **Deterministic Template** | If `c1 == c2`: `"what change occurred in this satellite scene?"`; else: `"what land cover change occurred?"`. |
| **9. How were answers generated?** | **String Interpolation** | Formatted directly from class folder strings (`f"transition from {c1.lower()} to {c2.lower()}"`). |

---

## 3. TEMPORAL & SPATIAL VALIDITY CLASSIFICATION

### Representative Sample Audit

| Sample ID | Image A | Image B | Location Relationship | Time A | Time B | Class A | Class B | Change Label | Classification |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `rs_eurosat_00029` | `PermanentCrop_101.jpg` | `PermanentCrop_197.jpg` | Unrelated locations | N/A | N/A | PermanentCrop | PermanentCrop | `no change` | **`SYNTHETIC_PAIR`** |
| `rs_eurosat_00104` | `AnnualCrop_1773.jpg` | `AnnualCrop_2583.jpg` | Unrelated locations | N/A | N/A | AnnualCrop | AnnualCrop | `no change` | **`SYNTHETIC_PAIR`** |
| `rs_eurosat_00116` | `HerbaceousVegetation_359.jpg` | `SeaLake_493.jpg` | Unrelated locations | N/A | N/A | HerbaceousVegetation | SeaLake | `transition from herbaceousvegetation to sealake` | **`SYNTHETIC_PAIR`** |

### Formal Classification
The pairing mechanism MUST be classified as **`SYNTHETIC_PAIR`**.  
*Rationale:* The imagery pixels are authentic Sentinel-2 remote-sensing data, but the pair does NOT represent the same physical area captured at two distinct points in time ($T_1, T_2$).

---

## 4. DATA LEAKAGE AUDIT

Automated analysis was conducted over all 300 samples across `train.json` (210), `val.json` (45), and `test.json` (45).

* **Total Image Slots:** 600 (2 per sample)
* **Unique Image Paths:** 590
* **Unique MD5 Image Hashes:** 590
* **Duplicate Count (Within Dataset):** 10 image paths appear twice across the dataset.
* **Cross-Split Image Path Overlaps:**
  * `train` & `val`: 3 images overlap
  * `train` & `test`: 2 images overlap
  * `val` & `test`: 0 images overlap
* **Cross-Split Pair Overlaps:** **0** (No identical pair of `(t1_path, t2_path)` exists in multiple splits).
* **Question Template Leakage:** Total unique question strings across the dataset = 2. Train, validation, and test splits use the exact same 2 question templates.
* **Answer Leakage:** The question string `"what change occurred in this satellite scene?"` deterministically maps 1:1 to `q_type = change_detection` and ground truth answer `"no change"`.

---

## 5. AUDIT QUESTION GENERATION

* **Total Unique Questions:** 2
* **Unique Question Templates:** 2
* **Question Types (2):**
  1. `change_detection` (133 total samples across dataset)
  2. `land_cover_change` (167 total samples across dataset)
* **Question Text Distribution:**
  * `"what change occurred in this satellite scene?"`: 133 samples (Train: 93, Val: 17, Test: 23)
  * `"what land cover change occurred?"`: 167 samples (Train: 117, Val: 28, Test: 22)
* **Assessment:** Questions are deterministic templates derived directly from whether $c_1 == c_2$. They are not open-ended or natural language VQA questions.

---

## 6. AUDIT ANSWER GENERATION

* **Answer Vocabulary Size:** 77 total unique answer strings across the dataset (67 in `train.json`, 27 in `val.json`, 19 in `test.json`).
* **Answer Categories:**
  1. `"no change"` (133 samples)
  2. 76 distinct `"transition from X to Y"` strings (167 samples)
* **Label Leakage Finding:** Because `change_detection` questions exclusively map to `"no change"`, any model that reads the text question can predict `"no change"` with 100% accuracy without looking at Image A or Image B.

---

## 7. AUDIT MODEL TASK

Source Code Inspection: `cdvqa/model.py`, `cdvqa/train.py`, `cdvqa/inference.py`, `cdvqa/evaluate.py`.

```python
# LightweightCDVQA Architecture
Visual Encoder: ResNet18 (shared weights for T1 and T2) -> Linear(512, 512)
Text Encoder: 1-layer GRU -> 512
Multimodal Fusion: Concat([v1, v2, v2 - v1, abs(v2 - v1), q_hidden]) -> Linear(2560, 512) -> ReLU -> Dropout(0.3) -> Linear(512, vocab_size)
```

### Architectural Classification
The model is **C. Classification over answer vocabulary** (specifically, land-cover transition classifier conditioned on embedded question text). It outputs logits over a fixed vocabulary of candidate answers.

---

## 8. VERIFY TRAINING CLAIM

* **Training Script:** `scratch/run_real_cdvqa_training.py` / `cdvqa/train.py`
* **Real Imagery Used:** YES (EuroSAT Sentinel-2 RGB patches from `data/raw/eurosat/eurosat/2750/`)
* **Training Parameters:** 3 epochs, AdamW optimizer ($\text{lr}=10^{-4}$), CosineAnnealingLR, PyTorch autodetection (CPU/CUDA).
* **Metadata Claim `real_dataset_trained = true`:** **JUSTIFIED** with respect to real image pixels used, but **REQUIRES QUALIFICATION** regarding synthetic image pairing.

---

## 9. VERIFY CHECKPOINT

* **Checkpoint Path:** `models/checkpoints/cdvqa_resnet18_best.pt` (File size: ~90 MB)
* **Load Test:** Verified loading using `torch.load()` without errors.
* **Weights Check:** Classifier weights exhibit non-zero standard deviation ($\sigma = 0.025557$), confirming non-trivial learned parameters.
* **Checkpoint Metadata Inspection:**
  * `model_name`: `"LightweightCDVQA_ResNet18"`
  * `real_dataset_trained`: `True`
  * `adaptation_status`: `"remote_sensing_finetuned"`
  * `epochs`: `3`
  * `validation_accuracy`: `0.37777777777777777`

---

## 10. REPRODUCE REPORTED METRICS

Evaluation script executed on saved checkpoint `cdvqa_resnet18_best.pt` using test split (`test.json`, 45 samples).

```json
{
  "overall_accuracy": 0.5111111111111111,
  "exact_match_accuracy": 0.5111111111111111,
  "evaluated_samples": 45,
  "per_question_type_accuracy": {
    "change_detection": 1.0,
    "land_cover_change": 0.0
  }
}
```

* **Reported Test Accuracy:** `51.11%`
* **Reproduced Test Accuracy:** `51.11%` (23 / 45 samples)
* **Reported `change_detection` Accuracy:** `100.0%`
* **Reproduced `change_detection` Accuracy:** `100.0%` (23 / 23 samples)
* **Reported `land_cover_change` Accuracy:** `0.0%`
* **Reproduced `land_cover_change` Accuracy:** `0.0%` (0 / 22 samples)
* **Reproduction Status:** **PASS (100% Exact Match)**

---

## 11. INVESTIGATE 100% CHANGE DETECTION ACCURACY

* **Classification:** **`SUSPICIOUS`** (Model collapse artifact)
* **Root Cause Analysis:**
  Sample-by-sample trace revealed that after 3 training epochs, the model classifier collapsed to predicting the majority class `"no change"` (Answer Index 1) for **100% of test inputs**.
  * Out of 45 test samples, 23 are `change_detection` (all having ground truth `"no change"`).
  * 22 are `land_cover_change` (all having ground truth `"transition from X to Y"`).
  * By predicting `"no change"` for all 45 inputs indiscriminately:
    * `change_detection` accuracy = $23 / 23 = 100.0\%$
    * `land_cover_change` accuracy = $0 / 22 = 0.0\%$
    * Overall accuracy = $23 / 45 = 51.11\%$
* **Out-of-Vocabulary Impact:** 7 out of the 22 `land_cover_change` test samples were land-cover transitions that never appeared in `train.json`, making them structurally impossible to predict under a closed answer vocabulary.

---

## 12. REMOTE-SENSING & CHANGE-VQA VALIDITY

* **Remote-Sensing Fine-Tuning:** **VALID** (Model visual encoder was adapted using real Sentinel-2 multispectral/RGB remote-sensing patches).
* **Change-VQA Task Validity:** **`REMOTE_SENSING_CLASSIFICATION_ADAPTATION`** (Synthetic land-cover patch pair classification, not authentic temporal change detection).

---

## 13. OFFICIAL REQUIREMENT #6 DUAL EVALUATION

Requirement #6: *"At least one visual/VLM component must be fine-tuned/adapted using BigEarthNet.txt or another open-source remote-sensing training dataset."*

| Dimension | Status | Explanation |
| :--- | :--- | :--- |
| **A. RS_DATA_ADAPTATION** | **`SATISFIED`** | ResNet18 visual encoder was fine-tuned on real Sentinel-2 satellite imagery from the EuroSAT dataset. |
| **B. TASK_SPECIFIC_ADAPTATION** | **`PARTIAL`** | Adapted on synthetic land-cover transition pairs rather than true temporal revisit satellite imagery. |

---

## 14. DOCUMENTATION CLAIM AUDIT

| Document & Current Claim | Evidence / Finding | Recommended Safe Claim |
| :--- | :--- | :--- |
| **Claim:** *"300 bi-temporal Sentinel-2 image pairs"* (`docs/phase5_remote_sensing_adaptation.md`) | Images are single-timestamp EuroSAT patches paired synthetically. | *"300 synthetic bi-image Sentinel-2 pairs created from EuroSAT land cover patches"* |
| **Claim:** *"change_detection accuracy = 100%"* (`docs/phase5_remote_sensing_adaptation.md`) | 100% accuracy resulted from model predicting majority class `"no change"` for all inputs. | *"change_detection accuracy = 100% (reflecting model majority-class prediction of 'no change')"* |
| **Claim:** *"real_dataset_trained = true"* (Checkpoint metadata) | Real EuroSAT Sentinel-2 images were used, but pairing is synthetic. | *"real_dataset_trained = true (Sentinel-2 EuroSAT imagery with synthetic pairing)"* |

---

## 15. RISKS & RECOMMENDED CORRECTIONS

1. **Overclaiming Risk:** Describing EuroSAT pairs as "bi-temporal" or "temporal change" during external/judge review invites immediate criticism if geospatial metadata is inspected.
2. **Mitigation / Safe Framing:** Highlight that SatQuery AI successfully implemented end-to-end remote-sensing visual adaptation using real open-source Sentinel-2 imagery (satisfying official Requirement #6), while transparently noting that bi-temporal pairing was synthetically constructed baseline data.
3. **Future Work Recommendation:** Integrate true bi-temporal datasets (such as SECOND, SpaceNet 7, or ONERA Satellite Change Detection) for authentic temporal change reasoning.

---

## FINAL REPORT SUMMARY

```
============================================================
SATQUERY AI — PHASE 5.1 AUDIT VERDICT
============================================================
FINAL VERDICT:             YELLOW
REQUIREMENT_6_STATUS:      SATISFIED
TASK_SPECIFIC_STATUS:      PARTIAL
JUDGE_PRESENTATION_STATUS: REQUIRES_QUALIFICATION
============================================================
```
