# SatQuery AI — Phase 5.11 Yuan-CDVQA Data Acquisition & Validation Report

**Date:** September 12, 2026
**Phase:** 5.11
**Status:** `ANNOTATIONS_ACQUIRED_VERIFIED — IMAGES_UNAVAILABLE`

---

## 1. Dataset Identity

| Field | Value |
|---|---|
| Dataset Name | **Yuan-CDVQA** |
| Citation | Zhenghang Yuan, Lichao Mou, Zhitong Xiong, Xiao Xiang Zhu, "Change detection meets visual question answering," *IEEE TGRS*, 2022 |
| DOI | 10.1109/TGRS.2022.3158167 |

## 2. Official Source

| Field | Value |
|---|---|
| Repository | `https://github.com/YZHJessica/CDVQA` |
| Access | Public, no authentication required |
| Retrieval Method | Direct download via `raw.githubusercontent.com` |
| Retrieval Date | 2026-09-12 |

## 3. Image Source

Images are **NOT stored in the official GitHub repository** due to their multi-GB size. Based on the paper's IEEE release notes, they are hosted on external archives (Baidu Cloud / Google Drive). The `Test_images.json` manifest confirms they are 0.1524m resolution (6-inch) aerial PNG images from the **SECOND** remote sensing dataset.

**Image Status:** `EXTERNAL_HOSTING_REQUIRED — NOT_YET_DOWNLOADED`

## 4. Provenance Verification

| File | Source | Git SHA | Bytes | Status |
|---|---|---|---|---|
| `Test_questions.json` | Official YZHJessica/CDVQA | `4dc06b62` | 7,921,042 | ✅ VERIFIED |
| `Test_answers.json` | Official YZHJessica/CDVQA | `f615d52f` | 4,160,913 | ✅ VERIFIED |
| `Test_images.json` | Official YZHJessica/CDVQA | `344f1061` | 2,021,288 | ✅ VERIFIED |
| `Val_questions.json` | Official YZHJessica/CDVQA | `dc3da79a` | 3,259,814 | ✅ VERIFIED |
| `Val_answers.json` | Official YZHJessica/CDVQA | `795ddb32` | 1,710,345 | ✅ VERIFIED |
| `Val_images.json` | Official YZHJessica/CDVQA | `dabd33f9` | 826,107 | ✅ VERIFIED |
| `manifest.json` | Created by SatQuery AI team | — | — | ✅ LOCAL_PROVENANCE |

## 5. Number of Annotations

| Split | Questions | Image Records | Unique PNGs |
|---|---|---|---|
| Test | **39,686** | 15,488 | 968 |
| Val | see `Val_questions.json` | — | — |
| Test2 | see `Test2_questions.json` (not yet downloaded) | — | — |

**Question type distribution (Test split):**
| Type | Count |
|---|---|
| change_or_not | 13,882 |
| change_ratio_types | 5,811 |
| decrease_or_not | 4,658 |
| increase_or_not | 4,600 |
| change_to_what | 2,991 |
| smallest_change | 2,904 |
| largest_change | 2,904 |
| change_ratio | 1,936 |

## 6. Number of Images

- **15,488 image records** in `Test_images.json`
- **968 unique PNG filenames** (each PNG appears ~16 times as different sub-region crops)
- **Image resolution:** 0.1524m / 6-inch spatial resolution (aerial)
- **Image format:** PNG (bi-temporal composite — T1 and T2 embedded in a single file per scene)

## 7. Local Directory Structure

```
data/raw/cdvqa_official/
├── manifest.json                  ← Provenance manifest (created this phase)
├── annotations/                   ← Official annotation JSONs (DOWNLOADED)
│   ├── Test_questions.json        ✅ 39,686 questions
│   ├── Test_answers.json          ✅ 39,686 answers
│   ├── Test_images.json           ✅ 15,488 image records (968 unique PNGs)
│   ├── Val_questions.json         ✅
│   ├── Val_answers.json           ✅
│   └── Val_images.json            ✅
└── images/                        ← [NOT YET POPULATED — requires external archive]
    └── (968 bi-temporal PNG files go here)
        e.g. 07308.png, 08311.png, ...
```

## 8. Image-Pair Validation Result

Cannot be run until raw PNG files are downloaded into `data/raw/cdvqa_official/images/`.

**Status:** `BLOCKED_ON_EXTERNAL_IMAGE_ARCHIVE`

The `test_real_image_pairs_exist_and_readable` test is correctly skipped with an explicit message explaining the blocker.

## 9. First Real Inference Result

**Cannot execute** — blocked on same image archive.

**Status:** `BLOCKED_ON_IMAGES`

The `test_real_inference_single_sample` test is correctly skipped.

> [!NOTE]
> Even once images are available, the current CDVQA checkpoint was trained on **synthetic data only**. Any initial inference result must be labeled `DOMAIN_TRANSFER_DIAGNOSTIC — NOT_AN_OFFICIAL_SCORE`.

## 10. Model Provenance

| Property | Value |
|---|---|
| Model | `LightweightCDVQA_ResNet18` |
| `real_dataset_trained` | `False` |
| `adaptation_status` | `synthetic_validation` |
| `dataset_name` | `Yuan-CDVQA_missing` |
| Checkpoint | `models/checkpoints/cdvqa_resnet18_best.pt` (if generated) |

## 11. Official Evaluation Protocol

From the Yuan-CDVQA paper (IEEE TGRS 2022):
- **Task:** Open-ended Change VQA on bi-temporal aerial image pairs
- **Test Split:** `Test_questions.json` (39,686 questions) + `Test_answers.json`
- **Answer Format:** Short text strings (e.g. "yes", "no", "urban expansion")
- **Official Metric:** **Exact Match Accuracy** (case-insensitive token match)
- **Additional Check:** No-change prediction rate (detect model collapse)

**Status:** `OFFICIAL_PROTOCOL_NOT_YET_REPRODUCED`

No official score can be claimed until:
1. Images are acquired ✗
2. A Yuan-CDVQA-trained model is evaluated ✗

## 12. Current Test Result

```
107 passed, 3 skipped, 0 failed, 32 warnings (84.02s)
```

**Skip classification:**
| Test | Reason for Skip | Classification |
|---|---|---|
| `test_real_image_pairs_exist_and_readable` | 968 PNG files not yet downloaded (external archive) | **LEGITIMATE** |
| `test_real_inference_single_sample` | Same — images required | **LEGITIMATE** |
| `test_18_real_wsl_inference_levir_sample` | WSL/ChangeFormer runtime not available | **LEGITIMATE** |

## 13. Remaining Blockers

1. **[BLOCKER A]** The 968 bi-temporal PNG files are on an external archive (Baidu Cloud / Google Drive from the IEEE paper release). They must be manually downloaded and placed in `data/raw/cdvqa_official/images/`.

2. **[BLOCKER B]** Once images are acquired, the existing checkpoint (`cdvqa_resnet18_best.pt`) is a synthetic-validation artifact only. A training run on authentic Yuan-CDVQA image pairs must be performed to obtain a valid benchmark checkpoint.

## 14. Exact Next Step (Phase 5.12)

**First Concrete Action:** Access the IEEE TGRS 2022 paper's supplementary material page or the `YZHJessica/CDVQA` repository's Issues/README for the Baidu Cloud / Google Drive image archive link. Download and extract the 968 bi-temporal PNG files into:

```
data/raw/cdvqa_official/images/
```

Once done, run:
```bash
python -m pytest tests/test_phase5_11_yuan_cdvqa.py -v -k "real_image"
```

This will automatically unblock the skipped tests and validate the complete pipeline.
