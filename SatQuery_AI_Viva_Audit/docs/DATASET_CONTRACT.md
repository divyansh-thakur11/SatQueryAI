# SatQuery AI Dataset Contract

This document defines the authoritative dataset strategy for the entire SatQuery AI project based strictly on the official Problem Statement.

## 1. Primary Training / Fine-Tuning
**Dataset:** BigEarthNet.txt
**Purpose:**
- Remote-sensing adaptation
- Sentinel-1 SAR + Sentinel-2 multispectral joint understanding
- Image-text alignment
- VQA
- Captioning
- Grounding/referring expressions where supported

**Rule:** BigEarthNet.txt is the authoritative adaptation dataset. Do NOT replace it with EuroSAT, synthetic imagery, random GitHub datasets, Kaggle mirrors, or legacy BigEarthNet-S2 classification data unless explicitly authorized in a future project decision.

## 2. Public Evaluation
**Dataset:** VRSBench
**Purpose:**
- Public evaluation of vision-language remote-sensing capabilities
- VQA, captioning, grounding, and tasks supported by the benchmark

**Rule:** Existing VRSBench data/provenance must be preserved. Any custom diagnostics must be labeled `CUSTOM_DIAGNOSTIC_METRICS` and never represented as official benchmark scores.

## 3. Change Understanding
**Dataset:** Yuan-CDVQA
**Purpose:**
- Bi-temporal change VQA
- Change description / change reasoning

**Rule:** Use only authentic Yuan-CDVQA annotations/images where available. If raw images remain unavailable, preserve the documented blocker. Do not substitute EuroSAT temporal pairs as Yuan-CDVQA.

## 4. Cross-Modal Optical + SAR
**Primary Dataset:** BigEarthNet.txt
**System Component:** Existing OpticalSARSpecialist
**Purpose:**
- Joint Sentinel-1 SAR + Sentinel-2 multispectral reasoning
- Modality attribution, confidence estimation, evidence fusion

## 5. Final Evaluation
**Dataset:** ISRO/SAC evaluation dataset (specified by the Problem Statement)
**Purpose:**
- Final task-specific evaluation
- Hidden/held-out evaluation where applicable

**Rule:** Do not claim performance on this dataset until it is actually provided and evaluated.

---

## Dataset Priority Rule
For every future implementation task:
1. First use the dataset explicitly specified by the Problem Statement.
2. If that dataset is unavailable, STOP and document the exact blocker.
3. Do NOT silently substitute another dataset.
4. Synthetic data may exist only in isolated unit tests.
5. Synthetic data must never be used to claim adaptation, fine-tuning, or benchmark performance.
6. Unofficial mirrors are prohibited unless their provenance is explicitly verified and documented.
7. Every dataset must have a provenance record.

## BigEarthNet.txt Current Status
*Currently Verified State:*
- Official BigEarthNet.txt metadata acquired successfully.
- 9,553,962 annotations.
- 464,044 unique S1/S2 image pairs.
- train/validation/test/bench are disjoint.
- 1,082 benchmark image pairs.
- 150-pair training pilot selected from train.
- 3,099 annotations associated with pilot.
- Authentic raster acquisition is currently blocked by gated access.
- No BigEarthNet.txt fine-tuning has occurred.
- `real_dataset_trained` remains false.
- Current status: `IMAGE_ACQUISITION_BLOCKED` / `NOT_READY_FOR_TRAINING`.
