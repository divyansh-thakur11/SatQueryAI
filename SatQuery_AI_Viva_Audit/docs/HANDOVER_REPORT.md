# SatQuery AI — Team Handover Report

**Date:** September 12, 2026  
**Status:** Frozen for Team Handover  
**Repository State:** Codebase frozen, zero pending functional regressions, 92/92 tests passing.

---

## 1. What is SatQuery AI?

**SatQuery AI** is an interactive vision-language assistant tailored for Earth Observation and remote-sensing (RS) imagery.

In simple terms:
1. A user uploads satellite or aerial imagery (RGB, multi-spectral GeoTIFF, or Optical + SAR pairs).
2. The user asks a question or makes an inquiry in natural language.
3. The system analyzes the query intent, identifies the required geospatial task, and routes the request to an appropriate specialist tool or model.
4. The system extracts quantitative and visual evidence (e.g., change masks, confidence scores, spatial metadata) and returns a grounded answer with a transparent execution trace.

### Intended Capabilities:
- **Single-Image Visual Question Answering (VQA):** Answering descriptive and numerical queries regarding land cover, infrastructure, and object counts.
- **Image Captioning / Scene Description:** Generating rich, context-aware descriptions of remote-sensing scenes.
- **Visual Grounding:** Identifying, localizing, and outputting bounding boxes for queried terrestrial features.
- **Bi-temporal Change Analysis:** Detecting spatial and categorical differences between pre-event ($T_1$) and post-event ($T_2$) acquisitions.
- **Change-based VQA (CDVQA):** Answering natural language questions specifically focused on what changed between two observation dates.
- **Optical + SAR Complementary Analysis:** Combining optical spectral data with synthetic aperture radar (SAR) backscatter for all-weather or structural terrain characterization.
- **Agentic Orchestration:** Dynamic query routing and multi-tool orchestration with fallback handling.
- **Evidence & Execution Trace:** Providing verifiable spatial overlays, mask statistics, and agent reasoning logs alongside the final answer.

*Note: As detailed below, certain components are fully implemented and integrated with live models, while others are validated via pipeline adapters awaiting authentic benchmark dataset archives.*

---

## 2. HIGH-LEVEL ARCHITECTURE

The repository is organized around a modular, specialist-driven pipeline:

```text
               ┌───────────────────────────────┐
               │    Frontend (React + Vite)    │
               │   Interactive UI & Overlays   │
               └───────────────┬───────────────┘
                               │ HTTP / Multipart
                               ▼
               ┌───────────────────────────────┐
               │     Backend API (FastAPI)     │
               │       backend/main.py         │
               │     backend/api/query.py      │
               └───────────────┬───────────────┘
                               │
                               ▼
               ┌───────────────────────────────┐
               │     Agent / Query Router      │
               │ backend/services/query_router │
               └───────────────┬───────────────┘
                               │ Routes to Specialist
                               ▼
 ┌─────────────────────────────────────────────────────────────┐
 │                     Specialist Models                       │
 │  • Gemini VLM (backend/services/gemini_specialist.py)       │
 │  • ChangeFormer V6 (backend/services/changeformer_specialist│
 │  • Change VQA (backend/services/change_vqa_specialist.py)   │
 │  • Optical-SAR (backend/services/optical_sar_specialist.py) │
 │  • Geospatial Raster (backend/services/geospatial_raster.py)│
 └─────────────────────────────┬───────────────────────────────┘
                               │
                               ▼
               ┌───────────────────────────────┐
               │      Evidence Extraction      │
               │  Masks, Stats, CoT Reasoning  │
               └───────────────┬───────────────┘
                               │
                               ▼
               ┌───────────────────────────────┐
               │     Final Answer + Trace      │
               │   Structured JSON Response    │
               └───────────────────────────────┘
```

### Roles of Architecture Components:
- **Frontend (`frontend/`):** React 19 + TypeScript application built with Vite and Tailwind/vanilla CSS. Handles multi-file image uploads (pre/post change pairs, optical+SAR pairs, GeoTIFFs), query input, markdown answer rendering, change mask overlays, and step-by-step agent execution traces.
- **Backend API (`backend/main.py`, `backend/api/query.py`):** FastAPI application exposing health, upload, and `/api/query` endpoints. Validates file types, handles CORS, and serves static files.
- **Query Router (`backend/services/query_router.py`):** Parses user query prompts and image inputs to classify task type (`SINGLE_IMAGE_VQA`, `CHANGE_DETECTION`, `CHANGE_VQA`, `OPTICAL_SAR`, `CAPTIONING`, `GROUNDING`) and select the optimal specialist.
- **Specialists (`backend/services/`):** Independent domain workers adhering to standard schemas:
  - `gemini_specialist.py`: Connects to Google Gemini multimodal models (`gemini-3.1-flash-lite`, etc.) for visual understanding, captioning, and QA.
  - `changeformer_specialist.py`: Manages bi-temporal change detection inference (supporting WSL2 and local execution environments) using ChangeFormerV6.
  - `change_vqa_specialist.py`: Combines change detection raster evidence with language reasoning.
  - `optical_sar_specialist.py`: Implements dual-branch evidence-level fusion for paired optical and SAR imagery.
  - `geospatial_raster.py`: Handles multi-band GeoTIFF reading via Rasterio, nodata masking, and percent-clip contrast stretching.
- **Dataset Adapters (`cdvqa/official_adapter.py`, `cdvqa/dataset.py`):** Ingestion pipelines for benchmark formats (Yuan-CDVQA, VRSBench, BigEarthNet) with rigorous validation for authentic bi-temporal metadata.
- **Benchmark Evaluators (`eval/`):** Standardized, non-fabricating evaluation harnesses (`eval/cdvqa_evaluator.py`, `eval/vrsbench_evaluator.py`, `eval/rsvqa_evaluator.py`, `eval/run_all_evaluations.py`) enforcing provenance preflight and strict status schemas.
- **Evidence / Trace:** Structured metadata included in every query response (`tools_invoked`, `evidence_data`, `routing_decision`, `execution_time_ms`) providing transparency.

---

## 3. WHAT IS CURRENTLY IMPLEMENTED

| Component | Status | What it actually does |
|-----------|--------|-----------------------|
| **Single-image VQA** | IMPLEMENTED | Processes single RGB or GeoTIFF images with Gemini VLM / local fallbacks. Supports scene queries, feature counts, and land-use questions. |
| **Captioning** | IMPLEMENTED | Prompt-engineered visual captioning and scene summarization via multimodal VLM specialist. |
| **Grounding** | PARTIALLY IMPLEMENTED | Bounding box spatial localization supported via VLM specialist prompt extraction; diagnostic mIoU benchmarked on VRSBench subset. |
| **Change detection** | IMPLEMENTED | End-to-end ChangeFormerV6 execution wrapper with WSL2/local execution support, generating binary change masks and change percentage stats. |
| **Change VQA** | PIPELINE VALIDATION | Dual-image bi-temporal pipeline implemented; adapter integrates change mask statistics into VQA reasoning. Validated against official Yuan-CDVQA question/answer manifest schemas. |
| **Optical-SAR** | INTERNAL VALIDATION | Dual-branch optical and SAR evidence-level fusion pipeline implemented; handles dual rasters, extracts backscatter/reflectance statistics, and synthesizes joint answers. |
| **Agentic orchestration** | IMPLEMENTED | Rule-based and intent-classified routing in `backend/services/query_router.py` with multi-specialist dispatch and fallback handling. |
| **Evidence / trace** | IMPLEMENTED | Structured response traces capturing decision logic, intermediate mask paths, confidence indicators, and specialist runtimes. |
| **GeoTIFF handling** | IMPLEMENTED | Full Rasterio-based ingestion, supporting arbitrary band counts (e.g. 1-band SAR, 3-band optical, 4-band Sentinel-2), nodata masking, CRS inspection, and RGB conversion for display. |
| **Benchmark evaluators** | IMPLEMENTED | Comprehensive evaluation suite in `eval/` with `EvaluationResult` dataclass, provenance preflight checks, and protocol verification. |
| **Frontend / API** | IMPLEMENTED | Interactive React frontend and FastAPI backend communicating seamlessly; supports multi-image inputs, preview rendering, and execution trace inspection. |

---

## 4. DATASETS — VERY IMPORTANT

### BigEarthNet
- **Current Truth:** The local 1,000-patch dataset in `data/raw/bigearthnet/` was synthetically generated to test and validate file-parsing pipelines, band readers, and ResNet/Torch training scripts. It has BigEarthNet-like class naming, but it is **synthetic pipeline-validation data**, NOT genuine BigEarthNet imagery acquired from Sentinel satellites.
- **Critical Constraint:** The previous training result of `0.8421 Micro-F1` achieved on this data **MUST NOT** be reported as a BigEarthNet benchmark score.
- **Status:** `PIPELINE_VALIDATION_ONLY / YELLOW`
- **What Remains:**
  - Obtain a genuine, reproducible subset of BigEarthNet (Sentinel-2 / Sentinel-1).
  - Perform authentic visual feature and task adaptation.
  - Report genuine multi-label classification metrics.
  - *Do NOT attempt a full 590,000-patch download as part of routine setup.*

### VRSBench
- **Current Truth:** An author-verified repository mirror from lead author Xiang (`xiang709/VRSBench`) was recovered. The official evaluation set (9,350 images, 3.97 GB) and official test JSON files (`test_vqa.json`, `test_caption.json`, `test_grounding.json`) are stored locally. A custom diagnostic evaluation of 200 samples was conducted in Phase 5.8.
- **Current Diagnostic Numbers:**
  - VQA exact match: **20.0%**
  - Caption word overlap: **0.0618**
  - Grounding mIoU: **0.4200**
- **Critical Constraint:** These metrics were computed using lightweight diagnostic heuristics (exact match string equality, word overlap, and greedy box IoU). **They are NOT official VRSBench benchmark scores.** The official benchmark protocol requires official evaluation scripts (BLEU-1–4, METEOR, ROUGE-L, CIDEr, CLAIR, Acc@0.5/0.7).
- **Status:** `REAL_AUTHOR_VERIFIED_CUSTOM_SUBSET / YELLOW`
- **What Remains:** Reproduce the official evaluation protocol using external evaluation packages (`pycocoevalcap`, official grounding metrics) against the verified 9,350 image set.

### Yuan-CDVQA
- **Current Truth:** Authentic official annotations were acquired directly from the official paper repository (`YZHJessica/CDVQA`):
  - `Test_questions.json`: 39,686 questions
  - `Test_answers.json`: 39,686 answers
  - `Test_images.json`: 15,488 image records
  The adapter logic (`cdvqa/official_adapter.py`) correctly parses this manifest, links question IDs to image IDs, and verifies metadata structure. However, the raw image rasters (the actual satellite image files referenced by the manifest) are hosted separately on external Baidu Wangpan/Google Drive links that require authenticated download and are **not yet locally populated**.
- **Critical Constraint:** Because the raw rasters are absent locally, **no genuine CDVQA image inference has been performed yet**, and **no CDVQA accuracy score exists**. No synthetic substitute images were used.
- **Status:** `ANNOTATIONS_AVAILABLE_IMAGES_UNAVAILABLE / YELLOW`
- **What Remains:** The incoming team member must obtain the authentic Yuan-CDVQA image archives before running genuine change-based VQA evaluations.

### RSVQA
- **Current Truth:** The official RSVQA (Low Resolution / High Resolution) dataset has not been verified or acquired locally due to public mirror access restrictions (Zenodo API restrictions).
- **Status:** `DATASET_NOT_VERIFIED / RED`
- **What Remains:** Acquire and verify authentic RSVQA archives if needed for the broader benchmark story.

---

## 5. IMPORTANT SCIENTIFIC CORRECTIONS

# DO NOT CLAIM THESE THINGS

For the integrity of the project and adherence to scientific standards, all future contributors must strictly follow these rules:

1. **Do NOT claim EuroSAT pairs are CDVQA data:** EuroSAT images are single-date classification patches. Any synthetic temporal pairing of distinct EuroSAT patches is NOT authentic bi-temporal change detection or CDVQA data. EuroSAT may only be cited as an auxiliary land-cover classification dataset.
2. **Do NOT claim synthetic patches are BigEarthNet:** The 1,000 local synthetic patches used for pipeline verification are not real satellite imagery.
3. **Do NOT cite 0.8421 Micro-F1 as a BigEarthNet score:** That score was achieved on synthetic validation patches and must never be represented as an official or genuine BigEarthNet benchmark.
4. **Do NOT represent VRSBench 20%, 0.0618, 0.4200 as official VRSBench scores:** These are custom internal diagnostic measurements. Do not compare them against published state-of-the-art tables without reproducing the official protocol.
5. **Do NOT describe Optical-SAR as a learned deep fusion network:** The current implementation uses an evidence-level / dual-branch heuristic fusion architecture, combining independent visual features and raster statistics. It is not an end-to-end trained cross-attention deep fusion model.
6. **Do NOT equate unit tests or HTTP 200 responses with real model inference:** Passing a test or returning HTTP 200 demonstrates that the API contract and data pipeline are operational; it does not prove real-world visual domain accuracy.
7. **Do NOT claim hidden ISRO or SAC evaluation results:** No proprietary ISRO/SAC validation has been conducted. All evaluations must strictly report verified open benchmarks with explicit provenance.

---

## 6. CURRENT TEST STATUS

All automated tests in the repository pass cleanly:

- **Total Tests Collected:** 92
- **Test Result:** **92 passed, 0 failed, 0 skipped/deselected** (Execution time: ~38.7s)
- **Key Test Modules Covered:**
  - `tests/test_benchmark_evaluators.py`: **7/7 passed**, including `test_yuan_cdvqa_manifest_parsing_and_alignment`, `test_adapter_rejects_synthetic_bitemporal_pairs`, and unconfigured dataset fallbacks.
  - `tests/test_optical_sar_specialist.py`: Contract and dual-raster handling verified.
  - `tests/test_agent_orchestration_phase5_4.py`: Agentic intent routing verified.
  - `tests/test_single_image_vqa.py`: GeoTIFF and single-image VQA routes verified.
  - `tests/test_phase5_remote_sensing_adaptation.py`: Non-fabrication guards and schema verifications passed.
- **Backend Import Verification:** `backend.main` and `backend.api.query` import cleanly with all 5 specialist services registered.
- **Frontend Build Verification:** `tsc && vite build` builds cleanly in ~2.6s with zero errors.

---

## 7. WHAT HAS BEEN ACHIEVED

The project has reached a high level of prototype maturity and scientific rigor:

- **Agentic Query Routing:** An intelligent router analyzes multimodal inputs and natural language queries to dispatch tasks to appropriate specialists.
- **Modular Specialist Architecture:** Five specialized services (Gemini VLM, ChangeFormer, ChangeVQA, Optical-SAR, and Geospatial Raster) plug into a unified registry.
- **Robust GeoTIFF Processing:** Real remote-sensing raster handling via Rasterio, extracting spatial bounds, CRS, band metadata, nodata masks, and percentile-normalized RGB visualization.
- **Change Analysis Pipeline:** Full integration with ChangeFormerV6 (supporting WSL2 execution) and bi-temporal image pair processing.
- **Optical-SAR Evidence Pipeline:** Structured dual-branch handler for complementary optical and radar analysis.
- **Authentic VRSBench Acquisition:** 9,350 official evaluation images and ground truth JSON annotations recovered from the author-verified mirror.
- **Official Yuan-CDVQA Manifest Ingestion:** Official test questions (39k), answers (39k), and image metadata parsed with strict pair validation.
- **Scientific Non-Fabrication Safeguards:** Provenance tracking (`data/manifests/dataset_provenance.json`), explicit status badges (`PIPELINE_VALIDATION_ONLY`, `DATASET_NOT_PRESENT`), and assertions preventing synthetic data masquerading as benchmarks.
- **Comprehensive Test Suite:** 92 end-to-end and unit tests ensuring zero regressions.

---

## 8. WHAT IS LEFT

### P0 — Immediate Priority
1. **Obtain authentic Yuan-CDVQA image rasters:** Download the raw image files matching `Test_images.json`.
2. **Verify before/after temporal pairs:** Confirm geographic alignment, CRS/resolution match, and valid timestamps for paired scenes.
3. **Run 10–20 genuine smoke-test samples:** Execute end-to-end inference on a small batch of authentic pairs first before attempting large runs.
4. **Evaluate CDVQA:** Measure real Exact Match accuracy against official annotations.
5. **Ensure ChangeFormer execution reliability:** Ensure local/WSL checkpoint paths are clearly configured in `.env`.

### P1 — Benchmark Story & Validation
6. **Reproduce official VRSBench evaluation protocol:** Implement standard metric packages (BLEU, METEOR, ROUGE, CIDEr, Acc@0.5/0.7).
7. **Obtain/verify RSVQA:** Resolve repository/mirror access for RSVQA-LR.
8. **Genuine BigEarthNet evaluation:** Acquire a verified authentic subset from TU Berlin / BIFOLD and compute genuine multi-label classification scores.

### P2 — Demo & Product Improvements
9. **Frontend visualization polish:** Enhance side-by-side swipe comparisons for temporal and Optical-SAR pairs.
10. **Evidence overlays:** Render interactive bounding boxes directly on top of the raster canvas.
11. **Downloadable report generation:** Add PDF/Markdown summary export for analyst queries.
12. **Confidence presentation:** Display granular uncertainty indicators and execution time breakdowns.
13. **Input validation UX:** Provide user-friendly warnings for unsupported projections or corrupted rasters.
14. **Final demo rehearsal:** Prepare 3–4 standard walkthrough scenarios showcasing VQA, change detection, and optical-SAR queries.

---

## 9. NEXT RECOMMENDED PHASE (Phase 5.11)

**Recommendation for Phase 5.11:**
> "Attempt to obtain the authentic Yuan-CDVQA image rasters from the official project sources. If acquired, run a small smoke-test of 10–20 authentic samples through the ChangeVQA specialist to verify end-to-end inference. If acquisition fails after reasonable attempts due to hosting/download barriers, do NOT spend days chasing missing image mirrors—proceed immediately to final demo preparation, UI polish, and presentation packaging using the currently working capabilities."

---

## 10. HOW TO RUN THE PROJECT

### 1. Prerequisites
- Windows 10/11 with Python 3.10+ (tested with Python 3.11 in `.venv`).
- Node.js 18+ and npm.
- (Optional for ChangeFormer) WSL2 with Ubuntu.

### 2. Backend Setup & Run
```bash
# From repository root:
# 1. Activate virtual environment
.venv\Scripts\activate

# 2. Copy environment variables
copy .env.example .env
# Edit .env to add your GEMINI_API_KEY if testing live Gemini VLM

# 3. Start backend server
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
```
API Documentation will be available at `http://127.0.0.1:8000/docs`.

### 3. Frontend Setup & Run
```bash
# Open a new terminal in frontend directory:
cd frontend

# 1. Install dependencies
npm install

# 2. Start Vite dev server
npm run dev
```
Open `http://localhost:5173` in your browser.

### 4. Running Automated Tests
```bash
# From repository root:
.venv\Scripts\python.exe -m pytest -v
```

### 5. Running Benchmark Evaluators
```bash
# Run the complete evaluation suite across all configured benchmarks:
.venv\Scripts\python.exe -m eval.run_all_evaluations
```

---

## 11. IMPORTANT FILES

| File / Directory | Purpose |
|------------------|---------|
| `backend/main.py` | FastAPI application entry point, lifespan management, route registration. |
| `backend/api/query.py` | Core `/api/query` multimodal dispatch and routing controller. |
| `backend/services/query_router.py` | Agentic intent classifier and specialist router. |
| `backend/services/specialist_registry.py` | Specialist registry and dynamic invocation dispatcher. |
| `backend/services/gemini_specialist.py` | Multimodal VLM integration for VQA, captioning, and grounding. |
| `backend/services/changeformer_specialist.py` | Bi-temporal change detection wrapper (WSL2 / local runtime). |
| `backend/services/change_vqa_specialist.py` | Combined change detection and visual reasoning specialist. |
| `backend/services/optical_sar_specialist.py` | Optical + SAR dual-branch evidence fusion service. |
| `backend/services/geospatial_raster.py` | Rasterio geospatial reader, band normalization, nodata masking. |
| `cdvqa/official_adapter.py` | Official Yuan-CDVQA annotation parser and pair validator. |
| `cdvqa/dataset.py` & `cdvqa/train.py` | CDVQA dataset loader and training pipeline scripts. |
| `eval/common.py` | `EvaluationResult` dataclass and `BaseEvaluator` protocol. |
| `eval/vrsbench_evaluator.py` | VRSBench evaluation harness with custom diagnostic metrics. |
| `eval/cdvqa_evaluator.py` | Yuan-CDVQA benchmark evaluation harness. |
| `eval/run_all_evaluations.py` | Master runner producing `benchmark_evaluation_summary.json`. |
| `data/manifests/dataset_provenance.json` | Authoritative record of dataset URLs, mirrors, hashes, and licenses. |
| `docs/benchmark_status.md` | Quantitative benchmark status report with scientific status badges. |
| `frontend/src/` | React 19 application components, styles, and UI state management. |
| `tests/` | Complete 92-test verification suite. |

---

## 12. HANDOVER CHECKLIST

### Already Done
- [x] Query router and multi-specialist backend implemented.
- [x] Single-image VQA and scene captioning functional via Gemini VLM.
- [x] Multi-band GeoTIFF handling and contrast normalization implemented.
- [x] ChangeFormerV6 bi-temporal change detection specialist integrated.
- [x] Optical + SAR dual-branch evidence pipeline implemented.
- [x] Official VRSBench 9,350 evaluation images recovered and diagnostic evaluation run.
- [x] Official Yuan-CDVQA annotations (39k questions/answers) recovered and adapter implemented.
- [x] Provenance tracking and scientific non-fabrication badges enforced.
- [x] Full test suite (92 tests) passing cleanly.
- [x] Backend imports and frontend build verified.
- [x] Git repository cleaned of large binaries, archives, and secrets.

### Remaining
- [ ] Acquire authentic image rasters for Yuan-CDVQA (`Test_images.json`).
- [ ] Run 10–20 authentic sample validations on CDVQA pipeline.
- [ ] Reproduce standard VRSBench evaluation metrics (BLEU, METEOR, CIDEr).
- [ ] Resolve authentic access for BigEarthNet and RSVQA.
- [ ] Enhance frontend interactive overlays and exportable reports.
- [ ] Finalize end-to-end presentation and demo script.

---

## 13. FINAL PROJECT STATUS

**Overall Status:**  
**YELLOW — Strong prototype & complete infrastructure; core visual and geospatial pipelines functional, but benchmark validation requires authentic image archives for CDVQA/BigEarthNet.**

---

### TL;DR FOR THE NEXT TEAMMATE

> SatQuery AI is a functional, architecturally sound vision-language system for remote sensing. The agentic query router, GeoTIFF processing, Gemini VLM, ChangeFormer wrapper, and Optical-SAR pipelines are fully coded, integrated, and verified by 92 passing tests.
> 
> Your primary technical task is **NOT** writing new models from scratch. Instead:
> 1. In **Phase 5.11**, obtain the raw satellite images for **Yuan-CDVQA** (the 39,686 question annotations are already parsed in `data/raw/cdvqa_official/`). Test 10–20 real pairs first.
> 2. Do **NOT** report synthetic data (BigEarthNet synthetic patches or synthetic EuroSAT pairs) as real benchmark results. Follow the rules in Section 5 strictly.
> 3. If image acquisition proves too difficult, pivot immediately to polishing the frontend and preparing the final demo using the already working single-image, ChangeFormer, and Optical-SAR capabilities.
