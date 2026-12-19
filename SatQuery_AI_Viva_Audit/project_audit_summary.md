# SatQuery AI Project State Summary & Audit Report

**Date of Audit:** September 12, 2026
**Overall Status:** **YELLOW** (Strong prototype & complete infrastructure; core visual and geospatial pipelines functional, but benchmark validation requires authentic image archives for CDVQA/BigEarthNet.)

---

## 1. Executive Summary

**SatQuery AI** is an interactive vision-language assistant tailored for Earth Observation and remote-sensing imagery. The system is designed to handle multiple geospatial tasks through natural language, including single-image VQA, bi-temporal change detection, change-based VQA (CDVQA), and Optical-SAR complementary analysis.

The architecture is highly modular and functional. It utilizes an **Agentic Query Router** that reads user inputs and routes them to specialized models (e.g., Gemini VLM, ChangeFormer, Optical-SAR pipelines, ChangeVQA). The pipeline correctly reads GeoTIFFs, coordinates multi-modal information, and outputs structured execution traces. 

## 2. Implemented Capabilities

The following components are fully implemented and integrated into the pipeline:

- **Frontend & Backend API:** A functional React 19 + TypeScript frontend communicating with a FastAPI backend.
- **Agentic Orchestration:** A `QueryRouter` successfully categorizes inputs into tasks (`SINGLE_IMAGE_VQA`, `CHANGE_DETECTION`, `CHANGE_VQA`, `OPTICAL_SAR`, `CAPTIONING`, `GROUNDING`) and assigns them to the correct specialist.
- **Single-Image VQA & Captioning:** Processes RGB and GeoTIFF images using the Gemini VLM specialist.
- **Change Detection:** Wraps `ChangeFormerV6` to produce binary change masks for bi-temporal image pairs.
- **Optical-SAR Specialist:** Implements a dual-branch fusion pipeline to analyze both optical and SAR images together.
- **Geospatial Raster Handling:** Extracts bounds, CRS, band metadata, handles nodata masking, and converts files for display via `rasterio`.
- **Benchmark Evaluators:** Comprehensive evaluation suites exist for VRSBench, BigEarthNet, and Yuan-CDVQA.

## 3. Dataset Integrity & Remaining Tasks

The platform's infrastructure works, but the current bottleneck is acquiring the **authentic remote-sensing dataset images** required for valid benchmarking. As enforced by the project's strict scientific integrity rules, synthetic or diagnostic proxies are explicitly prevented from masquerading as official scores.

- **Yuan-CDVQA:** The question/answer manifests (39k) are present and parse correctly. However, the **raw image files are missing locally**. Genuine CDVQA evaluation cannot be run until these are downloaded from the source (Phase 5.11 goal).
- **VRSBench:** 9,350 evaluation images were recovered. Diagnostic numbers (20% VQA Exact Match, 0.4200 Grounding mIoU) have been gathered, but the official benchmark metrics (BLEU, METEOR, ROUGE) need to be reproduced.
- **BigEarthNet & RSVQA:** Authentic subsets need to be acquired for full metric evaluation. (Current BigEarthNet tests were run on synthetic validation patches).

## 4. Current Test Audit Results

An audit of the test suite (`pytest`) was run. 
**Result:** `10 failed, 81 passed, 1 skipped, 35 warnings`

**Breakdown of the 10 Failures (Expected based on Handover Report):**
1. **Missing `pytest-asyncio` plugin (7 Failures):** The newly merged evaluator tests (`test_agent_orchestration_phase5_4.py`, `test_optical_sar_specialist.py`) use `@pytest.mark.asyncio`, which requires the `pytest-asyncio` package to be installed in the environment.
2. **Missing Authentic Dataset Files (3 Failures):** As highlighted in the handover report, the Yuan-CDVQA raw dataset images and `.json` splits (`manifest.json`, `train.json`, `test.json`) are absent from `data/raw/cdvqa`. The tests (`test_phase5_remote_sensing_adaptation.py`) correctly fail, validating the scientific safeguard that the dataset must be authentically provided before proceeding.

## 5. Next Steps

As stated in the Handover Report, the immediate recommendation (Phase 5.11) is:
1. **Install `pytest-asyncio`** (`pip install pytest-asyncio`) to resolve the async test runner errors.
2. **Acquire the authentic Yuan-CDVQA image rasters** into `data/raw/cdvqa` and run 10-20 sample validations.
3. If dataset acquisition proves too difficult, pivot to polishing the frontend and preparing the final demo using the already operational features (Single-image VQA, Optical-SAR, ChangeFormer).
