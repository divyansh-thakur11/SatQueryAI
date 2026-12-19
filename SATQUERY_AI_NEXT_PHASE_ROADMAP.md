# SatQuery AI — Next Phase Roadmap (From 70.8% to 90%+ Official Compliance)

With verified compliance against ISRO/SAC Problem Statement ID 26167 now at **70.8%** (7 categories Fully Implemented, 3 Partially Implemented, 0 Blocked/UI-Only, and 324/324 active automated tests passing), the remaining **29.2%** gap is concentrated in five well-defined technical areas. This roadmap outlines the concrete engineering and ML steps required to advance SatQuery AI from **70.8%** to **90%+** compliance.

---

## 1. Priority 1: Domain-Adapted Remote-Sensing VLM Integration (Category B: `0.0` $\rightarrow$ `1.0`)
- **Current Gap:** Generalist VLM reasoning currently relies on Google Gemini (`gemini-3.6-flash`) via cloud API, whereas Category B of Problem Statement 26167 specifies a domain-adapted remote-sensing vision-language model (e.g., GeoChat, RSGPT, SkyEyeGPT, or a QLoRA fine-tuned Qwen2-VL / LLaVA checkpoint trained on VRSBench).
- **Action Plan:**
  1. Fine-tune or quantize (4-bit AWQ/GGUF) an open-weights remote-sensing VLM (such as **GeoChat-7B** or **Qwen2-VL-7B-Instruct** LoRA-adapted on `VRSBench` training split captions, VQA, and referring expressions).
  2. Implement a `LocalRSVLMProvider(VisionModelProvider)` in [backend/services/vision.py](file:///c:/Users/mishr/.vscode/SatQueryAI/backend/services/vision.py) so all VQA, captioning, and grounding queries execute locally without cloud API rate limits (`429 RESOURCE_EXHAUSTED`).
- **Expected Compliance Impact:** Category B moves from `0.0` to `1.0` (**+8.3%** overall compliance).

---

## 2. Priority 2: Native Multi-Band ($>3$ Bands) Multispectral Processing & Spectral Indices (Category D: `0.0` $\rightarrow$ `1.0`)
- **Current Gap:** While `SingleRasterValidator` reads arbitrary multi-band GeoTIFFs (e.g., 4-band RGB+NIR or 12-band Sentinel-2 L2A), downstream inference converts rasters to 3-channel RGB tensors.
- **Action Plan:**
  1. Add a `MultispectralIndexService` in `backend/services/` that computes calibrated pixel-level **NDVI** ($\frac{\text{NIR} - \text{Red}}{\text{NIR} + \text{Red}}$), **NDWI** ($\frac{\text{Green} - \text{NIR}}{\text{Green} + \text{NIR}}$), and **NDBI** when $\ge 4$-band GeoTIFFs are uploaded, saving false-color and index heatmap PNGs to `data/outputs/`.
  2. Once authenticated access to **BigEarthNet v2.0** (10-band/12-band Sentinel-2 patches) is approved, adapt a 10-channel ResNet-50 / ViT backbone (`conv1` accepting 10 spectral bands) for multi-label land-cover classification.
- **Expected Compliance Impact:** Category D moves from `0.0` to `1.0` (**+8.3%** overall compliance).

---

## 3. Priority 3: Spatial Referring-Expression Grounding & Bounding-Box Localization (Category C: `0.5` $\rightarrow$ `1.0`)
- **Current Gap:** Single-image VQA, captioning, and 10-class land-cover classification are operational, but single-image spatial grounding (`TaskType.GROUNDING`) currently returns natural-language descriptions without calibrated `[x1, y1, x2, y2]` bounding boxes (resulting in `UNSUPPORTED_BOUNDING_BOX` on `VRSBench_EVAL_referring.json`).
- **Action Plan:**
  1. Integrate a remote-sensing rotated/horizontal bounding-box grounding specialist (e.g., GeoChat grounding head, GroundingDINO fine-tuned on DIOR-RSVG / VRSBench referring expressions) into `SpecialistRegistry` for `TaskType.GROUNDING`.
  2. Evaluate predicted `[x1, y1, x2, y2]` boxes against `data/benchmarks/vrsbench/VRSBench_EVAL_referring.json` (`16,159` samples) using `@IoU=0.5` and `@IoU=0.7`.
- **Expected Compliance Impact:** Category C moves from `0.5` to `1.0` (**+4.2%** overall compliance).

---

## 4. Priority 4: Trained Deep Neural Optical-SAR Fusion & Dedicated SAR Backbone (Categories E & G: `0.5` $\rightarrow$ `1.0`)
- **Current Gap:** `OpticalSARSpecialist` currently extracts quantitative optical reflectance and SAR backscatter statistics (dB, speckle CV, specular water mask, double-bounce scatterer clusters, cross-modal concordance) through dual algorithmic branches + VLM synthesis, rather than a trained deep neural fusion checkpoint.
- **Action Plan:**
  1. Train or load a dual-encoder Sentinel-1/Sentinel-2 checkpoint (e.g., on **SEN12MS** or **BigEarthNet-MM** pairing Sentinel-1 VV/VH SAR with Sentinel-2 MSI) and register it as the neural backbone inside `OpticalSARSpecialist` and a standalone `SARSpecialist` for single-image SAR queries.
- **Expected Compliance Impact:** Categories E and G move from `0.5` to `1.0` (**+8.3%** overall compliance, bringing total compliance to **100%**).
