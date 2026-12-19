# SATQUERY AI
# COMPLETE PROJECT TECHNICAL & PRESENTATION REPORT

## 1. Executive Summary

### CURRENT SYSTEM
SatQuery AI currently implements a functional multimodal remote-sensing analysis pipeline. It features a React/Vite frontend and a FastAPI Python backend that orchestrates multiple AI "specialists" (Gemini VLM, ResNet18 for Land Cover, ChangeFormerV6 for Change Detection) to answer natural-language queries about uploaded satellite imagery. The system correctly handles Single, Bi-Temporal, and Optical+SAR image uploads and provides execution traces and PDF report generation.

### PROJECT VISION
The vision for SatQuery AI is to be a fully autonomous, production-ready Geospatial Intelligence platform that can query live satellite streams, perform complex temporal analysis over massive areas, and run specialized Vision-Language Models entirely on-edge without relying on external generic APIs.

---

## 2. What is SatQuery AI?

**One sentence:**
SatQuery AI is an interactive AI assistant that allows users to analyze satellite imagery simply by asking questions in plain English.

**30-second explanation:**
Traditionally, analyzing satellite data requires complex software and geospatial expertise. SatQuery AI changes this by combining Computer Vision with Vision-Language Models. You just upload an image—or a pair of before-and-after images—and ask a question like "What changed here?" or "Classify this land cover." The system routes your image to specialized AI models and returns a clear, natural-language answer along with visual evidence.

**1-minute explanation:**
SatQuery AI bridges the gap between raw remote-sensing data and actionable intelligence. It provides a web dashboard where users can upload single images, bi-temporal pairs, or cross-modal (Optical + SAR) data. Under the hood, a FastAPI backend uses an Agent Controller to inspect the query and route it to the right "Specialist." For land cover, it uses a custom EuroSAT-adapted ResNet18 model. For change detection, it runs ChangeFormerV6. For general visual reasoning, it falls back to Google's Gemini VLM. The results are fused into a single answer with an auditable execution trace.

**Technical explanation:**
SatQuery AI is a multi-specialist orchestrated retrieval and inference engine. It utilizes a React/Vite frontend communicating via REST with a FastAPI backend. The backend implements a deterministic Agent Controller that parses incoming `InputBundle`s and routes them to specialized PyTorch models (ResNet18 for classification, ChangeFormer for segmentation) or the Gemini GenAI API for zero-shot VQA. It enforces strict provenance tracking and returns a fused `QueryResponse` containing predictions, confidence metrics, and spatial evidence.

---

## 3. Problem Statement

### What problem are we solving?
Making satellite imagery accessible and interrogable. Currently, extracting insights from satellite images requires expensive GIS software and highly trained geospatial analysts. 

### Why is this problem difficult?
- **Complexity of remote-sensing imagery:** Unlike regular photos, satellite images contain complex features, high-resolution textures, and specific sensor noise.
- **Multiple Modalities:** Analysts use Optical (RGB/Multispectral) data for visual features, and SAR (Synthetic Aperture Radar) data for structural and weather-independent observation. 
- **Geospatial Context:** Models need to understand spatial relationships (e.g., changes over time).
- **Technical Expertise:** Asking arbitrary questions about images is hard because traditional models are single-task (only detect, or only classify). Integrating natural language requires complex Vision-Language Models (VLMs).

---

## 4. Proposed Solution

**Conceptual Flow:**
User → Uploads Remote Sensing Imagery → Enters Natural Language Query → System Processes Image + Query → AI Pipeline → Analysis → Result → Human Readable Interpretation.

**ACTUAL Implementation:**
1. **User** opens the React dashboard (`/analysis`).
2. **User** uploads imagery (Single, Bi-Temporal, or Cross-Modal) via the `ImageSourcePanel`.
3. **User** types a natural language query in the `AIQueryPanel` (e.g., "Classify this area").
4. **Frontend** POSTs to `/api/query` (with image IDs and query text).
5. **FastAPI Backend** (`query.py`) normalizes the request into an `InputBundle`.
6. **Agent Controller** (`agent_controller.py`) plans the task and selects the right Specialist from the `SpecialistRegistry`.
   - *Example:* If task is `LAND_COVER_CLASSIFICATION`, it routes to `LandCoverSpecialist`.
7. **Specialist** loads the image, normalizes it (e.g., 64x64 ImageNet for EuroSAT), and runs PyTorch inference, or calls the Gemini API via `VisionService`.
8. **Result Fusion** compiles the answer, spatial evidence, and execution trace.
9. **Frontend** renders the answer, confidence score, execution timeline, and offers JSON/PDF export.

---

## 5. Current Feature Set

| Feature | Status | Where implemented | How it works |
| ------- | ------ | ----------------- | ------------ |
| Image Upload | IMPLEMENTED | `client.js` / `upload.py` | Multipart form POST; saves files to local `data/uploads` folder. |
| Single Image Analysis | IMPLEMENTED | `ImageSourcePanel.jsx` | User uploads 1 image, queries it using VQA/Gemini or Land Cover models. |
| Bi-temporal Analysis | IMPLEMENTED | `ChangeDetectionSpecialist` | Uploads "Before" and "After" images. Backend routes to `ChangeFormerV6`. |
| Cross-Modal (Optical + SAR) | PARTIALLY IMPLEMENTED | UI implemented, backend handles routing | UI supports slots for Optical and SAR. Fallback to Gemini for answering. |
| Natural-language queries | IMPLEMENTED | `AIQueryPanel.jsx` / `query.py` | User types query. Handled by backend `TaskPlanner` to route intent. |
| Land Cover Classification | IMPLEMENTED | `landcover_specialist.py` | PyTorch ResNet18 trained on EuroSAT dataset inference locally. |
| Change Detection | IMPLEMENTED | `change_detection_specialist.py` | `ChangeFormerV6` on LEVIR-CD data (requires WSL or local PyTorch config). |
| AI Assistant / VLM | IMPLEMENTED | `gemini_specialist.py` | Uses Google Gemini API (`google-genai` SDK) to act as generalist VLM. |
| Execution Trace / History | IMPLEMENTED | `agent_controller.py` | Returns a strict JSON trace of what models were invoked and how long they took. |
| Export Report | IMPLEMENTED | `client.js` / `api/report.py` | Generates downloadable JSON/PDF audit reports of the analysis. |
| Database/Persistent History | NOT FOUND | - | Saves to local disk, no DB found. History disappears on refresh. |

---

## 6. User Journey

1. **User opens SatQuery AI:** Lands on the `/` Home page.
2. **User clicks Launch:** Navigates to the `/analysis` workspace.
3. **User selects mode:** Chooses Single, Bi-Temporal, or Optical+SAR tabs in the left panel.
4. **User uploads imagery:** Selects `.jpg`, `.png`, or `.tif` files. They appear in the center `SatelliteViewer`.
5. **User enters query:** Types "What changed between these images?" in the right `AIQueryPanel`.
6. **User clicks Analyze:** The frontend locks the input and shows a scanning loader.
7. **Backend processes:** `AgentController` identifies the query as `CHANGE_DETECTION`, routes images to `ChangeDetectionSpecialist`.
8. **AI Inference:** The PyTorch model generates a change mask.
9. **Result Displayed:** Frontend updates with the text answer, execution trace (showing ms duration), and overlays the binary change mask on the image.

---

## 7. System Architecture

```text
                         USER
                           │
                           ▼
                  ┌─────────────────┐
                  │  SatQuery UI    │
                  │ (React + Vite)  │
                  └────────┬────────┘
                           │ POST /api/query
                           ▼
                  ┌─────────────────┐
                  │  FastAPI (App)  │
                  └────────┬────────┘
                           │
             ┌─────────────┴─────────────┐
             ▼                           ▼
      Input Validation              Task Planner
             │                           │
             └─────────────┬─────────────┘
                           ▼
                   Agent Controller
                           │
            ┌──────────────┼──────────────┐
            ▼              ▼              ▼
       LandCover    ChangeDetection     Gemini
      Specialist      Specialist      Specialist
       (ResNet)     (ChangeFormer)    (API Call)
            │              │              │
            └──────────────┼──────────────┘
                           ▼
                     Result Fusion
                           │
                           ▼
                     JSON Response
```

---

## 8. Technology Stack

| Layer      | Technology | Why used |
| ---------- | ---------- | -------- |
| Frontend   | React 19 + Vite | Fast compilation, component-based UI. |
| Styling    | Tailwind CSS + Lucide Icons | Utility-first rapid styling and clean modern icons. |
| Backend    | FastAPI (Python 3.10+) | High performance, async, auto-generates OpenAPI docs. |
| AI/ML      | PyTorch + Torchvision | Runs local ResNet18 and ChangeFormer models. |
| AI APIs    | Google Gemini API (`google-genai`) | Powerful zero-shot multimodal reasoning fallback. |
| Database   | Local File System | Simple storage in `data/uploads` and `data/outputs`. |
| Deployment | Local/Dev Server | Currently relies on `npm run dev` and `uvicorn main:app`. |

---

## 9. Frontend Architecture

The frontend is a React application bundled with Vite. It does not use Next.js.
- **State Management:** React `useState` and props passing. No Redux or Context API is heavily used.
- **Styling:** Custom CSS (`index.css`) combined with Tailwind. Heavy use of "glassmorphism" (`glass-panel`).
- **Components:**
  - `App.jsx`: Main entry point, handles simple routing.
  - `ImageSourcePanel.jsx`: Handles multi-tab image uploads and metadata display.
  - `SatelliteViewer.jsx`: Center stage, renders images and overlays result masks.
  - `AIQueryPanel.jsx`: Right sidebar, handles query input, API submission, and renders the result + execution trace.
  - `client.js`: Abstraction layer for all `fetch` API calls.

---

## 10. Routing

Implemented via simple conditional rendering (`useRoute` custom hook) in `App.jsx`. There is no `react-router-dom`.

| Route | Page | Purpose | Status |
| ----- | ---- | ------- | ------ |
| `/` | `Home.jsx` | Landing page hero and introduction | IMPLEMENTED |
| `/analysis` | `Analysis.jsx` | The main workspace | IMPLEMENTED |

---

## 11. Backend Architecture

- **Entry Point:** `main.py` configures CORS, Mounts Routers, and starts Uvicorn.
- **Config:** `config.py` loads environment variables (`.env`) using `pydantic-settings`.
- **Controllers/Routers:** `api/upload.py`, `api/query.py`, `api/report.py`.
- **Services:** Heavy business logic lives in `services/`.
  - `agent_controller.py`: The brain that orchestrates requests.
  - `vision.py`: Abstract wrapper for the Gemini/Mock APIs.
  - `specialist_base.py`: Abstract Base Class for AI models.
- **Models/Schemas:** `models/schemas.py` uses Pydantic for request validation.

---

## 12. API Layer

| Endpoint | Method | Purpose | Input | Output | Status |
| -------- | ------ | ------- | ----- | ------ | ------ |
| `/api/upload` | POST | Upload images | `multipart/form-data` | JSON (image_id, url) | IMPLEMENTED |
| `/api/query` | POST | Analyze imagery | JSON (image_ids, query, input_type) | JSON (answer, metadata, trace) | IMPLEMENTED |
| `/api/report` | POST | Generate Audit | JSON (query, response data) | PDF or JSON blob | IMPLEMENTED |
| `/api/images/{id}`| GET | Fetch image | Path param (image_id) | Image File | IMPLEMENTED |
| `/health` | GET | Status check | None | JSON (status, version) | IMPLEMENTED |

---

## 13. Frontend → Backend Data Flow

1. `AIQueryPanel.jsx` calls `queryImage(uploadInfo, query)` in `client.js`.
2. `client.js` formats payload and sends `POST /api/query`.
3. `query.py` receives `QueryRequest` schema.
4. `query.py` calls `_build_input_bundle()` to find files on disk and build an `InputBundle`.
5. `query.py` calls `AgentController.process_query()`.
6. `AgentController` calls `TaskPlanner` to figure out intent (e.g. `TaskType.LAND_COVER_CLASSIFICATION`).
7. `AgentController` queries `SpecialistRegistry` and picks `LandCoverSpecialist`.
8. `LandCoverSpecialist.execute()` runs PyTorch inference and returns `SpecialistOutput`.
9. `AgentController` fuses results and returns `QueryResponse`.
10. `client.js` resolves the promise, `AIQueryPanel.jsx` renders `localResult`.

---

## 14. AI / ML Architecture

The system uses a **Multi-Specialist Orchestration Engine**. Instead of one massive model, it uses narrow experts:

1. **GeminiSpecialist (Gemini 1.5 Flash / 3.1 Flash-Lite):** Generalist VLM used for visual question answering, captioning, and fallback reasoning. Chosen for fast multimodal zero-shot capabilities.
2. **LandCoverSpecialist (ResNet18):** PyTorch CNN fine-tuned on the EuroSAT dataset. Chosen because VLMs are often bad at strict land-cover classification. Inputs are 64x64 RGB, outputs are 10 classes (Forest, Highway, River, etc.).
3. **ChangeDetectionSpecialist (ChangeFormerV6):** Transformer-based segmentation model fine-tuned on LEVIR-CD. Given two images, it produces a binary mask of changed pixels. Chosen for state-of-the-art spatial change detection.
4. **MockProvider:** Used when no API keys or local models are available. Returns hardcoded strings.

---

## 15. Remote Sensing Concepts (Terms to Know)

- **Remote Sensing:** Scanning the earth from satellite or aircraft. *Relevance:* This is the core data SatQuery processes.
- **Optical Imagery:** Standard images captured in the visible light spectrum (RGB). *Relevance:* The primary input for the ResNet and VQA models.
- **SAR (Synthetic Aperture Radar):** Radar pulses that bounce off the earth. Works through clouds and at night. *Relevance:* SatQuery UI supports Optical+SAR cross-modal analysis.
- **Multispectral:** Images with bands beyond visible light (like Near-Infrared). *Relevance:* Used for vegetation and water indices.
- **VLM (Vision-Language Model):** AI that understands both text and images. *Relevance:* Enables users to ask natural language questions instead of writing code.
- **Change Detection:** Comparing two images of the same area over time to find differences (e.g., new buildings). *Relevance:* Powered by the ChangeFormer model.

---

## 16. Dataset Analysis

| Dataset | Modality | Purpose | Actual usage | Status |
| ------- | -------- | ------- | ------------ | ------ |
| **EuroSAT** | Optical/Multispectral | Land-cover classification | Used to train the ResNet18 `landcover_specialist`. | IMPLEMENTED |
| **LEVIR-CD** | Optical | Change detection | Used to train the `ChangeFormerV6` model. | IMPLEMENTED |
| **VRSBench / CDVQA** | Optical | Visual Question Answering | Scripts exist in `cdvqa/` but rely on local configuration to run. | PARTIALLY IMPLEMENTED |

*Note: The datasets themselves are not shipped in the repo due to size, but the models trained on them are integrated.*

---

## 17. Data Processing Pipeline

**For Land Cover (ResNet18):**
Raw Image → Loaded via PIL/Rasterio → Resized to 64x64 → Converted to PyTorch Tensor → Normalized using ImageNet stats (mean=[0.485, 0.456, 0.406]) → Forward Pass → Softmax Probability → Result.

**For Gemini API:**
Raw Image → Loaded as bytes → Passed directly to Google GenAI SDK as an inline `Part` with mime-type → Inference.

---

## 18. Database & Storage

> **No persistent database was found in the current implementation.**

- **Images:** Stored temporarily on the local filesystem in `data/uploads/`.
- **Outputs (Masks):** Generated masks are stored in `data/outputs/`.
- **History:** State is held in React memory. If you refresh the page, the analysis history is lost.

---

## 19. External Services

| Service | Purpose | Used by | Credentials required | Status |
| ------- | ------- | ------- | -------------------- | ------ |
| Google Gemini API | General VQA and visual reasoning fallback | `gemini_specialist.py` | `GEMINI_API_KEY` | IMPLEMENTED |

---

## 20. Security

### Current Security Status:
- CORS is configured to allow localhost (`http://localhost:5173`).
- API Keys (`GEMINI_API_KEY`) are correctly read from `.env` and not hardcoded.
- File uploads do not strictly validate malicious files beyond checking mime-types and a max upload size (20MB).
- No user authentication or authorization exists. Anyone who accesses the UI can run inference.

### Recommended Improvements:
- Add JWT or session-based authentication.
- Implement strict file signature validation for uploaded `.tif`/`.png` files to prevent arbitrary file upload attacks.
- Add rate-limiting to the FastAPI routes.

---

## 21. Performance

- **Frontend:** React + Vite is highly performant. The UI utilizes a single-page architecture without heavy re-renders.
- **Backend:** FastAPI handles async requests excellently. 
- **Inference Bottleneck:** PyTorch models run on CPU by default unless `cuda` is explicitly available. ChangeFormer can be slow. Gemini relies on network latency.
- **Recommendations:** Implement a caching layer (Redis) for identical image hashes and queries. Add background task queues (Celery/RabbitMQ) for heavy change-detection tasks instead of holding the HTTP request open.

---

## 22. Error Handling

- **Frontend:** `AIQueryPanel` captures API errors and displays a clear "VALIDATION / ANALYSIS NOTICE" using an alert box.
- **Backend:** `AgentController` catches all specialist exceptions. It purposefully returns an `ExecutionStatus: failed` JSON block rather than a 500 Server Error crash, allowing the frontend to gracefully display the trace.
- **Model Loading:** If a PyTorch checkpoint is missing, it fails gracefully with a message indicating missing files.

---

## 23. UI/UX Analysis

**What is good?**
- Excellent visual hierarchy and glassmorphism styling.
- Intuitive 3-tab layout (Single, Bi-temporal, Cross-Modal).
- Execution trace timeline looks extremely professional and builds trust.
- PDF/JSON report export is a massive value-add for judges/enterprise.

**What feels like a prototype?**
- History is lost on refresh.
- Lack of a real user login or dashboard.

**What feels production-ready?**
- The AgentController tracing and modular AI panel.

---

## 24. Implemented vs Proposed

| Proposed Capability | Implemented? | Evidence | Gap |
| ------------------- | ------------ | -------- | --- |
| Natural Language UI | Yes | `AIQueryPanel.jsx` | None |
| Land Cover AI | Yes | `LandCoverSpecialist` | None |
| Change Detection | Yes | `ChangeDetectionSpecialist` | Needs local PyTorch/WSL setup to work fully. |
| Custom Trained VLM | No | `gemini_specialist.py` | Uses Google Gemini instead of a custom-hosted VLM. |
| Persistent History | No | No DB config | Disappears on refresh. |

---

## 25. Implementation Gaps

### Completed (Confidently Demonstrate)
- UI and Dashboard flow.
- Image Uploads and UI states.
- Fallback VQA via Gemini.
- Land Cover Classification via PyTorch.
- Execution Tracing and PDF Export.

### Partially Completed (Be Careful)
- Change Detection (Make sure the PyTorch environment is running locally before clicking analyze).
- Cross-Modal Analysis (UI works, but backend mostly just passes both images to Gemini).

### Future Scope
- Persistent Postgres Database for users and history.
- Real-time Satellite API integration (e.g., Sentinel Hub).

---

## 26. Demo Flow (3 Minutes)

**00:00 — Introduce problem:** "Analyzing satellite data today requires GIS experts. We built SatQuery AI to let anyone talk to satellite imagery."
**00:30 — Open application:** Show the dark-themed UI.
**00:45 — Single Image Demo:** Upload a EuroSAT image. Ask "Classify this land cover." Click Analyze.
**01:15 — Explain Result:** Show the answer. Point out the Execution Trace timeline, proving it routed to the local ResNet18 model.
**01:45 — Bi-Temporal Demo:** Switch tabs. Upload Before/After images. Ask "What changed?"
**02:15 — Explain Change Result:** Show the generated mask overlay and the pixel change stats. 
**02:45 — Enterprise Feature:** Click "Download PDF Report" and show the downloaded audit report to prove enterprise readiness.

---

## 27. Team Cheat Sheet

# "If You Know Nothing About The Project, Read This"

1. **What is SatQuery:** A web app where you upload satellite images and ask questions about them.
2. **How it works:** React frontend talks to a FastAPI backend. Backend looks at the question, picks the right AI model (ResNet, ChangeFormer, or Gemini), runs it, and sends back the answer.
3. **Tech Stack:** React, Vite, Tailwind, Python, FastAPI, PyTorch, Gemini API.
4. **Current Limitations:** We don't have a database (refreshing deletes history). Change detection requires a hefty local PyTorch installation to run properly. 
5. **Future Scope:** Connecting directly to live satellite APIs (Sentinel Hub) so users don't have to upload files manually.

---

## 28. Technical Viva / Judge Questions

### Q: Why use a VLM instead of traditional Computer Vision?
**Short Answer:** Flexibility. Traditional CV requires training a new model for every specific task. A VLM allows users to ask arbitrary questions without retraining.
**Detailed Answer:** We actually use a hybrid approach. For strict tasks like land cover, we route to a deterministic ResNet18 model. For arbitrary natural language questions, we route to the VLM (Gemini).

### Q: Why can't ChatGPT/Gemini simply analyze the satellite image?
**Short Answer:** Generic VLMs are bad at raw geospatial data and specific remote-sensing tasks like pixel-perfect change detection.
**Detailed Answer:** Standard VLMs hallucinate coordinates and struggle with multispectral/SAR data. That's why our Agent Controller routes specific tasks (like Change Detection) to dedicated PyTorch models (ChangeFormerV6) trained on remote-sensing data, and only uses the VLM for general reasoning.

### Q: What makes this different from Google Earth?
**Answer:** Google Earth is a visualization tool. SatQuery is an analytical tool. Google Earth shows you the map; SatQuery answers questions about what is happening on that map using AI.

### Q: Did you train the model yourself?
**Answer:** We utilized pre-trained architectures (ResNet18, ChangeFormerV6) and fine-tuned/adapted them on specific remote-sensing datasets (EuroSAT, LEVIR-CD) to integrate into our orchestration pipeline. (Do not claim we built a foundation model from scratch).

---

## 29. Claims We Should Avoid (DO NOT SAY THIS)

- **DO NOT SAY:** "We trained our own massive Vision-Language foundation model from scratch." (We use Gemini as the VLM layer).
- **DO NOT SAY:** "It works in real-time on live satellite feeds." (Users currently have to upload static images).
- **DO NOT SAY:** "We process SAR data locally." (Our local models are optical; SAR currently relies on the VLM fallback).

---

## 30. Project Maturity Score

| Area                   | Score | Reason |
| ---------------------- | ----: | ------ |
| UI/UX                  |  9/10 | Excellent design, glassmorphism, looks premium. |
| Frontend               |  8/10 | React/Vite is solid, but lacks persistent state. |
| Backend                |  8/10 | Great agent architecture, clean routing, but no DB. |
| AI/ML                  |  7/10 | Good hybrid orchestration, relies on Gemini for VQA. |
| Overall Presentation   |  8/10 | Highly demo-able, looks exactly like a finished product. |

---

## 31. Pre-Presentation Checklist

### P0 — Must fix (Critical)
- **API Keys:** Ensure `GEMINI_API_KEY` is active in `.env` on the demo machine.
- **Model Checkpoints:** Ensure the `satquery_rs_resnet18_eurosat.pt` file actually exists on the demo machine, or the app will crash/degrade during the demo.

### P1 — Strongly recommended
- Prepare specific images (e.g., a clear forest image, a clear urban image, and a before/after pair) that you know the model answers perfectly for the live demo. Do not use random untested images live.

---

## 32. Debugging Guide

- **UI Broken / Not rendering:** Check `frontend/src/components/satquery/AnalysisWorkspace.jsx`
- **Upload fails:** Check if `backend/data/uploads` directory exists. Check CORS in `main.py`.
- **Query fails with "Agent Planning error":** Check `backend/services/agent_controller.py`.
- **PyTorch Model fails:** Check `backend/config.py` for correct checkpoint paths. 

---

## 33. Setup & Installation

**Prerequisites:** Python 3.10+, Node 18+

1. **Environment:** `cp .env.example .env` (Add `GEMINI_API_KEY`).
2. **Backend:**
   ```bash
   cd backend
   python -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   uvicorn main:app --reload
   ```
3. **Frontend:**
   ```bash
   cd frontend
   npm install
   npm run dev
   ```

---

## 34. Final One-Page Summary

# SATQUERY AI — ONE PAGE CHEAT SHEET

**Problem:** Analyzing satellite imagery requires complex tools and geospatial expertise.
**Solution:** An AI platform where users upload satellite images and ask questions in natural language.
**Key Innovation:** An Orchestration Agent that intelligently routes questions to specific local PyTorch models (for strict accuracy) or external VLMs (for general flexibility).
**Inputs:** Single, Bi-Temporal, or Cross-Modal Images (Optical, SAR).
**AI/ML:** ResNet18 (EuroSAT), ChangeFormer (LEVIR-CD), Gemini (Google GenAI).
**Tech Stack:** React, Vite, Tailwind, Python, FastAPI, PyTorch.
**Current Limitations:** No persistent database (history clears on refresh), requires manual image upload.
**30-Second Pitch:** "SatQuery AI democratizes remote sensing. By combining custom Computer Vision models with Vision-Language AI, we allow anyone to extract insights from satellite data simply by asking a question. It's ChatGPT, but built strictly for geospatial intelligence."
