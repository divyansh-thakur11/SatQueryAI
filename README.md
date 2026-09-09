# SatQuery AI

**Interactive Vision-Language Assistant for multimodal remote-sensing image analysis.**

Upload a satellite or remote-sensing image, ask a natural-language question, and receive an AI-powered answer.

---

## Project Structure

```
SatQuery AI/
├── backend/               FastAPI Python backend
│   ├── main.py            App entry point
│   ├── config.py          Settings (env-driven)
│   ├── api/
│   │   ├── upload.py      POST /api/upload
│   │   └── query.py       POST /api/query
│   ├── services/
│   │   ├── vision.py      VisionService abstraction + providers
│   │   ├── image_processor.py  Image loading/preprocessing
│   │   └── query_router.py     Intent classification
│   └── models/
│       └── schemas.py     Pydantic request/response models
├── frontend/              Vite + React dashboard
├── data/
│   ├── uploads/           Stored uploaded images
│   └── outputs/           Reserved for future outputs
├── requirements.txt
├── .env.example
└── README.md
```

---

## Quick Start

### 1. Environment Variables

```bash
cp .env.example .env
```

Edit `.env` and set:

| Variable | Description | Default |
|----------|-------------|---------|
| `VISION_PROVIDER` | `gemini` or `mock` | `mock` |
| `GEMINI_API_KEY` | Your Google Gemini API key | — |
| `GEMINI_MODEL` | Gemini model to use | `gemini-1.5-flash` |
| `UPLOAD_DIR` | Upload storage path | `data/uploads` |
| `MAX_UPLOAD_SIZE` | Max file size (bytes) | `20971520` (20 MB) |
| `FRONTEND_ORIGIN` | CORS allowed origin | `http://localhost:5173` |

> **Getting a Gemini API key**: Visit [Google AI Studio](https://aistudio.google.com/app/apikey).  
> The key is **free** for personal/development use.

To test without an API key, set `VISION_PROVIDER=mock`.

---

### 2. Backend

**Prerequisites**: Python 3.10+

```bash
# Create and activate a virtual environment
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Start the backend from the backend/ directory
cd backend
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

The API will be available at `http://localhost:8000`.  
Interactive docs: `http://localhost:8000/docs`

---

### 3. Frontend

**Prerequisites**: Node.js 18+

```bash
cd frontend
npm install
npm run dev
```

The app will be available at `http://localhost:5173`.

---

## API Reference

### `POST /api/upload`

Upload a satellite image.

```bash
curl -X POST http://localhost:8000/api/upload \
  -F "file=@image.jpg"
```

**Response:**
```json
{
  "image_id": "a1b2c3d4e5f6g7h8",
  "filename": "a1b2c3d4e5f6g7h8.jpg",
  "url": "/api/images/a1b2c3d4e5f6g7h8",
  "size_bytes": 204800,
  "content_type": "image/jpeg"
}
```

---

### `POST /api/query`

Ask a question about an uploaded image.

```bash
curl -X POST http://localhost:8000/api/query \
  -H "Content-Type: application/json" \
  -d '{"image_id": "a1b2c3d4e5f6g7h8", "query": "Describe this area"}'
```

**Response:**
```json
{
  "answer": "The image shows a predominantly urban area...",
  "query_type": "description",
  "confidence": null,
  "detections": [],
  "metadata": {
    "provider": "gemini",
    "model": "gemini-1.5-flash",
    "query_type": "description"
  }
}
```

---

### `GET /api/images/{image_id}`

Retrieve a previously uploaded image.

---

### `GET /health`

Backend health check.

```json
{"status": "ok", "version": "0.1.0", "provider": "gemini"}
```

---

## Vision Providers

| Provider | `VISION_PROVIDER` value | Requirements |
|----------|------------------------|--------------|
| Google Gemini Flash | `gemini` | `GEMINI_API_KEY` |
| Mock (deterministic stub) | `mock` | None |

To add a new provider:
1. Subclass `VisionModelProvider` in `backend/services/vision.py`
2. Implement the `analyze()` method
3. Register the new name in `_build_provider()`

---

## Query Types

The `QueryRouter` classifies each query into one of:

| Type | Example queries |
|------|----------------|
| `description` | "Describe this area", "Give me an overview" |
| `object_question` | "What objects are visible?", "What buildings can you see?" |
| `count` | "How many vehicles are there?", "Count the buildings" |
| `classification` | "Is this urban or rural?", "Classify the land cover" |
| `change_detection` | "What changed between these images?" |
| `general_question` | Everything else |

---

## Future Extensibility

The architecture is designed to support:

- Object detection with bounding boxes
- Object counting
- Image segmentation
- Land-use classification
- Multitemporal change detection
- Multispectral and SAR imagery
- GIS/geospatial coordinate overlay
- Conversational multi-turn analysis
- Specialised remote-sensing models (e.g., SkyScript, RemoteCLIP)

---

## Supported Image Formats

JPEG · PNG · WebP · TIFF · BMP · GIF

Maximum file size: **20 MB** (configurable via `MAX_UPLOAD_SIZE`).
