"""
main.py — FastAPI application entry point.

Responsibilities:
- Create the FastAPI app with metadata
- Configure CORS
- Mount all API routers
- Provide a health-check endpoint
- Run with uvicorn when executed directly
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

# Ensure the backend directory and project root are on sys.path so imports work
root_dir = Path(__file__).resolve().parent.parent
backend_dir = Path(__file__).resolve().parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))
if str(backend_dir) not in sys.path:
    sys.path.insert(0, str(backend_dir))

from config import settings
from api.upload import router as upload_router
from api.query import router as query_router
from api.report import router as report_router
from api.action_report import router as action_router
from api.demo import router as demo_router

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)
logger = logging.getLogger(__name__)

# ── App ───────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="SatQuery AI",
    description=(
        "Interactive Vision-Language Assistant for multimodal remote-sensing "
        "image analysis. Upload a satellite image, ask a question, get an AI answer."
    ),
    version="0.1.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

# ── CORS ──────────────────────────────────────────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=[settings.frontend_origin, "http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Routers ───────────────────────────────────────────────────────────────────
app.include_router(upload_router, prefix="/api", tags=["Upload"])
app.include_router(query_router, prefix="/api", tags=["Query"])
app.include_router(report_router, prefix="/api", tags=["Report"])
app.include_router(action_router, tags=["Action"])
app.include_router(demo_router)


# ── Health check ──────────────────────────────────────────────────────────────
@app.get("/health", tags=["Health"])
async def health_check() -> dict:
    return {
        "status": "ok",
        "version": "0.1.0",
        "provider": settings.vision_provider,
        "model": settings.gemini_model if settings.vision_provider == "gemini" else "mock",
    }


# ── Root redirect ─────────────────────────────────────────────────────────────
@app.get("/", tags=["Root"])
async def root() -> dict:
    return {
        "message": "SatQuery AI backend is running.",
        "docs": "/docs",
        "health": "/health",
    }


# ── Entrypoint ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host=settings.host,
        port=settings.port,
        reload=True,
    )
