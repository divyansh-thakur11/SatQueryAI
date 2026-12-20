"""
api/index.py — Vercel Serverless Function ASGI entrypoint for SatQuery AI.

Exposes the FastAPI `app` instance from `backend/main.py` while ensuring
both the repository root and `backend/` are on `sys.path` and that
`backend/api/` is resolvable when loaded via the `api.index` module path.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
BACKEND_DIR = ROOT_DIR / "backend"
BACKEND_API_DIR = BACKEND_DIR / "api"

if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

# When loaded as `api.index`, Python caches top-level `api` in sys.modules.
# Expose `backend/api` on its search path so `from api.upload import ...` works.
_api_pkg = sys.modules.get("api")
if _api_pkg is not None and hasattr(_api_pkg, "__path__"):
    _backend_api_str = str(BACKEND_API_DIR)
    if _backend_api_str not in list(_api_pkg.__path__):
        _api_pkg.__path__.append(_backend_api_str)

from backend.main import app  # noqa: E402, F401
