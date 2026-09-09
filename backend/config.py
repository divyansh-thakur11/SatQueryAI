"""
config.py — Application settings loaded from environment / .env file.

All configuration lives here. Other modules import from this module
and never read environment variables directly.
"""
import os
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict

# Absolute path to the project root (parent of the backend/ directory).
PROJECT_ROOT: Path = Path(__file__).parent.parent

# Resolve .env: look in the backend dir first, then fall back to the project root.
_here = Path(__file__).parent
_env_candidates = [_here / ".env", PROJECT_ROOT / ".env"]
_env_file = next((str(p) for p in _env_candidates if p.exists()), str(PROJECT_ROOT / ".env"))


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=_env_file,
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ── Vision provider ────────────────────────────────────────────────────
    # "gemini" → real Google Gemini API (requires GEMINI_API_KEY)
    # "mock"   → deterministic stub for testing (no API key required)
    vision_provider: str = "gemini"

    # ── Gemini credentials ─────────────────────────────────────────────────
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.1-flash-lite"

    # ── File storage ───────────────────────────────────────────────────────
    # Relative to PROJECT_ROOT; resolved to absolute in upload_path property.
    upload_dir: str = "data/uploads"
    max_upload_size: int = 20 * 1024 * 1024  # 20 MB

    # ── Server ─────────────────────────────────────────────────────────────
    host: str = "0.0.0.0"
    port: int = 8000

    # ── CORS ───────────────────────────────────────────────────────────────
    frontend_origin: str = "http://localhost:5173"

    @property
    def upload_path(self) -> Path:
        """Absolute path to the upload directory, always resolvable."""
        return (PROJECT_ROOT / self.upload_dir).resolve()


# Singleton instance — import this from other modules.
settings = Settings()

# Ensure data directories exist on startup.
settings.upload_path.mkdir(parents=True, exist_ok=True)
(PROJECT_ROOT / "data" / "outputs").mkdir(parents=True, exist_ok=True)
