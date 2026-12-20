"""
config.py — Application settings loaded from environment / .env file.

All configuration lives here. Other modules import from this module
and never read environment variables directly.

Phase 2B-2: Extended with ChangeFormer / WSL2 runtime configuration.
"""
import os
import sys
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict

# Absolute path to the project root (parent of the backend/ directory).
PROJECT_ROOT: Path = Path(__file__).parent.parent
_DEFAULT_VENV_PYTHON = PROJECT_ROOT / ".venv2" / "Scripts" / "python.exe"
_DEFAULT_LOCAL_PYTHON = str(_DEFAULT_VENV_PYTHON.resolve()) if _DEFAULT_VENV_PYTHON.exists() else sys.executable
_DEFAULT_LOCAL_REPO_DIR = str((PROJECT_ROOT / "models" / "ChangeFormer").resolve())
_DEFAULT_LOCAL_CKPT_DIR = str((PROJECT_ROOT / "models" / "checkpoints" / "ChangeFormer_LEVIR").resolve())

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

    # ── ChangeFormer / Change Detection ────────────────────────────────────
    # Runtime mode: "local" (local venv Python) | "wsl" (WSL2 Python)
    changeformer_runtime: str = "local"

    # WSL2 runtime settings (used when changeformer_runtime="wsl")
    changeformer_wsl_distro: str = "Ubuntu"
    changeformer_wsl_repo_dir: str = "/home/arushi/projects/ChangeFormer"
    changeformer_wsl_python: str = "/home/arushi/projects/ChangeFormer/.venv/bin/python"
    changeformer_wsl_checkpoint_dir: str = (
        "/home/arushi/projects/ChangeFormer/checkpoints/ChangeFormer_LEVIR"
        "/CD_ChangeFormerV6_LEVIR_b16_lr0.0001_adamw_train_test_200_linear_ce"
        "_multi_train_True_multi_infer_False_shuffle_AB_False_embed_dim_256"
    )

    # Local runtime settings (used when changeformer_runtime="local")
    changeformer_local_python: str = _DEFAULT_LOCAL_PYTHON
    changeformer_local_repo_dir: str = _DEFAULT_LOCAL_REPO_DIR
    changeformer_local_checkpoint_dir: str = _DEFAULT_LOCAL_CKPT_DIR

    # Shared ChangeFormer model settings
    changeformer_checkpoint_name: str = "best_ckpt.pt"
    changeformer_net_g: str = "ChangeFormerV6"
    changeformer_embed_dim: int = 256
    changeformer_img_size: int = 256
    changeformer_n_class: int = 2
    changeformer_project_name: str = (
        "CD_ChangeFormerV6_LEVIR_b16_lr0.0001_adamw_train_test_200_linear_ce"
        "_multi_train_True_multi_infer_False_shuffle_AB_False_embed_dim_256"
    )

    # Output directory for generated change masks (relative to PROJECT_ROOT)
    changeformer_output_dir: str = "data/outputs"

    @property
    def is_vercel(self) -> bool:
        """True when running inside a Vercel Serverless Function."""
        return bool(os.environ.get("VERCEL") or os.environ.get("VERCEL_ENV"))

    @property
    def cors_origins(self) -> list[str]:
        """Allowed CORS origins from FRONTEND_ORIGIN (comma-separated), Vercel URLs, and localhost."""
        origins: list[str] = []
        for raw in self.frontend_origin.split(","):
            origin = raw.strip().rstrip("/")
            if origin and origin not in origins:
                origins.append(origin)
        for env_key in ("VERCEL_URL", "VERCEL_PROJECT_PRODUCTION_URL"):
            host = os.environ.get(env_key, "").strip()
            if host:
                url = host if host.startswith("http") else f"https://{host}"
                if url not in origins:
                    origins.append(url)
        for dev_origin in ("http://localhost:5173", "http://localhost:3000"):
            if dev_origin not in origins:
                origins.append(dev_origin)
        return origins

    @property
    def changeformer_output_path(self) -> Path:
        """Absolute path to the change-mask output directory (uses /tmp on Vercel)."""
        raw = Path(self.changeformer_output_dir)
        if raw.is_absolute():
            return raw.resolve()
        if self.is_vercel:
            return Path("/tmp/satquery/outputs")
        return (PROJECT_ROOT / raw).resolve()

    @property
    def upload_path(self) -> Path:
        """Absolute path to the upload directory (uses /tmp on Vercel)."""
        raw = Path(self.upload_dir)
        if raw.is_absolute():
            return raw.resolve()
        if self.is_vercel:
            return Path("/tmp/satquery/uploads")
        return (PROJECT_ROOT / raw).resolve()


# Singleton instance — import this from other modules.
settings = Settings()

# Ensure writable data directories exist on startup.
settings.upload_path.mkdir(parents=True, exist_ok=True)
settings.changeformer_output_path.mkdir(parents=True, exist_ok=True)
