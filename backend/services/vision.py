"""
vision.py — VisionService abstraction layer.

Architecture:
    VisionService          ← the single public interface used by the API layer
        ↓
    VisionModelProvider    ← abstract base class
        ├── GeminiProvider ← Google Gemini via the google-genai SDK (Python 3.13+)
        └── MockProvider   ← deterministic stub (only when VISION_PROVIDER=mock)

Design principles:
- The API layer never imports a concrete provider directly.
- Provider selection is driven entirely by environment variables (config.py).
- Failures in the real provider propagate as exceptions — NEVER silently
  swallowed or replaced with fabricated answers.
- The new google-genai SDK provides a native async client (client.aio), so
  no thread-pool executor hacks are needed.

Adding a new provider:
1. Subclass VisionModelProvider and implement analyze().
2. Register the new name in _build_provider().
"""
from __future__ import annotations

import abc
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


# ── Abstract base ──────────────────────────────────────────────────────────────

class VisionModelProvider(abc.ABC):
    """Contract every vision-model integration must satisfy."""

    @abc.abstractmethod
    async def analyze(
        self,
        image_bytes: bytes,
        mime_type: str,
        query: str,
        query_type: str,
    ) -> Dict[str, Any]:
        """
        Send the image + query to the model and return a result dict.

        The returned dict must contain at minimum:
            {
                "answer":   str,   # model's natural-language answer
                "metadata": dict,  # provider, model name, query_type, …
            }

        Must raise on any model-side error. Must NOT return fabricated answers
        when the real model is unavailable.
        """

    async def analyze_multiple(
        self,
        images: List[Tuple[bytes, str]],
        query: str,
        query_type: str,
    ) -> Dict[str, Any]:
        """
        Send multiple images + query to the model and return a result dict.
        Default fallback analyzes the first image if multi-image is not overridden.
        """
        if not images:
            raise ValueError("At least one image must be provided to analyze_multiple.")
        return await self.analyze(images[0][0], images[0][1], query, query_type)

    @abc.abstractmethod
    async def generate_text(self, prompt: str) -> str:
        """
        Send a text-only prompt to the model and return the response.
        Used for text rewriting, personalization, and structuring.
        """



# ── System prompt ──────────────────────────────────────────────────────────────

_SYSTEM_PROMPT = (
    "You are an expert remote-sensing and geospatial analyst with deep knowledge "
    "of satellite imagery, aerial photography, and earth observation data.\n\n"
    "Guidelines:\n"
    "- Describe only what is directly observable in the provided image.\n"
    "- Ground every statement in visible evidence: colours, textures, shapes, "
    "spatial patterns.\n"
    "- Use precise remote-sensing vocabulary where appropriate "
    "(e.g. built-up area, impervious surface, riparian zone, canopy cover, "
    "road network, urban fabric).\n"
    "- Do NOT fabricate object counts, measurements, bounding boxes, "
    "GPS coordinates, or statistical figures unless they are clearly legible "
    "in the image itself.\n"
    "- Do NOT express a numerical confidence score.\n"
    "- If image resolution or quality prevents a clear answer, say so.\n"
    "- If the image is not a remote-sensing image, answer the question based "
    "on what is actually visible.\n"
    "- Be concise and accurate. Avoid speculation."
)


# ── Gemini provider ────────────────────────────────────────────────────────────

class GeminiProvider(VisionModelProvider):
    """
    Google Gemini vision integration using the google-genai SDK.

    Uses client.aio.models.generate_content() — the SDK's native async path —
    so the FastAPI event loop is never blocked.

    Requires:
        GEMINI_API_KEY  (env var) — Google AI Studio key
        GEMINI_MODEL    (env var) — e.g. "gemini-1.5-flash" (default)
    """

    def __init__(self, api_key: str, model_name: str) -> None:
        try:
            from google import genai
            from google.genai import types as genai_types
        except ImportError as exc:
            raise ImportError(
                "google-genai is not installed. Run: pip install google-genai"
            ) from exc

        self._api_key = (api_key or "").strip()
        self._client = None
        self._client_loop = None
        if self._api_key:
            self._client = genai.Client(api_key=self._api_key)
            try:
                import asyncio
                self._client_loop = asyncio.get_running_loop()
            except RuntimeError:
                pass
            logger.info("GeminiProvider ready — model: %s", model_name)
        else:
            logger.warning(
                "GEMINI_API_KEY is not set; GeminiProvider initialized in deferred mode. "
                "Set GEMINI_API_KEY in environment variables to enable live Gemini inference."
            )
        self._types = genai_types
        self._model_name = model_name

    def _get_client(self):
        if not self._api_key:
            raise ValueError(
                "GEMINI_API_KEY is not set. "
                "Add it to your .env or Vercel environment variables. "
                "Get a free key at: https://aistudio.google.com/app/apikey"
            )
        import asyncio
        from google import genai
        try:
            loop = asyncio.get_running_loop()
            if self._client is None or self._client_loop is None or self._client_loop != loop or loop.is_closed():
                self._client = genai.Client(api_key=self._api_key)
                self._client_loop = loop
        except RuntimeError:
            if self._client is None:
                self._client = genai.Client(api_key=self._api_key)
        return self._client

    async def analyze(
        self,
        image_bytes: bytes,
        mime_type: str,
        query: str,
        query_type: str,
    ) -> Dict[str, Any]:
        """
        Call Gemini with the image bytes and the user's query.

        The image is passed as an inline Part so no file-upload step is needed
        for images under ~20 MB.
        """
        image_part = self._types.Part.from_bytes(
            data=image_bytes,
            mime_type=mime_type,
        )

        config = self._types.GenerateContentConfig(
            system_instruction=_SYSTEM_PROMPT,
            temperature=0.2,      # low temperature → more factual, less hallucinated
            max_output_tokens=1024,
        )

        max_retries = 4
        answer = ""
        for attempt in range(max_retries):
            try:
                client = self._get_client()
                import asyncio
                loop = asyncio.get_running_loop()
                def _do_call():
                    return client.models.generate_content(
                        model=self._model_name,
                        contents=[image_part, query],
                        config=config,
                    )
                response = await loop.run_in_executor(None, _do_call)
                answer = response.text.strip()
                break
            except Exception as exc:
                err_str = str(exc)
                if ("429" in err_str or "503" in err_str or "UNAVAILABLE" in err_str or "RESOURCE_EXHAUSTED" in err_str or "Quota" in err_str) and "PerDay" not in err_str and "per day" not in err_str.lower() and attempt < max_retries - 1:
                    import asyncio
                    wait_sec = 2.0 * (attempt + 1)
                    logger.warning("Gemini transient error (%s). Retrying in %.1fs (attempt %d/%d)...", err_str[:80], wait_sec, attempt + 1, max_retries)
                    await asyncio.sleep(wait_sec)
                else:
                    logger.exception("Gemini API call failed for query_type=%s", query_type)
                    raise RuntimeError(
                        f"Gemini API error ({type(exc).__name__}): {exc}"
                    ) from exc

        return {
            "answer": answer,
            "metadata": {
                "provider": "gemini",
                "model": self._model_name,
                "query_type": query_type,
            },
        }

    async def generate_text(self, prompt: str) -> str:
        """
        Call Gemini with a text-only prompt to rewrite or structure text.
        """
        config = self._types.GenerateContentConfig(
            temperature=0.2,
            max_output_tokens=1024,
        )

        max_retries = 3
        for attempt in range(max_retries):
            try:
                client = self._get_client()
                import asyncio
                loop = asyncio.get_running_loop()
                def _do_call_text():
                    return client.models.generate_content(
                        model=self._model_name,
                        contents=[prompt],
                        config=config,
                    )
                response = await loop.run_in_executor(None, _do_call_text)
                return response.text.strip()
            except Exception as exc:
                err_str = str(exc)
                if ("429" in err_str or "503" in err_str or "UNAVAILABLE" in err_str or "RESOURCE_EXHAUSTED" in err_str or "Quota" in err_str) and "PerDay" not in err_str and "per day" not in err_str.lower() and attempt < max_retries - 1:
                    import asyncio
                    wait_sec = 2.0 * (attempt + 1)
                    logger.warning("Gemini transient error during text generation. Retrying in %.1fs...", wait_sec)
                    await asyncio.sleep(wait_sec)
                else:
                    logger.exception("Gemini generate_text failed.")
                    raise RuntimeError(f"Gemini text generation error: {exc}") from exc
        return ""

    async def analyze_multiple(
        self,
        images: List[Tuple[bytes, str]],
        query: str,
        query_type: str,
    ) -> Dict[str, Any]:
        """
        Call Gemini with multiple image parts and the user's query.
        """
        if not images:
            raise ValueError("At least one image must be provided to analyze_multiple.")

        image_parts = [
            self._types.Part.from_bytes(
                data=img_bytes,
                mime_type=mime_type,
            )
            for img_bytes, mime_type in images
        ]

        config = self._types.GenerateContentConfig(
            system_instruction=_SYSTEM_PROMPT,
            temperature=0.2,
            max_output_tokens=1024,
        )

        max_retries = 4
        answer = ""
        for attempt in range(max_retries):
            try:
                client = self._get_client()
                import asyncio
                loop = asyncio.get_running_loop()
                def _do_call_multi():
                    return client.models.generate_content(
                        model=self._model_name,
                        contents=[*image_parts, query],
                        config=config,
                    )
                response = await loop.run_in_executor(None, _do_call_multi)
                answer = response.text.strip()
                break
            except Exception as exc:
                err_str = str(exc)
                if ("429" in err_str or "503" in err_str or "UNAVAILABLE" in err_str or "RESOURCE_EXHAUSTED" in err_str or "Quota" in err_str) and "PerDay" not in err_str and "per day" not in err_str.lower() and attempt < max_retries - 1:
                    import asyncio
                    wait_sec = 2.0 * (attempt + 1)
                    logger.warning("Gemini transient error on multi-image call. Retrying in %.1fs (attempt %d/%d)...", wait_sec, attempt + 1, max_retries)
                    await asyncio.sleep(wait_sec)
                else:
                    logger.exception("Gemini API call failed for multi-image query_type=%s", query_type)
                    raise RuntimeError(
                        f"Gemini API error ({type(exc).__name__}): {exc}"
                    ) from exc

        return {
            "answer": answer,
            "metadata": {
                "provider": "gemini",
                "model": self._model_name,
                "query_type": query_type,
                "image_count": len(images),
            },
        }



# ── Mock provider ──────────────────────────────────────────────────────────────

class MockProvider(VisionModelProvider):
    """
    Deterministic stub — active ONLY when VISION_PROVIDER=mock is explicitly set.

    All responses are clearly labelled [MOCK] so they cannot be mistaken for
    real AI output. This provider is never used as a silent fallback.
    """

    _RESPONSES: Dict[str, str] = {
        "description": (
            "[MOCK PROVIDER — not based on the image] "
            "Set VISION_PROVIDER=gemini and GEMINI_API_KEY in .env for real analysis."
        ),
        "object_question": (
            "[MOCK PROVIDER — not based on the image] "
            "Object detection is unavailable in mock mode."
        ),
        "count": (
            "[MOCK PROVIDER — not based on the image] "
            "Object counting is unavailable in mock mode."
        ),
        "classification": (
            "[MOCK PROVIDER — not based on the image] "
            "Land-use classification is unavailable in mock mode."
        ),
        "change_detection": (
            "[MOCK PROVIDER — not based on the image] "
            "Change detection requires a real vision model."
        ),
        "general_question": (
            "[MOCK PROVIDER — not based on the image] "
            "Set VISION_PROVIDER=gemini and GEMINI_API_KEY in .env for real analysis."
        ),
    }

    async def analyze(
        self,
        image_bytes: bytes,
        mime_type: str,
        query: str,
        query_type: str,
    ) -> Dict[str, Any]:
        logger.warning(
            "MockProvider active — responses are NOT based on the uploaded image. "
            "Set VISION_PROVIDER=gemini to enable real analysis."
        )
        answer = self._RESPONSES.get(query_type, self._RESPONSES["general_question"])
        return {
            "answer": answer,
            "metadata": {
                "provider": "mock",
                "query_type": query_type,
                "warning": "Mock mode — responses are NOT grounded in the image.",
            },
        }

    async def analyze_multiple(
        self,
        images: List[Tuple[bytes, str]],
        query: str,
        query_type: str,
    ) -> Dict[str, Any]:
        logger.warning(
            "MockProvider active — responses are NOT based on uploaded images. "
            "Set VISION_PROVIDER=gemini to enable real analysis."
        )
        answer = self._RESPONSES.get(query_type, self._RESPONSES["general_question"])
        return {
            "answer": answer,
            "metadata": {
                "provider": "mock",
                "query_type": query_type,
                "image_count": len(images),
                "warning": "Mock mode — responses are NOT grounded in the image.",
            },
        }

    async def generate_text(self, prompt: str) -> str:
        logger.warning(
            "MockProvider.generate_text active — returning deterministic mock text."
        )
        return "[MOCK PROVIDER — text generation] Set VISION_PROVIDER=gemini for real text generation."



# ── Provider factory ───────────────────────────────────────────────────────────

def _build_provider(provider_name: str) -> VisionModelProvider:
    """
    Instantiate the named provider.

    Raises ValueError  — unknown provider name
    Raises ValueError  — missing required config (e.g. empty API key)
    Raises ImportError — missing SDK dependency

    Does NOT fall back silently on error. The caller must handle failures.
    """
    from config import settings  # local import avoids circular dependency at module level

    name = provider_name.lower().strip()

    if name == "gemini":
        return GeminiProvider(
            api_key=settings.gemini_api_key,
            model_name=settings.gemini_model,
        )

    if name == "mock":
        logger.info("MockProvider selected (VISION_PROVIDER=mock)")
        return MockProvider()

    raise ValueError(
        f"Unknown VISION_PROVIDER value: '{provider_name}'. "
        "Valid options: 'gemini', 'mock'."
    )


# ── Public service ─────────────────────────────────────────────────────────────

class VisionService:
    """
    Single entry-point for all vision-model interactions.

    Instantiated once at startup and injected via FastAPI dependency injection.
    """

    def __init__(self, provider: VisionModelProvider) -> None:
        self._provider = provider
        self._provider_name = type(provider).__name__

    @property
    def provider_name(self) -> str:
        return self._provider_name

    async def answer_query(
        self,
        image_path: Optional[Path] = None,
        query: str = "",
        query_type: str = "general_analysis",
        image_paths: Optional[List[Path]] = None,
    ) -> Dict[str, Any]:
        """
        Pre-process the image(s) and call the underlying provider.

        Args:
            image_path:  Absolute path to single image file (backward compatibility).
            query:       Natural-language question from the user.
            query_type:  Intent category returned by QueryRouter.
            image_paths: Optional list of paths for multi-image input.

        Returns:
            {"answer": str, "metadata": dict}

        Raises:
            RuntimeError — if the provider call fails.
            ImageProcessingError — if the image cannot be loaded/pre-processed.
        """
        from services.image_processor import prepare_for_inference

        if image_paths and len(image_paths) > 1:
            images = [prepare_for_inference(p) for p in image_paths]
            return await self._provider.analyze_multiple(images, query, query_type)
        else:
            target_path = image_path or (image_paths[0] if image_paths else None)
            if not target_path:
                raise ValueError("Either image_path or image_paths must be provided.")
            image_bytes, mime_type = prepare_for_inference(target_path)
            return await self._provider.analyze(image_bytes, mime_type, query, query_type)

    async def generate_text(self, prompt: str) -> str:
        """
        Send a text-only prompt to the underlying provider.
        """
        return await self._provider.generate_text(prompt)

def create_vision_service() -> VisionService:
    """
    Factory called once at application startup.

    Intentionally does NOT catch exceptions — a misconfigured provider
    (missing key, bad provider name) should surface immediately in the startup
    logs so the operator can fix it, rather than silently degrading to mock.
    """
    import os
    from config import settings

    provider_choice = os.environ.get("VISION_PROVIDER", settings.vision_provider)
    provider = _build_provider(provider_choice)
    logger.info(
        "VisionService initialised — provider: %s, config: VISION_PROVIDER=%s",
        type(provider).__name__,
        provider_choice,
    )
    return VisionService(provider=provider)
