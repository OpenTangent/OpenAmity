"""Ultra-thin Tier 0 Pillar 4 Gemini Media Worker Engram."""

from __future__ import annotations

import logging
from typing import Any, List, Optional

from google import genai
from google.genai import types
from google.genai.types import Modality

from core.base_media_worker import BaseMediaWorker, MediaImageResult


def _resolve_gemini_image_key(settings: Any) -> Optional[str]:
    if settings is None:
        return None
    key = (
        settings.get_env("GEMINI_IMAGE_API_KEY")
        or settings.get_env("GEMINI_API_KEY")
        or settings.get_env("GEMINI_TTS_API_KEY")
    )
    return key.strip() if isinstance(key, str) and key.strip() else None


class GeminiMediaWorker(BaseMediaWorker):
    """Minimal Gemini image generation adapter preserving GEMINI_IMAGE_API_KEY fallback."""

    provider_id = "gemini"
    provider_aliases = ("gemini_media",)
    display_name = "Gemini"

    def is_available(self, settings: Any) -> bool:
        return bool(_resolve_gemini_image_key(settings))

    def list_models(self, settings: Any = None) -> List[str]:
        if settings is not None:
            models = settings.get("core.media.gemini.models") or settings.get("core.gemini.image-models")
            if isinstance(models, list) and models:
                return [str(m) for m in models]
        return ["gemini-nano-banana-3", "gemini-3.1-flash-image", "gemini-3-pro-image"]

    def generate_image(self, prompt: str, settings: Any) -> MediaImageResult:
        api_key = _resolve_gemini_image_key(settings)
        if not api_key:
            raise PermissionError(
                "An image generation provider has not been set up (no API key configured for Gemini). "
                "Please add an API key in the Media Provider settings."
            )

        model_setting = (
            settings.get("core.media.gemini.model")
            or settings.get("core.gemini.image-models", ["gemini-3.1-flash-image"])
        )
        image_models = [model_setting] if isinstance(model_setting, str) else list(model_setting)

        client = genai.Client(api_key=api_key)
        last_error = None

        for model_name in image_models:
            try:
                result = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        response_modalities=[Modality.IMAGE],
                        automatic_function_calling=types.AutomaticFunctionCallingConfig(
                            disable=True
                        ),
                    ),
                )

                if not result.candidates or not result.candidates[0].content.parts:
                    last_error = f"Model {model_name} returned no image parts."
                    continue

                generated_image_bytes = None
                for part in result.candidates[0].content.parts:
                    if part.inline_data:
                        generated_image_bytes = part.inline_data.data
                        break

                if not generated_image_bytes:
                    last_error = f"Model {model_name} returned no inline image data."
                    continue

                return MediaImageResult(
                    image_bytes=bytes(generated_image_bytes),
                    model_name=str(model_name),
                    provider_id="gemini",
                )
            except Exception as e:
                logging.warning(f"Failed to generate image with {model_name}: {e}")
                last_error = str(e)

        raise RuntimeError(f"All image models failed. Last error: {last_error}")

    @classmethod
    def fetch_available_models(cls, api_key: str = None) -> List[str]:
        """Queries Google GenAI's models.list() endpoint for image-generation models."""
        if not api_key or not str(api_key).strip():
            raise ValueError("Gemini API key is required to fetch available image models.")
        client = genai.Client(api_key=str(api_key).strip())
        models = []
        for m in client.models.list():
            name = getattr(m, "name", "") or ""
            if name.startswith("models/"):
                name = name[len("models/"):]
            lower = name.lower()
            display = (getattr(m, "display_name", "") or "").lower()
            description = (getattr(m, "description", "") or "").lower()
            if (
                "image" in lower
                or "imagen" in lower
                or "nano-banana" in lower
                or "nano banana" in display
                or "nano banana" in description
            ):
                models.append(name)
        sorted_models = sorted(list(set(models)), key=lambda s: s.lower())
        logging.getLogger("core.Media.Gemini").info(
            f"Successfully fetched {len(sorted_models)} image models from Gemini catalog."
        )
        return sorted_models
