"""Ultra-thin Tier 0 Pillar 4 OpenRouter Media Worker Engram."""

from __future__ import annotations

import base64
import json
import logging
import urllib.request
from typing import Any, List, Optional

from core.base_media_worker import BaseMediaWorker, MediaImageResult


def _resolve_openrouter_image_key(settings: Any) -> Optional[str]:
    if settings is None:
        return None
    key = (
        settings.get_env("OPENROUTER_IMAGE_API_KEY")
        or settings.get_env("OPENROUTER_API_KEY")
    )
    return key.strip() if isinstance(key, str) and key.strip() else None


class OpenRouterMediaWorker(BaseMediaWorker):
    """Minimal OpenRouter `/api/v1/images` adapter preserving OPENROUTER_IMAGE_API_KEY fallback."""

    provider_id = "openrouter"
    provider_aliases = ("openrouter_media",)
    display_name = "OpenRouter"

    def is_available(self, settings: Any) -> bool:
        return bool(_resolve_openrouter_image_key(settings))

    def list_models(self, settings: Any = None) -> List[str]:
        if settings is not None:
            models = settings.get("core.media.openrouter.models")
            if isinstance(models, list) and models:
                return [str(m) for m in models]
        return [
            "bytedance-seed/seedream-4.5",
            "black-forest-labs/flux-1.1-pro",
            "black-forest-labs/flux-1-schnell",
            "black-forest-labs/flux-1-dev",
            "stabilityai/stable-diffusion-3.5-large",
            "stabilityai/stable-diffusion-3-medium",
            "google/imagen-3",
            "recraft/recraft-v3",
        ]

    def generate_image(self, prompt: str, settings: Any) -> MediaImageResult:
        api_key = _resolve_openrouter_image_key(settings)
        if not api_key:
            raise PermissionError(
                "An image generation provider has not been set up (no API key configured for OpenRouter). "
                "Please add an API key in the Media Provider settings."
            )

        model_name = settings.get("core.media.openrouter.model", "bytedance-seed/seedream-4.5")
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "User-Agent": "OpenAmity",
            "HTTP-Referer": "https://github.com/OpenTangent/OpenAmity",
            "X-Title": "Open Amity",
        }
        payload = {
            "model": model_name,
            "prompt": prompt,
        }
        req = urllib.request.Request(
            "https://openrouter.ai/api/v1/images",
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                items = data.get("data", [])
                if not items or not isinstance(items, list):
                    raise ValueError(
                        f"OpenRouter image generation returned no data. Response: {data}"
                    )

                first = items[0]
                image_bytes = None
                if "b64_json" in first and first["b64_json"]:
                    image_bytes = base64.b64decode(first["b64_json"])
                elif "url" in first and first["url"]:
                    from urllib.parse import urlparse
                    import ipaddress, socket
                    img_url = str(first["url"]).strip()
                    parsed_img = urlparse(img_url)
                    if parsed_img.scheme.lower() not in ("http", "https") or not parsed_img.hostname:
                        raise ValueError(f"Blocked disallowed image URL scheme: {parsed_img.scheme!r}")
                    for fam, _, _, _, sockaddr in socket.getaddrinfo(parsed_img.hostname, parsed_img.port or (443 if parsed_img.scheme == "https" else 80)):
                        ip_obj = ipaddress.ip_address(sockaddr[0].split("%")[0])
                        if not ip_obj.is_global:
                            raise ValueError(f"Blocked non-public image URL target IP: {ip_obj}")
                    img_req = urllib.request.Request(
                        img_url, headers={"User-Agent": "OpenAmity"}
                    )
                    max_img_bytes = 25 * 1024 * 1024
                    with urllib.request.urlopen(img_req, timeout=30) as img_resp:
                        image_bytes = img_resp.read(max_img_bytes + 1)
                        if len(image_bytes) > max_img_bytes:
                            raise ValueError("Generated image download exceeds 25 MiB safety limit.")

                if not image_bytes:
                    raise ValueError(
                        "OpenRouter returned no image data (neither b64_json nor url)."
                    )

                return MediaImageResult(
                    image_bytes=bytes(image_bytes),
                    model_name=str(model_name),
                    provider_id="openrouter",
                )
        except ValueError:
            raise
        except Exception as e:
            logging.warning(f"Failed to generate image with OpenRouter ({model_name}): {e}")
            raise RuntimeError(
                f"Error generating image with OpenRouter ({model_name}): {e}"
            ) from e
