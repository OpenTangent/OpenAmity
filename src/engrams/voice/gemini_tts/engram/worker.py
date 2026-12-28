"""Tier 0 Pillar 3 Gemini Cloud TTS Worker Engram.

Preserves the exact live Gemini TTS voice catalog (30 prebuilt voices),
`resolve_base_voice()`, `voice_to_character_profile()`, `types.SpeechMetadata(style=...)`,
custom Voice IDs (`voice_...`), and 3-tier model fallback cascade
(`gemini-3.8-flash-tts` -> `gemini-3.8-flash-lite-tts` -> `gemini-3.1-flash-tts-preview`).
"""

from __future__ import annotations

import io
import json
import logging
import os
import threading
import time
import wave
from typing import Any, Dict, Iterable, List, Optional

from google import genai
from google.genai import types

from core.base_voice_worker import BaseTTSWorker, VoiceProfile

logger = logging.getLogger("core.TTS.Gemini")

GEMINI_VOICE_MODEL_ALIAS_MAP: Dict[str, str] = {
    "gemini-3.1-flash-tts": "gemini-3.1-flash-tts-preview",
    "gemini-3-flash-tts-preview": "gemini-3.1-flash-tts-preview",
    "gemini-3-flash-tts": "gemini-3.1-flash-tts-preview",
    "gemini-2.5-flash-preview-tts": "gemini-3.1-flash-tts-preview",
    "gemini-2.5-flash-lite-preview-tts": "gemini-3.1-flash-tts-preview",
    "gemini-2.5-flash-lite-tts": "gemini-3.1-flash-tts-preview",
}

DEFAULT_GEMINI_VOICE_MODELS: List[str] = [
    "gemini-3.8-flash-tts",
    "gemini-3.8-flash-lite-tts",
    "gemini-3.1-flash-tts-preview",
]

GEMINI_VOICES: Dict[str, Dict[str, Any]] = {
    # Female Voices
    "Sulafat": {"gender": "Female", "description": "Warm", "tags": ["warm", "empathetic", "caring", "gentle"]},
    "Achernar": {"gender": "Female", "description": "Soft", "tags": ["soft", "calm", "serene", "quiet"]},
    "Vindemiatrix": {"gender": "Female", "description": "Gentle", "tags": ["gentle", "serene", "reassuring"]},
    "Kore": {"gender": "Female", "description": "Firm", "tags": ["firm", "analytical", "professional", "serious"]},
    "Erinome": {"gender": "Female", "description": "Clear", "tags": ["clear", "articulate", "precise"]},
    "Pulcherrima": {"gender": "Female", "description": "Forward", "tags": ["forward", "direct", "confident"]},
    "Leda": {"gender": "Female", "description": "Youthful", "tags": ["youthful", "bright", "cheerful"]},
    "Zephyr": {"gender": "Female", "description": "Bright", "tags": ["bright", "lively", "energetic"]},
    "Laomedeia": {"gender": "Female", "description": "Upbeat", "tags": ["upbeat", "cheerful", "playful"]},
    "Aoede": {"gender": "Female", "description": "Breezy", "tags": ["breezy", "casual", "relaxed"]},
    "Callirrhoe": {"gender": "Female", "description": "Easy-going", "tags": ["easy-going", "casual", "conversational"]},
    "Autonoe": {"gender": "Female", "description": "Bright", "tags": ["bright", "vibrant", "sassy"]},
    "Despina": {"gender": "Female", "description": "Smooth", "tags": ["smooth", "melodic", "calm"]},

    # Male Voices
    "Achird": {"gender": "Male", "description": "Friendly", "tags": ["friendly", "warm", "casual", "empathetic"]},
    "Puck": {"gender": "Male", "description": "Upbeat", "tags": ["upbeat", "energetic", "cheerful", "playful"]},
    "Sadachbia": {"gender": "Male", "description": "Lively", "tags": ["lively", "vibrant", "dynamic"]},
    "Charon": {"gender": "Male", "description": "Informative", "tags": ["informative", "analytical", "professional", "serious"]},
    "Sadaltager": {"gender": "Male", "description": "Knowledgeable", "tags": ["knowledgeable", "intellectual", "calm"]},
    "Rasalgethi": {"gender": "Male", "description": "Informative", "tags": ["informative", "clear", "direct"]},
    "Gacrux": {"gender": "Male", "description": "Mature", "tags": ["mature", "grounded", "deep", "authoritative"]},
    "Alnilam": {"gender": "Male", "description": "Firm", "tags": ["firm", "strong", "direct"]},
    "Orus": {"gender": "Male", "description": "Firm", "tags": ["firm", "commanding", "steady"]},
    "Algenib": {"gender": "Male", "description": "Gravelly", "tags": ["gravelly", "gritty", "deep", "husky"]},
    "Fenrir": {"gender": "Male", "description": "Excitable", "tags": ["excitable", "energetic", "passionate"]},
    "Enceladus": {"gender": "Male", "description": "Breathy", "tags": ["breathy", "soft", "intimate", "subdued"]},
    "Umbriel": {"gender": "Male", "description": "Easy-going", "tags": ["easy-going", "relaxed", "casual"]},
    "Zubenelgenubi": {"gender": "Male", "description": "Casual", "tags": ["casual", "conversational", "laid-back"]},
    "Schedar": {"gender": "Male", "description": "Even", "tags": ["even", "balanced", "neutral", "calm"]},

    # Neutral / Flexible Voices
    "Iapetus": {"gender": "Neutral", "description": "Clear", "tags": ["clear", "neutral", "balanced"]},
    "Algieba": {"gender": "Neutral", "description": "Smooth", "tags": ["smooth", "gentle", "neutral"]},
}


def resolve_base_voice(gender: str = "Female", age: str = "Young Adult", style: str = "Warm & Empathetic") -> str:
    """Automatically selects the best-matching prebuilt Gemini voice based on Gender, Age, and Style."""
    g = (gender or "Female").strip().lower()
    s = (style or "").strip().lower()
    a = (age or "").strip().lower()

    if "female" in g:
        if any(k in s for k in ["soft", "quiet"]):
            return "Achernar"
        if any(k in s for k in ["warm", "empath", "caring"]):
            return "Sulafat"
        if any(k in s for k in ["gentle", "serene", "reassur"]):
            return "Vindemiatrix"
        if any(k in s for k in ["calm", "analyt", "profess", "firm", "serio"]):
            return "Kore"
        if any(k in s for k in ["clear", "articulate", "precis"]):
            return "Erinome"
        if any(k in s for k in ["youth", "bright", "cheer"]) or "youth" in a:
            return "Leda"
        if any(k in s for k in ["upbeat", "playful"]):
            return "Laomedeia"
        if any(k in s for k in ["breezy", "relaxed"]):
            return "Aoede"
        if any(k in s for k in ["casual", "easy"]):
            return "Callirrhoe"
        if any(k in s for k in ["vibrant", "sassy", "energ"]):
            return "Autonoe"
        if any(k in s for k in ["smooth", "melodic"]):
            return "Despina"
        return "Sulafat"
    elif "male" in g:
        if any(k in s for k in ["warm", "friend", "caring", "empath"]):
            return "Achird"
        if any(k in s for k in ["upbeat", "cheer", "playful"]):
            return "Puck"
        if any(k in s for k in ["lively", "vibrant", "dynam"]):
            return "Sadachbia"
        if any(k in s for k in ["knowledg", "intellect"]):
            return "Sadaltager"
        if any(k in s for k in ["mature", "deep", "authorit"]) or "mature" in a or "senior" in a:
            return "Gacrux"
        if any(k in s for k in ["soft", "breathy", "subdued", "intimat"]):
            return "Enceladus"
        if any(k in s for k in ["excit", "passionat"]):
            return "Fenrir"
        if any(k in s for k in ["casual", "laid-back"]):
            return "Zubenelgenubi"
        if any(k in s for k in ["gravel", "gritty", "husky"]):
            return "Algenib"
        if any(k in s for k in ["even", "balance"]):
            return "Schedar"
        return "Charon"
    else:
        if any(k in s for k in ["smooth", "gentle", "warm"]):
            return "Algieba"
        return "Iapetus"


def voice_to_character_profile(voice_name: str) -> dict:
    """Derives intuitive Gender, Age, and Style character traits from a prebuilt Gemini voice name."""
    info = GEMINI_VOICES.get(voice_name, {})
    if not info:
        return {}
    gender_raw = info.get("gender", "Female")
    if gender_raw == "Female":
        gender = "Female"
    elif gender_raw == "Male":
        gender = "Male"
    else:
        gender = "Non-binary / Neutral"

    tags = [t.lower() for t in info.get("tags", [])]
    desc = info.get("description", "").lower()
    all_text = " ".join(tags + [desc])

    if any(k in all_text for k in ["youthful"]):
        age = "Youthful (18 - 25)"
    elif any(k in all_text for k in ["mature", "senior", "gravelly", "gritty"]):
        age = "Mature / Senior (50+)"
    elif any(k in all_text for k in ["firm", "commanding", "authoritative", "informative", "serious"]):
        age = "Adult (30s - 50s)"
    else:
        age = "Young Adult (20s - 30s)"

    if any(k in all_text for k in ["vibrant", "dynamic", "sassy", "forward", "confident"]):
        style = "Vibrant & Sassy"
    elif any(k in all_text for k in ["warm", "empathetic", "caring", "friendly"]):
        style = "Warm & Empathetic"
    elif any(k in all_text for k in ["gentle", "serene", "soft", "reassuring", "breathy"]):
        style = "Gentle & Serene"
    elif any(k in all_text for k in ["calm", "smooth", "intellectual", "knowledgeable", "husky"]):
        style = "Calm & Analytical"
    elif any(k in all_text for k in [
        "informative", "professional", "serious", "clear", "articulate", "precise",
        "firm", "strong", "commanding", "authoritative", "direct", "grounded",
    ]):
        style = "Professional & Informative"
    elif any(k in all_text for k in ["cheerful", "upbeat", "lively", "energetic", "excitable", "bright"]):
        style = "Cheerful & Energetic"
    elif any(k in all_text for k in ["casual", "playful", "breezy", "relaxed", "easy-going", "conversational", "laid-back"]):
        style = "Casual & Playful"
    else:
        style = "Warm & Empathetic"

    return {"gender": gender, "age": age, "style": style}


def normalize_gemini_voice_models(voice_models) -> list:
    """Sanitizes voice model list: maps legacy/invalid model identifiers to valid ones,
    deduplicates, strips any gemini-2.5 models, ensures 'gemini-3.8-flash-tts' is primary,
    and ensures fallback model 'gemini-3.1-flash-tts-preview' is present."""
    normalized = []
    if isinstance(voice_models, list):
        for m in voice_models:
            if isinstance(m, str) and m.strip():
                target = GEMINI_VOICE_MODEL_ALIAS_MAP.get(m.strip(), m.strip())
                if target not in normalized and "2.5" not in target:
                    normalized.append(target)
    elif isinstance(voice_models, str) and voice_models.strip():
        target = GEMINI_VOICE_MODEL_ALIAS_MAP.get(voice_models.strip(), voice_models.strip())
        if "2.5" not in target:
            normalized.append(target)

    normalized = [m for m in normalized if "2.5" not in m]

    if not normalized:
        return list(DEFAULT_GEMINI_VOICE_MODELS)

    if "gemini-3.8-flash-tts" not in normalized:
        normalized.insert(0, "gemini-3.8-flash-tts")
    elif normalized[0] != "gemini-3.8-flash-tts":
        normalized.remove("gemini-3.8-flash-tts")
        normalized.insert(0, "gemini-3.8-flash-tts")

    if "gemini-3.1-flash-tts-preview" not in normalized:
        normalized.append("gemini-3.1-flash-tts-preview")
    return normalized


def resolve_gemini_voice_models(settings: Any) -> List[str]:
    """Resolves ordered Gemini TTS model list, honoring explicit `core.tts.gemini.tts-model` first."""
    raw_voice_models = (
        settings.get("core.gemini.voice-models", list(DEFAULT_GEMINI_VOICE_MODELS))
        if settings is not None
        else list(DEFAULT_GEMINI_VOICE_MODELS)
    )
    normalized = normalize_gemini_voice_models(raw_voice_models)
    preferred = ""
    if settings is not None:
        preferred = str(settings.get("core.tts.gemini.tts-model", "") or "").strip()
    if preferred:
        preferred = GEMINI_VOICE_MODEL_ALIAS_MAP.get(preferred, preferred)
        ordered = [preferred] + [m for m in normalized if m != preferred]
        return ordered
    return normalized


def build_gemini_tts_prompt(settings, agent_id: str, text: str, somatic_text: str = "") -> str:
    """Formats the TTS prompt cleanly using natural positive direction without markdown scaffolding."""
    override_prompt = settings.get("core.tts.gemini.override-prompt", False) if settings else False
    custom_prompt = (settings.get("core.tts.gemini.custom-prompt", "") if settings else "").strip()

    if override_prompt and custom_prompt:
        if "{transcript}" in custom_prompt:
            return custom_prompt.replace("{transcript}", text)
        elif "{text}" in custom_prompt:
            return custom_prompt.replace("{text}", text)
        elif custom_prompt.endswith(":"):
            return f"{custom_prompt}\n\n{text}"
        else:
            return f"{custom_prompt}:\n\n{text}"

    agent_name = settings.get("core.agent.name", "Assistant") if settings else "Assistant"
    custom_accent = (settings.get("core.tts.gemini.custom-accent", "") if settings else "").strip()
    accent = custom_accent if custom_accent else (settings.get("core.tts.gemini.accent", "South African") if settings else "South African")

    custom_style = (settings.get("core.tts.gemini.custom-style", "") if settings else "").strip()
    style = custom_style if custom_style else (settings.get("core.tts.gemini.style", "Warm & Empathetic") if settings else "Warm & Empathetic")
    clean_style = style.replace("&", "and").strip()

    demeanor_part = f" with a {somatic_text.lower()} demeanor" if somatic_text else ""
    return (
        f"Read the following transcript aloud as {agent_name} in a natural {accent} accent, "
        f"using a {clean_style.lower()} tone{demeanor_part} with clear articulation and natural conversational pacing:\n\n"
        f"{text}"
    )


def build_gemini_tts_style(settings, agent_id: str = None, somatic_text: str = "") -> str:
    """Builds the directorial delivery style instruction for Gemini 3.8 speech_metadata."""
    override_prompt = settings.get("core.tts.gemini.override-prompt", False) if settings else False
    custom_prompt = (settings.get("core.tts.gemini.custom-prompt", "") if settings else "").strip()

    if override_prompt and custom_prompt:
        clean_prompt = custom_prompt
        for placeholder in ["{transcript}", "{text}"]:
            clean_prompt = clean_prompt.replace(placeholder, "")
        clean_prompt = clean_prompt.strip()
        if clean_prompt.lower().startswith("read the following transcript aloud as"):
            colon_idx = clean_prompt.rfind(":")
            if colon_idx != -1:
                clean_prompt = clean_prompt[:colon_idx].strip()
        elif clean_prompt.endswith(":"):
            clean_prompt = clean_prompt[:-1].strip()
        if clean_prompt:
            return clean_prompt

    custom_accent = (settings.get("core.tts.gemini.custom-accent", "") if settings else "").strip()
    accent = custom_accent if custom_accent else (settings.get("core.tts.gemini.accent", "South African") if settings else "South African")

    custom_style = (settings.get("core.tts.gemini.custom-style", "") if settings else "").strip()
    style = custom_style if custom_style else (settings.get("core.tts.gemini.style", "Warm & Empathetic") if settings else "Warm & Empathetic")
    clean_style = style.replace("&", "and").strip()

    demeanor_part = f", with a {somatic_text.lower()} demeanor" if somatic_text else ""
    return (
        f"natural {accent} accent, {clean_style.lower()} tone{demeanor_part} with clear articulation and natural conversational pacing"
    )


def build_gemini_tts_payload(model: str, settings, agent_id: str, text: str, somatic_text: str = ""):
    """Builds model-specific request payload.
    Gemini 3.8 uses a verbatim transcript with speech_metadata delivery direction.
    Legacy preview models use an integrated directive prompt preamble."""
    model = GEMINI_VOICE_MODEL_ALIAS_MAP.get(model, model)
    if model and ("3.8" in model or model.startswith("gemini-3.8")):
        style = build_gemini_tts_style(settings, agent_id, somatic_text=somatic_text)
        if hasattr(types, "SpeechMetadata"):
            speech_metadata = types.SpeechMetadata(style=style)
            part = types.Part(text=text, speech_metadata=speech_metadata)
            return [types.Content(role="user", parts=[part])]
        else:
            return f"Read the following transcript aloud in style: {style}\n\n{text}"
    return build_gemini_tts_prompt(settings, agent_id, text, somatic_text=somatic_text)


def resolve_gemini_voice(settings, voice_override: Optional[str] = None) -> str:
    """Resolves the active Gemini voice name or custom Voice ID (`voice_...`)."""
    if voice_override:
        return voice_override
    if settings is None:
        return resolve_base_voice()

    override_prompt = settings.get("core.tts.gemini.override-prompt", False)
    saved_voice = settings.get("core.tts.gemini.model-name")
    voice_selection_mode = settings.get("core.tts.gemini.voice-selection-mode", "auto")
    custom_voice_id = (settings.get("core.tts.gemini.custom-voice-id", "") or "").strip()

    if voice_selection_mode == "custom_voice_id" and custom_voice_id:
        return custom_voice_id
    if voice_selection_mode == "prebuilt" and saved_voice:
        return saved_voice
    if saved_voice and (override_prompt or saved_voice in GEMINI_VOICES or str(saved_voice).startswith("voice_")):
        return saved_voice

    gender = settings.get("core.tts.gemini.gender", "Female")
    age = settings.get("core.tts.gemini.age", "Young Adult")
    custom_style = (settings.get("core.tts.gemini.custom-style", "") or "").strip()
    style = custom_style if custom_style else settings.get("core.tts.gemini.style", "Warm & Empathetic")
    return resolve_base_voice(gender, age, style)


def read_somatic_demeanor(agent_id: Optional[str]) -> str:
    """Reads somatic_state.json to derive fatigue demeanor cue for Gemini TTS."""
    if not agent_id:
        return ""
    try:
        from config import paths
        state_path = os.path.join(paths.get_base_dir_for(agent_id), "somatic_state.json")
        if os.path.exists(state_path):
            with open(state_path, "r", encoding="utf-8") as f:
                somatic = json.load(f)
            percent = somatic.get("percent")
            if percent is None:
                current_weight = somatic.get("session_fatigue_tokens", somatic.get("current_task_weight", 0))
                max_weight = somatic.get("token_limit", somatic.get("max_weight", 1000))
                percent = (current_weight / max_weight) * 100 if max_weight else 0
            if percent >= 50:
                return "Slightly tired, weary, and subdued due to cognitive fatigue."
            elif percent >= 25:
                return "Slightly subdued and contemplative due to moderate fatigue."
    except Exception:
        pass
    return ""


def _resolve_gemini_tts_api_key(settings: Any) -> Optional[str]:
    if settings is None:
        return None
    if isinstance(settings, str):
        return settings.strip() or None
    getter = getattr(settings, "get_env", None)
    if callable(getter):
        key = getter("GEMINI_TTS_API_KEY") or getter("GEMINI_API_KEY")
        return key.strip() if isinstance(key, str) and key.strip() else None
    return None


def _build_voice_config(voice_name: str):
    if voice_name and str(voice_name).startswith("voice_"):
        return types.VoiceConfig(voice=voice_name)
    return types.VoiceConfig(
        prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=voice_name)
    )


class GeminiTTSWorker(BaseTTSWorker):
    """Cloud Gemini 3.8 Flash TTS backend with 3-tier fallback cascade."""

    provider_id = "gemini"
    provider_aliases = ("gemini_tts",)
    sample_rate = 24000

    def __init__(self, agent_id: Optional[str] = None) -> None:
        super().__init__(agent_id=agent_id)
        self._stop_event = threading.Event()
        self.last_model_used: str = DEFAULT_GEMINI_VOICE_MODELS[0]

    def stop(self) -> None:
        self._is_stopped = True
        self._stop_event.set()

    def is_available(self, settings: Any = None) -> bool:
        return bool(_resolve_gemini_tts_api_key(settings))

    def list_voices(self, settings: Any = None) -> List[Dict[str, Any]]:
        return [
            VoiceProfile(
                voice_id=name,
                name=name,
                provider_id="gemini",
                gender=meta.get("gender", ""),
                description=meta.get("description", ""),
                tags=tuple(meta.get("tags", ())),
                sample_rate=24000,
                metadata=voice_to_character_profile(name),
            ).to_dict()
            for name, meta in GEMINI_VOICES.items()
        ]

    def synthesize_stream(
        self,
        text: str,
        settings: Any,
        voice_override: Optional[str] = None,
        **kwargs: Any,
    ) -> Iterable[bytes]:
        self._is_stopped = False
        self._stop_event.clear()

        api_key = kwargs.get("api_key") or _resolve_gemini_tts_api_key(settings)
        if not api_key:
            raise RuntimeError("GEMINI_TTS_API_KEY or GEMINI_API_KEY is not configured.")

        resolved_voice = resolve_gemini_voice(settings, voice_override=voice_override)
        somatic_text = kwargs.get("somatic_text")
        if somatic_text is None:
            somatic_text = read_somatic_demeanor(self.agent_id)

        voice_models = resolve_gemini_voice_models(settings)
        client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(api_version="v1beta"),
        )

        max_attempts = max(2, len(voice_models))
        last_err: Optional[Exception] = None

        for attempt in range(1, max_attempts + 1):
            if self._is_stopped or self._stop_event.is_set():
                return

            current_model = voice_models[min(attempt - 1, len(voice_models) - 1)]
            current_model = GEMINI_VOICE_MODEL_ALIAS_MAP.get(current_model, current_model)
            self.last_model_used = current_model
            payload = build_gemini_tts_payload(
                current_model, settings, self.agent_id, text, somatic_text=somatic_text
            )
            try:
                response_stream = client.models.generate_content_stream(
                    model=current_model,
                    contents=payload,
                    config=types.GenerateContentConfig(
                        response_modalities=["AUDIO"],
                        speech_config=types.SpeechConfig(
                            voice_config=_build_voice_config(resolved_voice)
                        ),
                        automatic_function_calling=types.AutomaticFunctionCallingConfig(
                            disable=True
                        ),
                    ),
                )
                leftover_pcm = b""
                for chunk in response_stream:
                    if self._is_stopped or self._stop_event.is_set():
                        return
                    if not chunk.candidates:
                        continue
                    candidate = chunk.candidates[0]
                    finish_reason = getattr(candidate, "finish_reason", None)
                    reason_name = None
                    if finish_reason is not None:
                        if hasattr(finish_reason, "name") and isinstance(finish_reason.name, str):
                            reason_name = finish_reason.name
                        elif isinstance(finish_reason, str):
                            reason_name = finish_reason
                    if reason_name and reason_name not in ("STOP", "FINISH_REASON_UNSPECIFIED"):
                        raise RuntimeError(
                            f"Gemini TTS stream aborted early with finish_reason: {reason_name}"
                        )
                    if not candidate.content or not candidate.content.parts:
                        continue
                    for part in candidate.content.parts:
                        if hasattr(part, "inline_data") and part.inline_data and part.inline_data.data:
                            data = leftover_pcm + part.inline_data.data
                            if len(data) % 2 != 0:
                                leftover_pcm = data[-1:]
                                data = data[:-1]
                            else:
                                leftover_pcm = b""
                            if data:
                                yield data
                if leftover_pcm and not self._is_stopped:
                    yield leftover_pcm + b"\x00"
                return
            except Exception as exc:
                last_err = exc
                if self._is_stopped or self._stop_event.is_set():
                    return
                if attempt < max_attempts:
                    next_model = voice_models[min(attempt, len(voice_models) - 1)]
                    logger.warning(
                        f"Gemini TTS streaming error on attempt {attempt} ({current_model}): {exc}. "
                        f"Retrying with {next_model}..."
                    )
                    time.sleep(0.5)
                else:
                    raise last_err

    def synthesize_sample(
        self,
        settings: Any,
        voice_name: str,
        style: str = "",
        text: str = "",
    ) -> bytes:
        api_key = _resolve_gemini_tts_api_key(settings)
        if not api_key:
            raise RuntimeError("GEMINI_TTS_API_KEY or GEMINI_API_KEY is not configured.")
        return synthesize_gemini_voice_sample(api_key, voice_name, style=style, text=text)

    @classmethod
    def fetch_available_models(cls, api_key: str = None) -> List[str]:
        """Queries Google GenAI's models.list() endpoint for Gemini TTS models."""
        if not api_key or not str(api_key).strip():
            raise ValueError("Gemini API key is required to fetch available voice models.")
        client = genai.Client(api_key=str(api_key).strip())
        models = []
        for m in client.models.list():
            name = getattr(m, "name", "") or ""
            if name.startswith("models/"):
                name = name[len("models/"):]
            if "tts" in name.lower():
                models.append(name)
        sorted_models = sorted(list(set(models)), key=lambda s: s.lower())
        logger.info(f"Successfully fetched {len(sorted_models)} TTS models from Gemini catalog.")
        return sorted_models


def synthesize_gemini_voice_sample(api_key: str, voice_name: str, style: str = "", text: str = "") -> bytes:
    """Synthesizes a short audition audio sample using gemini-3.8-flash-tts."""
    if not text:
        text = f"Hello, I am {voice_name}, one of the Gemini voices."
    client = genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(api_version="v1beta"),
    )
    if hasattr(types, "SpeechMetadata") and style:
        part = types.Part(text=text, speech_metadata=types.SpeechMetadata(style=style))
        contents = [types.Content(role="user", parts=[part])]
    elif style:
        contents = f"Read the following transcript aloud in style: {style}\n\n{text}"
    else:
        contents = text

    response = client.models.generate_content(
        model="gemini-3.8-flash-tts",
        contents=contents,
        config=types.GenerateContentConfig(
            response_modalities=["AUDIO"],
            speech_config=types.SpeechConfig(
                voice_config=_build_voice_config(voice_name)
            ),
            automatic_function_calling=types.AutomaticFunctionCallingConfig(
                disable=True
            ),
        ),
    )
    if response.candidates:
        for cand in response.candidates:
            if cand.content and cand.content.parts:
                for p in cand.content.parts:
                    if hasattr(p, "inline_data") and p.inline_data and p.inline_data.data:
                        raw_data = p.inline_data.data
                        if raw_data.startswith(b"RIFF"):
                            return raw_data
                        buf = io.BytesIO()
                        with wave.open(buf, "wb") as wf:
                            wf.setnchannels(1)
                            wf.setsampwidth(2)
                            wf.setframerate(24000)
                            wf.writeframes(raw_data)
                        return buf.getvalue()
    return b""

