from core.base_cognitive_worker import (
    BaseCognitiveWorker,
    SubstrateSnapshot,
    TurnUsage,
    compute_effective_billed_tokens,
    get_cache_billing_multipliers,
    safe_nonneg_int,
)
from core.media_type import audio_format_for_mime, detect_mime_type
from core.prompt_context import (
    fit_system_prompt,
    format_prompt_footprint,
    inject_static_worker_instructions,
    split_system_prompt_for_caching,
)
import os
import re
import time
import threading
import logging
import json
import base64
import mimetypes
import uuid
import urllib.request
from core.events import Signal
from core.settings_manager import SettingsManager

try:
    import openai
except ImportError:
    openai = None

# Load environment variables

logger = logging.getLogger("core.OpenrouterWorker")


def _convert_schema_types(schema):
    if isinstance(schema, dict):
        new_schema = {}
        for k in sorted(schema.keys(), key=str):
            v = schema[k]
            if k == "type" and isinstance(v, str):
                new_schema[k] = v.lower()
            elif isinstance(v, (dict, list)):
                new_schema[k] = _convert_schema_types(v)
            else:
                new_schema[k] = v
        return new_schema
    elif isinstance(schema, list):
        return [_convert_schema_types(item) for item in schema]
    return schema


def _convert_to_openai_tool(genai_tool):
    return {
        "type": "function",
        "function": {
            "name": genai_tool["name"],
            "description": genai_tool.get("description", ""),
            "parameters": _convert_schema_types(genai_tool.get("parameters", {"type": "object", "properties": {}}))
        }
    }


def _normalize_model_name(model_name: str) -> str:
    """
    Normalizes a model identifier for OpenRouter.
    If the model already includes an organization prefix (contains '/'), it is returned as-is.
    Otherwise, maps well-known model families to their canonical OpenRouter slugs.
    """
    if not model_name:
        return model_name
    m = model_name.strip()
    if "/" in m:
        return m
    low = m.lower()
    if "mimo" in low:
        return f"xiaomi/{low}"
    if low.startswith("gpt-") or low.startswith("o1") or low.startswith("o3") or low.startswith("o4"):
        return f"openai/{low}"
    if low.startswith("claude-"):
        return f"anthropic/{low}"
    if low.startswith("deepseek-"):
        return f"deepseek/{low}"
    if low.startswith("gemini-"):
        return f"google/{low}"
    if low.startswith("llama-"):
        return f"meta-llama/{low}"
    if low.startswith("qwen-"):
        return f"qwen/{low}"
    if low.startswith("mistral-"):
        return f"mistralai/{low}"
    if low.startswith("glm-"):
        return f"z-ai/{low}"
    if low.startswith("grok-"):
        return f"x-ai/{low}"
    if low.startswith("kimi-"):
        return f"moonshotai/{low}"
    if low.startswith("minimax-"):
        return f"minimax/{low}"
    if low.startswith("gemma-"):
        return f"google/{low}"
    return m


def _strip_openrouter_slug(norm_model: str) -> str:
    """Normalizes an OpenRouter model slug by removing whitespace, leading '~', and ':suffix'."""
    if not isinstance(norm_model, str):
        return ""
    low = norm_model.strip().lower()
    if low.startswith("~"):
        low = low[1:]
    if ":" in low:
        low = low.split(":", 1)[0]
    return low


def _is_anthropic_model(norm_model: str) -> bool:
    """Returns True if the normalized OpenRouter model slug targets Anthropic Claude."""
    return _strip_openrouter_slug(norm_model).startswith("anthropic/")


def _is_gemini_model(norm_model: str) -> bool:
    """Returns True if the normalized OpenRouter model slug targets Google Gemini."""
    return _strip_openrouter_slug(norm_model).startswith("google/gemini")


_QWEN_EXPLICIT_CACHE_SLUGS = frozenset({
    "qwen/qwen3-max",
    "qwen/qwen-plus",
    "qwen/qwen3.6-plus",
    "qwen/qwen3-coder-plus",
    "qwen/qwen3-coder-flash",
})
_SNAPSHOT_SUFFIX_RE = re.compile(r"-\d{2}-\d{2}$")


def _is_qwen_explicit_cache_model(norm_model: str) -> bool:
    """Returns True for Qwen models supporting explicit cache_control (excluding snapshot endpoints)."""
    base = _strip_openrouter_slug(norm_model)
    if _SNAPSHOT_SUFFIX_RE.search(base):
        return False
    return base in _QWEN_EXPLICIT_CACHE_SLUGS


def _is_deepseek_explicit_cache_model(norm_model: str) -> bool:
    """Returns True for DeepSeek models supporting explicit cache_control on OpenRouter."""
    return _strip_openrouter_slug(norm_model) == "deepseek/deepseek-v3.2"


def _is_openai_model(norm_model: str) -> bool:
    """Returns True if the normalized OpenRouter model slug targets OpenAI."""
    return _strip_openrouter_slug(norm_model).startswith("openai/")


_OPENAI_GPT_VERSION_RE = re.compile(r"(?:^|[-/])gpt-(\d+)(?:\.(\d+))?")


def _is_openai_gpt56_or_newer(norm_model: str) -> bool:
    """Returns True for OpenAI GPT-5.6+ and GPT-6.x models on OpenRouter."""
    if not _is_openai_model(norm_model):
        return False
    base = _strip_openrouter_slug(norm_model)
    match = _OPENAI_GPT_VERSION_RE.search(base)
    if not match:
        return False
    major = int(match.group(1))
    minor = int(match.group(2)) if match.group(2) is not None else 0
    return major >= 6 or (major == 5 and minor >= 6)


_REASONING_DETAIL_KEYS = (
    "type",
    "id",
    "format",
    "index",
    "text",
    "summary",
    "signature",
    "data",
    "encrypted",
)


def _normalize_reasoning_detail_item(item) -> dict | None:
    """Converts a dict or SDK reasoning_details item into a plain dict with concrete fields."""
    if isinstance(item, dict):
        out = {k: v for k, v in item.items() if v is not None}
        return out or None
    if hasattr(item, "model_dump"):
        try:
            dumped = item.model_dump(exclude_none=True)
            if isinstance(dumped, dict):
                return dumped or None
        except Exception:
            pass
    out = {}
    for k in _REASONING_DETAIL_KEYS:
        v = getattr(item, k, None)
        if isinstance(v, (str, int, float, bool, list, dict)):
            out[k] = v
    return out or None


def _is_compatible_reasoning_item(existing: dict, incoming: dict) -> bool:
    ex_type = existing.get("type")
    in_type = incoming.get("type")
    if ex_type and in_type and ex_type != in_type:
        return False
    ex_id = existing.get("id")
    in_id = incoming.get("id")
    if ex_id and in_id and ex_id != in_id:
        return False
    return True


def _merge_reasoning_detail_dict(existing: dict, incoming: dict) -> None:
    """Merges streaming delta fields into an accumulated reasoning_details dict in place."""
    for text_key in ("text", "summary"):
        val = incoming.get(text_key)
        if isinstance(val, str) and val:
            prev = existing.get(text_key)
            existing[text_key] = (prev + val) if isinstance(prev, str) else val

    for blob_key in ("signature", "data", "encrypted"):
        val = incoming.get(blob_key)
        if isinstance(val, str) and val:
            prev = existing.get(blob_key)
            if not isinstance(prev, str) or not prev:
                existing[blob_key] = val
            elif prev != val:
                existing[blob_key] = prev + val

    for k, v in incoming.items():
        if k in ("text", "summary", "signature", "data", "encrypted"):
            continue
        if v is not None and existing.get(k) is None:
            existing[k] = v


def _merge_reasoning_details(acc: list, incoming) -> None:
    """Accumulates and merges structured reasoning_details chunks without losing signatures or blobs."""
    if not isinstance(incoming, list):
        return
    for raw_item in incoming:
        norm = _normalize_reasoning_detail_item(raw_item)
        if not norm:
            continue

        in_idx = norm.get("index")
        in_id = norm.get("id")
        target = None

        if isinstance(in_idx, int) and not isinstance(in_idx, bool):
            for ex in acc:
                if ex.get("index") == in_idx and _is_compatible_reasoning_item(ex, norm):
                    target = ex
                    break
        elif isinstance(in_id, str) and in_id:
            for ex in acc:
                if ex.get("id") == in_id and _is_compatible_reasoning_item(ex, norm):
                    target = ex
                    break
        elif acc:
            last = acc[-1]
            last_idx = last.get("index")
            last_id = last.get("id")
            if (
                not (isinstance(last_idx, int) and not isinstance(last_idx, bool))
                and not last_id
                and last.get("type") in ("reasoning.text", "reasoning.summary")
                and _is_compatible_reasoning_item(last, norm)
            ):
                is_sig_only = bool(norm.get("signature")) and not norm.get("text") and not norm.get("summary")
                if is_sig_only or not last.get("signature"):
                    target = last

        if target is not None:
            _merge_reasoning_detail_dict(target, norm)
        else:
            acc.append(norm)


def _extract_reasoning_details_text(items) -> str:
    """Extracts human-readable reasoning text from a list of reasoning_details items."""
    if not isinstance(items, list):
        return ""
    parts = []
    for raw_item in items:
        norm = _normalize_reasoning_detail_item(raw_item)
        if not norm:
            continue
        if isinstance(norm.get("text"), str) and norm["text"]:
            parts.append(norm["text"])
        elif isinstance(norm.get("summary"), str) and norm["summary"]:
            parts.append(norm["summary"])
    return "".join(parts)


def _safe_nonneg_int(val) -> int:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return 0
    return max(0, int(val))


def _extract_extra_dict(obj):
    """Returns a plain dict of Pydantic extra fields (`model_extra`) when present, else None."""
    if obj is None or isinstance(obj, dict):
        return None
    extra = getattr(obj, "model_extra", None)
    if isinstance(extra, dict):
        return extra
    extra = getattr(obj, "__pydantic_extra__", None)
    if isinstance(extra, dict):
        return extra
    return None


def _extract_str_field(obj, *keys) -> str | None:
    """Safely extracts a non-empty string field from a dict, SDK object, or model_extra."""
    if obj is None:
        return None
    if isinstance(obj, dict):
        for key in keys:
            val = obj.get(key)
            if isinstance(val, str) and val:
                return val
        return None
    for key in keys:
        val = getattr(obj, key, None)
        if isinstance(val, str) and val:
            return val
    extra = _extract_extra_dict(obj)
    if extra:
        for key in keys:
            val = extra.get(key)
            if isinstance(val, str) and val:
                return val
    return None


def _normalize_error_payload(raw) -> dict | None:
    """Normalizes a mid-stream error payload into a plain dict, ignoring unset MagicMocks."""
    if raw is None:
        return None
    if isinstance(raw, str):
        s = raw.strip()
        return {"message": s} if s else None
    if isinstance(raw, dict):
        if not raw:
            return None
        out = {}
        code = raw.get("code")
        if isinstance(code, (int, str)) and not isinstance(code, bool) and str(code).strip():
            out["code"] = code
        msg = raw.get("message")
        if isinstance(msg, str) and msg.strip():
            out["message"] = msg.strip()
        err_type = raw.get("type")
        if isinstance(err_type, str) and err_type.strip():
            out["type"] = err_type.strip()
        meta = raw.get("metadata")
        if isinstance(meta, dict) and meta:
            out["metadata"] = meta
        if not out:
            return {"message": json.dumps(raw, default=str)}
        return out
    out = {}
    code = getattr(raw, "code", None)
    if isinstance(code, (int, str)) and not isinstance(code, bool) and str(code).strip():
        out["code"] = code
    msg = getattr(raw, "message", None)
    if isinstance(msg, str) and msg.strip():
        out["message"] = msg.strip()
    err_type = getattr(raw, "type", None)
    if isinstance(err_type, str) and err_type.strip():
        out["type"] = err_type.strip()
    meta = getattr(raw, "metadata", None)
    if isinstance(meta, dict) and meta:
        out["metadata"] = meta
    return out or None


def _extract_stream_error(obj) -> dict | None:
    """Extracts a mid-stream error object from an SSE chunk or choice (including model_extra)."""
    if obj is None:
        return None
    if isinstance(obj, dict):
        return _normalize_error_payload(obj.get("error"))
    extra = _extract_extra_dict(obj)
    if extra and "error" in extra:
        parsed = _normalize_error_payload(extra.get("error"))
        if parsed:
            return parsed
    return _normalize_error_payload(getattr(obj, "error", None))


def _format_stream_error(err: dict | None) -> str:
    """Formats a normalized mid-stream error dict into a concise human-readable summary."""
    if not isinstance(err, dict) or not err:
        return ""
    parts = []
    if err.get("code") is not None:
        parts.append(f"code={err['code']}")
    if err.get("type"):
        parts.append(f"type={err['type']}")
    if err.get("message"):
        parts.append(str(err["message"]))
    meta = err.get("metadata")
    if isinstance(meta, dict):
        provider_name = meta.get("provider_name")
        if isinstance(provider_name, str) and provider_name.strip():
            parts.append(f"provider={provider_name.strip()}")
        raw_meta = meta.get("raw")
        if isinstance(raw_meta, str) and raw_meta.strip():
            raw_snippet = raw_meta.strip()
            if len(raw_snippet) > 300:
                raw_snippet = raw_snippet[:300] + "..."
            parts.append(f"raw={raw_snippet}")
    return "; ".join(parts)


def _is_terminal_filter_or_error(
    finish_reason: str | None,
    native_finish_reason: str | None,
    refusal_text: str,
    stream_error: dict | None,
) -> bool:
    """Returns True when an OpenRouter SSE stream terminated in a provider filter, refusal, or error."""
    fr = (finish_reason or "").strip().lower()
    nfr = (native_finish_reason or "").strip().lower()
    if fr in ("content_filter", "error"):
        return True
    if nfr in ("refusal", "content_filter"):
        return True
    if isinstance(refusal_text, str) and refusal_text.strip():
        return True
    if stream_error is not None:
        return True
    return False


def _measure_message_content_chars(content) -> int:
    if isinstance(content, str):
        return len(content)
    if isinstance(content, list):
        return sum(len(str(p)) for p in content)
    return len(str(content)) if content else 0


def _measure_trailing_tool_input_chars(history: list) -> int:
    """Measures appended tool-result (and trailing tool-media) chars since the last assistant turn."""
    total = 0
    for msg in reversed(history or ()):
        if not isinstance(msg, dict):
            continue
        role = msg.get("role")
        if role == "assistant":
            break
        if role in ("tool", "user"):
            total += _measure_message_content_chars(msg.get("content"))
    return total


_unsupported_audio_models = set()
_model_modalities_cache = {}
_cache_loaded = False


def _get_cache_file_path(filename: str) -> str:
    try:
        from config.paths import get_app_cache_dir
        cache_dir = get_app_cache_dir()
    except Exception:
        cache_dir = os.environ.get("XDG_CACHE_HOME", os.path.expanduser("~/.cache"))
    os.makedirs(cache_dir, exist_ok=True)
    return os.path.join(cache_dir, filename)


def _load_audio_capabilities_cache():
    global _unsupported_audio_models, _model_modalities_cache, _cache_loaded
    if _cache_loaded:
        return
    _cache_loaded = True

    # 1. Load unsupported models list
    try:
        unsupported_file = _get_cache_file_path("openrouter_unsupported_audio_models.json")
        if os.path.exists(unsupported_file):
            with open(unsupported_file, "r", encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, list):
                    _unsupported_audio_models.update(data)
    except Exception as e:
        logger.debug(f"Failed to load OpenRouter unsupported audio cache: {e}")

    # 2. Load model modalities cache
    try:
        modalities_file = _get_cache_file_path("openrouter_model_modalities.json")
        if os.path.exists(modalities_file):
            with open(modalities_file, "r", encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, dict):
                    _model_modalities_cache.update(data)
    except Exception as e:
        logger.debug(f"Failed to load OpenRouter modalities cache: {e}")


def _save_unsupported_audio_cache():
    try:
        unsupported_file = _get_cache_file_path("openrouter_unsupported_audio_models.json")
        with open(unsupported_file, "w", encoding="utf-8") as f:
            json.dump(sorted(list(_unsupported_audio_models)), f, indent=2)
    except Exception as e:
        logger.debug(f"Failed to save OpenRouter unsupported audio cache: {e}")


def _save_modalities_cache():
    try:
        modalities_file = _get_cache_file_path("openrouter_model_modalities.json")
        with open(modalities_file, "w", encoding="utf-8") as f:
            json.dump(_model_modalities_cache, f, indent=2)
    except Exception as e:
        logger.debug(f"Failed to save OpenRouter modalities cache: {e}")


def _model_supports_audio_input(model_name: str) -> bool:
    """
    Determines whether a given OpenRouter model supports native multimodal audio input (input_audio).
    Checks known unsupported records, cached catalog modalities, and model family heuristics.
    Fails closed (returns False) for non-audio or unknown models to prevent HTTP 404 routing errors.
    """
    if not model_name:
        return False
    _load_audio_capabilities_cache()
    norm = _normalize_model_name(model_name)
    low = norm.lower()

    # 1. If previously recorded as unsupported on OpenRouter, fail closed
    if norm in _unsupported_audio_models or model_name in _unsupported_audio_models or low in _unsupported_audio_models:
        return False

    # 2. Check catalog modalities cache if available
    if norm in _model_modalities_cache:
        mods = _model_modalities_cache[norm]
        if isinstance(mods, list):
            return "audio" in mods
    if model_name in _model_modalities_cache:
        mods = _model_modalities_cache[model_name]
        if isinstance(mods, list):
            return "audio" in mods

    # 3. Known non-audio prefixes: OpenRouter routes these through 'Filter by Input Audio Support' with 0 endpoints
    non_audio_prefixes = (
        "openai/",
        "anthropic/",
        "deepseek/",
        "meta-llama/",
        "mistralai/",
        "cohere/",
        "x-ai/",
        "amazon/",
        "gryphe/",
        "nousresearch/",
        "microsoft/",
        "liquid/",
        "perplexity/",
        "google/gemma",
    )
    # Models with explicit audio markers support audio
    if "-audio" in low or "-omni" in low:
        return True

    # If it starts with a known non-audio family, return False immediately
    if any(low.startswith(p) for p in non_audio_prefixes):
        return False

    # Known audio-capable families on OpenRouter
    if low.startswith("google/gemini") and not ("-image" in low or "banana" in low):
        return True
    if any(prefix in low for prefix in ["xiaomi/mimo", "meta/muse", "thinkingmachines/inkling"]):
        return True

    # Safe default: fail closed to avoid HTTP 404 routing failures
    return False


def _record_unsupported_audio_model(model_name: str):
    """Permanently records that a model does not support audio input on OpenRouter."""
    if not model_name:
        return
    _load_audio_capabilities_cache()
    norm = _normalize_model_name(model_name)
    _unsupported_audio_models.add(norm)
    _unsupported_audio_models.add(model_name)
    _unsupported_audio_models.add(norm.lower())
    _save_unsupported_audio_cache()


def _is_quota_error(err: Exception) -> bool:
    """
    Checks whether an error indicates that the standard AI model has reached its quota
    or hit a rate limit (HTTP 429, 402, or explicit quota/credit exhaustion).
    """
    if err is None:
        return False
    status_code = getattr(err, "status_code", None)
    if status_code is None and hasattr(err, "response") and err.response is not None:
        status_code = getattr(err.response, "status_code", None)
    if status_code in (429, 402):
        return True

    err_str = str(err).lower()
    quota_indicators = (
        "429",
        "quota",
        "rate limit",
        "rate_limit",
        "ratelimit",
        "resource_exhausted",
        "credits",
        "insufficient_quota",
        "payment required",
        "balance is too low",
        "credit balance",
        "insufficient balance",
    )
    return any(indicator in err_str for indicator in quota_indicators)


def _strip_multimodal_from_content(content):
    """
    Strips multimodal content blocks (image_url, input_audio, file) from a message's content,
    replacing them with descriptive text placeholders.
    If all resulting blocks are text, collapses the list into a single string to avoid schema validation errors.
    Returns (sanitized_content, was_modified).
    """
    if isinstance(content, str):
        return content, False
    if not isinstance(content, list):
        return content, False

    new_content = []
    modified = False
    for part in content:
        if isinstance(part, dict):
            ptype = part.get("type")
            if ptype == "input_audio":
                text_content = "[Audio attachment stripped: multimodal audio input is unsupported or failed]"
                audio_info = part.get("input_audio", {})
                b64_data = audio_info.get("data") if isinstance(audio_info, dict) else None
                used_stt = False
                if b64_data:
                    try:
                        import tempfile
                        import base64
                        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_f:
                            tmp_f.write(base64.b64decode(b64_data))
                            tmp_wav = tmp_f.name
                        from core.local_stt import LocalSTT
                        stt_text = LocalSTT().transcribe(tmp_wav)
                        if os.path.exists(tmp_wav):
                            os.remove(tmp_wav)
                        if stt_text and not stt_text.startswith("Failed"):
                            text_content += f"\n[Voice Message Transcription: {stt_text}]"
                            used_stt = True
                            from core.perception import format_modality_fidelity_qualifier
                            qual = format_modality_fidelity_qualifier(
                                LocalSTT.build_fidelity_record("", channel="LOCAL_GUI", reason="runtime_multimodal_rejected")
                            )
                            if qual:
                                text_content += f"\n{qual}"
                    except Exception:
                        pass
                if not used_stt:
                    from core.perception import ModalityFidelityRecord, format_modality_fidelity_qualifier
                    qual = format_modality_fidelity_qualifier(ModalityFidelityRecord(
                        input_type="audio",
                        channel="LOCAL_GUI",
                        ingestion_mode="stripped_unsupported",
                        engine="none",
                        prosody_preserved=False,
                        reason="runtime_multimodal_rejected",
                    ))
                    if qual:
                        text_content += f"\n{qual}"
                new_content.append({
                    "type": "text",
                    "text": text_content
                })
                modified = True
            elif ptype == "image_url":
                from core.perception import ModalityFidelityRecord, format_modality_fidelity_qualifier
                qual = format_modality_fidelity_qualifier(ModalityFidelityRecord(
                    input_type="image",
                    channel="LOCAL_GUI",
                    ingestion_mode="stripped_unsupported",
                    engine="none",
                    prosody_preserved=False,
                    reason="runtime_multimodal_rejected",
                ))
                txt = "[Image attachment stripped: multimodal image input is unsupported or failed]"
                if qual:
                    txt = f"{txt}\n{qual}"
                new_content.append({
                    "type": "text",
                    "text": txt
                })
                modified = True
            elif ptype == "file":
                from core.perception import ModalityFidelityRecord, format_modality_fidelity_qualifier
                qual = format_modality_fidelity_qualifier(ModalityFidelityRecord(
                    input_type="file",
                    channel="LOCAL_GUI",
                    ingestion_mode="stripped_unsupported",
                    engine="none",
                    prosody_preserved=False,
                    reason="runtime_multimodal_rejected",
                ))
                txt = "[File attachment stripped: multimodal file input is unsupported or failed]"
                if qual:
                    txt = f"{txt}\n{qual}"
                new_content.append({
                    "type": "text",
                    "text": txt
                })
                modified = True
            else:
                new_content.append(part)
        else:
            new_content.append(part)

    if not modified:
        return content, False

    if all(isinstance(p, dict) and p.get("type") == "text" for p in new_content):
        collapsed = "\n".join(p.get("text", "") for p in new_content if p.get("text"))
        return collapsed, True

    return new_content, True


def _strip_multimodal_from_history(history: list) -> bool:
    """Strips multimodal content blocks in-place from history turns. Returns True if any were modified."""
    modified_any = False
    for msg in history:
        if isinstance(msg, dict) and msg.get("role") == "user" and isinstance(msg.get("content"), list):
            new_content, modified = _strip_multimodal_from_content(msg["content"])
            if modified:
                msg["content"] = new_content
                modified_any = True
    return modified_any


def _has_multimodal_content(history: list) -> bool:
    """Checks if any user message in history contains multimodal content blocks."""
    for msg in history:
        if isinstance(msg, dict) and msg.get("role") == "user" and isinstance(msg.get("content"), list):
            for part in msg["content"]:
                if isinstance(part, dict) and part.get("type") in ("image_url", "input_audio", "file"):
                    return True
    return False


class FunctionCallObject:
    def __init__(self, name, args, parse_error=None):
        self.name = name
        self.args = args
        self.parse_error = parse_error


class OpenRouterWorker(BaseCognitiveWorker):
    provider_id = "openrouter"
    provider_aliases = ()
    api_key_env_var = "OPENROUTER_API_KEY"
    normalize_model_name = staticmethod(_normalize_model_name)
    _normalize_model_name = staticmethod(_normalize_model_name)
    _is_anthropic_model = staticmethod(_is_anthropic_model)
    model_supports_audio_input = staticmethod(_model_supports_audio_input)
    record_unsupported_audio_model = staticmethod(_record_unsupported_audio_model)

    def __init__(self, agent_id=None):
        super().__init__()
        self.agent_id = agent_id
        logging.debug("OpenRouterWorker.__init__ called.")
        self.client = None
        self.settings = SettingsManager(agent_id=self.agent_id)
        self.thought_received = Signal()  # text, list of function calls
        self.error_occurred = Signal()
        self.tokens_consumed = Signal()  # int
        self._init_base_cognitive_state()

        self.api_key = self.settings.get_env("OPENROUTER_API_KEY")
        self.available = False
        self.last_error = None
        if openai is None:
            self.last_error = "openai package is not installed"
            if not self.settings.get("core.first-run", False):
                logging.error(self.last_error)
                self.error_occurred.emit("OpenAI package not installed.")
        elif not self.api_key:
            self.last_error = "OPENROUTER_API_KEY not found in .env"
            if self.settings.get("core.first-run", False):
                logging.info(
                    "OPENROUTER_API_KEY not found in .env (expected on first run)")
            else:
                logging.error(self.last_error)
                self.error_occurred.emit(
                    "Missing OpenRouter API Key. Please check settings.")
        else:
            try:
                self.client = openai.OpenAI(
                    api_key=self.api_key,
                    base_url="https://openrouter.ai/api/v1",
                    timeout=180.0,
                    default_headers={
                        "HTTP-Referer": "https://github.com/OpenTangent/OpenAmity",
                        "X-Title": "Open Amity"
                    }
                )
                self.available = True
            except Exception as e:
                self.last_error = f"Error initializing OpenRouter Client: {e}"
                logging.error(self.last_error, exc_info=True)
                self.error_occurred.emit(f"Client Init Error: {e}")

        self.running = False
        self.is_processing = False
        self._abort_flag = False
        self.sys_instruct = None
        self.tools = None
        self.openai_tools = None
        self.history = []
        self.consumed_tool_call_ids = set()
        self.current_model = "MiMo-V2.6-Pro"
        self.primary_model = "MiMo-V2.6-Pro"
        self.light_model = "gpt-6-luna"
        self.multimodal_failed = False
        self.last_assistant_text = ""
        self.last_reasoning_text = ""
        self.last_finish_reason = None
        self.last_native_finish_reason = None
        self.last_refusal_text = ""
        self.last_stream_error = None
        self.last_turn_refused = False
        self._pending_tool_input_chars = 0
        self._openrouter_session_id = f"openamity-{uuid.uuid4().hex[:16]}"

        # Audio STT setup
        from core.local_stt import LocalSTT
        self.local_stt = LocalSTT()

    def is_running(self):
        return self.running

    def start_session(self, system_instruction=None, tools=None, clear_history=False):
        logging.debug("start_session called in OpenRouterWorker")
        if not getattr(self, 'available', False):
            logging.error(
                "Attempted to start session but OpenRouterWorker is unavailable.")
            self.error_occurred.emit(
                "Session Start Error: OpenRouter Worker is not available")
            return

        self._append_worker_static_instructions = True
        self.sys_instruct = inject_static_worker_instructions(system_instruction or "")
        self.sys_instruct = fit_system_prompt(self.sys_instruct, self.settings, tools)
        logging.debug(f"OpenRouterWorker prompt footprint: {format_prompt_footprint(self.sys_instruct, tools)}")
        self.tools = tools
        self.openai_tools = []
        if self.tools:
            for t in self.tools:
                self.openai_tools.append(_convert_to_openai_tool(t))
            self.openai_tools.sort(key=lambda item: str(item.get("function", {}).get("name", "")))

        if clear_history:
            self.history = []
            self.consumed_tool_call_ids = set()
            self.multimodal_failed = False
            self.last_assistant_text = ""
            self.last_reasoning_text = ""
            self.last_finish_reason = None
            self.last_native_finish_reason = None
            self.last_refusal_text = ""
            self.last_stream_error = None
            self.last_turn_refused = False
            self._pending_tool_input_chars = 0
            self._openrouter_session_id = f"openamity-{uuid.uuid4().hex[:16]}"
            self._reset_media_culling_state()
        elif not getattr(self, "_openrouter_session_id", None):
            self._openrouter_session_id = f"openamity-{uuid.uuid4().hex[:16]}"

        # Determine model
        from core.cognitive_tiers import resolve_provider_tier_config
        tier_cfg = resolve_provider_tier_config(self.settings, "openrouter")
        is_low_token = tier_cfg["is_low_token"]
        self.active_tier = tier_cfg["tier"]
        self.primary_model = tier_cfg["model"]
        self.light_model = tier_cfg["light_model"]
        self.current_model = tier_cfg["model"]
        self._light_fallback_active = bool(is_low_token)
        self._fallback_reason = "low-token-mode" if is_low_token else ""

        self.running = True
        logging.info(
            f"OpenRouter session started with model {self.current_model}.")

    def get_session_history(self) -> list:
        """Exports active chat history into a normalized list of turns."""
        messages = []
        for m in self.history:
            role = m.get("role", "user")
            raw_c = m.get("content", "") or ""
            text_parts = []
            if m.get("reasoning"):
                text_parts.append(m["reasoning"])
            elif m.get("reasoning_content"):
                text_parts.append(m["reasoning_content"])
            if isinstance(raw_c, str):
                if raw_c.strip():
                    text_parts.append(raw_c)
            elif isinstance(raw_c, list):
                for block in raw_c:
                    if isinstance(block, dict):
                        b_type = block.get("type", "")
                        if b_type == "text":
                            t = block.get("text", "")
                            if t:
                                text_parts.append(t)
                        elif b_type in ("image_url", "file", "input_audio"):
                            text_parts.append("[Media attachment from earlier in session]")
            content = "\n".join(text_parts).strip()
            if m.get("tool_calls"):
                for tc in m["tool_calls"]:
                    fn = tc.get("function", {}) if isinstance(tc, dict) else getattr(tc, "function", None)
                    if isinstance(fn, dict):
                        name = fn.get("name", "")
                        args = fn.get("arguments", "")
                    else:
                        name = getattr(fn, "name", "")
                        args = getattr(fn, "arguments", "")
                    content += f"\n[Tool invocation: {name}({args})]"
            if role == "tool":
                messages.append({"role": "user", "content": f"[Tool Result: {content.strip()}]"})
            else:
                messages.append({"role": role, "content": content.strip()})
        return messages

    def set_session_history(self, messages: list):
        """Restores chat history with native tool calls from cached turns."""
        from core.session_cache import restore_openai_session_history
        self.history, self.consumed_tool_call_ids = restore_openai_session_history(
            messages, close_trailing_user=True
        )
        self._reset_media_culling_state()

    def stop_session(self):
        self.running = False
        self.history = []
        self.consumed_tool_call_ids = set()
        self.multimodal_failed = False
        self._pending_tool_input_chars = 0
        self._openrouter_session_id = f"openamity-{uuid.uuid4().hex[:16]}"
        self._clear_turn_effort_override()
        self._reset_media_culling_state()
        logging.info("OpenRouter session stopped.")

    def abort(self):
        self._abort_flag = True
        self.is_processing = False
        self._clear_turn_effort_override()

    def get_substrate_info(self) -> SubstrateSnapshot:
        is_low_token = bool(self.settings.get("core.low-token-mode", False)) if self.settings else False
        from core.cognitive_tiers import resolve_provider_tier_config
        tier_cfg = resolve_provider_tier_config(self.settings, "openrouter")
        configured = tier_cfg["thinking_level"]
        effective_level = self._get_effective_thinking_level(configured)
        primary = getattr(self, "primary_model", None) or tier_cfg["model"]
        light = getattr(self, "light_model", None) or tier_cfg["light_model"]
        active = self.current_model or (light if is_low_token else primary)
        fallback_active = bool(getattr(self, "_light_fallback_active", False) or is_low_token or (active == light and light != primary))
        reason = getattr(self, "_fallback_reason", "")
        if not reason and is_low_token:
            reason = "low-token-mode"
        if is_low_token or getattr(self, "multimodal_failed", False):
            modalities = frozenset({"text"})
        else:
            mods = {"text", "image", "pdf"}
            if self.model_supports_audio_input(active):
                mods.add("audio")
            modalities = frozenset(mods)
        return SubstrateSnapshot(
            provider_id=self.provider_id,
            model_id=str(active or ""),
            light_model_id=str(light or ""),
            thinking_level=effective_level,
            low_token_mode=is_low_token,
            light_fallback_active=fallback_active,
            fallback_reason=reason,
            modalities_supported=modalities,
            context_limit_tokens=self._resolve_context_limit_tokens(),
        )

    def send_prompt(self, prompt: str, image_path: str = None, yolo: bool = False, audio_path: str = None):
        logging.debug("send_prompt called in OpenRouterWorker")
        if not self.running:
            self.error_occurred.emit("Session not started.")
            return

        self._abort_flag = False
        self.is_processing = True
        threading.Thread(target=self._process_thought, args=(
            prompt, image_path, yolo, audio_path), daemon=True).start()

    def _prepare_media_block(self, media_path: str, detail: str = "auto") -> dict:
        if not media_path:
            return None

        # Check if external URL
        if media_path.startswith("http://") or media_path.startswith("https://"):
            ext = os.path.splitext(media_path.split("?")[0])[1].lower()
            if ext == ".pdf":
                return {
                    "type": "file",
                    "file": {
                        "filename": os.path.basename(media_path.split("?")[0]) or "document.pdf",
                        "file_data": media_path
                    }
                }
            return {
                "type": "image_url",
                "image_url": {
                    "url": media_path,
                    "detail": detail
                }
            }

        exp_path = os.path.expanduser(media_path)
        if not os.path.exists(exp_path):
            raise FileNotFoundError(f"Media file not found: {exp_path}")

        file_size = os.path.getsize(exp_path)
        if file_size > 32 * 1024 * 1024:
            raise ValueError(
                f"Media {exp_path} exceeds 32 MiB inline limit.")

        mime_type = detect_mime_type(exp_path)
        ext = os.path.splitext(exp_path)[1].lower()

        # Handle PDF documents via OpenRouter's native file content block
        if mime_type == "application/pdf" or ext == ".pdf":
            with open(exp_path, "rb") as doc_file:
                b64_data = base64.b64encode(doc_file.read()).decode("utf-8")
            return {
                "type": "file",
                "file": {
                    "filename": os.path.basename(exp_path),
                    "file_data": f"data:application/pdf;base64,{b64_data}"
                }
            }

        # Handle Audio files (native multimodal audio input for audio models, LocalSTT transcription for text/vision models)
        if (mime_type and mime_type.startswith("audio/")) or ext in [".wav", ".mp3", ".ogg", ".flac", ".m4a", ".opus", ".aac"]:
            active_model = getattr(self, "current_model", None) or getattr(self, "primary_model", None)
            if not self.model_supports_audio_input(active_model):
                transcription = None
                try:
                    from core.local_stt import LocalSTT
                    transcription = LocalSTT().transcribe(exp_path)
                except Exception as e:
                    logger.debug(f"LocalSTT failed for {exp_path}: {e}")

                if transcription and not transcription.startswith("Failed"):
                    rec = LocalSTT.build_fidelity_record(
                        exp_path, channel="Media_read", reason="model_unsupported_audio"
                    )
                    base_txt = f"[Voice Message Audio: {os.path.basename(exp_path)}]\n[Voice Message Transcription: {transcription}]"
                    return {
                        "type": "text",
                        "text": self._qualify_modality_text(base_txt, rec)
                    }
                else:
                    from core.perception import ModalityFidelityRecord
                    rec = ModalityFidelityRecord(
                        input_type="audio",
                        channel="Media_read",
                        ingestion_mode="stripped_unsupported",
                        engine="none",
                        prosody_preserved=False,
                        filename=os.path.basename(exp_path),
                        reason="model_unsupported_audio",
                    )
                    base_txt = f"[Audio file attached: {os.path.basename(exp_path)}. Note: Model {active_model} does not support multimodal audio input directly. To extract text or messages from this audio file, use the Media_transcribe_audio tool.]"
                    return {
                        "type": "text",
                        "text": self._qualify_modality_text(base_txt, rec)
                    }

            from core.perception import ModalityFidelityRecord
            self.record_modality_fidelity(ModalityFidelityRecord(
                input_type="audio",
                channel="Media_read",
                ingestion_mode="native_multimodal",
                engine=self.provider_id,
                prosody_preserved=True,
                filename=os.path.basename(exp_path),
            ))
            with open(exp_path, "rb") as f:
                b64_data = base64.b64encode(f.read()).decode("utf-8")
            fmt = audio_format_for_mime(mime_type, ext)
            return {
                "type": "input_audio",
                "input_audio": {
                    "data": b64_data,
                    "format": fmt
                }
            }

        # Handle Images
        supported_mimes = {"image/jpeg", "image/png", "image/gif", "image/webp"}
        if (mime_type and mime_type in supported_mimes) or ext in [".jpg", ".jpeg", ".png", ".gif", ".webp"]:
            if mime_type in supported_mimes:
                norm_mime = mime_type
            elif ext in [".jpg", ".jpeg"]:
                norm_mime = "image/jpeg"
            elif ext == ".png":
                norm_mime = "image/png"
            elif ext == ".gif":
                norm_mime = "image/gif"
            elif ext == ".webp":
                norm_mime = "image/webp"
            else:
                norm_mime = "image/jpeg"

            with open(exp_path, "rb") as image_file:
                image_data = base64.b64encode(image_file.read()).decode("utf-8")

            return {
                "type": "image_url",
                "image_url": {
                    "url": f"data:{norm_mime};base64,{image_data}",
                    "detail": detail
                }
            }

        raise ValueError(
            f"Unsupported media format '{mime_type or ext}' for {exp_path}. "
            "Supported formats: images (JPEG, PNG, GIF, WebP), PDF documents, audio files."
        )

    def _prepare_image_block(self, image_path: str, detail: str = "auto") -> dict:
        return self._prepare_media_block(image_path, detail=detail)

    def _cull_old_media(self) -> int:
        """Run unified prompt-cache-aware media culling across active history."""
        res = self._run_media_cull_sweep(
            self.history,
            history_format="openai",
            collapse_text_only=True,
            notify_dict_history=True,
        )
        return int(res.culled_count)

    def _cull_media_from_history(self):
        return self._cull_old_media()

    def send_function_response(self, name: str, response: dict):
        self.send_function_responses([(name, response)])

    def send_function_responses(self, responses: list):
        if not self.running:
            self.error_occurred.emit("Session not started.")
            return

        self._abort_flag = False
        self.is_processing = True

        attached_media = []
        appended_tool_chars = 0
        for name, response in responses:
            clean_resp = dict(response) if isinstance(response, dict) else {"result": str(response)}
            if 'media' in clean_resp:
                media_val = clean_resp.pop('media')
                if isinstance(media_val, list):
                    for m_item in media_val:
                        attached_media.append((name, m_item))
                elif isinstance(media_val, str):
                    attached_media.append((name, media_val))

            tool_call_id = None
            for msg in reversed(self.history):
                if msg.get("role") == "assistant" and "tool_calls" in msg:
                    for tc in msg["tool_calls"]:
                        func = tc.get("function", {})
                        if func.get("name") == name:
                            tid = tc.get("id")
                            if tid not in self.consumed_tool_call_ids:
                                tool_call_id = tid
                                break
                if tool_call_id:
                    break

            if not tool_call_id:
                tool_call_id = f"call_{name}_{uuid.uuid4().hex[:8]}"

            self.consumed_tool_call_ids.add(tool_call_id)

            serialized_resp = json.dumps(clean_resp, default=str)
            appended_tool_chars += len(serialized_resp)
            self.history.append({
                "role": "tool",
                "tool_call_id": tool_call_id,
                "content": serialized_resp
            })

        # If any tool execution produced media attachments, append them in a follow-up user message
        if attached_media:
            is_low_token = self.settings.get("core.low-token-mode", False)
            if is_low_token:
                skip_msg = "[Tool media attachments skipped: Low Token Mode is active]"
                appended_tool_chars += len(skip_msg)
                self.history.append({
                    "role": "user",
                    "content": skip_msg
                })
            elif getattr(self, "multimodal_failed", False):
                skip_mm = f"[Tool media attachments skipped: multimodal input is unsupported or failed on this model: {', '.join(os.path.basename(m_path) for _, m_path in attached_media)}]"
                appended_tool_chars += len(skip_mm)
                self.history.append({
                    "role": "user",
                    "content": skip_mm
                })
            else:
                user_content_blocks = [
                    {"type": "text", "text": "[Attached media from tool execution]:"}
                ]
                for tool_name, m_path in attached_media:
                    try:
                        media_block = self._prepare_media_block(m_path)
                        if media_block:
                            if isinstance(media_block, dict) and media_block.get("type") in ("image_url", "file", "input_audio"):
                                self._register_media_attachment(
                                    media_block,
                                    path=m_path,
                                    source_tool=tool_name,
                                )
                            user_content_blocks.append(media_block)
                    except Exception as e:
                        logging.warning(f"Failed to attach tool media {m_path}: {e}")
                        user_content_blocks.append({
                            "type": "text",
                            "text": f"[Error attaching media {m_path}: {e}]"
                        })
                appended_tool_chars += _measure_message_content_chars(user_content_blocks)
                self.history.append({
                    "role": "user",
                    "content": user_content_blocks
                })

        self._pending_tool_input_chars = appended_tool_chars

        threading.Thread(target=self._process_thought, args=(
            None, None, False, None), daemon=True).start()

    def _reconcile_tool_calls(self):
        """
        Ensures every assistant message with 'tool_calls' is followed by matching
        'tool' messages responding to each 'tool_call_id' before any subsequent
        user or assistant message, or before the end of history.
        Also guarantees valid role alternation by inserting assistant spacers
        if a tool message is followed by a user message, and merging consecutive user messages.
        """
        new_history = []
        i = 0
        n = len(self.history)
        while i < n:
            msg = self.history[i]
            if msg.get("role") == "assistant" and not msg.get("tool_calls") and msg.get("content") is None:
                msg["content"] = "(continued)"
            new_history.append(msg)
            if msg.get("role") == "assistant" and msg.get("tool_calls"):
                expected_ids = [tc.get("id") for tc in msg["tool_calls"] if isinstance(tc, dict) and tc.get("id")]
                answered_ids = set()
                j = i + 1
                while j < n and self.history[j].get("role") == "tool":
                    tool_msg = self.history[j]
                    t_id = tool_msg.get("tool_call_id")
                    if t_id:
                        answered_ids.add(t_id)
                    new_history.append(tool_msg)
                    j += 1

                for tid in expected_ids:
                    if tid not in answered_ids:
                        dummy_resp = {
                            "role": "tool",
                            "tool_call_id": tid,
                            "content": json.dumps({"result": "[Action cancelled or interrupted by system]"})
                        }
                        new_history.append(dummy_resp)
                        self.consumed_tool_call_ids.add(tid)
                        logging.warning(
                            f"OpenRouterWorker synthesized dummy tool response for unfulfilled tool_call_id: {tid}")

                i = j - 1
            i += 1

        def _is_tool_media(msg):
            if not isinstance(msg, dict) or msg.get("role") != "user":
                return False
            c = msg.get("content")
            if isinstance(c, str):
                return c.startswith("[Attached media from tool execution]") or c.startswith("[Tool media attachments skipped")
            if isinstance(c, list) and c:
                first = c[0]
                if isinstance(first, dict) and first.get("type") == "text":
                    t = first.get("text", "")
                    return t.startswith("[Attached media from tool execution]") or t.startswith("[Tool media attachments skipped")
            return False

        # Second pass: ensure role alternation and that unfulfilled or completed tool turns
        # are cleanly closed with an assistant spacer before any new user/pulse turn starts.
        sanitized_history = []
        for m in new_history:
            if sanitized_history:
                prev_msg = sanitized_history[-1]
                prev_role = prev_msg.get("role")
                curr_role = m.get("role")
                is_curr_tool_media = _is_tool_media(m)
                is_prev_tool_media = _is_tool_media(prev_msg)

                if curr_role == "user" and not is_curr_tool_media:
                    # New user or pulse turn arriving after tool execution or tool media
                    if prev_role == "tool" or is_prev_tool_media:
                        sanitized_history.append({"role": "assistant", "content": "(continued)"})
                    elif prev_role == "user":
                        # Consecutive user turns: merge them if plain strings
                        prev_c = prev_msg.get("content", "")
                        curr_c = m.get("content", "")
                        if isinstance(prev_c, str) and isinstance(curr_c, str):
                            prev_msg["content"] = f"{prev_c}\n\n{curr_c}"
                            continue
                        else:
                            sanitized_history.append({"role": "assistant", "content": "(continued)"})
            sanitized_history.append(m)

        self.history = sanitized_history

    def _process_thought(self, prompt=None, image_path=None, yolo=False, audio_path=None):
        from core.logger_config import agent_id_var
        if hasattr(self, 'agent_id'):
            agent_id_var.set(self.agent_id)

        try:
            self._process_thought_inner(prompt, image_path, yolo, audio_path)
        except Exception as e:
            logging.error(f"OpenRouterWorker unhandled error in _process_thought: {e}", exc_info=True)
            self.error_occurred.emit(f"OpenRouter API Error: {e}")
        finally:
            self.is_processing = False
            self._clear_turn_effort_override()

    def _process_thought_inner(self, prompt=None, image_path=None, yolo=False, audio_path=None):

        self.last_finish_reason = None
        self.last_native_finish_reason = None
        self.last_refusal_text = ""
        self.last_stream_error = None
        self.last_turn_refused = False
        history_snapshot_len = len(self.history)
        is_low_token = self.settings.get("core.low-token-mode", False)

        if prompt is not None:
            turn_num = self._advance_user_turn()
            content_blocks = []
            if isinstance(prompt, list):
                content_blocks.extend(prompt)
            elif isinstance(prompt, dict):
                content_blocks.append(prompt)
            else:
                content_blocks.append({"type": "text", "text": str(prompt)})

            if image_path:
                if is_low_token:
                    content_blocks.append(
                        {"type": "text", "text": "[Image attachment skipped: Low Token Mode is active]"})
                elif getattr(self, "multimodal_failed", False):
                    content_blocks.append(
                        {"type": "text", "text": f"[Image attachment skipped: multimodal input is unsupported or failed on this model: {os.path.basename(image_path)}]"})
                else:
                    try:
                        img_block = self._prepare_media_block(image_path)
                        if img_block:
                            if isinstance(img_block, dict) and img_block.get("type") in ("image_url", "file", "input_audio"):
                                self._register_media_attachment(
                                    img_block,
                                    path=image_path,
                                    source_tool="user",
                                    user_turn=turn_num,
                                )
                            content_blocks.append(img_block)
                    except Exception as e:
                        self.error_occurred.emit(f"Image load error: {e}")
                        self.is_processing = False
                        return

            if audio_path:
                from core.perception import ModalityFidelityRecord
                if is_low_token:
                    rec = ModalityFidelityRecord(
                        input_type="audio",
                        channel="LOCAL_GUI",
                        ingestion_mode="stripped_unsupported",
                        engine="none",
                        prosody_preserved=False,
                        filename=os.path.basename(audio_path),
                        reason="low_token_mode",
                    )
                    content_blocks.append(
                        {"type": "text", "text": self._qualify_modality_text("[Audio attachment skipped: Low Token Mode is active]", rec)})
                elif getattr(self, "multimodal_failed", False) or not self.model_supports_audio_input(getattr(self, "current_model", None) or getattr(self, "primary_model", None)):
                    text_placeholder = f"[Audio attachment skipped: multimodal audio input is unsupported or failed on this model: {os.path.basename(audio_path)}]"
                    used_stt = False
                    try:
                        from core.local_stt import LocalSTT
                        stt_text = LocalSTT().transcribe(audio_path)
                        if stt_text and not stt_text.startswith("Failed"):
                            text_placeholder += f"\n[Voice Message Transcription: {stt_text}]"
                            used_stt = True
                            rec = LocalSTT.build_fidelity_record(
                                audio_path, channel="LOCAL_GUI", reason="model_unsupported_audio"
                            )
                            text_placeholder = self._qualify_modality_text(text_placeholder, rec)
                    except Exception:
                        pass
                    if not used_stt:
                        rec = ModalityFidelityRecord(
                            input_type="audio",
                            channel="LOCAL_GUI",
                            ingestion_mode="stripped_unsupported",
                            engine="none",
                            prosody_preserved=False,
                            filename=os.path.basename(audio_path),
                            reason="model_unsupported_audio",
                        )
                        text_placeholder = self._qualify_modality_text(text_placeholder, rec)
                    content_blocks.append({
                        "type": "text",
                        "text": text_placeholder
                    })
                else:
                    try:
                        ext = os.path.splitext(audio_path)[1].lower()
                        fmt = audio_format_for_mime(detect_mime_type(audio_path), ext)
                        with open(audio_path, "rb") as f:
                            b64_audio = base64.b64encode(f.read()).decode("utf-8")
                        self.record_modality_fidelity(ModalityFidelityRecord(
                            input_type="audio",
                            channel="LOCAL_GUI",
                            ingestion_mode="native_multimodal",
                            engine=self.provider_id,
                            prosody_preserved=True,
                            filename=os.path.basename(audio_path),
                        ))
                        audio_block = {
                            "type": "input_audio",
                            "input_audio": {
                                "data": b64_audio,
                                "format": fmt
                            }
                        }
                        self._register_media_attachment(
                            audio_block,
                            path=audio_path,
                            media_kind="audio",
                            source_tool="user",
                            user_turn=turn_num,
                        )
                        content_blocks.append(audio_block)
                    except Exception as e:
                        logging.warning(f"Audio load error for OpenRouter: {e}, attempting LocalSTT...")
                        try:
                            from core.local_stt import LocalSTT
                            stt_text = LocalSTT().transcribe(audio_path)
                            if stt_text and not stt_text.startswith("Failed"):
                                rec = LocalSTT.build_fidelity_record(
                                    audio_path, channel="LOCAL_GUI", reason="audio_load_fallback"
                                )
                                content_blocks.append({
                                    "type": "text",
                                    "text": self._qualify_modality_text(f"[Voice Message Transcription: {stt_text}]", rec)
                                })
                            else:
                                rec = ModalityFidelityRecord(
                                    input_type="audio",
                                    channel="LOCAL_GUI",
                                    ingestion_mode="stripped_unsupported",
                                    engine="none",
                                    prosody_preserved=False,
                                    filename=os.path.basename(audio_path),
                                    reason="audio_load_failed",
                                )
                                content_blocks.append({
                                    "type": "text",
                                    "text": self._qualify_modality_text(f"[Audio attachment skipped: {e}]", rec)
                                })
                        except Exception:
                            rec = ModalityFidelityRecord(
                                input_type="audio",
                                channel="LOCAL_GUI",
                                ingestion_mode="stripped_unsupported",
                                engine="none",
                                prosody_preserved=False,
                                filename=os.path.basename(audio_path),
                                reason="audio_load_failed",
                            )
                            content_blocks.append({
                                "type": "text",
                                "text": self._qualify_modality_text(f"[Audio attachment skipped: {e}]", rec)
                            })

            if all(isinstance(p, dict) and p.get("type") == "text" for p in content_blocks):
                user_msg = {"role": "user", "content": "\n".join(p["text"] for p in content_blocks if p.get("text"))}
            else:
                user_msg = {"role": "user", "content": content_blocks}
            self.history.append(user_msg)

        self._reconcile_tool_calls()
        self._cull_media_from_history()

        if prompt is not None and 'content_blocks' in locals() and content_blocks:
            est_input_chars = sum(len(str(p)) for p in content_blocks)
            self._pending_tool_input_chars = 0
        else:
            pending_chars = safe_nonneg_int(getattr(self, "_pending_tool_input_chars", 0))
            self._pending_tool_input_chars = 0
            est_input_chars = pending_chars if pending_chars > 0 else _measure_trailing_tool_input_chars(self.history)

        active_model = self.current_model
        multimodal_retried = False

        while True:
            try:
                norm_model = _normalize_model_name(active_model)
                logging.debug(
                    f"Calling OpenRouter with message length {len(self.history)} using model {norm_model} (configured: {active_model})...")

                if not getattr(self, "_openrouter_session_id", None):
                    self._openrouter_session_id = f"openamity-{uuid.uuid4().hex[:16]}"

                is_anthropic = _is_anthropic_model(norm_model)
                is_gemini = _is_gemini_model(norm_model)
                is_prefix_cached = _is_qwen_explicit_cache_model(norm_model) or _is_deepseek_explicit_cache_model(norm_model)
                is_openai = _is_openai_model(norm_model)
                is_openai_gpt56 = _is_openai_gpt56_or_newer(norm_model)

                if is_anthropic:
                    static_prefix, dynamic_block = split_system_prompt_for_caching(self.sys_instruct or "")
                    system_blocks = []
                    if static_prefix:
                        system_blocks.append({
                            "type": "text",
                            "text": static_prefix,
                            "cache_control": {"type": "ephemeral", "ttl": "1h"},
                        })
                    if dynamic_block:
                        system_blocks.append({
                            "type": "text",
                            "text": dynamic_block,
                        })
                    system_messages = [
                        {"role": "system", "content": system_blocks}
                        if system_blocks
                        else {"role": "system", "content": ""}
                    ]
                elif is_gemini:
                    # Gemini via OpenRouter: keep cached static system prompt isolated in the first
                    # system message and place dynamic memory in a separate subsequent message so
                    # Gemini's immutable systemInstruction cache remains valid.
                    static_prefix, dynamic_block = split_system_prompt_for_caching(self.sys_instruct or "")
                    system_messages = []
                    if static_prefix:
                        system_messages.append({
                            "role": "system",
                            "content": [{
                                "type": "text",
                                "text": static_prefix,
                                "cache_control": {"type": "ephemeral"},
                            }],
                        })
                    if dynamic_block:
                        system_messages.append({
                            "role": "system",
                            "content": dynamic_block,
                        })
                    if not system_messages:
                        system_messages = [{"role": "system", "content": ""}]
                elif is_prefix_cached:
                    static_prefix, dynamic_block = split_system_prompt_for_caching(self.sys_instruct or "")
                    system_blocks = []
                    if static_prefix:
                        system_blocks.append({
                            "type": "text",
                            "text": static_prefix,
                            "cache_control": {"type": "ephemeral"},
                        })
                    if dynamic_block:
                        system_blocks.append({
                            "type": "text",
                            "text": dynamic_block,
                        })
                    system_messages = [
                        {"role": "system", "content": system_blocks}
                        if system_blocks
                        else {"role": "system", "content": ""}
                    ]
                else:
                    system_messages = [{"role": "system", "content": self.sys_instruct or ""}]

                messages = system_messages + list(self.history)

                effort_override_active = self.get_turn_effort_override() is not None
                from core.cognitive_tiers import resolve_provider_tier_config
                configured_level = resolve_provider_tier_config(self.settings, "openrouter")["thinking_level"]
                valid_levels = ("low", "medium", "high", "max", "off", "none", "disabled")
                if configured_level not in valid_levels:
                    configured_level = "low"
                thinking_level = self._get_effective_thinking_level(configured_level)
                if thinking_level not in valid_levels:
                    thinking_level = "low"

                reasoning_effort = "none" if thinking_level in ("off", "none", "disabled") else thinking_level
                extra_body = {
                    "reasoning": {
                        "effort": reasoning_effort
                    },
                    "session_id": self._openrouter_session_id,
                }
                if is_anthropic:
                    extra_body["cache_control"] = {"type": "ephemeral"}
                if is_openai:
                    extra_body["prompt_cache_key"] = self._openrouter_session_id
                    if is_openai_gpt56:
                        extra_body["prompt_cache_options"] = {"mode": "implicit", "ttl": "30m"}

                kwargs = {
                    "model": norm_model,
                    "messages": messages,
                    "stream": True,
                    "stream_options": {"include_usage": True},
                    "extra_body": extra_body,
                }
                if self.openai_tools:
                    if is_anthropic:
                        tools_payload = list(self.openai_tools)
                        last_tool = dict(tools_payload[-1])
                        last_tool["cache_control"] = {"type": "ephemeral", "ttl": "1h"}
                        tools_payload[-1] = last_tool
                        kwargs["tools"] = tools_payload
                    else:
                        kwargs["tools"] = self.openai_tools

                full_text = ""
                full_reasoning = ""
                reasoning_details_acc = []
                tool_calls_data = {}
                finish_reason = None
                native_finish_reason = None
                refusal_text = ""
                stream_error = None
                prompt_tokens = 0
                output_tokens = 0
                reasoning_tokens = 0
                total_usage_tokens = 0
                cached_read_tokens = 0
                cache_write_tokens = 0

                stream = self.client.chat.completions.create(**kwargs)
                try:
                    for chunk in stream:
                        if getattr(self, '_abort_flag', False):
                            self.is_processing = False
                            return

                        u = chunk.get('usage') if isinstance(chunk, dict) else getattr(chunk, 'usage', None)
                        if u:
                            pt = _safe_nonneg_int(u.get('prompt_tokens') if isinstance(u, dict) else getattr(u, 'prompt_tokens', None))
                            ct = _safe_nonneg_int(u.get('completion_tokens') if isinstance(u, dict) else getattr(u, 'completion_tokens', None))
                            tt = _safe_nonneg_int(u.get('total_tokens') if isinstance(u, dict) else getattr(u, 'total_tokens', None))
                            if pt > 0:
                                prompt_tokens = pt
                            if ct > 0:
                                output_tokens = ct
                            if tt > 0:
                                total_usage_tokens = tt
                            ptd = u.get('prompt_tokens_details') if isinstance(u, dict) else getattr(u, 'prompt_tokens_details', None)
                            if ptd is not None:
                                if isinstance(ptd, dict):
                                    cr = _safe_nonneg_int(ptd.get('cached_tokens'))
                                    cw = _safe_nonneg_int(ptd.get('cache_write_tokens'))
                                else:
                                    cr = _safe_nonneg_int(getattr(ptd, 'cached_tokens', None))
                                    cw = _safe_nonneg_int(getattr(ptd, 'cache_write_tokens', None))
                                if cr > 0:
                                    cached_read_tokens = cr
                                if cw > 0:
                                    cache_write_tokens = cw
                            direct_r = _safe_nonneg_int(u.get('reasoning_tokens') if isinstance(u, dict) else getattr(u, 'reasoning_tokens', None))
                            ctd = u.get('completion_tokens_details') if isinstance(u, dict) else getattr(u, 'completion_tokens_details', None)
                            if isinstance(ctd, dict):
                                nested_r = _safe_nonneg_int(ctd.get('reasoning_tokens'))
                            elif ctd is not None:
                                nested_r = _safe_nonneg_int(getattr(ctd, 'reasoning_tokens', None))
                            else:
                                nested_r = 0
                            rt = direct_r if direct_r > 0 else nested_r
                            if rt > 0:
                                reasoning_tokens = rt

                        # Inspect chunk-level mid-stream errors even if choices is empty
                        chunk_err = _extract_stream_error(chunk)
                        if chunk_err and stream_error is None:
                            stream_error = chunk_err

                        choices = chunk.get('choices') if isinstance(chunk, dict) else getattr(chunk, 'choices', None)
                        if not choices:
                            continue

                        choice = choices[0]
                        choice_err = _extract_stream_error(choice)
                        if choice_err and stream_error is None:
                            stream_error = choice_err

                        fr = _extract_str_field(choice, 'finish_reason')
                        if fr:
                            finish_reason = fr
                        nfr = _extract_str_field(choice, 'native_finish_reason')
                        if nfr:
                            native_finish_reason = nfr

                        delta = choice.get('delta') if isinstance(choice, dict) else getattr(choice, 'delta', None)
                        final_msg = choice.get('message') if isinstance(choice, dict) else getattr(choice, 'message', None)

                        d_ref = _extract_str_field(delta, 'refusal')
                        if d_ref:
                            refusal_text += d_ref
                        m_ref = _extract_str_field(final_msg, 'refusal')
                        if m_ref and not refusal_text:
                            refusal_text = m_ref

                        if delta is None:
                            if final_msg is not None and not reasoning_details_acc:
                                final_rd = final_msg.get('reasoning_details') if isinstance(final_msg, dict) else getattr(final_msg, 'reasoning_details', None)
                                if isinstance(final_rd, list) and final_rd:
                                    _merge_reasoning_details(reasoning_details_acc, final_rd)
                            continue

                        # Extract reasoning tokens from OpenRouter normalized responses
                        r = delta.get('reasoning') if isinstance(delta, dict) else getattr(delta, 'reasoning', None)
                        rc = delta.get('reasoning_content') if isinstance(delta, dict) else getattr(delta, 'reasoning_content', None)
                        rd = delta.get('reasoning_details') if isinstance(delta, dict) else getattr(delta, 'reasoning_details', None)

                        if isinstance(rd, list) and rd:
                            _merge_reasoning_details(reasoning_details_acc, rd)
                        else:
                            final_rd = (
                                final_msg.get('reasoning_details')
                                if isinstance(final_msg, dict)
                                else getattr(final_msg, 'reasoning_details', None)
                            ) if final_msg is not None else None
                            if isinstance(final_rd, list) and final_rd and not reasoning_details_acc:
                                _merge_reasoning_details(reasoning_details_acc, final_rd)

                        if isinstance(r, str) and r:
                            full_reasoning += r
                        elif isinstance(rc, str) and rc:
                            full_reasoning += rc
                        elif isinstance(rd, list) and rd:
                            full_reasoning += _extract_reasoning_details_text(rd)

                        c = delta.get('content') if isinstance(delta, dict) else getattr(delta, 'content', None)
                        if isinstance(c, str) and c:
                            full_text += c

                        delta_tool_calls = delta.get('tool_calls') if isinstance(delta, dict) else getattr(delta, 'tool_calls', None)
                        if delta_tool_calls:
                            for tc in delta_tool_calls:
                                idx = tc.index if tc.index is not None else 0
                                if idx not in tool_calls_data:
                                    tool_calls_data[idx] = {
                                        "id": tc.id or "",
                                        "name": (tc.function.name if tc.function and tc.function.name else ""),
                                        "arguments": (tc.function.arguments if tc.function and tc.function.arguments else "")
                                    }
                                else:
                                    if tc.id:
                                        tool_calls_data[idx]["id"] += tc.id
                                    if tc.function:
                                        if tc.function.name:
                                            tool_calls_data[idx]["name"] += tc.function.name
                                        if tc.function.arguments:
                                            tool_calls_data[idx]["arguments"] += tc.function.arguments
                except Exception as stream_exc:
                    if _is_terminal_filter_or_error(finish_reason, native_finish_reason, refusal_text, stream_error):
                        logging.warning(
                            "OpenRouter stream closed after settled terminal filter/refusal/error "
                            "(model=%s, finish_reason=%s, native_finish_reason=%s): %s",
                            norm_model,
                            finish_reason or "none",
                            native_finish_reason or "none",
                            stream_exc,
                        )
                    else:
                        raise

                if cached_read_tokens > 0 or cache_write_tokens > 0:
                    logging.debug(
                        f"OpenRouter prompt cache [{norm_model}]: read={cached_read_tokens} write={cache_write_tokens} tokens"
                    )

                final_tool_calls = []
                function_calls = []

                for idx in sorted(tool_calls_data.keys()):
                    tc_item = tool_calls_data[idx]
                    call_id = tc_item["id"] or f"call_{tc_item['name']}_{uuid.uuid4().hex[:8]}"
                    from core.base_cognitive_worker import parse_tool_call_arguments
                    raw_args = tc_item["arguments"]
                    parsed_args, parse_error = parse_tool_call_arguments(tc_item["name"], raw_args)

                    final_tool_calls.append({
                        "id": call_id,
                        "type": "function",
                        "function": {
                            "name": tc_item["name"],
                            "arguments": "{}" if parse_error else (raw_args or "{}")
                        }
                    })
                    function_calls.append(FunctionCallObject(tc_item["name"], parsed_args, parse_error=parse_error))

                has_valid_tool_calls = any(
                    bool(fc.name) and not getattr(fc, "parse_error", None)
                    for fc in function_calls
                )
                refusal_clean = refusal_text.strip()

                if not has_valid_tool_calls and _is_terminal_filter_or_error(
                    finish_reason, native_finish_reason, refusal_clean, stream_error
                ):
                    err_summary = _format_stream_error(stream_error)
                    logging.warning(
                        "OpenRouter stream ended with provider filter/refusal/error: "
                        "model=%s finish_reason=%s native_finish_reason=%s "
                        "has_refusal_text=%s refusal_chars=%d output_tokens=%d reasoning_tokens=%d error=%s",
                        norm_model,
                        finish_reason or "none",
                        native_finish_reason or "none",
                        bool(refusal_clean),
                        len(refusal_clean),
                        output_tokens,
                        reasoning_tokens,
                        err_summary or "none",
                    )

                    fr_norm = (finish_reason or "").strip().lower()
                    nfr_norm = (native_finish_reason or "").strip().lower()
                    is_refusal_or_filter = (
                        fr_norm == "content_filter"
                        or nfr_norm in ("refusal", "content_filter")
                        or bool(refusal_clean)
                    )
                    reason_bits = []
                    if finish_reason:
                        reason_bits.append(f"finish_reason={finish_reason}")
                    if native_finish_reason and native_finish_reason != finish_reason:
                        reason_bits.append(f"native_finish_reason={native_finish_reason}")
                    reason_clause = f" ({', '.join(reason_bits)})" if reason_bits else ""

                    if is_refusal_or_filter:
                        detail_parts = []
                        if refusal_clean:
                            detail_parts.append(f"Refusal: {refusal_clean}")
                        if err_summary:
                            detail_parts.append(f"Error: {err_summary}")
                        detail_suffix = f" {' '.join(detail_parts)}" if detail_parts else ""
                        err_msg = (
                            f"OpenRouter response filtered/refused by upstream provider for model "
                            f"'{norm_model}'{reason_clause}.{detail_suffix}"
                        )
                    else:
                        detail_suffix = f" {err_summary}" if err_summary else ""
                        err_msg = (
                            f"OpenRouter mid-stream error from upstream provider for model "
                            f"'{norm_model}'{reason_clause}.{detail_suffix}"
                        )

                    self.last_finish_reason = finish_reason
                    self.last_native_finish_reason = native_finish_reason
                    self.last_refusal_text = refusal_clean
                    self.last_stream_error = stream_error
                    self.last_turn_refused = True
                    self.last_assistant_text = ""
                    self.last_reasoning_text = full_reasoning
                    self.history = self.history[:history_snapshot_len]
                    self.is_processing = False
                    self.error_occurred.emit(err_msg)
                    return

                # Build assistant message
                assistant_msg = {"role": "assistant"}
                if final_tool_calls:
                    assistant_msg["tool_calls"] = final_tool_calls
                    assistant_msg["content"] = full_text if full_text else None
                else:
                    from core.session_cache import sanitize_fake_tool_assistant_text
                    assistant_msg["content"] = sanitize_fake_tool_assistant_text(full_text or "")

                if full_reasoning:
                    assistant_msg["reasoning"] = full_reasoning
                if reasoning_details_acc:
                    assistant_msg["reasoning_details"] = reasoning_details_acc

                self.history.append(assistant_msg)
                self.current_model = active_model
                self._mark_api_call_completed()

                # Dual-channel token tracking: real API/cache billing + marginal fatigue delta
                turn_input_est = int(est_input_chars / 4)
                has_real_usage = (
                    prompt_tokens > 0
                    or output_tokens > 0
                    or reasoning_tokens > 0
                    or total_usage_tokens > 0
                    or cached_read_tokens > 0
                    or cache_write_tokens > 0
                )
                if has_real_usage:
                    eff_prompt_tokens = max(prompt_tokens, cached_read_tokens + cache_write_tokens) if (cached_read_tokens > 0 or cache_write_tokens > 0) else prompt_tokens
                    uncached_in = max(0, eff_prompt_tokens - cached_read_tokens - cache_write_tokens)
                    out_for_total = output_tokens if output_tokens > 0 else reasoning_tokens
                    total_api = total_usage_tokens or (eff_prompt_tokens + out_for_total)
                    if eff_prompt_tokens > 0 or output_tokens > 0 or reasoning_tokens > 0 or cached_read_tokens > 0 or cache_write_tokens > 0:
                        read_mult, write_mult = get_cache_billing_multipliers(
                            self.provider_id,
                            str(active_model or ""),
                            static_ttl=("1h" if is_anthropic else "5m"),
                        )
                        effective_billed = compute_effective_billed_tokens(
                            uncached_input_tokens=uncached_in,
                            cached_read_tokens=cached_read_tokens,
                            cache_write_tokens=cache_write_tokens,
                            output_tokens=output_tokens,
                            additive_thoughts_tokens=(0 if output_tokens > 0 else reasoning_tokens),
                            cache_read_multiplier=read_mult,
                            cache_write_multiplier=write_mult,
                        )
                    else:
                        effective_billed = total_usage_tokens
                    if output_tokens > 0:
                        fatigue_delta = output_tokens + turn_input_est
                    elif reasoning_tokens > 0:
                        fatigue_delta = reasoning_tokens + turn_input_est
                    elif total_usage_tokens > 0:
                        fatigue_delta = total_usage_tokens
                    else:
                        fatigue_delta = turn_input_est + int((len(full_reasoning) + len(full_text)) / 4)
                    estimated = False
                else:
                    thought_len = len(full_reasoning) + len(full_text)
                    fatigue_delta = int((est_input_chars + thought_len) / 4)
                    eff_prompt_tokens = turn_input_est
                    uncached_in = turn_input_est
                    cached_read_tokens = 0
                    cache_write_tokens = 0
                    output_tokens = int(thought_len / 4)
                    reasoning_tokens = 0
                    total_api = fatigue_delta
                    effective_billed = fatigue_delta
                    estimated = True

                turn_usage = TurnUsage(
                    provider_id=self.provider_id,
                    model_id=str(norm_model or active_model or ""),
                    prompt_tokens=eff_prompt_tokens,
                    uncached_input_tokens=uncached_in,
                    cached_read_tokens=cached_read_tokens,
                    cache_write_tokens=cache_write_tokens,
                    output_tokens=output_tokens,
                    thoughts_tokens=reasoning_tokens,
                    total_api_tokens=total_api,
                    effective_billed_tokens=effective_billed,
                    fatigue_delta_tokens=fatigue_delta,
                    estimated=estimated,
                )
                self._emit_turn_usage(turn_usage, effort_override_active=effort_override_active)

                # Determine combined thought output for the agent's monologue
                emitted_thought = full_text
                if full_reasoning and full_text:
                    emitted_thought = f"{full_reasoning}\n\n{full_text}"
                elif full_reasoning and not full_text:
                    emitted_thought = full_reasoning

                # Expose clean assistant text and reasoning separately for headless callers
                # while keeping emitted_thought intact for the GUI thought panel.
                self.last_assistant_text = full_text
                self.last_reasoning_text = full_reasoning
                self.last_finish_reason = finish_reason
                self.last_native_finish_reason = native_finish_reason
                self.last_refusal_text = refusal_clean
                self.last_stream_error = stream_error
                self.last_turn_refused = False

                logging.debug(
                    f"About to emit thought_received. Text length: {len(emitted_thought)}, Tools: {len(function_calls)}")
                self.thought_received.emit(emitted_thought, function_calls)
                self.is_processing = False
                return

            except Exception as e:
                err_str = str(e)

                # 1. If Multimodal input fails on standard model: strip input and retry with standard model
                if not multimodal_retried and active_model != self.light_model and _has_multimodal_content(self.history) and not _is_quota_error(e):
                    logging.warning(
                        f"OpenRouter model {active_model} failed with multimodal input: {err_str}. "
                        f"Stripping multimodal input and retrying on standard model {active_model}..."
                    )
                    self.multimodal_failed = True
                    if any(term in err_str.lower() for term in ("input audio", "input_audio", "support audio", "modality")):
                        self.record_unsupported_audio_model(active_model)
                    _strip_multimodal_from_history(self.history)
                    multimodal_retried = True
                    continue

                # 2. Only fall back to light model if standard AI model has reached its quota
                if active_model != self.light_model and _is_quota_error(e):
                    logging.warning(
                        f"OpenRouter model {active_model} reached quota: {err_str}. "
                        f"Falling back to light model {self.light_model}..."
                    )
                    self.multimodal_failed = True
                    self.current_model = self.light_model
                    self._emit_runtime_substrate_fallback("http_429_quota")
                    _strip_multimodal_from_history(self.history)
                    active_model = self.light_model
                    continue

                # 3. Non-quota error or light model failure: do not fall back to light model
                logging.error(f"OpenRouter API Error: {err_str}", exc_info=True)
                self.history = self.history[:history_snapshot_len]
                self.is_processing = False
                self.error_occurred.emit(f"OpenRouter API Error: {err_str}")
                return

    def run_ephemeral_deliberation(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        model_override: str = None,
        max_tokens: int = 1200,
        timeout_s: float = 30.0,
        cancel_event: threading.Event = None,
    ) -> dict:
        """Pure-text single-shot deliberation (`tools=[]`) with zero state/history mutation."""
        t0 = time.monotonic()
        raw_model = str(
            model_override
            or getattr(self, "current_model", None)
            or getattr(self, "primary_model", None)
            or (self.settings.get("core.openrouter.model", "MiMo-V2.6-Pro") if self.settings else "MiMo-V2.6-Pro")
        ).strip()
        norm_model = _normalize_model_name(raw_model) if raw_model else ""
        is_low_token = bool(self.settings.get("core.low-token-mode", False)) if self.settings else False
        light_model = str(getattr(self, "light_model", "") or "")
        snap_dict = SubstrateSnapshot(
            provider_id=self.provider_id,
            model_id=norm_model or raw_model,
            light_model_id=light_model,
            thinking_level="low",
            low_token_mode=is_low_token,
            light_fallback_active=False,
            fallback_reason="",
            modalities_supported=frozenset({"text"}),
            context_limit_tokens=self._resolve_context_limit_tokens(),
        ).to_dict()

        def _make_result(
            text: str = "",
            prompt_tokens: int = 0,
            completion_tokens: int = 0,
            reasoning_tokens: int = 0,
            total_tokens: int = 0,
            error: str = "",
        ) -> dict:
            elapsed = max(0, int((time.monotonic() - t0) * 1000))
            return {
                "text": text,
                "tokens": int(total_tokens),
                "prompt_tokens": int(prompt_tokens),
                "completion_tokens": int(completion_tokens),
                "reasoning_tokens": int(reasoning_tokens),
                "provider": self.provider_id,
                "model": norm_model or raw_model,
                "substrate_snapshot": snap_dict,
                "elapsed_ms": elapsed,
                "error": error,
            }

        if cancel_event is not None and cancel_event.is_set():
            return _make_result(error="aborted")

        if not getattr(self, "available", False) or self.client is None:
            return _make_result(error=str(getattr(self, "last_error", "") or "OpenRouterWorker is not available."))

        try:
            eff_max_tokens = max(64, int(max_tokens or 1200))
            eff_timeout = max(0.1, float(timeout_s or 30.0))
            reasoning_effort = "none" if eff_max_tokens <= 256 else "low"
            ephemeral_extra_body = {"reasoning": {"effort": reasoning_effort}}
            if _is_openai_gpt56_or_newer(norm_model):
                ephemeral_extra_body["prompt_cache_options"] = {"mode": "explicit"}
            req_kwargs = {
                "model": norm_model,
                "messages": [
                    {"role": "system", "content": str(system_prompt or "")},
                    {"role": "user", "content": str(user_prompt or "")},
                ],
                "max_tokens": max(1600, eff_max_tokens),
                "timeout": eff_timeout,
                "extra_body": ephemeral_extra_body,
            }
            try:
                response = self.client.chat.completions.create(**req_kwargs)
            except TypeError:
                req_kwargs.pop("extra_body", None)
                response = self.client.chat.completions.create(**req_kwargs)
            except Exception as first_exc:
                err_low = str(first_exc).lower()
                if any(tok in err_low for tok in ("reasoning", "extra_body", "prompt_cache_options")):
                    req_kwargs.pop("extra_body", None)
                    response = self.client.chat.completions.create(**req_kwargs)
                else:
                    raise

            text = ""
            choices = getattr(response, "choices", None) or []
            if choices:
                msg = getattr(choices[0], "message", None)
                if msg is not None:
                    content = getattr(msg, "content", None)
                    if isinstance(content, str) and content.strip():
                        text = content.strip()
                    else:
                        for r_attr in ("reasoning", "reasoning_content"):
                            rv = getattr(msg, r_attr, None)
                            if isinstance(rv, str) and rv.strip():
                                text = rv.strip()
                                break

            prompt_tokens = 0
            completion_tokens = 0
            reasoning_tokens = 0
            reported_total = 0
            usage = getattr(response, "usage", None)
            if usage is not None:
                if isinstance(usage, dict):
                    prompt_tokens = _safe_nonneg_int(usage.get("prompt_tokens"))
                    completion_tokens = _safe_nonneg_int(usage.get("completion_tokens"))
                    reported_total = _safe_nonneg_int(usage.get("total_tokens"))
                    direct_r = _safe_nonneg_int(usage.get("reasoning_tokens"))
                    ctd = usage.get("completion_tokens_details")
                    nested_r = _safe_nonneg_int(ctd.get("reasoning_tokens")) if isinstance(ctd, dict) else 0
                    reasoning_tokens = direct_r if direct_r > 0 else nested_r
                else:
                    prompt_tokens = _safe_nonneg_int(getattr(usage, "prompt_tokens", 0))
                    completion_tokens = _safe_nonneg_int(getattr(usage, "completion_tokens", 0))
                    reported_total = _safe_nonneg_int(getattr(usage, "total_tokens", 0))
                    direct_r = _safe_nonneg_int(getattr(usage, "reasoning_tokens", 0))
                    ctd = getattr(usage, "completion_tokens_details", None)
                    if isinstance(ctd, dict):
                        nested_r = _safe_nonneg_int(ctd.get("reasoning_tokens"))
                    elif ctd is not None:
                        nested_r = _safe_nonneg_int(getattr(ctd, "reasoning_tokens", 0))
                    else:
                        nested_r = 0
                    reasoning_tokens = direct_r if direct_r > 0 else nested_r

            # OpenRouter normalizes reasoning into completion_tokens; only add reasoning if completion_tokens == 0
            out_tok = completion_tokens if completion_tokens > 0 else reasoning_tokens
            summed = prompt_tokens + out_tok
            if summed > 0:
                total_tokens = summed
            elif reported_total > 0:
                total_tokens = reported_total
            else:
                total_tokens = max(1, (len(str(system_prompt or "")) + len(str(user_prompt or "")) + len(text)) // 4)

            if cancel_event is not None and cancel_event.is_set():
                return _make_result(
                    text=text,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    reasoning_tokens=reasoning_tokens,
                    total_tokens=total_tokens,
                    error="aborted",
                )

            return _make_result(
                text=text,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                reasoning_tokens=reasoning_tokens,
                total_tokens=total_tokens,
                error="",
            )
        except Exception as exc:
            return _make_result(error=f"{type(exc).__name__}: {exc}")

    def reformulate_query(self, user_prompt: str, history: list) -> str:
        if not self.api_key or not history or not self.client:
            return user_prompt

        system_instruction = "You are a query reformulator. Your job is to rewrite the user's latest prompt to be standalone and context-independent by resolving any pronouns or ambiguous references using the provided conversation history. Output ONLY the rewritten query, nothing else. If the query is already standalone, output it exactly as is."

        prompt = "Conversation History:\n"
        for sender, text in history[-5:]:
            prompt += f"{sender}: {text}\n"
        prompt += f"\nUser's Latest Prompt: {user_prompt}\n\nRewritten Query:"

        try:
            light_model = self.settings.get("core.openrouter.light-model", "")
            if not light_model:
                legacy_l = self.settings.get("core.openrouter.light-models", ["gpt-6-luna"])
                light_model = legacy_l[0] if isinstance(legacy_l, list) and legacy_l else "gpt-6-luna"

            norm_light = _normalize_model_name(light_model)
            reform_extra_body = {"reasoning": {"effort": "none"}}
            if _is_openai_gpt56_or_newer(norm_light):
                reform_extra_body["prompt_cache_options"] = {"mode": "explicit"}
            req_kwargs = {
                "model": norm_light,
                "messages": [
                    {"role": "system", "content": system_instruction},
                    {"role": "user", "content": prompt}
                ],
                "max_tokens": 100,
                "extra_body": reform_extra_body,
            }
            try:
                response = self.client.chat.completions.create(**req_kwargs)
            except TypeError:
                req_kwargs.pop("extra_body", None)
                response = self.client.chat.completions.create(**req_kwargs)
            except Exception as first_exc:
                err_low = str(first_exc).lower()
                if any(tok in err_low for tok in ("reasoning", "extra_body", "prompt_cache_options")):
                    req_kwargs.pop("extra_body", None)
                    response = self.client.chat.completions.create(**req_kwargs)
                else:
                    raise
            if response.choices and response.choices[0].message and response.choices[0].message.content:
                return response.choices[0].message.content.strip()
            return user_prompt
        except Exception as e:
            logging.warning(f"OpenRouter Reformulator API Error: {e}")
            return user_prompt

    @classmethod
    def fetch_available_models(cls, api_key: str = None) -> list:
        """
        Queries OpenRouter's /api/v1/models endpoint to fetch the list of active model IDs.
        Can run without an API key (public catalog) or with an API key.
        Returns a sorted list of model ID strings.
        """
        headers = {
            "User-Agent": "OpenAmity",
            "HTTP-Referer": "https://github.com/OpenTangent/OpenAmity",
            "X-Title": "Open Amity"
        }
        if api_key:
            headers["Authorization"] = f"Bearer {api_key.strip()}"

        logger.debug("Fetching OpenRouter model catalog from https://openrouter.ai/api/v1/models...")
        req = urllib.request.Request("https://openrouter.ai/api/v1/models", headers=headers)
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            raw_models = data.get("data", [])
            _load_audio_capabilities_cache()
            for m in raw_models:
                if isinstance(m, dict) and "id" in m:
                    arch = m.get("architecture", {})
                    if isinstance(arch, dict) and "input_modalities" in arch:
                        _model_modalities_cache[m["id"]] = arch["input_modalities"]
            _save_modalities_cache()
            model_ids = [m["id"] for m in raw_models if isinstance(m, dict) and "id" in m]
            sorted_models = sorted(model_ids, key=lambda s: s.lower())
            logger.info(f"Successfully fetched {len(sorted_models)} models from OpenRouter catalog.")
            return sorted_models

    @classmethod
    def fetch_available_image_models(cls, api_key: str = None) -> list:
        """
        Queries OpenRouter's /api/v1/models?output_modalities=image endpoint to fetch the list of active image generation model IDs.
        Can run without an API key (public catalog) or with an API key.
        Returns a sorted list of model ID strings.
        """
        headers = {
            "User-Agent": "OpenAmity",
            "HTTP-Referer": "https://github.com/OpenTangent/OpenAmity",
            "X-Title": "Open Amity"
        }
        if api_key:
            headers["Authorization"] = f"Bearer {api_key.strip()}"

        logger.debug("Fetching OpenRouter image model catalog from https://openrouter.ai/api/v1/models?output_modalities=image...")
        req = urllib.request.Request("https://openrouter.ai/api/v1/models?output_modalities=image", headers=headers)
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            raw_models = data.get("data", [])
            model_ids = []
            for m in raw_models:
                if not isinstance(m, dict) or "id" not in m:
                    continue
                arch = m.get("architecture", {})
                out_mods = arch.get("output_modalities", []) if isinstance(arch, dict) else []
                if out_mods and "image" not in out_mods:
                    continue
                model_ids.append(m["id"])
            sorted_models = sorted(list(set(model_ids)), key=lambda s: s.lower())
            logger.info(f"Successfully fetched {len(sorted_models)} image models from OpenRouter catalog.")
            return sorted_models

