from core.base_cognitive_worker import (
    BaseCognitiveWorker,
    SubstrateSnapshot,
    TurnUsage,
    compute_effective_billed_tokens,
    get_cache_billing_multipliers,
)
from core.media_type import detect_mime_type
from core.prompt_context import (
    fit_system_prompt,
    format_prompt_footprint,
    inject_static_worker_instructions,
    split_system_prompt_for_caching,
)
import os
import re
import base64
import mimetypes
import time
import threading
import logging
import json
from core.events import Signal
from core.settings_manager import SettingsManager

try:
    import anthropic
except ImportError:
    anthropic = None

# Load environment variables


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


_CLAUDE_MODERN_MODEL_RE = re.compile(
    r"(?:claude[-_])?(opus|sonnet|haiku|fable|mythos)[-_](\d{1,2})(?!\d)(?:[-.](\d{1,2})(?!\d))?"
)
_CLAUDE_LEGACY_MODEL_RE = re.compile(
    r"(?:claude[-_])?(\d{1,2})(?:[-.](\d{1,2}))?[-_](opus|sonnet|haiku|fable|mythos)"
)


def _parse_claude_model_family_version(model_name: str) -> tuple[str, tuple[int, int]]:
    """Extracts (family, (major, minor)) from a Claude model identifier."""
    m = str(model_name or "").strip().lower()
    if m.startswith("anthropic/"):
        m = m[len("anthropic/"):]
    match = _CLAUDE_LEGACY_MODEL_RE.search(m)
    if match:
        major = int(match.group(1))
        minor = int(match.group(2)) if match.group(2) is not None else 0
        family = match.group(3)
        return family, (major, minor)
    match = _CLAUDE_MODERN_MODEL_RE.search(m)
    if match:
        family = match.group(1)
        major = int(match.group(2))
        minor = int(match.group(3)) if match.group(3) is not None else 0
        return family, (major, minor)
    return "", (0, 0)


def _supports_adaptive_thinking(model_name: str) -> bool:
    """Returns True for Claude 4.6+/4.7+/5.x adaptive-thinking models."""
    family, ver = _parse_claude_model_family_version(model_name)
    if family in ("fable", "mythos"):
        return ver >= (5, 0)
    if family in ("opus", "sonnet"):
        return ver >= (4, 6)
    if family == "haiku":
        return ver >= (5, 5)
    return False


def _lowest_thinking_mode(model_name: str) -> str:
    """Returns the lowest safe thinking mode ('between_tools', 'adaptive_low', or 'disabled')."""
    family, ver = _parse_claude_model_family_version(model_name)
    if family == "sonnet" and ver >= (5, 5):
        return "between_tools"
    if family == "opus" and ver >= (5, 5):
        return "adaptive_low"
    if family in ("fable", "mythos") and ver >= (5, 0):
        return "adaptive_low"
    return "disabled"


def _build_claude_thinking_kwargs(
    model_name: str, effort: str, *, include_display: bool = True
) -> dict:
    """Builds model-aware `thinking` and `output_config` kwargs without triggering HTTP 400."""
    eff = str(effort or "").strip().lower()
    if eff in ("low", "medium", "high", "max"):
        if _supports_adaptive_thinking(model_name):
            thinking_cfg = {"type": "adaptive"}
            if include_display:
                thinking_cfg["display"] = "summarized"
            return {"thinking": thinking_cfg, "output_config": {"effort": eff}}
        return {"output_config": {"effort": eff}}

    lowest = _lowest_thinking_mode(model_name)
    if lowest == "between_tools":
        return {"thinking": {"type": "between_tools"}}
    if lowest == "adaptive_low":
        thinking_cfg = {"type": "adaptive"}
        if include_display:
            thinking_cfg["display"] = "summarized"
        return {"thinking": thinking_cfg, "output_config": {"effort": "low"}}
    return {"thinking": {"type": "disabled"}}


def _convert_to_anthropic_tool(genai_tool):
    return {
        "name": genai_tool["name"],
        "description": genai_tool.get("description", ""),
        "input_schema": _convert_schema_types(genai_tool.get("parameters", {"type": "object", "properties": {}}))
    }


def _safe_nonneg_int(val) -> int:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return 0
    return max(0, int(val))


def _is_fallback_eligible_error(err: Exception) -> bool:
    """Returns True strictly for HTTP 429/rate-limit/quota or 529/overloaded errors."""
    if err is None:
        return False
    status_code = getattr(err, "status_code", None)
    if status_code is None and hasattr(err, "response") and err.response is not None:
        status_code = getattr(err.response, "status_code", None)
    if status_code in (429, 529):
        return True
    err_str = str(err).lower()
    indicators = (
        "429",
        "529",
        "rate limit",
        "rate_limit",
        "ratelimit",
        "too many requests",
        "overloaded",
        "overloaded_error",
        "quota",
        "insufficient_quota",
    )
    return any(ind in err_str for ind in indicators)


def _block_to_cacheable_dict(block):
    """Converts a cacheable dict or Anthropic SDK content block to a new dict copy.

    Returns None for non-cacheable blocks (thinking, redacted_thinking, empty text,
    or unrecognized objects) without mutating the input block.
    """
    if isinstance(block, dict):
        b_type = block.get("type")
        if b_type in ("thinking", "redacted_thinking", None):
            return None
        if b_type == "text" and not block.get("text"):
            return None
        return dict(block)

    b_type = getattr(block, "type", None)
    if b_type in ("thinking", "redacted_thinking", None):
        return None

    if hasattr(block, "model_dump") and callable(block.model_dump):
        try:
            dumped = block.model_dump(exclude_none=True)
            if isinstance(dumped, dict) and dumped.get("type") not in ("thinking", "redacted_thinking", None):
                if dumped.get("type") == "text" and not dumped.get("text"):
                    return None
                return dict(dumped)
        except Exception:
            pass

    if b_type == "text":
        txt = getattr(block, "text", None)
        if isinstance(txt, str) and txt:
            return {"type": "text", "text": txt}
        return None

    if b_type == "tool_use":
        tid = getattr(block, "id", None)
        tname = getattr(block, "name", None)
        tinput = getattr(block, "input", None)
        if isinstance(tid, str) and isinstance(tname, str):
            return {
                "type": "tool_use",
                "id": tid,
                "name": tname,
                "input": dict(tinput) if isinstance(tinput, dict) else {},
            }
        return None

    if b_type == "tool_result":
        tid = getattr(block, "tool_use_id", None)
        if isinstance(tid, str):
            return {
                "type": "tool_result",
                "tool_use_id": tid,
                "content": getattr(block, "content", ""),
            }
        return None

    return None


def _build_cached_messages_payload(history: list) -> list:
    """Returns a non-mutating messages payload with a rolling cache breakpoint on `history[-2]`.

    Attaches `cache_control: {"type": "ephemeral"}` to the last cacheable content block
    of the penultimate message (`history[-2]`, if `len(history) >= 2`), skipping
    `thinking` and `redacted_thinking` blocks which Anthropic rejects cache_control on.
    Never mutates `history` or any nested dicts/lists/block objects in place.
    """
    payload = list(history)
    if len(payload) < 2:
        return payload

    target_idx = len(payload) - 2
    target_msg = payload[target_idx]
    if not isinstance(target_msg, dict):
        return payload

    content = target_msg.get("content")
    if isinstance(content, str):
        if not content:
            return payload
        new_msg = dict(target_msg)
        new_msg["content"] = [
            {
                "type": "text",
                "text": content,
                "cache_control": {"type": "ephemeral"},
            }
        ]
        payload[target_idx] = new_msg
        return payload

    if isinstance(content, list) and content:
        for block_idx in range(len(content) - 1, -1, -1):
            block_dict = _block_to_cacheable_dict(content[block_idx])
            if block_dict is not None:
                block_dict["cache_control"] = {"type": "ephemeral"}
                new_blocks = list(content)
                new_blocks[block_idx] = block_dict
                new_msg = dict(target_msg)
                new_msg["content"] = new_blocks
                payload[target_idx] = new_msg
                return payload

    return payload


class FunctionCallObject:
    def __init__(self, name, args):
        self.name = name
        self.args = args


class ClaudeWorker(BaseCognitiveWorker):
    provider_id = "claude"
    provider_aliases = ()
    api_key_env_var = "CLAUDE_API_KEY"
    _build_cached_messages_payload = staticmethod(_build_cached_messages_payload)

    def __init__(self, agent_id=None):
        super().__init__()
        self.agent_id = agent_id
        logging.debug(f"ClaudeWorker.__init__ called.")
        self.client = None
        self.settings = SettingsManager(agent_id=self.agent_id)
        self.thought_received = Signal()  # text, list of function calls
        self.error_occurred = Signal()
        self.tokens_consumed = Signal()  # int
        self._init_base_cognitive_state()

        self.api_key = self.settings.get_env("CLAUDE_API_KEY")
        self.available = False
        self.last_error = None
        if anthropic is None:
            self.last_error = "anthropic package is not installed"
            if not self.settings.get("core.first-run", False):
                logging.error(self.last_error)
                self.error_occurred.emit("Anthropic package not installed.")
        elif not self.api_key:
            self.last_error = "CLAUDE_API_KEY not found in .env"
            if self.settings.get("core.first-run", False):
                logging.info(
                    "CLAUDE_API_KEY not found in .env (expected on first run)")
            else:
                logging.error(self.last_error)
                self.error_occurred.emit(
                    "Missing Claude API Key. Please check settings.")
        else:
            try:
                self.client = anthropic.Anthropic(api_key=self.api_key, base_url="https://api.anthropic.com", timeout=180.0)
                self.available = True
            except Exception as e:
                self.last_error = f"Error initializing Claude Client: {e}"
                logging.error(self.last_error, exc_info=True)
                self.error_occurred.emit(f"Client Init Error: {e}")

        self.running = False
        self.is_processing = False
        self._abort_flag = False
        self.sys_instruct = None
        self.tools = None
        self.anthropic_tools = None
        self._history_lock = threading.RLock()
        self.history = []
        self.consumed_tool_use_ids = set()
        self.current_model = "claude-fable-5-1"

        # Audio STT setup
        from core.local_stt import LocalSTT
        self.local_stt = LocalSTT()

    def is_running(self):
        return self.running

    def start_session(self, system_instruction=None, tools=None, clear_history=False):
        logging.debug("start_session called in ClaudeWorker")
        if not getattr(self, 'available', False):
            logging.error(
                "Attempted to start session but ClaudeWorker is unavailable.")
            self.error_occurred.emit(
                "Session Start Error: Claude Worker is not available")
            return

        self._append_worker_static_instructions = True
        self.sys_instruct = inject_static_worker_instructions(system_instruction or "")
        self.sys_instruct = fit_system_prompt(self.sys_instruct, self.settings, tools)
        logging.debug(f"ClaudeWorker prompt footprint: {format_prompt_footprint(self.sys_instruct, tools)}")
        self.tools = tools
        self.anthropic_tools = []
        if self.tools:
            converted_tools = [_convert_to_anthropic_tool(t) for t in self.tools]
            self.anthropic_tools = sorted(converted_tools, key=lambda t: str(t.get("name", "")))

        with self._history_lock:
            if clear_history:
                self.history = []
                self.consumed_tool_use_ids = set()
                self._reset_media_culling_state()

        # Determine model
        from core.cognitive_tiers import resolve_provider_tier_config
        tier_cfg = resolve_provider_tier_config(self.settings, "claude")
        is_low_token = tier_cfg["is_low_token"]
        self.active_tier = tier_cfg["tier"]
        self.primary_model = tier_cfg["model"]
        self.light_model = tier_cfg["light_model"]
        self.current_model = tier_cfg["model"]
        self._light_fallback_active = bool(is_low_token)
        self._fallback_reason = "low-token-mode" if is_low_token else ""

        self.running = True
        logging.info(
            f"Claude SDK sessions started with model {self.current_model}.")

    def get_session_history(self) -> list:
        """Exports active chat history into a normalized list of turns."""
        with self._history_lock:
            messages = []
            for m in self.history:
                role = m.get("role", "user")
                c = m.get("content", "")
                if isinstance(c, str):
                    messages.append({"role": role, "content": c})
                elif isinstance(c, list):
                    texts = []
                    for item in c:
                        if isinstance(item, dict):
                            b_type = item.get("type")
                            if b_type == "text":
                                texts.append(item.get("text", ""))
                            elif b_type in ("image", "document"):
                                texts.append("[Media attachment from earlier in session]")
                            elif b_type == "tool_use":
                                texts.append(f"[Tool invocation: {item.get('name')}({json.dumps(item.get('input', {}), default=str)})]")
                            elif b_type == "tool_result":
                                texts.append(f"[Tool Result: {json.dumps(item.get('content', ''), default=str)}]")
                        else:
                            b_type = getattr(item, "type", None)
                            if b_type in ("thinking", "redacted_thinking"):
                                continue
                            elif b_type == "text":
                                texts.append(getattr(item, "text", ""))
                            elif b_type in ("image", "document"):
                                texts.append("[Media attachment from earlier in session]")
                            elif b_type == "tool_use":
                                name = getattr(item, "name", "")
                                inp = getattr(item, "input", {})
                                texts.append(f"[Tool invocation: {name}({json.dumps(inp, default=str)})]")
                            elif b_type == "tool_result":
                                res = getattr(item, "content", "")
                                texts.append(f"[Tool Result: {json.dumps(res, default=str)}]")
                    messages.append({"role": role, "content": "\n".join(texts)})
            return messages

    def set_session_history(self, messages: list):
        """Restores chat history with native tool_use/tool_result blocks from cached turns."""
        from core.session_cache import reconstruct_structured_session_turns
        structured = reconstruct_structured_session_turns(messages, close_trailing_user=True)
        with self._history_lock:
            self.history = []
            self.consumed_tool_use_ids = set()
            for msg in structured:
                role = msg.get("role", "user")
                if role == "assistant" and msg.get("tool_calls"):
                    blocks = []
                    if msg.get("content"):
                        blocks.append({"type": "text", "text": msg["content"]})
                    for tc in msg["tool_calls"]:
                        blocks.append({
                            "type": "tool_use",
                            "id": tc["id"],
                            "name": tc["name"],
                            "input": tc["args"],
                        })
                        self.consumed_tool_use_ids.add(tc["id"])
                    self.history.append({"role": "assistant", "content": blocks})
                elif role == "tool_results":
                    blocks = [
                        {
                            "type": "tool_result",
                            "tool_use_id": tc["id"],
                            "content": tc["result"],
                        }
                        for tc in msg.get("tool_calls", [])
                    ]
                    self.history.append({"role": "user", "content": blocks})
                else:
                    content = msg.get("content", "")
                    if content:
                        self.history.append({"role": role, "content": content})
        self._reset_media_culling_state()

    def stop_session(self):
        self.running = False
        self._clear_turn_effort_override()
        with self._history_lock:
            self.history = []
            self.consumed_tool_use_ids = set()
        self._reset_media_culling_state()
        logging.info("Claude SDK session stopped.")

    def abort(self):
        self._abort_flag = True
        self.is_processing = False
        self._clear_turn_effort_override()

    def get_substrate_info(self) -> SubstrateSnapshot:
        is_low_token = bool(self.settings.get("core.low-token-mode", False)) if self.settings else False
        from core.cognitive_tiers import resolve_provider_tier_config
        tier_cfg = resolve_provider_tier_config(self.settings, "claude")
        effort = tier_cfg["thinking_level"]
        effective_level = self._get_effective_thinking_level(effort)
        primary = getattr(self, "primary_model", None) or tier_cfg["model"]
        light = getattr(self, "light_model", None) or tier_cfg["light_model"]
        active = self.current_model or (light if is_low_token else primary)
        fallback_active = bool(getattr(self, "_light_fallback_active", False) or is_low_token or (active == light and light != primary))
        reason = getattr(self, "_fallback_reason", "")
        if not reason and is_low_token:
            reason = "low-token-mode"
        modalities = frozenset({"text"}) if is_low_token else frozenset({"text", "image", "pdf"})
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
        logging.debug("send_prompt called in ClaudeWorker")
        if not self.running:
            self.error_occurred.emit("Session not started.")
            return

        self._abort_flag = False
        self.is_processing = True
        threading.Thread(target=self._process_thought, args=(
            prompt, image_path, yolo, audio_path), daemon=True).start()

    def _prepare_media_block(self, media_path: str) -> dict:
        if not media_path:
            return None

        exp_path = os.path.expanduser(media_path)
        if not os.path.exists(exp_path):
            raise FileNotFoundError(f"Media file not found: {exp_path}")

        file_size = os.path.getsize(exp_path)
        if file_size > 32 * 1024 * 1024:
            raise ValueError(f"Media {exp_path} exceeds 32 MiB inline limit.")

        mime_type = detect_mime_type(exp_path)
        ext = os.path.splitext(exp_path)[1].lower()

        # Handle PDF documents via Claude's native document block
        if mime_type == "application/pdf" or ext == ".pdf":
            with open(exp_path, "rb") as f:
                b64_data = base64.b64encode(f.read()).decode("utf-8")
            return {
                "type": "document",
                "source": {
                    "type": "base64",
                    "media_type": "application/pdf",
                    "data": b64_data
                }
            }

        # Claude does not natively support multimodal audio input. Transcribe using LocalSTT if available.
        if (mime_type and mime_type.startswith("audio/")) or ext in [".wav", ".mp3", ".ogg", ".flac", ".m4a", ".opus", ".aac"]:
            transcription = None
            try:
                from core.local_stt import LocalSTT
                transcription = LocalSTT().transcribe(exp_path)
            except Exception as e:
                logging.debug(f"LocalSTT failed for {exp_path}: {e}")

            if transcription and not transcription.startswith("Failed"):
                rec = LocalSTT.build_fidelity_record(
                    exp_path, channel="Media_read", reason="model_unsupported_audio"
                )
                base_txt = f"[Voice Message Audio: {os.path.basename(exp_path)}]\n[Voice Message Transcription: {transcription}]"
                return {
                    "type": "text",
                    "text": self._qualify_modality_text(base_txt, rec)
                }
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
            base_txt = f"[Audio file attached: {exp_path}. Note: Claude does not support multimodal audio input directly. To extract text or messages from this audio file, use the Media_transcribe_audio tool.]"
            return {
                "type": "text",
                "text": self._qualify_modality_text(base_txt, rec)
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

            with open(exp_path, "rb") as f:
                b64_data = base64.b64encode(f.read()).decode("utf-8")

            return {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": norm_mime,
                    "data": b64_data
                }
            }

        raise ValueError(
            f"Unsupported media format '{mime_type or ext}' for {exp_path}. "
            "Supported formats: images (JPEG, PNG, GIF, WebP), PDF documents, audio files."
        )

    def _prepare_image_block(self, image_path: str) -> dict:
        return self._prepare_media_block(image_path)

    def _cull_old_media(self) -> int:
        """Run unified prompt-cache-aware media culling across active history."""
        res = self._run_media_cull_sweep(
            self.history,
            history_format="anthropic",
            collapse_text_only=False,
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

        parts = []
        attached_media = []
        for name, response in responses:
            if isinstance(response, dict):
                clean_resp = dict(response)
                # Remove media from response dict
                if 'media' in clean_resp:
                    media_val = clean_resp.pop('media')
                    if isinstance(media_val, list):
                        for m_item in media_val:
                            attached_media.append((name, m_item))
                    elif isinstance(media_val, str):
                        attached_media.append((name, media_val))
                resp_content = json.dumps(clean_resp, default=str)
            elif isinstance(response, str):
                resp_content = response
            else:
                resp_content = json.dumps({"result": str(response)})

            tool_use_id = None
            with self._history_lock:
                for msg in reversed(self.history):
                    if msg.get("role") == "assistant" and isinstance(msg.get("content"), list):
                        for block in msg["content"]:
                            if getattr(block, "type", None) == "tool_use" and getattr(block, "name", None) == name:
                                tid = getattr(block, "id", None)
                                if tid not in self.consumed_tool_use_ids:
                                    tool_use_id = tid
                                    break
                            elif isinstance(block, dict) and block.get("type") == "tool_use" and block.get("name") == name:
                                tid = block.get("id")
                                if tid not in self.consumed_tool_use_ids:
                                    tool_use_id = tid
                                    break
                    if tool_use_id:
                        break

            if not tool_use_id:
                tool_use_id = f"tool_{name}_{int(time.time())}"

            self.consumed_tool_use_ids.add(tool_use_id)

            parts.append({
                "type": "tool_result",
                "tool_use_id": tool_use_id,
                "content": resp_content
            })

        if attached_media:
            is_low_token = self.settings.get("core.low-token-mode", False)
            if is_low_token:
                parts.append({"type": "text", "text": "[Tool media attachments skipped: Low Token Mode is active]"})
            else:
                for tool_name, m_path in attached_media:
                    try:
                        media_block = self._prepare_media_block(m_path)
                        if media_block:
                            if isinstance(media_block, dict) and media_block.get("type") in ("image", "document"):
                                self._register_media_attachment(
                                    media_block,
                                    path=m_path,
                                    source_tool=tool_name,
                                )
                            parts.append(media_block)
                    except Exception as e:
                        logging.warning(f"Failed to attach tool media for Claude {m_path}: {e}")

        threading.Thread(target=self._process_thought, args=(
            parts, None, False, None), daemon=True).start()

    def _reconcile_tool_calls(self):
        """
        Ensures every assistant message with 'tool_use' blocks is followed by
        matching 'tool_result' blocks in the subsequent user message.
        If tool calls are unfulfilled, synthesizes dummy tool results.
        """
        with self._history_lock:
            i = 0
            while i < len(self.history):
                msg = self.history[i]
                if msg.get("role") == "assistant":
                    tool_use_ids = []
                    content = msg.get("content")
                    if isinstance(content, list):
                        for block in content:
                            b_type = getattr(block, "type", None) or (block.get("type") if isinstance(block, dict) else None)
                            if b_type == "tool_use":
                                tid = getattr(block, "id", None) or (block.get("id") if isinstance(block, dict) else None)
                                if tid:
                                    tool_use_ids.append(tid)

                    if tool_use_ids:
                        if i + 1 < len(self.history):
                            next_msg = self.history[i + 1]
                            if next_msg.get("role") == "user":
                                answered = set()
                                next_content = next_msg.get("content")
                                if isinstance(next_content, list):
                                    for block in next_content:
                                        b_type = getattr(block, "type", None) or (block.get("type") if isinstance(block, dict) else None)
                                        if b_type == "tool_result":
                                            tid = getattr(block, "tool_use_id", None) or (block.get("tool_use_id") if isinstance(block, dict) else None)
                                            if tid:
                                                answered.add(tid)
                                elif isinstance(next_content, str):
                                    next_content = [{"type": "text", "text": next_content}]
                                    next_msg["content"] = next_content
                                else:
                                    next_content = []
                                    next_msg["content"] = next_content

                                missing_dummies = []
                                for tid in tool_use_ids:
                                    if tid not in answered:
                                        missing_dummies.append({
                                            "type": "tool_result",
                                            "tool_use_id": tid,
                                            "content": json.dumps({"result": "[Action cancelled or interrupted by system]"})
                                        })
                                        self.consumed_tool_use_ids.add(tid)
                                        logging.warning(
                                            f"ClaudeWorker synthesized dummy tool response for unfulfilled tool_use_id: {tid}")
                                if missing_dummies:
                                    next_msg["content"] = missing_dummies + next_content
                            else:
                                dummy_content = []
                                for tid in tool_use_ids:
                                    dummy_content.append({
                                        "type": "tool_result",
                                        "tool_use_id": tid,
                                        "content": json.dumps({"result": "[Action cancelled or interrupted by system]"})
                                    })
                                    self.consumed_tool_use_ids.add(tid)
                                    logging.warning(
                                        f"ClaudeWorker synthesized dummy tool response for unfulfilled tool_use_id: {tid}")
                                self.history.insert(i + 1, {"role": "user", "content": dummy_content})
                        else:
                            dummy_content = []
                            for tid in tool_use_ids:
                                dummy_content.append({
                                    "type": "tool_result",
                                    "tool_use_id": tid,
                                    "content": json.dumps({"result": "[Action cancelled or interrupted by system]"})
                                })
                                self.consumed_tool_use_ids.add(tid)
                                logging.warning(
                                    f"ClaudeWorker synthesized dummy tool response for unfulfilled tool_use_id: {tid}")
                            self.history.append({"role": "user", "content": dummy_content})
                i += 1

            # Second pass: merge consecutive user messages to respect Anthropic role alternation
            merged_history = []
            for m in self.history:
                if merged_history and merged_history[-1].get("role") == "user" and m.get("role") == "user":
                    prev_c = merged_history[-1].get("content")
                    curr_c = m.get("content")
                    if isinstance(prev_c, list) and isinstance(curr_c, list):
                        merged_history[-1]["content"] = prev_c + curr_c
                    elif isinstance(prev_c, str) and isinstance(curr_c, str):
                        merged_history[-1]["content"] = f"{prev_c}\n\n{curr_c}"
                    elif isinstance(prev_c, list) and isinstance(curr_c, str):
                        merged_history[-1]["content"] = prev_c + [{"type": "text", "text": curr_c}]
                    elif isinstance(prev_c, str) and isinstance(curr_c, list):
                        merged_history[-1]["content"] = [{"type": "text", "text": prev_c}] + curr_c
                else:
                    merged_history.append(m)
            self.history = merged_history

    def _process_thought(self, prompt, image_path, yolo, audio_path=None):
        from core.logger_config import agent_id_var
        if hasattr(self, 'agent_id'):
            agent_id_var.set(self.agent_id)

        try:
            self._process_thought_inner(prompt, image_path, yolo, audio_path)
        except Exception as e:
            logging.error(f"ClaudeWorker unhandled error in _process_thought: {e}", exc_info=True)
            self.error_occurred.emit(f"Claude API Error: {e}")
        finally:
            self.is_processing = False
            self._clear_turn_effort_override()

    def _process_thought_inner(self, prompt, image_path, yolo, audio_path=None):

        is_low_token = self.settings.get("core.low-token-mode", False)
        content_blocks = []

        # Distinguish actual user prompts from tool_result follow-up turns
        is_tool_followup = isinstance(prompt, list) and any(
            isinstance(b, dict) and b.get("type") == "tool_result" for b in prompt
        )
        is_user_turn = (
            (prompt is not None or image_path is not None or audio_path is not None)
            and not is_tool_followup
        )
        turn_num = self._advance_user_turn() if is_user_turn else max(1, self._get_user_turn_count())

        # Check if prompt is a list of parts (like tool_results)
        if isinstance(prompt, list):
            content_blocks.extend(prompt)
        elif isinstance(prompt, dict):
            content_blocks.append(prompt)
        elif prompt is not None:
            content_blocks.append({"type": "text", "text": str(prompt)})

        if image_path:
            if is_low_token:
                content_blocks.append(
                    {"type": "text", "text": "[Image attachment skipped: Low Token Mode is active]"})
            else:
                try:
                    media_block = self._prepare_media_block(image_path)
                    if media_block:
                        if isinstance(media_block, dict) and media_block.get("type") in ("image", "document"):
                            self._register_media_attachment(
                                media_block,
                                path=image_path,
                                source_tool="user",
                                user_turn=turn_num,
                            )
                        content_blocks.append(media_block)
                except Exception as e:
                    self.error_occurred.emit(f"Image load error: {e}")
                    self.is_processing = False
                    return

        if audio_path:
            text_desc = f"[Audio attached: {audio_path}. Claude does not support direct audio input; use Media_transcribe_audio to transcribe if needed.]"
            used_stt = False
            try:
                from core.local_stt import LocalSTT
                stt_text = LocalSTT().transcribe(audio_path)
                if stt_text and not stt_text.startswith("Failed"):
                    text_desc += f"\n[Voice Message Transcription: {stt_text}]"
                    used_stt = True
                    rec = LocalSTT.build_fidelity_record(
                        audio_path, channel="LOCAL_GUI", reason="model_unsupported_audio"
                    )
                    text_desc = self._qualify_modality_text(text_desc, rec)
            except Exception:
                pass
            if not used_stt:
                from core.perception import ModalityFidelityRecord
                rec = ModalityFidelityRecord(
                    input_type="audio",
                    channel="LOCAL_GUI",
                    ingestion_mode="stripped_unsupported",
                    engine="none",
                    prosody_preserved=False,
                    filename=os.path.basename(audio_path),
                    reason="model_unsupported_audio",
                )
                text_desc = self._qualify_modality_text(text_desc, rec)
            content_blocks.append({"type": "text", "text": text_desc})

        # Add to history (keep reference for rollback on error)
        user_msg = {"role": "user", "content": content_blocks}
        with self._history_lock:
            self.history.append(user_msg)
            self._reconcile_tool_calls()
            self._cull_media_from_history()

        models_to_attempt = [self.current_model]
        if self.current_model != self.light_model:
            models_to_attempt.append(self.light_model)

        for attempt_idx, model_name in enumerate(models_to_attempt):
            try:
                logging.debug(
                    f"Calling Claude with message length {len(self.history)} using model {model_name}...")

                # Enable Anthropic Prompt Caching (1h TTL) on the immutable static prefix; keep dynamic memory uncached after it
                static_prefix, dynamic_block = split_system_prompt_for_caching(self.sys_instruct or "")
                system_payload = [
                    {
                        "type": "text",
                        "text": static_prefix,
                        "cache_control": {"type": "ephemeral", "ttl": "1h"}
                    }
                ]
                if dynamic_block:
                    system_payload.append({
                        "type": "text",
                        "text": dynamic_block
                    })

                # Configure adaptive thinking effort level (honoring single-turn override)
                effort_override_active = self.get_turn_effort_override() is not None
                from core.cognitive_tiers import resolve_provider_tier_config
                effort = resolve_provider_tier_config(self.settings, "claude")["thinking_level"]
                effort = self._get_effective_thinking_level(str(effort).lower())

                if attempt_idx > 0 and model_name == getattr(self, "light_model", None):
                    self.current_model = model_name
                    self._emit_runtime_substrate_fallback(self._fallback_reason or "http_429_quota")
                elif not is_low_token:
                    self._light_fallback_active = False
                    self._fallback_reason = ""

                with self._history_lock:
                    messages_payload = _build_cached_messages_payload(self.history)

                kwargs = {
                    "model": model_name,
                    "system": system_payload,
                    "messages": messages_payload,
                    "max_tokens": 32768 if effort in ("high", "max") else 16384,
                }
                kwargs.update(_build_claude_thinking_kwargs(model_name, effort, include_display=True))

                # Enable Anthropic Prompt Caching (1h TTL) on the full tool suite
                if self.anthropic_tools:
                    tools_payload = [dict(t) for t in self.anthropic_tools]
                    tools_payload[-1]["cache_control"] = {"type": "ephemeral", "ttl": "1h"}
                    kwargs["tools"] = tools_payload

                full_text = ""
                full_thinking = ""
                function_calls = []

                with self.client.messages.stream(**kwargs) as stream:
                    for text_chunk in stream.text_stream:
                        if getattr(self, '_abort_flag', False):
                            self.is_processing = False
                            return
                        full_text += text_chunk

                    # We need to capture tool uses and thinking blocks from the final message
                    message = stream.get_final_message()

                    # Append assistant message to history (preserves ThinkingBlock and ToolUseBlock)
                    stop_reason = str(getattr(message, "stop_reason", "") or "").strip().lower()
                    if not message.content:
                        with self._history_lock:
                            if self.history and self.history[-1] is user_msg:
                                self.history.pop()
                        reason_label = stop_reason or "empty_response"
                        logging.warning(f"ClaudeWorker received empty message.content (stop_reason={reason_label}); rolled back unpaired user turn.")
                        self.error_occurred.emit(f"Claude returned no content (stop_reason={reason_label}).")
                        self.is_processing = False
                        return
                    with self._history_lock:
                        self.history.append(
                            {"role": "assistant", "content": message.content})

                    # Process blocks from message
                    for block in message.content:
                        b_type = getattr(block, "type", None) or (block.get("type") if isinstance(block, dict) else None)
                        if b_type == "tool_use":
                            name = getattr(block, "name", None) or (block.get("name") if isinstance(block, dict) else None)
                            args = getattr(block, "input", None) or (block.get("input") if isinstance(block, dict) else {})
                            function_calls.append(FunctionCallObject(name, args))
                        elif b_type == "thinking":
                            th_text = getattr(block, "thinking", None) or (block.get("thinking") if isinstance(block, dict) else "")
                            if th_text:
                                full_thinking += th_text

                if not function_calls and full_text:
                    from core.session_cache import has_fake_tool_invocation_text, sanitize_fake_tool_assistant_text
                    if has_fake_tool_invocation_text(full_text):
                        has_thinking_blocks = any(
                            (block.get("type") if isinstance(block, dict) else getattr(block, "type", None))
                            in ("thinking", "redacted_thinking")
                            for block in (message.content or [])
                        )
                        if has_thinking_blocks:
                            logging.debug(
                                "Skipping in-place fake-tool sanitization on assistant message with preserved thinking blocks."
                            )
                        else:
                            sanitized = sanitize_fake_tool_assistant_text(full_text)
                            clean_blocks = []
                            for block in message.content:
                                b_type = getattr(block, "type", None) or (block.get("type") if isinstance(block, dict) else None)
                                if b_type != "text":
                                    clean_blocks.append(block)
                            clean_blocks.append({"type": "text", "text": sanitized})
                            with self._history_lock:
                                if self.history and self.history[-1].get("role") == "assistant":
                                    self.history[-1]["content"] = clean_blocks

                self.current_model = model_name
                self._mark_api_call_completed()

                # Dual-channel token tracking: real API/cache billing + marginal fatigue delta
                est_input_chars = sum(len(str(p)) for p in content_blocks) if content_blocks else 0
                turn_input_est = int(est_input_chars / 4)
                u = getattr(message, 'usage', None)
                uncached_in = _safe_nonneg_int(getattr(u, 'input_tokens', 0)) if u is not None else 0
                cache_read = _safe_nonneg_int(getattr(u, 'cache_read_input_tokens', 0)) if u is not None else 0
                cache_create = _safe_nonneg_int(getattr(u, 'cache_creation_input_tokens', 0)) if u is not None else 0
                output_tokens = _safe_nonneg_int(getattr(u, 'output_tokens', 0)) if u is not None else 0
                thoughts_tokens = _safe_nonneg_int(getattr(u, 'thinking_tokens', 0)) if u is not None else 0

                if u is not None and (uncached_in > 0 or cache_read > 0 or cache_create > 0 or output_tokens > 0):
                    if cache_read > 0 or cache_create > 0:
                        logging.debug(
                            f"Claude prompt cache [{model_name}]: read={cache_read} write={cache_create} tokens"
                        )
                    prompt_tokens = uncached_in + cache_read + cache_create
                    total_api = prompt_tokens + output_tokens
                    read_mult, write_mult = get_cache_billing_multipliers(
                        self.provider_id,
                        str(model_name or ""),
                        static_ttl="1h",
                    )
                    effective_billed = compute_effective_billed_tokens(
                        uncached_input_tokens=uncached_in,
                        cached_read_tokens=cache_read,
                        cache_write_tokens=cache_create,
                        output_tokens=output_tokens,
                        additive_thoughts_tokens=0,
                        cache_read_multiplier=read_mult,
                        cache_write_multiplier=write_mult,
                    )
                    fatigue_delta = output_tokens + turn_input_est
                    estimated = False
                else:
                    # Fallback character-based estimation (unlikely with current SDK)
                    thought_len = len(full_thinking) + len(full_text)
                    fatigue_delta = int((est_input_chars + thought_len) / 4)
                    prompt_tokens = turn_input_est
                    uncached_in = turn_input_est
                    cache_read = 0
                    cache_create = 0
                    output_tokens = int(thought_len / 4)
                    thoughts_tokens = 0
                    total_api = fatigue_delta
                    effective_billed = fatigue_delta
                    estimated = True

                turn_usage = TurnUsage(
                    provider_id=self.provider_id,
                    model_id=str(model_name or ""),
                    prompt_tokens=prompt_tokens,
                    uncached_input_tokens=uncached_in,
                    cached_read_tokens=cache_read,
                    cache_write_tokens=cache_create,
                    output_tokens=output_tokens,
                    thoughts_tokens=thoughts_tokens,
                    total_api_tokens=total_api,
                    effective_billed_tokens=effective_billed,
                    fatigue_delta_tokens=fatigue_delta,
                    estimated=estimated,
                )
                self._emit_turn_usage(turn_usage, effort_override_active=effort_override_active)

                # Determine combined thought output for the agent's internal monologue
                emitted_thought = full_text
                if full_thinking and full_text:
                    emitted_thought = f"{full_thinking}\n\n{full_text}"
                elif full_thinking and not full_text:
                    emitted_thought = full_thinking

                logging.debug(
                    f"About to emit thought_received. Text length: {len(emitted_thought)}, Tools: {len(function_calls)}")
                self.thought_received.emit(emitted_thought, function_calls)
                self.is_processing = False
                return

            except Exception as e:
                is_last_attempt = (attempt_idx == len(models_to_attempt) - 1)
                err_str = str(e)
                if not is_last_attempt and _is_fallback_eligible_error(e):
                    self._fallback_reason = (
                        "http_529_overloaded"
                        if ("529" in err_str or "overloaded" in err_str.lower())
                        else "http_429_quota"
                    )
                    logging.warning(
                        f"Claude model {model_name} hit rate-limit/overload: {err_str}. Falling back to light model {self.light_model}...")
                    continue

                # Roll back the unpaired user message to keep history valid
                with self._history_lock:
                    if self.history and self.history[-1] is user_msg:
                        self.history.pop()
                logging.error(f"Claude API Error: {err_str}", exc_info=True)
                self.error_occurred.emit(f"Claude API Error: {err_str}")
                self.is_processing = False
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
        eff_model = str(
            model_override
            or getattr(self, "current_model", None)
            or (self.settings.get("core.claude.model", "claude-fable-5-1") if self.settings else "claude-fable-5-1")
        ).strip()
        is_low_token = bool(self.settings.get("core.low-token-mode", False)) if self.settings else False
        snap_dict = SubstrateSnapshot(
            provider_id=self.provider_id,
            model_id=eff_model,
            light_model_id=str(getattr(self, "light_model", "") or ""),
            thinking_level="low",
            low_token_mode=is_low_token,
            light_fallback_active=False,
            fallback_reason="",
            modalities_supported=frozenset({"text"}),
            context_limit_tokens=self._resolve_context_limit_tokens(),
        ).to_dict()

        def _make_res(text="", pt=0, ct=0, rt=0, tot=0, error=""):
            return {
                "text": text,
                "tokens": int(tot),
                "prompt_tokens": int(pt),
                "completion_tokens": int(ct),
                "reasoning_tokens": int(rt),
                "provider": self.provider_id,
                "model": eff_model,
                "substrate_snapshot": snap_dict,
                "elapsed_ms": max(0, int((time.monotonic() - t0) * 1000)),
                "error": error,
            }

        if cancel_event is not None and cancel_event.is_set():
            return _make_res(error="aborted")
        if not getattr(self, "available", False) or self.client is None:
            return _make_res(error=str(getattr(self, "last_error", "") or "ClaudeWorker is not available."))

        try:
            thinking_kwargs = _build_claude_thinking_kwargs(eff_model, "low", include_display=False)
            req_max_tokens = max(64, int(max_tokens or 1200))
            if thinking_kwargs.get("thinking", {}).get("type") == "adaptive":
                req_max_tokens = max(req_max_tokens, 2048)

            create_kwargs = {
                "model": eff_model,
                "system": str(system_prompt or ""),
                "messages": [{"role": "user", "content": str(user_prompt or "")}],
                "max_tokens": req_max_tokens,
                "timeout": max(0.1, float(timeout_s or 30.0)),
            }
            create_kwargs.update(thinking_kwargs)
            response = self.client.messages.create(**create_kwargs)
            text_parts = []
            for block in getattr(response, "content", None) or []:
                b_type = block.get("type") if isinstance(block, dict) else getattr(block, "type", None)
                if b_type in ("thinking", "redacted_thinking"):
                    continue
                b_txt = block.get("text") if isinstance(block, dict) else getattr(block, "text", None)
                if isinstance(b_txt, str) and b_txt.strip():
                    text_parts.append(b_txt.strip())
            text = "\n".join(text_parts).strip()
            u = getattr(response, "usage", None)
            pt = _safe_nonneg_int(getattr(u, "input_tokens", 0)) if u is not None else 0
            ct = _safe_nonneg_int(getattr(u, "output_tokens", 0)) if u is not None else 0
            rt = _safe_nonneg_int(getattr(u, "thinking_tokens", 0)) if u is not None else 0
            tot = (pt + ct + rt) or max(1, (len(str(system_prompt or "")) + len(str(user_prompt or "")) + len(text)) // 4)
            err = "aborted" if (cancel_event is not None and cancel_event.is_set()) else ""
            return _make_res(text=text, pt=pt, ct=ct, rt=rt, tot=tot, error=err)
        except Exception as exc:
            return _make_res(error=f"{type(exc).__name__}: {exc}")

    def reformulate_query(self, user_prompt: str, history: list) -> str:
        if not self.api_key or not history:
            return user_prompt

        system_instruction = "You are a query reformulator. Your job is to rewrite the user's latest prompt to be standalone and context-independent by resolving any pronouns or ambiguous references using the provided conversation history. Output ONLY the rewritten query, nothing else. If the query is already standalone, output it exactly as is."

        prompt = "Conversation History:\n"
        for sender, text in history[-5:]:
            prompt += f"{sender}: {text}\n"
        prompt += f"\nUser's Latest Prompt: {user_prompt}\n\nRewritten Query:"

        try:
            # Use light model for fast, cheap tasks like query reformulation
            light_model = self.settings.get("core.claude.light-model", "")
            if not light_model:
                legacy_l = self.settings.get("core.claude.light-models", ["claude-haiku-4-5"])
                light_model = legacy_l[0] if isinstance(legacy_l, list) and legacy_l else "claude-haiku-4-5"

            thinking_kwargs = _build_claude_thinking_kwargs(light_model, "off", include_display=False)
            req_max_tokens = 1024 if _lowest_thinking_mode(light_model) == "adaptive_low" else 100
            response = self.client.messages.create(
                model=light_model,
                system=system_instruction,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=req_max_tokens,
                **thinking_kwargs,
            )
            for block in getattr(response, "content", None) or []:
                b_type = block.get("type") if isinstance(block, dict) else getattr(block, "type", None)
                if b_type in ("thinking", "redacted_thinking"):
                    continue
                b_txt = block.get("text") if isinstance(block, dict) else getattr(block, "text", None)
                if isinstance(b_txt, str) and b_txt.strip():
                    return b_txt.strip()
            return user_prompt
        except Exception as e:
            logging.warning(f"Reformulator API Error: {e}")
            return user_prompt

    @classmethod
    def fetch_available_models(cls, api_key: str = None) -> list:
        """
        Queries Anthropic's models.list() endpoint to fetch active Claude models.
        Returns a sorted list of model ID strings (e.g. 'claude-3-7-sonnet-20250219').
        """
        if not api_key:
            raise ValueError("Claude API key is required to fetch available models.")
        import anthropic
        client = anthropic.Anthropic(api_key=api_key.strip(), base_url="https://api.anthropic.com", timeout=30.0)
        page = client.models.list(limit=100)
        models = []
        for m in page.data:
            m_id = getattr(m, "id", None) or getattr(m, "name", "")
            if m_id:
                models.append(m_id)
        sorted_models = sorted(list(set(models)), key=lambda s: s.lower())
        logging.getLogger("core.ClaudeWorker").info(f"Successfully fetched {len(sorted_models)} models from Claude catalog.")
        return sorted_models
