from core.base_cognitive_worker import (
    BaseCognitiveWorker,
    SubstrateSnapshot,
    TurnUsage,
    compute_effective_billed_tokens,
    get_cache_billing_multipliers,
    safe_nonneg_int,
)
from core.media_type import detect_mime_type
from core.prompt_context import (
    fit_system_prompt,
    format_prompt_footprint,
    inject_static_worker_instructions,
)
import json
import os
import re
import threading
import time
from google import genai
from google.genai import types
import logging
from core.events import Signal
from core.settings_manager import SettingsManager

# Load environment variables

_FILE_ACTIVE_POLL_INTERVAL_SECONDS = 1.0
_FILE_ACTIVE_TIMEOUT_SECONDS = 60.0
_TRANSIENT_RETRY_BACKOFF_SECONDS = 0.5
_INLINE_IMAGE_MAX_BYTES = 4 * 1024 * 1024
_INLINE_IMAGE_MIME_TYPES = frozenset({
    "image/webp",
    "image/jpeg",
    "image/png",
    "image/gif",
})

_GEMINI_THINKING_BUDGETS = {
    "off": 0,
    "none": 0,
    "disabled": 0,
    "low": 1024,
    "medium": 4096,
    "high": 16384,
    "max": -1,
}


def _build_gemini_thinking_config(model_id: str, effort_level: str):
    """Builds ThinkingConfig using ThinkingLevel on Gemini 3/4 and thinking_budget on <=2.5."""
    if not hasattr(types, "ThinkingConfig"):
        return None
    model_lower = str(model_id or "").strip().lower()
    effort = str(effort_level or "low").strip().lower()
    is_gemini_4 = "gemini-4" in model_lower
    is_gemini_3_or_4 = ("gemini-3" in model_lower) or is_gemini_4

    if is_gemini_3_or_4 and hasattr(types, "ThinkingLevel"):
        tl = types.ThinkingLevel
        if effort in ("off", "none", "disabled"):
            level = getattr(tl, "MINIMAL", tl.LOW)
        elif effort == "low":
            level = tl.LOW
        elif effort == "medium":
            level = tl.MEDIUM
        elif effort == "high":
            level = tl.HIGH
        elif effort == "max":
            level = tl.XHIGH if (is_gemini_4 and hasattr(tl, "XHIGH")) else tl.HIGH
        else:
            level = tl.LOW
        try:
            return types.ThinkingConfig(thinking_level=level)
        except Exception:
            return None

    budget = _GEMINI_THINKING_BUDGETS.get(effort, 1024)
    try:
        return types.ThinkingConfig(thinking_budget=budget)
    except Exception:
        return None


def _build_ephemeral_cache_control():
    """Returns RequestCacheControl(mode=OFF) when supported by google-genai types."""
    if (
        hasattr(types, "RequestCacheControl")
        and hasattr(types, "RequestCacheControlMode")
        and hasattr(types.RequestCacheControlMode, "OFF")
    ):
        try:
            return types.RequestCacheControl(mode=types.RequestCacheControlMode.OFF)
        except Exception:
            return None
    return None


def _canonicalize_json_schema(obj):
    """Recursively sorts dict keys in tool parameter schemas for deterministic prefix caching."""
    if isinstance(obj, dict):
        return {k: _canonicalize_json_schema(obj[k]) for k in sorted(obj.keys(), key=str)}
    if isinstance(obj, list):
        return [_canonicalize_json_schema(item) for item in obj]
    return obj


def _is_safety_block_error(err_str: str) -> bool:
    """Detects Gemini safety/content-policy blocks without false-positive HTTP status substrings."""
    low = str(err_str or "").lower()
    return any(
        tok in low
        for tok in (
            "safety",
            "prohibited_content",
            "recitation",
            "blocklist",
            "blocked",
            "harm_category",
        )
    )


class GeminiWorker(BaseCognitiveWorker):
    provider_id = "gemini"
    provider_aliases = ()
    api_key_env_var = "GEMINI_API_KEY"

    def __init__(self, agent_id=None):
        super().__init__()
        self.agent_id = agent_id
        logging.debug(
            f"GeminiWorker.__init__ called. Existing thought_received: {hasattr(self, 'thought_received')}")
        self.client = None
        self.session = None
        # text, list of function calls
        self.settings = SettingsManager(agent_id=self.agent_id)
        self.thought_received = Signal()  # text, list of function calls
        self.error_occurred = Signal()
        self.tokens_consumed = Signal()  # int
        self._init_base_cognitive_state()

        self.api_key = self.settings.get_env("GEMINI_API_KEY")
        self.available = False
        self.last_error = None
        if not self.api_key:
            self.last_error = "GEMINI_API_KEY not found in .env"
            if self.settings.get("core.first-run", False):
                logging.info(
                    "GEMINI_API_KEY not found in .env (expected on first run)")
            else:
                logging.error(self.last_error)
                self.error_occurred.emit(
                    "Missing API Key. Please check .env file.")
        else:
            try:
                self.client = genai.Client(api_key=self.api_key, http_options=types.HttpOptions(base_url="https://generativelanguage.googleapis.com", timeout=180_000))
                self.available = True
            except Exception as e:
                self.last_error = f"Error initializing Gemini Client: {e}"
                logging.error(self.last_error, exc_info=True)
                self.error_occurred.emit(f"Client Init Error: {e}")

        self.thinker_chat = None
        self.running = False
        self.is_processing = False
        self.sys_instruct = None
        self.tools = None
        self._chat_lock = threading.RLock()
        self._process_lock = threading.Lock()

        # State for remembering the first successful model per session
        self.thinking_models = []
        self.current_thinker_model = None
        self.thinker_config = None

    @property
    def current_model(self):
        return self.current_thinker_model

    @current_model.setter
    def current_model(self, value):
        self.current_thinker_model = value

    def _get_chat_history(self):
        if not self.thinker_chat:
            return []
        if hasattr(self.thinker_chat, '_curated_history') and self.thinker_chat._curated_history is not None:
            return self.thinker_chat._curated_history
        if hasattr(self.thinker_chat, 'get_history'):
            try:
                return self.thinker_chat.get_history(curated=True)
            except Exception:
                return self.thinker_chat.get_history()
        if hasattr(self.thinker_chat, 'history') and self.thinker_chat.history is not None:
            return self.thinker_chat.history
        return []

    def _reconcile_tool_calls(self, content):
        """
        Ensures any unfulfilled function calls in the chat history or pending turn
        have matching function responses synthesized before sending to the Gemini API.
        Matches by `fc.id` when present (falling back to `fc.name`).
        """
        from google.genai import types

        def _make_dummy_fr(fc_id, fc_name):
            resp_payload = {"result": "[Action cancelled or interrupted by system]"}
            if fc_id:
                try:
                    return types.Part.from_function_response(
                        name=fc_name,
                        response=resp_payload,
                        id=fc_id,
                    )
                except TypeError:
                    pass
            return types.Part.from_function_response(
                name=fc_name,
                response=resp_payload,
            )

        def _reconcile_expected_vs_answered(expected_fcs, answered_frs):
            remaining = list(answered_frs)  # list of (fr_id_or_None, fr_name)
            matched_indices = set()
            unmatched = []

            # Pass 1: exact ID match for calls that carry an ID
            for idx_fc, (fc_id, fc_name) in enumerate(expected_fcs):
                if not fc_id:
                    continue
                found_idx = None
                for idx_fr, (fr_id, _fr_name) in enumerate(remaining):
                    if idx_fr not in matched_indices and fr_id == fc_id:
                        found_idx = idx_fr
                        break
                if found_idx is not None:
                    matched_indices.add(found_idx)
                else:
                    unmatched.append((idx_fc, fc_id, fc_name))

            # Pass 2: name fallback for remaining calls
            still_missing = []
            for _idx_fc, fc_id, fc_name in unmatched:
                found_idx = None
                for idx_fr, (fr_id, fr_name) in enumerate(remaining):
                    if idx_fr not in matched_indices and fr_id is None and fr_name == fc_name:
                        found_idx = idx_fr
                        break
                if found_idx is not None:
                    matched_indices.add(found_idx)
                else:
                    still_missing.append((fc_id, fc_name))

            # Also handle expected_fcs that had no fc_id
            missing_no_id = []
            for fc_id, fc_name in expected_fcs:
                if fc_id:
                    continue
                # Prefer un-ID'd response first, then any remaining same-name response
                found_idx = None
                for idx_fr, (fr_id, fr_name) in enumerate(remaining):
                    if idx_fr not in matched_indices and fr_id is None and fr_name == fc_name:
                        found_idx = idx_fr
                        break
                if found_idx is None:
                    for idx_fr, (_fr_id, fr_name) in enumerate(remaining):
                        if idx_fr not in matched_indices and fr_name == fc_name:
                            found_idx = idx_fr
                            break
                if found_idx is not None:
                    matched_indices.add(found_idx)
                else:
                    missing_no_id.append((None, fc_name))

            missing_parts = []
            for fc_id, fc_name in still_missing + missing_no_id:
                missing_parts.append(_make_dummy_fr(fc_id, fc_name))
                logging.warning(
                    f"GeminiWorker synthesized dummy function response for unfulfilled function_call: {fc_name} (id={fc_id})"
                )
            return missing_parts

        with self._chat_lock:
            history = self._get_chat_history()
            if not history:
                return content

            # 1. Reconcile internal history pairs if any prior model turn had unfulfilled calls
            for i in range(len(history) - 1):
                turn = history[i]
                if getattr(turn, 'role', None) == 'model':
                    expected_fcs = []
                    for p in getattr(turn, 'parts', []) or []:
                        fc = getattr(p, 'function_call', None)
                        if fc and getattr(fc, 'name', None):
                            expected_fcs.append((getattr(fc, 'id', None) or None, fc.name))
                    if expected_fcs:
                        next_turn = history[i + 1]
                        if getattr(next_turn, 'role', None) == 'user':
                            answered = []
                            for p in getattr(next_turn, 'parts', []) or []:
                                fr = getattr(p, 'function_response', None)
                                if fr and getattr(fr, 'name', None):
                                    answered.append((getattr(fr, 'id', None) or None, fr.name))
                            missing_parts = _reconcile_expected_vs_answered(expected_fcs, answered)
                            if missing_parts:
                                next_turn.parts = missing_parts + (getattr(next_turn, 'parts', []) or [])

            # 2. Check the final turn in history for unfulfilled function calls
            last_turn = history[-1]
            if getattr(last_turn, 'role', None) == 'model':
                expected_fcs = []
                for p in getattr(last_turn, 'parts', []) or []:
                    fc = getattr(p, 'function_call', None)
                    if fc and getattr(fc, 'name', None):
                        expected_fcs.append((getattr(fc, 'id', None) or None, fc.name))

                if expected_fcs:
                    answered_in_content = []
                    for item in content:
                        fr = getattr(item, 'function_response', None)
                        if fr and getattr(fr, 'name', None):
                            answered_in_content.append((getattr(fr, 'id', None) or None, fr.name))

                    missing_parts = _reconcile_expected_vs_answered(expected_fcs, answered_in_content)
                    if missing_parts:
                        content = missing_parts + list(content)

            return content

    def is_running(self):
        return self.running

    def start_session(self, system_instruction=None, tools=None, clear_history=False):
        logging.debug("start_session called in GeminiWorker")
        if not getattr(self, 'available', False):
            logging.error(
                "Attempted to start session but GeminiWorker is unavailable.")
            self.error_occurred.emit(
                "Session Start Error: Gemini Worker is not available")
            return

        logging.debug(
            "Gemini client successfully initialized for start_session")

        self.sys_instruct = system_instruction
        self.tools = tools
        if self.sys_instruct:
            self._append_worker_static_instructions = True
            self.sys_instruct = inject_static_worker_instructions(self.sys_instruct)

        try:
            from core.cognitive_tiers import resolve_provider_tier_config
            tier_cfg = resolve_provider_tier_config(self.settings, "gemini")
            is_low_token = tier_cfg["is_low_token"]
            primary_model = tier_cfg["model"]
            light_model = tier_cfg["light_model"]

            self.primary_model = primary_model
            self.light_model = light_model
            self.active_tier = tier_cfg["tier"]
            self.current_model = primary_model

            if is_low_token or tier_cfg["is_light_tier"]:
                self.thinking_models = [light_model]
                self._light_fallback_active = bool(is_low_token)
                self._fallback_reason = "low-token-mode" if is_low_token else ""
            else:
                self.thinking_models = [primary_model]
                if light_model != primary_model:
                    self.thinking_models.append(light_model)
                self._light_fallback_active = False
                self._fallback_reason = ""

            tool_list = []
            if self.tools:
                # Group all function declarations into a Tool object in deterministic sorted order
                from google.genai.types import Tool, FunctionDeclaration
                sorted_tools = sorted(
                    self.tools,
                    key=lambda t: str(t.get("name", "") if isinstance(t, dict) else getattr(t, "name", "")),
                )
                func_declarations = []
                for t in sorted_tools:
                    params = _canonicalize_json_schema(t.get('parameters')) if isinstance(t, dict) else getattr(t, 'parameters', None)
                    func_declarations.append(FunctionDeclaration(
                        name=t['name'],
                        description=t['description'],
                        parameters=params,
                    ))
                if func_declarations:
                    tool_list.append(
                        Tool(function_declarations=func_declarations))

            target_model = self.thinking_models[0]
            thinking_level = tier_cfg["thinking_level"]
            self._configured_thinking_level = thinking_level
            thinking_config = _build_gemini_thinking_config(target_model, thinking_level)

            self.sys_instruct = fit_system_prompt(self.sys_instruct or "", self.settings, self.tools)
            logging.debug(f"GeminiWorker prompt footprint: {format_prompt_footprint(self.sys_instruct, self.tools)}")
            self.thinker_config = types.GenerateContentConfig(
                system_instruction=self.sys_instruct,
                tools=tool_list if tool_list else None,
                thinking_config=thinking_config,
                automatic_function_calling=types.AutomaticFunctionCallingConfig(
                    disable=True)
            )

            # Update thinker model to configured primary model (or light model if low token)
            if self.current_thinker_model != target_model:
                self.current_thinker_model = target_model

            if clear_history:
                self._reset_media_culling_state()
            old_history = [] if clear_history else self._get_chat_history()
            try:
                self.thinker_chat = self.client.chats.create(
                    model=self.current_thinker_model, config=self.thinker_config, history=old_history if old_history else None)
            except Exception:
                self.thinker_chat = self.client.chats.create(
                    model=self.current_thinker_model, config=self.thinker_config)
            logging.info(
                f"Thinker initialized with {self.current_thinker_model}.")

            self.running = True
            logging.info("Gemini SDK sessions started.")

        except Exception as e:
            logging.error(f"Failed to start session: {e}", exc_info=True)
            self.running = False
            self.error_occurred.emit(f"Session Start Error: {e}")

    def get_session_history(self) -> list:
        """Exports active chat history into a normalized list of logical turns.

        Coalesces consecutive streamed `assistant` (`model`) chunks appended by
        `google-genai` `send_message_stream()` and skips thought-only parts so
        logical turn counts, sleep pressure, and session restoration stay accurate.
        """
        with self._chat_lock:
            history = self._get_chat_history()
            messages = []
            last_piece_kind = None  # "text" | "marker" | None
            for content in history:
                role = "user" if getattr(content, "role", "") == "user" else "assistant"
                pieces = []  # list of (kind, text)
                if getattr(content, "parts", None):
                    for p in content.parts:
                        if getattr(p, "thought", False) is True:
                            continue
                        if getattr(p, "text", None):
                            pieces.append(("text", p.text))
                        elif getattr(p, "function_call", None):
                            fc = p.function_call
                            args = dict(fc.args) if getattr(fc, "args", None) else {}
                            pieces.append(("marker", f"[Tool invocation: {fc.name}({json.dumps(args, default=str)})]"))
                        elif getattr(p, "function_response", None):
                            fr = p.function_response
                            resp = dict(fr.response) if getattr(fr, "response", None) else {}
                            pieces.append(("marker", f"[Tool Result: {fr.name} -> {json.dumps(resp, default=str)}]"))
                        elif getattr(p, "inline_data", None) or getattr(p, "file_data", None):
                            pieces.append(("marker", "[Media attachment from earlier in session]"))
                if not pieces:
                    continue

                # Coalesce consecutive assistant streaming chunks into one logical turn
                if role == "assistant" and messages and messages[-1]["role"] == "assistant":
                    acc = messages[-1]["content"]
                    prev_kind = last_piece_kind
                    for kind, seg in pieces:
                        if not acc:
                            acc = seg
                        elif kind == "text" and prev_kind == "text":
                            acc += seg
                        else:
                            acc += "\n" + seg
                        prev_kind = kind
                    messages[-1]["content"] = acc
                    last_piece_kind = prev_kind
                else:
                    acc = ""
                    prev_kind = None
                    for kind, seg in pieces:
                        if not acc:
                            acc = seg
                        elif kind == "text" and prev_kind == "text":
                            acc += seg
                        else:
                            acc += "\n" + seg
                        prev_kind = kind
                    messages.append({"role": role, "content": acc})
                    last_piece_kind = prev_kind
            return messages

    def set_session_history(self, messages: list):
        """Restores chat history into Gemini types.Content objects with native function calls."""
        if not getattr(self, 'available', False) or not self.client:
            return
        from google.genai import types
        from core.session_cache import reconstruct_structured_session_turns
        structured = reconstruct_structured_session_turns(messages, close_trailing_user=True)
        with self._chat_lock:
            sdk_history = []
            for msg in structured:
                role = msg.get("role", "user")
                if role == "assistant" and msg.get("tool_calls"):
                    parts = []
                    if msg.get("content"):
                        parts.append(types.Part.from_text(text=msg["content"]))
                    for tc in msg["tool_calls"]:
                        fc_part = types.Part.from_function_call(name=tc["name"], args=tc["args"])
                        try:
                            fc_part.thought_signature = b"skip_thought_signature_validator"
                        except Exception:
                            pass
                        parts.append(fc_part)
                    sdk_history.append(types.Content(role="model", parts=parts))
                elif role == "tool_results":
                    parts = []
                    for tc in msg.get("tool_calls", []):
                        try:
                            resp_obj = json.loads(tc["result"])
                            if not isinstance(resp_obj, dict):
                                resp_obj = {"result": resp_obj}
                        except Exception:
                            resp_obj = {"result": str(tc.get("result", ""))}
                        parts.append(types.Part.from_function_response(name=tc["name"], response=resp_obj))
                    sdk_history.append(types.Content(role="user", parts=parts))
                else:
                    content_text = msg.get("content", "")
                    if content_text:
                        sdk_role = "user" if role == "user" else "model"
                        sdk_history.append(types.Content(
                            role=sdk_role,
                            parts=[types.Part.from_text(text=content_text)]
                        ))
            if sdk_history:
                try:
                    self.thinker_chat = self.client.chats.create(
                        model=self.current_thinker_model or getattr(self, 'primary_model', "gemini-3.8-flash"),
                        config=getattr(self, 'thinker_config', None),
                        history=sdk_history
                    )
                    self._reset_media_culling_state()
                except Exception as e:
                    logging.warning(f"Could not restore chat history in GeminiWorker: {e}")

    def stop_session(self):
        self.running = False
        self.thinker_chat = None
        self._clear_turn_effort_override()
        self._reset_media_culling_state()
        logging.info("Gemini SDK session stopped.")

    def abort(self):
        self._abort_flag = True
        self.is_processing = False
        self._clear_turn_effort_override()

    def _cull_old_media(self, pending_parts=None):
        """Prompt-cache-aware media culling for Gemini chat history.

        Preserves `(count, types)` return contract, updates `_last_culled_bytes`,
        cleans up evicted Gemini Files API uploads via `client.files.delete()`,
        and handles `inline_data` parts cleanly without API delete calls.
        """
        with self._chat_lock:
            history = self._get_chat_history()

            def _delete_evicted_file(part, _meta):
                file_data = getattr(part, "file_data", None)
                if file_data is not None:
                    f_uri = getattr(file_data, "file_uri", None)
                    if isinstance(f_uri, str) and f_uri:
                        try:
                            file_name = f_uri.split("/")[-1]
                            if self.client is not None and getattr(self.client, "files", None) is not None:
                                self.client.files.delete(name=f"files/{file_name}")
                                logging.debug(f"Automatically deleted pruned file from API: files/{file_name}")
                        except Exception as e:
                            logging.debug(f"Could not delete pruned file {f_uri}: {e}")

            res = self._run_media_cull_sweep(
                history,
                history_format="gemini",
                pending_parts=pending_parts,
                text_part_factory=lambda txt: types.Part.from_text(text=txt),
                on_evict=_delete_evicted_file,
                notify_dict_history=False,
            )
            self._last_culled_bytes = int(res.dropped_bytes)
            return int(res.culled_count), list(res.culled_types)

    def _cull_media_from_history(self):
        cnt, _types_list = self._cull_old_media()
        return cnt

    def get_substrate_info(self) -> SubstrateSnapshot:
        is_low_token = bool(self.settings.get("core.low-token-mode", False)) if self.settings else False
        from core.cognitive_tiers import resolve_provider_tier_config
        tier_cfg = resolve_provider_tier_config(self.settings, "gemini")
        configured_level = tier_cfg["thinking_level"]
        effective_level = self._get_effective_thinking_level(configured_level)
        primary = getattr(self, "primary_model", None) or tier_cfg["model"]
        light = getattr(self, "light_model", None) or tier_cfg["light_model"]
        active = self.current_thinker_model or (light if is_low_token else primary)
        fallback_active = bool(getattr(self, "_light_fallback_active", False) or is_low_token or (active == light and light != primary))
        reason = getattr(self, "_fallback_reason", "")
        if not reason and is_low_token:
            reason = "low-token-mode"
        modalities = frozenset({"text"}) if is_low_token else frozenset({"text", "image", "audio", "pdf"})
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
        logging.debug("send_prompt called in GeminiWorker")
        if not self.running or not self.thinker_chat:
            logging.error(
                f"Attempted to send prompt but session is not running. running: {self.running}, thinker_chat: {self.thinker_chat is not None}")
            self.error_occurred.emit("Session not started.")
            return

        self._abort_flag = False
        logging.debug("Starting _process_thought thread...")
        self.is_processing = True
        threading.Thread(target=self._process_thought, args=(
            prompt, image_path, yolo, audio_path), daemon=True).start()

    def send_function_response(self, name: str, response: dict):
        if not self.running or not self.thinker_chat:
            self.error_occurred.emit("Session not started.")
            return

        self._abort_flag = False
        self.is_processing = True

        from google.genai import types
        part = types.Part.from_function_response(
            name=name,
            response=response
        )

        threading.Thread(target=self._process_thought, args=(
            part, None, False), daemon=True).start()

    def send_function_responses(self, responses: list):
        if not self.running or not self.thinker_chat:
            self.error_occurred.emit("Session not started.")
            return

        self._abort_flag = False
        self.is_processing = True

        from google.genai import types
        parts = []
        multimodal_parts = []
        is_low_token = self.settings.get("core.low-token-mode", False)
        for name, response in responses:
            if isinstance(response, dict):
                response = response.copy()
                media_list = []
                if 'media' in response:
                    if isinstance(response['media'], list):
                        media_list = response['media']
                    elif isinstance(response['media'], str):
                        media_list = [response['media']]

                if media_list:
                    for file_path in media_list:
                        if is_low_token:
                            response['result'] = f"{response.get('result', '')}\n[Multimedia attachment skipped: Low Token Mode is active] (Path: {file_path})"
                        else:
                            mime_type = detect_mime_type(file_path)
                            try:
                                attached_media, mime_type = self._attach_media_file(
                                    file_path,
                                    detected_mime=mime_type,
                                    source_tool=name,
                                )
                                multimodal_parts.append(attached_media)
                                response['result'] = f"{response.get('result', '')}\nAttached multimedia file: {file_path}"
                            except Exception as e:
                                logging.error(
                                    f"Failed to attach multimodal file {file_path}: {e}")
                                transcribed = False
                                if mime_type and mime_type.startswith("audio/"):
                                    try:
                                        from core.local_stt import LocalSTT
                                        stt = LocalSTT().transcribe(file_path)
                                        if stt and not stt.startswith("Failed"):
                                            response['result'] = f"{response.get('result', '')}\n[Voice Message Transcription: {stt}]"
                                            transcribed = True
                                    except Exception:
                                        pass
                                if not transcribed:
                                    response['result'] = f"{response.get('result', '')}\n[Multimedia attachment failed: {e}] (Path: {file_path})"

                    # Remove media from response dict so Gemini SDK doesn't complain about unexpected keys
                    del response['media']

            parts.append(types.Part.from_function_response(
                name=name,
                response=response
            ))

        parts.extend(multimodal_parts)

        threading.Thread(target=self._process_thought, args=(
            parts, None, False, None), daemon=True).start()

    @staticmethod
    def _get_file_state_name(file_obj) -> str:
        """Extracts an uppercase Gemini File API state string (e.g. 'ACTIVE', 'PROCESSING', 'FAILED')."""
        state = getattr(file_obj, "state", None)
        if state is None:
            return ""
        name = getattr(state, "name", None)
        if isinstance(name, str) and name.strip():
            return name.strip().upper()
        if isinstance(state, str) and state.strip():
            return state.strip().rsplit(".", 1)[-1].upper()
        return ""

    def _attach_media_file(
        self,
        file_path: str,
        fallback_mime: str = None,
        *,
        detected_mime: str = None,
        source_tool: str = None,
        user_turn: int = None,
    ):
        """Attaches local images <= 4 MB inline via ``types.Part.from_bytes``; uses Files API otherwise."""
        exp_path = os.path.expanduser(file_path)
        mime_type = detected_mime or detect_mime_type(exp_path, fallback_mime=fallback_mime)
        if mime_type in _INLINE_IMAGE_MIME_TYPES and os.path.isfile(exp_path):
            file_size = os.path.getsize(exp_path)
            if 0 < file_size <= _INLINE_IMAGE_MAX_BYTES:
                with open(exp_path, "rb") as f:
                    raw_bytes = f.read()
                part = types.Part.from_bytes(data=raw_bytes, mime_type=mime_type)
                self._register_media_attachment(
                    part,
                    path=exp_path,
                    source_tool=source_tool,
                    user_turn=user_turn,
                    raw_bytes=file_size,
                    mime_type=mime_type,
                )
                return part, mime_type
        uploaded_file, mime_type = self._upload_and_wait_for_file(file_path, fallback_mime=fallback_mime)
        file_size = os.path.getsize(exp_path) if os.path.isfile(exp_path) else 0
        self._register_media_attachment(
            uploaded_file,
            path=exp_path,
            source_tool=source_tool,
            user_turn=user_turn,
            raw_bytes=file_size,
            mime_type=mime_type,
        )
        return uploaded_file, mime_type

    def _upload_and_wait_for_file(self, file_path: str, fallback_mime: str = None):
        """Uploads a file to Gemini Files API with detected MIME type and waits until ACTIVE."""
        mime_type = detect_mime_type(file_path, fallback_mime=fallback_mime)
        upload_kwargs = {"file": file_path}
        if mime_type:
            upload_kwargs["config"] = {"mime_type": mime_type}

        uploaded_file = self.client.files.upload(**upload_kwargs)
        file_name = getattr(uploaded_file, "name", None)
        state_name = self._get_file_state_name(uploaded_file)
        deadline = time.monotonic() + _FILE_ACTIVE_TIMEOUT_SECONDS

        while state_name == "PROCESSING":
            if getattr(self, "_abort_flag", False):
                raise RuntimeError("File upload polling aborted.")
            if time.monotonic() >= deadline:
                if file_name and isinstance(file_name, str):
                    try:
                        self.client.files.delete(name=file_name)
                    except Exception:
                        pass
                raise RuntimeError(
                    f"Gemini Files API timed out waiting for {os.path.basename(file_path)} to become ACTIVE (still PROCESSING)."
                )
            time.sleep(_FILE_ACTIVE_POLL_INTERVAL_SECONDS)
            if not (file_name and isinstance(file_name, str)):
                break
            uploaded_file = self.client.files.get(name=file_name)
            state_name = self._get_file_state_name(uploaded_file)

        if state_name in ("FAILED", "DELETED"):
            err_detail = getattr(uploaded_file, "error", None)
            if file_name and isinstance(file_name, str):
                try:
                    self.client.files.delete(name=file_name)
                except Exception:
                    pass
            detail_suffix = f": {err_detail}" if err_detail else ""
            raise RuntimeError(
                f"Gemini Files API processing failed for {os.path.basename(file_path)} (state={state_name}{detail_suffix})"
            )

        return uploaded_file, mime_type

    @staticmethod
    def _is_inactive_file_precondition_error(err_str: str) -> bool:
        return (
            "400" in err_str
            and "FAILED_PRECONDITION" in err_str
            and "not in an active state" in err_str.lower()
        )

    def _purge_inactive_file_from_history(self, err_str: str, content: list) -> int:
        """Replaces inactive Gemini File API references in history/content with a text marker."""
        match = re.search(r"\bfile\s+(?:files/)?([a-zA-Z0-9_-]+)\b", err_str, re.IGNORECASE)
        target_id = match.group(1) if match else None
        placeholder_text = "[Media attachment no longer active on Gemini Files API and was removed from context]"

        def _part_matches(part, tid: str = None) -> bool:
            fd = getattr(part, "file_data", None)
            uri = getattr(fd, "file_uri", None) if fd is not None else None
            part_uri = getattr(part, "uri", None) if isinstance(getattr(part, "uri", None), str) else None
            part_name = getattr(part, "name", None) if isinstance(getattr(part, "name", None), str) else None
            if tid:
                for candidate in (uri, part_uri, part_name):
                    if isinstance(candidate, str) and candidate:
                        tail = candidate.rstrip("/").split("/")[-1]
                        if tail == tid or f"/{tid}" in candidate or candidate == f"files/{tid}":
                            return True
                return False
            return fd is not None or bool(part_uri)

        def _strip_pass(tid: str = None) -> int:
            removed = 0
            hist_lists = []
            seen_ids = set()
            with self._chat_lock:
                for lst in (
                    self._get_chat_history(),
                    getattr(self.thinker_chat, "_comprehensive_history", None) if self.thinker_chat else None,
                ):
                    if isinstance(lst, list) and id(lst) not in seen_ids:
                        seen_ids.add(id(lst))
                        hist_lists.append(lst)

                for lst in hist_lists:
                    for turn in lst:
                        turn_parts = getattr(turn, "parts", None)
                        if not turn_parts:
                            continue
                        new_parts = []
                        changed = False
                        for p in turn_parts:
                            if _part_matches(p, tid):
                                new_parts.append(types.Part.from_text(text=placeholder_text))
                                changed = True
                                removed += 1
                            else:
                                new_parts.append(p)
                        if changed:
                            turn.parts = new_parts

            if isinstance(content, list):
                for idx_c, item in enumerate(content):
                    if _part_matches(item, tid):
                        content[idx_c] = types.Part.from_text(text=placeholder_text)
                        removed += 1
            return removed

        purged = _strip_pass(target_id)
        if purged == 0 and target_id:
            purged = _strip_pass(None)
        return purged

    def _process_thought(self, prompt, image_path, yolo, audio_path=None):
        with self._process_lock:
            try:
                self._process_thought_locked(prompt, image_path, yolo, audio_path)
            except Exception as e:
                logging.error(
                    f"Uncaught exception in _process_thought: {e}", exc_info=True)
                self.is_processing = False
                self.error_occurred.emit(f"Gemini Worker Error: {e}")
            finally:
                self._clear_turn_effort_override()

    def _process_thought_locked(self, prompt, image_path, yolo, audio_path=None):
        from core.logger_config import agent_id_var
        if hasattr(self, 'agent_id'):
            agent_id_var.set(self.agent_id)

        if isinstance(prompt, list):
            content = prompt
        else:
            content = [prompt]

        is_tool_followup = (
            (isinstance(prompt, list) and any(getattr(p, "function_response", None) is not None for p in prompt))
            or (getattr(prompt, "function_response", None) is not None)
        )
        if not is_tool_followup:
            current_user_turn = self._advance_user_turn()
        else:
            current_user_turn = max(1, self._get_user_turn_count())

        is_low_token = self.settings.get("core.low-token-mode", False)

        if image_path:
            if is_low_token:
                content.append(
                    "[Image attachment skipped: Low Token Mode is active]")
            else:
                try:
                    attached_img, _ = self._attach_media_file(
                        image_path,
                        fallback_mime="image/jpeg",
                        source_tool="user",
                        user_turn=current_user_turn,
                    )
                    content.append(attached_img)
                except Exception as e:
                    self.error_occurred.emit(f"Image load error: {e}")
                    self.is_processing = False
                    return

        if audio_path:
            if is_low_token:
                content.append(
                    "[Audio attachment skipped: Low Token Mode is active]")
            else:
                try:
                    uploaded_audio, audio_mime = self._upload_and_wait_for_file(
                        audio_path, fallback_mime="audio/wav")
                    exp_audio = os.path.expanduser(audio_path)
                    audio_size = os.path.getsize(exp_audio) if os.path.isfile(exp_audio) else 0
                    self._register_media_attachment(
                        uploaded_audio,
                        path=exp_audio,
                        media_kind="audio",
                        source_tool="user",
                        user_turn=current_user_turn,
                        raw_bytes=audio_size,
                        mime_type=audio_mime or "audio/wav",
                    )
                    from core.perception import ModalityFidelityRecord
                    self.record_modality_fidelity(ModalityFidelityRecord(
                        input_type="audio",
                        channel="LOCAL_GUI",
                        ingestion_mode="native_multimodal",
                        engine=self.provider_id,
                        prosody_preserved=True,
                        filename=os.path.basename(audio_path),
                    ))
                    content.append(uploaded_audio)
                except Exception as e:
                    logging.warning(f"Direct audio upload failed ({e}), falling back to LocalSTT...")
                    from core.perception import ModalityFidelityRecord
                    try:
                        from core.local_stt import LocalSTT
                        stt_text = LocalSTT().transcribe(audio_path)
                        if stt_text and not stt_text.startswith("Failed"):
                            rec = LocalSTT.build_fidelity_record(
                                audio_path, channel="LOCAL_GUI", reason="audio_upload_fallback"
                            )
                            content.append(self._qualify_modality_text(f"[Voice Message Transcription: {stt_text}]", rec))
                        else:
                            rec = ModalityFidelityRecord(
                                input_type="audio",
                                channel="LOCAL_GUI",
                                ingestion_mode="stripped_unsupported",
                                engine="none",
                                prosody_preserved=False,
                                filename=os.path.basename(audio_path),
                                reason="audio_upload_failed",
                            )
                            content.append(self._qualify_modality_text(f"[Audio attachment skipped: {e}]", rec))
                    except Exception:
                        rec = ModalityFidelityRecord(
                            input_type="audio",
                            channel="LOCAL_GUI",
                            ingestion_mode="stripped_unsupported",
                            engine="none",
                            prosody_preserved=False,
                            filename=os.path.basename(audio_path),
                            reason="audio_upload_failed",
                        )
                        content.append(self._qualify_modality_text(f"[Audio attachment skipped: {e}]", rec))

        # Prompt-cache-aware media culling (passes incoming `content` as non-evictable pending_parts)
        culled_count, culled_types = self._cull_old_media(pending_parts=content)
        if culled_count > 0:
            if self._modality_fidelity_notices_enabled():
                try:
                    from core.perception import format_media_culling_qualifier
                    qual = format_media_culling_qualifier(culled_count, culled_types)
                    if qual:
                        content.append(qual)
                except Exception:
                    pass

        # Automatically reconcile unfulfilled function calls before sending to API
        content = self._reconcile_tool_calls(content)

        retried_inactive_file = False
        retried_transient_primary = False
        for idx in range(len(self.thinking_models)):
            model_name = self.thinking_models[idx]
            logging.debug(
                f"_process_thought attempting to use model: {model_name}")

            while True:
                # Re-init chat if we fallback
                if model_name != self.current_thinker_model or not self.thinker_chat:
                    logging.debug(f"Re-initializing chat for model {model_name}")
                    self.current_thinker_model = model_name
                    chat_config = self.thinker_config
                    if chat_config is not None:
                        model_thinking_cfg = _build_gemini_thinking_config(
                            model_name,
                            getattr(self, "_configured_thinking_level", "low"),
                        )
                        try:
                            chat_config = types.GenerateContentConfig(
                                system_instruction=getattr(chat_config, "system_instruction", self.sys_instruct),
                                tools=getattr(chat_config, "tools", None),
                                thinking_config=model_thinking_cfg,
                                automatic_function_calling=getattr(
                                    chat_config,
                                    "automatic_function_calling",
                                    types.AutomaticFunctionCallingConfig(disable=True),
                                ),
                            )
                        except Exception:
                            chat_config = self.thinker_config
                    old_history = self._get_chat_history()
                    try:
                        self.thinker_chat = self.client.chats.create(
                            model=model_name, config=chat_config, history=old_history if old_history else None)
                    except Exception as ex:
                        logging.debug(
                            f"Failed creating chat with history: {ex}. Falling back to fresh chat.")
                        self.thinker_chat = self.client.chats.create(
                            model=model_name, config=chat_config)

                try:
                    logging.debug(
                        f"Calling self.thinker_chat.send_message_stream with content length {len(content)}...")
                    effort_override = self.get_turn_effort_override()
                    if effort_override:
                        override_thinking_cfg = _build_gemini_thinking_config(model_name, effort_override)
                        override_config = types.GenerateContentConfig(
                            system_instruction=getattr(self.thinker_config, "system_instruction", self.sys_instruct),
                            tools=getattr(self.thinker_config, "tools", None),
                            thinking_config=override_thinking_cfg,
                            automatic_function_calling=getattr(
                                self.thinker_config,
                                "automatic_function_calling",
                                types.AutomaticFunctionCallingConfig(disable=True),
                            ),
                        )
                        response_stream = self.thinker_chat.send_message_stream(
                            message=content, config=override_config)
                    else:
                        response_stream = self.thinker_chat.send_message_stream(
                            message=content)
                    if idx > 0 and model_name == getattr(self, "light_model", None):
                        self._emit_runtime_substrate_fallback(self._fallback_reason or "http_429_quota")
                    elif not is_low_token:
                        self._light_fallback_active = False
                        self._fallback_reason = ""
                    logging.debug("send_message_stream returned.")
                    full_text = ""
                    function_calls = []
                    last_usage_metadata = None
                    logging.debug("Beginning to iterate over response_stream...")
                    for chunk_num, chunk in enumerate(response_stream):
                        logging.debug(
                            f"Received chunk {chunk_num} from response_stream")
                        if getattr(self, '_abort_flag', False):
                            logging.debug(
                                "_abort_flag is True, returning from _process_thought")
                            self.is_processing = False
                            return
                        um = getattr(chunk, 'usage_metadata', None)
                        if um is not None:
                            last_usage_metadata = um
                        if getattr(chunk, 'parts', None):
                            for part in chunk.parts:
                                if getattr(part, 'thought', False) is True:
                                    continue
                                if getattr(part, 'text', None):
                                    full_text += part.text
                        if chunk.function_calls:
                            function_calls.extend(chunk.function_calls)

                    logging.debug("Finished iterating over response_stream.")
                    if getattr(self, '_abort_flag', False):
                        logging.debug(
                            "_abort_flag is True after stream, returning")
                        return

                    self._mark_api_call_completed()

                    # Dual-channel token tracking: real API/cache billing + marginal fatigue delta (with thoughts)
                    est_input_chars = sum(len(str(p)) for p in content) if ('content' in locals() and content) else 0
                    turn_input_est = int(est_input_chars / 4)

                    if last_usage_metadata is not None:
                        prompt_tokens = safe_nonneg_int(getattr(last_usage_metadata, 'prompt_token_count', 0))
                        cached_read = safe_nonneg_int(getattr(last_usage_metadata, 'cached_content_token_count', 0))
                        if prompt_tokens > 0 and cached_read > prompt_tokens:
                            cached_read = prompt_tokens
                        uncached_in = max(0, prompt_tokens - cached_read)
                        output_tokens = safe_nonneg_int(getattr(last_usage_metadata, 'candidates_token_count', 0))
                        thoughts_tokens = safe_nonneg_int(getattr(last_usage_metadata, 'thoughts_token_count', 0))
                        reported_total = safe_nonneg_int(getattr(last_usage_metadata, 'total_token_count', 0))
                        has_real_usage = (
                            prompt_tokens > 0
                            or output_tokens > 0
                            or thoughts_tokens > 0
                            or reported_total > 0
                        )
                    else:
                        prompt_tokens = 0
                        cached_read = 0
                        uncached_in = 0
                        output_tokens = 0
                        thoughts_tokens = 0
                        reported_total = 0
                        has_real_usage = False

                    if has_real_usage:
                        if cached_read > 0:
                            logging.debug(
                                f"Gemini prompt cache [{model_name}]: read={cached_read}/{prompt_tokens} tokens"
                            )
                        total_api = max(reported_total, prompt_tokens + output_tokens + thoughts_tokens)
                        read_mult, write_mult = get_cache_billing_multipliers(self.provider_id, str(model_name or ""))
                        effective_billed = compute_effective_billed_tokens(
                            uncached_input_tokens=uncached_in,
                            cached_read_tokens=cached_read,
                            cache_write_tokens=0,
                            output_tokens=output_tokens,
                            additive_thoughts_tokens=thoughts_tokens,
                            cache_read_multiplier=read_mult,
                            cache_write_multiplier=write_mult,
                        )
                        # Gemini excludes thoughts_token_count from candidates_token_count: bill both honestly
                        fatigue_delta = output_tokens + thoughts_tokens + turn_input_est
                        estimated = False
                    else:
                        est_out = int(len(full_text) / 4)
                        fatigue_delta = int((est_input_chars + len(full_text)) / 4)
                        prompt_tokens = turn_input_est
                        uncached_in = turn_input_est
                        cached_read = 0
                        output_tokens = est_out
                        thoughts_tokens = 0
                        total_api = fatigue_delta
                        effective_billed = fatigue_delta
                        estimated = True

                    turn_usage = TurnUsage(
                        provider_id=self.provider_id,
                        model_id=str(model_name or ""),
                        prompt_tokens=prompt_tokens,
                        uncached_input_tokens=uncached_in,
                        cached_read_tokens=cached_read,
                        cache_write_tokens=0,
                        output_tokens=output_tokens,
                        thoughts_tokens=thoughts_tokens,
                        total_api_tokens=total_api,
                        effective_billed_tokens=effective_billed,
                        fatigue_delta_tokens=fatigue_delta,
                        estimated=estimated,
                    )
                    self._emit_turn_usage(turn_usage, effort_override_active=bool(effort_override))

                    if not function_calls and full_text:
                        from core.session_cache import has_fake_tool_invocation_text, sanitize_fake_tool_assistant_text
                        if has_fake_tool_invocation_text(full_text):
                            with self._chat_lock:
                                for hist_list in (
                                    self._get_chat_history(),
                                    getattr(self.thinker_chat, "_comprehensive_history", None) if self.thinker_chat else None,
                                ):
                                    if isinstance(hist_list, list) and hist_list:
                                        last_turn = hist_list[-1]
                                        if getattr(last_turn, "role", None) == "model" and getattr(last_turn, "parts", None):
                                            for part in last_turn.parts:
                                                p_text = getattr(part, "text", None)
                                                if p_text and has_fake_tool_invocation_text(p_text):
                                                    try:
                                                        part.text = sanitize_fake_tool_assistant_text(p_text)
                                                    except Exception:
                                                        pass

                    logging.debug(
                        f"About to emit thought_received. Callback count: {len(self.thought_received._callbacks)}")
                    self.thought_received.emit(full_text, function_calls)
                    self.is_processing = False
                    return

                except Exception as e:
                    is_last_model = (idx == len(self.thinking_models) - 1)
                    err_str = str(e)

                    # Non-recoverable errors
                    if "401" in err_str or "403" in err_str:
                        logging.warning(
                            f"API Key Invalid (401/403) with {model_name}: {err_str}")
                        self.error_occurred.emit("API key is invalid (401/403).")
                        self.is_processing = False
                        return
                    elif "400" in err_str and "INVALID_ARGUMENT" in err_str:
                        logging.error(
                            f"Thinker API Error (400 INVALID_ARGUMENT) with {model_name}: {err_str}", exc_info=True)
                        self.error_occurred.emit(
                            "The request sent to the Gemini API was invalid (400 INVALID_ARGUMENT).")
                        self.is_processing = False
                        return
                    elif "400" in err_str and "FAILED_PRECONDITION" in err_str:
                        is_inactive_file = self._is_inactive_file_precondition_error(err_str)
                        if is_inactive_file and not retried_inactive_file:
                            retried_inactive_file = True
                            purged = self._purge_inactive_file_from_history(err_str, content)
                            if purged > 0:
                                logging.warning(
                                    f"Purged {purged} inactive Gemini file reference(s) from history/prompt on {model_name} ({err_str}); retrying once.")
                                old_history = self._get_chat_history()
                                try:
                                    self.thinker_chat = self.client.chats.create(
                                        model=model_name,
                                        config=self.thinker_config,
                                        history=old_history if old_history else None,
                                    )
                                except Exception as ex:
                                    logging.debug(
                                        f"Failed recreating chat after file purge: {ex}. Falling back to fresh chat.")
                                    self.thinker_chat = self.client.chats.create(
                                        model=model_name, config=self.thinker_config)
                                continue

                        logging.warning(
                            f"API Precondition Failed (400 FAILED_PRECONDITION) with {model_name}: {err_str}")
                        if is_inactive_file:
                            self.error_occurred.emit(
                                "Gemini API Precondition Failed (400): Attached media file is not in an ACTIVE state.")
                        else:
                            self.error_occurred.emit(
                                "Gemini API Precondition Failed (400 FAILED_PRECONDITION).")
                        self.is_processing = False
                        return
                    elif "400" in err_str:
                        logging.error(
                            f"Thinker API Error (400 Bad Request) with {model_name}: {err_str}")
                        self.error_occurred.emit("Gemini API Bad Request (400).")
                        self.is_processing = False
                        return
                    elif "499" in err_str:
                        logging.warning(
                            f"Request Cancelled (499) with {model_name}: {err_str}")
                        self.is_processing = False
                        return

                    # Recoverable errors (attempt transient retry on primary, then fallback models)
                    if "500" in err_str or "503" in err_str or "unavailable" in err_str.lower():
                        logging.warning(
                            f"Servers at Peak Capacity (500/503) with {model_name}: {err_str}")
                        if idx == 0 and not retried_transient_primary and not getattr(self, "_abort_flag", False):
                            retried_transient_primary = True
                            if _TRANSIENT_RETRY_BACKOFF_SECONDS > 0:
                                time.sleep(_TRANSIENT_RETRY_BACKOFF_SECONDS)
                            if getattr(self, "_abort_flag", False):
                                self.is_processing = False
                                return
                            continue
                        self._fallback_reason = "http_503_unavailable"
                        if is_last_model:
                            self.error_occurred.emit(
                                "Gemini servers are currently at peak capacity (500/503).")
                            self.is_processing = False
                            return
                        break
                    elif "429" in err_str or "RESOURCE_EXHAUSTED" in err_str or "quota" in err_str.lower():
                        logging.warning(
                            f"API Rate Limit / Quota Exhausted (429) with {model_name}: {err_str}")
                        self._fallback_reason = "http_429_quota"
                        if is_last_model:
                            self.error_occurred.emit("API Rate Limit / Quota Exceeded (429).")
                            self.is_processing = False
                            return
                        break
                    elif _is_safety_block_error(err_str):
                        logging.warning(
                            f"Safety Trigger with {model_name}: {err_str}")
                        if is_last_model:
                            self.error_occurred.emit(
                                "A safety trigger was fired which immediately stopped the agent's thoughts.")
                            self.is_processing = False
                            return
                        break
                    elif "404" in err_str:
                        logging.warning(
                            f"Model Invalid (404) with {model_name}: {err_str}")
                        if is_last_model:
                            self.error_occurred.emit(
                                "The model string is invalid (404).")
                            self.is_processing = False
                            return
                        break

                    # Any other error
                    logging.warning(
                        f"Thinker API Error with {model_name}: {err_str}")
                    if is_last_model:
                        self.error_occurred.emit("Gemini API error.")
                        self.is_processing = False
                        return
                    break

        if not getattr(self, '_abort_flag', False):
            self.error_occurred.emit("The Gemini Worker failed to initialise")
            self.thought_received.emit("System Offline", [])
            self.is_processing = False

    def reformulate_query(self, user_prompt: str, history: list) -> str:
        if not self.api_key or not history:
            return user_prompt

        system_instruction = "You are a query reformulator. Your job is to rewrite the user's latest prompt to be standalone and context-independent by resolving any pronouns or ambiguous references using the provided conversation history. Output ONLY the rewritten query, nothing else. If the query is already standalone, output it exactly as is."

        prompt = "Conversation History:\n"
        for sender, text in history[-5:]:
            prompt += f"{sender}: {text}\n"
        prompt += f"\nUser's Latest Prompt: {user_prompt}\n\nRewritten Query:"

        light_model = self.settings.get("core.gemini.light-model", "")
        if not light_model:
            legacy_l = self.settings.get("core.gemini.light-models", ["gemini-3.5-flash-lite"])
            light_model = legacy_l[0] if isinstance(legacy_l, list) and legacy_l else "gemini-3.5-flash-lite"
        models = [light_model]

        from google.genai import types
        ephemeral_cc = _build_ephemeral_cache_control()
        for model_name in models:
            try:
                cfg_kwargs = {
                    "system_instruction": system_instruction,
                    "automatic_function_calling": types.AutomaticFunctionCallingConfig(
                        disable=True
                    ),
                }
                if ephemeral_cc is not None:
                    cfg_kwargs["cache_control"] = ephemeral_cc
                try:
                    cfg = types.GenerateContentConfig(**cfg_kwargs)
                except TypeError:
                    cfg_kwargs.pop("cache_control", None)
                    cfg = types.GenerateContentConfig(**cfg_kwargs)
                try:
                    response = self.client.models.generate_content(
                        model=model_name,
                        contents=prompt,
                        config=cfg,
                    )
                except Exception as first_exc:
                    exc_low = str(first_exc).lower()
                    if "cache_control" in cfg_kwargs and (
                        "cache_control" in exc_low
                        or "cachecontrol" in exc_low
                        or ("cache" in exc_low and any(w in exc_low for w in ("unsupported", "unknown", "invalid")))
                    ):
                        cfg_kwargs.pop("cache_control", None)
                        cfg = types.GenerateContentConfig(**cfg_kwargs)
                        response = self.client.models.generate_content(
                            model=model_name,
                            contents=prompt,
                            config=cfg,
                        )
                    else:
                        raise
                if getattr(response, 'parts', None):
                    text_parts = [
                        part.text for part in response.parts if getattr(part, 'text', None)]
                    if text_parts:
                        return "".join(text_parts).strip()
            except Exception as e:
                err_str = str(e)

                # Non-recoverable errors
                if "401" in err_str or "403" in err_str:
                    logging.warning(
                        f"Reformulator API Key Invalid (401/403) with {model_name}: {err_str}")
                    return user_prompt
                elif "500" in err_str or "503" in err_str:
                    logging.warning(
                        f"Reformulator Servers at Peak Capacity (500/503) with {model_name}: {err_str}")
                    return user_prompt
                elif "400" in err_str and "INVALID_ARGUMENT" in err_str:
                    logging.error(
                        f"Reformulator API Error (400 INVALID_ARGUMENT) with {model_name}: {err_str}", exc_info=True)
                    return user_prompt
                elif "400" in err_str and "FAILED_PRECONDITION" in err_str:
                    logging.warning(
                        f"Reformulator API Precondition Failed (400 FAILED_PRECONDITION) with {model_name}: {err_str}")
                    return user_prompt
                elif "400" in err_str:
                    logging.error(
                        f"Reformulator API Error (400 Bad Request) with {model_name}: {err_str}")
                    return user_prompt
                elif "499" in err_str:
                    logging.warning(
                        f"Reformulator Request Cancelled (499) with {model_name}: {err_str}")
                    return user_prompt

                # Recoverable errors (attempt fallback models)
                if "429" in err_str or "RESOURCE_EXHAUSTED" in err_str or "quota" in err_str.lower():
                    logging.warning(
                        f"Reformulator API Rate Limit / Quota Exhausted (429) with {model_name}: {err_str}")
                    continue
                elif _is_safety_block_error(err_str):
                    logging.warning(
                        f"Reformulator Safety Trigger with {model_name}: {err_str}")
                    continue
                elif "404" in err_str:
                    logging.warning(
                        f"Reformulator Model Invalid (404) with {model_name}: {err_str}")
                    continue

                # Any other error
                logging.warning(
                    f"Reformulator API Error with {model_name}: {err_str}")
                continue

        return user_prompt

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
            or getattr(self, "current_thinker_model", None)
            or (self.settings.get("core.gemini.model", "gemini-3.8-flash") if self.settings else "gemini-3.8-flash")
        ).strip()
        is_low_token = bool(self.settings.get("core.low-token-mode", False)) if self.settings else False
        snap_dict = SubstrateSnapshot(
            provider_id=self.provider_id,
            model_id=eff_model,
            light_model_id=str(self.settings.get("core.gemini.light-model", "gemini-3.5-flash-lite") if self.settings else ""),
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
            return _make_res(error=str(getattr(self, "last_error", "") or "GeminiWorker is not available."))

        def _safe_int(v):
            return max(0, int(v)) if isinstance(v, (int, float)) and not isinstance(v, bool) else 0

        try:
            eff_max_tokens = max(64, int(max_tokens or 1200))
            thinking_cfg = None
            if hasattr(types, "ThinkingConfig"):
                eff_lower = eff_model.lower()
                prefers_level = any(tag in eff_lower for tag in ("gemini-3", "gemini-4"))
                if prefers_level and hasattr(types, "ThinkingLevel"):
                    try:
                        thinking_cfg = types.ThinkingConfig(thinking_level=types.ThinkingLevel.LOW)
                    except Exception:
                        thinking_cfg = None
                if thinking_cfg is None:
                    try:
                        thinking_cfg = types.ThinkingConfig(thinking_budget=512)
                    except Exception:
                        thinking_cfg = None
            cfg_kwargs = {
                "system_instruction": str(system_prompt or ""),
                # Gemini thinking models share max_output_tokens across thoughts and visible text;
                # keep generous headroom so adversarial stances never starve before emitting output.
                "max_output_tokens": max(4096, eff_max_tokens + 3072),
            }
            if thinking_cfg is not None:
                cfg_kwargs["thinking_config"] = thinking_cfg
            ephemeral_cc = _build_ephemeral_cache_control()
            if ephemeral_cc is not None:
                cfg_kwargs["cache_control"] = ephemeral_cc
            try:
                cfg = types.GenerateContentConfig(**cfg_kwargs)
            except TypeError:
                cfg_kwargs.pop("cache_control", None)
                cfg = types.GenerateContentConfig(**cfg_kwargs)
            try:
                response = self.client.models.generate_content(
                    model=eff_model,
                    contents=str(user_prompt or ""),
                    config=cfg,
                )
            except Exception as first_exc:
                exc_low = str(first_exc).lower()
                rejected_thinking = thinking_cfg is not None and "thinking" in exc_low
                rejected_cache = "cache_control" in cfg_kwargs and (
                    "cache_control" in exc_low
                    or "cachecontrol" in exc_low
                    or ("cache" in exc_low and any(w in exc_low for w in ("unsupported", "unknown", "invalid")))
                )
                if rejected_thinking or rejected_cache:
                    if rejected_thinking:
                        cfg_kwargs.pop("thinking_config", None)
                        cfg_kwargs["max_output_tokens"] = max(8192, eff_max_tokens + 6144)
                    if rejected_cache:
                        cfg_kwargs.pop("cache_control", None)
                    cfg = types.GenerateContentConfig(**cfg_kwargs)
                    response = self.client.models.generate_content(
                        model=eff_model,
                        contents=str(user_prompt or ""),
                        config=cfg,
                    )
                else:
                    raise

            text = ""
            finish_reason = ""
            cands = getattr(response, "candidates", None) or []
            if cands:
                finish_reason = str(getattr(cands[0], "finish_reason", "") or "")
                content_obj = getattr(cands[0], "content", None)
                parts = getattr(content_obj, "parts", None) or []
                visible_parts = []
                for part in parts:
                    if getattr(part, "thought", False):
                        continue
                    ptxt = getattr(part, "text", None)
                    if isinstance(ptxt, str) and ptxt.strip():
                        visible_parts.append(ptxt.strip())
                if visible_parts:
                    text = "\n".join(visible_parts).strip()
            if not text:
                try:
                    text = str(getattr(response, "text", "") or "").strip()
                except Exception:
                    text = ""
            um = getattr(response, "usage_metadata", None)
            pt = _safe_int(getattr(um, "prompt_token_count", 0)) if um is not None else 0
            ct = _safe_int(getattr(um, "candidates_token_count", 0)) if um is not None else 0
            rt = _safe_int(getattr(um, "thoughts_token_count", 0)) if um is not None else 0
            tot = (pt + ct + rt) or (_safe_int(getattr(um, "total_token_count", 0)) if um is not None else 0)
            if tot <= 0:
                tot = max(1, (len(str(system_prompt or "")) + len(str(user_prompt or "")) + len(text)) // 4)
            if cancel_event is not None and cancel_event.is_set():
                err = "aborted"
            elif not text and "MAX_TOKENS" in finish_reason.upper():
                err = (
                    f"Output budget exhausted before visible text "
                    f"(finish_reason={finish_reason}, reasoning_tokens={rt}, completion_tokens={ct})"
                )
            else:
                err = ""
            return _make_res(text=text, pt=pt, ct=ct, rt=rt, tot=tot, error=err)
        except Exception as exc:
            return _make_res(error=f"{type(exc).__name__}: {exc}")

    @classmethod
    def fetch_available_models(cls, api_key: str = None) -> list:
        """
        Queries Google GenAI's models.list() endpoint to fetch active generative Gemini models.
        Returns a sorted list of model ID strings (e.g. 'gemini-3.8-flash', 'gemini-2.5-pro').
        """
        if not api_key:
            raise ValueError("Gemini API key is required to fetch available models.")
        from google import genai
        client = genai.Client(api_key=api_key.strip(), http_options=types.HttpOptions(base_url="https://generativelanguage.googleapis.com", timeout=30_000))
        models = []
        for m in client.models.list():
            name = getattr(m, "name", "") or ""
            if name.startswith("models/"):
                name = name[len("models/"):]
            supported_actions = getattr(m, "supported_actions", None)
            if supported_actions and "generateContent" not in supported_actions:
                continue
            if "gemini" in name.lower():
                models.append(name)
        sorted_models = sorted(list(set(models)), key=lambda s: s.lower())
        logging.getLogger("core.GeminiWorker").info(f"Successfully fetched {len(sorted_models)} models from Gemini catalog.")
        return sorted_models
