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
import os
import subprocess
import time
import threading
import logging
import json
import base64
import mimetypes
import uuid
from core.events import Signal
from core.settings_manager import SettingsManager

try:
    import openai
except ImportError:
    openai = None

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


def _is_tool_media_user_message(msg: dict) -> bool:
    """Returns True for synthetic user messages carrying tool-execution media attachments."""
    if not isinstance(msg, dict) or msg.get("role") != "user":
        return False
    content = msg.get("content")
    if isinstance(content, str):
        return content.startswith("[Tool media attachments skipped:")
    if isinstance(content, list) and content:
        first = content[0]
        if isinstance(first, dict) and first.get("type") == "text":
            return str(first.get("text", "")).startswith("[Attached media from tool execution]:")
    return False


def _convert_to_openai_tool(genai_tool):
    return {
        "type": "function",
        "function": {
            "name": genai_tool["name"],
            "description": genai_tool.get("description", ""),
            "parameters": _convert_schema_types(genai_tool.get("parameters", {"type": "object", "properties": {}}))
        }
    }


def _is_quota_error(err: Exception) -> bool:
    """Returns True strictly for HTTP 429/402 quota or rate-limit errors."""
    if err is None:
        return False
    status_code = getattr(err, "status_code", None)
    if status_code is None and hasattr(err, "response") and err.response is not None:
        status_code = getattr(err.response, "status_code", None)
    if status_code in (429, 402):
        return True
    err_str = str(err).lower()
    indicators = (
        "429",
        "quota",
        "rate limit",
        "rate_limit",
        "ratelimit",
        "too many requests",
        "resource_exhausted",
        "insufficient_quota",
        "credits",
        "payment required",
        "balance is too low",
        "credit balance",
        "insufficient balance",
    )
    return any(ind in err_str for ind in indicators)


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


class FunctionCallObject:
    def __init__(self, name, args, parse_error=None):
        self.name = name
        self.args = args
        self.parse_error = parse_error


class DeepSeekWorker(BaseCognitiveWorker):
    provider_id = "deepseek"
    provider_aliases = ()
    api_key_env_var = "DEEPSEEK_API_KEY"

    def __init__(self, agent_id=None):
        super().__init__()
        self.agent_id = agent_id
        logging.debug("DeepSeekWorker.__init__ called.")
        self.client = None
        self.settings = SettingsManager(agent_id=self.agent_id)
        self.thought_received = Signal()  # text, list of function calls
        self.error_occurred = Signal()
        self.tokens_consumed = Signal()  # int
        self._init_base_cognitive_state()

        self.api_key = self.settings.get_env("DEEPSEEK_API_KEY")
        self.available = False
        self.last_error = None
        if openai is None:
            self.last_error = "openai package is not installed"
            if not self.settings.get("core.first-run", False):
                logging.error(self.last_error)
                self.error_occurred.emit("OpenAI package not installed.")
        elif not self.api_key:
            self.last_error = "DEEPSEEK_API_KEY not found in .env"
            if self.settings.get("core.first-run", False):
                logging.info(
                    "DEEPSEEK_API_KEY not found in .env (expected on first run)")
            else:
                logging.error(self.last_error)
                self.error_occurred.emit(
                    "Missing DeepSeek API Key. Please check settings.")
        else:
            try:
                self.client = openai.OpenAI(
                    api_key=self.api_key,
                    base_url="https://api.deepseek.com",
                    timeout=180.0,
                )
                self.available = True
            except Exception as e:
                self.last_error = f"Error initializing DeepSeek Client: {e}"
                logging.error(self.last_error, exc_info=True)
                self.error_occurred.emit(f"Client Init Error: {e}")

        self.running = False
        self.is_processing = False
        self._abort_flag = False
        self._history_lock = threading.RLock()
        self.sys_instruct = None
        self.tools = None
        self.openai_tools = None
        self.history = []
        self.consumed_tool_call_ids = set()
        self.current_model = "deepseek-flash"
        self._pending_tool_input_chars = 0

        # Audio STT setup
        from core.local_stt import LocalSTT
        self.local_stt = LocalSTT()

    def _get_history_lock(self) -> threading.RLock:
        lock = getattr(self, "_history_lock", None)
        if lock is None:
            lock = threading.RLock()
            self._history_lock = lock
        return lock

    def is_running(self):
        return self.running

    def start_session(self, system_instruction=None, tools=None, clear_history=False):
        logging.debug("start_session called in DeepSeekWorker")
        if not getattr(self, 'available', False):
            logging.error(
                "Attempted to start session but DeepSeekWorker is unavailable.")
            self.error_occurred.emit(
                "Session Start Error: DeepSeek Worker is not available")
            return

        self._append_worker_static_instructions = True
        self.sys_instruct = inject_static_worker_instructions(system_instruction or "")
        self.sys_instruct = fit_system_prompt(self.sys_instruct, self.settings, tools)
        logging.debug(f"DeepSeekWorker prompt footprint: {format_prompt_footprint(self.sys_instruct, tools)}")
        self.tools = tools
        self.openai_tools = []
        if self.tools:
            converted_tools = [_convert_to_openai_tool(t) for t in self.tools]
            converted_tools.sort(key=lambda item: str((item.get("function") or {}).get("name", "")))
            self.openai_tools = converted_tools

        if clear_history:
            with self._get_history_lock():
                self.history = []
                self.consumed_tool_call_ids = set()
            self._pending_tool_input_chars = 0
            self._reset_media_culling_state()

        # Determine model
        from core.cognitive_tiers import resolve_provider_tier_config
        tier_cfg = resolve_provider_tier_config(self.settings, "deepseek")
        is_low_token = tier_cfg["is_low_token"]
        self.active_tier = tier_cfg["tier"]
        self.primary_model = tier_cfg["model"]
        self.light_model = tier_cfg["light_model"]
        self.current_model = tier_cfg["model"]
        self._light_fallback_active = bool(is_low_token)
        self._fallback_reason = "low-token-mode" if is_low_token else ""

        self.running = True
        logging.info(
            f"DeepSeek session started with model {self.current_model}.")

    def get_session_history(self) -> list:
        """Exports active chat history into a normalized list of turns."""
        with self._get_history_lock():
            history_snapshot = list(self.history)
        messages = []
        for m in history_snapshot:
            role = m.get("role", "user")
            raw_c = m.get("content", "") or ""
            text_parts = []
            if m.get("reasoning_content"):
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
                        elif b_type in ("image_url", "file"):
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
        with self._get_history_lock():
            self.history, self.consumed_tool_call_ids = restore_openai_session_history(
                messages, close_trailing_user=True
            )
        self._reset_media_culling_state()

    def stop_session(self):
        self.running = False
        with self._get_history_lock():
            self.history = []
            self.consumed_tool_call_ids = set()
        self._pending_tool_input_chars = 0
        self._clear_turn_effort_override()
        self._reset_media_culling_state()
        logging.info("DeepSeek session stopped.")

    def abort(self):
        self._abort_flag = True
        self.is_processing = False
        self._clear_turn_effort_override()

    def get_substrate_info(self) -> SubstrateSnapshot:
        is_low_token = bool(self.settings.get("core.low-token-mode", False)) if self.settings else False
        from core.cognitive_tiers import resolve_provider_tier_config
        tier_cfg = resolve_provider_tier_config(self.settings, "deepseek")
        configured = tier_cfg["thinking_level"]
        effective_level = self._get_effective_thinking_level(configured)
        primary = getattr(self, "primary_model", None) or tier_cfg["model"]
        light = getattr(self, "light_model", None) or tier_cfg["light_model"]
        active = self.current_model or (light if is_low_token else primary)
        fallback_active = bool(getattr(self, "_light_fallback_active", False) or is_low_token or (active == light and light != primary))
        reason = getattr(self, "_fallback_reason", "")
        if not reason and is_low_token:
            reason = "low-token-mode"
        modalities = frozenset({"text"}) if is_low_token else frozenset({"text", "image"})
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
        logging.debug("send_prompt called in DeepSeekWorker")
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
        mime_type = detect_mime_type(exp_path)
        ext = os.path.splitext(exp_path)[1].lower()

        # Handle PDF documents via text extraction (DeepSeek Chat Completions does not support native PDF input)
        if mime_type == "application/pdf" or ext == ".pdf":
            try:
                proc = subprocess.run(
                    ["pdftotext", exp_path, "-"],
                    capture_output=True,
                    text=True,
                    check=True,
                    timeout=30
                )
                pdf_text = proc.stdout.strip()
                if pdf_text:
                    if len(pdf_text) > 50000:
                        pdf_text = pdf_text[:50000] + "\n... [Text truncated at 50,000 characters]"
                    return {
                        "type": "text",
                        "text": f"[Extracted text from PDF {os.path.basename(exp_path)}]:\n{pdf_text}"
                    }
                else:
                    raise ValueError("PDF contains no extractable text.")
            except Exception as e:
                raise ValueError(f"DeepSeek does not natively support PDF attachments, and text extraction failed: {e}")

        # DeepSeek does not natively support multimodal audio input. Transcribe using LocalSTT if available.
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
            base_txt = f"[Audio file attached: {exp_path}. Note: DeepSeek does not support multimodal audio input directly. To extract text or messages from this audio file, use the Media_transcribe_audio tool.]"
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

            if file_size > 32 * 1024 * 1024:
                raise ValueError(
                    f"Image {exp_path} exceeds 32 MiB inline limit. DeepSeek Chat Completions API does not support file attachments.")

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
            "Supported formats: images (JPEG, PNG, GIF, WebP), PDF documents (via text extraction), audio files."
        )

    def _prepare_image_block(self, image_path: str, detail: str = "auto") -> dict:
        return self._prepare_media_block(image_path, detail=detail)

    def _cull_old_media(self) -> int:
        """Run unified prompt-cache-aware media culling across active history."""
        with self._get_history_lock():
            res = self._run_media_cull_sweep(
                self.history,
                history_format="openai",
                collapse_text_only=False,
                notify_dict_history=True,
            )
        return int(res.culled_count)

    def _cull_media_from_history(self):
        return self._cull_old_media()

    def _prune_completed_turn_reasoning_content(self) -> int:
        """Clears reasoning_content from older completed user turns while keeping the active turn intact."""
        pruned = 0
        with self._get_history_lock():
            last_user_idx = None
            for idx in range(len(self.history) - 1, -1, -1):
                msg = self.history[idx]
                if isinstance(msg, dict) and msg.get("role") == "user" and not _is_tool_media_user_message(msg):
                    last_user_idx = idx
                    break
            if last_user_idx is None or last_user_idx <= 0:
                return 0
            for idx in range(last_user_idx):
                msg = self.history[idx]
                if isinstance(msg, dict) and msg.get("role") == "assistant" and "reasoning_content" in msg:
                    msg.pop("reasoning_content", None)
                    pruned += 1
        return pruned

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
            with self._get_history_lock():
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

        # DeepSeek API restricts image inputs to user messages only.
        # If any tool execution produced media attachments, append them in a follow-up user message.
        if attached_media:
            is_low_token = self.settings.get("core.low-token-mode", False)
            if is_low_token:
                skip_msg = "[Tool media attachments skipped: Low Token Mode is active]"
                appended_tool_chars += len(skip_msg)
                with self._get_history_lock():
                    self.history.append({
                        "role": "user",
                        "content": skip_msg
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
                with self._get_history_lock():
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
        """
        with self._get_history_lock():
            new_history = []
            i = 0
            n = len(self.history)
            while i < n:
                msg = self.history[i]
                if msg.get("role") == "assistant" and not msg.get("tool_calls") and msg.get("content") is None:
                    msg["content"] = ""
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
                                f"DeepSeekWorker synthesized dummy tool response for unfulfilled tool_call_id: {tid}")

                    i = j - 1
                i += 1

            self.history = new_history

    def _process_thought(self, prompt=None, image_path=None, yolo=False, audio_path=None):
        from core.logger_config import agent_id_var
        if hasattr(self, 'agent_id'):
            agent_id_var.set(self.agent_id)

        try:
            self._process_thought_inner(prompt, image_path, yolo, audio_path)
        except Exception as e:
            logging.error(f"DeepSeekWorker unhandled error in _process_thought: {e}", exc_info=True)
            self.error_occurred.emit(f"DeepSeek API Error: {e}")
        finally:
            self.is_processing = False
            self._clear_turn_effort_override()

    def _process_thought_inner(self, prompt=None, image_path=None, yolo=False, audio_path=None):

        with self._get_history_lock():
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
                text_desc = f"[Audio attached: {audio_path}. DeepSeek does not support direct audio input; use Media_transcribe_audio to transcribe if needed.]"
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
                content_blocks.append({
                    "type": "text",
                    "text": text_desc
                })

            # If only a single text block, pass as plain string for simplicity
            if len(content_blocks) == 1 and content_blocks[0].get("type") == "text":
                user_msg = {"role": "user", "content": content_blocks[0]["text"]}
            else:
                user_msg = {"role": "user", "content": content_blocks}
            with self._get_history_lock():
                self.history.append(user_msg)
                self._prune_completed_turn_reasoning_content()

        self._reconcile_tool_calls()
        self._cull_media_from_history()

        if prompt is not None and 'content_blocks' in locals() and content_blocks:
            est_input_chars = sum(len(str(p)) for p in content_blocks)
            self._pending_tool_input_chars = 0
        else:
            pending_chars = safe_nonneg_int(getattr(self, "_pending_tool_input_chars", 0))
            self._pending_tool_input_chars = 0
            if pending_chars > 0:
                est_input_chars = pending_chars
            else:
                with self._get_history_lock():
                    est_input_chars = _measure_trailing_tool_input_chars(self.history)

        models_to_attempt = [self.current_model]
        if self.current_model != self.light_model:
            models_to_attempt.append(self.light_model)

        for attempt_idx, model_name in enumerate(models_to_attempt):
            try:
                with self._get_history_lock():
                    history_snapshot = list(self.history)
                logging.debug(
                    f"Calling DeepSeek with message length {len(history_snapshot)} using model {model_name}...")

                messages = [{"role": "system", "content": self.sys_instruct or ""}] + history_snapshot

                effort_override_active = self.get_turn_effort_override() is not None
                from core.cognitive_tiers import resolve_provider_tier_config
                configured_level = resolve_provider_tier_config(self.settings, "deepseek")["thinking_level"]
                thinking_level = self._get_effective_thinking_level(configured_level)
                norm_thinking = str(thinking_level or "").strip().lower()
                if norm_thinking in ("off", "none", "disabled"):
                    thinking_enabled = False
                elif norm_thinking in ("minimal", "low", "medium", "high", "xhigh", "max"):
                    thinking_enabled = True
                else:
                    thinking_enabled = bool(self.settings.get("core.deepseek.thinking", False)) if self.settings else False
                thinking_type = "enabled" if thinking_enabled else "disabled"

                if attempt_idx > 0 and model_name == getattr(self, "light_model", None):
                    self.current_model = model_name
                    self._emit_runtime_substrate_fallback(self._fallback_reason or "http_429_quota")
                elif not is_low_token:
                    self._light_fallback_active = False
                    self._fallback_reason = ""

                kwargs = {
                    "model": model_name,
                    "messages": messages,
                    "stream": True,
                    "stream_options": {"include_usage": True},
                    "extra_body": {"thinking": {"type": thinking_type}}
                }
                if self.openai_tools:
                    kwargs["tools"] = self.openai_tools

                full_text = ""
                full_reasoning = ""
                tool_calls_data = {}
                prompt_tokens = 0
                cache_hit_tokens = 0
                cache_miss_tokens = 0
                ptd_cached_tokens = 0
                output_tokens = 0
                reasoning_tokens = 0
                total_usage_tokens = 0

                stream = self.client.chat.completions.create(**kwargs)
                for chunk in stream:
                    if getattr(self, '_abort_flag', False):
                        self.is_processing = False
                        return

                    if getattr(chunk, 'usage', None):
                        u = chunk.usage
                        pt = safe_nonneg_int(u.get('prompt_tokens') if isinstance(u, dict) else getattr(u, 'prompt_tokens', 0))
                        ct = safe_nonneg_int(u.get('completion_tokens') if isinstance(u, dict) else getattr(u, 'completion_tokens', 0))
                        tt = safe_nonneg_int(u.get('total_tokens') if isinstance(u, dict) else getattr(u, 'total_tokens', 0))
                        ch = safe_nonneg_int(u.get('prompt_cache_hit_tokens') if isinstance(u, dict) else getattr(u, 'prompt_cache_hit_tokens', 0))
                        cm = safe_nonneg_int(u.get('prompt_cache_miss_tokens') if isinstance(u, dict) else getattr(u, 'prompt_cache_miss_tokens', 0))
                        if pt > 0:
                            prompt_tokens = pt
                        if ct > 0:
                            output_tokens = ct
                        if tt > 0:
                            total_usage_tokens = tt
                        if ch > 0:
                            cache_hit_tokens = ch
                        if cm > 0:
                            cache_miss_tokens = cm

                        ptd = u.get('prompt_tokens_details') if isinstance(u, dict) else getattr(u, 'prompt_tokens_details', None)
                        if ptd is not None:
                            cr = safe_nonneg_int(ptd.get('cached_tokens') if isinstance(ptd, dict) else getattr(ptd, 'cached_tokens', 0))
                            if cr > 0:
                                ptd_cached_tokens = cr

                        direct_r = safe_nonneg_int(u.get('reasoning_tokens') if isinstance(u, dict) else getattr(u, 'reasoning_tokens', 0))
                        ctd = u.get('completion_tokens_details') if isinstance(u, dict) else getattr(u, 'completion_tokens_details', None)
                        nested_r = (
                            safe_nonneg_int(ctd.get('reasoning_tokens') if isinstance(ctd, dict) else getattr(ctd, 'reasoning_tokens', 0))
                            if ctd is not None else 0
                        )
                        rt = direct_r if direct_r > 0 else nested_r
                        if rt > 0:
                            reasoning_tokens = rt

                    if not chunk.choices:
                        continue

                    delta = chunk.choices[0].delta
                    if getattr(delta, 'reasoning_content', None):
                        full_reasoning += delta.reasoning_content

                    if getattr(delta, 'content', None):
                        full_text += delta.content

                    if getattr(delta, 'tool_calls', None):
                        for tc in delta.tool_calls:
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

                # Build assistant message
                assistant_msg = {"role": "assistant"}
                if final_tool_calls:
                    assistant_msg["tool_calls"] = final_tool_calls
                    assistant_msg["content"] = full_text if full_text else None
                else:
                    from core.session_cache import sanitize_fake_tool_assistant_text
                    assistant_msg["content"] = sanitize_fake_tool_assistant_text(full_text or "")

                if full_reasoning:
                    assistant_msg["reasoning_content"] = full_reasoning

                with self._get_history_lock():
                    self.history.append(assistant_msg)
                self.current_model = model_name
                self._mark_api_call_completed()

                # Dual-channel token tracking: real API/cache billing + marginal fatigue delta
                turn_input_est = int(est_input_chars / 4)
                cached_read_tokens = cache_hit_tokens if cache_hit_tokens > 0 else ptd_cached_tokens
                has_real_usage = (
                    prompt_tokens > 0
                    or output_tokens > 0
                    or reasoning_tokens > 0
                    or total_usage_tokens > 0
                    or cached_read_tokens > 0
                    or cache_miss_tokens > 0
                )
                if has_real_usage:
                    if prompt_tokens == 0 and (cached_read_tokens > 0 or cache_miss_tokens > 0):
                        prompt_tokens = cached_read_tokens + cache_miss_tokens
                    if prompt_tokens > 0 and cached_read_tokens > prompt_tokens:
                        cached_read_tokens = prompt_tokens
                    uncached_in = cache_miss_tokens if cache_miss_tokens > 0 else max(0, prompt_tokens - cached_read_tokens)
                    if cached_read_tokens > 0:
                        logging.debug(
                            f"DeepSeek prompt cache [{model_name}]: read={cached_read_tokens} miss={uncached_in} tokens"
                        )
                    out_for_total = output_tokens if output_tokens > 0 else reasoning_tokens
                    total_api = total_usage_tokens or (prompt_tokens + out_for_total)
                    if prompt_tokens > 0 or output_tokens > 0 or reasoning_tokens > 0 or cached_read_tokens > 0:
                        read_mult, write_mult = get_cache_billing_multipliers(self.provider_id, str(model_name or ""))
                        effective_billed = compute_effective_billed_tokens(
                            uncached_input_tokens=uncached_in,
                            cached_read_tokens=cached_read_tokens,
                            cache_write_tokens=0,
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
                    prompt_tokens = turn_input_est
                    uncached_in = turn_input_est
                    cached_read_tokens = 0
                    output_tokens = int(thought_len / 4)
                    reasoning_tokens = 0
                    total_api = fatigue_delta
                    effective_billed = fatigue_delta
                    estimated = True

                turn_usage = TurnUsage(
                    provider_id=self.provider_id,
                    model_id=str(model_name or ""),
                    prompt_tokens=prompt_tokens,
                    uncached_input_tokens=uncached_in,
                    cached_read_tokens=cached_read_tokens,
                    cache_write_tokens=0,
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

                logging.debug(
                    f"About to emit thought_received. Text length: {len(emitted_thought)}, Tools: {len(function_calls)}")
                self.thought_received.emit(emitted_thought, function_calls)
                self.is_processing = False
                return

            except Exception as e:
                is_last_attempt = (attempt_idx == len(models_to_attempt) - 1)
                err_str = str(e)
                if not is_last_attempt and _is_quota_error(e):
                    self._fallback_reason = "http_429_quota"
                    logging.warning(
                        f"DeepSeek model {model_name} reached quota/rate limit: {err_str}. Falling back to light model {self.light_model}...")
                    continue
                logging.error(f"DeepSeek API Error: {err_str}", exc_info=True)
                with self._get_history_lock():
                    self.history = self.history[:history_snapshot_len]
                self.error_occurred.emit(f"DeepSeek API Error: {err_str}")
                self.is_processing = False
                return

    def _create_ephemeral_completion(self, req_kwargs: dict):
        """Calls chat.completions.create and falls back cleanly if an endpoint rejects extra_body."""
        try:
            return self.client.chat.completions.create(**req_kwargs)
        except TypeError as exc:
            if "extra_body" in req_kwargs and "extra_body" in str(exc):
                fallback_kwargs = dict(req_kwargs)
                fallback_kwargs.pop("extra_body", None)
                return self.client.chat.completions.create(**fallback_kwargs)
            raise
        except Exception as exc:
            if "extra_body" in req_kwargs:
                err_lower = str(exc).lower()
                reject_markers = ("unknown", "unrecognized", "unsupported", "invalid", "unexpected", "not allowed", "400")
                if "extra_body" in err_lower or (
                    "thinking" in err_lower and any(m in err_lower for m in reject_markers)
                ):
                    logging.debug(f"DeepSeek ephemeral call retrying without extra_body after rejection: {exc}")
                    fallback_kwargs = dict(req_kwargs)
                    fallback_kwargs.pop("extra_body", None)
                    return self.client.chat.completions.create(**fallback_kwargs)
            raise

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
            or (self.settings.get("core.deepseek.model", "deepseek-v4-pro") if self.settings else "deepseek-v4-pro")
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
            return _make_res(error=str(getattr(self, "last_error", "") or "DeepSeekWorker is not available."))

        def _safe_int(v):
            return max(0, int(v)) if isinstance(v, (int, float)) and not isinstance(v, bool) else 0

        try:
            req_kwargs = {
                "model": eff_model,
                "messages": [
                    {"role": "system", "content": str(system_prompt or "")},
                    {"role": "user", "content": str(user_prompt or "")},
                ],
                "max_tokens": max(64, int(max_tokens or 1200)),
                "timeout": max(0.1, float(timeout_s or 30.0)),
                "extra_body": {"thinking": {"type": "disabled"}},
            }
            response = self._create_ephemeral_completion(req_kwargs)
            text = ""
            if getattr(response, "choices", None) and getattr(response.choices[0], "message", None):
                c = getattr(response.choices[0].message, "content", None)
                if isinstance(c, str):
                    text = c.strip()
            pt = ct = rt = tot = 0
            u = getattr(response, "usage", None)
            if u is not None:
                if isinstance(u, dict):
                    pt = _safe_int(u.get("prompt_tokens", 0))
                    ct = _safe_int(u.get("completion_tokens", 0))
                    reported_total = _safe_int(u.get("total_tokens", 0))
                    direct_r = _safe_int(u.get("reasoning_tokens", 0))
                    ctd = u.get("completion_tokens_details")
                    nested_r = _safe_int(ctd.get("reasoning_tokens", 0)) if isinstance(ctd, dict) else 0
                else:
                    pt = _safe_int(getattr(u, "prompt_tokens", 0))
                    ct = _safe_int(getattr(u, "completion_tokens", 0))
                    reported_total = _safe_int(getattr(u, "total_tokens", 0))
                    direct_r = _safe_int(getattr(u, "reasoning_tokens", 0))
                    ctd = getattr(u, "completion_tokens_details", None)
                    if isinstance(ctd, dict):
                        nested_r = _safe_int(ctd.get("reasoning_tokens", 0))
                    elif ctd is not None:
                        nested_r = _safe_int(getattr(ctd, "reasoning_tokens", 0))
                    else:
                        nested_r = 0
                rt = direct_r if direct_r > 0 else nested_r
                # DeepSeek completion_tokens already includes reasoning_tokens; only add rt if ct == 0
                tot = (pt + (ct if ct > 0 else rt)) or reported_total
            if tot <= 0:
                tot = max(1, (len(str(system_prompt or "")) + len(str(user_prompt or "")) + len(text)) // 4)
            err = "aborted" if (cancel_event is not None and cancel_event.is_set()) else ""
            return _make_res(text=text, pt=pt, ct=ct, rt=rt, tot=tot, error=err)
        except Exception as exc:
            return _make_res(error=f"{type(exc).__name__}: {exc}")

    def reformulate_query(self, user_prompt: str, history: list) -> str:
        if not self.api_key or not history or not self.client:
            return user_prompt

        system_instruction = "You are a query reformulator. Your job is to rewrite the user's latest prompt to be standalone and context-independent by resolving any pronouns or ambiguous references using the provided conversation history. Output ONLY the rewritten query, nothing else. If the query is already standalone, output it exactly as is."

        prompt = "Conversation History:\n"
        for sender, text in history[-5:]:
            prompt += f"{sender}: {text}\n"
        prompt += f"\nUser's Latest Prompt: {user_prompt}\n\nRewritten Query:"

        try:
            light_model = self.settings.get("core.deepseek.light-model", "")
            if not light_model:
                legacy_l = self.settings.get("core.deepseek.light-models", ["deepseek-flash"])
                light_model = legacy_l[0] if isinstance(legacy_l, list) and legacy_l else "deepseek-flash"

            req_kwargs = {
                "model": light_model,
                "messages": [
                    {"role": "system", "content": system_instruction},
                    {"role": "user", "content": prompt}
                ],
                "max_tokens": 100,
                "extra_body": {"thinking": {"type": "disabled"}},
            }
            response = self._create_ephemeral_completion(req_kwargs)
            if response.choices and response.choices[0].message and response.choices[0].message.content:
                return response.choices[0].message.content.strip()
            return user_prompt
        except Exception as e:
            logging.warning(f"DeepSeek Reformulator API Error: {e}")
            return user_prompt

    @classmethod
    def fetch_available_models(cls, api_key: str = None) -> list:
        """
        Queries DeepSeek's models.list() endpoint to fetch active DeepSeek models.
        Returns a sorted list of model ID strings (e.g. 'deepseek-chat', 'deepseek-reasoner').
        """
        if not api_key:
            raise ValueError("DeepSeek API key is required to fetch available models.")
        import openai
        client = openai.OpenAI(api_key=api_key.strip(), base_url="https://api.deepseek.com", timeout=30.0)
        models = []
        for m in client.models.list():
            m_id = getattr(m, "id", "")
            if m_id:
                models.append(m_id)
        sorted_models = sorted(list(set(models)), key=lambda s: s.lower())
        logging.getLogger("core.DeepSeekWorker").info(f"Successfully fetched {len(sorted_models)} models from DeepSeek catalog.")
        return sorted_models
