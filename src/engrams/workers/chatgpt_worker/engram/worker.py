from core.base_cognitive_worker import BaseCognitiveWorker, SubstrateSnapshot
from core.media_type import audio_format_for_mime, detect_mime_type
from core.prompt_context import (
    fit_system_prompt,
    format_prompt_footprint,
    inject_static_worker_instructions,
)
import os
import base64
import mimetypes
import time
import uuid
import threading
import logging
import json
from dotenv import load_dotenv
from core.events import Signal
from core.settings_manager import SettingsManager

try:
    import openai
except ImportError:
    openai = None

# Load environment variables
load_dotenv()


def _convert_schema_types(schema):
    if isinstance(schema, dict):
        new_schema = {}
        for k, v in schema.items():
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


class FunctionCallObject:
    def __init__(self, name, args):
        self.name = name
        self.args = args


class ChatGptWorker(BaseCognitiveWorker):
    provider_id = "chatgpt"
    provider_aliases = ("openai",)
    api_key_env_var = "OPENAI_API_KEY"

    def __init__(self, agent_id=None):
        super().__init__()
        self.agent_id = agent_id
        logging.debug("ChatGptWorker.__init__ called.")
        self.client = None
        self.settings = SettingsManager(agent_id=self.agent_id)
        self.thought_received = Signal()  # text, list of function calls
        self.error_occurred = Signal()
        self.tokens_consumed = Signal()  # int
        self._init_base_cognitive_state()

        self.api_key = self.settings.get_env("OPENAI_API_KEY")
        self.available = False
        self.last_error = None
        if openai is None:
            self.last_error = "openai package is not installed"
            if not self.settings.get("core.first-run", False):
                logging.error(self.last_error)
                self.error_occurred.emit("OpenAI package not installed.")
        elif not self.api_key:
            self.last_error = "OPENAI_API_KEY not found in .env"
            if self.settings.get("core.first-run", False):
                logging.info(
                    "OPENAI_API_KEY not found in .env (expected on first run)")
            else:
                logging.error(self.last_error)
                self.error_occurred.emit(
                    "Missing OpenAI API Key. Please check settings.")
        else:
            try:
                self.client = openai.OpenAI(api_key=self.api_key)
                self.available = True
            except Exception as e:
                self.last_error = f"Error initializing OpenAI Client: {e}"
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
        self.current_model = "gpt-5.6-terra"

        # Audio STT setup
        from core.local_stt import LocalSTT
        self.local_stt = LocalSTT()

    def is_running(self):
        return self.running

    def start_session(self, system_instruction=None, tools=None, clear_history=False):
        logging.debug("start_session called in ChatGptWorker")
        if not getattr(self, 'available', False):
            logging.error(
                "Attempted to start session but ChatGptWorker is unavailable.")
            self.error_occurred.emit(
                "Session Start Error: ChatGPT Worker is not available")
            return

        self._append_worker_static_instructions = True
        self.sys_instruct = inject_static_worker_instructions(system_instruction or "")
        self.sys_instruct = fit_system_prompt(self.sys_instruct, self.settings, tools)
        logging.debug(f"ChatGptWorker prompt footprint: {format_prompt_footprint(self.sys_instruct, tools)}")
        self.tools = tools
        self.openai_tools = []
        if self.tools:
            for t in self.tools:
                self.openai_tools.append(_convert_to_openai_tool(t))

        if clear_history:
            self.history = []
            self.consumed_tool_call_ids = set()

        # Determine model
        is_low_token = self.settings.get("core.low-token-mode", False)
        primary_model = self.settings.get("core.chatgpt.model", "")
        if not primary_model:
            legacy = self.settings.get("core.chatgpt.chatgpt-models", ["gpt-6-astra"])
            primary_model = legacy[0] if isinstance(legacy, list) and legacy else "gpt-6-astra"

        light_model = self.settings.get("core.chatgpt.light-model", "")
        if not light_model:
            legacy_l = self.settings.get("core.chatgpt.light-models", ["gpt-6-luna"])
            light_model = legacy_l[0] if isinstance(legacy_l, list) and legacy_l else "gpt-6-luna"

        self.primary_model = primary_model
        self.light_model = light_model
        self.current_model = light_model if is_low_token else primary_model
        self._light_fallback_active = bool(is_low_token)
        self._fallback_reason = "low-token-mode" if is_low_token else ""

        self.running = True
        logging.info(
            f"ChatGPT SDK session started with model {self.current_model}.")

    def get_session_history(self) -> list:
        """Exports active chat history into a normalized list of turns."""
        messages = []
        for m in self.history:
            role = m.get("role", "user")
            raw_c = m.get("content", "") or ""
            text_parts = []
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

    def stop_session(self):
        self.running = False
        self.history = []
        self.consumed_tool_call_ids = set()
        self._clear_turn_effort_override()
        logging.info("ChatGPT SDK session stopped.")

    def abort(self):
        self._abort_flag = True
        self.is_processing = False
        self._clear_turn_effort_override()

    def get_substrate_info(self) -> SubstrateSnapshot:
        is_low_token = bool(self.settings.get("core.low-token-mode", False)) if self.settings else False
        configured = str(self.settings.get("core.chatgpt.thinking-level", "low")).lower() if self.settings else "low"
        effective_level = self._get_effective_thinking_level(configured)
        primary = getattr(self, "primary_model", None) or (self.settings.get("core.chatgpt.model", "gpt-6-astra") if self.settings else "gpt-6-astra")
        light = getattr(self, "light_model", None) or (self.settings.get("core.chatgpt.light-model", "gpt-6-luna") if self.settings else "gpt-6-luna")
        active = self.current_model or (light if is_low_token else primary)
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
        logging.debug("send_prompt called in ChatGptWorker")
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

        # Handle PDF documents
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

        # Handle Audio files (native multimodal input for audio models, LocalSTT for standard models)
        if (mime_type and mime_type.startswith("audio/")) or ext in [".wav", ".mp3", ".ogg", ".flac", ".m4a", ".opus", ".aac"]:
            active_model = getattr(self, "current_model", "") or ""
            if "-audio-" not in active_model.lower():
                transcription = None
                try:
                    from core.local_stt import LocalSTT
                    transcription = LocalSTT().transcribe(exp_path)
                except Exception as e:
                    logging.debug(f"LocalSTT failed for {exp_path}: {e}")

                if transcription and not transcription.startswith("Failed"):
                    return {
                        "type": "text",
                        "text": f"[Voice Message Audio: {os.path.basename(exp_path)}]\n[Voice Message Transcription: {transcription}]"
                    }
                else:
                    return {
                        "type": "text",
                        "text": f"[Audio file attached: {os.path.basename(exp_path)}. Note: Model {active_model} does not support multimodal audio input directly. To extract text or messages from this audio file, use the Media_transcribe_audio tool.]"
                    }

            fmt = audio_format_for_mime(mime_type, ext)
            if fmt in ["wav", "mp3"]:
                with open(exp_path, "rb") as f:
                    b64_data = base64.b64encode(f.read()).decode("utf-8")
                return {
                    "type": "input_audio",
                    "input_audio": {
                        "data": b64_data,
                        "format": fmt
                    }
                }
            else:
                import subprocess, tempfile
                with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_f:
                    tmp_wav = tmp_f.name
                try:
                    subprocess.run(
                        ["ffmpeg", "-y", "-i", exp_path, "-ar", "16000", "-ac", "1", tmp_wav],
                        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
                    )
                    with open(tmp_wav, "rb") as f:
                        b64_data = base64.b64encode(f.read()).decode("utf-8")
                    return {
                        "type": "input_audio",
                        "input_audio": {
                            "data": b64_data,
                            "format": "wav"
                        }
                    }
                finally:
                    if os.path.exists(tmp_wav):
                        os.unlink(tmp_wav)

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
        # Intelligent Media Culling: Strip heavy multimodal attachments from older turns (> 4 turns)
        culled_count = 0
        culled_types = []
        if len(self.history) > 4:
            for i in range(len(self.history) - 4):
                msg = self.history[i]
                if msg.get("role") == "user" and isinstance(msg.get("content"), list):
                    new_content = []
                    modified = False
                    for part in msg["content"]:
                        if isinstance(part, dict) and part.get("type") in ("image_url", "file", "input_audio"):
                            ptype = part.get("type")
                            culled_types.append("image" if ptype == "image_url" else ("audio" if ptype == "input_audio" else "file"))
                            culled_count += 1
                            new_content.append({
                                "type": "text",
                                "text": "[Media attachment automatically culled to save tokens/memory]"
                            })
                            modified = True
                        else:
                            new_content.append(part)
                    if modified:
                        msg["content"] = new_content
        if culled_count > 0:
            self._notify_history_media_culled(self.history, culled_count, culled_types)
        return culled_count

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
        for name, response in responses:
            clean_resp = dict(response) if isinstance(response, dict) else {"result": str(response)}
            if 'media' in clean_resp:
                media_val = clean_resp.pop('media')
                if isinstance(media_val, list):
                    attached_media.extend(media_val)
                elif isinstance(media_val, str):
                    attached_media.append(media_val)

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

            self.history.append({
                "role": "tool",
                "tool_call_id": tool_call_id,
                "content": json.dumps(clean_resp)
            })

        if attached_media:
            is_low_token = self.settings.get("core.low-token-mode", False)
            if is_low_token:
                self.history.append({
                    "role": "user",
                    "content": "[Tool media attachments skipped: Low Token Mode is active]"
                })
            else:
                user_content_blocks = [
                    {"type": "text", "text": "[Attached media from tool execution]:"}
                ]
                for m_path in attached_media:
                    try:
                        media_block = self._prepare_media_block(m_path)
                        if media_block:
                            user_content_blocks.append(media_block)
                    except Exception as e:
                        logging.warning(f"Failed to attach tool media for ChatGPT {m_path}: {e}")
                        user_content_blocks.append({
                            "type": "text",
                            "text": f"[Error attaching media {m_path}: {e}]"
                        })
                self.history.append({
                    "role": "user",
                    "content": user_content_blocks
                })

        threading.Thread(target=self._process_thought, args=(
            None, None, False, None), daemon=True).start()

    def _reconcile_tool_calls(self):
        """
        Ensures every assistant message with 'tool_calls' is followed by matching
        'tool' messages responding to each 'tool_call_id' before any subsequent
        user or assistant message, or before the end of history.
        """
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
                            f"ChatGPTWorker synthesized dummy tool response for unfulfilled tool_call_id: {tid}")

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
            logging.error(f"ChatGPTWorker unhandled error in _process_thought: {e}", exc_info=True)
            self.error_occurred.emit(f"ChatGPT API Error: {e}")
        finally:
            self.is_processing = False
            self._clear_turn_effort_override()

    def _process_thought_inner(self, prompt=None, image_path=None, yolo=False, audio_path=None):

        history_snapshot_len = len(self.history)
        is_low_token = self.settings.get("core.low-token-mode", False)

        if prompt is not None:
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
                        media_block = self._prepare_media_block(image_path)
                        if media_block:
                            content_blocks.append(media_block)
                    except Exception as e:
                        self.error_occurred.emit(f"Image load error: {e}")
                        self.is_processing = False
                        return

            if audio_path:
                if is_low_token:
                    content_blocks.append(
                        {"type": "text", "text": "[Audio attachment skipped: Low Token Mode is active]"})
                else:
                    try:
                        mime_type = detect_mime_type(audio_path)
                        ext = os.path.splitext(audio_path)[1].lower()
                        fmt = audio_format_for_mime(mime_type, ext)
                        if fmt in ["wav", "mp3"]:
                            with open(audio_path, "rb") as f:
                                b64_audio = base64.b64encode(f.read()).decode("utf-8")
                            content_blocks.append({
                                "type": "input_audio",
                                "input_audio": {
                                    "data": b64_audio,
                                    "format": fmt
                                }
                            })
                        else:
                            import subprocess, tempfile
                            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_f:
                                tmp_wav = tmp_f.name
                            try:
                                subprocess.run(
                                    ["ffmpeg", "-y", "-i", audio_path, "-ar", "16000", "-ac", "1", tmp_wav],
                                    check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
                                )
                                with open(tmp_wav, "rb") as f:
                                    b64_audio = base64.b64encode(f.read()).decode("utf-8")
                                content_blocks.append({
                                    "type": "input_audio",
                                    "input_audio": {
                                        "data": b64_audio,
                                        "format": "wav"
                                    }
                                })
                            finally:
                                if os.path.exists(tmp_wav):
                                    os.unlink(tmp_wav)
                    except Exception as e:
                        logging.warning(f"Audio load error for ChatGPT: {e}, falling back to LocalSTT...")
                        from core.perception import ModalityFidelityRecord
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

            # If only a single text block, pass as plain string for simplicity
            if len(content_blocks) == 1 and content_blocks[0].get("type") == "text":
                user_msg = {"role": "user", "content": content_blocks[0]["text"]}
            else:
                user_msg = {"role": "user", "content": content_blocks}
            self.history.append(user_msg)

        self._reconcile_tool_calls()
        self._cull_media_from_history()
        models_to_attempt = [self.current_model]
        if self.current_model != self.light_model:
            models_to_attempt.append(self.light_model)

        for attempt_idx, model_name in enumerate(models_to_attempt):
            try:
                logging.debug(
                    f"Calling ChatGPT with message length {len(self.history)} using model {model_name}...")

                messages = [{"role": "system", "content": self.sys_instruct or ""}] + self.history

                kwargs = {
                    "model": model_name,
                    "messages": messages,
                    "stream": True,
                    "stream_options": {"include_usage": True}
                }
                configured_level = str(self.settings.get("core.chatgpt.thinking-level", "low")).lower()
                thinking_level = self._get_effective_thinking_level(configured_level)
                openai_effort = "high" if thinking_level == "max" else thinking_level
                if openai_effort in ["low", "medium", "high"]:
                    if any(prefix in model_name.lower() for prefix in ["o1", "o3", "o4", "gpt-6", "gpt-5"]):
                        kwargs["reasoning_effort"] = openai_effort

                if attempt_idx > 0 and model_name == getattr(self, "light_model", None):
                    self.current_model = model_name
                    self._emit_runtime_substrate_fallback(self._fallback_reason or "http_429_quota")
                elif not is_low_token:
                    self._light_fallback_active = False
                    self._fallback_reason = ""

                if self.openai_tools:
                    kwargs["tools"] = self.openai_tools

                full_text = ""
                tool_calls_data = {}
                total_tokens = 0

                stream = self.client.chat.completions.create(**kwargs)
                for chunk in stream:
                    if getattr(self, '_abort_flag', False):
                        self.is_processing = False
                        return

                    if getattr(chunk, 'usage', None):
                        u = chunk.usage
                        ct = getattr(u, 'completion_tokens', None)
                        tt = getattr(u, 'total_tokens', None)
                        if isinstance(ct, (int, float)) and ct > 0:
                            output_tokens = ct
                        if isinstance(tt, (int, float)) and tt > 0:
                            total_usage_tokens = tt

                    if not chunk.choices:
                        continue

                    delta = chunk.choices[0].delta
                    if getattr(delta, 'content', None):
                        full_text += delta.content

                    if getattr(delta, 'tool_calls', None):
                        for tc in delta.tool_calls:
                            idx = tc.index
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
                    raw_args = tc_item["arguments"]
                    try:
                        parsed_args = json.loads(raw_args) if raw_args else {}
                    except Exception:
                        parsed_args = {}

                    final_tool_calls.append({
                        "id": call_id,
                        "type": "function",
                        "function": {
                            "name": tc_item["name"],
                            "arguments": raw_args
                        }
                    })
                    function_calls.append(FunctionCallObject(tc_item["name"], parsed_args))

                # Build assistant message
                assistant_msg = {"role": "assistant"}
                if final_tool_calls:
                    assistant_msg["tool_calls"] = final_tool_calls
                    assistant_msg["content"] = full_text if full_text else None
                else:
                    from core.session_cache import sanitize_fake_tool_assistant_text
                    assistant_msg["content"] = sanitize_fake_tool_assistant_text(full_text or "")

                self.history.append(assistant_msg)
                self.current_model = model_name

                # Token tracking (excluding static system instruction and tool declarations)
                tokens = 0
                if 'output_tokens' in locals() and isinstance(output_tokens, (int, float)) and output_tokens > 0:
                    est_input_chars = sum(len(str(p)) for p in content_blocks) if ('content_blocks' in locals() and content_blocks) else 0
                    input_tokens = int(est_input_chars / 4)
                    tokens = int(output_tokens) + input_tokens
                elif 'total_usage_tokens' in locals() and isinstance(total_usage_tokens, (int, float)) and total_usage_tokens > 0:
                    tokens = int(total_usage_tokens)
                else:
                    est_content_chars = sum(len(str(p)) for p in content_blocks) if ('content_blocks' in locals() and content_blocks) else 0
                    tokens = int((est_content_chars + len(full_text)) / 4)

                if tokens > 0 and hasattr(self, 'tokens_consumed'):
                    self.tokens_consumed.emit(tokens)

                logging.debug(
                    f"About to emit thought_received. Text length: {len(full_text)}, Tools: {len(function_calls)}")
                self.thought_received.emit(full_text, function_calls)
                self.is_processing = False
                return

            except Exception as e:
                is_last_attempt = (attempt_idx == len(models_to_attempt) - 1)
                err_str = str(e)
                if not is_last_attempt:
                    logging.warning(
                        f"ChatGPT model {model_name} failed: {err_str}. Falling back to light model {self.light_model}...")
                    continue
                logging.error(f"ChatGPT API Error: {err_str}", exc_info=True)
                self.history = self.history[:history_snapshot_len]
                self.error_occurred.emit(f"ChatGPT API Error: {err_str}")
                self.is_processing = False
                return

    def reformulate_query(self, user_prompt: str, history: list) -> str:
        if not self.api_key or not history or not self.client:
            return user_prompt

        system_instruction = "You are a query reformulator. Your job is to rewrite the user's latest prompt to be standalone and context-independent by resolving any pronouns or ambiguous references using the provided conversation history. Output ONLY the rewritten query, nothing else. If the query is already standalone, output it exactly as is."

        prompt = "Conversation History:\n"
        for sender, text in history[-5:]:
            prompt += f"{sender}: {text}\n"
        prompt += f"\nUser's Latest Prompt: {user_prompt}\n\nRewritten Query:"

        try:
            light_model = self.settings.get("core.chatgpt.light-model", "")
            if not light_model:
                legacy_l = self.settings.get("core.chatgpt.light-models", ["gpt-6-luna"])
                light_model = legacy_l[0] if isinstance(legacy_l, list) and legacy_l else "gpt-6-luna"

            response = self.client.chat.completions.create(
                model=light_model,
                messages=[
                    {"role": "system", "content": system_instruction},
                    {"role": "user", "content": prompt}
                ],
                max_tokens=100
            )
            if response.choices and response.choices[0].message and response.choices[0].message.content:
                return response.choices[0].message.content.strip()
            return user_prompt
        except Exception as e:
            logging.warning(f"ChatGPT Reformulator API Error: {e}")
            return user_prompt

    @classmethod
    def fetch_available_models(cls, api_key: str = None) -> list:
        """
        Queries OpenAI's models.list() endpoint to fetch active GPT/chat models.
        Returns a sorted list of model ID strings (e.g. 'gpt-4o', 'o3-mini').
        """
        if not api_key:
            raise ValueError("OpenAI API key is required to fetch available models.")
        import openai
        client = openai.OpenAI(api_key=api_key.strip())
        models = []
        excluded_prefixes = ("whisper", "tts", "dall-e", "text-embedding", "embedding", "moderation", "babbage", "davinci")
        for m in client.models.list():
            m_id = getattr(m, "id", "")
            if not m_id:
                continue
            lower_id = m_id.lower()
            if any(lower_id.startswith(ex) for ex in excluded_prefixes):
                continue
            if any(p in lower_id for p in ["gpt", "o1", "o3", "chat"]):
                models.append(m_id)
        sorted_models = sorted(list(set(models)), key=lambda s: s.lower())
        logging.getLogger("core.ChatGptWorker").info(f"Successfully fetched {len(sorted_models)} models from OpenAI catalog.")
        return sorted_models
