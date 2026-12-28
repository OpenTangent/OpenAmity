import threading
import logging
from google import genai
from google.genai import types
from dotenv import load_dotenv
from .base_cognitive_worker import (
    TurnUsage,
    compute_effective_billed_tokens,
    safe_nonneg_int,
)
from .events import Signal
from .settings_manager import SettingsManager
from .subagent_file_tools import SubagentFilePolicy, SubagentFileToolset

load_dotenv()

SUBAGENT_ALLOWED_CEREBRUM_TOOLS = frozenset({"DateTime"})
SUBAGENT_ALLOWED_CEREBRUM_COMMANDS = frozenset(
    {"Browser_search", "Browser_view_page", "Browser_download_image"}
)


def is_subagent_cerebrum_command_allowed(function_name: str) -> bool:
    """Return True if *function_name* is permitted for subagent execution."""
    if not function_name or "_" not in function_name:
        return False
    fn_lower = function_name.lower()
    if fn_lower in {c.lower() for c in SUBAGENT_ALLOWED_CEREBRUM_COMMANDS}:
        return True
    skill_prefix = function_name.split("_", 1)[0].lower()
    allowed_tools_lower = {t.lower() for t in SUBAGENT_ALLOWED_CEREBRUM_TOOLS}
    if skill_prefix in allowed_tools_lower:
        return True
    if skill_prefix.endswith("tool") and skill_prefix[:-4] in allowed_tools_lower:
        return True
    return False


class SubagentWorker:
    def __init__(self, subagent_id, orchestrator, model_tier="light", file_policy=None):
        self.subagent_id = subagent_id
        self.orchestrator = orchestrator
        self.agent_id = orchestrator.agent_id
        self.model_tier = model_tier
        self.file_policy = file_policy if file_policy is not None else SubagentFilePolicy()
        self.file_toolset = SubagentFileToolset(
            self.file_policy,
            orchestrator=self.orchestrator,
            subagent_id=self.subagent_id,
        )
        self.settings = SettingsManager(agent_id=self.agent_id)
        self.api_key = self.settings.get_env("GEMINI_API_KEY")
        self.thought_received = Signal()  # text, function_calls
        self.usage_reported = Signal()  # TurnUsage
        self.error_occurred = Signal()  # str
        self.is_processing = False
        self.available = False

        self.logger = logging.getLogger(f"subagent.{subagent_id}")

        if not self.api_key:
            self.logger.error(
                f"[Subagent {self.subagent_id}] GEMINI_API_KEY not found in .env")
        else:
            try:
                self.client = genai.Client(api_key=self.api_key)
                self.available = True
            except Exception as e:
                self.logger.error(
                    f"[Subagent {self.subagent_id}] Error initializing Gemini Client: {e}")

        self.settings.get("core.low-token-mode", False)
        if self.model_tier == "standard":
            model = self.settings.get("core.gemini.model", "")
            if not model:
                legacy = self.settings.get("core.gemini.gemini-models", ["gemini-3.8-flash"])
                model = legacy[0] if isinstance(legacy, list) and legacy else "gemini-3.8-flash"
        else:
            model = self.settings.get("core.gemini.light-model", "")
            if not model:
                legacy_l = self.settings.get("core.gemini.light-models", ["gemini-3.5-flash-lite"])
                model = legacy_l[0] if isinstance(legacy_l, list) and legacy_l else "gemini-3.5-flash-lite"

        self.thinking_models = [model]
        self.current_model = model
        self.thinker_chat = None
        self._abort_flag = False
        self._process_lock = threading.Lock()

        self.setup_session()

    def setup_session(self):
        if not self.available:
            return

        sys_instruct = (
            f"You are a subagent with ID {self.subagent_id}. You operate in the background to assist the primary agent. "
            "You must be concise, objective, and task-oriented. You will not interact directly with the user. "
            "Your output is read by the primary agent, so deliver exactly what is asked."
        )
        sys_instruct += f"\n\n{self.file_policy.describe_for_prompt()}"
        sys_instruct += (
            "\n\nCRITICAL INSTRUCTION: You must output your internal reasoning as plain text BEFORE invoking any tool(s). "
            "You MUST invoke your intended tool(s) in the EXACT SAME TURN immediately following your reasoning. "
            "If you intend to use tools don't end your turn after your reasoning, you must emit the tool call(s) in that same turn."
        )

        # Load restricted tools from Cerebrum plus optional scoped file tools
        tool_declarations = []
        cerebrum = getattr(self.orchestrator, "cerebrum", None)
        tools_map = getattr(cerebrum, "tools", None)
        if tools_map is not None and hasattr(tools_map, "items"):
            for _name, tool in tools_map.items():
                for decl in tool.get_tool_declarations():
                    if is_subagent_cerebrum_command_allowed(decl.get("name", "")):
                        tool_declarations.append(decl)

        tool_declarations.extend(self.file_toolset.get_tool_declarations())

        tool_list = []
        if tool_declarations:
            func_declarations = []
            for t in tool_declarations:
                func_declarations.append(types.FunctionDeclaration(
                    name=t['name'],
                    description=t['description'],
                    parameters=t.get('parameters')
                ))
            if func_declarations:
                tool_list.append(types.Tool(
                    function_declarations=func_declarations))

        thinking_level = str(self.settings.get("core.gemini.thinking-level", "low")).lower()
        budget_map = {"low": 1024, "medium": 4096, "high": 16384, "max": -1}
        thinking_budget = budget_map.get(thinking_level, 1024)
        thinking_config = None
        if hasattr(types, 'ThinkingConfig'):
            try:
                thinking_config = types.ThinkingConfig(thinking_budget=thinking_budget)
            except Exception:
                thinking_config = None

        self.thinker_config = types.GenerateContentConfig(
            system_instruction=sys_instruct,
            tools=tool_list if tool_list else None,
            thinking_config=thinking_config,
            automatic_function_calling=types.AutomaticFunctionCallingConfig(
                disable=True)
        )

        try:
            self.thinker_chat = self.client.chats.create(
                model=self.current_model, config=self.thinker_config)
            self.logger.info(
                f"[Subagent {self.subagent_id}] Session initialized with {self.current_model}.")
        except Exception as e:
            self.logger.error(
                f"[Subagent {self.subagent_id}] Failed to start session: {e}")
            self.available = False

    def abort(self):
        self._abort_flag = True
        self.is_processing = False

    def send_prompt(self, prompt: str):
        if not self.available or not self.thinker_chat:
            self.error_occurred.emit("Subagent session not available.")
            return

        self._abort_flag = False
        self.is_processing = True
        threading.Thread(target=self._process_thought,
                         args=([prompt],), daemon=True).start()

    def send_function_responses(self, responses: list):
        if not self.available or not self.thinker_chat:
            return

        self._abort_flag = False
        self.is_processing = True
        parts = []
        for name, response in responses:
            clean_resp = dict(response) if isinstance(response, dict) else {"result": str(response)}
            clean_resp.pop('media', None)
            parts.append(types.Part.from_function_response(name=name, response=clean_resp))
        threading.Thread(target=self._process_thought,
                         args=(parts,), daemon=True).start()

    def send_function_response(self, name: str, response: dict):
        self.send_function_responses([(name, response)])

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
        Ensures any unfulfilled function calls in the subagent chat history or pending turn
        have matching function responses synthesized before sending to the Gemini API.
        """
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
                        expected_fcs.append(fc.name)
                if expected_fcs:
                    next_turn = history[i + 1]
                    if getattr(next_turn, 'role', None) == 'user':
                        answered = []
                        for p in getattr(next_turn, 'parts', []) or []:
                            fr = getattr(p, 'function_response', None)
                            if fr and getattr(fr, 'name', None):
                                answered.append(fr.name)
                        missing_parts = []
                        for name in expected_fcs:
                            if name in answered:
                                answered.remove(name)
                            else:
                                missing_parts.append(types.Part.from_function_response(
                                    name=name,
                                    response={"result": "[Action cancelled or interrupted by system]"}
                                ))
                                self.logger.warning(
                                    f"[Subagent {self.subagent_id}] Synthesized dummy function response for unfulfilled function_call: {name}")
                        if missing_parts:
                            next_turn.parts = missing_parts + (getattr(next_turn, 'parts', []) or [])

        # 2. Check the final turn in history for unfulfilled function calls
        last_turn = history[-1]
        if getattr(last_turn, 'role', None) == 'model':
            expected_fcs = []
            for p in getattr(last_turn, 'parts', []) or []:
                fc = getattr(p, 'function_call', None)
                if fc and getattr(fc, 'name', None):
                    expected_fcs.append(fc.name)

            if expected_fcs:
                answered_in_content = []
                for item in content:
                    fr = getattr(item, 'function_response', None)
                    if fr and getattr(fr, 'name', None):
                        answered_in_content.append(fr.name)

                missing_parts = []
                for name in expected_fcs:
                    if name in answered_in_content:
                        answered_in_content.remove(name)
                    else:
                        missing_parts.append(types.Part.from_function_response(
                            name=name,
                            response={"result": "[Action cancelled or interrupted by system]"}
                        ))
                        self.logger.warning(
                            f"[Subagent {self.subagent_id}] Synthesized dummy function response for unfulfilled function_call: {name}")

                if missing_parts:
                    content = missing_parts + list(content)

        return content

    def _report_usage(self, usage: TurnUsage) -> None:
        """Emits `usage_reported` and reports real API spend to parent `telemetry_store` (fail-soft)."""
        if usage is None:
            return
        try:
            sig = getattr(self, "usage_reported", None)
            if sig is not None:
                sig.emit(usage)
        except Exception as exc:
            self.logger.debug(
                f"[Subagent {self.subagent_id}] usage_reported emit skipped: {exc}"
            )

        try:
            orch = getattr(self, "orchestrator", None)
            ts = getattr(orch, "telemetry_store", None) if orch is not None else None
            if ts is None or not callable(getattr(ts, "record_token_consumption", None)):
                return
            if (
                usage.fatigue_delta_tokens <= 0
                and usage.total_api_tokens <= 0
                and usage.effective_billed_tokens <= 0
            ):
                return
            low_token = False
            try:
                low_token = bool(self.settings.get("core.low-token-mode", False)) if self.settings else False
            except Exception:
                low_token = False
            ts.record_token_consumption(
                tokens=usage.fatigue_delta_tokens or usage.effective_billed_tokens or usage.total_api_tokens,
                turn_kind="subagent",
                provider_id=usage.provider_id,
                low_token_mode=low_token,
                prompt_tokens=usage.prompt_tokens,
                cached_read_tokens=usage.cached_read_tokens,
                cache_write_tokens=usage.cache_write_tokens,
                output_tokens=usage.output_tokens,
                thoughts_tokens=usage.thoughts_tokens,
                total_api_tokens=usage.total_api_tokens,
                effective_billed_tokens=usage.effective_billed_tokens,
                model_id=usage.model_id,
            )
        except Exception as exc:
            self.logger.debug(
                f"[Subagent {self.subagent_id}] Parent telemetry_store report skipped: {exc}"
            )

    def _process_thought(self, content):
        with self._process_lock:
            self._process_thought_locked(content)

    def _process_thought_locked(self, content):
        from core.logger_config import agent_id_var
        if hasattr(self, 'agent_id'):
            agent_id_var.set(self.agent_id)

        self.logger.info(f"[Subagent {self.subagent_id}] Processing prompt...")

        content = self._reconcile_tool_calls(content)

        try:
            response_stream = self.thinker_chat.send_message_stream(
                message=content)
            full_text = ""
            function_calls = []
            last_usage_metadata = None

            for chunk in response_stream:
                if self._abort_flag:
                    self.is_processing = False
                    return

                um = getattr(chunk, 'usage_metadata', None)
                if um is not None:
                    last_usage_metadata = um

                if getattr(chunk, 'parts', None):
                    for part in chunk.parts:
                        if getattr(part, 'text', None):
                            full_text += part.text
                if chunk.function_calls:
                    function_calls.extend(chunk.function_calls)

            est_input_chars = sum(len(str(p)) for p in content) if content else 0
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
                total_api = max(reported_total, prompt_tokens + output_tokens + thoughts_tokens)
                effective_billed = compute_effective_billed_tokens(
                    uncached_input_tokens=uncached_in,
                    cached_read_tokens=cached_read,
                    cache_write_tokens=0,
                    output_tokens=output_tokens,
                    additive_thoughts_tokens=thoughts_tokens,
                )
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
                provider_id="gemini",
                model_id=str(getattr(self, "current_model", "") or ""),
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
            self._report_usage(turn_usage)

            if full_text:
                self.logger.info(
                    f"[Subagent {self.subagent_id}] Thought: {full_text.strip()}")
            if function_calls:
                funcs = ", ".join([f.name for f in function_calls])
                self.logger.info(
                    f"[Subagent {self.subagent_id}] Function Calls: {funcs}")

            self.is_processing = False
            self.thought_received.emit(full_text, function_calls)

        except Exception as e:
            self.logger.error(
                f"[Subagent {self.subagent_id}] Error during execution: {e}")
            self.is_processing = False
            self.error_occurred.emit(str(e))
