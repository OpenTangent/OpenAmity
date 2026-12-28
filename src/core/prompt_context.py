"""Provider-specific system prompt budgets and prospective-context replacement.

UTF-8 bytes are deliberately used as a conservative text-token bound rather
than a chars/4 guess. The configured context limit is an operator contract,
not claimed automatic discovery. History/tool/output reserves are explicit.
"""
import contextlib
import json
import re

MEMORY_BEGIN = "[OPENAMITY_MEMORY_BEGIN]"
MEMORY_END = "[OPENAMITY_MEMORY_END]"

WORKER_CRITICAL_INSTRUCTION = (
    "CRITICAL INSTRUCTION: Plain text is silent internal monologue; emit native tool calls in the same turn "
    "(never imitate '[Tool invocation: ...]'); a turn with zero tool calls halts your loop."
)
WORKER_AUTONOMOUS_SPEECH_INSTRUCTION = (
    "AUTONOMOUS SPEECH INSTRUCTION: In LOCAL_GUI you only speak via Speaker_speak_aloud "
    "(Speaker_output_text for non-speakable data)."
)
WORKER_STATIC_INSTRUCTIONS = (
    f"{WORKER_CRITICAL_INSTRUCTION}\n\n{WORKER_AUTONOMOUS_SPEECH_INSTRUCTION}"
)


def inject_static_worker_instructions(system_instruction: str, extra: str = "") -> str:
    """Insert static worker directives before MEMORY_BEGIN so dynamic memory stays trailing."""
    base = system_instruction or ""
    directive = extra or WORKER_STATIC_INSTRUCTIONS
    if "CRITICAL INSTRUCTION:" in base and "AUTONOMOUS SPEECH INSTRUCTION:" in base:
        return base
    idx = base.find(MEMORY_BEGIN)
    if idx >= 0:
        prefix = base[:idx].rstrip()
        suffix = base[idx:]
        return f"{prefix}\n\n{directive}\n\n{suffix}" if prefix else f"{directive}\n\n{suffix}"
    return f"{base}\n\n{directive}" if base else directive


def split_system_prompt_for_caching(system_instruction: str):
    """Split prompt into (static_prefix, dynamic_memory_block) at MEMORY_BEGIN."""
    text = system_instruction or ""
    idx = text.find(MEMORY_BEGIN)
    if idx <= 0:
        return text, ""
    return text[:idx].rstrip("\n"), text[idx:]


def format_prompt_footprint(system_instruction: str, tool_declarations=None) -> str:
    """Summarize UTF-8 bytes and estimated tokens for static prefix, dynamic block, and tools."""
    static_part, dynamic_part = split_system_prompt_for_caching(system_instruction or "")
    static_b = len(static_part.encode("utf-8"))
    dynamic_b = len(dynamic_part.encode("utf-8"))
    tools_b = len(json.dumps(tool_declarations or [], ensure_ascii=False).encode("utf-8"))
    total_b = static_b + dynamic_b + tools_b
    return (
        f"Static={static_b}B (~{len(static_part)//4} tok) | "
        f"Dynamic={dynamic_b}B (~{len(dynamic_part)//4} tok) | "
        f"Tools={tools_b}B (~{tools_b//4} tok) | "
        f"Total={total_b}B (~{total_b//4} tok)"
    )


def compute_prompt_byte_breakdown(
    system_instruction: str,
    tool_declarations=None,
    *,
    budget_limit=None,
    organ_stats=None,
):
    """Returns structured UTF-8 byte breakdown for Step 6 `PerceptionTrace`."""
    static_part, dynamic_part = split_system_prompt_for_caching(system_instruction or "")
    static_b = len(static_part.encode("utf-8"))
    dynamic_b = len(dynamic_part.encode("utf-8"))
    tools_b = len(json.dumps(tool_declarations or [], ensure_ascii=False).encode("utf-8"))
    prosp_b = 0
    prosp_marker = "--- Morphological Memory (Prospective Attractors"
    p_idx = dynamic_part.find(prosp_marker)
    if p_idx >= 0:
        end_idx = dynamic_part.find(MEMORY_END, p_idx)
        slice_str = dynamic_part[p_idx:end_idx] if end_idx >= 0 else dynamic_part[p_idx:]
        prosp_b = len(slice_str.strip().encode("utf-8"))
    o_stats = organ_stats if isinstance(organ_stats, dict) else {}
    return {
        "static_bytes": static_b,
        "dynamic_bytes": dynamic_b,
        "tools_bytes": tools_b,
        "total_bytes": static_b + dynamic_b + tools_b,
        "interoception_bytes": int(o_stats.get("interoception_bytes", 0) or 0),
        "playbook_bytes": int(o_stats.get("playbook_bytes", 0) or 0),
        "prospective_bytes": prosp_b,
        "budget_limit_bytes": int(budget_limit) if isinstance(budget_limit, int) and budget_limit > 0 else 0,
    }


def selected_provider(settings):
    provider = settings.get("core.api-provider", "gemini")
    return "chatgpt" if provider == "openai" else provider


# Conservative UTF-8 bytes-per-token conversion for serialized JSON tool schemas.
# Real JSON tool declarations average ~3.5-4.0 B/tok; 2 B/tok preserves the
# module's conservative budget contract against dense punctuation or multi-byte
# descriptions without subtracting raw bytes 1:1 from context_tokens (which
# previously crashed 64K-context models with ~65KB tool schemas).
TOOL_SCHEMA_BYTES_PER_TOKEN = 2


def prompt_byte_limit(settings, tool_declarations=None):
    provider = selected_provider(settings)
    from core.cognitive_tiers import resolve_provider_tier_config
    model = resolve_provider_tier_config(settings, provider)["model"]
    limits = settings.get("core.provider_context_limits", {}) or {}
    entry = limits.get(f"{provider}/{model}", limits.get(provider, limits.get("default", {})))
    if not isinstance(entry, dict):
        raise ValueError("Provider context budget must be an object")
    def positive(name, default, zero=False):
        value = entry.get(name, default)
        if isinstance(value, bool) or not isinstance(value, int) or value < (0 if zero else 1):
            raise ValueError(f"Invalid provider budget {name}")
        return value
    context = positive("context_tokens", 131072)
    output = positive("output_reserve_tokens", 4096, True)
    history = positive("history_reserve_tokens", 8192, True)
    framing = positive("framing_reserve_tokens", 1024, True)
    tools_bytes = (
        len(json.dumps(tool_declarations, ensure_ascii=False).encode("utf-8"))
        if tool_declarations
        else 0
    )
    tools_tokens = (tools_bytes + TOOL_SCHEMA_BYTES_PER_TOKEN - 1) // TOOL_SCHEMA_BYTES_PER_TOKEN
    remaining = context - output - history - framing - tools_tokens
    if remaining < 1:
        raise ValueError(f"No system prompt budget remains for {provider}/{model}")
    return remaining


def fit_system_prompt(text, settings, tools=None):
    fitted, _ = fit_system_prompt_with_stats(text, settings, tools)
    return fitted


def fit_system_prompt_with_stats(text, settings, tools=None):
    """Fits `text` within provider UTF-8 byte budget and returns `(fitted_text, stats)`."""
    limit = prompt_byte_limit(settings, tools)
    orig_bytes = len(text.encode("utf-8"))
    if orig_bytes <= limit:
        return text, {"truncated": 0, "dropped_bytes": 0}
    start = text.find(MEMORY_BEGIN)
    end = text.find(MEMORY_END, start)
    if start < 0 or end < 0:
        raise ValueError("Protected system instructions exceed provider budget")
    before = text[:start + len(MEMORY_BEGIN)]
    after = text[end:]
    notice = "\n[Notice: memory context truncated to configured provider budget]\n"
    space = limit - len((before + notice + after).encode("utf-8"))
    if space < 0:
        raise ValueError("Identity/manual exceed provider system budget; refusing truncation")
    dynamic_raw = text[start + len(MEMORY_BEGIN):end]
    dynamic_bytes = len(dynamic_raw.encode("utf-8"))
    dynamic = dynamic_raw.encode("utf-8")[:space].decode("utf-8", errors="ignore")
    fitted = before + dynamic + notice + after
    dropped = max(0, dynamic_bytes - len(dynamic.encode("utf-8")))
    return fitted, {"truncated": 1, "dropped_bytes": dropped}


def _truncate_utf8_bytes(text: str, max_bytes: int) -> str:
    if max_bytes <= 0 or not text:
        return ""
    encoded = text.encode("utf-8")
    if len(encoded) <= max_bytes:
        return text
    ellipsis = "..."
    avail = max(0, max_bytes - len(ellipsis))
    return encoded[:avail].decode("utf-8", errors="ignore").rstrip() + (ellipsis if avail > 0 else "")


def inject_organ_fragments_into_memory_block(
    prompt: str,
    interoception_fragments=None,
    playbook_fragments=None,
    *,
    max_dynamic_bytes=None,
):
    """Priority-arbitrated injection of Pillar 7 wake fragments inside MEMORY_BEGIN..MEMORY_END.

    Priority order (strictly preserving static prefix byte-for-byte):
      1. Mirrors (`S1/S2` + active counterparty) + wake header + continuity (ALWAYS claims first)
      2. CognitivePlaybookProvider fragments (Layer 0.5 Playbook / Blind Spots; placed right after Mirrors)
      3. InteroceptionProvider fragments
      4. Morphological Prospective Attractors (yields first under tight dynamic budgets)
    """
    intero = [str(f).strip() for f in (interoception_fragments or []) if isinstance(f, str) and f.strip()]
    playbooks = [str(f).strip() for f in (playbook_fragments or []) if isinstance(f, str) and f.strip()]
    stats = {
        "interoception_bytes": 0,
        "playbook_bytes": 0,
        "dropped_count": 0,
        "dropped_bytes": 0,
    }
    if not intero and not playbooks and max_dynamic_bytes is None:
        return prompt, stats

    start = prompt.find(MEMORY_BEGIN)
    end = prompt.find(MEMORY_END, start)
    if start < 0 or end < 0:
        return prompt, stats

    before_begin = prompt[:start + len(MEMORY_BEGIN)]
    after_end = prompt[end:]
    dynamic_inner = prompt[start + len(MEMORY_BEGIN):end]

    if not intero and not playbooks:
        if max_dynamic_bytes is None or len(dynamic_inner.encode("utf-8")) <= int(max_dynamic_bytes):
            return prompt, stats

    prosp_marker = "--- Morphological Memory (Prospective Attractors"
    prosp_idx = dynamic_inner.find(prosp_marker)
    if prosp_idx >= 0:
        core_block = dynamic_inner[:prosp_idx].rstrip()
        prospective_block = dynamic_inner[prosp_idx:].strip()
    else:
        core_block = dynamic_inner.rstrip()
        prospective_block = ""

    mirror_head = core_block
    core_tail = ""
    core_marker_idx = -1
    for marker in ("[Memory Status:", "--- Short-Term Memory", "[Active Spine]"):
        m_idx = core_block.find(marker)
        if m_idx >= 0 and (core_marker_idx < 0 or m_idx < core_marker_idx):
            core_marker_idx = m_idx
    if core_marker_idx >= 0:
        mirror_head = core_block[:core_marker_idx].rstrip()
        core_tail = core_block[core_marker_idx:].strip()

    remaining = None
    if max_dynamic_bytes is not None:
        core_bytes = len(core_block.encode("utf-8"))
        # Reserve tiny framing slack for section newlines
        remaining = max(0, int(max_dynamic_bytes) - core_bytes - 16)

    def _claim_fragments(fragments, stat_key):
        nonlocal remaining
        accepted = []
        for frag in fragments:
            frag_bytes = len(frag.encode("utf-8"))
            if remaining is None:
                accepted.append(frag)
                stats[stat_key] += frag_bytes
                continue
            sep_cost = 2
            if remaining >= frag_bytes + sep_cost:
                accepted.append(frag)
                remaining -= (frag_bytes + sep_cost)
                stats[stat_key] += frag_bytes
            elif remaining >= 64:
                clipped = _truncate_utf8_bytes(frag, remaining - sep_cost)
                if clipped:
                    clipped_bytes = len(clipped.encode("utf-8"))
                    accepted.append(clipped)
                    stats[stat_key] += clipped_bytes
                    stats["dropped_count"] += 1
                    stats["dropped_bytes"] += max(0, frag_bytes - clipped_bytes)
                    remaining = 0
                else:
                    stats["dropped_count"] += 1
                    stats["dropped_bytes"] += frag_bytes
            else:
                stats["dropped_count"] += 1
                stats["dropped_bytes"] += frag_bytes
        return accepted

    # Layer 0.5 Playbook / Blind Spots claim budget BEFORE Interoception and Prospective Attractors.
    kept_playbooks = _claim_fragments(playbooks, "playbook_bytes")
    kept_intero = _claim_fragments(intero, "interoception_bytes")

    kept_prospective = prospective_block
    if prospective_block and remaining is not None:
        prosp_bytes = len(prospective_block.encode("utf-8"))
        if remaining >= prosp_bytes + 2:
            remaining -= (prosp_bytes + 2)
        elif remaining >= 80:
            clipped = _truncate_utf8_bytes(prospective_block, remaining - 2)
            stats["dropped_count"] += 1
            stats["dropped_bytes"] += max(0, prosp_bytes - len(clipped.encode("utf-8")))
            kept_prospective = clipped
            remaining = 0
        else:
            stats["dropped_count"] += 1
            stats["dropped_bytes"] += prosp_bytes
            kept_prospective = ""

    # Order: Mirrors -> Playbook/Blind Spots -> STM/Status/Active Spine -> Interoception -> Prospective
    sections = [mirror_head] if mirror_head else []
    sections.extend(kept_playbooks)
    if core_tail:
        sections.append(core_tail)
    sections.extend(kept_intero)
    if kept_prospective:
        sections.append(kept_prospective)

    rebuilt_dynamic = "\n\n".join(sections) + "\n"
    return before_begin + rebuilt_dynamic + after_end, stats


def replace_memory_context(prompt, context):
    # Replace the one dynamic memory block, preserving identity and manual.
    start = prompt.find(MEMORY_BEGIN)
    end = prompt.find(MEMORY_END, start)
    if start < 0 or end < 0:
        raise ValueError("System prompt has no replaceable memory block")
    dynamic = prompt[start + len(MEMORY_BEGIN):end]
    # Prospective anchors are the final dynamic section. Keep mirrors/ST.
    marker = dynamic.find("--- Morphological Memory (Prospective Attractors")
    if marker >= 0:
        dynamic = dynamic[:marker]
    dynamic = re.sub(r"\n\[Prospective rule:[^\n]*\]\n.*", "", dynamic, flags=re.S)
    rule = "\n[Prospective rule: the latest system memory block replaces all lower-revision prospective tool/history context.]\n"
    return prompt[:start + len(MEMORY_BEGIN)] + dynamic + rule + context + "\n" + prompt[end:]



class MemoryContextWorkerMixin:
    def update_system_instruction(self, system_instruction):
        """Update system policy without dropping tool-call/result history."""
        if getattr(self, "_append_worker_static_instructions", False):
            system_instruction = inject_static_worker_instructions(system_instruction or "")
        text = fit_system_prompt(system_instruction, self.settings, getattr(self, "tools", None))
        lock = getattr(self, "_history_lock", None) or getattr(self, "_chat_lock", None)
        with (lock if lock is not None else contextlib.nullcontext()):
            # Gemini chat config is captured at creation; recreate with unchanged
            # history so the next function response uses the updated system block.
            if getattr(self, "thinker_chat", None) is not None:
                config = self.thinker_config.model_copy(update={"system_instruction": text})
                history = self._get_chat_history()
                chat = self.client.chats.create(model=self.current_thinker_model, config=config, history=history)
                self.thinker_config = config
                self.thinker_chat = chat
            self.sys_instruct = text
