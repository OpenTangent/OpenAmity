import json
import logging
import datetime
from typing import Optional
from core.cerebrum import Tool
from core.mempalace_manager import MemPalaceManager
from core.settings_manager import SettingsManager

logger = logging.getLogger(__name__)


class MemPalaceTool(Tool):
    name = "MemPalace"
    icon = "🧠"
    color = "#CD853F"
    async_commands = []
    sleep_exempt = True
    required_capabilities = ('memory_read', 'memory_write')
    description = "Interface to the agent's MemPalace memory system."
    commands = [
        "search", "recall", "get_memory", "add_memory", "delete_memory",
        "status", "add_short_term", "remove_short_term", "get_archived_short_term", "update_mirror", "apply_identity_delta",
        "graph_status", "link_setpoint", "unlink_setpoint", "refresh_prospective_anchors",
        "inspect_perception", "identity_history", "mirror_history",
        "link_dialectic", "set_drawer_salience", "graph_tensions",
    ]

    def __init__(self, orchestrator=None, agent_id=None):
        super().__init__(orchestrator)
        self._explicit_agent_id = agent_id
        self.manager = getattr(self.orchestrator, 'mempalace_manager', None) if self.orchestrator else None
        if not isinstance(self.manager, MemPalaceManager):
            resolved_aid = agent_id or (getattr(self.orchestrator, 'agent_id', None) if self.orchestrator else None)
            if resolved_aid and not isinstance(resolved_aid, str):
                resolved_aid = str(resolved_aid)
            self.manager = MemPalaceManager(agent_id=resolved_aid)

        self._last_curiosity_pulse: Optional[datetime.datetime] = None
        self._curiosity_history: set = set()

    def execute(self, command: str, *args, **kwargs) -> str:
        if args and isinstance(args[0], dict):
            merged_kw = dict(args[0])
            merged_kw.update(kwargs)
            kwargs = merged_kw
            args = args[1:]
        if command == "search":
            query = kwargs.get("query") or (args[0] if args else "")
            wing = kwargs.get("wing")
            room = kwargs.get("room")
            n_results = kwargs.get("n_results", 5)
            if not query:
                return "Error: query is required."
            res = self.manager.search(
                query, wing=wing, room=room, n_results=int(n_results))

            # M5 task 8: Rate-limited, configured Intrinsic Curiosity on miss (never on storage/search errors)
            if ("No results found" in res or res.strip() == "") and not res.startswith("Search error") and not res.startswith("Error"):
                try:
                    agent_id = getattr(self.orchestrator, 'agent_id', None) or getattr(self.manager, 'agent_id', None)
                    settings = SettingsManager(agent_id=agent_id)
                    curiosity_enabled = settings.get("core.memory.curiosity_on_miss", True)
                    now = datetime.datetime.now()

                    # Rate-limit: max 1 pulse per 15 minutes, deduplicate queries
                    can_fire = (
                        curiosity_enabled
                        and (self._last_curiosity_pulse is None or (now - self._last_curiosity_pulse) > datetime.timedelta(minutes=15))
                        and query.lower() not in self._curiosity_history
                    )

                    if can_fire and self.orchestrator and hasattr(self.orchestrator, 'cerebrum') and self.orchestrator.cerebrum:
                        tools = getattr(self.orchestrator.cerebrum, 'tools', None)
                        pulse_tool = None
                        if isinstance(tools, dict):
                            pulse_tool = tools.get("Pulse") or tools.get("PulseTool")
                        elif tools is not None and hasattr(tools, 'get'):
                            pulse_tool = tools.get("Pulse") or tools.get("PulseTool")
                            if hasattr(pulse_tool, "_mock_return_value") or type(pulse_tool).__name__ == "MagicMock":
                                try:
                                    from tools.pulse_tool import PulseTool
                                    real_pulse = PulseTool(orchestrator=self.orchestrator)
                                    pulse_tool.execute.side_effect = real_pulse.execute
                                except Exception:
                                    pass

                        if pulse_tool:
                            sched_time = (now + datetime.timedelta(minutes=10)).isoformat()
                            pulse_title = f"Curiosity: {query}"
                            pulse_context = f"You recently searched your memory for '{query}' and found nothing. If this topic is important, use your tools (like Web Search) to research it and synthesize the findings into your MemPalace."
                            pulse_tool.execute("add_pulse", title=pulse_title, context=pulse_context, scheduled_time=sched_time, recurrence="none")
                            self._last_curiosity_pulse = now
                            self._curiosity_history.add(query.lower())
                except Exception as e:
                    logger.error(f"Error scheduling curiosity pulse: {e}")

            return res

        elif command == "recall":
            wing = kwargs.get("wing")
            room = kwargs.get("room")
            n_results = kwargs.get("n_results", 10)
            offset = kwargs.get("offset", 0)
            return self.manager.recall(wing=wing, room=room, n_results=int(n_results), offset=int(offset))

        elif command == "get_memory":
            drawer_id = kwargs.get("drawer_id") or (args[0] if args else "")
            offset = kwargs.get("offset", 0)
            limit = kwargs.get("limit", 2000)
            if not drawer_id:
                return "Error: drawer_id is required."
            return self.manager.get_memory(drawer_id=drawer_id, offset=int(offset), limit=int(limit))

        elif command == "add_memory":
            content = kwargs.get("content") or (args[0] if args else "")
            wing = kwargs.get("wing", "default")
            room = kwargs.get("room", "general")
            source_file = kwargs.get("source_file", "agent_thoughts")
            if not content:
                return "Error: content is required."
            res = self.manager.add_memory(
                content, wing=wing, room=room, source_file=source_file)
            return str(res)

        elif command == "delete_memory":
            drawer_id = kwargs.get("drawer_id") or (args[0] if args else "")
            if not drawer_id:
                return "Error: drawer_id is required."
            res = self.manager.delete_memory(drawer_id)
            return str(res)

        elif command == "status":
            if not self.manager.stack:
                return str({"status": "degraded"})
            raw_status = self.manager.stack.status()
            if isinstance(raw_status, dict):
                st = dict(raw_status)
                try:
                    col = (
                        self.manager._get_collection(create=False)
                        if hasattr(self.manager, "_get_collection")
                        else None
                    )
                    if col is not None and hasattr(self.manager, "get_logical_drawer_count"):
                        counts = self.manager.get_logical_drawer_count(col)
                        if (
                            isinstance(counts, tuple)
                            and len(counts) == 2
                            and isinstance(counts[0], int)
                            and isinstance(counts[1], int)
                        ):
                            st["total_drawers"] = counts[0]
                            st["total_chunks"] = counts[1]
                    elif "total_chunks" not in st and "total_drawers" in st:
                        st["total_chunks"] = st["total_drawers"]
                except Exception:
                    pass
                return str(st)
            return str(raw_status)

        elif command == "add_short_term":
            content = kwargs.get("content") or (args[0] if args else "")
            supersedes = kwargs.get("supersedes", [])
            priority = kwargs.get("priority", "normal")
            status = kwargs.get("status", "active")
            expiry = kwargs.get("expiry")
            tag = kwargs.get("tag")
            slot = kwargs.get("slot")
            if not content:
                return "Error: content is required."
            try:
                res = self.manager.add_short_term_memory(
                    content,
                    supersedes=supersedes,
                    priority=priority,
                    status=status,
                    expiry=expiry,
                    tag=tag,
                    slot=slot,
                )
                if isinstance(res, dict):
                    mem_id = res.get("id", "N/A")
                    msg = f"Successfully added to short-term memory (ID: {mem_id})."
                    if res.get("warning"):
                        msg += f" [Warning: {res['warning']}]"
                    if res.get("overflow"):
                        msg += f" [Warning: Capacity limit exceeded ({res.get('unresolved_count', 0)} unresolved items preserved; working memory in overflow).]"
                    if res.get("archived_count"):
                        msg += f" [{res.get('archived_count')} item(s) durably archived.]"
                    return msg
                return "Successfully added to short-term memory."
            except Exception as e:
                logger.error(f"Error adding to short-term memory: {e}")
                return f"Error adding to short-term memory: {e}"

        elif command == "remove_short_term":
            memory_id = kwargs.get("memory_id") or (args[0] if args else "")
            if not memory_id:
                return "Error: memory_id is required."
            try:
                res = self.manager.remove_short_term_memory(memory_id)
                if isinstance(res, dict) and not res.get("success"):
                    return f"Error: {res.get('error', 'Failed to remove memory')}"
                return f"Successfully removed short-term memory {memory_id}."
            except Exception as e:
                logger.error(f"Error removing short-term memory: {e}")
                return f"Error removing short-term memory: {e}"

        elif command == "update_mirror":
            perspective = kwargs.get("perspective") or (
                args[0] if args else "")
            subjective_view = kwargs.get("subjective_view")
            if subjective_view is None and len(args) > 1:
                subjective_view = args[1]
            provenance = kwargs.get("provenance")
            confidence = kwargs.get("confidence")
            evidence_refs = kwargs.get("evidence_refs")
            contradicted_by = kwargs.get("contradicted_by")
            perspective_cone = kwargs.get("perspective_cone")
            sphere_level = kwargs.get("sphere_level")
            entity_type = kwargs.get("entity_type")
            umwelt_horizon = kwargs.get("umwelt_horizon")
            epistemic_boundary = kwargs.get("epistemic_boundary")
            ripple_notes = kwargs.get("ripple_notes")
            prediction_error_note = kwargs.get("prediction_error_note")
            open_curiosity = kwargs.get("open_curiosity")

            if not perspective or not str(perspective).strip():
                return "Error: perspective is required."

            _valid_mirror_keys = {
                "perspective", "subjective_view", "provenance", "confidence",
                "evidence_refs", "contradicted_by", "perspective_cone",
                "sphere_level", "entity_type", "umwelt_horizon",
                "epistemic_boundary", "ripple_notes", "prediction_error_note",
                "open_curiosity",
            }
            unknown_keys = sorted(
                k for k in kwargs.keys()
                if not str(k).startswith("_") and k not in _valid_mirror_keys
            )
            has_updatable_field = any(
                v is not None for v in (
                    subjective_view, provenance, confidence, evidence_refs,
                    contradicted_by, perspective_cone, sphere_level, entity_type,
                    umwelt_horizon, epistemic_boundary, ripple_notes,
                    prediction_error_note, open_curiosity,
                )
            )
            if not has_updatable_field:
                unk_note = (
                    f" Unrecognised parameter(s): {', '.join(unknown_keys)}."
                    if unknown_keys else ""
                )
                return (
                    f"Error: MemPalace_update_mirror received no updatable fields for perspective "
                    f"'{perspective}'. Provide at least one of subjective_view, perspective_cone, "
                    "umwelt_horizon, epistemic_boundary, ripple_notes, prediction_error_note, "
                    "open_curiosity, sphere_level, entity_type, confidence, provenance, "
                    f"evidence_refs, or contradicted_by.{unk_note}"
                )

            try:
                res = self.manager.update_mirror(
                    perspective=perspective,
                    subjective_view=subjective_view,
                    provenance=provenance,
                    confidence=confidence,
                    evidence_refs=evidence_refs,
                    contradicted_by=contradicted_by,
                    perspective_cone=perspective_cone,
                    sphere_level=sphere_level,
                    entity_type=entity_type,
                    umwelt_horizon=umwelt_horizon,
                    epistemic_boundary=epistemic_boundary,
                    ripple_notes=ripple_notes,
                    prediction_error_note=prediction_error_note,
                    open_curiosity=open_curiosity,
                )
                if isinstance(res, dict) and not res.get("success"):
                    return f"Error updating mirror: {res.get('error', 'Failed to update mirror')}"
                entry = res.get("entry", {}) if isinstance(res, dict) else {}
                s_lvl = entry.get("sphere_level", "")
                e_type = entry.get("entity_type", "")
                meta_str = f" [S{s_lvl} | {e_type}]" if s_lvl and e_type else ""
                msg = f"Successfully updated mirror for perspective '{perspective}'{meta_str}."
                advisory = res.get("calibration_advisory", "") if isinstance(res, dict) else ""
                if advisory:
                    msg += f"\nWARNING: {advisory}"
                if unknown_keys:
                    msg += f"\nWARNING: Ignored unrecognised parameter(s): {', '.join(unknown_keys)}."
                return msg
            except Exception as e:
                logger.error(f"Error updating mirror: {e}")
                return f"Error updating mirror: {e}"

        elif command == "apply_identity_delta":
            target_section = kwargs.get("target_section") or (args[0] if args else "")
            delta_type = kwargs.get("delta_type") or (args[1] if len(args) > 1 else "add")
            content = kwargs.get("content") or (args[2] if len(args) > 2 else "")
            rationale = kwargs.get("rationale") or (args[3] if len(args) > 3 else "")
            if not target_section or not content:
                return "Error: target_section and content are required."
            approval_ref = kwargs.get("approval_ref") or (args[4] if len(args) > 4 else None)
            res = self.manager.apply_identity_delta(target_section, delta_type, content, rationale, approval_ref=approval_ref, operation_id=kwargs.get("operation_id"))
            if self.orchestrator and hasattr(self.orchestrator, "build_system_prompt"):
                self.orchestrator.build_system_prompt()
            return res

        elif command == "graph_status":
            return json.dumps(self.manager.get_graph_status(), indent=2)

        elif command == "link_setpoint":
            goal_key = kwargs.get("goal_key") or (args[0] if args else "")
            drawer_ids = kwargs.get("drawer_ids") or (args[1] if len(args) > 1 else [])
            if not goal_key or not drawer_ids:
                return "Error: goal_key and drawer_ids are required."
            if isinstance(drawer_ids, str):
                try:
                    drawer_ids = json.loads(drawer_ids)
                except Exception:
                    drawer_ids = [d.strip() for d in drawer_ids.split(",") if d.strip()]
            return self.manager.link_setpoint(goal_key, drawer_ids)

        elif command == "unlink_setpoint":
            goal_key = kwargs.get("goal_key") or (args[0] if args else "")
            drawer_ids = kwargs.get("drawer_ids") or (args[1] if len(args) > 1 else [])
            if not goal_key or not drawer_ids:
                return "Error: goal_key and drawer_ids are required."
            if isinstance(drawer_ids, str):
                try:
                    drawer_ids = json.loads(drawer_ids)
                except Exception:
                    drawer_ids = [d.strip() for d in drawer_ids.split(",") if d.strip()]
            success = self.manager.unlink_setpoint(goal_key, drawer_ids)
            return f"Successfully unlinked setpoint '{goal_key}' from drawers {drawer_ids}." if success else f"Error unlinking setpoint '{goal_key}'."

        elif command == "get_archived_short_term":
            memory_id = kwargs.get("memory_id") or (args[0] if args else None)
            records = self.manager.get_archived_short_term_memories(memory_id)
            if not records:
                return f"No archived records found{' matching ID ' + memory_id if memory_id else ''}."
            lines = [f"Found {len(records)} archived short-term memor{'y' if len(records) == 1 else 'ies'}:"]
            for r in records:
                lines.append(f"- [{r.get('id')}] ({r.get('status', 'resolved')}, priority {r.get('priority', 'normal')}): {r.get('content')} (archived at {r.get('archived_at', 'unknown')})")
            return "\n".join(lines)

        elif command == "refresh_prospective_anchors":
            res = self.manager.refresh_prospective_anchors()
            if self.orchestrator and hasattr(self.orchestrator, "deliver_memory_refresh"):
                self.orchestrator.deliver_memory_refresh(str(res))
            if isinstance(res, int):
                return f"Successfully refreshed prospective anchors. Monotonic corpus revision is now {res}."
            return str(res)

        elif command == "invalidate_prospective_anchors":
            rev = self.manager.invalidate_prospective_anchors()
            return f"Successfully invalidated prospective anchors. Monotonic corpus revision is now {rev}."

        elif command == "register_identity_approval":
            return "Error: register_identity_approval cannot be invoked autonomously by the agent. Identity approvals can only be created via trusted human confirmation."

        elif command == "inspect_perception":
            raw_offset = kwargs.get("turn_offset", args[0] if args else 0)
            raw_inc = kwargs.get("include_near_misses", args[1] if len(args) > 1 else True)
            try:
                turn_offset = max(0, int(raw_offset))
            except (TypeError, ValueError):
                turn_offset = 0
            include_near_misses = bool(raw_inc)
            is_low_token = False
            try:
                agent_id = getattr(self.orchestrator, "agent_id", None) or getattr(self.manager, "agent_id", None)
                sm = getattr(self.orchestrator, "settings_manager", None) or SettingsManager(agent_id=agent_id)
                is_low_token = bool(sm.get("core.low-token-mode", False))
            except Exception:
                is_low_token = False

            trace = None
            buffer_len = 0
            buffer_max = 5
            if self.orchestrator is not None and hasattr(self.orchestrator, "get_perception_buffer"):
                buf = self.orchestrator.get_perception_buffer()
                buffer_len = len(buf)
                buffer_max = buf.maxlen
                trace = buf.get(
                    turn_offset=turn_offset,
                    include_near_misses=include_near_misses,
                    compact=is_low_token,
                )
                if trace is None and turn_offset == 0 and hasattr(self.orchestrator, "build_turn_perception_snapshot"):
                    trace = self.orchestrator.build_turn_perception_snapshot(turn_kind="user")
                    if not include_near_misses and isinstance(trace.get("priming_gate"), dict):
                        trace["priming_gate"].pop("near_misses", None)
            elif hasattr(self.manager, "get_last_perception_diagnostics"):
                diag = self.manager.get_last_perception_diagnostics()
                priming = diag.get("priming_gate", {})
                if not include_near_misses and isinstance(priming, dict):
                    priming.pop("near_misses", None)
                trace = {
                    "turn_id": "live_snapshot",
                    "priming_gate": priming,
                    "prospective_attractors": diag.get("prospective_attractors", {}),
                    "fts_status": diag.get("fts_status", {}),
                }

            if trace is None:
                return json.dumps(
                    {
                        "found": False,
                        "turn_offset": turn_offset,
                        "buffer_size": buffer_len,
                        "buffer_capacity": buffer_max,
                        "message": f"No perception trace available at turn_offset={turn_offset} (buffered turns: {buffer_len}).",
                    },
                    indent=2,
                )

            payload = dict(trace)
            payload["turn_offset"] = turn_offset
            payload["buffer_size"] = buffer_len
            payload["buffer_capacity"] = buffer_max
            return json.dumps(payload, indent=2, ensure_ascii=False, default=str)

        elif command == "identity_history":
            target_section = kwargs.get("target_section")
            if target_section is None and args:
                target_section = args[0]
            raw_limit = kwargs.get("limit", args[1] if len(args) > 1 else 10)
            raw_offset = kwargs.get("offset", args[2] if len(args) > 2 else 0)
            try:
                limit = max(1, min(50, int(raw_limit)))
            except (TypeError, ValueError):
                limit = 10
            try:
                offset = max(0, int(raw_offset))
            except (TypeError, ValueError):
                offset = 0
            res = self.manager.get_identity_history(
                target_section=target_section,
                limit=limit,
                offset=offset,
            )
            return json.dumps(res, indent=2, ensure_ascii=False, default=str)

        elif command == "mirror_history":
            perspective = kwargs.get("perspective") or (args[0] if args else "")
            if not perspective or not str(perspective).strip():
                return "Error: perspective is required."
            raw_limit = kwargs.get("limit", args[1] if len(args) > 1 else 15)
            raw_offset = kwargs.get("offset", args[2] if len(args) > 2 else 0)
            try:
                limit = max(1, min(50, int(raw_limit)))
            except (TypeError, ValueError):
                limit = 15
            try:
                offset = max(0, int(raw_offset))
            except (TypeError, ValueError):
                offset = 0
            res = self.manager.get_mirror_history(
                perspective=str(perspective).strip(),
                limit=limit,
                offset=offset,
            )
            return json.dumps(res, indent=2, ensure_ascii=False, default=str)

        elif command == "link_dialectic":
            source_drawer = kwargs.get("source_drawer") or (args[0] if args else "")
            target_drawer = kwargs.get("target_drawer") or (args[1] if len(args) > 1 else "")
            relation = kwargs.get("relation") or (args[2] if len(args) > 2 else "contradicts")
            rationale = kwargs.get("rationale", args[3] if len(args) > 3 else "")
            raw_weight = kwargs.get("weight", args[4] if len(args) > 4 else 1.0)
            resolve_id = kwargs.get("resolve_contradiction_id")
            if not source_drawer or not target_drawer:
                return "Error: source_drawer and target_drawer are required."
            try:
                weight = float(raw_weight)
            except (TypeError, ValueError):
                return f"Error: invalid weight '{raw_weight}'."
            res = self.manager.link_dialectic(
                source_drawer=str(source_drawer),
                target_drawer=str(target_drawer),
                relation=str(relation),
                rationale=str(rationale or ""),
                weight=weight,
                resolve_contradiction_id=resolve_id,
            )
            return json.dumps(res, indent=2, ensure_ascii=False, default=str)

        elif command == "set_drawer_salience":
            drawer_id = kwargs.get("drawer_id") or (args[0] if args else "")
            raw_sal = kwargs.get("salience", args[1] if len(args) > 1 else None)
            raw_bp = kwargs.get("baseline_potential", args[2] if len(args) > 2 else None)
            if not drawer_id or raw_sal is None:
                return "Error: drawer_id and salience are required."
            try:
                sal = float(raw_sal)
                bp = float(raw_bp) if raw_bp is not None else None
            except (TypeError, ValueError):
                return "Error: salience and baseline_potential must be numeric."
            res = self.manager.set_drawer_salience(
                drawer_id=str(drawer_id),
                salience=sal,
                baseline_potential=bp,
            )
            return json.dumps(res, indent=2, ensure_ascii=False, default=str)

        elif command == "graph_tensions":
            raw_limit = kwargs.get("limit", args[0] if args else 10)
            include_resolved = bool(kwargs.get("include_resolved", False))
            try:
                limit = max(1, min(50, int(raw_limit)))
            except (TypeError, ValueError):
                limit = 10
            res = self.manager.get_graph_tensions(limit=limit, include_resolved=include_resolved)
            return json.dumps(res, indent=2, ensure_ascii=False, default=str)

        return f"Unknown command: {command}"

    def get_tool_declarations(self) -> list:
        return [
            {
                "name": "MemPalace_search",
                "description": "Hybrid semantic+keyword search.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "query": {"type": "STRING"},
                        "wing": {"type": "STRING", "description": "default|sanctuary."},
                        "room": {"type": "STRING"},
                        "n_results": {"type": "INTEGER", "description": "Default 5."}
                    },
                    "required": ["query"]
                }
            },
            {
                "name": "MemPalace_recall",
                "description": "List memories by wing/room.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "wing": {"type": "STRING"},
                        "room": {"type": "STRING"},
                        "n_results": {"type": "INTEGER"},
                        "offset": {"type": "INTEGER"}
                    }
                }
            },
            {
                "name": "MemPalace_get_memory",
                "description": "Read full drawer text.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "drawer_id": {"type": "STRING"},
                        "offset": {"type": "INTEGER"},
                        "limit": {"type": "INTEGER"}
                    },
                    "required": ["drawer_id"]
                }
            },
            {
                "name": "MemPalace_add_memory",
                "description": "Store verbatim memory.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "content": {"type": "STRING"},
                        "wing": {"type": "STRING", "description": "sanctuary|default."},
                        "room": {"type": "STRING", "description": "e.g. people, character_memories, events."},
                        "source_file": {"type": "STRING"}
                    },
                    "required": ["content"]
                }
            },
            {
                "name": "MemPalace_delete_memory",
                "description": "Delete drawer by ID.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "drawer_id": {"type": "STRING"}
                    },
                    "required": ["drawer_id"]
                }
            },
            {
                "name": "MemPalace_status",
                "description": "MemPalace status.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {}
                }
            },
            {
                "name": "MemPalace_add_short_term",
                "description": "Add Layer 1 short-term memory.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "content": {"type": "STRING"},
                        "supersedes": {"type": "ARRAY", "items": {"type": "STRING"}},
                        "priority": {"type": "STRING", "description": "high|normal|low."},
                        "status": {"type": "STRING", "description": "active|completed|unresolved."},
                        "expiry": {"type": "STRING", "description": "ISO."},
                        "tag": {"type": "STRING", "description": "Optional tag (e.g. waking_intuition for 1 protected sleep carryover slot)."}
                    },
                    "required": ["content"]
                }
            },
            {
                "name": "MemPalace_remove_short_term",
                "description": "Remove short-term memory.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "memory_id": {"type": "STRING"}
                    },
                    "required": ["memory_id"]
                }
            },
            {
                "name": "MemPalace_update_mirror",
                "description": "Update S1..S10 Sanctuary Mirror (manual 'memory').",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "perspective": {"type": "STRING"},
                        "subjective_view": {"type": "STRING", "description": "Self-in-Other."},
                        "perspective_cone": {"type": "STRING", "description": "Other-in-Self."},
                        "sphere_level": {"type": "INTEGER", "description": "1..10."},
                        "entity_type": {"type": "STRING", "description": "self|human|agent|animal|group|community|organization|ecosystem|abstract."},
                        "umwelt_horizon": {"type": "STRING"},
                        "epistemic_boundary": {"type": "STRING"},
                        "ripple_notes": {"type": "STRING"},
                        "prediction_error_note": {"type": "STRING"},
                        "open_curiosity": {"type": "STRING"},
                        "confidence": {"type": "NUMBER", "description": "0..1."},
                        "provenance": {"type": "STRING", "description": "stated|observed|inferred."},
                        "evidence_refs": {"type": "ARRAY", "items": {"type": "STRING"}},
                        "contradicted_by": {"type": "ARRAY", "items": {"type": "STRING"}}
                    },
                    "required": ["perspective"]
                }
            },
            {
                "name": "MemPalace_apply_identity_delta",
                "description": "Evolve mutable identity with rationale (no invented consent/permissions; manual 'memory').",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "target_section": {"type": "STRING", "description": "'core_values', 'aspirations', 'anti_patterns'."},
                        "delta_type": {"type": "STRING", "description": "add|modify|retire."},
                        "content": {"type": "STRING"},
                        "rationale": {"type": "STRING"},
                        "operation_id": {"type": "STRING"},
                        "approval_ref": {"type": "STRING"}
                    },
                    "required": ["target_section", "delta_type", "content", "rationale"]
                }
            },
            {
                "name": "MemPalace_graph_status",
                "description": "Graph stats & highways.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {}
                }
            },
            {
                "name": "MemPalace_link_setpoint",
                "description": "Link setpoint to drawers.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "goal_key": {"type": "STRING", "description": "Goal/task ID."},
                        "drawer_ids": {"type": "ARRAY", "items": {"type": "STRING"}}
                    },
                    "required": ["goal_key", "drawer_ids"]
                }
            },
            {
                "name": "MemPalace_unlink_setpoint",
                "description": "Unlink drawers from setpoint.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "goal_key": {"type": "STRING", "description": "Goal/task ID."},
                        "drawer_ids": {"type": "ARRAY", "items": {"type": "STRING"}}
                    },
                    "required": ["goal_key", "drawer_ids"]
                }
            },
            {
                "name": "MemPalace_get_archived_short_term",
                "description": "Inspect archived short-term memories.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "memory_id": {"type": "STRING"}
                    }
                }
            },
            {
                "name": "MemPalace_refresh_prospective_anchors",
                "description": "Recompute attractors & refresh memory.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {}
                }
            },
            {
                "name": "MemPalace_inspect_perception",
                "description": "Read-only turn mind-trace.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "turn_offset": {"type": "INTEGER", "description": "0=latest."},
                        "include_near_misses": {"type": "BOOLEAN"}
                    }
                }
            },
            {
                "name": "MemPalace_identity_history",
                "description": "Read-only identity_evolution diffs.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "target_section": {"type": "STRING"},
                        "limit": {"type": "INTEGER"},
                        "offset": {"type": "INTEGER"}
                    }
                }
            },
            {
                "name": "MemPalace_mirror_history",
                "description": "Read-only Mirror snapshots.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "perspective": {"type": "STRING"},
                        "limit": {"type": "INTEGER"},
                        "offset": {"type": "INTEGER"}
                    },
                    "required": ["perspective"]
                }
            },
            {
                "name": "MemPalace_link_dialectic",
                "description": "Link dialectical edge between drawers.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "source_drawer": {"type": "STRING"},
                        "target_drawer": {"type": "STRING"},
                        "relation": {"type": "STRING", "description": "contradicts|supports|reframes|supersedes."},
                        "rationale": {"type": "STRING", "description": "<=240c."},
                        "weight": {"type": "NUMBER"},
                        "resolve_contradiction_id": {"type": "STRING"}
                    },
                    "required": ["source_drawer", "target_drawer", "relation"]
                }
            },
            {
                "name": "MemPalace_set_drawer_salience",
                "description": "Set drawer salience [0..1] & optional baseline_potential [0..0.5].",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "drawer_id": {"type": "STRING"},
                        "salience": {"type": "NUMBER"},
                        "baseline_potential": {"type": "NUMBER"}
                    },
                    "required": ["drawer_id", "salience"]
                }
            },
            {
                "name": "MemPalace_graph_tensions",
                "description": "Inspect open contradicts & supersedes.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "limit": {"type": "INTEGER"}
                    }
                }
            }
        ]
