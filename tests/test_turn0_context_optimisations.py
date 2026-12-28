"""Turn 0 context priority & anti-bloat optimisations (spec 2026-12-13)."""
import datetime
import json
import os
import re
import sqlite3
from unittest.mock import MagicMock

import pytest

from config import paths
from core import interoception as intero
from core.mempalace_manager import (
    ACTIVE_SPINE_MAX_CHARS,
    MemPalaceManager,
)
from core.prompt_context import (
    MEMORY_BEGIN,
    MEMORY_END,
    WORKER_AUTONOMOUS_SPEECH_INSTRUCTION,
    WORKER_CRITICAL_INSTRUCTION,
    inject_organ_fragments_into_memory_block,
    split_system_prompt_for_caching,
)
from core.settings_manager import SettingsManager

AGENT = "turn0_agent"


@pytest.fixture
def env(tmp_path, monkeypatch):
    app = tmp_path / "app_data"
    app.mkdir()
    monkeypatch.setattr(paths, "get_app_data_dir", lambda: str(app))
    monkeypatch.setattr(paths, "get_config_file", lambda: str(app / "config.json"))
    monkeypatch.setattr(
        paths, "get_agent_data_dir", lambda agent_id="default": str(app / "agents" / (agent_id or "default"))
    )
    monkeypatch.setattr(
        paths, "get_base_dir_for", lambda agent_id=None: str(app / "agents" / agent_id) if agent_id else str(app)
    )
    monkeypatch.setattr(
        paths, "get_mempalace_dir", lambda agent_id=None: str(app / "agents" / (agent_id or "default") / "mempalace")
    )
    SettingsManager._instances.clear()
    yield app
    SettingsManager._instances.clear()


def _mirror(sphere, view="view"):
    return {"subjective_view": view, "sphere_level": sphere, "entity_type": "human"}


def _mp_with_mirrors(env, mirrors):
    mp = MemPalaceManager(agent_id=AGENT)
    with open(os.path.join(mp.palace_path, "mirrors.json"), "w", encoding="utf-8") as f:
        json.dump(mirrors, f)
    mp._mirrors_cache = None
    return mp


# ---------------------------------------------------------------- Deliverable 1
def test_static_prompt_has_no_agent_identifier_and_orchestrator_source_clean():
    src = open(os.path.join(os.path.dirname(__file__), "..", "src", "core", "orchestrator.py"), encoding="utf-8").read()
    assert 'parts.append(f"[AGENT IDENTIFIER' not in src


def test_chatroom_watch_pulse_carries_agent_identifier():
    from core.chatroom_notifier import ChatroomWatchNotifier  # noqa: F401

    src = open(os.path.join(os.path.dirname(__file__), "..", "src", "core", "chatroom_notifier.py"), encoding="utf-8").read()
    assert src.count("[AGENT IDENTIFIER: Your unique agent ID is {agent_uid}]") == 2


def test_list_rooms_surfaces_agent_id():
    from engrams.tools.chatroom.engram.tool import ChatroomSkill

    tool = ChatroomSkill.__new__(ChatroomSkill)
    tool.orchestrator = MagicMock(agent_uid="+OA-TEST-0001", agent_name="Tester")
    tool.manager = MagicMock()
    tool.manager.get_agent_chatrooms.return_value = [
        {"chatroom_id": 1, "name": "R", "you_watch": True, "unread_count": 0, "mention_count": 0, "member_count": 2}
    ]
    assert "+OA-TEST-0001" in tool.execute("whoami")
    assert "+OA-TEST-0001" in tool.execute("list_rooms")


def test_cold_tool_directory_is_one_line(tmp_path):
    from core.cerebrum import Cerebrum

    c = Cerebrum.__new__(Cerebrum)
    c.is_deferred_loading_enabled = lambda: True
    c._collect_declaration_catalog = lambda: {"cold": [{"skill_name": "x"}], "hot": [], "all": []}
    out = c.get_cold_tool_directory()
    assert out.count("\n") == 1
    assert "Tools_discover()" in out and "Tools_invoke(tool_name, arguments)" in out
    assert "## On-Demand Tools" not in out


def test_manual_trimmed_and_topics_retained():
    root = os.path.join(os.path.dirname(__file__), "..", "src", "memory")
    manual = open(os.path.join(root, "agent_manual.md"), encoding="utf-8").read()
    assert len(manual.encode()) < 4300
    assert "generated_media/" not in manual
    assert "`.sh` in" not in manual
    assert "<laugh>" not in manual
    for topic in ("memory", "browser", "terminal_files", "channels", "agency_pulses", "backups_api"):
        assert f"`{topic}`" in manual
    channels = open(os.path.join(root, "manual", "channels.md"), encoding="utf-8").read()
    assert "South Africa" in channels and "<laugh>" in channels


def test_worker_directives_are_compact_and_keep_semantics():
    assert len(WORKER_CRITICAL_INSTRUCTION) + len(WORKER_AUTONOMOUS_SPEECH_INSTRUCTION) < 400
    assert WORKER_CRITICAL_INSTRUCTION.startswith("CRITICAL INSTRUCTION:")
    assert "silent" in WORKER_CRITICAL_INSTRUCTION and "same turn" in WORKER_CRITICAL_INSTRUCTION
    assert WORKER_AUTONOMOUS_SPEECH_INSTRUCTION.startswith("AUTONOMOUS SPEECH INSTRUCTION:")
    assert "Speaker_speak_aloud" in WORKER_AUTONOMOUS_SPEECH_INSTRUCTION and "LOCAL_GUI" in WORKER_AUTONOMOUS_SPEECH_INSTRUCTION


# ---------------------------------------------------------------- Deliverable 2
def test_wake_mirrors_scoped_to_s1_s2_and_active(env):
    mp = _mp_with_mirrors(env, {
        "Self": _mirror(1, "SELF_VIEW"),
        "Andrew": _mirror(2, "ANDREW_VIEW"),
        "Neighbour": _mirror(4, "NEIGHBOUR_VIEW"),
        "Planet": _mirror(9, "PLANET_VIEW"),
    })
    default = mp.get_self_perception()
    assert "SELF_VIEW" in default and "ANDREW_VIEW" in default
    assert "NEIGHBOUR_VIEW" not in default and "PLANET_VIEW" not in default
    active = mp.get_self_perception(active_perspectives=["neighbour"])
    assert "NEIGHBOUR_VIEW" in active and "PLANET_VIEW" not in active
    full = mp.get_self_perception(include_outer_spheres=True)
    assert "NEIGHBOUR_VIEW" in full and "PLANET_VIEW" in full
    # storage untouched
    assert len(mp._load_mirrors()) == 4


def test_mirror_alias_duplicates_not_double_rendered_nor_deleted(env):
    mp = _mp_with_mirrors(env, {
        "Andrew": _mirror(2, "A_NEW") | {"updated_at": "2026-12-01T00:00:00"},
        "andrew ": _mirror(2, "A_OLD") | {"updated_at": "2026-01-01T00:00:00"},
    })
    out = mp.get_self_perception()
    assert out.count("Perspective:") == 1 and "A_NEW" in out and "A_OLD" not in out
    assert len(mp._load_mirrors()) == 2


def test_bearings_no_longer_dumps_mirrors():
    src = open(os.path.join(os.path.dirname(__file__), "..", "src", "engrams", "tools", "trajectory", "engram", "tool.py"), encoding="utf-8").read()
    assert "get_self_perception" not in src
    assert "MemPalace_recall" in src


# ---------------------------------------------------------------- Deliverable 3
def test_active_spine_graceful_on_fresh_agent(env):
    mp = MemPalaceManager(agent_id=AGENT)
    assert mp.get_active_spine() == ""


def test_active_spine_goals_pulse_and_cap(env):
    mp = MemPalaceManager(agent_id=AGENT)
    base = paths.get_base_dir_for(AGENT)
    os.makedirs(base, exist_ok=True)
    asps = [
        {"id": f"g{i}", "sphere_level": 2, "status": "active", "description": "D" * 200, "why": "W" * 200}
        for i in range(4)
    ]
    with open(os.path.join(base, "trajectory.json"), "w", encoding="utf-8") as f:
        json.dump({"aspirations": {"short_term": asps}}, f)
    soon = datetime.datetime.now() + datetime.timedelta(minutes=30)
    later = datetime.datetime.now() + datetime.timedelta(hours=5)
    conn = sqlite3.connect(os.path.join(base, "pulses.db"))
    conn.execute("CREATE TABLE pulses (title TEXT, scheduled_time TEXT, recurrence TEXT, status TEXT)")
    conn.execute("INSERT INTO pulses VALUES ('Soon pulse', ?, 'none', 'pending')", (soon.isoformat(),))
    conn.execute("INSERT INTO pulses VALUES ('Far pulse', ?, 'none', 'pending')", (later.isoformat(),))
    conn.commit()
    conn.close()
    spine = mp.get_active_spine()
    assert spine.startswith("[Active Spine]")
    assert "Goal g0" in spine and "Goal g1" in spine and "Goal g2" not in spine
    assert "Soon pulse" in spine and "Far pulse" not in spine
    assert len(spine) <= ACTIVE_SPINE_MAX_CHARS


def _block(*sections):
    return MEMORY_BEGIN + "\n\n" + "\n\n".join(sections) + "\n" + MEMORY_END


def test_playbook_placed_right_after_mirrors_and_before_stm_spine_intero_prospective():
    prompt = "STATIC\n\n" + _block(
        "[Wake Context: now]",
        "[S1:Self | self] Perspective: Self",
        "--- Short-Term Memory (Continuity) ---\nstm",
        "[Active Spine]\n- Goal g0",
        "--- Morphological Memory (Prospective Attractors [Rev: 1]) ---\n[Drawer #1] x",
    )
    out, _ = inject_organ_fragments_into_memory_block(
        prompt, interoception_fragments=["[Interoception: x]"], playbook_fragments=["[PLAYBOOK] p"]
    )
    order = [out.index(k) for k in (
        "Perspective: Self", "[PLAYBOOK]", "--- Short-Term Memory", "[Active Spine]", "[Interoception", "--- Morphological"
    )]
    assert order == sorted(order)
    assert out.startswith("STATIC\n\n")
    assert split_system_prompt_for_caching(out)[0] == split_system_prompt_for_caching(prompt)[0]


def test_playbook_claims_budget_before_interoception():
    prompt = "S\n\n" + _block("[Wake Context: now]", "[S1:Self | self] Perspective: Self")
    big = "I" * 400
    out, stats = inject_organ_fragments_into_memory_block(
        prompt, interoception_fragments=[big], playbook_fragments=["[PLAYBOOK] keep me"], max_dynamic_bytes=170
    )
    assert "[PLAYBOOK] keep me" in out
    assert stats["playbook_bytes"] > 0


# ---------------------------------------------------------------- Deliverable 4
def _stm(env, mp, n, words_each):
    mems = [{"id": f"m{i}", "date": datetime.datetime.now().isoformat(), "content": "w " * words_each} for i in range(n)]
    mp._save_short_term_memories(mems)


def test_memory_status_suppressed_when_healthy_and_shown_when_crowded(env):
    mp = MemPalaceManager(agent_id=AGENT)
    _stm(env, mp, 3, 20)
    assert "[Memory Status" not in mp.wake_up_dynamic()
    _stm(env, mp, 12, 20)
    assert "[Memory Status" in mp.wake_up_dynamic()
    _stm(env, mp, 3, 200)  # 600 words
    assert "[Memory Status" in mp.wake_up_dynamic()


def test_wake_block_is_wrapped_and_prospective_defaults_compact(env):
    mp = MemPalaceManager(agent_id=AGENT)
    out = mp.wake_up_dynamic()
    assert out.startswith(MEMORY_BEGIN) and out.endswith(MEMORY_END)
    assert mp._load_memory_budgets()["prospective_max_chars"] == 900
    from core.mempalace_manager import WAKE_PROSPECTIVE_MAX_ITEMS, WAKE_PROSPECTIVE_PREVIEW_CHARS

    assert WAKE_PROSPECTIVE_MAX_ITEMS == 3 and WAKE_PROSPECTIVE_PREVIEW_CHARS <= 160


def test_low_token_halves_prospective_budget(env):
    SettingsManager(agent_id=AGENT).set("core.low-token-mode", True)
    assert MemPalaceManager(agent_id=AGENT)._load_memory_budgets()["prospective_max_chars"] == 450


def _dims(**over):
    d = {
        "token_fatigue": {"score": 0.1},
        "epistemic_tension": {"score": 0.0, "tension_count": 0},
        "stagnation_pressure": {"score": 0.0},
        "instrument_health": {"status": "nominal", "sync_errors": 0, "mention_only_channels": 0, "stale_sensors": []},
        "household_budget": {"posture": "unbounded"},
        "decay_delta": {"observed_at_wake": True},
    }
    d.update(over)
    return {"enabled": True, "dimensions": d}


def test_wake_interoception_silent_when_only_routine_blind_spots():
    sig = _dims(instrument_health={"status": "blind_spots", "mention_only_channels": 3, "sync_errors": 0, "stale_sensors": []})
    assert intero.render_anomaly_wake_summary(sig) == ""
    # full telemetry still flags it for bearings
    assert "instrument_health" in intero.collect_anomalies(sig["dimensions"])


def test_wake_interoception_silent_for_low_tension_but_fires_when_high():
    low = _dims(epistemic_tension={"score": 0.2, "tension_count": 1})
    assert intero.render_anomaly_wake_summary(low) == ""
    high = _dims(epistemic_tension={"score": 0.45, "tension_count": 2})
    assert "Tension" in intero.render_anomaly_wake_summary(high)


def test_wake_interoception_fires_on_real_anomalies():
    assert "Fatigue" in intero.render_anomaly_wake_summary(_dims(token_fatigue={"score": 0.6}))
    degraded = _dims(instrument_health={"status": "degraded", "sync_errors": 2, "stale_sensors": ["wa"], "mention_only_channels": 0})
    assert "Sensors degraded" in intero.render_anomaly_wake_summary(degraded)
    assert "Stagnation" in intero.render_anomaly_wake_summary(_dims(stagnation_pressure={"score": 0.3}))


def test_priming_gate_defaults_raised_but_explicit_thresholds_respected(env):
    mp = MemPalaceManager(agent_id=AGENT)
    mp._morpho_settings = {}
    _, trace = mp.prime_for_input_with_trace("Open Amity")
    th = trace["thresholds"]
    assert th["sim_gate_strong"] == 0.62 and th["sim_gate_corroborated"] == 0.52
    mp._morpho_settings = {"priming_sim_strong": 0.40, "priming_sim_corroborated": 0.30}
    _, trace = mp.prime_for_input_with_trace("Open Amity")
    assert trace["thresholds"]["sim_gate_strong"] == 0.40

    from core.morphological_layer import prime_for_input_with_trace

    hint, _ = prime_for_input_with_trace(
        "Open Amity",
        dense_search_fn=lambda q, k: [{"drawer_id": "d1", "score": 0.50, "content": "release notes"}],
        sim_gate_strong=0.62,
        sim_gate_corroborated=0.52,
        hydrate_fn=lambda did: {"drawer_id": did, "content": "release notes", "wing": "default", "room": "r"},
    )
    assert hint == ""


def test_default_settings_json_matches_gate():
    p = os.path.join(os.path.dirname(__file__), "..", "src", "config", "settings.default.json")
    s = open(p, encoding="utf-8").read()
    assert re.search(r'"priming_sim_strong":\s*0\.62', s)
    assert re.search(r'"priming_sim_corroborated":\s*0\.52', s)
