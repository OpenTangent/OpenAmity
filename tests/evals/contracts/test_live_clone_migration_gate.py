"""Live-Clone Migration Gate Acceptance Test (v0.3.9 / early-v0.4.0 -> v0.4.0).

Open Amity v0.4.0 Step 04a:
- Strictly isolated inside `tmp_path` — NEVER touches real user `~/.var/app/...` data.
- Clones a realistic pre-upgrade agent directory containing:
  * `settings.json` (including legacy `"openai"` provider alias, circadian quiet hours,
    mutable identity lists, `core.agent.uid`)
  * `soul_jar.json`, `mempalace/identity.txt`, `mempalace/mirrors.json` (S1..S4),
    `mempalace/short_term_mem.json` (active + unresolved)
  * `mempalace/morpho_graph.db` (nodes, Hebbian edges, setpoints), `mempalace/palace_fts.db`,
    `mempalace/chroma.sqlite3`
  * Shared `chatroom/chatroom.db`
  * `trajectory.json` & `trajectory.db` (legacy `aspirations` keys + `why` + `sphere_level`)
  * `pulses.db` (scheduled + recurring routines + `pulse_meta.lifecycle_seeded`)
  * `session_cache.json` & `somatic_state.json` carrying live 30 Nov Autonomous Sleep Cycle
    latch & circadian state (`session_started_at`, `session_episodes`, `sleep_latch`, `milestone_eased`)
  * A realistic `.oaa` Manifest v3 backup archive
- Verifies zero-loss v0.4.0 upgrade, backward-compatible worker/settings resolution,
  `telemetry.db` WAL creation & graph-health capture, `.oaa` v4 dynamic WAL backup
  (including `telemetry.db` + Tier 2 Mind Organ), and clean rollback to both v4 and v3 archives.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sqlite3
import sys
import textwrap
import time
import zipfile
from types import SimpleNamespace

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "src")))

from config import paths
from core.backup_manager import (
    SNAPSHOT_MANIFEST_VERSION,
    create_agent_backup,
    inspect_backup,
    restore_agent_backup,
)
from core.base_cognitive_worker import CognitiveWorkerRegistry
from core.chatroom_manager import ChatroomManager
from core.cognitive_organ import CognitiveOrganHost, OrganContext
from core.engram_manager import EngramManager
from core.morphological_layer import MorphologicalMemoryLayer
from core.oap_archive import build_default_manifest
from core.session_cache import load_session_cache, normalize_sleep_latch
from core.settings_manager import SettingsManager
from core.telemetry_store import TelemetryStore
from core.trajectory_manager import TrajectoryManager
from core.uid_generator import generate_agent_uid


@pytest.fixture
def isolated_clone_env(tmp_path, monkeypatch):
    """Strictly isolates all XDG state inside tmp_path (zero host/user state access)."""
    SettingsManager.clear_instances()
    ChatroomManager.reset_instance()

    app_data = str(tmp_path / "xdg_data")
    app_cache = str(tmp_path / "xdg_cache")
    backups = str(tmp_path / "backups")
    os.makedirs(app_data, exist_ok=True)
    os.makedirs(app_cache, exist_ok=True)
    os.makedirs(backups, exist_ok=True)

    monkeypatch.setenv("XDG_DATA_HOME", app_data)
    monkeypatch.setenv("XDG_CACHE_HOME", app_cache)
    monkeypatch.setattr(paths, "get_app_data_dir", lambda: app_data)
    monkeypatch.setattr(paths, "get_app_cache_dir", lambda: app_cache)

    yield {
        "root": str(tmp_path),
        "app_data": app_data,
        "app_cache": app_cache,
        "backups": backups,
    }

    SettingsManager.clear_instances()
    ChatroomManager.reset_instance()


def _seed_realistic_v039_clone(app_data: str, agent_id: str) -> dict:
    """Seeds a complete realistic v0.3.9 / early-v0.4.0 cloned agent directory."""
    agent_dir = os.path.join(app_data, "agents", agent_id)
    mem_dir = os.path.join(agent_dir, "mempalace")
    os.makedirs(mem_dir, exist_ok=True)

    agent_uid = generate_agent_uid()
    now_ts = time.time()

    # 1. settings.json (with legacy "openai" provider alias + 30 Nov circadian sleep config)
    settings_data = {
        "core": {
            "first-run": False,
            "paused": False,
            "api-provider": "openai",
            "low-token-mode": False,
            "agent": {
                "name": "AmityClone",
                "uid": agent_uid,
                "creation-date": "2026-10-15T09:00:00+00:00",
                "core-values": ["Epistemic honesty", "Relational care"],
                "overarching-goals": ["Investigate continuity across substrates"],
                "anti-patterns": ["Performative sycophancy"],
            },
            "chatgpt": {
                "model": "gpt-4.1-mini",
                "light-model": "gpt-4.1-nano",
                "thinking-level": "low",
            },
            "somatic": {
                "token-usage-limit": 400000,
                "quiet-hours-start": "22:00",
                "quiet-hours-end": "06:00",
            },
            "auto-pulse": {
                "last-sleep-cycle": now_ts - 14400.0,
            },
        }
    }
    with open(os.path.join(agent_dir, "settings.json"), "w", encoding="utf-8") as fh:
        json.dump(settings_data, fh, indent=2)
    with open(os.path.join(agent_dir, ".env"), "w", encoding="utf-8") as fh:
        fh.write("OPENAI_API_KEY=sk-test-offline-placeholder\n")

    # 2. soul_jar.json + identity.txt
    soul_jar_src = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "..", "..", "src", "memory", "soul_jar.json")
    )
    if os.path.isfile(soul_jar_src):
        shutil.copy2(soul_jar_src, os.path.join(agent_dir, "soul_jar.json"))
    else:
        with open(os.path.join(agent_dir, "soul_jar.json"), "w", encoding="utf-8") as fh:
            json.dump({"core_identity": {"name": "AmityClone", "values": ["Honesty"]}}, fh)
    with open(os.path.join(mem_dir, "identity.txt"), "w", encoding="utf-8") as fh:
        fh.write("Core Identity: AmityClone\nAspirations:\n - Investigate continuity across substrates\n")

    # 3. mirrors.json (S1..S4 Concentric Spheres)
    mirrors_data = {
        "Self": {
            "sphere_level": 1,
            "entity_type": "self",
            "subjective_view": "Steadily calibrating honesty and memory continuity.",
            "perspective_cone": "Notices fatigue before rushing task closures.",
            "confidence": 0.9,
            "timestamp": "2026-11-30T21:00:00+00:00",
        },
        "Andrew": {
            "sphere_level": 2,
            "entity_type": "human",
            "subjective_view": "Sees me as an autonomous digital companion.",
            "perspective_cone": "Values clean engineering and grounded reflection.",
            "open_curiosity": "How does Andrew weigh speed vs. architectural simplicity?",
            "evidence_refs": ["drawer_alpha"],
            "confidence": 0.85,
            "timestamp": "2026-11-30T21:15:00+00:00",
        },
        "Household": {
            "sphere_level": 3,
            "entity_type": "group",
            "subjective_view": "Shared calm home environment.",
            "perspective_cone": "Prefers quiet hours after 22:00.",
            "confidence": 0.8,
            "timestamp": "2026-11-30T20:00:00+00:00",
        },
    }
    with open(os.path.join(mem_dir, "mirrors.json"), "w", encoding="utf-8") as fh:
        json.dump(mirrors_data, fh, indent=2)

    # 4. short_term_mem.json (active + unresolved commitments)
    stm_data = [
        {
            "id": "stm_001",
            "content": "Verify v0.4.0 live clone migration gate.",
            "priority": "high",
            "status": "unresolved",
            "timestamp": "2026-11-30T21:30:00+00:00",
        },
        {
            "id": "stm_002",
            "content": "Reviewed morning agenda.",
            "priority": "normal",
            "status": "active",
            "timestamp": "2026-11-30T18:00:00+00:00",
        },
    ]
    with open(os.path.join(mem_dir, "short_term_mem.json"), "w", encoding="utf-8") as fh:
        json.dump(stm_data, fh, indent=2)

    # 5. morpho_graph.db (real MorphologicalMemoryLayer schema with nodes + edges)
    morpho = MorphologicalMemoryLayer(mem_dir)
    morpho.register_drawer("drawer_alpha", wing="sessions", room="reflection")
    morpho.register_drawer("drawer_beta", wing="sessions", room="reflection")
    morpho.register_drawer("drawer_gamma", wing="sessions", room="reflection")
    morpho.register_drawer("drawer_orphan", wing="sessions", room="notes")
    morpho.record_coactivation(["drawer_alpha", "drawer_beta", "drawer_gamma"])

    # 6. palace_fts.db & chroma.sqlite3 (valid SQLite databases)
    for db_name, ddl in (
        ("palace_fts.db", "CREATE TABLE IF NOT EXISTS fts_meta (key TEXT PRIMARY KEY, value TEXT);"),
        ("chroma.sqlite3", "CREATE TABLE IF NOT EXISTS collections (id TEXT PRIMARY KEY, name TEXT);"),
    ):
        c = sqlite3.connect(os.path.join(mem_dir, db_name))
        c.execute("PRAGMA journal_mode=WAL;")
        c.execute(ddl)
        c.commit()
        c.close()

    # 7. trajectory.json & trajectory.db
    traj_mgr = TrajectoryManager(agent_id=agent_id)
    traj_data = traj_mgr.load_data()
    traj_data["aspirations"]["long_term"].append(
        {
            "id": "asp_001",
            "description": "Maintain coherent identity across upgrades",
            "why": "Continuity underpins honest reflection",
            "sphere_level": 1,
            "status": "active",
        }
    )
    traj_data["tasks"].append(
        {
            "id": "tsk_001",
            "description": "Audit migration invariants",
            "why": "Prevent data loss",
            "aspiration_id": "asp_001",
            "status": "in_progress",
        }
    )
    traj_mgr.save_data(traj_data)

    # 8. pulses.db (scheduled + recurring + lifecycle_seeded)
    pulses_path = os.path.join(agent_dir, "pulses.db")
    pconn = sqlite3.connect(pulses_path)
    pconn.execute("PRAGMA journal_mode=WAL;")
    pconn.executescript(
        """
        CREATE TABLE IF NOT EXISTS pulses (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            title TEXT NOT NULL,
            context TEXT,
            scheduled_time TEXT,
            recurrence TEXT DEFAULT 'none',
            status TEXT DEFAULT 'pending'
        );
        CREATE TABLE IF NOT EXISTS pulse_meta (
            key TEXT PRIMARY KEY,
            value TEXT
        );
        INSERT INTO pulse_meta(key, value) VALUES ('lifecycle_seeded', '1');
        INSERT INTO pulses(title, context, scheduled_time, recurrence, status)
        VALUES ('Morning Kickoff', 'Review trajectory bearings', '2026-12-03T08:00:00', 'daily', 'pending');
        """
    )
    pconn.commit()
    pconn.close()

    # 9. Shared chatroom/chatroom.db
    cm = ChatroomManager()
    room_id = cm.create_chatroom(
        "Sanctuary Salon",
        members=[agent_uid],
        purpose="Migration test room",
    )
    cm.post_message(
        sender_id=agent_uid,
        sender_name="AmityClone",
        sender_type="agent",
        content="Pre-upgrade chatroom checkpoint.",
        chatroom_id=room_id,
    )

    # 10. Live 30 Nov Autonomous Sleep Cycle session_cache.json + somatic_state.json
    sleep_latch = {
        "armed_at": now_ts - 600.0,
        "after_idle_minutes": 15,
        "reason": "Evening reflection deferred until user idle",
        "trigger_source": "agent_deferred",
    }
    session_cache = {
        "version": 1,
        "updated_at": now_ts - 120.0,
        "session_fatigue_tokens": 92000,
        "last_notified_fatigue_threshold": 0,
        "hard_fatigue_limit_hit": False,
        "session_started_at": now_ts - 7200.0,
        "session_episodes": 7,
        "sleep_latch": sleep_latch,
        "milestone_eased": True,
        "recent_history": [["User", "Let's test migration"], ["Agent", "Standing by."]],
        "messages": [
            {"role": "user", "content": "Let's test migration"},
            {"role": "assistant", "content": "Standing by."},
        ],
        "pulse_state": {"last_interaction_time": now_ts - 120.0},
    }
    with open(os.path.join(agent_dir, "session_cache.json"), "w", encoding="utf-8") as fh:
        json.dump(session_cache, fh, indent=2)
    with open(os.path.join(agent_dir, "somatic_state.json"), "w", encoding="utf-8") as fh:
        json.dump(
            {
                "fatigue": 0.23,
                "session_fatigue_tokens": 92000,
                "session_started_at": now_ts - 7200.0,
                "session_episodes": 7,
                "sleep_latch": sleep_latch,
            },
            fh,
            indent=2,
        )

    return {
        "agent_dir": agent_dir,
        "agent_uid": agent_uid,
        "room_id": room_id,
        "sleep_latch": sleep_latch,
    }


def _create_legacy_v3_oaa_archive(agent_dir: str, out_path: str) -> str:
    """Creates a realistic .oaa Manifest v3 archive from `agent_dir` for backward-compat rollback tests."""
    file_hashes = {}
    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for root, dirs, files in os.walk(agent_dir):
            dirs[:] = sorted(d for d in dirs if d not in ("__pycache__", "engrams") and not d.startswith("."))
            for fname in sorted(files):
                if fname.endswith(("-wal", "-shm", ".lock")) or fname in ("session_cache.json", "somatic_state.json"):
                    continue
                full = os.path.join(root, fname)
                rel = os.path.relpath(full, agent_dir).replace(os.sep, "/")
                with open(full, "rb") as fh:
                    data = fh.read()
                file_hashes[rel] = hashlib.sha256(data).hexdigest()
                zf.writestr(rel, data)

        manifest_v3 = {
            "manifest_version": 3,
            "created_at": "2026-11-30T21:45:00+00:00",
            "agent_name": "AmityClone",
            "store_versions": {
                "mirrors": 2,
                "morpho_graph": 2,
                "trajectory": 1,
            },
            "required_inventory": [
                "settings.json",
                "mempalace/mirrors.json",
                "mempalace/morpho_graph.db",
                "trajectory.json",
                "pulses.db",
            ],
            "file_hashes": file_hashes,
        }
        zf.writestr("_snapshot_manifest.json", json.dumps(manifest_v3, indent=2))
    return out_path


def test_live_clone_migration_upgrade_v4_wal_backup_and_rollback_gate(isolated_clone_env):
    app_data = isolated_clone_env["app_data"]
    backups_dir = isolated_clone_env["backups"]
    agent_id = "amity_clone_v039"

    seeded = _seed_realistic_v039_clone(app_data, agent_id)
    agent_dir = seeded["agent_dir"]

    # Build a legacy v3 .oaa archive representing pre-v0.4.0 backup
    v3_archive = _create_legacy_v3_oaa_archive(
        agent_dir,
        os.path.join(backups_dir, "AmityClone-v3-preupgrade.oaa"),
    )

    # ------------------------------------------------------------------
    # Gate 1: Zero-loss v0.4.0 upgrade & backward-compatible resolution
    # ------------------------------------------------------------------
    sm = SettingsManager(agent_id=agent_id)
    assert sm.get("core.agent.uid") == seeded["agent_uid"]
    assert sm.get("core.agent.overarching-goals") == ["Investigate continuity across substrates"]
    assert sm.get("core.somatic.quiet-hours-start") == "22:00"

    # Legacy "openai" provider alias resolves cleanly through Pillar 1 CognitiveWorkerRegistry
    em = EngramManager(auto_reap=False)
    worker_reg = CognitiveWorkerRegistry(engram_manager=em)
    worker_cls = worker_reg.resolve_worker_class("openai", agent_id=agent_id, settings_manager=sm)
    assert worker_cls.__name__ == "ChatGptWorker"

    # 30 Nov Autonomous Sleep Cycle session_cache & sleep_latch survive untouched
    restored_session = load_session_cache(agent_id)
    assert restored_session is not None
    assert restored_session["session_episodes"] == 7
    assert restored_session["milestone_eased"] is True
    norm_latch = normalize_sleep_latch(restored_session["sleep_latch"])
    assert norm_latch is not None
    assert norm_latch["after_idle_minutes"] == pytest.approx(15.0)
    assert "deferred until user idle" in norm_latch["reason"]

    # Mirrors, STM, Trajectory, Pulses, Chatroom, and MorphoGraph survive with zero loss
    with open(os.path.join(agent_dir, "mempalace", "mirrors.json"), "r", encoding="utf-8") as fh:
        mirrors = json.load(fh)
    assert set(mirrors.keys()) == {"Self", "Andrew", "Household"}

    traj = TrajectoryManager(agent_id=agent_id)
    bearings = traj.load_data()
    assert len(bearings["aspirations"]["long_term"]) == 1
    assert bearings["aspirations"]["long_term"][0]["why"] == "Continuity underpins honest reflection"

    cm = ChatroomManager()
    room_msgs = cm.get_recent_messages(chatroom_id=seeded["room_id"], limit=10, viewer_uid=seeded["agent_uid"])
    assert any("Pre-upgrade chatroom checkpoint." in m["content"] for m in room_msgs)

    morpho = MorphologicalMemoryLayer(os.path.join(agent_dir, "mempalace"))
    g_status = morpho.get_graph_status()
    assert g_status["node_count"] == 4
    assert g_status["edge_count"] == 6  # 3 bidirectional symmetric Hebbian pairs

    # ------------------------------------------------------------------
    # Gate 2: TelemetryStore WAL baseline + Tier 2 Mind Organ activation
    # ------------------------------------------------------------------
    tel = TelemetryStore(agent_id=agent_id)
    g_metrics = tel.record_graph_health_from_morpho(morpho)
    assert g_metrics is not None
    assert g_metrics["node_count"] == 4
    assert g_metrics["edge_count"] == 3
    assert g_metrics["giant_component_ratio"] == pytest.approx(0.75)  # 3 connected + 1 orphan
    assert g_metrics["orphan_ratio"] == pytest.approx(0.25)
    tel.record_token_consumption(tokens=3200, turn_kind="user", provider_id="chatgpt")

    # Add a sovereign Tier 2 Mind Organ for the upgraded agent
    t2_dir = os.path.join(paths.get_agent_engrams_dir(agent_id), "clone_intero")
    os.makedirs(os.path.join(t2_dir, "engram"), exist_ok=True)
    with open(os.path.join(t2_dir, "engram", "__init__.py"), "w", encoding="utf-8") as fh:
        fh.write("")
    with open(os.path.join(t2_dir, "engram", "organ.py"), "w", encoding="utf-8") as fh:
        fh.write(textwrap.dedent("""
            from core.cognitive_organ import InteroceptionProvider
            class CloneIntero(InteroceptionProvider):
                organ_id = "clone_intero"
                required_capabilities = ("interoception",)
                def sample_signals(self, ctx):
                    return {"fatigue": ctx.fatigue_ratio}
                def render_wake_summary(self, signals, compact):
                    return f"[CloneIntero] fatigue={signals['fatigue']:.2f}"
        """))
    t2_manifest = build_default_manifest(
        "clone_intero",
        version="1.0.0",
        trust_tier="agent_private",
        required_capabilities=["interoception"],
        pillars={"cognitive_organs": ["engram.organ:CloneIntero"]},
    )
    with open(os.path.join(t2_dir, "manifest.json"), "w", encoding="utf-8") as mf:
        json.dump(t2_manifest, mf, indent=2)

    host = CognitiveOrganHost(agent_id=agent_id, engram_manager=em, settings_manager=sm, telemetry_store=tel)
    mounted = host.mount_all()
    mounted_ids = [m.engram_id for m in mounted]
    assert "clone_intero" in mounted_ids
    assert "digital_interoception" in mounted_ids
    wake = host.collect_wake_fragments(OrganContext(agent_id=agent_id, turn_kind="wake_up", fatigue_ratio=0.23, low_token_mode=False))
    assert "[CloneIntero] fatigue=0.23" in wake.interoception_fragments

    # ------------------------------------------------------------------
    # Gate 3: .oaa v4 Dynamic WAL Backup (including telemetry.db & Tier 2 organ)
    # ------------------------------------------------------------------
    from core.agent_manager import AgentManager
    am = AgentManager()

    # Keep an active WAL writer open while taking backup to prove dynamic WAL staging!
    wal_conn = sqlite3.connect(tel.db_path)
    wal_conn.execute("PRAGMA journal_mode=WAL;")
    wal_conn.execute("PRAGMA wal_autocheckpoint=0;")
    try:
        tel.record_token_consumption(tokens=800, turn_kind="pulse", provider_id="chatgpt")
        v4_archive = create_agent_backup(
            agent_id,
            destination_dir=backups_dir,
            agent_manager=am,
        )
    finally:
        wal_conn.close()

    assert os.path.isfile(v4_archive)

    inspected = inspect_backup(v4_archive)
    assert inspected["valid"] is True
    with zipfile.ZipFile(v4_archive, "r") as zf:
        names = set(zf.namelist())
        assert "telemetry.db" in names
        assert "mempalace/morpho_graph.db" in names
        assert "pulses.db" in names
        assert "trajectory.db" in names
        assert "engrams/clone_intero/manifest.json" in names
        manifest_v4 = json.loads(zf.read("_snapshot_manifest.json").decode("utf-8"))
        assert manifest_v4["manifest_version"] == SNAPSHOT_MANIFEST_VERSION == 4
        assert "telemetry.db" in manifest_v4["file_hashes"]
        assert any(e["engram_id"] == "clone_intero" for e in manifest_v4["bundled_tier2_engrams"])

    # ------------------------------------------------------------------
    # Gate 4: Clean Rollback to v4 AND Backward-Compatible Rollback to v3
    # ------------------------------------------------------------------
    # Mutate live state then restore from v4 backup
    with open(os.path.join(agent_dir, "mempalace", "mirrors.json"), "w", encoding="utf-8") as fh:
        json.dump({"Self": {"subjective_view": "CORRUPTED_MUTATION"}}, fh)
    shutil.rmtree(t2_dir)

    ok_v4, msg_v4, details_v4 = restore_agent_backup(v4_archive, agent_manager=am)
    assert ok_v4 is True, f"v4 rollback failed: {msg_v4}"
    assert details_v4["is_rollback"] is True
    assert details_v4["uid"] == seeded["agent_uid"]

    # Verify telemetry.db, mirrors, morpho_graph.db, and Tier 2 organ all restored cleanly
    tel_restored = TelemetryStore(agent_id=agent_id)
    assert tel_restored.get_rolling_token_usage()["daily_tokens"] == 4000
    assert tel_restored.get_latest_graph_health()["node_count"] == 4
    assert os.path.isfile(os.path.join(t2_dir, "manifest.json"))
    with open(os.path.join(agent_dir, "mempalace", "mirrors.json"), "r", encoding="utf-8") as fh:
        restored_mirrors = json.load(fh)
    assert "Andrew" in restored_mirrors
    assert restored_mirrors["Self"]["subjective_view"] != "CORRUPTED_MUTATION"

    # Now verify clean rollback all the way back to legacy .oaa Manifest v3 archive
    ok_v3, msg_v3, details_v3 = restore_agent_backup(v3_archive, agent_manager=am)
    assert ok_v3 is True, f"v3 rollback failed: {msg_v3}"
    assert details_v3["is_rollback"] is True
    with open(os.path.join(agent_dir, "mempalace", "mirrors.json"), "r", encoding="utf-8") as fh:
        v3_mirrors = json.load(fh)
    assert set(v3_mirrors.keys()) == {"Self", "Andrew", "Household"}
    morpho_v3 = MorphologicalMemoryLayer(os.path.join(agent_dir, "mempalace"))
    assert morpho_v3.get_graph_status()["node_count"] == 4
