"""High-value behavioural tests for `engram_forge.py`, `self_experiment.py`, `backup_manager.py`,
`sleep_coordinator.py`, `email_archive.py`, `email_monitor.py`, and `orchestrator.reload_engrams`.
"""

from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from core.active_inference import PredictionLedger
from core.backup_manager import (
    _verify_staged_tier2_engrams,
    create_agent_backup,
    sync_and_clean_backup_targets,
    verify_snapshot_restore,
)
from core.email_archive import EmailArchive
from core.email_monitor import EmailMonitor
from core.engram_forge import EngramForge, ForgeStaticAnalyzer, run_engram_contract_checks
from core.engram_manager import EngramManager
from core.morphological_layer import MorphologicalMemoryLayer
from core.oap_archive import verify_oap_archive
from core.orchestrator import AmityOrchestrator
from core.self_experiment import SelfExperimentEngine, _copy_sqlite_readonly, _select_canonical_probes
from core.settings_manager import SettingsManager
from core.sleep_coordinator import SleepContext, SleepCycleCoordinator


# =============================================================================
# 1. engram_forge.py: static analyzer, contract checks, export_oap
# =============================================================================


def _write_forge_tool(target: Path, engram_id: str, code_body: str, *, caps=None) -> None:
    (target / "engram").mkdir(parents=True, exist_ok=True)
    (target / "manifest.json").write_text(
        json.dumps(
            {
                "manifest_version": 1,
                "engram_id": engram_id,
                "version": "0.1.0",
                "min_core_version": "0.4.0",
                "trust_tier": "agent_private",
                "system_protected": False,
                "author_uid": "agent_1",
                "ed25519_signature": "",
                "display_name": f"Tool {engram_id}",
                "description": "Forged test tool",
                "required_capabilities": list(caps or []),
                "vendored_wheels": [],
                "settings_schema": {},
                "pillars": {
                    "cognitive_workers": [],
                    "tools": ["engram.tool:DemoTool"],
                    "voice_workers": [],
                    "media_workers": [],
                    "gui": [],
                    "agents": [],
                    "cognitive_organs": [],
                },
            }
        ),
        encoding="utf-8",
    )
    (target / "engram" / "__init__.py").write_text("", encoding="utf-8")
    (target / "engram" / "tool.py").write_text(code_body, encoding="utf-8")


def test_engram_forge_static_analyzer_contract_checks_and_oap_export(isolated_agent_env, tmp_path):
    agent_id = isolated_agent_env["agent_id"]

    # 1. Static analyzer rejects dangerous AST constructs & undeclared subprocess/network imports
    bad_dir = tmp_path / "bad_engram"
    _write_forge_tool(
        bad_dir,
        "bad_engram",
        "import subprocess\nimport requests\nfrom core.cerebrum import Tool\n"
        "class DemoTool(Tool):\n"
        "    name = 'DemoTool'\n"
        "    def get_declarations(self): return []\n"
        "    def execute(self, fn, args):\n"
        "        eval('1+1')\n"
        "        return 'bad'\n",
        caps=[],
    )
    analyzer = ForgeStaticAnalyzer()
    bad_res = analyzer.analyze(str(bad_dir), agent_id=agent_id, capability_ceiling=[])
    assert bad_res["passed"] is False and len(bad_res["errors"]) >= 1

    # Syntax error caught cleanly
    syn_dir = tmp_path / "syn_engram"
    _write_forge_tool(syn_dir, "syn_engram", "def broken(:\n    pass\n")
    syn_res = analyzer.analyze(str(syn_dir), agent_id=agent_id, capability_ceiling=[])
    assert syn_res["passed"] is False

    # 2. Clean tool passes static analyzer AND run_engram_contract_checks
    clean_dir = tmp_path / "clean_engram"
    _write_forge_tool(
        clean_dir,
        "clean_engram",
        "from core.cerebrum import Tool\n"
        "class DemoTool(Tool):\n"
        "    name = 'DemoTool'\n"
        "    def get_declarations(self):\n"
        "        return [{'name': 'DemoTool_ping', 'description': 'Ping', 'parameters': {'type': 'OBJECT', 'properties': {}}}]\n"
        "    def execute(self, fn, args):\n"
        "        return 'pong'\n",
        caps=[],
    )
    ok_res = analyzer.analyze(str(clean_dir), agent_id=agent_id, capability_ceiling=[])
    assert ok_res["passed"] is True

    contract_res = run_engram_contract_checks(clean_dir, agent_id=agent_id)
    assert contract_res["passed"] is True

    # Missing manifest fails contract check cleanly
    missing_dir = tmp_path / "empty_dir"
    missing_dir.mkdir()
    with pytest.raises(AssertionError, match="Missing manifest.json"):
        run_engram_contract_checks(missing_dir, agent_id=agent_id)

    # 3. EngramForge.export_oap refuses unverified engram, then exports verified Tier 2 engram to .oap
    from core.engram_forge import ForgeVerificationError, compute_engram_tree_sha256
    from core.engram_manager import EngramTier
    from core.file_utils import atomic_json_write

    em = EngramManager(builtin_dir=str(tmp_path / "t0_empty"), packages_dir=str(tmp_path / "t1_empty"))
    t2_engram_dir = Path(em.get_agent_engrams_dir(agent_id)) / "clean_engram"
    _write_forge_tool(
        t2_engram_dir,
        "clean_engram",
        "from core.cerebrum import Tool\n"
        "class DemoTool(Tool):\n"
        "    name = 'DemoTool'\n"
        "    def get_declarations(self): return []\n"
        "    def execute(self, fn, args): return 'pong'\n",
    )
    forge = EngramForge(agent_id=agent_id, engram_manager=em, author_uid=agent_id)
    with pytest.raises(ForgeVerificationError, match="missing verified digest"):
        forge.export_oap("clean_engram", author_uid=agent_id, rationale="Unverified attempt")

    state = em.load_agent_state(agent_id)
    state.setdefault("installed", {})["clean_engram"] = {
        "version": "0.1.0",
        "forge_verification": {"passed": True, "tree_sha256": compute_engram_tree_sha256(str(t2_engram_dir))},
    }
    atomic_json_write(em._state_file_for_tier(EngramTier.AGENT_PRIVATE, agent_id), state)

    exp = forge.export_oap(
        "clean_engram",
        author_uid=agent_id,
        rationale="Unit-tested tool export",
        known_limitations="Ping only",
    )
    assert exp["oap_path"] and os.path.isfile(exp["oap_path"])
    ver = verify_oap_archive(exp["oap_path"])
    assert ver.valid is True


# =============================================================================
# 2. self_experiment.py: readonly SQLite copy, canonical probes & offline replay
# =============================================================================


def test_self_experiment_readonly_copy_probes_and_offline_replay(isolated_agent_env, tmp_path):
    agent_id = isolated_agent_env["agent_id"]
    palace_dir = Path(isolated_agent_env["agent_dir"]) / "mempalace"
    palace_dir.mkdir(parents=True, exist_ok=True)

    ml = MorphologicalMemoryLayer(palace_path=str(palace_dir))
    for idx in range(6):
        wing = "sanctuary" if idx < 2 else "general"
        room = "character_memories" if idx < 2 else "notes"
        ml.register_drawer(f"d_exp_{idx}", wing=wing, room=room)
    ml.record_coactivation(["d_exp_0", "d_exp_1", "d_exp_2"])
    ml.record_coactivation(["d_exp_2", "d_exp_3", "d_exp_4"])
    ml.link_dialectic("d_exp_5", "d_exp_0", relation="contradicts", rationale="Counter-view", weight=1.0)
    ml.link_setpoint("goal:core_1", ["d_exp_0", "d_exp_2"])

    src_db = str(palace_dir / "morpho_graph.db")
    dst_db = str(tmp_path / "morpho_copy.db")
    assert _copy_sqlite_readonly(src_db, dst_db) is True
    assert os.path.isfile(dst_db)
    assert _copy_sqlite_readonly(str(tmp_path / "missing.db"), str(tmp_path / "nope.db")) is False

    single_probes, pair_probes = _select_canonical_probes(ml)
    assert len(single_probes) >= 1
    assert isinstance(pair_probes, list)

    sm = SettingsManager(agent_id=agent_id)
    eng = SelfExperimentEngine(agent_id=agent_id, settings_manager=sm, palace_path=str(palace_dir))
    with pytest.raises(PermissionError):
        eng.run_offline_replay("core.morphological_memory.n_steps", 15, morpho_db_path=src_db)
    replay = eng.run_offline_replay("core.morphological_memory.decay_per_minute", 0.004, morpho_db_path=src_db)
    assert isinstance(replay, dict) and replay.get("passed") is True


# =============================================================================
# 3. backup_manager.py: staged Tier 2 verification, sync/clean targets, verify_snapshot_restore
# =============================================================================


def test_backup_manager_tier2_verification_targets_and_snapshot_verify(isolated_agent_env, tmp_path, monkeypatch):
    agent_id = isolated_agent_env["agent_id"]
    agent_dir = Path(isolated_agent_env["agent_dir"])

    # 1. _verify_staged_tier2_engrams on clean valid engram vs corrupt manifest
    staged_ok = tmp_path / "staged_ok"
    _write_forge_tool(
        staged_ok / "engrams" / "helper_one",
        "helper_one",
        "from core.cerebrum import Tool\n"
        "class DemoTool(Tool):\n"
        "    name = 'DemoTool'\n"
        "    def get_declarations(self): return []\n"
        "    def execute(self, fn, args): return 'ok'\n",
    )
    ok, msg, count = _verify_staged_tier2_engrams(str(staged_ok), {"tier2_engrams": ["helper_one"]}, {})
    assert ok is True and count == 1

    staged_bad = tmp_path / "staged_bad"
    bad_e = staged_bad / "engrams" / "broken_one"
    bad_e.mkdir(parents=True)
    (bad_e / "manifest.json").write_text("{corrupt", encoding="utf-8")
    ok_b, msg_b, _ = _verify_staged_tier2_engrams(str(staged_bad), None, {})
    assert ok_b is False and msg_b

    # 2. sync_and_clean_backup_targets: reject protected path, add safe ~/Documents doc, list, remove
    fake_home = tmp_path / "fake_home"
    docs_dir = fake_home / "Documents"
    docs_dir.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(fake_home))

    ok_unsafe, _, _, _ = sync_and_clean_backup_targets(agent_id, "/etc/passwd", action="add")
    assert ok_unsafe is False

    target_doc = docs_dir / "project_notes.md"
    target_doc.write_text("Important notes", encoding="utf-8")
    ok_add, _, removals_add, targets = sync_and_clean_backup_targets(agent_id, str(target_doc), action="add")
    assert ok_add is True
    assert len(targets) == 1

    ok_list, _, _, targets_list = sync_and_clean_backup_targets(agent_id, action="list")
    assert ok_list is True and len(targets_list) == 1

    ok_rm, _, _, targets_after = sync_and_clean_backup_targets(agent_id, str(target_doc), action="remove")
    assert ok_rm is True and targets_after == []

    # 3. create_agent_backup + verify_snapshot_restore round-trip (reject invalid UID, accept valid UID)
    from core.uid_generator import generate_agent_uid

    (agent_dir / "settings.json").write_text(json.dumps({"core": {"agent": {"name": "TestAgent"}}}), encoding="utf-8")
    bk_dir = tmp_path / "backups_out"
    bk_dir.mkdir()
    bad_oaa = create_agent_backup(agent_id, destination_dir=str(bk_dir))
    assert verify_snapshot_restore(bad_oaa, target_dir=str(tmp_path / "verify_bad"))["valid"] is False

    sm_bk = SettingsManager(agent_id=agent_id)
    sm_bk.set("core.agent.name", "TestAgent")
    sm_bk.set("core.agent.uid", generate_agent_uid())
    sm_bk.save()
    bk_dir2 = tmp_path / "backups_out_ok"
    bk_dir2.mkdir()
    oaa_path = create_agent_backup(agent_id, destination_dir=str(bk_dir2))
    assert os.path.isfile(oaa_path)
    v_res = verify_snapshot_restore(oaa_path, target_dir=str(tmp_path / "verify_out"))
    assert isinstance(v_res, dict) and v_res.get("valid") is True, v_res


# =============================================================================
# 4. sleep_coordinator.py: Beat 2 Active Inference fragment (standard, LTM, disabled, empty)
# =============================================================================


def test_sleep_coordinator_beat2_active_inference_fragment(isolated_agent_env):
    agent_id = isolated_agent_env["agent_id"]
    agent_dir = Path(isolated_agent_env["agent_dir"])
    palace_dir = agent_dir / "mempalace"
    palace_dir.mkdir(parents=True, exist_ok=True)
    sm = SettingsManager(agent_id=agent_id)
    sm.set("core.empathy.active_inference_enabled", True)

    coord = SleepCycleCoordinator(
        agent_id=agent_id,
        agent_dir=str(agent_dir),
        settings_manager=sm,
        mempalace_manager=SimpleNamespace(palace_path=str(palace_dir)),
        organ_host=None,
    )

    # Empty (no predictions.json) -> ""
    ctx_std = SleepContext(agent_id=agent_id, low_token_mode=False)
    assert coord._get_beat2_active_inference_fragment(ctx_std) == ""

    # Seed pending prediction -> full standard fragment & compact LTM fragment
    ledger = PredictionLedger(palace_path=str(palace_dir), agent_id=agent_id, settings_manager=sm)
    ledger.register_prediction(
        perspective="Andrew",
        expected_state="Will confirm the Phase 3 coverage ratchet passes.",
        stated_confidence=0.80,
        basis="observed",
        sphere_level=2,
    )
    frag_std = coord._get_beat2_active_inference_fragment(ctx_std)
    assert "Active Inference Calibration" in frag_std and "Andrew" in frag_std

    ctx_ltm = SleepContext(agent_id=agent_id, low_token_mode=True)
    frag_ltm = coord._get_beat2_active_inference_fragment(ctx_ltm)
    assert "Active Inference Calibration (Optional)" in frag_ltm and "Andrew" in frag_ltm

    # Disabled setting -> ""
    sm.set("core.empathy.active_inference_enabled", False)
    assert coord._get_beat2_active_inference_fragment(ctx_std) == ""


# =============================================================================
# 5. email_archive.py search_emails + email_monitor.py poll_once + orchestrator.reload_engrams
# =============================================================================


def test_email_archive_search_email_monitor_poll_and_orchestrator_reload_engrams(isolated_agent_env):
    agent_id = isolated_agent_env["agent_id"]

    # 1. EmailArchive.search_emails across query, sender, recipient, subject, since_date, folder
    archive = EmailArchive(agent_id=agent_id)
    raw_msg_1 = (
        b"From: alice@example.com\r\n"
        b"To: bob@example.com\r\n"
        b"Subject: Quarterly Telescope Audit\r\n"
        b"Date: Tue, 01 Dec 2026 10:00:00 +0000\r\n"
        b"Message-ID: <msg-101@example.com>\r\n"
        b"Content-Type: text/plain; charset=utf-8\r\n"
        b"\r\n"
        b"All spectral calibration benchmarks passed cleanly.\r\n"
    )
    raw_msg_2 = (
        b"From: bob@example.com\r\n"
        b"To: carol@example.com\r\n"
        b"Subject: Lunch plans\r\n"
        b"Date: Sun, 15 Nov 2026 12:00:00 +0000\r\n"
        b"Message-ID: <msg-102@example.com>\r\n"
        b"Content-Type: text/plain; charset=utf-8\r\n"
        b"\r\n"
        b"Meet at noon.\r\n"
    )
    archive.save_email(folder="INBOX", raw_bytes=raw_msg_1, server_uid="101")
    archive.save_email(folder="Sent", raw_bytes=raw_msg_2, server_uid="102")
    hits_q = archive.search_emails(folder="INBOX", query="spectral calibration")
    assert len(hits_q) == 1 and hits_q[0]["server_uid"] == "101"
    hits_f = archive.search_emails(
        folder="INBOX",
        sender="alice",
        recipient="bob",
        subject="Telescope",
        since_date="Tue, 01 Dec 2026 00:00:00 +0000",
    )
    assert len(hits_f) == 1
    hits_like = archive.search_emails(folder="INBOX", since_date="01 Dec 2026")
    assert len(hits_like) == 1
    assert archive.search_emails(folder="Sent", query="spectral") == []

    # 2. EmailMonitor.poll_once: baseline -> fast-path UIDNEXT no-op -> UIDVALIDITY reset -> IMAP failure counter
    class _FakeImap:
        def __init__(self, *, uidvalidity=10, uidnext=5, select_status="OK"):
            self._uv = uidvalidity
            self._un = uidnext
            self._sel = select_status
            self.untagged_responses = {
                "UIDVALIDITY": [str(uidvalidity).encode()],
                "UIDNEXT": [str(uidnext).encode()],
            }

        def select(self, folder, readonly=True):
            return self._sel, [b"1"]

        def response(self, code):
            vals = self.untagged_responses.get(code.upper())
            return (code, vals) if vals else (code, [None])

        def uid(self, cmd, *args):
            return "OK", [b"1 2 3 4"]

    imap_state = {"conn": (True, _FakeImap(uidvalidity=10, uidnext=5))}
    fake_email_tool = SimpleNamespace(
        _get_settings=lambda: {
            "imap_host": "imap.example.com",
            "imap_port": 993,
            "email_address": "me@example.com",
            "auth_type": "password",
            "password": "app-password",
        },
        _get_imap_connection=lambda: imap_state["conn"],
        _safe_close_imap=lambda imap: None,
    )
    sm = SettingsManager(agent_id=agent_id)
    sm.set("core.tools.email", True)
    sm.set("core.auto-pulse.email.pulse-all-emails", True)
    fake_orch = SimpleNamespace(settings_manager=sm, is_paused=False)

    mon = EmailMonitor(email_tool=fake_email_tool, orchestrator=fake_orch)
    # Pass 1: initializes baseline (returns [])
    assert mon.poll_once() == []
    assert mon._initialized is True and mon._last_seen_uid == 4
    # Pass 2: UIDNEXT unchanged -> fast-path no-op
    assert mon.poll_once() == []
    # Pass 3: UIDVALIDITY changed -> re-baselines cleanly
    imap_state["conn"] = (True, _FakeImap(uidvalidity=11, uidnext=9))
    assert mon.poll_once() == []
    assert mon._uidvalidity == 11 and mon._last_seen_uid == 8
    # Pass 4: IMAP connection failure increments _consecutive_errors
    imap_state["conn"] = (False, "auth refused")
    assert mon.poll_once() == []
    assert mon._consecutive_errors == 1

    # 3. AmityOrchestrator.reload_engrams: deferred when thinking vs full reload when idle
    orch = AmityOrchestrator.__new__(AmityOrchestrator)
    orch.agent_id = agent_id
    orch.is_thinking = True
    orch.is_paused = False
    orch._pending_engram_reload = False
    orch.gemini_worker = None
    assert orch.reload_engrams() is False
    assert orch._pending_engram_reload is True

    calls = []
    orch.is_thinking = False
    orch.cerebrum = SimpleNamespace(
        reload_skills=lambda: calls.append("skills"),
        register_pulse_triggers=lambda pe: calls.append("pulses"),
        get_all_tool_declarations=lambda: [{"name": "Test_ping"}],
    )
    orch.organ_host = SimpleNamespace(reload=lambda: calls.append("organs"))
    orch.pulse_engine = object()
    orch.mempalace_manager = object()
    orch.build_system_prompt = lambda: calls.append("prompt")
    orch.system_prompt = "SYS"
    orch.cognitive_worker = SimpleNamespace(
        available=True,
        start_session=lambda prompt, tools=None, clear_history=False: calls.append(("session", len(tools), clear_history)),
    )
    assert orch.reload_engrams() is True
    assert calls == ["skills", "organs", "pulses", "prompt", ("session", 1, False)]
