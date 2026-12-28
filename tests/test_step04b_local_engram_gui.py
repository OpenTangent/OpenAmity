"""Step 04b unit tests: Minimal Local Engram Manager GUI & Peer Commons Review Dialog.

Verifies (offline, under tests/conftest.py loopback socket guard, isolated XDG_DATA_HOME):
1. Per-agent isolation in MainWindow + ChatroomSidebar + EngramManagerPanel
   (Agent A's Tier 2 Engrams never leak under Agent B; per-agent toggle isolation).
2. Governance & quarantine visibility:
   - system_protected lock badge prevents disabling core safety Engrams
   - quarantined Tier 2 organs display last-fault diagnostic summary & Reset Quarantine action
   - fork-drift warning badge ("Upstream updated — review diff") renders when
     forked_from_version < tier0_version, with offline unified diff preview
   - capability pills render default-on & elevated capabilities
3. Offline .oap import (canary staging + capability check into Tier 1 or Tier 2),
   Tier 2 export (to local .oap path and engram_commons/), and Peer Commons review dialog
   displaying RATIONALE.md, capability diff, and VALIDATION_REPORT.json requiring explicit
   human confirmation (cancel = zero install; accept = clean install) with zero network calls.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
from unittest.mock import patch

import pytest
pytestmark = pytest.mark.usefixtures("fast_mempalace_embedder")
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QDialog, QMessageBox


from core.agent_manager import AgentManager
from core.engram_manager import EngramCapabilityError, EngramManager
from core.oap_archive import build_default_manifest, pack_oap_archive, verify_oap_archive
from core.runtime_governance import EngramTier
from gui.engram_manager_panel import (
    MAX_CARD_WIDTH,
    MIN_CARD_HEIGHT,
    MIN_CARD_WIDTH,
    EngramManagerPanel,
    OapImportDialog,
    PeerCommonsReviewDialog,
    compute_fork_drift_diff,
    format_engram_type_label,
    get_engram_type_keys,
    get_primary_engram_type,
    inspect_commons_archive,
)
from gui.main_window import MainWindow


# ---------------------------------------------------------------------------
# Helpers to build valid pure-Python Engrams & .oap archives offline
# ---------------------------------------------------------------------------
def _create_engram_dir(
    parent_dir: str,
    engram_id: str,
    *,
    version: str = "0.1.0",
    trust_tier: str = "official",
    system_protected: bool = False,
    required_capabilities: list[str] | None = None,
    pillar: str = "cognitive_organs",
    pillars: dict[str, list[str]] | None = None,
    display_name: str = "",
    description: str = "",
    body_return: str = "ok",
    rationale: str | None = None,
    validation_report: dict | None = None,
    include_tests: bool = False,
) -> str:
    engram_dir = os.path.join(parent_dir, engram_id)
    os.makedirs(os.path.join(engram_dir, "engram"), exist_ok=True)

    resolved_pillars = pillars if pillars is not None else {pillar: ["engram.main:SampleComponent"]}
    manifest = build_default_manifest(
        engram_id=engram_id,
        version=version,
        min_core_version="0.4.0",
        trust_tier=trust_tier,
        system_protected=system_protected,
        required_capabilities=required_capabilities if required_capabilities is not None else ["memory_read"],
        pillars=resolved_pillars,
    )
    if display_name:
        manifest["display_name"] = display_name
    if description:
        manifest["description"] = description

    with open(os.path.join(engram_dir, "manifest.json"), "w", encoding="utf-8") as mf:
        json.dump(manifest, mf, indent=2)

    with open(os.path.join(engram_dir, "engram", "__init__.py"), "w", encoding="utf-8") as fh:
        fh.write("")

    with open(os.path.join(engram_dir, "engram", "main.py"), "w", encoding="utf-8") as fh:
        fh.write(
            "class SampleComponent:\n"
            f"    engram_id = {engram_id!r}\n"
            "    def run(self):\n"
            f"        return {body_return!r}\n"
        )

    if rationale is not None:
        with open(os.path.join(engram_dir, "RATIONALE.md"), "w", encoding="utf-8") as rf:
            rf.write(rationale)

    if validation_report is not None:
        with open(os.path.join(engram_dir, "VALIDATION_REPORT.json"), "w", encoding="utf-8") as vf:
            json.dump(validation_report, vf, indent=2)

    if include_tests:
        os.makedirs(os.path.join(engram_dir, "tests"), exist_ok=True)
        with open(os.path.join(engram_dir, "tests", "test_sample.py"), "w", encoding="utf-8") as tf:
            tf.write("def test_ok():\n    assert True\n")

    return engram_dir


@pytest.fixture
def isolated_env(monkeypatch):
    from core.chatroom_manager import ChatroomManager

    ChatroomManager._instance = None
    tmp_root = tempfile.mkdtemp(prefix="openamity_step04b_")
    data_dir = os.path.join(tmp_root, "data")
    builtin_dir = os.path.join(tmp_root, "builtin_engrams")
    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(builtin_dir, exist_ok=True)

    monkeypatch.setenv("XDG_DATA_HOME", data_dir)
    monkeypatch.setattr("config.paths.get_app_data_dir", lambda: data_dir)
    monkeypatch.setattr(
        "config.paths.get_base_dir_for",
        lambda aid: os.path.join(data_dir, "agents", aid) if aid else os.path.join(data_dir, "agents", "default"),
    )
    monkeypatch.setattr(
        "config.paths.get_mempalace_dir",
        lambda aid: os.path.join(data_dir, "agents", aid, "mempalace")
        if aid
        else os.path.join(data_dir, "agents", "default", "mempalace"),
    )
    monkeypatch.setattr("config.paths.get_chatroom_dir", lambda: os.path.join(data_dir, "chatroom"))

    yield {
        "tmp_root": tmp_root,
        "data_dir": data_dir,
        "builtin_dir": builtin_dir,
    }

    ChatroomManager._instance = None
    shutil.rmtree(tmp_root, ignore_errors=True)


# ---------------------------------------------------------------------------
# 1. Per-Agent Isolation in MainWindow + ChatroomSidebar + EngramManagerPanel
# ---------------------------------------------------------------------------
def test_per_agent_isolation_on_sidebar_switch_in_main_window(qapp, isolated_env, monkeypatch):
    from PySide6.QtCore import Signal as QtSignal
    from PySide6.QtWidgets import QWidget
    from core.chat_history_manager import ChatHistoryManager
    from core.events import Signal as CoreSignal
    from core.settings_manager import SettingsManager

    class _LightOrch:
        def __init__(self, agent_id):
            self.agent_id = agent_id
            self.settings_manager = SettingsManager(agent_id=agent_id)
            self.chat_history_manager = ChatHistoryManager(agent_id=agent_id)
            self.is_paused = False
            self.is_busy = False
            self.is_thinking = False
            self.pulse_engine = None
            for sig in (
                "on_message_appended", "on_message_record_appended", "on_thought_card_updated",
                "on_busy_state_changed", "on_amplitude_emitted", "on_waveform_emitted",
                "on_paused_state_changed", "on_pause_pending", "on_tool_started",
                "on_tool_finished", "on_listening_state_changed", "on_somatic_state_changed",
                "on_shutdown_complete",
            ):
                setattr(self, sig, CoreSignal())
        def compute_sleep_pressure(self):
            return {"is_drowsy": False, "tooltip": "Fatigue: 0%", "sleep_pressure": 0.0}
        def reload_settings(self, *args, **kwargs): pass
        def reload_engrams(self, *args, **kwargs): pass
        def shutdown(self, force_sleep=False):
            self.on_shutdown_complete.emit()

    class _LightSettings(QWidget):
        close_requested = QtSignal()
        wizard_finished = QtSignal()
        settings_saved = QtSignal(object)
        agent_restored = QtSignal(str)
        def __init__(self, parent=None):
            super().__init__(parent)
            self.agent_manager = None
            self.wizard_mode = False
            self.settings = None
        def set_wizard_mode(self, enabled): self.wizard_mode = bool(enabled)
        def set_section(self, idx): pass
        def load_settings(self, sm): self.settings = sm
        def load_system_config(self): pass
        def save_settings(self): pass

    monkeypatch.setattr(AgentManager, "start_hook_server", lambda self: None)
    _fast_orch = lambda self, aid: self.orchestrators.setdefault(aid, _LightOrch(aid))
    monkeypatch.setattr(AgentManager, "get_orchestrator", _fast_orch)
    monkeypatch.setattr(AgentManager, "start_agent", _fast_orch)

    agent_manager = AgentManager()
    aid_a = agent_manager.create_new_agent()
    aid_b = agent_manager.create_new_agent()

    # Seed an Agent-A-only Tier 2 Engram
    mgr = EngramManager()
    src_dir = _create_engram_dir(
        isolated_env["tmp_root"],
        "agent_a_private_organ",
        version="0.2.0",
        trust_tier="agent_private",
        required_capabilities=["memory_read", "interoception"],
        display_name="Agent A Private Organ",
    )
    oap_path = os.path.join(isolated_env["tmp_root"], "agent_a_private_organ.oap")
    pack_oap_archive(src_dir, oap_path)
    mgr.install_oap(oap_path, tier=EngramTier.AGENT_PRIVATE, agent_id=aid_a, actor="human")

    with patch("gui.main_window.SpellCheckHighlighter"), patch("gui.settings_panel.SettingsPanelWidget", _LightSettings):
        window = MainWindow(agent_manager)

    try:
        window.switch_to_agent(aid_a)
        # Open Engram Manager via the Open Amity Settings sidebar panel
        window.btn_open_amity_settings.click()
        settings_panel = window.chatroom_sidebar.open_amity_settings_panel
        settings_panel._agent_sub_buttons[aid_a][("agent_engram", aid_a)].click()
        qapp.processEvents()

        assert window.stacked_layout.currentIndex() == 3
        panel = window.engram_manager_panel
        assert panel.agent_id == aid_a
        assert "agent_a_private_organ" in panel.cards
        assert "T2 · Private" in panel.cards["agent_a_private_organ"].badge_tier.text()
        assert "agent_private" in panel.cards["agent_a_private_organ"].badge_trust.text()
        assert panel.cards["agent_a_private_organ"].badge_type.text() == "Mind Organ"

        # Switch to Agent B's Engram Manager via the Settings sidebar panel
        settings_panel._agent_sub_buttons[aid_b][("agent_engram", aid_b)].click()
        qapp.processEvents()

        # Panel remains open & synchronized to Agent B; Agent A's Tier 2 Engram MUST NOT appear
        assert window.stacked_layout.currentIndex() == 3
        assert panel.agent_id == aid_b
        assert "agent_a_private_organ" not in panel.cards
        assert "agent_a_private_organ" not in panel.get_visible_engram_ids()

        # Switch back to Agent A via the Settings sidebar -> Agent A's Tier 2 Engram reappears
        settings_panel._agent_sub_buttons[aid_a][("agent_engram", aid_a)].click()
        qapp.processEvents()
        assert panel.agent_id == aid_a
        assert "agent_a_private_organ" in panel.cards

        # Closing panel returns to main conversation stack (index 0) and closes the Settings sidebar
        panel.btn_close.click()
        qapp.processEvents()
        assert window.stacked_layout.currentIndex() == 0
        assert not window.chatroom_sidebar.is_settings_panel_open()
    finally:
        window.close()
        qapp.processEvents()


# ---------------------------------------------------------------------------
# 2. System Protected Lock, Per-Agent Toggle, Quarantine Diagnostics & Drift
# ---------------------------------------------------------------------------
def test_governance_protected_quarantine_and_fork_drift_ui(qapp, isolated_env):
    builtin_dir = isolated_env["builtin_dir"]

    # Tier 0 system_protected core Engram
    _create_engram_dir(
        builtin_dir,
        "core_guard",
        version="1.0.0",
        trust_tier="official",
        system_protected=True,
        required_capabilities=["memory_read", "subprocess"],
        pillar="tools",
        display_name="Core Safety Guard",
    )
    # Tier 0 non-protected Engram (for per-agent disable + fork drift test)
    _create_engram_dir(
        builtin_dir,
        "reflective_lens",
        version="0.1.0",
        trust_tier="official",
        system_protected=False,
        required_capabilities=["memory_read", "network"],
        pillar="cognitive_organs",
        display_name="Reflective Lens",
        body_return="v1",
    )

    mgr = EngramManager(builtin_dir=builtin_dir, auto_reap=False)

    # Fork reflective_lens v0.1.0 into agent_a Tier 2 (with explicit network opt-in),
    # then bump Tier 0 upstream to v0.2.0
    mgr.fork_to_agent(
        "reflective_lens",
        "agent_a",
        actor="human",
        settings_manager={"core": {"engrams": {"capabilities": {"network": True}}}},
    )
    upstream_dir = os.path.join(builtin_dir, "reflective_lens")
    with open(os.path.join(upstream_dir, "manifest.json"), "r", encoding="utf-8") as mf:
        up_manifest = json.load(mf)
    up_manifest["version"] = "0.2.0"
    with open(os.path.join(upstream_dir, "manifest.json"), "w", encoding="utf-8") as mf:
        json.dump(up_manifest, mf, indent=2)
    with open(os.path.join(upstream_dir, "engram", "main.py"), "w", encoding="utf-8") as fh:
        fh.write("class SampleComponent:\n    engram_id = 'reflective_lens'\n    def run(self):\n        return 'v2_fix'\n")

    # Install a Tier 2 organ on agent_a and quarantine it with structured diagnostics
    faulty_src = _create_engram_dir(
        isolated_env["tmp_root"],
        "faulty_sensor",
        version="0.3.0",
        trust_tier="agent_private",
        required_capabilities=["interoception"],
        display_name="Faulty Sensor",
    )
    faulty_oap = os.path.join(isolated_env["tmp_root"], "faulty_sensor.oap")
    pack_oap_archive(faulty_src, faulty_oap)
    mgr.install_oap(faulty_oap, tier=EngramTier.AGENT_PRIVATE, agent_id="agent_a", actor="human")
    mgr.quarantine_engram(
        "agent_a",
        "faulty_sensor",
        "Auto-quarantined after 3 faults in sample_signals: ValueError: sensor exploded",
        diagnostics={
            "engram_id": "faulty_sensor",
            "hook_name": "sample_signals",
            "exception_type": "ValueError",
            "message": "sensor exploded",
            "fault_count": 3,
            "rollback_version": "0.2.0",
            "frames": [{"file": "engram/main.py", "line": 42, "function": "sample_signals"}],
        },
    )

    panel = EngramManagerPanel(engram_manager=mgr)
    try:
        panel.set_agent_id("agent_a")
        panel.show()
        panel.resize(960, 720)
        qapp.processEvents()

        # A) system_protected lock badge, green Active state & blocked toggle
        core_card = panel.cards["core_guard"]
        assert core_card.badge_protected is not None
        assert "System Protected" in core_card.badge_protected.text()
        assert core_card.badge_type.text() == "Tool"
        assert core_card.is_active is True
        assert core_card.is_toggleable is False
        assert not hasattr(core_card, "chk_enabled")
        assert core_card.badge_active is not None
        assert core_card.badge_active.text() == "✓ Active"
        assert "#2e7d32" in core_card.styleSheet()
        # Clicking or calling toggle() on system_protected card must be a no-op
        assert core_card.toggle() is False
        QTest.mouseClick(core_card, Qt.LeftButton)
        qapp.processEvents()
        # Attempting programmatic disable must fail safely and remain enabled
        assert panel.toggle_engram("core_guard", False) is False
        assert mgr.resolve_for_agent("agent_a")["core_guard"].enabled is True
        # Capability pills rendered (both default-on and elevated)
        cap_texts = [p.text() for p in core_card.capability_pills]
        assert "memory_read" in cap_texts
        assert "subprocess" in cap_texts

        # B) Quarantined organ renders red border, badge, diagnostic summary & human Reset Quarantine button
        q_card = panel.cards["faulty_sensor"]
        assert q_card.badge_quarantined is not None
        assert "Quarantined" in q_card.badge_quarantined.text()
        assert q_card.badge_active is None
        assert q_card.is_active is False
        assert q_card.is_toggleable is False
        assert "#a12924" in q_card.styleSheet()
        assert q_card.toggle() is False
        assert q_card.lbl_quarantine_summary is not None
        summary_text = q_card.lbl_quarantine_summary.text()
        assert "sample_signals" in summary_text
        assert "ValueError" in summary_text
        assert "sensor exploded" in summary_text
        assert "0.2.0" in summary_text
        assert "engram/main.py:42" in summary_text
        assert q_card.btn_reset_quarantine is not None

        # Clicking Reset Quarantine clears quarantine in engram_state.json and refreshes UI to green Active
        q_card.btn_reset_quarantine.click()
        qapp.processEvents()
        restored_card = panel.cards["faulty_sensor"]
        assert restored_card.badge_quarantined is None
        assert restored_card.resolved.quarantined is False
        assert restored_card.is_toggleable is True
        assert restored_card.is_active is True
        assert restored_card.badge_active is not None
        assert restored_card.badge_active.text() == "✓ Active"
        assert "#2e7d32" in restored_card.styleSheet()

        # C) Fork-drift badge renders amber border alongside ✓ Active when forked_from_version < tier0_version
        drift_card = panel.cards["reflective_lens"]
        assert drift_card.badge_drift is not None
        assert "Upstream updated — review diff" in drift_card.badge_drift.text()
        assert drift_card.btn_review_diff is not None
        assert drift_card.is_active is True
        assert drift_card.badge_active is not None
        assert drift_card.badge_active.text() == "✓ Active"
        assert "#8a6220" in drift_card.styleSheet()
        # Verify offline diff computation finds the v0.1.0 -> v0.2.0 and v1 -> v2_fix changes
        diff_text = compute_fork_drift_diff(drift_card.resolved.path, upstream_dir)
        assert "0.2.0" in diff_text
        assert "v2_fix" in diff_text

        # D) Per-agent click-to-toggle disable does not affect sibling agent_b
        QTest.mouseClick(drift_card, Qt.LeftButton)
        qapp.processEvents()
        disabled_card = panel.cards["reflective_lens"]
        assert disabled_card.resolved.enabled is False
        assert disabled_card.is_active is False
        assert disabled_card.badge_active is not None
        assert disabled_card.badge_active.text() == "Inactive"
        assert "#333333" in disabled_card.styleSheet()
        assert "reflective_lens" in mgr.load_agent_state("agent_a")["disabled_engrams"]
        assert "reflective_lens" not in mgr.load_agent_state("agent_b")["disabled_engrams"]
        assert mgr.resolve_for_agent("agent_b")["reflective_lens"].enabled is True

        # Clicking again re-enables the card cleanly
        QTest.mouseClick(disabled_card, Qt.LeftButton)
        qapp.processEvents()
        reenabled_card = panel.cards["reflective_lens"]
        assert reenabled_card.is_active is True
        assert reenabled_card.resolved.enabled is True

        # Keyboard Space also toggles a toggleable card
        reenabled_card.setFocus()
        QTest.keyClick(reenabled_card, Qt.Key_Space)
        qapp.processEvents()
        assert panel.cards["reflective_lens"].is_active is False
        # Re-enable via toggle() helper
        assert panel.cards["reflective_lens"].toggle() is True
        qapp.processEvents()
        assert panel.cards["reflective_lens"].is_active is True
    finally:
        panel.close()
        qapp.processEvents()


# ---------------------------------------------------------------------------
# 3. Offline .oap Import, Export & Peer Commons Human-Confirmed Adoption
# ---------------------------------------------------------------------------
def test_offline_oap_import_export_and_commons_human_confirmation(qapp, isolated_env):
    builtin_dir = isolated_env["builtin_dir"]
    mgr = EngramManager(builtin_dir=builtin_dir, auto_reap=False)

    # Create a safe local .oap archive (default-on capabilities) and a blocked elevated .oap
    safe_src = _create_engram_dir(
        isolated_env["tmp_root"],
        "calm_reflection",
        version="0.1.0",
        trust_tier="local_user",
        required_capabilities=["memory_read", "deliberation"],
        display_name="Calm Reflection",
        rationale="# Calm Reflection\n\nAdds a quiet post-turn reflection heuristic.",
        validation_report={
            "status": "passed",
            "passed": 4,
            "failed": 0,
            "total": 4,
            "summary": "All offline contract tests passed.",
        },
        include_tests=True,
    )
    safe_oap = os.path.join(isolated_env["tmp_root"], "calm_reflection-0.1.0.oap")
    pack_oap_archive(safe_src, safe_oap)

    elevated_src = _create_engram_dir(
        isolated_env["tmp_root"],
        "net_probe",
        version="0.1.0",
        trust_tier="local_user",
        required_capabilities=["network"],
    )
    elevated_oap = os.path.join(isolated_env["tmp_root"], "net_probe-0.1.0.oap")
    pack_oap_archive(elevated_src, elevated_oap)

    panel = EngramManagerPanel(engram_manager=mgr)
    try:
        panel.set_agent_id("agent_a")
        panel.show()
        panel.resize(960, 720)
        qapp.processEvents()

        # 1. Verify OapImportDialog blocks elevated capability when agent policy lacks opt-in
        blocked_dlg = OapImportDialog(
            archive_path=elevated_oap,
            agent_id="agent_a",
            agent_name="Agent A",
            engram_manager=mgr,
        )
        assert blocked_dlg.btn_install.isEnabled() is False
        assert "network" in blocked_dlg.lbl_cap_check.text().lower()
        blocked_dlg.close()

        with pytest.raises(EngramCapabilityError):
            panel.import_oap_file(elevated_oap, tier=EngramTier.AGENT_PRIVATE)

        # 2. Import valid local .oap into Agent A Tier 2 via import dialog (accepted)
        with patch.object(OapImportDialog, "exec", return_value=QDialog.Accepted):
            imported = panel.open_import_oap_dialog(archive_path=safe_oap)
        assert imported is not None
        assert imported.engram_id == "calm_reflection"
        assert imported.tier == EngramTier.AGENT_PRIVATE
        assert "calm_reflection" in panel.cards
        assert panel.cards["calm_reflection"].btn_export_oap is not None
        assert panel.cards["calm_reflection"].btn_export_commons is not None

        # 3. Export Agent A's Tier 2 Engram to local .oap path and verify archive integrity
        local_export_path = os.path.join(isolated_env["tmp_root"], "exported_calm.oap")
        written_path = panel.export_engram_to_path("calm_reflection", local_export_path)
        assert written_path is not None and os.path.isfile(written_path)
        ver_res = verify_oap_archive(written_path)
        assert ver_res.valid is True
        assert ver_res.manifest["engram_id"] == "calm_reflection"

        # 4. Export Agent A's Tier 2 Engram to engram_commons/ with rationale & validation report
        commons_oap = panel.export_engram_to_commons(
            "calm_reflection",
            rationale="Verified offline rationale for peer review.",
            validation_report={"status": "passed", "passed": 5, "failed": 0, "total": 5},
        )
        assert commons_oap is not None and os.path.isfile(commons_oap)
        assert "Peer Commons (1)" in panel.btn_peer_commons.text()

        # Verify offline inspection metadata helper
        inspected = inspect_commons_archive(
            commons_oap,
            governance=mgr.governance,
            agent_id="agent_b",
            target_tier=EngramTier.AGENT_PRIVATE,
        )
        assert inspected["valid"] is True
        assert "Verified offline rationale" in inspected["rationale_text"]
        assert "Passed: 5" in inspected["validation_summary"]
        assert inspected["capability_diff"]["added"] == ["deliberation", "memory_read"]

        # 5. Switch to Agent B and review engram_commons/ in PeerCommonsReviewDialog
        panel.set_agent_id("agent_b")
        qapp.processEvents()
        assert "calm_reflection" not in panel.cards

        dlg = PeerCommonsReviewDialog(
            agent_id="agent_b",
            agent_name="Agent B",
            engram_manager=mgr,
        )
        try:
            assert dlg.bundle_list.count() == 1
            assert "Verified offline rationale" in dlg.txt_rationale.toPlainText()
            assert "Passed: 5" in dlg.txt_validation.toPlainText()
            assert "+ Added:" in dlg.lbl_cap_diff.text()
            assert "memory_read" in dlg.lbl_cap_diff.text()
            assert "deliberation" in dlg.lbl_cap_diff.text()
            assert dlg.btn_adopt.isEnabled() is True

            # Cancelling explicit human confirmation MUST perform ZERO install
            with patch.object(QMessageBox, "question", return_value=QMessageBox.No) as mock_q:
                dlg.btn_adopt.click()
                qapp.processEvents()
                assert mock_q.call_count == 1

            assert dlg.adopted_engram is None
            assert "calm_reflection" not in mgr.resolve_for_agent("agent_b", include_disabled=True)
            assert "calm_reflection" not in mgr.discover_tier(EngramTier.HOST_SHARED)

            # Accepting explicit human confirmation installs cleanly into Agent B Tier 2
            with patch.object(QMessageBox, "question", return_value=QMessageBox.Yes) as mock_q:
                dlg.btn_adopt.click()
                qapp.processEvents()
                assert mock_q.call_count == 1

            assert dlg.adopted_engram is not None
            assert dlg.adopted_engram.engram_id == "calm_reflection"
            assert dlg.adopted_engram.tier == EngramTier.AGENT_PRIVATE
            assert "calm_reflection" in mgr.resolve_for_agent("agent_b")
        finally:
            dlg.close()

        # 6. Also verify explicit human-confirmed adoption into Tier 1 (Host-Shared)
        dlg_t1 = PeerCommonsReviewDialog(
            agent_id="agent_b",
            agent_name="Agent B",
            engram_manager=mgr,
        )
        try:
            dlg_t1.rb_tier1.setChecked(True)
            qapp.processEvents()
            with patch.object(QMessageBox, "question", return_value=QMessageBox.Yes):
                dlg_t1.btn_adopt.click()
                qapp.processEvents()
            assert dlg_t1.adopted_engram is not None
            assert dlg_t1.adopted_engram.tier == EngramTier.HOST_SHARED
            assert "calm_reflection" in mgr.discover_tier(EngramTier.HOST_SHARED)
        finally:
            dlg_t1.close()

        panel.refresh()
        assert "calm_reflection" in panel.cards
    finally:
        panel.close()
        qapp.processEvents()


# ---------------------------------------------------------------------------
# 4. Engram Type Badges, Type Filter Tab Bar, Multi-Pillar & Type-First Sort
# ---------------------------------------------------------------------------
def test_type_classification_tab_bar_multi_pillar_and_type_first_sort(qapp, isolated_env):
    builtin_dir = isolated_env["builtin_dir"]

    # Seed one Engram for each of the 6 core pillar types (intentionally unsorted names)
    _create_engram_dir(
        builtin_dir,
        "z_preset_amy",
        pillar="agents",
        display_name="Amy Archetype",
        description="Warm conversational companion preset with balanced empathy.",
    )
    _create_engram_dir(
        builtin_dir,
        "m_media_gen",
        pillar="media_workers",
        display_name="Gemini Media",
        description="Local-first multimodal image synthesis adapter.",
    )
    _create_engram_dir(
        builtin_dir,
        "v_voice_whisper",
        pillar="voice_workers",
        display_name="Faster Whisper STT",
        description="Offline CPU speech-to-text transcription worker.",
    )
    _create_engram_dir(
        builtin_dir,
        "o_mind_organ",
        pillar="cognitive_organs",
        display_name="Digital Interoception",
        description="Deterministic somatic proprioception organ.",
    )
    _create_engram_dir(
        builtin_dir,
        "t_search_tool",
        pillar="tools",
        display_name="Web Search Tool",
        required_capabilities=["memory_read", "memory_write", "interoception", "deliberation", "pulse_emit"],
        description="A very long description " + ("detail " * 40),
    )
    _create_engram_dir(
        builtin_dir,
        "w_openrouter",
        pillar="cognitive_workers",
        display_name="OpenRouter Worker",
        description="Unified multi-provider cognitive engine.",
    )
    # Multi-pillar bundle declaring both `tools` and `cognitive_organs`
    _create_engram_dir(
        builtin_dir,
        "dual_bundle",
        pillars={
            "cognitive_organs": ["engram.main:SampleComponent"],
            "tools": ["engram.main:SampleComponent"],
        },
        display_name="Dual Tool Organ",
    )

    mgr = EngramManager(builtin_dir=builtin_dir, auto_reap=False)

    # Install a Tier 1 Host-Shared Engram (tool) to verify cyan-slate badge (no green Active collision)
    t1_src = _create_engram_dir(
        isolated_env["tmp_root"],
        "shared_host_tool",
        trust_tier="local_user",
        pillar="tools",
        display_name="Shared Host Tool",
    )
    t1_oap = os.path.join(isolated_env["tmp_root"], "shared_host_tool.oap")
    pack_oap_archive(t1_src, t1_oap)
    mgr.install_oap(
        t1_oap,
        tier=EngramTier.HOST_SHARED,
        agent_id="agent_a",
        actor="human",
        enable_for_agent=True,
    )

    # Install an Agent-A-only Tier 2 GUI Extension to verify dynamic GUI tab + agent-switch fallback
    t2_gui_src = _create_engram_dir(
        isolated_env["tmp_root"],
        "agent_a_gui_ext",
        trust_tier="agent_private",
        pillar="gui",
        display_name="Agent A GUI Widget",
    )
    t2_gui_oap = os.path.join(isolated_env["tmp_root"], "agent_a_gui_ext.oap")
    pack_oap_archive(t2_gui_src, t2_gui_oap)
    mgr.install_oap(
        t2_gui_oap,
        tier=EngramTier.AGENT_PRIVATE,
        agent_id="agent_a",
        actor="human",
        enable_for_agent=True,
    )

    panel = EngramManagerPanel(engram_manager=mgr)
    try:
        # combo_tier_filter MUST be removed; type_tab_bar MUST be present
        assert not hasattr(panel, "combo_tier_filter")
        assert hasattr(panel, "type_tab_bar")
        assert panel.type_tab_bar.objectName() == "engramTypeTabBar"

        panel.set_agent_id("agent_a")
        qapp.processEvents()

        # Pure helper verification
        assert format_engram_type_label("cognitive_workers") == "Cognitive Worker"
        assert format_engram_type_label("cognitive_workers", plural=True) == "Cognitive Workers"
        assert format_engram_type_label("tools") == "Tool"
        assert format_engram_type_label("cognitive_organs") == "Mind Organ"
        assert format_engram_type_label("voice_workers") == "Voice"
        assert format_engram_type_label("media_workers") == "Media Worker"
        assert format_engram_type_label("agents") == "Agent Preset"
        assert format_engram_type_label("gui") == "GUI Extension"
        assert format_engram_type_label("gui", plural=True) == "GUI"
        assert format_engram_type_label("unknown_type") == "Other"

        dual_resolved = mgr.resolve_for_agent("agent_a")["dual_bundle"]
        assert get_engram_type_keys(dual_resolved) == ["tools", "cognitive_organs"]
        assert get_primary_engram_type(dual_resolved) == "tools"

        # Card badge labels across all canonical types
        assert panel.cards["w_openrouter"].badge_type.text() == "Cognitive Worker"
        assert panel.cards["t_search_tool"].badge_type.text() == "Tool"
        assert panel.cards["o_mind_organ"].badge_type.text() == "Mind Organ"
        assert panel.cards["v_voice_whisper"].badge_type.text() == "Voice"
        assert panel.cards["m_media_gen"].badge_type.text() == "Media Worker"
        assert panel.cards["z_preset_amy"].badge_type.text() == "Agent Preset"
        assert panel.cards["agent_a_gui_ext"].badge_type.text() == "GUI Extension"
        assert panel.cards["dual_bundle"].badge_type.text() == "Tool +1"
        assert "Mind Organ" in panel.cards["dual_bundle"].badge_type.toolTip()

        # Tier 1 badge uses cyan-slate tint instead of green Active
        t1_card = panel.cards["shared_host_tool"]
        assert t1_card.badge_tier.text() == "T1 · Shared"
        assert "#2e7d32" not in t1_card.badge_tier.styleSheet()
        assert "#1d2e33" in t1_card.badge_tier.styleSheet()

        # Capability pills cap at 3 inline + '+N' overflow pill with full tooltip
        cap_texts = [p.text() for p in panel.cards["t_search_tool"].capability_pills]
        assert len(cap_texts) == 4
        assert cap_texts[-1] == "+2"
        assert "pulse_emit" in panel.cards["t_search_tool"].capability_pills[-1].toolTip()

        # Tab bar defaults to All Engrams (9), includes 6 core tabs + dynamic GUI (1), no Other
        tab_labels = [panel.type_tab_bar.tabText(i) for i in range(panel.type_tab_bar.count())]
        tab_data = [panel.type_tab_bar.tabData(i) for i in range(panel.type_tab_bar.count())]
        assert panel.type_tab_bar.currentIndex() == 0
        assert tab_data[0] is None
        assert tab_labels == [
            "All Engrams (9)",
            "Cognitive Workers (1)",
            "Tools (3)",
            "Mind Organs (2)",
            "Voice (1)",
            "Media Workers (1)",
            "Agent Presets (1)",
            "GUI (1)",
        ]

        # Type-first ordering under All Engrams
        expected_order = [
            "w_openrouter",      # Cognitive Worker (0)
            "dual_bundle",       # Tool (1) — "Dual Tool Organ"
            "shared_host_tool",  # Tool (1) — "Shared Host Tool"
            "t_search_tool",     # Tool (1) — "Web Search Tool"
            "o_mind_organ",      # Mind Organ (2)
            "v_voice_whisper",   # Voice (3)
            "m_media_gen",       # Media Worker (4)
            "z_preset_amy",      # Agent Preset (5)
            "agent_a_gui_ext",   # GUI Extension (6)
        ]
        assert panel.get_visible_engram_ids() == expected_order

        # Filter to Tools tab -> matches single-pillar, Tier 1, and multi-pillar Tool engrams
        tools_idx = tab_data.index("tools")
        panel.type_tab_bar.setCurrentIndex(tools_idx)
        qapp.processEvents()
        assert set(panel.get_visible_engram_ids()) == {"dual_bundle", "shared_host_tool", "t_search_tool"}

        # Filter to Mind Organs tab -> also matches multi-pillar dual_bundle
        organs_idx = tab_data.index("cognitive_organs")
        panel.type_tab_bar.setCurrentIndex(organs_idx)
        qapp.processEvents()
        assert set(panel.get_visible_engram_ids()) == {"dual_bundle", "o_mind_organ"}

        # Dynamic GUI tab is preserved on refresh(), and falls back to All Engrams when switching to agent_b
        gui_idx = tab_data.index("gui")
        panel.type_tab_bar.setCurrentIndex(gui_idx)
        qapp.processEvents()
        assert panel.get_visible_engram_ids() == ["agent_a_gui_ext"]

        panel.refresh()
        qapp.processEvents()
        assert panel.type_tab_bar.tabData(panel.type_tab_bar.currentIndex()) == "gui"

        panel.set_agent_id("agent_b")
        qapp.processEvents()
        # agent_b has no GUI engrams -> GUI tab disappears -> falls back cleanly to All Engrams
        assert panel.type_tab_bar.currentIndex() == 0
        assert panel.type_tab_bar.tabData(0) is None
        assert "gui" not in [panel.type_tab_bar.tabData(i) for i in range(panel.type_tab_bar.count())]
        # Tier 1 host-shared tool appears Inactive for agent_b until explicitly opted in
        assert panel.cards["shared_host_tool"].is_active is False
        assert panel.cards["shared_host_tool"].badge_active.text() == "Inactive"

        # Search filtering matches type label and distinguishes active vs inactive cleanly
        panel.set_agent_id("agent_a")
        qapp.processEvents()
        panel.toggle_engram("z_preset_amy", False)
        qapp.processEvents()

        panel.txt_search.setText("mind organ")
        qapp.processEvents()
        assert set(panel.get_visible_engram_ids()) == {"dual_bundle", "o_mind_organ"}

        panel.txt_search.setText("inactive")
        qapp.processEvents()
        assert panel.get_visible_engram_ids() == ["z_preset_amy"]

        panel.txt_search.setText("active")
        qapp.processEvents()
        assert "z_preset_amy" not in panel.get_visible_engram_ids()
        assert "w_openrouter" in panel.get_visible_engram_ids()
    finally:
        panel.close()
        qapp.processEvents()


# ---------------------------------------------------------------------------
# 5. Responsive Multi-Column Credit-Card Reflow & Geometry Bounds
# ---------------------------------------------------------------------------
def test_responsive_multi_column_grid_reflow_and_card_geometry(qapp, isolated_env):
    builtin_dir = isolated_env["builtin_dir"]
    for i in range(6):
        _create_engram_dir(
            builtin_dir,
            f"tool_{i}",
            pillar="tools",
            display_name=f"Sample Tool {i}",
            description=f"Compact test tool number {i}.",
        )

    mgr = EngramManager(builtin_dir=builtin_dir, auto_reap=False)
    panel = EngramManagerPanel(engram_manager=mgr)
    try:
        panel.set_agent_id("agent_a")
        panel.show()

        # Narrow viewport -> 1 column
        panel.resize(400, 620)
        qapp.processEvents()
        narrow_cols = panel.current_column_count
        assert narrow_cols == 1

        # Medium viewport -> 2+ columns
        panel.resize(740, 620)
        qapp.processEvents()
        medium_cols = panel.current_column_count
        assert medium_cols >= 2

        # Wide / maximized viewport -> 4+ columns, strictly greater than narrow & medium
        panel.resize(1380, 860)
        qapp.processEvents()
        wide_cols = panel.current_column_count
        assert wide_cols >= 4
        assert wide_cols > medium_cols > narrow_cols

        # Every card maintains credit-card width cap and minimum landscape height
        for card in panel.cards.values():
            assert MIN_CARD_WIDTH <= card.width() <= MAX_CARD_WIDTH
            assert card.maximumWidth() <= MAX_CARD_WIDTH
            assert card.minimumHeight() >= MIN_CARD_HEIGHT

        # Sparse filter (1 matching card in wide window) must NEVER stretch beyond MAX_CARD_WIDTH
        panel.txt_search.setText("tool_0")
        qapp.processEvents()
        assert len(panel.cards) == 1
        solo_card = panel.cards["tool_0"]
        assert MIN_CARD_WIDTH <= solo_card.width() <= MAX_CARD_WIDTH
    finally:
        panel.close()
        qapp.processEvents()
