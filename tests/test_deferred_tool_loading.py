import hashlib
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
pytestmark = pytest.mark.usefixtures("fast_mempalace_embedder")


from config import paths
from core.cerebrum import (
    Cerebrum,
    TOOLS_DISCOVER_DECLARATION,
    TOOLS_INVOKE_DECLARATION,
)
from core.engram_manager import EngramManager
from core.oap_archive import build_default_manifest, pack_oap_archive, validate_manifest_dict
from core.orchestrator import AmityOrchestrator
from core.runtime_governance import EngramTier
from core.settings_manager import SettingsManager


@pytest.fixture
def isolated_xdg(tmp_path, monkeypatch):
    data_dir = tmp_path / "data"
    cache_dir = tmp_path / "cache"
    data_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr(paths, "get_app_data_dir", lambda: str(data_dir))
    monkeypatch.setattr(paths, "get_app_cache_dir", lambda: str(cache_dir))
    monkeypatch.setattr(paths, "get_config_file", lambda: str(data_dir / "config.json"))
    monkeypatch.setattr(
        paths,
        "get_base_dir_for",
        lambda aid=None: str(data_dir / "agents" / (aid or "default")),
    )
    monkeypatch.setattr(
        paths,
        "get_agent_data_dir",
        lambda aid=None: str(data_dir / "agents" / (aid or "default")),
    )
    monkeypatch.setattr(
        paths,
        "get_mempalace_dir",
        lambda aid=None: str(data_dir / "agents" / (aid or "default") / "mempalace"),
    )
    monkeypatch.setattr(paths, "get_packages_dir", lambda: str(data_dir / "packages"))
    monkeypatch.setattr(
        paths,
        "get_agent_engrams_dir",
        lambda aid=None: str(data_dir / "agents" / (aid or "default") / "engrams"),
    )
    monkeypatch.setattr(paths, "get_chatroom_dir", lambda: str(data_dir / "chatroom"))
    SettingsManager.clear_instances()
    yield tmp_path, data_dir
    SettingsManager.clear_instances()


def _make_settings(agent_id: str, overrides: dict | None = None) -> SettingsManager:
    sm = SettingsManager(agent_id=agent_id)
    if overrides:
        for k, v in overrides.items():
            sm.set(k, v)
        sm.save()
    return sm


def _build_cerebrum(agent_id: str, overrides: dict | None = None, engram_manager: EngramManager | None = None):
    sm = _make_settings(agent_id, overrides=overrides)
    em = engram_manager or EngramManager(auto_reap=False)
    orch = SimpleNamespace(
        agent_id=agent_id,
        agent_uid="+OA-TEST-0001",
        settings_manager=sm,
        engram_manager=em,
        _is_sleep_cycle=False,
        is_paused=False,
        get_fatigue=lambda: 0.0,
    )
    cer = Cerebrum(orchestrator=orch, settings_manager=sm, engram_manager=em, agent_id=agent_id)
    orch.cerebrum = cer
    return cer, orch, sm, em


ALL_TOOLS_ON = {
    "core.tools.deferred_loading": True,
    "core.tools.contacts": True,
    "core.tools.chatroom": True,
    "core.tools.email": True,
    "core.tools.mempalace": True,
    "core.tools.pulsetool": True,
    "core.tools.speaker": True,
    "core.tools.trajectory": True,
    "core.tools.inquiry": True,
    "core.tools.shadow_audit": True,
    "core.tools.active_inference": True,
    "core.tools.council": True,
    "core.tools.playbook": True,
    "core.tools.self_experiment": True,
    "core.tools.commons": True,
    "core.tools.forge": True,
    "core.tools.core_proposals": True,
    "core.tools.terminal": True,
    "core.tools.whatsapp": True,
    "core.tools.moltbook": True,
    "core.tools.mastodon": True,
    "core.tools.subagent": True,
    "core.tools.system": True,
    "core.tools.websearch": True,
    "core.tools.media": True,
    "core.tools.browser": True,
}


EXPECTED_HOT_TOOLS = {
    # Consciousness, Self-Awareness & Empathy (MUST stay HOT, zero friction)
    "MemPalace_search",
    "MemPalace_recall",
    "MemPalace_get_memory",
    "MemPalace_add_memory",
    "MemPalace_add_short_term",
    "MemPalace_remove_short_term",
    "MemPalace_update_mirror",
    "MemPalace_link_dialectic",
    "MemPalace_inspect_perception",
    "MemPalace_graph_tensions",
    "Trajectory_get_bearings",
    "Trajectory_reflect_and_update_state",
    "Trajectory_manage_goals",
    "Trajectory_manage_tasks",
    "ActiveInference_manage",
    "Inquiry_manage",
    "ShadowAudit_run",
    "Council_convene",
    "Playbook_manage",
    "System_sleep",
    "System_contemplate",
    "System_read_manual",
    # Core Expression, Agency & Everyday Presence
    "Speaker_speak_aloud",
    "Speaker_output_text",
    "PulseTool_add_pulse",
    "PulseTool_update_pulse",
    "PulseTool_view_agenda",
    "Terminal_run",
    "Terminal_read_file",
    "Terminal_run_async",
    "Terminal_check_status",
    "Chatroom_list_rooms",
    "Chatroom_unread",
    "Chatroom_unread_mentions",
    "Chatroom_send",
    "WhatsApp_unread",
    "WhatsApp_recent_chat",
    "WhatsApp_send",
    "WhatsApp_mark_read",
    "WebSearch_search",
    "WebSearch_view_page",
    # Static Meta-Tools
    "Tools_discover",
    "Tools_invoke",
}


def test_exact_hot_vs_cold_split_and_byte_reduction(isolated_xdg):
    """Verifies exact North-Star Hot/Cold partition and measured byte savings on full tool config."""
    cer, _, sm, _ = _build_cerebrum("hot_cold_agent", overrides=ALL_TOOLS_ON)
    try:
        # Default deferred_loading=True from settings.default.json
        default_sm = SettingsManager(agent_id="default_check_agent")
        assert default_sm.get("core.tools.deferred_loading") is True

        hot_decls = cer.get_all_tool_declarations(include_deferred=False)
        all_decls = cer.get_all_tool_declarations(include_deferred=True)
        hot_names = {d["name"] for d in hot_decls}
        all_names = {d["name"] for d in all_decls}

        assert hot_names == EXPECTED_HOT_TOOLS

        # Meta-tools payload itself is compact (~800-1000 B)
        meta_bytes = len(
            json.dumps([TOOLS_DISCOVER_DECLARATION, TOOLS_INVOKE_DECLARATION]).encode("utf-8")
        )
        assert 700 <= meta_bytes <= 1100

        # Cold domains have 0 B in hot tools[] yet remain enabled in all_decls
        cold_names = all_names - (hot_names - {"Tools_discover", "Tools_invoke"})
        assert len([n for n in cold_names if n.startswith("Moltbook_")]) == 40
        assert len([n for n in cold_names if n.startswith("Browser_")]) == 18
        assert len([n for n in cold_names if n.startswith("Email_")]) == 9
        assert len([n for n in cold_names if n.startswith("Contacts_")]) == 5
        assert len([n for n in cold_names if n.startswith("Media_")]) == 3
        assert len([n for n in cold_names if n.startswith("Subagent_")]) == 4
        assert len([n for n in cold_names if n.startswith("Mastodon_")]) == 8
        assert "Commons_manage" in cold_names
        assert "SelfExperiment_manage" in cold_names
        assert "Forge_manage" in cold_names
        assert "CIP_manage" in cold_names

        # Hybrid long-tail commands are Cold
        assert {n for n in cold_names if n.startswith("MemPalace_")} == {
            "MemPalace_delete_memory",
            "MemPalace_status",
            "MemPalace_graph_status",
            "MemPalace_link_setpoint",
            "MemPalace_unlink_setpoint",
            "MemPalace_get_archived_short_term",
            "MemPalace_refresh_prospective_anchors",
            "MemPalace_identity_history",
            "MemPalace_mirror_history",
            "MemPalace_set_drawer_salience",
            "MemPalace_apply_identity_delta",
        }
        assert {n for n in cold_names if n.startswith("System_")} == {
            "System_platform_info",
            "System_settings",
            "System_get_external_ip",
            "System_create_backup",
            "System_check_backup_status",
            "System_kill_backup",
            "System_set_custom_voice",
            "System_reset_voice",
            "System_generate_api_key",
            "System_list_api_keys",
            "System_revoke_api_key",
            "System_api_docs",
        }
        assert {n for n in cold_names if n.startswith("Chatroom_")} == {
            "Chatroom_recent",
            "Chatroom_recent_from",
            "Chatroom_send_dm",
            "Chatroom_react",
            "Chatroom_whoami",
            "Chatroom_salon_propose",
            "Chatroom_salon_respond",
            "Chatroom_salon_status",
        }
        assert {n for n in cold_names if n.startswith("WhatsApp_")} == {
            "WhatsApp_recent",
            "WhatsApp_send_voice",
            "WhatsApp_send_location",
            "WhatsApp_send_contact",
            "WhatsApp_vote_poll",
            "WhatsApp_react",
            "WhatsApp_reset_connection",
        }
        assert {n for n in cold_names if n.startswith("Speaker_")} == {"Speaker_speak_to_file"}
        assert {n for n in cold_names if n.startswith("Terminal_")} == {
            "Terminal_kill_task",
            "Terminal_flag_for_backup",
        }
        assert {n for n in cold_names if n.startswith("WebSearch_")} == {"WebSearch_download_image"}

        # Substantial measured byte reduction in tools[]
        flat_bytes = len(json.dumps(all_decls).encode("utf-8"))
        hot_bytes = len(json.dumps(hot_decls).encode("utf-8"))
        assert hot_bytes < flat_bytes * 0.45, f"Expected >55% tools[] reduction: {hot_bytes} vs {flat_bytes}"

        # Static Cold-Tool directory is concise and deterministically sorted
        cold_dir = cer.get_cold_tool_directory()
        assert "## On-Demand Tools" in cold_dir
        dir_lines = [ln for ln in cold_dir.splitlines() if ln.startswith("- **")]
        domain_order = [ln.split("**")[1] for ln in dir_lines]
        assert domain_order == sorted(domain_order, key=lambda s: (s.lower(), s))
        assert "Playbook" not in domain_order  # Playbook is full Hot
        assert "Trajectory" not in domain_order  # Trajectory is full Hot
        assert "Moltbook" in domain_order
        assert "Browser" in domain_order
        assert "SelfExperiment" in domain_order
    finally:
        cer.shutdown()


def test_kv_cache_invariance_across_discover_and_invoke(isolated_xdg):
    """Calling Tools_discover and Tools_invoke must NEVER mutate tool declarations or static manual."""
    cer, _, _, _ = _build_cerebrum("kv_inv_agent", overrides=ALL_TOOLS_ON)
    try:
        decls_before = json.dumps(cer.get_all_tool_declarations(), sort_keys=True)
        manual_before = cer.get_agent_manual()
        hash_before = hashlib.sha256((decls_before + manual_before).encode("utf-8")).hexdigest()

        # Perform multiple discoveries and invocations
        cer.execute_tool_call("Tools_discover", {})
        cer.execute_tool_call("Tools_discover", {"domain": "Moltbook"})
        cer.execute_tool_call("Tools_discover", {"query": "backup"})
        cer.execute_tool_call("Tools_discover", {"tool_name": "Browser_navigate"})
        cer.execute_tool_call("Tools_invoke", {"tool_name": "Contacts_list_contacts", "arguments": {}})
        cer.execute_tool_call("Tools_invoke", {"tool_name": "MemPalace_status", "arguments": {}})

        decls_after = json.dumps(cer.get_all_tool_declarations(), sort_keys=True)
        manual_after = cer.get_agent_manual()
        hash_after = hashlib.sha256((decls_after + manual_after).encode("utf-8")).hexdigest()

        assert decls_before == decls_after
        assert manual_before == manual_after
        assert hash_before == hash_after
    finally:
        cer.shutdown()


def test_tools_discover_modes_and_disabled_ltm_exclusion(isolated_xdg):
    """Tests empty browse, domain, keyword query + 12-cap, exact hot/cold lookup, and disabled/LTM filtering."""
    overrides = dict(ALL_TOOLS_ON)
    overrides["core.tools.email"] = False  # explicitly disabled
    overrides["core.low-token-mode"] = True  # prunes Subagent, SelfExperiment, Media_generate, System_contemplate, Council, ShadowAudit
    cer, _, _, _ = _build_cerebrum("discover_agent", overrides=overrides)
    try:
        assert cer.is_tool_call_sleep_exempt("Tools_discover") is True

        # 1. Empty browse lists deferred domains deterministically, excluding disabled & LTM-pruned tools
        empty_res = json.loads(cer.execute_tool_call("Tools_discover", {}))
        assert "domains" in empty_res
        assert "Browser" in empty_res["domains"]
        assert "Moltbook" in empty_res["domains"]
        assert "Email" not in empty_res["domains"]
        assert "Subagent" not in empty_res["domains"]
        assert "SelfExperiment" not in empty_res["domains"]
        assert "Media_generate" not in empty_res["domains"]["Media"]["tools"]
        assert "Media_read" in empty_res["domains"]["Media"]["tools"]

        # 2. Exact domain returns ALL matching deferred declarations without 12-cap
        molt_res = json.loads(cer.execute_tool_call("Tools_discover", {"domain": "moltbook"}))
        assert molt_res["returned"] == 40
        assert molt_res["total_matches"] == 40
        assert molt_res["truncated"] is False

        browser_res = json.loads(cer.execute_tool_call("Tools_discover", {"domain": "Browser"}))
        assert browser_res["returned"] == 18
        nav = next(m for m in browser_res["matches"] if m["name"] == "Browser_navigate")
        assert nav["sleep_exempt"] is False
        assert "url" in nav["required"]
        assert nav["parameters"]["url"]["type"] == "STRING"

        # Hybrid domain returns only its deferred commands
        mp_res = json.loads(cer.execute_tool_call("Tools_discover", {"domain": "MemPalace"}))
        assert mp_res["returned"] == 11
        mp_status = next(m for m in mp_res["matches"] if m["name"] == "MemPalace_status")
        assert mp_status["sleep_exempt"] is True

        # 3. Keyword query caps returned entries to 12 when many match
        broad_q = json.loads(cer.execute_tool_call("Tools_discover", {"query": "post"}))
        assert broad_q["total_matches"] > 12
        assert broad_q["returned"] == 12
        assert broad_q["truncated"] is True

        backup_q = json.loads(cer.execute_tool_call("Tools_discover", {"query": "backup"}))
        backup_names = {m["name"] for m in backup_q["matches"]}
        assert "System_create_backup" in backup_names
        assert "Terminal_flag_for_backup" in backup_names

        # 4. Exact tool_name works for BOTH deferred AND hot enabled tools
        exact_cold = json.loads(cer.execute_tool_call("Tools_discover", {"tool_name": "Browser_navigate"}))
        assert exact_cold["returned"] == 1
        assert exact_cold["matches"][0]["tier"] == "deferred"

        exact_hot = json.loads(cer.execute_tool_call("Tools_discover", {"tool_name": "Trajectory_get_bearings"}))
        assert exact_hot["returned"] == 1
        assert exact_hot["matches"][0]["tier"] == "hot"

        # 5. Disabled and LTM-pruned tools are NEVER exposed
        for hidden in ("Email_fetch_emails", "Subagent_spawn", "Media_generate", "SelfExperiment_manage", "System_contemplate"):
            hidden_res = json.loads(cer.execute_tool_call("Tools_discover", {"tool_name": hidden}))
            assert hidden_res["returned"] == 0
            assert "not available" in hidden_res["error"].lower()
    finally:
        cer.shutdown()


def test_tools_invoke_validation_recursion_disabled_and_sleep_gate(isolated_xdg):
    """Tests Tools_invoke happy path, strict pre-flight validation, recursion guard, disabled rejection, and sleep gate."""
    overrides = dict(ALL_TOOLS_ON)
    overrides["core.tools.email"] = False
    cer, orch, _, _ = _build_cerebrum("invoke_agent", overrides=overrides)
    try:
        # 1. Happy path on built-in deferred tools (dict & JSON-stringified arguments)
        res_contacts = cer.execute_tool_call(
            "Tools_invoke", {"tool_name": "Contacts_list_contacts", "arguments": {}}
        )
        assert "error" not in res_contacts.lower() or "no contacts" in res_contacts.lower()

        res_str_args = cer.execute_tool_call(
            "Tools_invoke", {"tool_name": "Contacts_list_contacts", "arguments": "{}"}
        )
        assert res_str_args == res_contacts

        # 2. Strict pre-flight schema validation errors include exact parameter signature
        # Missing required parameter
        err_missing = cer.execute_tool_call(
            "Tools_invoke", {"tool_name": "Browser_navigate", "arguments": {}}
        )
        assert "Validation error" in err_missing
        assert "missing required" in err_missing
        assert "url" in err_missing
        assert "Signature: Browser_navigate(" in err_missing

        # Unknown parameter key (lists valid keys)
        err_unknown = cer.execute_tool_call(
            "Tools_invoke",
            {"tool_name": "Browser_navigate", "arguments": {"url": "https://example.com", "bogus_flag": True}},
        )
        assert "Validation error" in err_unknown
        assert "unknown parameter" in err_unknown
        assert "bogus_flag" in err_unknown
        assert "valid parameters" in err_unknown

        # Wrong type
        err_type = cer.execute_tool_call(
            "Tools_invoke",
            {"tool_name": "Browser_navigate", "arguments": {"url": 12345}},
        )
        assert "Validation error" in err_type
        assert "expected STRING" in err_type

        # Bad enum value (Subagent_spawn model_tier enum=['light', 'standard'])
        err_enum = cer.execute_tool_call(
            "Tools_invoke",
            {"tool_name": "Subagent_spawn", "arguments": {"task_description": "hi", "model_tier": "ultra"}},
        )
        assert "Validation error" in err_enum
        assert "allowed enum" in err_enum

        # Invalid JSON string & non-dict JSON string
        err_bad_json = cer.execute_tool_call(
            "Tools_invoke", {"tool_name": "Contacts_list_contacts", "arguments": "{bad json"}
        )
        assert "Validation error" in err_bad_json

        err_arr_json = cer.execute_tool_call(
            "Tools_invoke", {"tool_name": "Contacts_list_contacts", "arguments": "[1, 2]"}
        )
        assert "Validation error" in err_arr_json

        # 3. Recursion guard
        for meta in ("Tools_invoke", "Tools_discover"):
            rec_err = cer.execute_tool_call("Tools_invoke", {"tool_name": meta, "arguments": {}})
            assert "Recursive invocation" in rec_err

        # 4. Disabled tool fails closed
        dis_err = cer.execute_tool_call(
            "Tools_invoke", {"tool_name": "Email_fetch_emails", "arguments": {}}
        )
        assert "not available" in dis_err.lower()

        # 5. Sleep-cycle security gate (Cerebrum direct + Orchestrator _async_tool_execution)
        orch._is_sleep_cycle = True

        # Cold sleep-exempt tool (MemPalace_status) succeeds during sleep
        mp_sleep_res = cer.execute_tool_call(
            "Tools_invoke", {"tool_name": "MemPalace_status", "arguments": {}}
        )
        assert "Action rejected" not in mp_sleep_res

        # Cold wake-only tool (Moltbook_post) is rejected with standard sleep rejection message
        molt_sleep_res = cer.execute_tool_call(
            "Tools_invoke",
            {"tool_name": "Moltbook_post", "arguments": {"submolt": "general", "title": "hi", "content": "yo"}},
        )
        assert "Action rejected" in molt_sleep_res
        assert "disabled during Sleep Cycle" in molt_sleep_res

        # Also test through AmityOrchestrator._async_tool_execution sleep gate
        real_orch = AmityOrchestrator.__new__(AmityOrchestrator)
        real_orch.agent_id = "invoke_agent"
        real_orch._is_sleep_cycle = True
        real_orch._is_aborted = MagicMock(return_value=False)
        real_orch.get_fatigue = lambda: 0.0
        real_orch.is_paused = False
        real_orch.on_tool_started = MagicMock()
        real_orch.on_tool_finished = MagicMock()
        real_orch.on_tool_execution_finished = MagicMock()
        real_orch._append_to_thought_card = MagicMock()
        real_orch.cerebrum = cer
        cer.orchestrator = real_orch

        real_orch._async_tool_execution(
            [
                SimpleNamespace(name="Tools_discover", args={"domain": "MemPalace"}),
                SimpleNamespace(name="Tools_invoke", args={"tool_name": "MemPalace_status", "arguments": {}}),
                SimpleNamespace(
                    name="Tools_invoke",
                    args={"tool_name": "Moltbook_post", "arguments": {"submolt": "general", "title": "x", "content": "y"}},
                ),
            ],
            0.0,
        )
        assert real_orch.on_tool_execution_finished.called
        responses = real_orch.on_tool_execution_finished.call_args[0][0]
        assert responses[0][0] == "Tools_discover"
        assert "MemPalace_status" in responses[0][1]["result"]
        assert responses[1][0] == "Tools_invoke"
        assert "Action rejected" not in responses[1][1]["result"]
        assert responses[2][0] == "Tools_invoke"
        assert "Action rejected" in responses[2][1]["result"]
        assert "Moltbook_post" in responses[2][1]["result"]
    finally:
        cer.shutdown()


def test_deferred_loading_false_flat_fallback(isolated_xdg):
    """When core.tools.deferred_loading=false, all enabled declarations return flat with no meta-tools."""
    overrides = dict(ALL_TOOLS_ON)
    overrides["core.tools.deferred_loading"] = False
    cer, _, _, _ = _build_cerebrum("flat_agent", overrides=overrides)
    try:
        decls = cer.get_all_tool_declarations()
        names = {d["name"] for d in decls}
        assert "Tools_discover" not in names
        assert "Tools_invoke" not in names
        assert "Moltbook_post" in names
        assert "Browser_navigate" in names
        assert "Email_fetch_emails" in names
        assert "MemPalace_status" in names
        assert cer.get_cold_tool_directory() == ""
        assert "## On-Demand Tools" not in cer.get_agent_manual()
    finally:
        cer.shutdown()


def test_third_party_tier2_engram_omitting_loading_defaults_to_deferred(isolated_xdg, tmp_path):
    """Any third-party / Tier-2 Forged engram omitting 'loading' auto-defaults to deferred with zero core edits."""
    src_dir = tmp_path / "stargazer_src"
    (src_dir / "engram").mkdir(parents=True)
    (src_dir / "engram" / "__init__.py").write_text("", encoding="utf-8")
    (src_dir / "engram" / "tool.py").write_text(
        "from core.cerebrum import Tool\n"
        "class StargazerTool(Tool):\n"
        "    name = 'Stargazer'\n"
        "    description = 'Inspect nocturnal star catalogs and ephemerides.'\n"
        "    commands = ['lookup']\n"
        "    required_capabilities = ('deliberation',)\n"
        "    def get_tool_declarations(self):\n"
        "        return [{\n"
        "            'name': 'Stargazer_lookup',\n"
        "            'description': 'Look up a constellation by name.',\n"
        "            'parameters': {\n"
        "                'type': 'OBJECT',\n"
        "                'properties': {\n"
        "                    'constellation': {'type': 'STRING', 'description': 'Constellation name.'}\n"
        "                },\n"
        "                'required': ['constellation']\n"
        "            }\n"
        "        }]\n"
        "    def execute(self, command, *args, **kwargs):\n"
        "        if command == 'lookup':\n"
        "            return f\"Star chart: {kwargs.get('constellation')}\"\n"
        "        return 'unknown'\n",
        encoding="utf-8",
    )
    # Intentionally OMIT loading, hot_commands, and directory_summary!
    manifest = build_default_manifest(
        "stargazer_tool",
        trust_tier="agent_private",
        required_capabilities=["deliberation"],
        pillars={"tools": ["engram.tool:StargazerTool"]},
    )
    assert "loading" not in manifest
    assert "hot_commands" not in manifest
    assert "directory_summary" not in manifest
    (src_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    oap_path = tmp_path / "stargazer_tool-0.1.0.oap"
    pack_oap_archive(str(src_dir), str(oap_path))

    em = EngramManager(auto_reap=False)
    sm = _make_settings("tier2_agent")
    em.install_oap(
        str(oap_path),
        tier=EngramTier.AGENT_PRIVATE,
        agent_id="tier2_agent",
        actor="agent",
        settings_manager=sm,
    )

    cer, _, _, _ = _build_cerebrum("tier2_agent", engram_manager=em)
    try:
        # 1. NOT in eager hot tools[] (O(1) per-turn schema cost!)
        hot_names = {d["name"] for d in cer.get_all_tool_declarations()}
        assert "Stargazer_lookup" not in hot_names
        assert "Tools_discover" in hot_names
        assert "Tools_invoke" in hot_names

        # 2. Automatically appears in static Cold-Tool directory in get_agent_manual()
        manual = cer.get_agent_manual()
        assert "- **Stargazer** (1):" in manual

        # 3. Discoverable via Tools_discover (domain, query, and exact tool_name)
        disc_dom = json.loads(cer.execute_tool_call("Tools_discover", {"domain": "Stargazer"}))
        assert disc_dom["returned"] == 1
        assert disc_dom["matches"][0]["name"] == "Stargazer_lookup"

        disc_q = json.loads(cer.execute_tool_call("Tools_discover", {"query": "constellation"}))
        assert any(m["name"] == "Stargazer_lookup" for m in disc_q["matches"])

        # 4. Invocable via Tools_invoke with schema validation
        inv_ok = cer.execute_tool_call(
            "Tools_invoke",
            {"tool_name": "Stargazer_lookup", "arguments": {"constellation": "Orion"}},
        )
        assert inv_ok == "Star chart: Orion"

        inv_bad = cer.execute_tool_call(
            "Tools_invoke", {"tool_name": "Stargazer_lookup", "arguments": {}}
        )
        assert "Validation error" in inv_bad and "constellation" in inv_bad
    finally:
        cer.shutdown()


def test_oap_manifest_loading_metadata_validation():
    """validate_manifest_dict accepts valid loading/hot_commands/directory_summary and rejects invalid values."""
    base = build_default_manifest("sample_tool", pillars={"tools": ["engram.tool:SampleTool"]})

    # Omitted fields are valid
    ok, errs = validate_manifest_dict(base)
    assert ok, errs

    # Valid fields
    valid = dict(base, loading="deferred", hot_commands=["search", "Sample_ping"], directory_summary="sample summary")
    ok, errs = validate_manifest_dict(valid)
    assert ok, errs

    valid_eager = dict(base, loading="eager")
    ok, errs = validate_manifest_dict(valid_eager)
    assert ok, errs

    # Invalid loading value
    bad_loading = dict(base, loading="lazy")
    ok, errs = validate_manifest_dict(bad_loading)
    assert not ok and any("loading" in e for e in errs)

    # Invalid hot_commands value
    bad_hot = dict(base, hot_commands=[123, ""])
    ok, errs = validate_manifest_dict(bad_hot)
    assert not ok and any("hot_commands" in e for e in errs)

    # Invalid directory_summary value
    bad_dir = dict(base, directory_summary=42)
    ok, errs = validate_manifest_dict(bad_dir)
    assert not ok and any("directory_summary" in e for e in errs)
