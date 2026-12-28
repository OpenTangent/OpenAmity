#!/usr/bin/env python3
"""Open Amity Smart Test Runner.

Executes targeted, tiered, and parallelized pytest runs driven by shared
auto-marker / domain classification rules (`tests/_suite_domains.py`) so zero
test files can drift or become orphaned.

Usage:
    python3 scripts/run_tests.py --changed             # (Default) Tests mapped to git diff
    python3 scripts/run_tests.py --fast                # Headless unit + Tier A contracts (no GUI/slow/integration)
    python3 scripts/run_tests.py --quick               # Unit + GUI + Tier A contracts (no slow/integration)
    python3 scripts/run_tests.py --domain core         # Domain run (core | tools | workers | gui | integration | evals)
    python3 scripts/run_tests.py --all                 # Complete test suite (incl. Camoucat & nested-pytest)
    python3 scripts/run_tests.py --all -n 4 --cov      # Full suite with parallel workers & line coverage
    python3 scripts/run_tests.py tests/test_file_utils.py  # Specific test file(s)
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys
from typing import Dict, List, Optional, Sequence, Set

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
REPO_ROOT_PATH = Path(REPO_ROOT)

_TESTS_DIR = os.path.join(REPO_ROOT, "tests")
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

from _suite_domains import (  # noqa: E402
    ALL_DOMAINS,
    classify_file_domains,
    discover_all_test_files,
    inspect_test_file,
)

DEFAULT_PARALLEL_WORKERS = 4
PARALLEL_MIN_FILES = 4
COVERAGE_FAIL_UNDER = 82

# Explicit mapping from source files to corresponding test files
FILE_TO_TEST_MAP: Dict[str, List[str]] = {
    # Core
    "src/core/active_inference.py": [
        "tests/test_step10_empathic_active_inference.py",
        "tests/evals/contracts/test_anti_goodhart_7dim_contracts.py",
        "tests/test_core_orchestration_and_governance_edges.py",
    ],
    "src/core/address_book.py": [
        "tests/test_contacts_and_address_book.py",
        "tests/test_whatsapp_daemon.py",
    ],
    "src/core/agent_manager.py": [
        "tests/test_agent_refresh.py",
        "tests/test_main_window_menu.py",
        "tests/test_orchestrator_real_init_integration.py",
        "tests/test_core_resilience_and_boundaries.py",
    ],
    "src/core/api_key_manager.py": ["tests/test_api_key_manager.py", "tests/test_pulse_hook_server.py"],
    "src/core/audio_input.py": [
        "tests/test_voice_engrams_and_audio_input.py",
        "tests/test_step03_voice_media_presets_and_oaa_v4.py",
    ],
    "src/core/audio_output.py": [
        "tests/test_tts_decoupling.py",
        "tests/test_voice_settings_gui.py",
        "tests/test_speaker_speak_to_file.py",
        "tests/test_speech_card_playback.py",
        "tests/test_step03_voice_media_presets_and_oaa_v4.py",
        "tests/test_audio_output_and_logger_core.py",
        "tests/test_core_memory_audio_and_whatsapp_edges.py",
        "tests/test_core_browser_stt_fts_fileops_and_email_edges.py",
        "tests/test_core_query_prep_chrome_tts_and_facade_edges.py",
    ],
    "src/core/backup_manager.py": [
        "tests/test_backup_manager.py",
        "tests/test_async_backup.py",
        "tests/test_empathy_expansion.py",
        "tests/test_step03_voice_media_presets_and_oaa_v4.py",
        "tests/test_step15_engram_forge.py",
        "tests/test_core_forge_backup_experiment_and_email_edges.py",
    ],
    "src/core/base_cognitive_worker.py": [
        "tests/test_media_culling.py",
        "tests/test_step02_modular_workers_and_cerebrum.py",
        "tests/test_v041_m0_caching_and_telemetry.py",
        "tests/test_workers_ephemeral_and_subagent_worker.py",
    ],
    "src/core/base_media_worker.py": [
        "tests/test_step03_voice_media_presets_and_oaa_v4.py",
        "tests/test_media_tool.py",
    ],
    "src/core/base_voice_worker.py": [
        "tests/test_step03_voice_media_presets_and_oaa_v4.py",
        "tests/test_tts_decoupling.py",
        "tests/test_voice_engrams_and_audio_input.py",
    ],
    "src/core/browser_manager.py": [
        "tests/test_browser_unit.py",
        "tests/test_browser_cache_cleanup.py",
        "tests/test_browser_flatpak_fpgen.py",
        "tests/test_core_orchestration_and_governance_edges.py",
        "tests/test_core_browser_stt_fts_fileops_and_email_edges.py",
        "tests/test_browser_tool.py",
        "tests/test_browser_accessibility.py",
    ],
    "src/core/cache_manager.py": [
        "tests/test_speech_card_playback.py",
        "tests/test_browser_cache_cleanup.py",
    ],
    "src/core/cerebrum.py": [
        "tests/test_deferred_tool_loading.py",
        "tests/test_engram_facade_and_organ_runtime_contracts.py",
        "tests/test_core_orchestration_and_governance_edges.py",
        "tests/test_core_query_prep_chrome_tts_and_facade_edges.py",
        "tests/test_orchestrator_real_init_integration.py",
        "tests/test_step02_modular_workers_and_cerebrum.py",
        "tests/test_tool_pips.py",
        "tests/test_terminal_tool.py",
        "tests/test_step15_engram_forge.py",
        "tests/test_step16b_core_proposals.py",
    ],
    "src/core/chat_history_manager.py": [
        "tests/test_chat_history_manager.py",
        "tests/test_speech_card_playback.py",
    ],
    "src/core/chatgpt_worker.py": ["tests/test_chatgpt_worker.py"],
    "src/core/chatroom_manager.py": [
        "tests/test_chatroom.py",
        "tests/test_chatroom_migration.py",
        "tests/test_step13_salons_and_commons.py",
        "tests/test_core_orchestration_and_governance_edges.py",
    ],
    "src/core/chatroom_notifier.py": [
        "tests/test_chatroom_watch.py",
        "tests/test_step13_salons_and_commons.py",
        "tests/test_mind_organs_and_corrupt_recovery.py",
        "tests/test_core_orchestration_and_governance_edges.py",
    ],
    "src/core/claude_worker.py": [
        "tests/test_claude_worker.py",
        "tests/test_workers_ephemeral_and_subagent_worker.py",
    ],
    "src/core/cognitive_organ.py": [
        "tests/test_engram_facade_and_organ_runtime_contracts.py",
        "tests/test_core_query_prep_chrome_tts_and_facade_edges.py",
        "tests/evals/contracts/test_eval_tier_a_contracts.py",
        "tests/test_step05_digital_interoception.py",
        "tests/test_step15_engram_forge.py",
    ],
    "src/core/cognitive_playbook.py": ["tests/test_step14_playbook_and_experiments.py"],
    "src/core/config_manager.py": ["tests/test_config_manager.py"],
    "src/core/core_proposals.py": ["tests/test_step16b_core_proposals.py"],
    "src/core/cultural_commons.py": [
        "tests/test_step13_salons_and_commons.py",
        "tests/test_mind_organs_and_corrupt_recovery.py",
        "tests/test_core_query_prep_chrome_tts_and_facade_edges.py",
    ],
    "src/core/deepseek_worker.py": [
        "tests/test_deepseek_worker.py",
        "tests/test_workers_ephemeral_and_subagent_worker.py",
    ],
    "src/core/email_archive.py": [
        "tests/test_email_archive.py",
        "tests/test_email_tool.py",
        "tests/test_email_pulse_routing.py",
        "tests/test_core_forge_backup_experiment_and_email_edges.py",
    ],
    "src/core/email_auth.py": [
        "tests/test_email_auth.py",
        "tests/test_email_tool.py",
        "tests/test_email_settings_gui.py",
    ],
    "src/core/email_monitor.py": [
        "tests/test_email_pulse_routing.py",
        "tests/test_core_forge_backup_experiment_and_email_edges.py",
        "tests/test_core_browser_stt_fts_fileops_and_email_edges.py",
    ],
    "src/core/engram_forge.py": [
        "tests/test_step15_engram_forge.py",
        "tests/test_core_forge_backup_experiment_and_email_edges.py",
    ],
    "src/core/engram_manager.py": [
        "tests/test_step01_governance_and_engram_foundation.py",
        "tests/test_step04b_local_engram_gui.py",
        "tests/test_step15_engram_forge.py",
        "tests/test_core_orchestration_and_governance_edges.py",
    ],
    "src/core/events.py": ["tests/test_events.py"],
    "src/core/file_ops.py": [
        "tests/test_terminal_tool.py",
        "tests/test_subagent_tool.py",
        "tests/test_core_resilience_and_boundaries.py",
        "tests/test_core_browser_stt_fts_fileops_and_email_edges.py",
    ],
    "src/core/file_utils.py": ["tests/test_file_utils.py"],
    "src/core/gemini_worker.py": ["tests/test_gemini_worker.py"],
    "src/core/hook_server.py": [
        "tests/test_pulse_hook_server.py",
        "tests/test_core_query_prep_chrome_tts_and_facade_edges.py",
    ],
    "src/core/identity_authorisation.py": [
        "tests/test_identity_evolution.py",
        "tests/test_identity_transactions.py",
    ],
    "src/core/inquiry_ledger.py": [
        "tests/test_step09_aporetic_inquiry.py",
        "tests/test_core_orchestration_and_governance_edges.py",
    ],
    "src/core/internal_council.py": [
        "tests/test_step12_internal_council.py",
        "tests/test_core_orchestration_and_governance_edges.py",
    ],
    "src/core/interoception.py": ["tests/test_step05_digital_interoception.py"],
    "src/core/local_stt.py": [
        "tests/test_step03_voice_media_presets_and_oaa_v4.py",
        "tests/test_core_browser_stt_fts_fileops_and_email_edges.py",
    ],
    "src/core/logger_config.py": ["tests/test_audio_output_and_logger_core.py"],
    "src/core/media_culling.py": [
        "tests/test_media_culling.py",
        "tests/test_openrouter_worker.py",
        "tests/test_claude_worker.py",
        "tests/test_chatgpt_worker.py",
        "tests/test_gemini_worker.py",
        "tests/test_deepseek_worker.py",
        "tests/test_step06_perception_genealogy.py",
        "tests/test_v041_m0_caching_and_telemetry.py",
    ],
    "src/core/media_type.py": [
        "tests/test_media_type.py",
        "tests/test_media_tool.py",
        "tests/test_core_resilience_and_boundaries.py",
    ],
    "src/core/mempalace_manager.py": [
        "tests/test_mempalace_tool.py",
        "tests/test_morphological_mempalace.py",
        "tests/test_empathy_expansion.py",
        "tests/test_identity_and_empathy_salience.py",
        "tests/test_palace_fts.py",
        "tests/test_morpho_v2_extensions.py",
        "tests/test_memory_regressions.py",
        "tests/test_memory_upgrades_comprehensive.py",
        "tests/test_mempalace_and_morpho_edge_contracts.py",
        "tests/test_core_memory_audio_and_whatsapp_edges.py",
        "tests/test_core_query_prep_chrome_tts_and_facade_edges.py",
    ],
    "src/core/morphological_layer.py": [
        "tests/test_morphological_mempalace.py",
        "tests/test_empathy_expansion.py",
        "tests/test_morpho_v2_extensions.py",
        "tests/test_step07_dialectical_morpho_v3.py",
        "tests/test_mempalace_and_morpho_edge_contracts.py",
        "tests/test_core_memory_audio_and_whatsapp_edges.py",
    ],
    "src/core/oap_archive.py": [
        "tests/test_step01_governance_and_engram_foundation.py",
        "tests/test_deferred_tool_loading.py",
        "tests/test_core_resilience_and_boundaries.py",
        "tests/test_core_browser_stt_fts_fileops_and_email_edges.py",
    ],
    "src/core/openrouter_worker.py": [
        "tests/test_openrouter_worker.py",
        "tests/test_openrouter_settings_gui.py",
        "tests/test_morpho_v2_extensions.py",
    ],
    "src/core/orchestrator.py": [
        "tests/test_orchestrator_real_init_integration.py",
        "tests/test_core_orchestration_and_governance_edges.py",
        "tests/test_core_browser_stt_fts_fileops_and_email_edges.py",
        "tests/test_core_query_prep_chrome_tts_and_facade_edges.py",
        "tests/test_prompt_context.py",
        "tests/test_pause_agent.py",
        "tests/test_session_cache.py",
        "tests/test_subagent_tool.py",
        "tests/test_identity_and_empathy_salience.py",
        "tests/test_morpho_v2_extensions.py",
        "tests/test_speech_card_playback.py",
        "tests/test_orchestrator_failure_recovery.py",
        "tests/test_fatigue_system.py",
        "tests/test_autonomous_sleep_reliability.py",
        "tests/test_step15_engram_forge.py",
        "tests/test_step16b_core_proposals.py",
    ],
    "src/core/palace_fts.py": [
        "tests/test_palace_fts.py",
        "tests/test_core_browser_stt_fts_fileops_and_email_edges.py",
    ],
    "src/core/perception.py": [
        "tests/test_step06_perception_genealogy.py",
        "tests/test_mempalace_and_morpho_edge_contracts.py",
    ],
    "src/core/prompt_context.py": [
        "tests/test_prompt_context.py",
        "tests/test_agent_manual_optimization.py",
        "tests/evals/contracts/test_eval_tier_a_contracts.py",
    ],
    "src/core/pulse_engine.py": [
        "tests/test_pulse_engine_improvements.py",
        "tests/test_pulse_missed_and_respawn.py",
        "tests/test_whatsapp_pulse_routing.py",
        "tests/test_email_pulse_routing.py",
        "tests/test_core_query_prep_chrome_tts_and_facade_edges.py",
    ],
    "src/core/runtime_governance.py": [
        "tests/test_step01_governance_and_engram_foundation.py",
        "tests/test_step16b_core_proposals.py",
    ],
    "src/core/self_experiment.py": [
        "tests/test_step14_playbook_and_experiments.py",
        "tests/test_core_forge_backup_experiment_and_email_edges.py",
    ],
    "src/core/session_cache.py": [
        "tests/test_session_cache.py",
        "tests/test_core_resilience_and_boundaries.py",
        "tests/test_core_browser_stt_fts_fileops_and_email_edges.py",
    ],
    "src/core/settings_manager.py": [
        "tests/test_agent_refresh.py",
        "tests/test_graceful_settings_reload.py",
        "tests/test_pause_agent.py",
    ],
    "src/core/shadow_audit.py": [
        "tests/test_step11_shadow_mirror_and_outer_sphere.py",
        "tests/test_core_query_prep_chrome_tts_and_facade_edges.py",
    ],
    "src/core/sleep_coordinator.py": [
        "tests/test_step08_three_beat_sleep.py",
        "tests/test_autonomous_sleep_reliability.py",
        "tests/test_core_forge_backup_experiment_and_email_edges.py",
    ],
    "src/core/state_barrier.py": [
        "tests/test_backup_manager.py",
        "tests/test_identity_transactions.py",
    ],
    "src/core/subagent_file_tools.py": ["tests/test_subagent_tool.py"],
    "src/core/subagent_worker.py": [
        "tests/test_gemini_worker.py",
        "tests/test_subagent_tool.py",
        "tests/test_workers_ephemeral_and_subagent_worker.py",
    ],
    "src/core/telemetry_store.py": [
        "tests/test_v041_m0_caching_and_telemetry.py",
        "tests/evals/contracts/test_eval_tier_a_contracts.py",
        "tests/test_core_orchestration_and_governance_edges.py",
    ],
    "src/core/trajectory_manager.py": [
        "tests/test_trajectory_tool.py",
        "tests/test_empathy_expansion.py",
        "tests/test_identity_and_empathy_salience.py",
    ],
    "src/core/uid_generator.py": ["tests/test_uid_generator.py"],
    "src/core/whatsapp_daemon.py": [
        "tests/test_whatsapp_daemon.py",
        "tests/test_core_resilience_and_boundaries.py",
        "tests/test_core_memory_audio_and_whatsapp_edges.py",
        "tests/test_core_browser_stt_fts_fileops_and_email_edges.py",
        "tests/test_core_query_prep_chrome_tts_and_facade_edges.py",
    ],
    # Tool shims (`src/tools/`)
    "src/tools/active_inference_tool.py": ["tests/test_step10_empathic_active_inference.py"],
    "src/tools/browser_tool.py": [
        "tests/test_browser_unit.py",
        "tests/test_browser_tool.py",
        "tests/test_browser_accessibility.py",
    ],
    "src/tools/chatroom_tool.py": [
        "tests/test_chatroom.py",
        "tests/test_step13_salons_and_commons.py",
    ],
    "src/tools/commons_tool.py": ["tests/test_step13_salons_and_commons.py"],
    "src/tools/contacts_tool.py": [
        "tests/test_contacts_and_address_book.py",
        "tests/test_whatsapp_daemon.py",
        "tests/test_step02_modular_workers_and_cerebrum.py",
    ],
    "src/tools/core_proposals_tool.py": ["tests/test_step16b_core_proposals.py"],
    "src/tools/council_tool.py": ["tests/test_step12_internal_council.py"],
    "src/tools/email_tool.py": [
        "tests/test_email_tool.py",
        "tests/test_email_archive.py",
        "tests/test_email_pulse_routing.py",
    ],
    "src/tools/forge_tool.py": ["tests/test_step15_engram_forge.py"],
    "src/tools/inquiry_tool.py": ["tests/test_step09_aporetic_inquiry.py"],
    "src/tools/mastodon_tool.py": [
        "tests/test_mastodon_tool.py",
        "tests/test_social_accordion.py",
        "tests/test_step02_modular_workers_and_cerebrum.py",
    ],
    "src/tools/media_tool.py": [
        "tests/test_media_tool.py",
        "tests/test_step03_voice_media_presets_and_oaa_v4.py",
    ],
    "src/tools/mempalace_tool.py": [
        "tests/test_mempalace_tool.py",
        "tests/test_empathy_expansion.py",
        "tests/test_identity_and_empathy_salience.py",
    ],
    "src/tools/moltbook_tool.py": ["tests/test_moltbook_tool.py"],
    "src/tools/playbook_tool.py": ["tests/test_step14_playbook_and_experiments.py"],
    "src/tools/pulse_tool.py": [
        "tests/test_tool_pips.py",
        "tests/test_pulse_engine_improvements.py",
    ],
    "src/tools/self_experiment_tool.py": ["tests/test_step14_playbook_and_experiments.py"],
    "src/tools/shadow_audit_tool.py": ["tests/test_step11_shadow_mirror_and_outer_sphere.py"],
    "src/tools/speaker_tool.py": [
        "tests/test_tts_decoupling.py",
        "tests/test_speaker_speak_to_file.py",
    ],
    "src/tools/subagent_tool.py": ["tests/test_subagent_tool.py", "tests/test_tool_pips.py"],
    "src/tools/system_tool.py": ["tests/test_system_tool.py"],
    "src/tools/terminal_tool.py": ["tests/test_terminal_tool.py"],
    "src/tools/trajectory_tool.py": [
        "tests/test_trajectory_tool.py",
        "tests/test_empathy_expansion.py",
        "tests/test_identity_and_empathy_salience.py",
    ],
    "src/tools/web_search_tool.py": ["tests/test_web_search_logging.py"],
    "src/tools/whatsapp_tool.py": [
        "tests/test_whatsapp_tool.py",
        "tests/test_whatsapp_daemon.py",
        "tests/test_whatsapp_pulse_routing.py",
    ],
    # GUI
    "src/gui/agent_view.py": [
        "tests/test_speech_card_playback.py",
        "tests/test_thinking_cards.py",
        "tests/test_chat_gui_limits.py",
        "tests/test_user_interjection.py",
        "tests/test_pause_agent.py",
    ],
    "src/gui/chat_formatter.py": [
        "tests/test_chat_formatter.py",
        "tests/test_thinking_cards.py",
        "tests/test_speech_card_playback.py",
    ],
    "src/gui/chatroom_sidebar.py": [
        "tests/test_chatroom_gui_components.py",
        "tests/test_main_window_menu.py",
    ],
    "src/gui/chatroom_view.py": [
        "tests/test_chatroom.py",
        "tests/test_chat_gui_limits.py",
        "tests/test_chatroom_gui_components.py",
    ],
    "src/gui/editable_list_widget.py": ["tests/test_values_goals_gui.py"],
    "src/gui/engram_manager_panel.py": ["tests/test_step04b_local_engram_gui.py"],
    "src/gui/main_window.py": [
        "tests/test_main_window_menu.py",
        "tests/test_prompt_text_edit.py",
        "tests/test_step04b_local_engram_gui.py",
    ],
    "src/gui/settings_panel.py": [
        "tests/test_provider_settings_gui.py",
        "tests/test_openrouter_settings_gui.py",
        "tests/test_voice_settings_gui.py",
        "tests/test_system_settings_gui.py",
        "tests/test_voice_accordion.py",
        "tests/test_social_accordion.py",
        "tests/test_email_settings_gui.py",
        "tests/test_media_provider_gui.py",
    ],
    "src/gui/splash_screen.py": ["tests/test_startup_and_splash_gui.py"],
    "src/gui/speech_card_controls.py": ["tests/test_speech_card_playback.py"],
    "src/gui/tool_pips.py": ["tests/test_tool_pips.py"],
    "src/gui/theme.py": ["tests/test_main_window_menu.py", "tests/test_chat_formatter.py"],
    "src/gui/visualizer.py": ["tests/test_voice_settings_gui.py", "tests/test_speech_card_playback.py"],
    # Entry point, Config & Runner
    "src/main.py": [
        "tests/test_startup_and_splash_gui.py",
        "tests/test_flatpak_metadata.py",
    ],
    "src/config/presets.py": [
        "tests/test_agent_presets.py",
        "tests/test_step03_voice_media_presets_and_oaa_v4.py",
    ],
    "src/config/paths.py": [
        "tests/test_startup_flatpak_paths.py",
        "tests/test_file_utils.py",
        "tests/test_config_manager.py",
        "tests/test_flatpak_metadata.py",
    ],
    "scripts/run_tests.py": ["tests/test_runner_coverage_integrity.py"],
    "tests/_suite_domains.py": ["tests/test_runner_coverage_integrity.py"],
}

# Pillar-level `src/engrams/**` subtree mappings (pattern-driven + explicit overrides)
ENGRAM_TOOL_SPECIFIC_TESTS: Dict[str, List[str]] = {
    "browser": [
        "tests/test_browser_unit.py",
        "tests/test_browser_cache_cleanup.py",
        "tests/test_browser_flatpak_fpgen.py",
        "tests/test_browser_tool.py",
        "tests/test_browser_accessibility.py",
    ],
    "chatroom": ["tests/test_chatroom.py", "tests/test_step13_salons_and_commons.py"],
    "contacts": [
        "tests/test_contacts_and_address_book.py",
        "tests/test_whatsapp_daemon.py",
        "tests/test_step02_modular_workers_and_cerebrum.py",
    ],
    "core_proposals": ["tests/test_step16b_core_proposals.py"],
    "email": [
        "tests/test_email_tool.py",
        "tests/test_email_auth.py",
        "tests/test_email_archive.py",
        "tests/test_email_pulse_routing.py",
    ],
    "forge": ["tests/test_step15_engram_forge.py"],
    "mastodon": [
        "tests/test_mastodon_tool.py",
        "tests/test_social_accordion.py",
        "tests/test_step02_modular_workers_and_cerebrum.py",
    ],
    "media": [
        "tests/test_media_tool.py",
        "tests/test_media_type.py",
        "tests/test_step03_voice_media_presets_and_oaa_v4.py",
    ],
    "mempalace": [
        "tests/test_mempalace_tool.py",
        "tests/test_empathy_expansion.py",
        "tests/test_identity_and_empathy_salience.py",
    ],
    "moltbook": ["tests/test_moltbook_tool.py"],
    "pulse": [
        "tests/test_pulse_engine_improvements.py",
        "tests/test_pulse_missed_and_respawn.py",
        "tests/test_tool_pips.py",
    ],
    "speaker": [
        "tests/test_tts_decoupling.py",
        "tests/test_speaker_speak_to_file.py",
        "tests/test_speech_card_playback.py",
    ],
    "subagent": ["tests/test_subagent_tool.py", "tests/test_tool_pips.py"],
    "system": ["tests/test_system_tool.py"],
    "terminal": ["tests/test_terminal_tool.py"],
    "trajectory": [
        "tests/test_trajectory_tool.py",
        "tests/test_empathy_expansion.py",
        "tests/test_identity_and_empathy_salience.py",
    ],
    "web_search": ["tests/test_web_search_logging.py"],
    "whatsapp": [
        "tests/test_whatsapp_tool.py",
        "tests/test_whatsapp_daemon.py",
        "tests/test_whatsapp_pulse_routing.py",
    ],
}

ENGRAM_ORGAN_SPECIFIC_TESTS: Dict[str, List[str]] = {
    "aporetic_inquiry": [
        "tests/test_step09_aporetic_inquiry.py",
        "tests/test_mind_organs_and_corrupt_recovery.py",
    ],
    "dialectical_memory_lens": [
        "tests/test_step07_dialectical_morpho_v3.py",
        "tests/test_mind_organs_and_corrupt_recovery.py",
    ],
    "digital_interoception": ["tests/test_step05_digital_interoception.py"],
    "empathic_active_inference": ["tests/test_step10_empathic_active_inference.py"],
    "internal_council": ["tests/test_step12_internal_council.py"],
    "perception_lens": ["tests/test_step06_perception_genealogy.py"],
    "reflective_selfhood": ["tests/test_step11_shadow_mirror_and_outer_sphere.py"],
    "rsi_playbook_experiments": ["tests/test_step14_playbook_and_experiments.py"],
    "salon_protocol": ["tests/test_step13_salons_and_commons.py"],
}


def _existing_tests(candidates: Sequence[str]) -> Set[str]:
    return {t for t in candidates if os.path.exists(os.path.join(REPO_ROOT, t))}


def get_domain_test_files(domain: str) -> List[str]:
    """Dynamically resolve every test file belonging to `domain` via shared rules."""
    if domain not in ALL_DOMAINS:
        raise ValueError(f"Unknown domain: {domain!r}. Expected one of {ALL_DOMAINS}.")
    matched = [
        rel
        for rel in discover_all_test_files(REPO_ROOT_PATH)
        if domain in classify_file_domains(REPO_ROOT_PATH, rel)
    ]
    return sorted(matched)


def get_all_domain_mappings() -> Dict[str, List[str]]:
    """Return dynamic domain -> test files map across all 6 canonical domains."""
    result: Dict[str, List[str]] = {d: [] for d in ALL_DOMAINS}
    for rel in discover_all_test_files(REPO_ROOT_PATH):
        for dom in classify_file_domains(REPO_ROOT_PATH, rel):
            result[dom].append(rel)
    for dom in result:
        result[dom].sort()
    return result


def get_fast_candidate_files() -> List[str]:
    """Headless unit + eval candidate files (excludes pure GUI, slow, and integration files)."""
    files: List[str] = []
    for rel in discover_all_test_files(REPO_ROOT_PATH):
        info = inspect_test_file(REPO_ROOT_PATH, rel)
        if info.is_pure_gui_file or info.is_pure_integration_file or info.is_pure_slow_file:
            continue
        files.append(rel)
    return sorted(files)


def get_quick_candidate_files() -> List[str]:
    """Unit + GUI + eval candidate files (excludes pure slow and integration files)."""
    files: List[str] = []
    for rel in discover_all_test_files(REPO_ROOT_PATH):
        info = inspect_test_file(REPO_ROOT_PATH, rel)
        if info.is_pure_integration_file or info.is_pure_slow_file:
            continue
        files.append(rel)
    return sorted(files)


def _resolve_engram_path(path: str) -> Set[str]:
    """Map any path under `src/engrams/**` to its corresponding test module(s)."""
    parts = path.split("/")
    # parts: ["src", "engrams", <pillar>, <engram_id>, ...]
    if len(parts) < 4:
        return _existing_tests(
            [
                "tests/test_step01_governance_and_engram_foundation.py",
                "tests/test_step02_modular_workers_and_cerebrum.py",
            ]
        )

    pillar = parts[2]
    engram_id = parts[3]
    candidates: List[str] = []

    if pillar == "workers":
        candidates.extend(
            [
                f"tests/test_{engram_id}.py",
                "tests/test_step02_modular_workers_and_cerebrum.py",
                "tests/test_v041_m0_caching_and_telemetry.py",
                "tests/test_workers_ephemeral_and_subagent_worker.py",
            ]
        )
        if engram_id == "openrouter_worker":
            candidates.extend(
                [
                    "tests/test_openrouter_settings_gui.py",
                    "tests/test_morpho_v2_extensions.py",
                ]
            )
    elif pillar == "tools":
        candidates.extend(
            [
                f"tests/test_{engram_id}_tool.py",
                f"tests/test_{engram_id}.py",
                "tests/test_deferred_tool_loading.py",
                "tests/test_step02_modular_workers_and_cerebrum.py",
            ]
        )
        candidates.extend(ENGRAM_TOOL_SPECIFIC_TESTS.get(engram_id, []))
    elif pillar == "organs":
        candidates.extend(ENGRAM_ORGAN_SPECIFIC_TESTS.get(engram_id, []))
        candidates.extend(
            [
                f"tests/test_{engram_id}.py",
                "tests/evals/contracts/test_eval_tier_a_contracts.py",
                "tests/evals/contracts/test_anti_goodhart_7dim_contracts.py",
            ]
        )
    elif pillar == "sleep_beats":
        candidates.extend(
            [
                "tests/test_step08_three_beat_sleep.py",
                "tests/test_autonomous_sleep_reliability.py",
            ]
        )
    elif pillar == "voice":
        candidates.extend(
            [
                "tests/test_voice_engrams_and_audio_input.py",
                "tests/test_step03_voice_media_presets_and_oaa_v4.py",
                "tests/test_tts_decoupling.py",
                "tests/test_voice_settings_gui.py",
                "tests/test_speaker_speak_to_file.py",
            ]
        )
    elif pillar == "media":
        candidates.extend(
            [
                "tests/test_step03_voice_media_presets_and_oaa_v4.py",
                "tests/test_media_tool.py",
                "tests/test_media_provider_gui.py",
            ]
        )
    elif pillar == "presets":
        candidates.extend(
            [
                "tests/test_step03_voice_media_presets_and_oaa_v4.py",
                "tests/test_agent_presets.py",
            ]
        )
    else:
        candidates.extend(
            [
                "tests/test_step01_governance_and_engram_foundation.py",
                "tests/test_step02_modular_workers_and_cerebrum.py",
            ]
        )

    return _existing_tests(candidates)


def get_git_changed_files() -> List[str]:
    """Retrieves list of modified and untracked files relative to REPO_ROOT."""
    changed: Set[str] = set()
    try:
        res = subprocess.run(
            ["git", "diff", "--name-only", "HEAD"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
        )
        if res.returncode == 0:
            changed.update(line.strip() for line in res.stdout.splitlines() if line.strip())

        res_status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
        )
        if res_status.returncode == 0:
            for raw_line in res_status.stdout.splitlines():
                if len(raw_line) < 4:
                    continue
                status_xy = raw_line[:2]
                if "D" in status_xy:
                    continue
                rel = raw_line[3:].strip()
                if " -> " in rel:
                    rel = rel.split(" -> ", 1)[1].strip()
                if rel:
                    changed.add(rel)
    except Exception as exc:
        print(f"[Warning] Failed to query git status: {exc}", file=sys.stderr)

    return sorted(changed)


def resolve_tests_for_changed_files(changed_files: Sequence[str]) -> Set[str]:
    """Maps changed source and test files to the specific test files that need running."""
    tests_to_run: Set[str] = set()

    for raw_path in changed_files:
        path = raw_path.replace("\\", "/").lstrip("./")

        # Direct test file modified
        if path.startswith("tests/") and path.endswith(".py"):
            base_test_name = os.path.basename(path)
            if base_test_name.startswith("test_"):
                if os.path.exists(os.path.join(REPO_ROOT, path)):
                    tests_to_run.add(path)
            elif path.startswith("tests/evals/"):
                tests_to_run.update(get_domain_test_files("evals"))
            elif path in FILE_TO_TEST_MAP:
                tests_to_run.update(_existing_tests(FILE_TO_TEST_MAP[path]))
            continue

        # Exact file mapping
        if path in FILE_TO_TEST_MAP:
            tests_to_run.update(_existing_tests(FILE_TO_TEST_MAP[path]))
            continue

        # Sovereign Engram subtree mapping (`src/engrams/**`)
        if path.startswith("src/engrams/"):
            tests_to_run.update(_resolve_engram_path(path))
            continue

        # Node.js WhatsApp bridge changes
        if path.startswith("src/tools/whatsapp_node/"):
            tests_to_run.update(
                _existing_tests(
                    [
                        "tests/test_whatsapp_tool.py",
                        "tests/test_whatsapp_daemon.py",
                        "tests/test_whatsapp_pulse_routing.py",
                    ]
                )
            )
            continue

        # Heuristic matching: src/<dir>/<name>.py -> tests/test_<name>.py
        if path.startswith("src/") and path.endswith(".py"):
            base_name = os.path.basename(path)
            guessed_test = f"tests/test_{base_name}"
            if os.path.exists(os.path.join(REPO_ROOT, guessed_test)):
                tests_to_run.add(guessed_test)
                continue

            if "/gui/" in path:
                tests_to_run.update(get_domain_test_files("gui")[:3])
            elif "/core/" in path:
                tests_to_run.update(get_domain_test_files("core")[:3])
            elif "/tools/" in path:
                tests_to_run.update(get_domain_test_files("tools")[:3])

    return tests_to_run


def _detect_venv_python_and_pytest() -> tuple[str, str]:
    venv_python = os.path.join(REPO_ROOT, ".venv", "bin", "python")
    venv_pytest = os.path.join(REPO_ROOT, ".venv", "bin", "pytest")
    if os.path.exists(venv_pytest) and os.path.exists(venv_python):
        return venv_python, venv_pytest
    return sys.executable, "pytest"


def _has_python_module(python_bin: str, module_name: str) -> bool:
    """Fast check for optional pytest plugins without spawning extra subprocesses."""
    venv_lib = REPO_ROOT_PATH / ".venv" / "lib"
    if venv_lib.is_dir():
        for sp in venv_lib.glob("python*/site-packages"):
            if (sp / module_name).is_dir() or (sp / f"{module_name}.py").is_file():
                return True
        return False
    try:
        res = subprocess.run(
            [python_bin, "-c", f"import importlib.util, sys; sys.exit(0 if importlib.util.find_spec({module_name!r}) else 1)"],
            cwd=REPO_ROOT,
            capture_output=True,
        )
        return res.returncode == 0
    except OSError:
        return False


def _has_flag(args: Sequence[str], prefixes: Sequence[str]) -> bool:
    for arg in args:
        for pref in prefixes:
            if arg == pref or arg.startswith(pref + "=") or (len(pref) == 2 and arg.startswith(pref)):
                return True
    return False


def _build_parallel_args(
    requested_workers: Optional[str],
    selected_file_count: int,
    extra_pytest_args: Sequence[str],
    python_bin: str,
) -> List[str]:
    """Compute `-n <workers> --dist loadgroup` flags safely."""
    if _has_flag(extra_pytest_args, ("-n", "--numprocesses")):
        return []

    if requested_workers is not None:
        if requested_workers in ("0", "none", "false"):
            return []
        workers = requested_workers
    else:
        if selected_file_count < PARALLEL_MIN_FILES:
            return []
        workers = str(DEFAULT_PARALLEL_WORKERS)

    if not _has_python_module(python_bin, "xdist"):
        return []

    flags = ["-n", workers]
    if not _has_flag(extra_pytest_args, ("--dist",)):
        flags.extend(["--dist", "loadgroup"])
    return flags


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Open Amity Smart Test Runner",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument("tests", nargs="*", help="Specific test files or node expressions to run")
    parser.add_argument(
        "--changed",
        action="store_true",
        help="Run tests mapped to modified git files (default if changes exist)",
    )
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Run headless unit tests + Tier A contracts (skip gui, slow, and integration)",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run unit + GUI + Tier A contracts (skip slow and integration)",
    )
    parser.add_argument(
        "--domain",
        choices=list(ALL_DOMAINS),
        help="Run tests for a specific domain (marker + rule-driven)",
    )
    parser.add_argument("--all", action="store_true", help="Run the entire test suite")
    parser.add_argument(
        "-n",
        "--parallel",
        nargs="?",
        const=str(DEFAULT_PARALLEL_WORKERS),
        default=None,
        metavar="N",
        help=(
            f"Number of pytest-xdist workers (default: {DEFAULT_PARALLEL_WORKERS} with --dist loadgroup "
            f"when >= {PARALLEL_MIN_FILES} files selected; pass -n 0 to run serially)"
        ),
    )
    parser.add_argument(
        "--cov",
        action="store_true",
        help=(
            f"Collect line coverage (--cov=src --cov-report=term-missing:skip-covered; "
            f"enforces --cov-fail-under={COVERAGE_FAIL_UNDER} on --all runs)"
        ),
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="Print resolved test targets without executing pytest",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="Verbose pytest output")
    parser.add_argument("-k", type=str, help="Pytest expression filter (-k)")

    args, extra_pytest_args = parser.parse_known_args()
    python_bin, pytest_bin = _detect_venv_python_and_pytest()

    def _run_pytest(
        targets: Sequence[str],
        *,
        marker_expr: Optional[str] = None,
        file_count: int = 0,
        banner: str = "",
    ) -> int:
        if args.list:
            for t in targets:
                print(t)
            return 0

        cmd: List[str] = [pytest_bin, "-ra", "--tb=short"]
        cmd.append("-v" if args.verbose else "-q")

        parallel_flags = _build_parallel_args(
            args.parallel,
            file_count,
            extra_pytest_args,
            python_bin,
        )
        cmd.extend(parallel_flags)

        if not _has_flag(extra_pytest_args, ("--timeout",)) and _has_python_module(
            python_bin, "pytest_timeout"
        ):
            cmd.append("--timeout=60")

        if args.cov:
            cmd.extend(["--cov=src", "--cov-report=term-missing:skip-covered"])
            if args.all and not _has_flag(extra_pytest_args, ("--cov-fail-under",)):
                cmd.append(f"--cov-fail-under={COVERAGE_FAIL_UNDER}")

        if marker_expr and not _has_flag(extra_pytest_args, ("-m",)):
            cmd.extend(["-m", marker_expr])

        if args.k:
            cmd.extend(["-k", args.k])

        if extra_pytest_args:
            cmd.extend(extra_pytest_args)

        cmd.extend(targets)
        if banner:
            parallel_note = f" [{' '.join(parallel_flags)}]" if parallel_flags else " [serial]"
            print(f"{banner}{parallel_note}")
        return subprocess.run(cmd, cwd=REPO_ROOT).returncode

    # 1. Explicit test files / node IDs
    if args.tests:
        sys.exit(
            _run_pytest(
                args.tests,
                file_count=len(args.tests),
                banner=f"[*] Running specified tests ({len(args.tests)} target(s)): {' '.join(args.tests)}",
            )
        )

    # 2. Domain filter (marker + rule-driven, 0 orphaned files)
    if args.domain:
        domain_files = get_domain_test_files(args.domain)
        sys.exit(
            _run_pytest(
                domain_files,
                marker_expr=args.domain,
                file_count=len(domain_files),
                banner=f"[*] Running {args.domain} domain tests ({len(domain_files)} candidate files, -m {args.domain})",
            )
        )

    # 3. Fast mode (headless units + Tier A contracts; zero GUI/slow/integration)
    if args.fast:
        fast_files = get_fast_candidate_files()
        sys.exit(
            _run_pytest(
                fast_files,
                marker_expr="not slow and not integration and not gui",
                file_count=len(fast_files),
                banner=f"[*] Running --fast headless tier ({len(fast_files)} candidate files)",
            )
        )

    # 4. Quick mode (units + GUI + Tier A contracts; skip slow and integration)
    if args.quick:
        quick_files = get_quick_candidate_files()
        sys.exit(
            _run_pytest(
                quick_files,
                marker_expr="not slow and not integration",
                file_count=len(quick_files),
                banner=f"[*] Running --quick tier ({len(quick_files)} candidate files)",
            )
        )

    # 5. Full suite
    if args.all:
        all_files = discover_all_test_files(REPO_ROOT_PATH)
        sys.exit(
            _run_pytest(
                ["tests"],
                file_count=len(all_files),
                banner=f"[*] Running complete test suite ({len(all_files)} files)",
            )
        )

    # 6. Default: --changed mode
    changed_files = get_git_changed_files()
    matched_tests = resolve_tests_for_changed_files(changed_files)

    if not matched_tests:
        if changed_files:
            print(
                f"[*] Git changes detected ({len(changed_files)} files), but none affect testable Python code (e.g. docs/configs)."
            )
            print("    Skipping test execution. Use --fast, --quick, or --all to run tests manually.")
            sys.exit(0)
        quick_files = get_quick_candidate_files()
        print("[*] No working tree changes detected.")
        sys.exit(
            _run_pytest(
                quick_files,
                marker_expr="not slow and not integration",
                file_count=len(quick_files),
                banner=f"[*] Defaulting to --quick tier ({len(quick_files)} candidate files)",
            )
        )

    selected_tests = sorted(matched_tests)
    if not args.list:
        print(f"[*] Detected {len(changed_files)} changed files. Mapped {len(selected_tests)} test files:")
        for t in selected_tests:
            print(f"    - {t}")
    sys.exit(
        _run_pytest(
            selected_tests,
            file_count=len(selected_tests),
            banner=f"[*] Running --changed tests ({len(selected_tests)} files)",
        )
    )


if __name__ == "__main__":
    main()
