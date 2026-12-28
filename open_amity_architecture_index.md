# Open Amity Architecture Index (Token-Lean TOC)

> **Read this index first instead of loading all 118 KB of `open_amity_architecture.md`.**
> Jump directly to the exact line range(s) in `open_amity_architecture.md` for the subsystem(s) you are modifying.

Source: `open_amity_architecture.md` (336 lines, ~118 KB)

| Lines | Section |
| :--- | :--- |
| `L1–L336` | Open Amity System Architecture & Conceptual Blueprint |
| `L7–L107` |   1. System Overview, Directory Map & Domain Separation |
| `L11–L30` |     1.1 Repository Layout |
| `L31–L55` |     1.2 Runtime State Isolation (`~/.var/app/com.openamity.OpenAmity/data/`) |
| `L56–L87` |     1.3 Core Backend Services |
| `L88–L107` |     1.4 Sovereign Engram Architecture (3 Tiers & 7 Pillars) |
| `L108–L143` |   2. Cognitive Engine, Execution & Audio Pipeline |
| `L110–L118` |     2.1 Multi-Provider Cognitive Workers (Pillar 1 Engrams) |
| `L119–L125` |     2.2 Model Selection, Thinking Levels & Light Model Fallback |
| `L126–L128` |     2.3 Automated Tool Call Reconciliation & Role Alternation |
| `L129–L135` |     2.4 Decoupled Audio Input & Pillar 3 Voice Pipeline (`base_voice_worker.py`, `src/engrams/voice/`) |
| `L136–L143` |     2.5 Somatic Fatigue, Liveness Watchdog & Session Continuity |
| `L144–L189` |   3. Memory & Context Stack (MemPalace) |
| `L148–L171` |     3.1 Four-Layer Memory Hierarchy |
| `L172–L183` |     3.2 Morphological Memory Engine (`src/core/morphological_layer.py`, `morpho_graph.db` Schema v3) |
| `L184–L189` |     3.3 Corrupt State Quarantine & Final Prompt Budget |
| `L190–L222` |   4. Agency, Rhythms, Sleep Consolidation & Goals |
| `L192–L199` |     4.1 PulseEngine & Autonomous Scheduling (`src/core/pulse_engine.py`, `pulses.db`) |
| `L200–L207` |     4.2 Three-Beat Sleep Consolidation Protocol (`src/core/sleep_coordinator.py`, `src/engrams/sleep_beats/`) |
| `L208–L211` |     4.3 Agent Pause, Resume & Instant Shutdown |
| `L212–L216` |     4.4 Pulse Hook Server & API Key Management (`src/core/hook_server.py`, `src/core/api_key_manager.py`) |
| `L217–L222` |     4.5 Trajectory & Teleological Grounding (`src/core/trajectory_manager.py`, `src/tools/trajectory_tool.py`) |
| `L223–L257` |   5. Tool Orchestration (Cerebrum) & Tool Catalog |
| `L229–L257` |     Tool Catalog (Tier 0 Engrams in `src/engrams/tools/`, shimmed at `src/tools/`) |
| `L258–L290` |   6. Graphical User Interface & Logging (`src/gui/`) |
| `L260–L268` |     6.1 Theme, Layout & Navigation (`theme.py`, `main_window.py`, `chatroom_sidebar.py`, `chatroom_editor_panel.py`, `engram_manager_panel.py`) |
| `L269–L276` |     6.2 Conversation Views, Visualizer & Floating Pips (`agent_view.py`, `chatroom_view.py`, `chat_formatter.py`, `speech_card_controls.py`, `visualizer.py`, `tool_pips.py`) |
| `L277–L285` |     6.3 Accordion Settings Panels & Onboarding Wizard (`settings_panel.py`, `editable_list_widget.py`, `presets.py`) |
| `L286–L290` |     6.4 Dual-Stream Logging (`src/core/logger_config.py`, `src/gui/logger_formatter.py`) |
| `L291–L302` |   7. Interjection System & Coupled Controls |
| `L303–L313` |   8. Agent Backup & Recovery System (`src/core/backup_manager.py`) |
| `L314–L329` |   9. Test Suite Architecture (`pytest.ini`, `scripts/run_tests.py`, `tests/conftest.py`) |
| `L330–L336` |   10. Packaging, Distribution & Flathub Integration (`compile/`, `deploy.sh`) |
