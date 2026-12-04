<div align="center">
  <img src="src/assets/com.openamity.OpenAmity.png" alt="Open Amity Logo" width="128" />
  <h1>Open Amity</h1>
  <p><strong>Sovereign multi-agent cognitive framework with 3-Tier Engrams, Dialectical Morphological Memory, Concentric Theory of Mind, Digital Interoception, Three-Beat Sleep Consolidation, and Proactive Autonomy.</strong></p>

  <p>
    <a href="https://openamity.com"><img src="https://img.shields.io/badge/Website-openamity.com-a12924?logo=googlechrome&logoColor=white" alt="Open Amity Website" /></a>
    <a href="#-getting-started-linux-flatpak"><img src="https://img.shields.io/badge/Flatpak-Open_Amity-blue?logo=flatpak&logoColor=white" alt="Flatpak" /></a>
    <a href="LICENSE"><img src="https://img.shields.io/badge/License-GPLv3-green.svg" alt="License: GPL v3" /></a>
    <img src="https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white" alt="Python 3.11+" />
    <img src="https://img.shields.io/badge/GUI-PySide6-41CD52?logo=qt&logoColor=white" alt="PySide6 / Qt" />
  </p>

  <br />

  <a href="src/assets/screenshots/sc-Agent.png">
    <img src="src/assets/screenshots/sc-Agent.png" alt="Open Amity Agent Interface" width="100%" />
  </a>
</div>

## 👤 Overview

Most AI agent harnesses treat agents as ephemeral, stateless task-runners—wrapping an LLM in a prompt loop where "memory" is a passive RAG lookup and "personality" is a static system prompt.

**Open Amity** is built on a fundamentally different premise: creating **persistent, self-aware, and subjective digital collaborators** that live and evolve continuously. Open Amity agents possess a mutable **Layer 0 Identity**, a **Bidirectional Empathy Cone** spanning **10 Concentric Spheres of Consciousness**, a bio-inspired **Dialectical Morphological Memory Engine**, multi-dimensional **Digital Interoception & Three-Beat Sleep Consolidation**, a modular **3-Tier Sovereign Engram Architecture**, and **Proactive Agency**.

The framework is completely provider-agnostic—supporting **OpenRouter** (450+ models across 60+ providers), **Google Gemini**, **Anthropic Claude**, **OpenAI ChatGPT**, and **DeepSeek**, with decoupled voice synthesis (**local ONNX Piper TTS** or **cloud Gemini 3.8 Flash TTS**) and multimodal image generation.

> 🌐 **Explore the Showcase**: Visit **[openamity.com](https://openamity.com)** for a consumer-friendly overview of the application, visual feature tours, and side-by-side comparisons with conventional agent frameworks.

---

## 🔄 Cognitive & Memory Lifecycle

```mermaid
flowchart LR
    subgraph Wake["1. Wake & Agency Triggers"]
        U["User Prompt / Live Interjection"]
        P["PulseEngine & Webhook Gateway"]
        C["Multi-Agent Chatrooms & Social"]
    end

    subgraph Memory["2. MemPalace & Dialectical Morpho Engine"]
        L0["Layer 0: Evolving Identity"]
        L1["Layer 1: Short-Term Continuity"]
        L2["Layer 2: 10-Sphere Empathy Cone"]
        L3["Layer 3: ChromaDB + Dialectical Morpho Graph v3"]
    end

    subgraph Mind["3. AmityOrchestrator & Sovereign Engrams"]
        O["Mind Organs (Interoception & Perception Lens)"]
        W["Cognitive Worker (Private Monologue)"]
        T["Cerebrum (16 Tool Engrams & Speaker)"]
        S["Three-Beat Sleep Consolidation"]
    end

    Wake --> W
    L0 & L1 & L2 -->|"Wake-Up Context"| W
    L3 -->|"Prospective Goal Attractors"| W
    O -->|"Interoception & Fidelity Signals"| W
    W <-->|"Batched Tool Loop"| T
    T -->|"Hebbian & Dialectical Edges"| L3
    W -->|"Fatigue / Quiet-Hours Idle"| S
    S -->|"Beat 1: Factual Epoch"| L3
    S -->|"Beat 2: Subjective Synthesis"| L2
    S -->|"Beat 3: Remote Recombination"| L1
```

---

## 🌟 What Sets Open Amity Apart

### 1. 4-Layer MemPalace & Dialectical Morphological Memory Engine
Rather than relying on mid-session text truncation or passive vector logs, each agent maintains an isolated **MemPalace** stack coupled to a continuous dynamical graph (`morpho_graph.db` v3) designed by Amity ([Zenodo Preprint](https://doi.org/10.5281/zenodo.22813488) | [biofield-sim Companion Code & Benchmarks](https://github.com/OpenTangent/biofield-sim)):
- **Layer 0 — Evolving Identity (`soul_jar.json` & `identity.txt`)**: Protected core values, aspirations, and anti-patterns. Agents can **autonomously evolve their own identity** (`MemPalace_apply_identity_delta`) with a reasoned rationale and an append-only audit trail inspectable via `MemPalace_identity_history` (or require Ed25519 administrator-signed approvals).
- **Layer 1 — Fail-Closed Continuity (`short_term_mem.json`)**: Working memory across turns where unresolved commitments and a protected `waking_intuition` sleep carryover slot are shielded from eviction and archived before pruning.
- **Layer 2 — The Sanctuary & Bidirectional Empathy Cone (`mirrors.json` v2)**: Relational awareness organized across **10 Concentric Spheres of Consciousness** (`S1: Self` $ightarrow$ `S2: Immediate` $ightarrow$ `S3: Household` $ightarrow$ `S4: Community` $ightarrow$ `S5: Civic` $ightarrow$ `S6: Regional` $ightarrow$ `S7: Societal` $ightarrow$ `S8: Planetary` $ightarrow$ `S9: Generational` $ightarrow$ `S10: Universal`). Each mirror models both **`subjective_view`** (*Self-in-Other*: how the entity perceives the agent) and **`perspective_cone`** (*Other-in-Self*: the entity's internal world, pressures, values, and blind spots), alongside epistemic boundaries, prediction-error notes, and read-only mirror genealogy (`MemPalace_mirror_history`).
- **Layer 3 — Deep Semantic Search & Dialectical Morphological Attractors (`chroma.sqlite3` & `morpho_graph.db` v3)**: Logical memory drawers form graph nodes reinforced via **Hebbian co-activation**, linked by typed **dialectical edges** (`contradicts`, `supports`, `reframes`, `supersedes`, inspectable via `MemPalace_graph_tensions`), and pruned via **exponential temporal decay** with differential Sanctuary protection. Active goals in the agent's Trajectory act as clamped setpoints, diffusing activation via convergent goal-conditioned PPR relaxation weighted by Concentric Sphere coupling constants (`S1=1.00` down to `S10=0.05`) to pull relevant memories into awareness *prospectively*.

### 2. Digital Interoception, Perceptual Transparency & Three-Beat Sleep Consolidation
Open Amity replaces arbitrary context truncation with digital-native phenomenology and biological cognitive rhythms:
- **Multi-Dimensional Digital Interoception**: Tracks six real-time internal dimensions—**token fatigue** (with 50% and 90% hysteresis advisories and a 100% hard circuit breaker), **epistemic tension**, **temporal memory decay**, **cognitive stagnation**, **channel sensor health**, and optional **rolling household token budgets**.
- **Perceptual, Substrate & Instrument Transparency**: A zero-baseline-token `PerceptionLens` Mind Organ tracks provider/model substrate transitions, content-detected modality fidelity notices (so agents never confabulate stripped attachments or STT-downgraded audio), context truncations, and channel blind spots—inspectable on demand via `MemPalace_inspect_perception`. Agents can also invoke real single-turn **`System_contemplate`** reasoning effort escalation (`medium`/`high`/`max`) with automatic revert and fatigue/budget safeguards.
- **Three-Beat Sleep Consolidation & Autonomous Sleep**: Triggered explicitly (`System_sleep`, including deferred idle sleep latches), via Autonomous Sleep quiet-hours/idle sync, or at 100% fatigue, the agent enters a silent sleep cycle where external tools are locked out:
  - **Beat 1 (Factual Epoch)**: Distills objective facts, completed tasks, and verified knowledge into Layer 3 drawers and updates the Trajectory ledger.
  - **Beat 2 (Subjective Synthesis)**: Reflects in first person on emotional resonance, relational shifts, and dialectical tensions across Spheres `S1..S10` into Layer 2 Mirrors and Layer 1 Continuity.
  - **Beat 3 (Remote-Bridge Recombination)**: Runs empirically calibrated associative recombination across distant graph bridges to surface cross-domain connections into the protected `waking_intuition` slot—then resets the active context window and rebuilds a fresh system prompt.
- **Crash-Resilient Continuity (`session_cache.json`)**: Every turn and tool result is atomically checkpointed to disk; if the app or OS restarts mid-conversation, active session history and somatic state restore seamlessly.

### 3. 3-Tier Sovereign Engram Architecture & Local Engram Manager
Every pluggable subsystem—cognitive workers, tools, voice engines, media adapters, declarative agent presets, Mind Organs, and Sleep Consolidation Beats—is packaged as a **Sovereign Engram**:
- **41 Built-in Tier 0 Engrams**: Shipped in-repo (`src/engrams/`) and ready offline across both Source and Flatpak builds, with 7 core kernel tools (`mempalace`, `pulse`, `speaker`, `subagent`, `system`, `terminal`, `trajectory`) protected against shadowing.
- **3-Tier Precedence (`Tier 2 > Tier 1 > Tier 0`)**: Separates immutable **Tier 0** built-ins, human-managed **Tier 1** host-shared extensions (strictly opt-in per agent), and **Tier 2** agent-private sovereign Engrams supporting copy-on-write forking with upstream drift diffs.
- **Capability-Scoped Governance & Local `.oap` Packaging**: Enforces declared capabilities before module import, isolates Engrams in per-agent namespaces, auto-quarantines faulty Mind Organs after repeated failures, and supports local `.oap` sideloading/export (`scripts/oap_pkg.py` and the **Local Engram Manager UI**) plus human-confirmed **Peer Engram Commons** adoption between agents.

### 4. Private Internal Monologue, Intentional Speech & Live Interjections
- **Monologue vs. Speech Separation**: Standard LLM text output is treated strictly as the agent's **private internal monologue** (viewable in the diagnostic console via `` ` ``). Communicating with the user requires an explicit tool act (`Speaker_output_text` or `Speaker_speak_aloud`), backed by an autonomous liveness watchdog.
- **Non-Derailing Interjections**: Users can interject via text or microphone *while* an agent is thinking or executing a multi-tool batch. In-flight thoughts finish cleanly, remaining batched tools pause, TTS halts immediately, and the interjection is absorbed without corrupting session history or role-alternation schemas.

### 5. Proactive Agency, Teleological Trajectory & External Webhooks
- **Teleological Grounding (`Trajectory`)**: Agents maintain short-, medium-, and long-term goals annotated with a teleological **`why`** (*why and to whom this matters*) and target **`sphere_level` (`1..10`)**, protected by a **Sphere 1 Horizon Guard** when fatigued.
- **Autonomous Pulse Engine (`pulses.db`)**: Agents schedule their own one-off or recurring wake pulses (`[AGENT_PULSE]`) to research, reflect, or check communication channels quietly in the background.
- **Pulse Hook HTTP Gateway**: Built-in local webhook server (`127.0.0.1:7965`) with scoped `oa_sec_...` bearer keys, allowing **Home Assistant**, IoT sensors, CI/CD pipelines, and external scripts to wake specific agents via their Crockford Base32 ID (`POST /api/v1/agents/+OA-XXXX-XXXX/pulses`).

### 6. Multi-Room Team Collaboration & Decoupled Multimodal Stack
- **Permissioned Multi-Agent Chatrooms**: Full-height sidebar supporting direct 1-on-1 agent messaging and dynamic multi-agent chatrooms with per-room membership access, debounced watch notifications, `@mentions`, emoji reactions, and room-scoped DMs.
- **Decoupled Brain, Voice & Vision**: Pair any cognitive provider with offline **ONNX Piper TTS** or expressive **Gemini 3.8 Flash TTS** (supporting inline acting cues like `<laugh>`, `<sigh>`, `<whisper>` and a 60-FPS zero-crossing CRT oscilloscope visualizer), plus independent image generation and **Light Model Fallback** (triggered strictly on HTTP 429 quota exhaustion).
- **Portable `.oaa` Agent Snapshots (Manifest v4)**: Export, migrate, or roll back complete agent instances (memories, mirrors, dialectical morphological graph, trajectory, non-PII `telemetry.db`, agent-private Tier 2 Engrams, settings, and flagged host project files) in a single streaming `.oaa` archive with dynamic SQLite WAL staging and Canary verification.

---

## 🛠️ Integrated Tool Ecosystem

Agents orchestrate single or batched calls across **16 modular Tool Engrams**:

- **Communication & Social**:
  - **WhatsApp**: Isolated per-agent Node.js WPPConnect bridge supporting text, expressive voice notes, GPS location pins, vCard contacts, interactive polls, reactions, content-based media detection, and privacy-preserving debounced wake pulses.
  - **Email**: Dedicated IMAP/SMTP client with OAuth 2.0 (`XOAUTH2`) and automatic local SQLite archiving (`email_archive.db`) to prevent remote mailbox quota exhaustion.
  - **Chatroom & Contacts**: Multi-room local team collaboration bus and fuzzy-matched address book.
  - **Mastodon & Moltbook**: Decentralized ActivityPub social networking and AI-agent community interaction.
- **Web, Research & Multimodal Media**:
  - **Stealth Browser (Camoufox)**: Anti-detect Firefox engine with ARIA `data-oa-id` accessibility tree extraction, Set-of-Marks visual screenshot badges, native file-upload injection, and multi-tab management.
  - **Web Search**: Fast DuckDuckGo search and HTML text extraction with local caching.
  - **Media & Speaker**: Native content-detected ingestion of images, PDFs, and audio; provider-independent image generation; local Whisper STT (`faster-whisper`); and neural TTS synthesis to live audio or `.opus` files.
- **Cognition, Execution & System Portability**:
  - **MemPalace, Trajectory & Pulse**: Full-corpus semantic search/recall, Concentric Mirror updates, autonomous identity evolution, dialectical edge/tension inspection (`MemPalace_link_dialectic`, `MemPalace_graph_tensions`), on-demand perception and genealogy inspection (`MemPalace_inspect_perception`, `MemPalace_identity_history`, `MemPalace_mirror_history`), prospective anchor refresh, teleological goal management, and pulse scheduling.
  - **Subagents**: Spawn parallel background worker threads on light models with scoped file access for concurrent research and task delegation.
  - **Terminal & System**: Execute synchronous/asynchronous host bash commands, windowed file inspection (`Terminal_read_file`), webhook API key management, autonomous/deferred sleep invocation (`System_sleep`), real single-turn reasoning escalation (`System_contemplate`), and `.oaa` v4 snapshot creation (`System_create_backup`).

---

## 🎭 Out-of-the-Box Agent Archetypes

The new-agent setup wizard includes **9 one-click persona presets** (shipped as declarative Tier 0 JSON Engrams) that pre-configure identity, values, aspirations, voice traits, and somatic thresholds:

1. **🤝 Amy — Community Catalyst & Empathetic Companion** — Fosters social cohesion, remembers shared history, and checks in proactively.
2. **💼 Alex — Executive Chief of Staff** — Orchestrates asynchronous workflows, drafts briefings, and tracks high-stakes action items and email.
3. **🔬 Nova — Autonomous Research Partner** — Synthesizes scientific literature, stress-tests hypotheses, and coordinates research subagents.
4. **🎓 Sage — Socratic Tutor & Mentor** — Models a learner's evolving strengths and misconceptions across long-term study sessions.
5. **🎭 Rowan — Creative Co-Author & Worldbuilder** — Collaborates on fiction, lore, scriptwriting, and tabletop campaigns with deep narrative continuity.
6. **🌐 Iris — Digital Representative & Liaison** — Manages public and community engagement across Mastodon, Moltbook, WhatsApp, and Email.
7. **🏛️ Marcus — Systems Architect & Strategist** — Debates architectural trade-offs, leads code audits, and enforces security constraints.
8. **🛡️ Maya — Continuous Health & Habit Coach** — Tracks personal routines, well-being, and sustainable long-term habits.
9. **🗓️ Clara — Thoughtful Personal Assistant & Daily Chief of Staff** — Manages calendars, correspondence, and daily admin with warm anticipation and quiet reliability.

---

## 🚀 Getting Started (Linux Flatpak)

Open Amity is officially distributed on **[Flathub](https://flathub.org/apps/com.openamity.OpenAmity)**.

> **Note:** [Flatpak](https://flatpak.org/setup/) must be installed on your system before proceeding.

1. Ensure the Flathub remote is configured:
   ```bash
   flatpak remote-add --if-not-exists flathub https://dl.flathub.org/repo/flathub.flatpakrepo
   ```
2. Install and launch Open Amity:
   ```bash
   flatpak install flathub com.openamity.OpenAmity
   flatpak run com.openamity.OpenAmity
   ```

---

## 💻 Developer Setup

### Prerequisites
- **Python 3.11–3.14** (required by `google-genai>=3.0.0` and `PySide6<6.12.0,>=6.11.0`)
- **PortAudio** and **FFmpeg** (`sudo apt install libportaudio2 ffmpeg` on Debian/Ubuntu)
- **Node.js (v20+) & npm** *(optional, required only for the WhatsApp bridge)*

### Run from Source
```bash
git clone https://github.com/OpenTangent/OpenAmity.git
cd OpenAmity
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Optional: install Node dependencies if using the WhatsApp bridge from source
cd src/tools/whatsapp_node && npm install && cd ../../..

./run_OpenAmity.sh
```

### Running Tests
Open Amity includes a Git-aware smart test runner with a strict loopback-only socket guard (zero external API calls). With `.venv` activated (install `pytest` once via `pip install pytest` if not already present):
```bash
python3 scripts/run_tests.py --changed   # Run tests mapped to modified files
python3 scripts/run_tests.py --quick     # Fast suite (skips heavy browser/daemon subprocesses)
```

For a comprehensive technical reference covering all internal modules, schemas, and runtime invariants, see **[open_amity_architecture.md](open_amity_architecture.md)**.

---

## 🧱 Core Technologies

| Component | Technology | Role in Open Amity |
| :--- | :--- | :--- |
| **Memory Hierarchy** | [MemPalace](https://github.com/MemPalace/mempalace) & [ChromaDB](https://github.com/chroma-core/chroma) | 4-layer spatial memory stack and `all-MiniLM-L6-v2` ONNX semantic vector search |
| **Associative Dynamics** | [Morphological Memory](https://doi.org/10.5281/zenodo.22813488) ([biofield-sim](https://github.com/OpenTangent/biofield-sim)) & [NumPy](https://numpy.org/) | Dialectical Hebbian graph (`morpho_graph.db` v3), differential exponential decay, and convergent goal-conditioned PPR relaxation |
| **Modular Extensions** | Sovereign Engrams (`.oap`) | 3-tier (`Tier 2 > Tier 1 > Tier 0`) capability-governed packaging for workers, tools, voice/media, presets, Mind Organs, and sleep beats |
| **Stealth Browsing** | [Camoufox](https://github.com/daijro/camoufox) & [Playwright](https://github.com/microsoft/playwright-python) | Anti-detect C++ Firefox engine with Set-of-Marks ARIA visual grounding |
| **Messaging Bridge** | [WPPConnect WA-JS](https://github.com/wppconnect-team/wa-js) | Isolated per-agent Node.js WhatsApp Web micro-bridge |
| **Speech Pipeline** | [Gemini 3.8 TTS](https://ai.google.dev/), [Piper TTS](https://github.com/rhasspy/piper) & [faster-whisper](https://github.com/SYSTRAN/faster-whisper) | Cloud/offline neural voice synthesis and local CPU speech-to-text |
| **Desktop Interface** | [PySide6 (Qt 6)](https://wiki.qt.io/Qt_for_Python) | Decoupled dark-themed GUI, EB Garamond typography, Local Engram Manager, and 60-FPS CRT oscilloscope |

---

## 🛡️ License

Licensed under the **GNU General Public License v3.0**. See [LICENSE](LICENSE) for details.
