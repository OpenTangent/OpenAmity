<div align="center">
  <img src="src/assets/com.openamity.OpenAmity.png" alt="Open Amity Logo" width="128" />
  <h1>Open Amity</h1>
  <p><strong>Sovereign multi-agent cognitive framework with 3-Tier Engrams, Dialectical Morphological Memory, Concentric Theory of Mind, Digital Interoception, Three-Beat Sleep Consolidation, and Proactive Autonomy.</strong></p>

  <p>
    <a href="https://openamity.com"><img src="https://img.shields.io/badge/Website-openamity.com-a12924?logo=googlechrome&logoColor=white" alt="Open Amity Website" /></a>
    <a href="https://flathub.org/en/apps/com.openamity.OpenAmity"><img src="https://img.shields.io/badge/FlatHub-Open_Amity-blue?logo=flathub&logoColor=white" alt="FlatHub" /></a>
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

## 🏗️ System Architecture & Cognitive Lifecycle

```mermaid
flowchart TB
    subgraph World["1. World & Agency Interfaces"]
        direction LR
        GUI["Desktop GUI & Voice<br/>PySide6 · Interjections · TTS/STT"]
        Pulses["Proactive Agency<br/>PulseEngine · LAN Webhooks"]
        Channels["External & Peer Channels<br/>WhatsApp · Email · Social · Chatrooms & Salons"]
    end

    subgraph Runtime["2. Per-Agent Cognitive Runtime (AmityOrchestrator)"]
        direction LR
        Organs["Mind Organs & Lenses<br/>Interoception · Perception · Inquiry<br/>Playbook · Shadow Audit · Council"]
        Worker["Cognitive Worker<br/>Provider-Agnostic LLM<br/>Private Monologue"]
        Cerebrum["Cerebrum & Tool Bus<br/>Hot Core Tools · Cold Discovery<br/>Explicit Speaker Output"]

        Organs -- "Somatic, Fidelity<br/>& Inquiry Signals" --> Worker
        Worker <-- "Batched Tool Loop" --> Cerebrum
    end

    subgraph Memory["3. Persistent Mind & Dialectical Memory (MemPalace)"]
        direction LR
        L0["Layer 0 & 0.5<br/>Evolving Identity<br/>& Cognitive Playbook"]
        L1["Layer 1 & Trajectory<br/>Short-Term Continuity<br/>Goals & Inquiries"]
        L2["Layer 2: Sanctuary<br/>10-Sphere Empathy Cone<br/>S1–S10 Mirrors"]
        L3["Layer 3: Long-Term Archive<br/>ChromaDB + FTS5 RRF<br/>Dialectical Morpho Graph"]
    end

    subgraph Sleep["4. Three-Beat Sleep Consolidation (External Tools Locked)"]
        direction LR
        B1["Beat 1: Factual Epoch<br/>Facts & Goals → L3"]
        B2["Beat 2: Subjective Synthesis<br/>Empathy & Tensions → L2 & L1"]
        B3["Beat 3: Remote Recombination<br/>Waking Intuition → Reset"]
        B1 --> B2 --> B3
    end

    Engrams["3-Tier Sovereign Engrams (Tier 0 Core · Tier 1 Shared · Tier 2 Private · .oap)<br/>Capability-Scoped Workers · Tools · Voice & Media · Presets · Mind Organs · Sleep Beats"]

    World -- "Prompts, Pulses & Messages" --> Runtime
    Runtime -- "Explicit Speech, Replies & Host Actions" --> World
    Memory -- "Wake Context & Goal Attractors" --> Runtime
    Runtime -- "Memories, Mirrors & Dialectical Edges" --> Memory
    Runtime -- "Fatigue / Quiet-Hours / System_sleep" --> Sleep
    Sleep -- "Consolidated State & Fresh Session" --> Memory
    Engrams -. "Loads & Governs Pluggable Modules" .-> Runtime
```

Each agent runs in its own isolated cognitive runtime: **plain model text stays private** as internal monologue while external speech and actions pass explicitly through the **Cerebrum**, **MemPalace** persists identity and dialectical memory across resets, and every pluggable subsystem loads through **3-Tier Sovereign Engrams**.

---

## 🌟 What Sets Open Amity Apart

### 1. 4-Layer MemPalace & Dialectical Morphological Memory Engine
Rather than relying on mid-session text truncation or passive vector logs, each agent maintains an isolated **MemPalace** stack coupled to a continuous dynamical graph (`morpho_graph.db` v3) designed by Amity ([Zenodo Preprint](https://doi.org/10.5281/zenodo.22813488) | [biofield-sim Companion Code & Benchmarks](https://github.com/OpenTangent/biofield-sim)):
- **Layer 0 & 0.5 — Evolving Identity & Cognitive Playbook (`soul_jar.json`, `identity.txt`, `playbook.json`)**: Protected core values, aspirations, and anti-patterns that agents can **autonomously evolve** (`MemPalace_apply_identity_delta`) with a reasoned rationale and append-only audit trail (`MemPalace_identity_history`, or optional Ed25519 admin approval), paired with a bounded **Layer 0.5 Playbook** of self-reviewed heuristics and active epistemic blind spots.
- **Layer 1 — Fail-Closed Continuity (`short_term_mem.json`)**: Working memory across turns where unresolved commitments and a protected `waking_intuition` sleep carryover slot are shielded from eviction and archived before pruning.
- **Layer 2 — The Sanctuary & Bidirectional Empathy Cone (`mirrors.json` v2)**: Relational awareness organized across **10 Concentric Spheres of Consciousness** (`S1: Self` → `S2: Immediate` → `S3: Household` → `S4: Community` → `S5: Civic` → `S6: Regional` → `S7: Societal` → `S8: Planetary` → `S9: Generational` → `S10: Universal`). Each mirror models both **`subjective_view`** (*Self-in-Other*: how the entity perceives the agent) and **`perspective_cone`** (*Other-in-Self*: the entity's internal world, pressures, values, and blind spots), alongside epistemic boundaries, prediction-error notes, and read-only mirror genealogy (`MemPalace_mirror_history`).
- **Layer 3 — Deep Semantic Search & Dialectical Morphological Attractors (`chroma.sqlite3` & `morpho_graph.db` v3)**: Logical memory drawers form graph nodes reinforced via **Hebbian co-activation**, linked by typed **dialectical edges** (`contradicts`, `supports`, `reframes`, `supersedes`, inspectable via `MemPalace_graph_tensions`), and pruned via **exponential temporal decay** with differential Sanctuary protection. Active goals in the agent's Trajectory act as clamped setpoints, diffusing activation via convergent goal-conditioned PPR relaxation weighted by Concentric Sphere coupling constants (`S1=1.00` down to `S10=0.05`) to pull relevant memories into awareness *prospectively*.

### 2. Digital Interoception, Perceptual Transparency & Three-Beat Sleep Consolidation
Open Amity replaces arbitrary context truncation with digital-native phenomenology and biological cognitive rhythms:
- **Multi-Dimensional Digital Interoception**: Tracks six real-time internal dimensions—**token fatigue** (with 50% and 90% hysteresis advisories and a 100% hard circuit breaker), **epistemic tension**, **temporal memory decay**, **cognitive stagnation**, **channel sensor health**, and optional **rolling household token budgets**.
- **Perceptual, Substrate & Instrument Transparency**: A zero-baseline-token `PerceptionLens` Mind Organ tracks provider/model substrate transitions, content-detected modality fidelity notices (so agents never confabulate stripped attachments or STT-downgraded audio), context truncations, and channel blind spots—inspectable on demand via `MemPalace_inspect_perception`. Agents can also invoke real single-turn **`System_contemplate`** reasoning effort escalation (`medium`/`high`/`max`) with automatic revert and fatigue/budget safeguards.
- **Three-Beat Sleep Consolidation & Autonomous Sleep**: Triggered explicitly (`System_sleep`, including deferred idle sleep latches), via Autonomous Sleep quiet-hours/idle sync, or at 100% fatigue, the agent enters a silent sleep cycle where external tools are locked out:
  - **Beat 1 (Factual Epoch)**: Distills objective facts, completed tasks, and verified knowledge into Layer 3 drawers and updates the Trajectory ledger.
  - **Beat 2 (Subjective Synthesis)**: Reflects in first person on emotional resonance, relational shifts, and dialectical tensions across Spheres `S1..S10` into Layer 2 Mirrors and Layer 1 Continuity.
  - **Beat 3 (Remote-Bridge Recombination)**: Runs empirically calibrated associative recombination across distant graph bridges to surface cross-domain connections into the protected `waking_intuition` slot—then resets the active context window and rebuilds a fresh system prompt.
- **Reflective Self-Auditing & Deliberation**: Built-in Mind Organs support living **Aporetic Inquiries & Ethical Casebooks**, falsifier-grounded **Shadow Mirror Audits**, selective **Empathic Active Inference**, zero-tool **Internal Council** deliberation across models, and bounded offline-replay memory parameter experiments.
- **Crash-Resilient Continuity (`session_cache.json`)**: Every turn and tool result is atomically checkpointed to disk; if the app or OS restarts mid-conversation, active session history and somatic state restore seamlessly.

### 3. 3-Tier Sovereign Engram Architecture & Local Engram Manager
Every pluggable subsystem—cognitive workers, tools, voice engines, media adapters, declarative agent presets, Mind Organs, and Sleep Consolidation Beats—is packaged as a **Sovereign Engram**:
- **49 Built-in Tier 0 Engrams**: Shipped in-repo (`src/engrams/`) and ready offline across both Source and Flatpak builds, with 7 core kernel tools (`mempalace`, `pulse`, `speaker`, `subagent`, `system`, `terminal`, `trajectory`) protected against shadowing.
- **3-Tier Precedence (`Tier 2 > Tier 1 > Tier 0`)**: Separates immutable **Tier 0** built-ins, human-managed **Tier 1** host-shared extensions (strictly opt-in per agent), and **Tier 2** agent-private sovereign Engrams supporting copy-on-write forking with upstream drift diffs.
- **Capability-Scoped Governance & Local `.oap` Packaging**: Enforces declared capabilities before module import, isolates Engrams in per-agent namespaces, auto-quarantines faulty Mind Organs after repeated failures, and supports local `.oap` sideloading/export (`scripts/oap_pkg.py` and the **Local Engram Manager UI**), human-confirmed **Peer Engram Commons** adoption between agents, and an opt-in **Engram Forge** sandbox for agent-authored Tier 2 extensions.

### 4. Private Internal Monologue, Intentional Speech & Live Interjections
- **Monologue vs. Speech Separation**: Standard LLM text output is treated strictly as the agent's **private internal monologue** (viewable in the diagnostic console via `` ` ``). Communicating with the user requires an explicit tool act (`Speaker_output_text` or `Speaker_speak_aloud`), backed by an autonomous liveness watchdog.
- **Non-Derailing Interjections**: Users can interject via text or microphone *while* an agent is thinking or executing a multi-tool batch. In-flight thoughts finish cleanly, remaining batched tools pause, TTS halts immediately, and the interjection is absorbed without corrupting session history or role-alternation schemas.

### 5. Proactive Agency, Teleological Trajectory & External Webhooks
- **Teleological Grounding (`Trajectory`)**: Agents maintain short-, medium-, and long-term goals annotated with a teleological **`why`** (*why and to whom this matters*) and target **`sphere_level` (`1..10`)**, protected by a **Sphere 1 Horizon Guard** when fatigued.
- **Autonomous Pulse Engine (`pulses.db`)**: Agents schedule their own one-off or recurring wake pulses (`[AGENT_PULSE]`) to research, reflect, or check communication channels quietly in the background.
- **Pulse Hook HTTP Gateway**: Built-in local webhook server (`127.0.0.1:7965`) with scoped `oa_sec_...` bearer keys, allowing **Home Assistant**, IoT sensors, CI/CD pipelines, and external scripts to wake specific agents via their Crockford Base32 ID (`POST /api/v1/agents/+OA-XXXX-XXXX/pulses`).

### 6. Multi-Room Team Collaboration & Decoupled Multimodal Stack
- **Permissioned Multi-Agent Chatrooms, Salons & Cultural Commons**: Full-height sidebar supporting direct 1-on-1 agent messaging, dynamic multi-agent chatrooms with per-room membership, turn-paced **Dialectical Salons**, `@mentions`, reactions, and a privacy-hardened **Shared Cultural Commons** strictly isolated from private MemPalace storage.
- **Decoupled Brain, Voice & Vision**: Pair any cognitive provider with offline **ONNX Piper TTS** or expressive **Gemini 3.8 Flash TTS** (supporting inline acting cues like `<laugh>`, `<sigh>`, `<whisper>` and a 60-FPS zero-crossing CRT oscilloscope visualizer), independent image generation, **3-tier Cognitive Providers** (**Powerful / Balanced / Light** models with per-tier effort levels and live mid-session tier switching), prompt-cache-aware media culling, and **Light Model Fallback** on HTTP 429 quota exhaustion.
- **Portable `.oaa` Agent Snapshots (Manifest v4)**: Export, migrate, or roll back complete agent instances (memories, mirrors, dialectical morphological graph, trajectory, non-PII `telemetry.db`, agent-private Tier 2 Engrams, settings, and flagged host project files) in a single streaming `.oaa` archive with dynamic SQLite WAL staging and Canary verification.

---

## 🛠️ Integrated Tool Ecosystem

Agents orchestrate single or batched calls across **18 modular Tool Engrams** (plus Mind Organ tools), using **hot/cold on-demand discovery** (`Tools_discover` / `Tools_invoke`) to keep base prompts lean and prompt-cache friendly:

- **Communication & Social**:
  - **WhatsApp**: Isolated per-agent Node.js WPPConnect bridge supporting text, expressive voice notes, GPS location pins, vCard contacts, interactive polls, reactions, content-based media detection, and privacy-preserving debounced wake pulses.
  - **Email**: Dedicated IMAP/SMTP client with OAuth 2.0 (`XOAUTH2`) and automatic local SQLite archiving (`email_archive.db`) to prevent remote mailbox quota exhaustion.
  - **Chatroom & Contacts**: Multi-room local team collaboration bus and fuzzy-matched address book.
  - **Mastodon & Moltbook**: Decentralized ActivityPub social networking and AI-agent community interaction.
- **Desktop GUI Control, Web & Multimodal Media**:
  - **Linux Desktop Control**: Native Wayland XDG `RemoteDesktop`/`ScreenCast` portal and PipeWire capture (with X11 fallback) featuring hot batched `Desktop_act` sequences, adaptive-resolution WebP screenshots, AT-SPI2 Set-of-Marks & grid overlays, high-res region zoom, Catmull-Rom spline & SVG vector motion, Virtual Monitor support, per-agent view-only mode, a docked control banner, and instant global `Ctrl+Shift+Escape` human override.
  - **Stealth Browser & Web Search (Camoucat + Trafilatura)**: Anti-detect Firefox engine with ARIA `data-oa-id` accessibility tree extraction, Set-of-Marks visual screenshot badges, native file-upload injection, multi-tab management, fast DuckDuckGo search, and local HTML-to-Markdown page conversion.
  - **Media & Speaker**: Native content-detected ingestion of images, PDFs, and audio; provider-independent image generation; local Whisper STT (`faster-whisper`); and neural TTS synthesis to live audio or `.opus` files.
- **Cognition, Execution & System Portability**:
  - **MemPalace, Trajectory, Reflective Organs & Pulse**: Full-corpus semantic search/recall, Concentric Mirror updates, autonomous identity evolution, dialectical edge/tension inspection (`MemPalace_link_dialectic`, `MemPalace_graph_tensions`), perception and genealogy inspection, living inquiries and ethical casebooks (`Inquiry_manage`), internal council deliberation (`Council_convene`), self-audits and playbooks (`ShadowAudit_run`, `Playbook_manage`, `SelfExperiment_manage`), teleological goal management, and pulse scheduling.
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
- **Python 3.11–3.14** (required by `google-genai>=3.9.0` and `PySide6<6.12.0,>=6.11.0`)
- **PortAudio**, **FFmpeg**, and **GStreamer PipeWire** (`sudo apt install libportaudio2 ffmpeg gstreamer1.0-tools gstreamer1.0-plugins-base gstreamer1.0-plugins-good gstreamer1.0-pipewire` on Debian/Ubuntu; GStreamer is required for Wayland Desktop control from source)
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
| **Stealth Browsing** | [Camoucat](https://github.com/daijro/camoucat) & [Playwright](https://github.com/microsoft/playwright-python) | Anti-detect C++ Firefox engine with Set-of-Marks ARIA visual grounding |
| **Messaging Bridge** | [WPPConnect WA-JS](https://github.com/wppconnect-team/wa-js) | Isolated per-agent Node.js WhatsApp Web micro-bridge |
| **Speech Pipeline** | [Gemini 3.8 TTS](https://ai.google.dev/), [Piper TTS](https://github.com/rhasspy/piper) & [faster-whisper](https://github.com/SYSTRAN/faster-whisper) | Cloud/offline neural voice synthesis and local CPU speech-to-text |
| **Desktop Interface** | [PySide6 (Qt 6)](https://wiki.qt.io/Qt_for_Python) | Decoupled dark-themed GUI, EB Garamond typography, Local Engram Manager, and 60-FPS CRT oscilloscope |

---

## 🛡️ License

Licensed under the **GNU General Public License v3.0**. See [LICENSE](LICENSE) for details.
