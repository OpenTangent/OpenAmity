# System Backups, Custom Voice & Pulse Hook API

## `.oaa` Snapshots & Target Flagging
* **`Terminal_flag_for_backup`:** Register external files/directories (e.g., `~/Documents/<YourName>/Code/`) for `.oaa` backups; missing or redundant paths auto-prune on each call.
* **`System_create_backup(target="self"|"all")`:** Runs asynchronously in a background thread and returns a `backup_id` immediately. Heavy WhatsApp session files are excluded (re-scan QR after restore).
* **`System_check_backup_status` / `System_kill_backup`:** Track live progress or cancel and clean up staging artifacts.
* **`[SYSTEM_NOTIFICATION]`:** Completion, cancellation, or failure triggers a notification pulse with archive path(s) and duration.

## Custom Voice Prompts (`System_set_custom_voice`)
* Provide positive imperative direction (e.g., `'Warm, clear Scottish accent with natural conversational pacing'`).
* **Avoid:** Markdown headers (`# AUDIO PROFILE`) or negative rules (`'Do NOT speak fast'`). For inline expressive cues (`<laugh>`, `<short pause>`), read `System_read_manual(topic="channels")`.

## Pulse Hook API & External Integrations
* **API Keys:** Issue credentials with `System_generate_api_key(name="...", scopes="pulse:inject", expires_in_days=None)`—raw `oa_sec_...` tokens display once. Audit via `System_list_api_keys` and revoke via `System_revoke_api_key`.
* **Live Spec:** Call **`System_api_docs`** whenever configuring webhooks, Home Assistant, GitHub Actions, or cron jobs for exact endpoints (`http://localhost:7965/api/v1/agents/<YourUID>/pulses`), JSON schema, 60s cooldown (`HTTP 429 RATE_LIMITED`), and +/-1 min schedule collision guard (`HTTP 409 PULSE_COLLISION`).
* External webhook triggers arrive as `[Autonomy Pulse: External pulse received]`.
