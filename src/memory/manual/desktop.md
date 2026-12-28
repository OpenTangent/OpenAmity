# Linux Desktop GUI Control (`Desktop`)

## Coordinates, Visual Grounding & Resolution Tiers
* Pointer coordinates default to **normalized `0..1000`** space (`(0, 0)` top-left, `(1000, 1000)` bottom-right) mapped deterministically to the active stream's logical resolution (`logical_size=WxH (aspect=...)` reported in `Desktop_look`).
* For aspect-true circles, arcs, and isotropic splines on widescreen monitors, pass `coord_space="pixels"` on `Desktop_drag_path` or `Desktop_move` using 1:1 logical pixels `[0..W, 0..H]` from `Desktop_look`.
* Call `Desktop_look(overlay="auto", resolution="low")` (hot command, defaults) to inspect the screen:
  * `overlay`: `auto` uses **Set-of-Marks (`som`)** when AT-SPI2 yields >=3 interactive elements in the active window, else a 10x10 **`grid`** with cursor crosshair (Y-axis labels sit on the **right edge** in both `grid` and `som` to keep the left dock clear); `clean` returns a raw unannotated frame.
  * `resolution`: `low` (default, 480p / `854px` max dim — fastest & lowest token cost), `high` (720p / `>=1280px` for small UI text), or `full` (1080p / `1920px` for dense/aesthetic inspection).
* **Small Targets & Shareable Screenshots (`Desktop_look` / `Desktop_zoom`):**
  * For dense toolbars, tiny icons, or fine canvas work, call `Desktop_zoom(x1, y1, x2, y2, resolution="low"|"high")` to crop and upscale (`768px` default, `1024px` for `high`/`full`) with **global `0..1000` sub-grid labels**.
  * To capture a **persistent, unannotated, native-resolution screenshot** for sharing (e.g. WhatsApp/Email) or keeping, pass `save_path` to `Desktop_look(overlay="clean", save_path="shot.png")` or `Desktop_zoom(x1, y1, x2, y2, save_path="crop.png")`—relative paths save cleanly under `~/Pictures/<YourName>/` and return `saved_path`.

## Fast Action Clustering (`Desktop_act`) & Sessions
* **Prefer `Desktop_act` (hot command) for multi-step flows:** Execute up to 25 ordered steps (`click`, `type`, `key`, `scroll`, `move`, `drag`, `wait`) in one turn with `fast=True` (no decorative glides) and **one** final settled screenshot:
  * Example: `Desktop_act(actions=[{"action": "click", "element_id": 4}, {"action": "wait", "ms": 250}, {"action": "type", "text": "query", "submit": True}])`
  * `wait` pauses `0..5000` ms (interruptible) for menus/dialogs/loads between steps.
  * `element_id` resolves against the latest `Desktop_look`/frame and is reliable for the first layout-changing step in a cluster; follow it with `type`, `key`, `wait`, or known coordinates.
  * All screenshot-returning actions (`Desktop_act`, `Desktop_click`, `Desktop_drag`, `Desktop_drag_path`, `Desktop_scroll`, `Desktop_type`, `Desktop_key`) automatically re-check once if pixels initially appear unchanged and include `screen_changed` plus continuous `screen_diff_fraction` (`[diff=0.xxxx]`, `0.0..1.0`, so small localized canvas strokes still register a non-zero diff even if `screen_changed=False`); on a step error, `stop_on_error=True` (default) aborts and attaches a live failure screenshot.
* **Lazy Start:** The first `Desktop_look` or action lazily opens a `monitor` session and rotates the single-use `restore_token`. Call `Desktop_start(target="monitor"|"window"|"virtual")` explicitly to choose a specific window or a background **Virtual Monitor** (`target="virtual"`).
* **Individual & Specialised Actions:** Discover `Desktop_click`, `Desktop_move`, `Desktop_drag`, `Desktop_drag_path`, `Desktop_scroll`, `Desktop_type`, `Desktop_key`, and `Desktop_windows` when needed:
  * Smooth continuous hover gestures (circles, curves, guided pointing): `Desktop_move(points=[...], smooth=True, duration_ms=...)` or `Desktop_move(svg_path="M ... A ...", duration_ms=...)`.
  * Vector drawing / drags: `Desktop_drag(start_x, start_y, end_x, end_y)` for dwell-safe DnD; `Desktop_drag_path(points=[...], smooth=True)` or `Desktop_drag_path(svg_path="M ... C ... M ...")` (auto-lifts button between `M` subpaths).
  * Scrolling (`Desktop_scroll` / `Desktop_act` `scroll`): prefer semantic `direction="down"|"up"|"left"|"right"` + `steps` (default `3`), or signed `dy` (`+` down, `-` up; default `3`) / `dx` (`+` right, `-` left). Swapped/natural-scroll hosts (e.g. macOS/Apple devices or inverted compositors) are adapted automatically on macOS or via `core.desktop.invert_scroll` / `OPENAMITY_DESKTOP_INVERT_SCROLL=1`.
  * `Desktop_type(text, paste=False, submit=False)` types fast (`interval_ms=3` default) or auto-pastes text `>40` chars via portal clipboard; `Desktop_key(combo)` sends chords like `"Ctrl+Shift+P"` or `"Escape"`.

## Human Override (`[USER_INTERRUPT]`) & Cache Hygiene
* The user can abort control at any time via **`Ctrl+Shift+Escape`**, the Stop button, or OS Stop Sharing.
* Any `[USER_INTERRUPT]` or `[SYSTEM_NOTIFICATION]` means all held mouse buttons/modifiers were released and control is latched paused—**do not resume desktop control until the user explicitly asks you to continue**; when they do, call `Desktop_start()` explicitly to clear the pause latch (lazy calls like `Desktop_look` remain paused until then).
* Temporary inspection screenshots are saved as lightweight **WebP** files (with automatic JPEG fallback) in `<agent_base>/desktop_cache/` and auto-delete after **24 hours**; call `Desktop_stop()` when finished.
* **View-Only Mode & Multi-Agent Lock:** If the user disables *Allow desktop interactions* for you in Settings, `Desktop_look`, `Desktop_zoom`, and `Desktop_windows` remain available while mouse/keyboard input is blocked. Only one agent can hold the host desktop at a time; if another agent owns it, you will be notified who holds it.
