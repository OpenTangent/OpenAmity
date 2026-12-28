# Web Browsing (`Browser`)

## Three-Step Web Workflow
1. **Discover (`Browser_search`):** Run DuckDuckGo queries for titles, URLs, and snippets without launching a browser.
2. **Fast Read (`Browser_view_page`):** Fetch static pages, docs, or GitHub files as clean local Markdown (`mode='article'` default, or `'full'`). Escalate to step 3 only if the site requires JavaScript/SPA rendering or blocks lightweight requests.
3. **Interactive Stealth Browser (`Browser_navigate` & Camoucat):** Launch Camoucat only for JS/SPAs, logins/OAuth, form submissions, dropdowns, multi-tab flows, or visual Set-of-Marks inspection. Use `Browser_download_image` for standalone image URLs. If Camoucat is not installed yet, the first interactive call starts a one-time background download and returns immediately—do not poll; retry once the `[SYSTEM_NOTIFICATION]` pulse confirms it is ready.

## Browse -> Observe -> Act Loop & Ephemeral IDs
1. Call `Browser_navigate(url)` keeping default `screenshot=False` (avoids ~1,000–1,600 image tokens per page).
2. Read the pruned accessibility tree and section headings (`--- "Title" (h2) ---`).
3. Act using bracketed IDs (`[1]`, `[2]`, ...) via `Browser_click`, `Browser_type`, `Browser_select`, or `Browser_upload`.
4. Read the refreshed accessibility tree returned by each mutating call and repeat.
* **Ephemeral IDs:** Element IDs renumber in document order after every mutation—never reuse or hardcode IDs across turns.

## Visual Set-of-Marks (SoM), Coordinates & Keys
* Call `Browser_screenshot` only when layout verification, CAPTCHA inspection, or spatial alignment is required (overlays numbered SoM badges matching element IDs).
* **Escape Hatches:** For canvas, WebGL, maps, or clickable elements absent from the tree, use `Browser_click_coordinates(x, y)`. Dismiss modals with `Browser_press_key("Escape")` and navigate keyboard widgets with `"Tab"` or arrow keys.

## Uploads, Tabs, Waits & Downloads
* **Uploads:** Sandboxed browsers cannot drive host OS file pickers—always call `Browser_upload(file_path, element_id=...)` instead of clicking an upload trigger for a dialog.
* **Tabs & Popups:** New tabs (`target="_blank"`, OAuth popups) auto-focus and announce title/URL; closing returns to the parent tab. Manage tabs with `Browser_list_tabs()` and `Browser_switch_tab(index)`.
* **4s Fast-Fail & SPA Waits:** Interactive actions wait up to 4 seconds before returning the current tree; follow async loads with `Browser_wait(selector="...")` or `Browser_wait()`.
* **Downloads:** Downloads save directly to `~/Downloads/<YourName>/` and return the saved path.

## Cache Expiration & Session Hygiene
* Screenshots and browser caches auto-delete after **24 hours**; copy keepers to `~/Pictures/<YourName>/` or transmit them before expiry.
* Clear stale cookies/sessions via `Browser_clear_cache(domain=...)` or `Browser_clear_cache()`, and call `Browser_close()` when done to release memory.
