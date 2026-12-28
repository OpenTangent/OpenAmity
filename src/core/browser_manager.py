import asyncio
import importlib
import importlib.util
import json
import os
import random
import re
import shutil
import logging
import sys
import tempfile
import threading
import time
import datetime
from pathlib import Path
from typing import Optional, Dict, Any, List, Tuple, Union
from urllib.parse import urlparse
from PIL import Image

from config import paths
from core.web_markdown import _validate_url

logger = logging.getLogger("core.BrowserManager")

# DOM extraction & ARIA pruning script executed inside the browser page
DOM_SCANNER_SCRIPT = r"""() => {
    // Remove any previous Open Amity IDs
    document.querySelectorAll('[data-oa-id]').forEach(el => el.removeAttribute('data-oa-id'));

    const elements = [];
    let currentId = 1;

    // Selector targeting semantic headings, interactive controls, accessible roles, contenteditable, and file inputs
    const selector = [
        'h1', 'h2', 'h3', 'h4', 'h5', 'h6',
        'a[href]', 'button', 'input', 'select', 'textarea',
        '[contenteditable="true"]', '[contenteditable=""]', '[role="textbox"]',
        '[role="button"]', '[role="link"]', '[role="checkbox"]', '[role="radio"]',
        '[role="menuitem"]', '[role="tab"]', '[role="combobox"]', '[role="switch"]',
        '[onclick]', '[tabindex]:not([tabindex="-1"])'
    ].join(', ');

    const candidates = Array.from(document.querySelectorAll(selector));
    const viewportHeight = window.innerHeight;
    const viewportWidth = window.innerWidth;

    for (const el of candidates) {
        const tagName = el.tagName.toLowerCase();
        const isHeading = /^h[1-6]$/.test(tagName);
        const isFileInput = (tagName === 'input' && el.type === 'file');

        const style = window.getComputedStyle(el);

        // File inputs can be styled with display:none or opacity:0 while triggered via label/button;
        // retain them so the agent can target them directly with Browser_upload.
        if (!isFileInput) {
            if (style.display === 'none' || style.visibility === 'hidden' || el.getAttribute('aria-hidden') === 'true') {
                continue;
            }

            const rect = el.getBoundingClientRect();
            if (rect.width === 0 || rect.height === 0) continue;

            // Viewport-aware filtering: retain elements with a 100px boundary margin
            if (rect.bottom < -100 || rect.top > viewportHeight + 100 ||
                rect.right < -100 || rect.left > viewportWidth + 100) {
                continue;
            }
        }

        let role = el.getAttribute('role') || tagName;
        if (role === 'a') role = 'link';

        // Extract accessible name
        let name = el.getAttribute('aria-label') ||
                   el.getAttribute('placeholder') ||
                   el.getAttribute('title') ||
                   el.innerText ||
                   el.value || '';

        if (isFileInput && !name) {
            name = el.getAttribute('name') || el.id || 'Choose file';
        }

        name = name.trim().replace(/\s+/g, ' ');
        if (name.length > 80) {
            name = name.substring(0, 77) + '...';
        }

        if (isHeading) {
            const level = parseInt(tagName.charAt(1), 10);
            elements.push({
                is_heading: true,
                level: level,
                name: name
            });
        } else {
            const elemId = currentId++;
            el.setAttribute('data-oa-id', elemId.toString());

            let extras = [];
            if (document.activeElement === el) extras.push('focused');
            if (el.disabled) extras.push('disabled');
            if (el.checked) extras.push('checked');
            if (el.getAttribute('placeholder') && !el.value) extras.push('placeholder');

            const rect = el.getBoundingClientRect();
            elements.push({
                is_heading: false,
                id: elemId,
                role: role,
                name: name,
                type: el.type || null,
                extra: extras.join(' '),
                rect: {
                    x: Math.round(rect.x),
                    y: Math.round(rect.y),
                    width: Math.round(rect.width),
                    height: Math.round(rect.height)
                }
            });
        }
    }
    return elements;
}"""

# Set-of-Marks overlay injection script
SOM_OVERLAY_SCRIPT = r"""() => {
    let overlay = document.getElementById('oa-som-overlay');
    if (!overlay) {
        overlay = document.createElement('div');
        overlay.id = 'oa-som-overlay';
        overlay.style.position = 'absolute';
        overlay.style.top = '0';
        overlay.style.left = '0';
        overlay.style.width = '100%';
        overlay.style.height = '100%';
        overlay.style.pointerEvents = 'none';
        overlay.style.zIndex = '2147483647';
        document.body.appendChild(overlay);
    }
    overlay.innerHTML = '';

    const elements = document.querySelectorAll('[data-oa-id]');
    elements.forEach(el => {
        const id = el.getAttribute('data-oa-id');
        const rect = el.getBoundingClientRect();
        if (rect.width === 0 || rect.height === 0) return;

        const box = document.createElement('div');
        box.style.position = 'absolute';
        box.style.left = (window.scrollX + rect.left) + 'px';
        box.style.top = (window.scrollY + rect.top) + 'px';
        box.style.width = rect.width + 'px';
        box.style.height = rect.height + 'px';
        box.style.border = '2px solid #e63946';
        box.style.boxSizing = 'border-box';
        box.style.pointerEvents = 'none';

        const badge = document.createElement('span');
        badge.innerText = id;
        badge.style.position = 'absolute';
        badge.style.left = '-2px';
        badge.style.top = '-18px';
        badge.style.backgroundColor = '#e63946';
        badge.style.color = '#ffffff';
        badge.style.fontSize = '11px';
        badge.style.fontWeight = 'bold';
        badge.style.padding = '0 4px';
        badge.style.borderRadius = '2px';
        badge.style.lineHeight = '15px';
        badge.style.fontFamily = 'monospace';

        box.appendChild(badge);
        overlay.appendChild(box);
    });
}"""

# Markdown text extraction script for JS-rendered DOM
DOM_MARKDOWN_SCRIPT = r"""() => {
    function nodeToMd(node) {
        if (!node) return '';
        if (node.nodeType === Node.TEXT_NODE) {
            return node.textContent.replace(/\s+/g, ' ');
        }
        if (node.nodeType !== Node.ELEMENT_NODE) return '';

        const tag = node.tagName.toLowerCase();
        const style = window.getComputedStyle(node);
        if (style.display === 'none' || style.visibility === 'hidden') return '';

        let inner = Array.from(node.childNodes).map(nodeToMd).join('');

        switch (tag) {
            case 'h1': return '\n\n# ' + inner.trim() + '\n\n';
            case 'h2': return '\n\n## ' + inner.trim() + '\n\n';
            case 'h3': return '\n\n### ' + inner.trim() + '\n\n';
            case 'h4': return '\n\n#### ' + inner.trim() + '\n\n';
            case 'h5': return '\n\n##### ' + inner.trim() + '\n\n';
            case 'h6': return '\n\n###### ' + inner.trim() + '\n\n';
            case 'p': return '\n\n' + inner.trim() + '\n\n';
            case 'br': return '\n';
            case 'hr': return '\n\n---\n\n';
            case 'a': {
                const href = node.getAttribute('href');
                const text = inner.trim();
                return href && text ? '[' + text + '](' + href + ')' : text;
            }
            case 'b':
            case 'strong': return '**' + inner.trim() + '**';
            case 'i':
            case 'em': return '*' + inner.trim() + '*';
            case 'code': return '`' + inner.trim() + '`';
            case 'pre': return '\n\n```\n' + node.innerText + '\n```\n\n';
            case 'li': return '\n- ' + inner.trim();
            case 'ul':
            case 'ol': return '\n' + inner + '\n';
            case 'script':
            case 'style':
            case 'noscript':
            case 'svg': return '';
            default: return inner;
        }
    }
    const md = nodeToMd(document.body);
    return md.replace(/\n{3,}/g, '\n\n').trim();
}"""

# Auto-dismiss cookie banners script
COOKIE_DISMISS_SCRIPT = r"""() => {
    const patterns = /^(accept\s*all|agree|allow\s*all|allow|accept|i\s*agree|ok|got\s*it|enable\s*all)$/i;
    const candidates = Array.from(document.querySelectorAll('button, a, [role="button"], input[type="button"], input[type="submit"]'));
    for (const btn of candidates) {
        const text = (btn.innerText || btn.value || btn.getAttribute('aria-label') || '').trim();
        if (patterns.test(text)) {
            const style = window.getComputedStyle(btn);
            if (style.display !== 'none' && style.visibility !== 'hidden') {
                try {
                    btn.click();
                    return true;
                } catch (e) {}
            }
        }
    }
    return false;
}"""


def _prune_non_linux_fonts(active_dir: Optional[Union[os.PathLike, str]]) -> List[str]:
    """Prunes macOS/Windows-only font directories from a Camoucat install on Linux.

    Supports both Camoucat's deduplicated ``fonts/groups.json`` layout (removes any
    group not listed in ``readBy.lin``, e.g. ``M``, ``MW``, ``W`` — saving ~1.18 GB)
    and legacy ``fonts/macos`` + ``fonts/windows`` directories. Returns names removed.
    """
    if not active_dir:
        return []
    fonts_dir = os.path.join(str(active_dir), "fonts")
    if not os.path.isdir(fonts_dir):
        return []

    to_remove: List[str] = []
    groups_path = os.path.join(fonts_dir, "groups.json")
    if os.path.isfile(groups_path):
        try:
            with open(groups_path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            all_groups = data.get("groups", [])
            lin_groups = set(data.get("readBy", {}).get("lin", []))
            if isinstance(all_groups, list) and lin_groups:
                for g in all_groups:
                    if isinstance(g, str) and g not in lin_groups and os.sep not in g:
                        to_remove.append(g)
        except Exception as e:
            logger.debug(f"BrowserManager: Could not parse Camoucat fonts/groups.json: {e}")

    for legacy in ("macos", "windows"):
        if legacy not in to_remove:
            to_remove.append(legacy)

    removed: List[str] = []
    for sub in to_remove:
        fpath = os.path.join(fonts_dir, sub)
        if os.path.isdir(fpath):
            try:
                shutil.rmtree(fpath, ignore_errors=True)
                if not os.path.exists(fpath):
                    removed.append(sub)
            except Exception:
                pass
    if removed:
        logger.info(f"BrowserManager: Pruned non-Linux Camoucat font groups: {removed}")
    return removed


def _is_running_in_flatpak() -> bool:
    """Returns True when running inside a Flatpak sandbox."""
    return bool(os.environ.get("FLATPAK_ID")) or os.path.exists("/.flatpak-info")


def _get_default_fpgen_data_dir() -> Optional[Path]:
    """Resolves fpgen's package-local data directory without importing fpgen."""
    spec = importlib.util.find_spec("fpgen")
    if spec is None or spec.origin is None:
        return None
    return Path(spec.origin).parent / "data"


def _is_dir_writable(path: Path) -> bool:
    """Checks whether `path` (or its nearest existing ancestor) is genuinely writable.

    Uses both `os.statvfs` (`ST_RDONLY`) and a real temporary file creation probe
    because Flatpak read-only bind mounts can fool `os.access(..., os.W_OK)` and
    still fail with `EROFS` on write.
    """
    probe_dir = path
    while not probe_dir.exists():
        parent = probe_dir.parent
        if parent == probe_dir:
            return False
        probe_dir = parent

    if not probe_dir.is_dir():
        return False

    if hasattr(os, "statvfs") and hasattr(os, "ST_RDONLY"):
        try:
            if os.statvfs(probe_dir).f_flag & os.ST_RDONLY:
                return False
        except OSError:
            return False

    try:
        with tempfile.NamedTemporaryFile(
            dir=str(probe_dir),
            prefix=".oa_fpgen_rw_probe_",
            delete=True,
        ):
            return True
    except OSError:
        return False


def _should_redirect_fpgen_data_dir() -> bool:
    """Returns True when fpgen model storage must be redirected to a writable cache dir."""
    if os.environ.get("CAMOUCAT_FPGEN_DATA", "").strip() or os.environ.get("CAMOUFOX_FPGEN_DATA", "").strip():
        return True
    if _is_running_in_flatpak():
        return True
    default_dir = _get_default_fpgen_data_dir()
    if default_dir is not None and not _is_dir_writable(default_dir):
        return True
    return False


def _import_fpgen_model() -> Any:
    """Imports fpgen_model from camoucore (camoucat>=0.5.11) or camoucat."""
    try:
        import camoucore.fpgen_model as fpgen_model
        return fpgen_model
    except ImportError:
        import camoucat.fpgen_model as fpgen_model
        return fpgen_model


def _is_fpgen_redirected_and_ready(fpgen_model: Any, target_path: Path) -> bool:
    """Returns True when camoucore/camoucat fpgen_model and fpgen.* are already bound to target_path."""
    if not getattr(fpgen_model, "_ready", False):
        return False
    try:
        if fpgen_model.fpgen_data_dir() != target_path:
            return False
    except Exception:
        return False

    required_modules = (
        "fpgen",
        "fpgen.pkgman",
        "fpgen.unpacker",
        "fpgen.utils",
        "fpgen.trace",
        "fpgen.generator",
    )
    if not all(name in sys.modules for name in required_modules):
        return False

    fpgen_mod = sys.modules["fpgen"]
    fpgen_pkgman = sys.modules["fpgen.pkgman"]
    fpgen_unpacker = sys.modules["fpgen.unpacker"]
    fpgen_utils = sys.modules["fpgen.utils"]
    fpgen_trace = sys.modules["fpgen.trace"]
    fpgen_generator = sys.modules["fpgen.generator"]

    network = getattr(fpgen_utils, "NETWORK", None)
    if network is None:
        return False
    if getattr(fpgen_pkgman, "DATA_DIR", None) != target_path:
        return False
    if getattr(fpgen_unpacker, "VALUES_DATA", None) != target_path / "values.dat":
        return False
    if getattr(fpgen_unpacker, "VALUE_PAIRS", None) is None:
        return False
    if getattr(fpgen_trace, "NETWORK", None) is not network:
        return False
    if getattr(fpgen_generator, "NETWORK", None) is not network:
        return False
    if getattr(fpgen_mod, "__network__", None) is not network:
        return False

    stamp_file = target_path / fpgen_model.STAMP
    if not stamp_file.is_file():
        return False
    return all((target_path / name).is_file() for name in fpgen_model.PIN.get("file_sha256", ()))


def ensure_writable_fpgen_data_dir(
    target_dir: Optional[Union[os.PathLike, str]] = None,
    *,
    force: bool = False,
) -> Optional[Path]:
    """Redirects Camoucat's pinned fpgen model and fpgen runtime loaders to a writable directory.

    Inside Flatpak (or any read-only site-packages installation), ``fpgen/data`` is
    read-only, causing ``camoucore.fpgen_model.ensure_fpgen_model()`` and
    ``fpgen.pkgman.assert_downloaded()`` to fail with ``EROFS`` / ``PermissionError``.

    Thread-safe, cross-process-safe (``fcntl.flock`` when available), and idempotent.
    Returns the resolved writable ``Path`` when redirected, or ``None`` if no
    redirection was needed.
    """
    if target_dir is None and not force and not _should_redirect_fpgen_data_dir():
        return None

    resolved_target = target_dir if target_dir is not None else paths.get_fpgen_data_dir()
    target_path = Path(resolved_target).expanduser()

    try:
        import fcntl
    except ImportError:
        fcntl = None

    cache_dir = paths.get_app_cache_dir()
    try:
        os.makedirs(cache_dir, exist_ok=True)
        lock_path = os.path.join(cache_dir, ".camoucat_fpgen.lock")
    except OSError:
        target_path.mkdir(parents=True, exist_ok=True)
        lock_path = str(target_path / ".camoucat_fpgen.lock")

    with BrowserManager._camoucat_download_lock:
        lock_fd = None
        try:
            if fcntl is not None:
                try:
                    lock_fd = open(lock_path, "w")
                    fcntl.flock(lock_fd.fileno(), fcntl.LOCK_EX)
                except OSError as lock_err:
                    logger.debug(
                        f"BrowserManager: Could not acquire fpgen file lock at {lock_path}: {lock_err}"
                    )
                    if lock_fd is not None:
                        try:
                            lock_fd.close()
                        except Exception:
                            pass
                        lock_fd = None

            fpgen_model = _import_fpgen_model()

            if not force and _is_fpgen_redirected_and_ready(fpgen_model, target_path):
                return target_path

            target_path.mkdir(parents=True, exist_ok=True)

            def _redirected_fpgen_data_dir() -> Path:
                return target_path

            fpgen_model.fpgen_data_dir = _redirected_fpgen_data_dir
            fpgen_model._ready = False

            logger.info(
                f"BrowserManager: Ensuring pinned fpgen model in writable directory: {target_path}"
            )
            fpgen_model.ensure_fpgen_model(data_dir=target_path, force=force)

            # Import fpgen and submodules with FPGEN_NO_INIT=1 so fpgen.pkgman's
            # import-time assert_downloaded() never attempts to write to site-packages.
            # Use importlib.import_module so module references are never shadowed by
            # exported callables on `fpgen` (notably `fpgen.trace` shadows the module).
            prev_no_init = os.environ.get("FPGEN_NO_INIT")
            try:
                os.environ["FPGEN_NO_INIT"] = "1"
                fpgen = importlib.import_module("fpgen")
                fpgen_pkgman = importlib.import_module("fpgen.pkgman")
                fpgen_unpacker = importlib.import_module("fpgen.unpacker")
                fpgen_utils = importlib.import_module("fpgen.utils")
                fpgen_trace = importlib.import_module("fpgen.trace")
                fpgen_generator = importlib.import_module("fpgen.generator")
            finally:
                if prev_no_init is None:
                    os.environ.pop("FPGEN_NO_INIT", None)
                else:
                    os.environ["FPGEN_NO_INIT"] = prev_no_init

            # Rebind all path globals and derived structures to target_path.
            network_file = target_path / "fingerprint-network.json"
            values_json = target_path / "values.json"
            values_data = target_path / "values.dat"
            file_pairs = {
                network_file: network_file.with_suffix(".json.zst"),
                values_json: values_json.with_suffix(".json.zst"),
                values_data: values_data.with_suffix(".dat.zst"),
            }

            fpgen_pkgman.DATA_DIR = target_path
            fpgen_pkgman.NETWORK_FILE = network_file
            fpgen_pkgman.VALUES_JSON = values_json
            fpgen_pkgman.VALUES_DATA = values_data
            fpgen_pkgman.FILE_PAIRS = file_pairs

            fpgen_unpacker.VALUES_JSON = values_json
            fpgen_unpacker.VALUES_DATA = values_data

            fpgen_utils.NETWORK_FILE = network_file

            if "fpgen.__main__" in sys.modules:
                sys.modules["fpgen.__main__"].FILE_PAIRS = file_pairs

            if os.getenv(getattr(fpgen_model, "CUSTOM_MODEL_ENV", "FPGEN_MODEL_URL")):
                fpgen_pkgman.assert_downloaded()

            # Load model tables and Bayesian network from target_path and rebind everywhere.
            fpgen_unpacker.VALUE_PAIRS = fpgen_unpacker.load_values_json()
            network = fpgen_utils.BayesianNetwork(fpgen_pkgman.NETWORK_FILE)

            fpgen_utils.NETWORK = network
            fpgen_trace.NETWORK = network
            fpgen_generator.NETWORK = network
            fpgen.__network__ = network

            # Reset cached generator singletons so future calls bind to the redirected network.
            fpgen_generator.GLOBAL_GENERATOR = None
            for fp_mod_name in ("camoucat.fingerprints", "camoucore.camoucat.fingerprints"):
                camoucat_fp = sys.modules.get(fp_mod_name)
                if camoucat_fp is not None and hasattr(camoucat_fp, "_FP_GENERATOR"):
                    camoucat_fp._FP_GENERATOR = None

            # Mark ready only once both installation and fpgen rebinding succeeded.
            fpgen_model._ready = True
            return target_path
        finally:
            if lock_fd is not None:
                try:
                    if fcntl is not None:
                        fcntl.flock(lock_fd.fileno(), fcntl.LOCK_UN)
                    lock_fd.close()
                except Exception:
                    pass


class BrowserManager:
    """
    Central thread-safe manager controlling Camoucat stealth browser instances
    via a dedicated persistent asyncio event loop thread.
    """
    _camoucat_download_lock = threading.Lock()
    _download_state_lock = threading.Lock()
    _download_in_progress: bool = False
    _download_thread: Optional[threading.Thread] = None
    _download_started_at: Optional[float] = None
    _download_last_error: Optional[str] = None
    _download_waiters: List[Dict[str, Any]] = []

    def __init__(self, orchestrator=None):
        self.orchestrator = orchestrator
        self.agent_id = orchestrator.agent_id if orchestrator and hasattr(orchestrator, "agent_id") else "default"
        self.agent_name = orchestrator.agent_name if orchestrator and hasattr(orchestrator, "agent_name") else "Agent"
        self.settings_manager = orchestrator.settings_manager if orchestrator and hasattr(orchestrator, "settings_manager") else None

        self._lock = threading.RLock()
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._loop_thread: Optional[threading.Thread] = None

        self._camoucat = None
        self._context = None
        self._active_page = None
        self._tab_history: List[Any] = []
        self._page_parents: Dict[Any, Any] = {}
        self._recently_opened_page = None

        self._idle_timer: Optional[threading.Timer] = None
        self._last_download_path: Optional[str] = None
        self._current_mouse_pos = (100, 100)
        self._did_first_time_download = False

        # Register orchestrator pause signal listener if available
        if self.orchestrator and hasattr(self.orchestrator, "on_pause"):
            try:
                self.orchestrator.on_pause.connect(self._on_pause)
            except Exception as e:
                logger.warning(f"Could not connect to orchestrator on_pause signal: {e}")

        # Prune expired browser cache and screenshots older than 24h
        try:
            self.clear_expired_cache(max_age_days=1.0)
        except Exception as e:
            logger.debug(f"Could not clear expired browser cache on init: {e}")

    # =========================================================================
    # Configuration Helpers
    # =========================================================================

    def _get_setting(self, key: str, default: Any) -> Any:
        if self.settings_manager:
            return self.settings_manager.get(f"core.browser.{key}", default)
        return default

    @property
    def is_headless(self) -> bool:
        return bool(self._get_setting("headless", True))

    @property
    def is_humanize(self) -> bool:
        return bool(self._get_setting("humanize", True))

    @property
    def idle_timeout_seconds(self) -> int:
        return int(self._get_setting("idle-timeout-minutes", 5)) * 60

    @property
    def page_timeout_seconds(self) -> int:
        return int(self._get_setting("page-timeout-seconds", 30))

    @property
    def action_timeout_seconds(self) -> int:
        return int(self._get_setting("action-timeout-seconds", 4))

    @property
    def action_timeout_ms(self) -> int:
        return self.action_timeout_seconds * 1000

    @property
    def max_accessibility_nodes(self) -> int:
        return int(self._get_setting("max-accessibility-nodes", 150))

    @property
    def screenshot_max_dim(self) -> int:
        return int(self._get_setting("screenshot-max-dimension", 1024))

    # =========================================================================
    # Async Event Loop Thread & Bridge
    # =========================================================================

    def _ensure_event_loop(self):
        with self._lock:
            if self._loop is None or not self._loop.is_running():
                self._loop = asyncio.new_event_loop()
                self._loop_thread = threading.Thread(
                    target=self._run_loop,
                    name=f"BrowserEventLoop-{self.agent_id}",
                    daemon=True
                )
                self._loop_thread.start()

    def _run_loop(self):
        asyncio.set_event_loop(self._loop)
        self._loop.run_forever()

    def _is_camoucat_available(self) -> bool:
        if self._resolve_executable_path():
            return True
        try:
            from camoucat.multiversion import get_active_path
            active = get_active_path()
            if active and active.exists():
                return True
        except Exception:
            pass
        return False

    def is_camoucat_ready(self) -> bool:
        """Returns True when Camoucat is installed and not currently downloading."""
        with BrowserManager._download_state_lock:
            if BrowserManager._download_in_progress:
                return False
        return self._is_camoucat_available()

    @staticmethod
    def _emit_gui_notice(orchestrator: Any, message: str) -> None:
        if not orchestrator:
            return
        try:
            if hasattr(orchestrator, "append_to_conversation"):
                orchestrator.append_to_conversation("System", message)
            elif hasattr(orchestrator, "on_message_appended"):
                orchestrator.on_message_appended.emit("System", message)
        except Exception as e:
            logger.debug(f"Could not emit browser system notice: {e}")

    @staticmethod
    def _emit_agent_pulse(orchestrator: Any, prompt: str, purpose: str) -> None:
        if not orchestrator:
            return
        pulse_engine = getattr(orchestrator, "pulse_engine", None)
        if pulse_engine is None or not hasattr(pulse_engine, "trigger_pulse"):
            return
        try:
            pulse_engine.trigger_pulse.emit(prompt, purpose=purpose)
        except Exception as e:
            logger.debug(f"Could not emit browser completion pulse: {e}")

    def _perform_camoucat_download(self) -> Optional[str]:
        """Downloads Camoucat under thread + cross-process locks and prunes non-Linux fonts."""
        try:
            import fcntl
        except ImportError:
            fcntl = None

        cache_dir = paths.get_app_cache_dir()
        os.makedirs(cache_dir, exist_ok=True)
        lock_path = os.path.join(cache_dir, ".camoucat_download.lock")

        with BrowserManager._camoucat_download_lock:
            lock_fd = None
            try:
                if fcntl is not None:
                    lock_fd = open(lock_path, "w")
                    fcntl.flock(lock_fd.fileno(), fcntl.LOCK_EX)

                if not self._is_camoucat_available():
                    logger.info("BrowserManager: Camoucat browser engine not installed. Initiating one-time download...")
                    from camoucat.pkgman import camoucat_path
                    active_dir = camoucat_path(download_if_missing=True)
                    # Prune non-Linux fonts (groups.json M/MW/W ~1.18 GB + legacy macos/windows)
                    _prune_non_linux_fonts(active_dir)
                    return str(active_dir) if active_dir else None
                return None
            finally:
                if lock_fd is not None:
                    try:
                        if fcntl is not None:
                            fcntl.flock(lock_fd.fileno(), fcntl.LOCK_UN)
                        lock_fd.close()
                    except Exception:
                        pass

    def _run_background_download_worker(self) -> None:
        """Background daemon worker that installs Camoucat and notifies waiting agents."""
        start_ts = time.monotonic()
        error: Optional[Exception] = None
        try:
            self._perform_camoucat_download()
            # Pre-warm writable fpgen data dir so the agent's retry launch is immediate
            try:
                ensure_writable_fpgen_data_dir()
            except Exception as fp_err:
                logger.warning(f"BrowserManager: fpgen pre-warm during background setup failed (will retry on launch): {fp_err}")
        except Exception as e:
            error = e
            logger.error(f"BrowserManager: Background Camoucat download failed: {e}")

        elapsed = max(0.0, time.monotonic() - start_ts)
        with BrowserManager._download_state_lock:
            BrowserManager._download_in_progress = False
            BrowserManager._download_started_at = None
            BrowserManager._download_last_error = str(error) if error is not None else None
            waiters = list(BrowserManager._download_waiters)
            BrowserManager._download_waiters.clear()

        for waiter in waiters:
            orch = waiter.get("orchestrator")
            actions = waiter.get("actions") or ["Browser command"]
            actions_str = ", ".join(actions)
            if error is None:
                self._emit_gui_notice(orch, "[System: Stealth browser engine ready.]")
                prompt = (
                    f"[SYSTEM_NOTIFICATION] Camoucat stealth browser engine one-time download completed "
                    f"successfully in {elapsed:.1f}s and is now ready for use.\n"
                    f"You can now retry your deferred browser action: {actions_str}."
                )
                self._emit_agent_pulse(orch, prompt, purpose="Browser engine ready")
            else:
                self._emit_gui_notice(
                    orch,
                    f"[System: Failed to download stealth browser engine: {error}]",
                )
                prompt = (
                    f"[SYSTEM_NOTIFICATION] Camoucat stealth browser engine one-time download failed "
                    f"after {elapsed:.1f}s.\n"
                    f"Error: {error}\n"
                    f"Deferred browser action: {actions_str}. "
                    f"Please inform the user if relevant, and retry later once network access or disk space is resolved."
                )
                self._emit_agent_pulse(orch, prompt, purpose="Browser engine download failed")

    def ensure_camoucat_async_download(
        self,
        *,
        command: str = "navigate",
        target_summary: str = "",
    ) -> Optional[Dict[str, Any]]:
        """In live environments (orchestrator with pulse_engine), starts first-time Camoucat
        download asynchronously and returns an immediate status dict explaining the delay.

        Returns ``None`` when Camoucat is already ready or when no live pulse engine is attached.
        """
        if self.orchestrator is None or getattr(self.orchestrator, "pulse_engine", None) is None:
            return None

        trigger_desc = f"Browser_{command}({target_summary})" if target_summary else f"Browser_{command}"
        agent_key = str(getattr(self.orchestrator, "agent_id", None) or id(self.orchestrator))

        with BrowserManager._download_state_lock:
            if not BrowserManager._download_in_progress and self._is_camoucat_available():
                return None

            existing_waiter = None
            for w in BrowserManager._download_waiters:
                if w.get("agent_key") == agent_key:
                    existing_waiter = w
                    break
            if existing_waiter is None:
                BrowserManager._download_waiters.append(
                    {
                        "agent_key": agent_key,
                        "orchestrator": self.orchestrator,
                        "actions": [trigger_desc],
                    }
                )
            else:
                existing_waiter["orchestrator"] = self.orchestrator
                if trigger_desc not in existing_waiter["actions"]:
                    existing_waiter["actions"].append(trigger_desc)

            already_running = BrowserManager._download_in_progress
            if not already_running:
                BrowserManager._download_in_progress = True
                BrowserManager._download_started_at = time.monotonic()
                BrowserManager._download_last_error = None
                worker = threading.Thread(
                    target=self._run_background_download_worker,
                    name="CamoucatDownloadWorker",
                    daemon=True,
                )
                BrowserManager._download_thread = worker
                worker.start()

            elapsed = max(0.0, time.monotonic() - (BrowserManager._download_started_at or time.monotonic()))

        if not already_running:
            self._emit_gui_notice(
                self.orchestrator,
                "[System: Downloading Camoucat stealth browser engine in the background (one-time ~1.3 GB setup)...]",
            )
            return {
                "status": "downloading",
                "delayed": True,
                "deferred_action": trigger_desc,
                "message": (
                    "The interactive Camoucat stealth browser engine is not installed yet and requires a "
                    "one-time ~1.3 GB download (typically 1-4 minutes depending on connection speed; "
                    "non-Linux fonts are pruned automatically afterward). "
                    "The download has been started asynchronously in the background so your turn is not blocked. "
                    f"Your requested action ({trigger_desc}) is delayed until installation finishes. "
                    "Inform the user about this one-time setup delay if appropriate. You can continue other work "
                    "or use Browser_search / Browser_view_page for static pages in the meantime. "
                    "Do not repeatedly poll or retry interactive Browser commands—you will receive an automatic "
                    "[SYSTEM_NOTIFICATION] pulse as soon as Camoucat is ready so you can retry."
                ),
            }

        return {
            "status": "downloading",
            "delayed": True,
            "elapsed_seconds": round(elapsed, 1),
            "deferred_action": trigger_desc,
            "message": (
                f"The Camoucat stealth browser engine is currently downloading in the background "
                f"(running for {elapsed:.0f}s; one-time ~1.3 GB setup). "
                f"Your requested action ({trigger_desc}) is delayed until installation finishes. "
                "Do not repeatedly poll—you will receive an automatic [SYSTEM_NOTIFICATION] pulse "
                "as soon as Camoucat is ready."
            ),
        }

    def _is_fpgen_model_available(self) -> bool:
        """Fast check for whether Camoucat's pinned fpgen model is already present locally."""
        try:
            fpgen_model = _import_fpgen_model()

            if getattr(fpgen_model, "_ready", False):
                return True
            if _should_redirect_fpgen_data_dir():
                data_dir = Path(paths.get_fpgen_data_dir()).expanduser()
            else:
                data_dir = _get_default_fpgen_data_dir() or fpgen_model.fpgen_data_dir()

            stamp = data_dir / fpgen_model.STAMP
            if not stamp.is_file():
                return False
            if stamp.read_text(encoding="utf-8").strip() != fpgen_model.PIN.get("sha256"):
                return False
            return all((data_dir / name).is_file() for name in fpgen_model.PIN.get("file_sha256", ()))
        except Exception:
            return False

    def _run_async(self, coro, timeout: Optional[float] = None) -> Any:
        """Executes a coroutine on the dedicated background event loop and blocks for result."""
        self._ensure_event_loop()
        if not self._is_camoucat_available():
            default_timeout = self.page_timeout_seconds + 300
        elif not self._is_fpgen_model_available():
            default_timeout = self.page_timeout_seconds + 120
        else:
            default_timeout = self.page_timeout_seconds + 10
        effective_timeout = timeout if timeout is not None else default_timeout
        future = asyncio.run_coroutine_threadsafe(coro, self._loop)
        try:
            return future.result(timeout=effective_timeout)
        except TimeoutError:
            future.cancel()
            raise TimeoutError(f"Browser operation timed out after {effective_timeout}s")

    # =========================================================================
    # Lifecycle & Persistent Context
    # =========================================================================

    def _reset_idle_watchdog(self):
        with self._lock:
            if self._idle_timer:
                self._idle_timer.cancel()
                self._idle_timer = None
            timeout = self.idle_timeout_seconds
            if timeout > 0:
                self._idle_timer = threading.Timer(timeout, self._on_idle_timeout)
                self._idle_timer.daemon = True
                self._idle_timer.start()

    def _on_idle_timeout(self):
        logger.info(f"BrowserManager: Idle timeout reached ({self.idle_timeout_seconds}s). Closing browser process...")
        try:
            self._run_async(self._close_browser_async(), timeout=15)
        except Exception as e:
            logger.error(f"BrowserManager: Error closing browser on idle timeout: {e}")

    def _on_pause(self):
        logger.info("BrowserManager: Pause signal received. Closing browser process to reclaim memory...")
        try:
            self._run_async(self._close_browser_async(), timeout=15)
        except Exception as e:
            logger.error(f"BrowserManager: Error closing browser on pause: {e}")

    def _resolve_executable_path(self) -> Optional[str]:
        # 1. Environment variable override (prefer CAMOUCAT_BINARY_PATH, fall back to legacy CAMOUFOX_BINARY_PATH)
        env_path = os.environ.get("CAMOUCAT_BINARY_PATH") or os.environ.get("CAMOUFOX_BINARY_PATH")
        if env_path and os.path.exists(env_path):
            return env_path
        # 2. Bundled Flatpak location
        flatpak_candidates = [
            "/app/share/camoucat/camoucat-bin",
            "/app/share/camoucat/camoucat",
            "/app/share/camoucat/firefox",
        ]
        for p in flatpak_candidates:
            if os.path.exists(p):
                return p
        return None

    def _attach_page_listeners(self, page, parent_page=None):
        """Attaches download and close listeners to pages for tab stack management."""
        if parent_page:
            self._page_parents[page] = parent_page

        if page not in self._tab_history:
            self._tab_history.append(page)

        page.on("download", self._on_download_async)
        page.on("close", lambda p=page: self._on_page_close(p))

    def _on_page_close(self, page):
        """Auto-falls back to parent tab or previous active tab when a tab/popup closes."""
        logger.info(f"BrowserManager: Page closed: {page}. Auto-managing active tab...")
        if page in self._tab_history:
            self._tab_history.remove(page)

        parent = self._page_parents.pop(page, None)

        if self._active_page == page or (self._active_page and self._active_page.is_closed()):
            # Fall back to parent if still open
            if parent and not parent.is_closed() and self._context and parent in self._context.pages:
                self._active_page = parent
            else:
                remaining = [p for p in self._tab_history if not p.is_closed()]
                if not remaining and self._context and self._context.pages:
                    remaining = [p for p in self._context.pages if not p.is_closed()]
                if remaining:
                    self._active_page = remaining[-1]
                else:
                    self._active_page = None

            if self._active_page:
                logger.info(f"BrowserManager: Auto-switched active focus to: {self._active_page.url}")
                try:
                    if self._loop and self._loop.is_running():
                        asyncio.run_coroutine_threadsafe(self._active_page.bring_to_front(), self._loop)
                except Exception:
                    pass

    async def _ensure_browser_async(self):
        """Ensures the Camoucat browser process and active page are running."""
        if self._context is not None:
            # Auto-heal active page if closed or invalid
            if self._active_page is None or self._active_page.is_closed():
                open_pages = [p for p in self._context.pages if not p.is_closed()]
                if open_pages:
                    self._active_page = open_pages[-1]
                else:
                    self._active_page = await self._context.new_page()
                    self._attach_page_listeners(self._active_page)

            try:
                # Test active page responsiveness
                await self._active_page.evaluate("1 + 1")
                return
            except Exception:
                logger.warning("BrowserManager: Active page unresponsive. Rebuilding context...")
                await self._close_browser_async()

        from camoucat import AsyncCamoucat

        data_dir = paths.get_browser_data_dir(self.agent_id)
        os.makedirs(data_dir, exist_ok=True)

        exec_path = self._resolve_executable_path()
        if not exec_path and not self._is_camoucat_available():
            self._emit_gui_notice(
                self.orchestrator,
                "[System: Downloading stealth browser engine (one-time setup)...]",
            )
            try:
                self._perform_camoucat_download()
                self._did_first_time_download = True
                self._emit_gui_notice(
                    self.orchestrator,
                    "[System: Stealth browser engine ready.]",
                )
            except Exception as e:
                logger.error(f"BrowserManager: Failed to download Camoucat: {e}")
                self._emit_gui_notice(
                    self.orchestrator,
                    f"[System: Failed to download stealth browser engine: {e}]",
                )
                raise

        # Ensure Camoucat's pinned fpgen model uses a writable directory (e.g. inside Flatpak)
        ensure_writable_fpgen_data_dir()

        viewport_w = int(self._get_setting("default-viewport-width", 1280))
        viewport_h = int(self._get_setting("default-viewport-height", 800))

        launch_kwargs = {
            "user_data_dir": data_dir,
            "persistent_context": True,
            "headless": self.is_headless,
            "humanize": self.is_humanize,
            "os": "linux",
            "telemetry": False,
            "i_know_what_im_doing": True,
        }
        if exec_path:
            launch_kwargs["executable_path"] = exec_path

        logger.info(f"BrowserManager: Launching Camoucat (headless={self.is_headless}, user_data_dir={data_dir})...")
        self._camoucat = AsyncCamoucat(**launch_kwargs)
        self._context = await self._camoucat.__aenter__()

        # Enforce SSRF/scheme protection across navigations, redirects, and subresources
        if hasattr(self._context, "route") and callable(self._context.route):
            try:
                await self._context.route("**/*", self._handle_route_ssrf)
            except Exception as route_err:
                logger.warning(f"BrowserManager: Failed to install context SSRF route guard: {route_err}")

        # Register tab/popup listener
        self._context.on("page", self._on_new_page_async)

        if self._context.pages:
            self._active_page = self._context.pages[0]
        else:
            self._active_page = await self._context.new_page()

        self._attach_page_listeners(self._active_page)

        # Set default viewport
        try:
            await self._active_page.set_viewport_size({"width": viewport_w, "height": viewport_h})
        except Exception as e:
            logger.debug(f"Could not set viewport size: {e}")

    def _on_new_page_async(self, page):
        """Auto-focuses newly opened popups or tabs."""
        logger.info(f"BrowserManager: New tab/popup detected: {page.url}. Auto-focusing...")
        self._recently_opened_page = page
        self._attach_page_listeners(page, parent_page=self._active_page)
        self._active_page = page

    async def _on_download_async(self, download):
        """Handles browser-initiated downloads to the agent downloads directory."""
        try:
            dl_dir = paths.get_browser_download_dir(self.agent_name)
            os.makedirs(dl_dir, exist_ok=True)
            filename = download.suggested_filename
            save_path = os.path.join(dl_dir, filename)

            # Avoid collision
            base, ext = os.path.splitext(filename)
            counter = 1
            while os.path.exists(save_path):
                save_path = os.path.join(dl_dir, f"{base}_{counter}{ext}")
                counter += 1

            await download.save_as(save_path)
            self._last_download_path = save_path
            logger.info(f"BrowserManager: Downloaded file saved to {save_path}")
        except Exception as e:
            logger.error(f"BrowserManager: Download failed: {e}", exc_info=True)

    async def _close_browser_async(self):
        """Closes browser context and frees resources."""
        with self._lock:
            if self._idle_timer:
                self._idle_timer.cancel()
                self._idle_timer = None

        if self._camoucat:
            try:
                await self._camoucat.__aexit__(None, None, None)
            except Exception as e:
                logger.debug(f"BrowserManager: Error during browser teardown: {e}")
            self._camoucat = None
            self._context = None
            self._active_page = None
            self._tab_history.clear()
            self._page_parents.clear()
            self._recently_opened_page = None

    def shutdown(self):
        """Synchronously shuts down the browser and stops the event loop thread."""
        logger.info("BrowserManager: Shutting down...")
        with self._lock:
            if self._idle_timer:
                self._idle_timer.cancel()
                self._idle_timer = None

        if self._loop and self._loop.is_running():
            try:
                self._run_async(self._close_browser_async(), timeout=10)
            except Exception as e:
                logger.debug(f"BrowserManager: Error closing browser during shutdown: {e}")

            self._loop.call_soon_threadsafe(self._loop.stop)
            if self._loop_thread and self._loop_thread.is_alive():
                self._loop_thread.join(timeout=3)
            self._loop = None
            self._loop_thread = None

    # =========================================================================
    # Accessibility Tree & Formatting
    # =========================================================================

    async def _extract_pruned_tree_async(self) -> Tuple[str, List[Dict[str, Any]]]:
        """Scans the DOM and formats the pruned accessibility tree for agent consumption."""
        if not self._active_page or self._active_page.is_closed():
            return "No active page.", []

        try:
            title = await self._active_page.title()
            url = self._active_page.url
            nodes = await self._active_page.evaluate(DOM_SCANNER_SCRIPT)
        except Exception as e:
            return f"Error extracting accessibility tree: {e}", []

        output_lines = [f'Page: "{title}" | {url}\n']

        interactive_nodes = [n for n in nodes if not n.get("is_heading")]
        total_interactive = len(interactive_nodes)
        max_nodes = self.max_accessibility_nodes

        visible_count = 0
        truncated = False

        for node in nodes:
            if node.get("is_heading"):
                level = node.get("level", 2)
                name = node.get("name", "")
                output_lines.append(f'--- "{name}" (h{level}) ---')
            else:
                if visible_count >= max_nodes:
                    truncated = True
                    break

                elem_id = node.get("id")
                role = node.get("role", "element")
                name = node.get("name", "")
                type_attr = node.get("type")
                extra = node.get("extra", "")

                role_str = role
                if role == "input" and type_attr:
                    role_str = f"input[{type_attr}]"

                line = f'[{elem_id}] {role_str} "{name}"'
                if extra:
                    line += f" {extra}"
                output_lines.append(line)
                visible_count += 1

        if truncated:
            remaining = total_interactive - visible_count
            output_lines.append(f"[... {remaining} more elements. Scroll or narrow your focus.]")

        return "\n".join(output_lines), interactive_nodes

    # =========================================================================
    # Human-Like Interaction Simulation
    # =========================================================================

    async def _bezier_move_mouse(self, target_x: float, target_y: float, steps: int = 15):
        """Generates a cubic Bézier curve to simulate human mouse movement."""
        start_x, start_y = self._current_mouse_pos
        dx = target_x - start_x
        dy = target_y - start_y

        # Control points with random natural curvature
        ctrl1_x = start_x + dx * 0.25 + random.uniform(-20, 20)
        ctrl1_y = start_y + dy * 0.25 + random.uniform(-20, 20)
        ctrl2_x = start_x + dx * 0.75 + random.uniform(-20, 20)
        ctrl2_y = start_y + dy * 0.75 + random.uniform(-20, 20)

        for i in range(1, steps + 1):
            t = i / steps
            # Cubic Bézier formula
            bx = ((1 - t) ** 3) * start_x + 3 * ((1 - t) ** 2) * t * ctrl1_x + 3 * (1 - t) * (t ** 2) * ctrl2_x + (t ** 3) * target_x
            by = ((1 - t) ** 3) * start_y + 3 * ((1 - t) ** 2) * t * ctrl1_y + 3 * (1 - t) * (t ** 2) * ctrl2_y + (t ** 3) * target_y
            await self._active_page.mouse.move(bx, by)
            await asyncio.sleep(random.uniform(0.005, 0.015))

        self._current_mouse_pos = (target_x, target_y)

    # =========================================================================
    # SSRF / URL Scheme Guard
    # =========================================================================

    _EXPLICIT_DISALLOWED_SCHEME_RE = re.compile(
        r"^(file|data|javascript|vbscript|about|chrome|chrome-extension|moz-extension|"
        r"edge|brave|opera|view-source|blob|filesystem|ftp|ftps|ws|wss|jar|resource|"
        r"mailto|tel):",
        re.IGNORECASE,
    )
    _GENERIC_SCHEME_SEP_RE = re.compile(r"^([a-zA-Z][a-zA-Z0-9+.-]*):/{2}")

    def _get_ssrf_allowlist(self) -> frozenset[str]:
        """Return optional user-configured host/IP allowlist for local/private browser targets."""
        raw = self._get_setting("ssrf-allowlist", [])
        items: list[str] = []
        if isinstance(raw, str):
            items = [part.strip().lower() for part in raw.split(",") if part.strip()]
        elif isinstance(raw, (list, tuple, set, frozenset)):
            items = [str(part).strip().lower() for part in raw if isinstance(part, str) and part.strip()]
        return frozenset(items)

    def validate_navigation_url(self, url: str) -> Tuple[Optional[str], Optional[str]]:
        """Validate and normalize a navigation URL for ``Browser_navigate``.

        Restricts navigation strictly to ``http://`` and ``https://`` and enforces
        SSRF IP validation via ``web_markdown._validate_url`` (honoring optional
        ``core.browser.ssrf-allowlist``). Returns ``(normalized_url, None)`` or
        ``(None, error_message)``.
        """
        if not isinstance(url, str) or not url.strip():
            return None, "Error: URL must be a non-empty string."

        stripped = url.strip()

        sep_match = self._GENERIC_SCHEME_SEP_RE.match(stripped)
        if sep_match:
            scheme = sep_match.group(1).lower()
            if scheme not in ("http", "https"):
                return (
                    None,
                    f"Error: Blocked disallowed URL scheme '{scheme}://' in Browser_navigate. "
                    f"Only http:// and https:// are permitted.",
                )
            candidate = stripped
        elif self._EXPLICIT_DISALLOWED_SCHEME_RE.match(stripped):
            scheme = stripped.split(":", 1)[0].lower()
            return (
                None,
                f"Error: Blocked disallowed URL scheme '{scheme}:' in Browser_navigate. "
                f"Only http:// and https:// are permitted.",
            )
        elif stripped.startswith("//"):
            candidate = "https:" + stripped
        else:
            candidate = "https://" + stripped

        ssrf_err = _validate_url(candidate, allowlisted_hosts=self._get_ssrf_allowlist())
        if ssrf_err is not None:
            return None, ssrf_err
        return candidate, None

    async def _handle_route_ssrf(self, route) -> None:
        """Playwright route interceptor blocking redirects/subresources to private IPs or unsafe schemes."""
        try:
            req = route.request
            req_url = str(getattr(req, "url", "") or "").strip()
            parsed = urlparse(req_url)
            scheme = (parsed.scheme or "").lower()

            is_nav = False
            is_nav_fn = getattr(req, "is_navigation_request", None)
            if callable(is_nav_fn):
                try:
                    is_nav = bool(is_nav_fn())
                except Exception:
                    is_nav = False

            # Allow inline data:/blob: subresources (e.g., CSS icons/canvas) but never navigations
            if scheme in ("data", "blob"):
                if is_nav:
                    logger.warning(f"BrowserManager: Blocked navigation to disallowed scheme URL: {req_url[:120]}")
                    await route.abort("blockedbyclient")
                    return
                await route.continue_()
                return

            if scheme in ("http", "https", "ws", "wss"):
                check_url = req_url
                if scheme == "ws":
                    check_url = "http" + req_url[2:]
                elif scheme == "wss":
                    check_url = "https" + req_url[3:]
                ssrf_err = _validate_url(check_url, allowlisted_hosts=self._get_ssrf_allowlist())
                if ssrf_err is not None:
                    logger.warning(f"BrowserManager: Route SSRF guard blocked '{req_url[:120]}': {ssrf_err}")
                    await route.abort("blockedbyclient")
                    return
                await route.continue_()
                return

            # Block file://, chrome://, javascript:, about:, ftp://, etc.
            logger.warning(f"BrowserManager: Route guard blocked disallowed scheme '{scheme}' ({req_url[:120]})")
            await route.abort("blockedbyclient")
        except Exception as exc:
            logger.warning(f"BrowserManager: Route SSRF guard error (failing closed): {exc}")
            try:
                await route.abort("blockedbyclient")
            except Exception:
                pass

    # =========================================================================
    # Command Implementations
    # =========================================================================

    def navigate(self, url: str, screenshot: bool = False) -> Any:
        self._reset_idle_watchdog()
        return self._run_async(self._navigate_async(url, screenshot))

    async def _navigate_async(self, url: str, screenshot: bool = False) -> Any:
        safe_url, validation_err = self.validate_navigation_url(url)
        if validation_err is not None or not safe_url:
            return {"error": validation_err or "Error: Invalid navigation URL.", "url": url}

        await self._ensure_browser_async()
        url = safe_url

        self._last_download_path = None
        try:
            await self._active_page.goto(url, timeout=self.page_timeout_seconds * 1000, wait_until="load")
        except Exception as e:
            # Check if navigation triggered a download
            if self._last_download_path:
                dl = self._last_download_path
                self._last_download_path = None
                return {"result": f"Downloaded file: {dl}", "media": [dl]}
            return {"error": f"Navigation failed: {e}", "url": url}

        # Check for binary / download response
        if self._last_download_path:
            dl = self._last_download_path
            self._last_download_path = None
            return {"result": f"Downloaded file: {dl}", "media": [dl]}

        # Auto-dismiss cookie consent banner if configured
        if self._get_setting("auto-dismiss-cookies", True):
            try:
                await self._active_page.evaluate(COOKIE_DISMISS_SCRIPT)
            except Exception:
                pass

        tree_text, _ = await self._extract_pruned_tree_async()

        if screenshot:
            screenshot_res = await self._screenshot_async()
            if isinstance(screenshot_res, dict) and "media" in screenshot_res:
                return {
                    "result": f"{tree_text}\n\n[Screenshot captured: {screenshot_res.get('result')}]",
                    "media": screenshot_res["media"]
                }
        return tree_text

    def go_back(self) -> str:
        self._reset_idle_watchdog()
        return self._run_async(self._go_back_async())

    async def _go_back_async(self) -> str:
        await self._ensure_browser_async()
        try:
            await self._active_page.go_back(timeout=self.page_timeout_seconds * 1000)
        except Exception as e:
            return f"Error navigating back: {e}"
        tree_text, _ = await self._extract_pruned_tree_async()
        return tree_text

    def go_forward(self) -> str:
        self._reset_idle_watchdog()
        return self._run_async(self._go_forward_async())

    async def _go_forward_async(self) -> str:
        await self._ensure_browser_async()
        try:
            await self._active_page.go_forward(timeout=self.page_timeout_seconds * 1000)
        except Exception as e:
            return f"Error navigating forward: {e}"
        tree_text, _ = await self._extract_pruned_tree_async()
        return tree_text

    def click(self, element_id: int) -> Any:
        self._reset_idle_watchdog()
        return self._run_async(self._click_async(element_id))

    async def _click_async(self, element_id: int) -> Any:
        await self._ensure_browser_async()
        locator = self._active_page.locator(f'[data-oa-id="{element_id}"]')

        count = await locator.count()
        if count == 0:
            tree_text, _ = await self._extract_pruned_tree_async()
            return {
                "error": f"Element [{element_id}] not found on the page. The page may have changed or the element ID is stale. Please review the updated accessibility tree.",
                "tree": tree_text
            }

        try:
            # Smart Auto-Wait: wait for actionable state with fast-fail timeout
            await locator.wait_for(state="visible", timeout=self.action_timeout_ms)

            box = await locator.bounding_box(timeout=self.action_timeout_ms)

            self._recently_opened_page = None

            if box and self.is_humanize:
                center_x = box["x"] + box["width"] / 2
                center_y = box["y"] + box["height"] / 2
                await self._bezier_move_mouse(center_x, center_y)
                await self._active_page.mouse.click(center_x, center_y)
            else:
                await locator.click(timeout=self.action_timeout_ms)

            # Check if click initiated a download
            if self._last_download_path:
                dl = self._last_download_path
                self._last_download_path = None
                return {"result": f"Downloaded file: {dl}", "media": [dl]}

            # Check if click spawned a popup / new tab
            for _ in range(10):
                if self._recently_opened_page:
                    break
                await asyncio.sleep(0.1)

            if self._recently_opened_page and not self._recently_opened_page.is_closed():
                popup = self._recently_opened_page
                self._recently_opened_page = None
                try:
                    await popup.wait_for_load_state("domcontentloaded", timeout=4000)
                except Exception:
                    pass
                title = await popup.title()
                url = popup.url
                tree_text, _ = await self._extract_pruned_tree_async()
                return f"[Popup window opened and auto-focused: \"{title}\" | {url}]\n\n{tree_text}"

            # Brief pause for DOM updates
            await asyncio.sleep(0.3)
            tree_text, _ = await self._extract_pruned_tree_async()
            return tree_text
        except Exception as e:
            if self._last_download_path:
                dl = self._last_download_path
                self._last_download_path = None
                return {"result": f"Downloaded file: {dl}", "media": [dl]}

            tree_text, _ = await self._extract_pruned_tree_async()
            return {
                "error": f"Click on [{element_id}] failed or element not actionable after {self.action_timeout_seconds}s: {e}",
                "tree": tree_text
            }

    async def _is_contenteditable_locator(self, locator) -> bool:
        """Return True if *locator* (or a nested editable descendant) is contenteditable."""
        eval_fn = getattr(locator, "evaluate", None)
        if not callable(eval_fn):
            return False
        try:
            res = await eval_fn(
                """el => {
                    if (!el) return false;
                    if (el.isContentEditable) return true;
                    const ce = el.getAttribute && el.getAttribute('contenteditable');
                    if (ce !== null && ce !== undefined && ['true', '', 'plaintext-only'].includes(ce.toLowerCase())) {
                        return true;
                    }
                    if (el.querySelector && el.querySelector('[contenteditable="true"], [contenteditable=""], [contenteditable="plaintext-only"]')) {
                        return true;
                    }
                    return false;
                }"""
            )
            return res is True
        except Exception:
            return False

    async def _fast_fill_contenteditable_async(self, locator, text: str) -> None:
        """Fast-fill a contenteditable element without slow per-character typing.

        Focuses the editable target, selects any existing text via DOM Range/Selection,
        inserts *text* in one atomic ``keyboard.insert_text`` call, and falls back to
        ``document.execCommand('insertText')`` / ``textContent`` + ``InputEvent('input')``
        + ``Event('change')`` dispatch if the editor does not reflect the insertion.
        """
        # Focus the actual editable node and select existing contents so new text replaces it
        try:
            await locator.evaluate(
                """el => {
                    const target = (el.isContentEditable || (el.getAttribute && el.getAttribute('contenteditable') !== null))
                        ? el
                        : (el.querySelector ? el.querySelector('[contenteditable="true"], [contenteditable=""], [contenteditable="plaintext-only"]') : null) || el;
                    if (typeof target.focus === 'function') {
                        target.focus();
                    }
                    try {
                        const range = document.createRange();
                        range.selectNodeContents(target);
                        const sel = window.getSelection();
                        if (sel) {
                            sel.removeAllRanges();
                            sel.addRange(range);
                        }
                    } catch (e) {}
                }"""
            )
        except Exception:
            pass

        inserted = False
        keyboard = getattr(self._active_page, "keyboard", None)
        insert_text_fn = getattr(keyboard, "insert_text", None) if keyboard is not None else None
        if callable(insert_text_fn):
            try:
                if not text:
                    press_fn = getattr(keyboard, "press", None)
                    if callable(press_fn):
                        await press_fn("Backspace")
                else:
                    await insert_text_fn(text)
                inserted = True
            except Exception as exc:
                logger.debug(f"BrowserManager: keyboard.insert_text on contenteditable failed, using DOM fallback: {exc}")
                inserted = False

        # Verify the contenteditable received the text; fall back to execCommand/textContent + input event
        needs_fallback = not inserted
        if inserted and text:
            try:
                current_text = await locator.evaluate(
                    """el => {
                        const target = (el.isContentEditable || (el.getAttribute && el.getAttribute('contenteditable') !== null))
                            ? el
                            : (el.querySelector ? el.querySelector('[contenteditable="true"], [contenteditable=""], [contenteditable="plaintext-only"]') : null) || el;
                        return (target.innerText || target.textContent || '');
                    }"""
                )
                if isinstance(current_text, str) and not current_text.strip():
                    needs_fallback = True
            except Exception:
                pass

        if needs_fallback:
            await locator.evaluate(
                """(el, value) => {
                    const target = (el.isContentEditable || (el.getAttribute && el.getAttribute('contenteditable') !== null))
                        ? el
                        : (el.querySelector ? el.querySelector('[contenteditable="true"], [contenteditable=""], [contenteditable="plaintext-only"]') : null) || el;
                    if (typeof target.focus === 'function') {
                        target.focus();
                    }
                    try {
                        const range = document.createRange();
                        range.selectNodeContents(target);
                        const sel = window.getSelection();
                        if (sel) {
                            sel.removeAllRanges();
                            sel.addRange(range);
                        }
                    } catch (e) {}

                    let ok = false;
                    try {
                        if (typeof document.execCommand === 'function') {
                            ok = document.execCommand('insertText', false, value);
                        }
                    } catch (e) {
                        ok = false;
                    }

                    if (!ok || (value && !(target.innerText || target.textContent || '').trim())) {
                        target.textContent = value;
                    }

                    try {
                        target.dispatchEvent(new InputEvent('input', {
                            bubbles: true,
                            cancelable: true,
                            data: value,
                            inputType: 'insertText'
                        }));
                    } catch (e) {
                        target.dispatchEvent(new Event('input', { bubbles: true }));
                    }
                    target.dispatchEvent(new Event('change', { bubbles: true }));
                }""",
                text,
            )

    def type_text(self, element_id: int, text: str, press_enter: bool = False, instant: bool = False) -> Any:
        self._reset_idle_watchdog()
        return self._run_async(self._type_text_async(element_id, text, press_enter, instant))

    async def _type_text_async(self, element_id: int, text: str, press_enter: bool = False, instant: bool = False) -> Any:
        await self._ensure_browser_async()
        locator = self._active_page.locator(f'[data-oa-id="{element_id}"]')

        count = await locator.count()
        if count == 0:
            tree_text, _ = await self._extract_pruned_tree_async()
            return {
                "error": f"Element [{element_id}] not found on the page. The page may have changed or the element ID is stale. Please review the updated accessibility tree.",
                "tree": tree_text
            }

        try:
            # Smart Auto-Wait: wait for actionable state with fast-fail timeout
            await locator.wait_for(state="visible", timeout=self.action_timeout_ms)

            await locator.focus(timeout=self.action_timeout_ms)

            is_contenteditable = await self._is_contenteditable_locator(locator)

            if is_contenteditable and (instant or not self.is_humanize):
                await self._fast_fill_contenteditable_async(locator, text)
            elif self.is_humanize and not instant:
                # Type with natural keystroke jitter
                for ch in text:
                    await self._active_page.keyboard.type(ch)
                    await asyncio.sleep(random.uniform(0.04, 0.11))
            else:
                await locator.fill(text, timeout=self.action_timeout_ms)

            if press_enter:
                await self._active_page.keyboard.press("Enter")

            await asyncio.sleep(0.3)
            tree_text, _ = await self._extract_pruned_tree_async()
            return tree_text
        except Exception as e:
            tree_text, _ = await self._extract_pruned_tree_async()
            return {
                "error": f"Type on [{element_id}] failed or element not actionable after {self.action_timeout_seconds}s: {e}",
                "tree": tree_text
            }

    def upload(self, file_path: str, element_id: Optional[int] = None) -> Any:
        self._reset_idle_watchdog()
        return self._run_async(self._upload_async(file_path, element_id))

    async def _upload_async(self, file_path: str, element_id: Optional[int] = None) -> Any:
        """Uploads a local file directly into a file input or via file chooser dialog."""
        from core.whatsapp_daemon import validate_outbound_file_path

        real_path, path_err = validate_outbound_file_path(
            file_path,
            agent_id=self.agent_id,
            agent_name=self.agent_name,
            max_bytes=100 * 1024 * 1024,
        )
        if path_err is not None or not real_path:
            return {"error": path_err or f"Upload denied for '{file_path}'"}

        await self._ensure_browser_async()

        try:
            if element_id is not None:
                locator = self._active_page.locator(f'[data-oa-id="{element_id}"]')
                count = await locator.count()
                if count == 0:
                    tree_text, _ = await self._extract_pruned_tree_async()
                    return {"error": f"Element [{element_id}] not found on the page. Current elements:", "tree": tree_text}

                tag_name = await locator.evaluate("el => el.tagName.toLowerCase()")
                input_type = await locator.evaluate("el => el.getAttribute('type') || ''")

                if tag_name == "input" and input_type.lower() == "file":
                    await locator.set_input_files(real_path)
                else:
                    # Target is an upload button or dropzone that triggers native file chooser
                    try:
                        async with self._active_page.expect_file_chooser(timeout=self.action_timeout_ms) as fc_info:
                            box = await locator.bounding_box(timeout=self.action_timeout_ms)
                            if box and self.is_humanize:
                                center_x = box["x"] + box["width"] / 2
                                center_y = box["y"] + box["height"] / 2
                                await self._bezier_move_mouse(center_x, center_y)
                                await self._active_page.mouse.click(center_x, center_y)
                            else:
                                await locator.click(timeout=self.action_timeout_ms)
                        file_chooser = await fc_info.value
                        await file_chooser.set_files(real_path)
                    except Exception as chooser_err:
                        # Fallback: find any file input on the page
                        file_inputs = self._active_page.locator('input[type="file"]')
                        if await file_inputs.count() > 0:
                            await file_inputs.first.set_input_files(real_path)
                        else:
                            raise chooser_err
            else:
                # element_id is None: find the first input[type="file"] on page
                file_inputs = self._active_page.locator('input[type="file"]')
                if await file_inputs.count() == 0:
                    tree_text, _ = await self._extract_pruned_tree_async()
                    return {
                        "error": "No file input (<input type='file'>) found on the page to receive the file. Try targeting an upload button element_id.",
                        "tree": tree_text
                    }
                await file_inputs.first.set_input_files(real_path)

            await asyncio.sleep(0.5)
            tree_text, _ = await self._extract_pruned_tree_async()
            return f"Successfully uploaded '{os.path.basename(real_path)}'. Current page state:\n\n{tree_text}"
        except Exception as e:
            tree_text, _ = await self._extract_pruned_tree_async()
            return {
                "error": f"Upload failed: {e}",
                "tree": tree_text
            }

    def select(self, element_id: int, value: str) -> Any:
        self._reset_idle_watchdog()
        return self._run_async(self._select_async(element_id, value))

    async def _select_async(self, element_id: int, value: str) -> Any:
        await self._ensure_browser_async()
        locator = self._active_page.locator(f'[data-oa-id="{element_id}"]')

        count = await locator.count()
        if count == 0:
            tree_text, _ = await self._extract_pruned_tree_async()
            return {
                "error": f"Element [{element_id}] not found on the page. The page may have changed or the element ID is stale. Please review the updated accessibility tree.",
                "tree": tree_text
            }

        try:
            # Smart Auto-Wait: wait for actionable state with fast-fail timeout
            await locator.wait_for(state="visible", timeout=self.action_timeout_ms)

            try:
                await locator.select_option(label=value, timeout=self.action_timeout_ms)
            except Exception:
                await locator.select_option(value=value, timeout=self.action_timeout_ms)

            await asyncio.sleep(0.3)
            tree_text, _ = await self._extract_pruned_tree_async()
            return tree_text
        except Exception as e:
            tree_text, _ = await self._extract_pruned_tree_async()
            return {
                "error": f"Select on [{element_id}] failed or element not actionable after {self.action_timeout_seconds}s: {e}",
                "tree": tree_text
            }

    def hover(self, element_id: int) -> Any:
        self._reset_idle_watchdog()
        return self._run_async(self._hover_async(element_id))

    async def _hover_async(self, element_id: int) -> Any:
        await self._ensure_browser_async()
        locator = self._active_page.locator(f'[data-oa-id="{element_id}"]')

        count = await locator.count()
        if count == 0:
            tree_text, _ = await self._extract_pruned_tree_async()
            return {
                "error": f"Element [{element_id}] not found on the page. The page may have changed or the element ID is stale. Please review the updated accessibility tree.",
                "tree": tree_text
            }

        try:
            # Smart Auto-Wait: wait for actionable state with fast-fail timeout
            await locator.wait_for(state="visible", timeout=self.action_timeout_ms)

            box = await locator.bounding_box(timeout=self.action_timeout_ms)
            if box and self.is_humanize:
                center_x = box["x"] + box["width"] / 2
                center_y = box["y"] + box["height"] / 2
                await self._bezier_move_mouse(center_x, center_y)
            else:
                await locator.hover(timeout=self.action_timeout_ms)

            await asyncio.sleep(0.2)
            tree_text, _ = await self._extract_pruned_tree_async()
            return tree_text
        except Exception as e:
            tree_text, _ = await self._extract_pruned_tree_async()
            return {
                "error": f"Hover on [{element_id}] failed or element not actionable after {self.action_timeout_seconds}s: {e}",
                "tree": tree_text
            }

    def click_coordinates(self, x: int, y: int) -> Any:
        self._reset_idle_watchdog()
        return self._run_async(self._click_coordinates_async(x, y))

    async def _click_coordinates_async(self, x: int, y: int) -> Any:
        await self._ensure_browser_async()
        try:
            if self.is_humanize:
                await self._bezier_move_mouse(x, y)
                await self._active_page.mouse.click(x, y)
            else:
                await self._active_page.mouse.click(x, y)

            if self._last_download_path:
                dl = self._last_download_path
                self._last_download_path = None
                return {"result": f"Downloaded file: {dl}", "media": [dl]}

            await asyncio.sleep(0.3)
            tree_text, _ = await self._extract_pruned_tree_async()
            return tree_text
        except Exception as e:
            return {"error": f"Click coordinates ({x}, {y}) failed: {e}"}

    def press_key(self, key: str) -> Any:
        self._reset_idle_watchdog()
        return self._run_async(self._press_key_async(key))

    async def _press_key_async(self, key: str) -> Any:
        await self._ensure_browser_async()
        try:
            await self._active_page.keyboard.press(key)
            await asyncio.sleep(0.3)
            tree_text, _ = await self._extract_pruned_tree_async()
            return tree_text
        except Exception as e:
            return {"error": f"Key press '{key}' failed: {e}"}

    def scroll(self, direction: str = "down", amount: int = 500) -> Any:
        self._reset_idle_watchdog()
        return self._run_async(self._scroll_async(direction, amount))

    async def _scroll_async(self, direction: str = "down", amount: int = 500) -> Any:
        await self._ensure_browser_async()
        dy = amount if direction.lower() == "down" else -amount

        try:
            if self.is_humanize:
                steps = 8
                step_dy = dy / steps
                for _ in range(steps):
                    await self._active_page.evaluate(f"window.scrollBy(0, {step_dy})")
                    await asyncio.sleep(0.02)
            else:
                await self._active_page.evaluate(f"window.scrollBy(0, {dy})")

            await asyncio.sleep(0.2)
            tree_text, _ = await self._extract_pruned_tree_async()
            return tree_text
        except Exception as e:
            return {"error": f"Scroll failed: {e}"}

    def screenshot(self, high_res: bool = False, show_overlay_cues: bool = True, full_page: bool = False) -> Any:
        self._reset_idle_watchdog()
        return self._run_async(self._screenshot_async(high_res, show_overlay_cues, full_page))

    async def _screenshot_async(self, high_res: bool = False, show_overlay_cues: bool = True, full_page: bool = False) -> Any:
        await self._ensure_browser_async()
        media_dir = paths.get_browser_screenshot_dir(self.agent_id)
        os.makedirs(media_dir, exist_ok=True)

        # Automatically prune screenshots and browser cache older than 24 hours
        try:
            self.clear_expired_cache(max_age_days=1.0)
        except Exception as e:
            logger.warning(f"Failed to clear expired browser cache: {e}")

        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:19]
        file_path = os.path.join(media_dir, f"browser_screenshot_{timestamp}.png")

        try:
            # Ensure elements are tagged with data-oa-id
            await self._active_page.evaluate(DOM_SCANNER_SCRIPT)

            if show_overlay_cues:
                await self._active_page.evaluate(SOM_OVERLAY_SCRIPT)

            await self._active_page.screenshot(path=file_path, full_page=full_page)

            if show_overlay_cues:
                # Remove overlay from DOM
                await self._active_page.evaluate("() => { const o = document.getElementById('oa-som-overlay'); if (o) o.remove(); }")

            # Check low token mode
            is_low_token = False
            if self.settings_manager:
                is_low_token = self.settings_manager.get("core.low-token-mode", False)

            # Process / downscale image
            if not high_res or is_low_token:
                try:
                    with Image.open(file_path) as im:
                        max_dim = self.screenshot_max_dim
                        if max(im.size) > max_dim:
                            im.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
                            im.save(file_path, "PNG")
                except Exception as e:
                    logger.warning(f"Failed to downscale screenshot: {e}")

            if is_low_token:
                return (
                    f"Screenshot saved to {file_path} (Low Token Mode active, media attachment omitted). "
                    "Note: Screenshots are temporary cache files and will be automatically deleted after 24 hours."
                )

            return {
                "result": (
                    f"Screenshot successfully saved to {file_path} (Set-of-Marks cues={'enabled' if show_overlay_cues else 'disabled'}). "
                    "Note: Screenshots are temporary cache files and will be automatically deleted after 24 hours. "
                    "Be sure to use or copy the screenshot to permanent storage (e.g. ~/Pictures/<YourName>/) if you need to retain it."
                ),
                "media": [file_path]
            }
        except Exception as e:
            return {"error": f"Screenshot failed: {e}"}

    def extract_content(self, mode: str = "markdown") -> str:
        self._reset_idle_watchdog()
        return self._run_async(self._extract_content_async(mode))

    async def _extract_content_async(self, mode: str = "markdown") -> str:
        await self._ensure_browser_async()
        try:
            html = await self._active_page.content()
            if mode.lower() == "html":
                return html
            try:
                from core.web_markdown import html_to_markdown

                return html_to_markdown(
                    html,
                    base_url=self._active_page.url or "",
                    mode="full",
                )
            except Exception as conv_exc:
                logger.debug(
                    f"BrowserManager: html_to_markdown fallback to DOM_MARKDOWN_SCRIPT: {conv_exc}"
                )
                return await self._active_page.evaluate(DOM_MARKDOWN_SCRIPT)
        except Exception as e:
            return f"Error extracting content: {e}"

    def wait_for(self, selector: Optional[str] = None, timeout: int = 10) -> Any:
        self._reset_idle_watchdog()
        return self._run_async(self._wait_for_async(selector, timeout))

    async def _wait_for_async(self, selector: Optional[str] = None, timeout: int = 10) -> Any:
        await self._ensure_browser_async()
        ms = timeout * 1000
        try:
            if selector:
                await self._active_page.wait_for_selector(selector, timeout=ms)
            else:
                await self._active_page.wait_for_load_state("networkidle", timeout=ms)
            tree_text, _ = await self._extract_pruned_tree_async()
            return tree_text
        except Exception as e:
            return {"error": f"Wait condition failed: {e}"}

    def list_tabs(self) -> str:
        self._reset_idle_watchdog()
        return self._run_async(self._list_tabs_async())

    async def _list_tabs_async(self) -> str:
        await self._ensure_browser_async()
        pages = [p for p in self._context.pages if not p.is_closed()]
        if not pages:
            return "No tabs open."

        lines = [f"Open Tabs ({len(pages)}):"]
        for idx, page in enumerate(pages):
            is_active = (page == self._active_page)
            try:
                title = await page.title()
            except Exception:
                title = "Untitled"
            url = page.url
            active_mark = " (active)" if is_active else ""
            lines.append(f'[{idx}] "{title}" - {url}{active_mark}')

        return "\n".join(lines)

    def switch_tab(self, index: int) -> Any:
        self._reset_idle_watchdog()
        return self._run_async(self._switch_tab_async(index))

    async def _switch_tab_async(self, index: int) -> Any:
        await self._ensure_browser_async()
        pages = [p for p in self._context.pages if not p.is_closed()]
        if not (0 <= index < len(pages)):
            return {"error": f"Tab index {index} out of range (0 to {len(pages) - 1})."}

        self._active_page = pages[index]
        await self._active_page.bring_to_front()
        tree_text, _ = await self._extract_pruned_tree_async()
        return f"Switched to tab [{index}]:\n\n{tree_text}"

    def clear_cache(self, domain: Optional[str] = None) -> str:
        self._reset_idle_watchdog()
        return self._run_async(self._clear_cache_async(domain))

    async def _clear_cache_async(self, domain: Optional[str] = None) -> str:
        await self._ensure_browser_async()
        try:
            if domain:
                # Clear cookies matching domain
                cookies = await self._context.cookies()
                matching_cookies = [c for c in cookies if domain in c.get("domain", "")]
                if matching_cookies:
                    await self._context.clear_cookies(domain=domain)

                # Clear local storage on active page if same domain
                if self._active_page and domain in self._active_page.url:
                    await self._active_page.evaluate("() => { try { localStorage.clear(); sessionStorage.clear(); } catch(e){} }")
                return f"Browser cache and cookies cleared for domain: {domain}"
            else:
                await self._context.clear_cookies()
                cache_dir = paths.get_browser_cache_dir(self.agent_id)
                if os.path.exists(cache_dir):
                    import shutil
                    shutil.rmtree(cache_dir, ignore_errors=True)

                # Clear screenshot files in media directory
                screenshot_dir = paths.get_browser_screenshot_dir(self.agent_id)
                if os.path.exists(screenshot_dir):
                    import shutil
                    shutil.rmtree(screenshot_dir, ignore_errors=True)
                    os.makedirs(screenshot_dir, exist_ok=True)

                # Clear Camoucat internal HTTP cache and startup cache
                data_dir = paths.get_browser_data_dir(self.agent_id)
                for sub in ["cache2", "startupCache"]:
                    sdir = os.path.join(data_dir, sub)
                    if os.path.exists(sdir):
                        import shutil
                        shutil.rmtree(sdir, ignore_errors=True)

                return "All browser cookies, screenshots, and persistent cache cleared."
        except Exception as e:
            return f"Error clearing cache: {e}"

    def clear_expired_cache(self, max_age_days: float = 1.0) -> None:
        """Prunes browser screenshots and cached assets older than max_age_days (default 24h)."""
        from core.cache_manager import CacheManager
        try:
            # 1. Prune screenshots in media directory
            screenshot_dir = paths.get_browser_screenshot_dir(self.agent_id)
            if os.path.exists(screenshot_dir):
                CacheManager.clear_expired(screenshot_dir, max_age_days=max_age_days)

            # 2. Prune browser cache directory
            cache_dir = paths.get_browser_cache_dir(self.agent_id)
            if os.path.exists(cache_dir):
                CacheManager.clear_expired(cache_dir, max_age_days=max_age_days, recursive=True)

            # 3. Prune Camoucat internal HTTP cache and startup cache in browser_data
            data_dir = paths.get_browser_data_dir(self.agent_id)
            for sub_name in ["cache2", "startupCache"]:
                sub_dir = os.path.join(data_dir, sub_name)
                if os.path.exists(sub_dir):
                    CacheManager.clear_expired(sub_dir, max_age_days=max_age_days, recursive=True)
        except Exception as e:
            logger.warning(f"BrowserManager: Error clearing expired cache: {e}")

    def close(self) -> str:
        """Closes the browser session to immediately reclaim memory."""
        self._run_async(self._close_browser_async(), timeout=10)
        return "Browser session closed successfully."
