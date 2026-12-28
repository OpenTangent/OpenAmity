import functools
import gc
import os
from pathlib import Path
import re
import shutil
import socket
import sys
import tempfile
import types
import zlib
import pytest

_REPO_ROOT = Path(__file__).resolve().parent.parent
_TESTS_DIR = Path(__file__).resolve().parent
if str(_TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(_TESTS_DIR))
from _suite_domains import classify_item_markers_fast


# Always run Qt headless in test processes without importing PySide6 eagerly.
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
if os.environ.get("PYTEST_XDIST_WORKER"):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")

_READONLY_CACHE_SUBDIRS = ("chroma", "camoucat", "camoufox", "camoucore", "puppeteer")
_TOKEN_RE = re.compile(r"[a-z0-9]+")
_EMBED_STOPWORDS = frozenset(
    {
        "a", "an", "the", "and", "or", "but", "of", "to", "in", "for", "on",
        "with", "is", "are", "was", "were", "be", "been", "by", "at", "as",
        "it", "its", "this", "that", "from", "into", "about",
    }
)


def _module_gui_flags(mod) -> tuple[bool, bool]:
    """Return (imports_pyside6, imports_gui) for a collected test module without disk I/O."""
    if mod is None:
        return False, False
    has_pyside = False
    has_gui = False
    for val in vars(mod).values():
        if isinstance(val, types.ModuleType):
            name = val.__name__
        else:
            name = getattr(val, "__module__", "")
            if not isinstance(name, str):
                continue
        if name == "PySide6" or name.startswith("PySide6."):
            has_pyside = True
        elif name == "gui" or name.startswith("gui."):
            has_gui = True
        if has_pyside and has_gui:
            break
    return has_pyside, has_gui


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(config, items):
    """Auto-apply domain/tier markers and optimize pytest-xdist --dist loadgroup scheduling.

    Runs after pytest-randomly's wrapper shuffle (tryfirst wrapper) and BEFORE
    pytest's built-in `_pytest.mark` deselect hook, so `-m <marker>` filters honor
    every auto-applied marker cleanly:
    - Auto-tags `unit`, `core`, `tools`, `workers`, `gui`, `integration`, `slow`, `evals`.
    - Under `--dist loadgroup`, balances shared session-fixture & heavy groups across
      workers (`settings_panel`, `gui`, `cip_forge`, `browser`, plus `onnx_semantic`
      when `browser` is absent).
    - Keeps the session-closing browser test last within the `browser` group so
      Camoucat cold-boots only once per run.
    """
    module_flags_cache = {}
    for item in items:
        mod = getattr(item, "module", None)
        if mod not in module_flags_cache:
            module_flags_cache[mod] = _module_gui_flags(mod)
        has_pyside, has_gui = module_flags_cache[mod]
        try:
            rel_path = Path(str(item.path)).resolve().relative_to(_REPO_ROOT).as_posix()
        except ValueError:
            rel_path = str(item.path).replace("\\", "/")

        existing = {m.name for m in item.iter_markers()}
        orig_name = getattr(item, "originalname", None) or item.name.split("[", 1)[0]
        fnames = getattr(item, "fixturenames", ())
        auto_markers = classify_item_markers_fast(
            rel_path,
            orig_name,
            fnames,
            has_pyside,
            has_gui,
            existing,
        )
        for mark_name in auto_markers - existing:
            item.add_marker(getattr(pytest.mark, mark_name))

    def _browser_close_last_key(item):
        if item.name == "test_browser_navigation_interaction_and_content":
            return 1
        return 0

    markexpr = str(getattr(config.option, "markexpr", "") or "")
    has_browser_group = (
        "not slow" not in markexpr
        and "not integration" not in markexpr
        and any(
            item.get_closest_marker("xdist_group") is not None
            and item.get_closest_marker("xdist_group").args == ("browser",)
            for item in items
        )
    )
    if has_browser_group:
        items.sort(key=_browser_close_last_key)

    is_loadgroup = bool(getattr(config.option, "loadgroup", False)) or (
        getattr(config.option, "dist", "no") == "loadgroup"
    )
    if not is_loadgroup or len(items) < 8:
        return

    has_settings_panel = (
        "not gui" not in markexpr
        and any(
            "settings_panel" in getattr(item, "fixturenames", ())
            for item in items
        )
    )

    gui_counter = 0
    for item in items:
        if item.get_closest_marker("xdist_group") is not None:
            continue
        fname = Path(str(item.path)).name
        fnames = set(getattr(item, "fixturenames", ()))

        if has_settings_panel and "settings_panel" in fnames:
            item.add_marker(pytest.mark.xdist_group("settings_panel"))
        elif has_browser_group:
            # Full-suite 4-worker balance: settings_panel (gw0), gui (gw1), cip_forge (gw2), browser (gw3)
            if item.get_closest_marker("gui") is not None or "qapp" in fnames:
                item.add_marker(pytest.mark.xdist_group("gui"))
            elif fname in ("test_step16b_core_proposals.py", "test_step15_engram_forge.py"):
                item.add_marker(pytest.mark.xdist_group("cip_forge"))
        elif has_settings_panel:
            # --quick 4-worker balance: settings_panel (gw0), gui (gw1), onnx_semantic (gw2), id_tx (gw3)
            # Only 2 workers import PySide6/Qt; gw2 & gw3 stay 100% headless.
            if item.get_closest_marker("gui") is not None or "qapp" in fnames:
                item.add_marker(pytest.mark.xdist_group("gui"))
            elif (
                fname in ("test_morpho_v2_extensions.py", "test_palace_fts.py")
                or (
                    fname == "test_memory_regressions.py"
                    and item.name == "test_anchor_caching_and_corpus_invalidation"
                )
            ):
                item.add_marker(pytest.mark.xdist_group("onnx_semantic"))
            elif fname == "test_identity_transactions.py":
                item.add_marker(pytest.mark.xdist_group("id_tx"))
        else:
            # --fast 4-worker balance: dispatch heaviest headless modules at t=0 so none land at the tail
            if (
                fname in ("test_morpho_v2_extensions.py", "test_palace_fts.py")
                or (
                    fname == "test_memory_regressions.py"
                    and item.name == "test_anchor_caching_and_corpus_invalidation"
                )
            ):
                item.add_marker(pytest.mark.xdist_group("onnx_semantic"))
            elif fname == "test_identity_transactions.py":
                item.add_marker(pytest.mark.xdist_group("id_tx"))
            elif fname == "test_backup_manager.py":
                item.add_marker(pytest.mark.xdist_group("backup_mgr"))
            elif fname == "test_email_pulse_routing.py":
                item.add_marker(pytest.mark.xdist_group("email_pulse"))


_original_socket_connect = socket.socket.connect
_original_socket_connect_ex = socket.socket.connect_ex
_allow_whatsapp_daemon = False
_qt_theme_initialized = False


def _assert_loopback_or_unix_socket(sock, address):
    """Permit AF_UNIX and loopback sockets; fail closed on any external host."""
    af_unix = getattr(socket, "AF_UNIX", None)
    if af_unix is not None and getattr(sock, "family", None) == af_unix:
        return
    if isinstance(address, tuple) and len(address) >= 2:
        host = str(address[0])
        allowed_hosts = ("127.0.0.1", "localhost", "::1", "0.0.0.0", "", "::")
        if (
            host not in allowed_hosts
            and not host.startswith("127.")
            and not host.startswith("::ffff:127.")
        ):
            raise RuntimeError(
                f"External network call forbidden during test execution: connection to {address} blocked. "
                "Ensure all API and external network calls are mocked."
            )


@pytest.fixture(autouse=True, scope="session")
def block_external_network():
    """Strict safety guard: prevents tests from making external network or API calls.

    Intercepts BOTH socket.socket.connect and socket.socket.connect_ex.
    Only AF_UNIX IPC and loopback connections (127.0.0.1, localhost, ::1) are allowed.
    Any attempt to reach external services raises RuntimeError immediately,
    guaranteeing zero test token cost.
    """
    def guarded_connect(self, address):
        _assert_loopback_or_unix_socket(self, address)
        return _original_socket_connect(self, address)

    def guarded_connect_ex(self, address):
        _assert_loopback_or_unix_socket(self, address)
        return _original_socket_connect_ex(self, address)

    socket.socket.connect = guarded_connect
    socket.socket.connect_ex = guarded_connect_ex
    try:
        yield
    finally:
        socket.socket.connect = _original_socket_connect
        socket.socket.connect_ex = _original_socket_connect_ex


def _symlink_readonly_asset_caches(real_cache_root: Path, temp_cache_dir: Path) -> None:
    """Symlink pre-downloaded model/browser caches into an isolated XDG_CACHE_HOME."""
    for sub in _READONLY_CACHE_SUBDIRS:
        src = real_cache_root / sub
        dst = temp_cache_dir / sub
        if src.exists() and not dst.exists() and not dst.is_symlink():
            try:
                os.symlink(src, dst)
            except OSError:
                pass


def _cleanup_temp_cache_dir(temp_cache_dir: str) -> None:
    """Unlink read-only cache symlinks explicitly before removing the temp cache dir."""
    cache_path = Path(temp_cache_dir)
    for sub in _READONLY_CACHE_SUBDIRS:
        link = cache_path / sub
        if link.is_symlink():
            try:
                link.unlink()
            except OSError:
                pass
    shutil.rmtree(temp_cache_dir, ignore_errors=True)


@pytest.fixture(autouse=True, scope="session")
def isolate_xdg_data_for_tests():
    """Safety guard: isolates XDG_DATA_HOME and XDG_CACHE_HOME per pytest worker.

    Ensures tests never mutate real user data (~/.var/app/com.openamity.OpenAmity/data)
    or contend on ~/.cache across xdist workers, while symlinking pre-downloaded
    chroma/camoucat/camoufox/camoucore/puppeteer caches so models and browsers are never re-downloaded.
    """
    worker_id = os.environ.get("PYTEST_XDIST_WORKER", "master")
    temp_xdg_data = tempfile.mkdtemp(prefix=f"openamity_pytest_data_{worker_id}_")
    temp_xdg_cache = tempfile.mkdtemp(prefix=f"openamity_pytest_cache_{worker_id}_")

    old_xdg_data = os.environ.get("XDG_DATA_HOME")
    old_xdg_cache = os.environ.get("XDG_CACHE_HOME")

    real_cache_root = Path(old_xdg_cache) if old_xdg_cache else (Path.home() / ".cache")
    _symlink_readonly_asset_caches(real_cache_root, Path(temp_xdg_cache))

    os.environ["XDG_DATA_HOME"] = temp_xdg_data
    os.environ["XDG_CACHE_HOME"] = temp_xdg_cache

    try:
        yield temp_xdg_data
    finally:
        if old_xdg_data is not None:
            os.environ["XDG_DATA_HOME"] = old_xdg_data
        else:
            os.environ.pop("XDG_DATA_HOME", None)

        if old_xdg_cache is not None:
            os.environ["XDG_CACHE_HOME"] = old_xdg_cache
        else:
            os.environ.pop("XDG_CACHE_HOME", None)

        shutil.rmtree(temp_xdg_data, ignore_errors=True)
        _cleanup_temp_cache_dir(temp_xdg_cache)


@pytest.fixture(autouse=True, scope="session")
def block_whatsapp_daemon_spawn():
    """Safety guard: prevents tests from accidentally spawning real Node.js / Puppeteer
    headless Chrome WhatsApp daemon subprocesses (e.g. when Cerebrum loads WhatsAppSkill).

    By default, WhatsAppDaemon.start, _do_start, and restart are fast no-ops that spawn
    zero processes. Tests in tests/test_whatsapp_daemon.py or marked with
    @pytest.mark.allow_whatsapp_daemon may invoke the real methods (typically with
    subprocess.Popen mocked).
    """
    from core.whatsapp_daemon import WhatsAppDaemon

    orig_start = WhatsAppDaemon.start
    orig_do_start = WhatsAppDaemon._do_start
    orig_restart = WhatsAppDaemon.restart

    @functools.wraps(orig_start)
    def guarded_start(self, *args, **kwargs):
        if _allow_whatsapp_daemon:
            return orig_start(self, *args, **kwargs)
        return None

    @functools.wraps(orig_do_start)
    def guarded_do_start(self, *args, **kwargs):
        if _allow_whatsapp_daemon:
            return orig_do_start(self, *args, **kwargs)
        return None

    @functools.wraps(orig_restart)
    def guarded_restart(self, *args, **kwargs):
        if _allow_whatsapp_daemon:
            return orig_restart(self, *args, **kwargs)
        return None

    WhatsAppDaemon.start = guarded_start
    WhatsAppDaemon._do_start = guarded_do_start
    WhatsAppDaemon.restart = guarded_restart
    try:
        yield
    finally:
        WhatsAppDaemon.start = orig_start
        WhatsAppDaemon._do_start = orig_do_start
        WhatsAppDaemon.restart = orig_restart


@pytest.fixture(autouse=True)
def configure_whatsapp_daemon_guard(request):
    """Enables WhatsAppDaemon.start/_do_start/restart only for test_whatsapp_daemon.py
    or tests explicitly marked @pytest.mark.allow_whatsapp_daemon.
    """
    global _allow_whatsapp_daemon
    prev = _allow_whatsapp_daemon
    is_wa_daemon_test = Path(str(request.path)).name == "test_whatsapp_daemon.py"
    has_marker = request.node.get_closest_marker("allow_whatsapp_daemon") is not None
    _allow_whatsapp_daemon = is_wa_daemon_test or has_marker
    try:
        yield
    finally:
        _allow_whatsapp_daemon = prev


def destroy_qt_widget(widget) -> None:
    """Safely stop child QTimers on a widget and schedule/flush deferred deletion."""
    qt_widgets = sys.modules.get("PySide6.QtWidgets")
    if qt_widgets is None or widget is None:
        return
    try:
        from PySide6.QtCore import QEvent, QTimer
        from shiboken6 import isValid
    except ImportError:
        return
    app = qt_widgets.QApplication.instance()
    if app is None:
        return
    try:
        if isValid(widget):
            try:
                setattr(widget, "_pytest_keep_alive", False)
            except Exception:
                pass
            for timer in widget.findChildren(QTimer):
                try:
                    if isValid(timer) and timer.isActive():
                        timer.stop()
                except RuntimeError:
                    pass
            widget.close()
            widget.deleteLater()
        app.sendPostedEvents(None, QEvent.DeferredDelete)
        app.processEvents()
    except RuntimeError:
        pass


def _stop_all_widget_timers(app, QTimer, isValid) -> None:
    """Stop every active QTimer owned by any live widget or QApplication object tree."""
    seen: set[int] = set()
    roots = list(app.topLevelWidgets()) + list(app.allWidgets()) + [app]
    for root in roots:
        rid = id(root)
        if rid in seen or not isValid(root):
            continue
        seen.add(rid)
        try:
            for timer in root.findChildren(QTimer):
                try:
                    if isValid(timer) and timer.isActive():
                        timer.stop()
                except RuntimeError:
                    pass
        except RuntimeError:
            pass


@pytest.fixture(autouse=True)
def cleanup_qt_state():
    """Stops active QTimers and cleanly destroys top-level Qt widgets after each test.

    Runs strictly when PySide6.QtWidgets is already imported AND a QApplication
    instance exists (zero Qt overhead on headless tests). Explicitly stops all child
    QTimers before closing/deleting widgets and flushes QEvent.DeferredDelete before
    processEvents() to prevent QTimerInfoList::activateTimers UAF SIGSEGVs.
    """
    yield
    qt_widgets = sys.modules.get("PySide6.QtWidgets")
    if qt_widgets is None:
        return
    try:
        app = qt_widgets.QApplication.instance()
        if app is None:
            return
        from PySide6.QtCore import QEvent, QTimer
        from shiboken6 import isValid

        # 1. Stop every repeating child QTimer first so none can fire during teardown.
        _stop_all_widget_timers(app, QTimer, isValid)

        # 2. Drain any pending 0ms singleShot callbacks while widgets are still valid,
        #    then re-stop any timers that callbacks may have re-armed.
        app.processEvents()
        _stop_all_widget_timers(app, QTimer, isValid)

        # 3. Close and delete all non-persistent top-level widgets.
        import logging
        root_logger = logging.getLogger()
        for w in list(app.topLevelWidgets()):
            if not isValid(w):
                continue
            if getattr(w, "_pytest_keep_alive", False):
                try:
                    w.hide()
                except RuntimeError:
                    pass
                continue
            # Detach MainWindow logging/stream redirections before deletion.
            qt_logger = getattr(w, "qt_logger", None)
            if qt_logger is not None:
                try:
                    root_logger.removeHandler(qt_logger)
                except Exception:
                    pass
            stdout_logger = getattr(w, "stdout_logger", None)
            if stdout_logger is not None and sys.stdout is stdout_logger:
                sys.stdout = stdout_logger.stream
            stderr_logger = getattr(w, "stderr_logger", None)
            if stderr_logger is not None and sys.stderr is stderr_logger:
                sys.stderr = stderr_logger.stream
            # Ensure MainWindow.close() accepts immediately during teardown.
            if hasattr(w, "_shutting_down"):
                try:
                    w._shutting_down = True
                except RuntimeError:
                    pass
            try:
                w.close()
            except RuntimeError:
                pass
            try:
                w.deleteLater()
            except RuntimeError:
                pass

        # 4. Flush DeferredDelete and event queue twice to clear cascading deletes.
        app.sendPostedEvents(None, QEvent.DeferredDelete)
        app.processEvents()
        _stop_all_widget_timers(app, QTimer, isValid)
        app.sendPostedEvents(None, QEvent.DeferredDelete)
        app.processEvents()
    except (ImportError, RuntimeError):
        pass


def _reset_loaded_singletons_and_threads() -> None:
    """Clear process-global singletons and stop weakref-tracked background threads."""
    # Stop tracked AgentManagers (ChatroomWatchNotifier timers + HookServer threads).
    am_mod = sys.modules.get("core.agent_manager")
    if am_mod is not None:
        live_ams = getattr(am_mod.AgentManager, "_live_instances", None)
        if live_ams is not None:
            for am in list(live_ams):
                try:
                    if hasattr(am, "stop_chatroom_notifier"):
                        am.stop_chatroom_notifier()
                except Exception:
                    pass
                try:
                    if hasattr(am, "stop_hook_server"):
                        am.stop_hook_server()
                except Exception:
                    pass
            live_ams.clear()

    # Stop tracked AmityOrchestrators and join their gc_loop threads cleanly.
    orch_mod = sys.modules.get("core.orchestrator")
    if orch_mod is not None:
        live_orchs = getattr(orch_mod.AmityOrchestrator, "_live_instances", None)
        if live_orchs is not None:
            for orch in list(live_orchs):
                try:
                    orch._shutdown_flag = True
                except Exception:
                    pass
                try:
                    evt = getattr(orch, "_shutdown_event", None)
                    if evt is not None:
                        evt.set()
                except Exception:
                    pass
                try:
                    pe = getattr(orch, "pulse_engine", None)
                    if pe is not None and hasattr(pe, "stop"):
                        pe.stop()
                except Exception:
                    pass
                try:
                    tts = getattr(orch, "tts_worker", None)
                    if tts is not None and hasattr(tts, "stop"):
                        tts.stop()
                except Exception:
                    pass
                try:
                    em = getattr(orch, "email_monitor", None)
                    if em is not None and hasattr(em, "stop"):
                        em.stop()
                except Exception:
                    pass
                try:
                    cerebrum = getattr(orch, "cerebrum", None)
                    if cerebrum is not None and hasattr(cerebrum, "shutdown"):
                        cerebrum.shutdown()
                except Exception:
                    pass
                try:
                    gc_t = getattr(orch, "_subagent_gc_thread", None)
                    if gc_t is not None and gc_t.is_alive():
                        gc_t.join(timeout=0.5)
                except Exception:
                    pass
            live_orchs.clear()

    # Stop any standalone PulseEngine instances created outside an orchestrator.
    pe_mod = sys.modules.get("core.pulse_engine")
    if pe_mod is not None:
        live_pes = getattr(pe_mod.PulseEngine, "_live_instances", None)
        if live_pes is not None:
            for pe in list(live_pes):
                try:
                    pe.stop()
                except Exception:
                    pass
                try:
                    st = getattr(pe, "schedule_thread", None)
                    if st is not None and st.is_alive():
                        st.join(timeout=0.5)
                except Exception:
                    pass
            live_pes.clear()

    # Clear singleton/multiton caches for already-imported core modules only.
    sm_mod = sys.modules.get("core.settings_manager")
    if sm_mod is not None and hasattr(sm_mod.SettingsManager, "clear_instances"):
        try:
            sm_mod.SettingsManager.clear_instances()
        except Exception:
            pass

    cm_mod = sys.modules.get("core.chatroom_manager")
    if cm_mod is not None:
        try:
            if hasattr(cm_mod.ChatroomManager, "reset_instance"):
                cm_mod.ChatroomManager.reset_instance()
            else:
                cm_mod.ChatroomManager._instance = None
        except Exception:
            pass

    ch_mod = sys.modules.get("core.chat_history_manager")
    if ch_mod is not None and hasattr(ch_mod.ChatHistoryManager, "clear_instances"):
        try:
            ch_mod.ChatHistoryManager.clear_instances()
        except Exception:
            pass

    ao_mod = sys.modules.get("core.audio_output")
    if ao_mod is not None:
        try:
            ctrl_cls = getattr(ao_mod, "SpeechPlaybackController", None)
            if ctrl_cls is not None:
                if hasattr(ctrl_cls, "reset_instance"):
                    ctrl_cls.reset_instance()
                else:
                    ctrl_cls._instance = None
        except Exception:
            pass

    bm_mod = sys.modules.get("core.backup_manager")
    if bm_mod is not None:
        try:
            btm_cls = getattr(bm_mod, "BackupTaskManager", None)
            if btm_cls is not None:
                inst = getattr(btm_cls, "_instance", None)
                if inst is not None:
                    tasks = getattr(inst, "_tasks", None) or {}
                    for task in list(tasks.values()):
                        try:
                            if hasattr(task, "cancel"):
                                task.cancel()
                        except Exception:
                            pass
                btm_cls._instance = None
        except Exception:
            pass

    wa_mod = sys.modules.get("core.whatsapp_daemon")
    if wa_mod is not None:
        try:
            wd_cls = getattr(wa_mod, "WhatsAppDaemon", None)
            if wd_cls is not None and hasattr(wd_cls, "_instances"):
                wd_cls._instances.clear()
        except Exception:
            pass


@pytest.fixture(autouse=True)
def reset_global_singletons():
    """Resets global singleton/multiton caches and stops leaked background threads after each test."""
    yield
    _reset_loaded_singletons_and_threads()


@pytest.fixture(scope="session")
def qapp():
    """Shared lazy session-scoped QApplication with OpenAmity dark theme."""
    global _qt_theme_initialized
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    from PySide6.QtWidgets import QApplication
    from gui.theme import setup_app_theme

    app = QApplication.instance()
    if app is None:
        app = QApplication(["-platform", "offscreen"])
        setup_app_theme(app)
        _qt_theme_initialized = True
    elif not _qt_theme_initialized and not app.topLevelWidgets():
        setup_app_theme(app)
        _qt_theme_initialized = True
    return app


@pytest.fixture(autouse=True)
def _auto_qapp_for_gui_marker(request):
    """Lazily initialize qapp only for tests explicitly marked @pytest.mark.gui."""
    if request.node.get_closest_marker("gui") is not None:
        request.getfixturevalue("qapp")


@pytest.fixture
def isolated_agent_env(tmp_path, monkeypatch):
    """Clean per-test isolated XDG data/cache environment with a pre-created agent directory."""
    from config import paths

    _reset_loaded_singletons_and_threads()

    app_data = tmp_path / "data"
    app_cache = tmp_path / "cache"
    agent_id = "test-agent"
    agent_dir = app_data / "agents" / agent_id
    app_data.mkdir(parents=True, exist_ok=True)
    app_cache.mkdir(parents=True, exist_ok=True)
    agent_dir.mkdir(parents=True, exist_ok=True)

    # Preserve read-only asset cache symlinks inside the per-test cache dir.
    current_cache = os.environ.get("XDG_CACHE_HOME")
    cache_source = Path(current_cache) if current_cache else (Path.home() / ".cache")
    _symlink_readonly_asset_caches(cache_source, app_cache)

    app_data_str = str(app_data)
    app_cache_str = str(app_cache)

    monkeypatch.setenv("XDG_DATA_HOME", app_data_str)
    monkeypatch.setenv("XDG_CACHE_HOME", app_cache_str)
    monkeypatch.setattr(paths, "get_app_data_dir", lambda: app_data_str)
    monkeypatch.setattr(paths, "get_app_cache_dir", lambda: app_cache_str)

    try:
        yield {
            "root": tmp_path,
            "app_data": app_data_str,
            "app_cache": app_cache_str,
            "agent_id": agent_id,
            "agent_dir": str(agent_dir),
        }
    finally:
        for sub in _READONLY_CACHE_SUBDIRS:
            link = app_cache / sub
            if link.is_symlink():
                try:
                    link.unlink()
                except OSError:
                    pass
        _reset_loaded_singletons_and_threads()


def _fast_hash_embed_documents(documents, dim: int = 384):
    """Deterministic 384-d unit-norm hashed-token float32 embeddings (~0.05 ms/call).

    Preserves lexical overlap cosine similarity (identical texts -> 1.0, shared tokens ->
    positive similarity, disjoint texts -> ~0.0) without invoking ONNX Runtime.
    """
    import numpy as np

    n = len(documents)
    out = np.zeros((n, dim), dtype=np.float32)
    for row_idx, doc in enumerate(documents):
        text = str(doc or "").lower()
        raw_tokens = _TOKEN_RE.findall(text)
        tokens = [t for t in raw_tokens if t not in _EMBED_STOPWORDS] or raw_tokens
        if not tokens:
            out[row_idx, 0] = 1.0
            continue
        vec = out[row_idx]
        for tok in tokens:
            h = zlib.crc32(tok.encode("utf-8")) & 0xFFFFFFFF
            bucket = h % dim
            sign = 1.0 if ((h >> 16) & 1) == 0 else -1.0
            vec[bucket] += sign
        norm = float(np.linalg.norm(vec))
        if norm > 1e-9:
            vec /= norm
        else:
            vec[0] = 1.0
    return out


@pytest.fixture
def fast_mempalace_embedder(monkeypatch):
    """Replaces ONNXMiniLM_L6_V2 inference with a fast deterministic 384-d hash embedder.

    Opt-in fixture for metadata/STM/mirror/FTS5/graph/backup tests that do not test
    real neural semantic similarity. Automatically restores real ONNX after each test.
    """
    from chromadb.utils.embedding_functions.onnx_mini_lm_l6_v2 import ONNXMiniLM_L6_V2

    def _fast_forward(self, documents, batch_size=32):
        return _fast_hash_embed_documents(documents, dim=384)

    monkeypatch.setattr(ONNXMiniLM_L6_V2, "_forward", _fast_forward)
    monkeypatch.setattr(
        ONNXMiniLM_L6_V2, "_download_model_if_not_exists", lambda self: None
    )
    yield _fast_hash_embed_documents


@pytest.fixture(scope="session")
def session_browser_manager():
    """Shared session-scoped Camoucat BrowserManager for xdist_group('browser') tests.

    Avoids redundant cold Camoucat launches across browser integration modules while
    guaranteeing deterministic browser + event-loop shutdown at session end.
    """
    from core.browser_manager import BrowserManager

    class _BrowserTestOrchestrator:
        def __init__(self, agent_id: str):
            self.agent_id = agent_id
            self.agent_name = "Nova"
            self.settings_manager = None
            self.cerebrum = None

    orch = _BrowserTestOrchestrator(agent_id=f"test_browser_shared_{os.getpid()}")
    mgr = BrowserManager(orchestrator=orch)
    # Disable stealth mouse-animation humanization on local file:// test pages.
    orig_get_setting = mgr._get_setting
    mgr._get_setting = lambda key, default=None: False if key == "humanize" else orig_get_setting(key, default)
    yield mgr
    mgr.shutdown()


def _snapshot_preset_ui_state(panel) -> tuple:
    """Capture every widget state mutated by `select_preset('amy', populate_ui=True)`."""
    return (
        getattr(panel, "selected_preset_id", None),
        panel.ui_agent_name.text() if hasattr(panel, "ui_agent_name") else None,
        panel.ui_gender.currentIndex() if hasattr(panel, "ui_gender") else None,
        panel.ui_archetype.text() if hasattr(panel, "ui_archetype") else None,
        panel.ui_base_personality.toPlainText() if hasattr(panel, "ui_base_personality") else None,
        tuple(panel.ui_core_values.get_items()) if hasattr(panel, "ui_core_values") else None,
        tuple(panel.ui_overarching_goals.get_items()) if hasattr(panel, "ui_overarching_goals") else None,
        panel.ui_fallback_voice.text() if hasattr(panel, "ui_fallback_voice") else None,
        panel.ui_tts_gender.currentIndex() if hasattr(panel, "ui_tts_gender") else None,
        panel.ui_tts_age.currentIndex() if hasattr(panel, "ui_tts_age") else None,
        panel.ui_tts_accent.currentIndex() if hasattr(panel, "ui_tts_accent") else None,
        panel.ui_tts_custom_accent.text() if hasattr(panel, "ui_tts_custom_accent") else None,
        panel.ui_tts_style.currentIndex() if hasattr(panel, "ui_tts_style") else None,
        panel.ui_tts_custom_style.text() if hasattr(panel, "ui_tts_custom_style") else None,
        panel.ui_voice_prompt.toPlainText() if hasattr(panel, "ui_voice_prompt") else None,
        panel.ui_voice.text() if hasattr(panel, "ui_voice") else None,
        panel.ui_tts_base_voice.currentIndex() if hasattr(panel, "ui_tts_base_voice") else None,
        panel.ui_tts_custom_voice_id.text() if hasattr(panel, "ui_tts_custom_voice_id") else None,
        panel.ui_agency_limit.value() if hasattr(panel, "ui_agency_limit") else None,
    )


def reset_settings_panel(panel) -> None:
    """Reset a shared SettingsPanelWidget back to pristine freshly-constructed defaults (~5 ms)."""
    from PySide6.QtWidgets import QLineEdit
    from core.config_manager import ConfigManager

    if hasattr(panel, "whatsapp_timer") and panel.whatsapp_timer.isActive():
        panel.whatsapp_timer.stop()

    panel._is_loading = True
    try:
        panel.hide()
        panel.set_wizard_mode(False)
        panel.set_section(0)
        panel.settings = None
        panel.agent_manager = None

        # Disconnect any test-level signal listeners without touching internal slots.
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            for sig_name in ("wizard_finished", "wizard_cancelled", "settings_saved", "close_requested", "agent_restored"):
                sig = getattr(panel, sig_name, None)
                if sig is not None:
                    try:
                        sig.disconnect()
                    except (RuntimeError, TypeError):
                        pass

        # Restore OpenRouter model lists only if a test mutated them.
        orig_models = getattr(panel, "_pytest_orig_openrouter_models", None)
        if orig_models is not None and (
            panel._openrouter_models_list != orig_models
            or getattr(panel, "_openrouter_powerful_models_list", None) != orig_models
            or panel._openrouter_light_models_list != orig_models
        ):
            panel._openrouter_powerful_models_list = list(orig_models)
            panel._openrouter_models_list = list(orig_models)
            panel._openrouter_light_models_list = list(orig_models)
            panel._refresh_openrouter_provider_dropdowns()

        orig_img_models = getattr(panel, "_pytest_orig_openrouter_image_models", None)
        if orig_img_models is not None and panel._openrouter_image_models_list != orig_img_models:
            panel._openrouter_image_models_list = list(orig_img_models)
            panel._refresh_openrouter_image_provider_dropdowns()

        orig_or_prov = getattr(panel, "_pytest_orig_or_provider", None)
        if orig_or_prov and panel.ui_openrouter_provider.currentText() != orig_or_prov:
            panel.ui_openrouter_provider.setCurrentText(orig_or_prov)
        orig_or_light_prov = getattr(panel, "_pytest_orig_or_light_provider", None)
        if orig_or_light_prov and panel.ui_openrouter_light_provider.currentText() != orig_or_light_prov:
            panel.ui_openrouter_light_provider.setCurrentText(orig_or_light_prov)

        # Clear API keys and key-sync trackers.
        panel._last_synced_gemini_voice_key = ""
        panel._last_synced_gemini_key = ""
        panel._last_synced_openrouter_key = ""
        for attr in (
            "ui_gemini_api_key",
            "ui_claude_api_key",
            "ui_chatgpt_api_key",
            "ui_deepseek_api_key",
            "ui_openrouter_api_key",
            "ui_gemini_tts_api_key",
            "ui_media_gemini_api_key",
            "ui_media_openrouter_api_key",
            "ui_email_address",
            "ui_email_display_name",
            "ui_email_password",
            "ui_tts_custom_voice_id",
        ):
            w = getattr(panel, attr, None)
            if w is not None:
                w.clear()

        # Restore combo item lists if a previous test mutated them via *_models_fetched.
        orig_combos = getattr(panel, "_pytest_orig_combo_items", None) or {}
        for _attr, _orig_items in orig_combos.items():
            _cb = getattr(panel, _attr, None)
            if _cb is None:
                continue
            _cur_items = [_cb.itemText(i) for i in range(_cb.count())]
            if _cur_items != _orig_items:
                _cb.blockSignals(True)
                _cb.clear()
                _cb.addItems(_orig_items)
                _cb.blockSignals(False)

        # Reset provider accordion & model controls to Gemini default.
        panel._select_provider("gemini")
        for prov in ("gemini", "claude", "chatgpt", "deepseek"):
            for suffix in ("powerful_model", "model", "light_model"):
                cb = getattr(panel, f"ui_{prov}_{suffix}", None)
                if cb is not None and cb.count() > 0:
                    cb.setCurrentIndex(0)
                ce = getattr(panel, f"ui_{prov}_custom_{suffix}", None)
                if ce is not None:
                    ce.clear()
                    ce.hide()
            for t_attr, t_def in (
                (f"ui_{prov}_powerful_thinking_level", "high"),
                (f"ui_{prov}_thinking_level", "low"),
                (f"ui_{prov}_light_thinking_level", "low"),
            ):
                tc = getattr(panel, t_attr, None)
                if tc is not None and tc.count() > 0:
                    t_idx = tc.findText(t_def)
                    tc.setCurrentIndex(t_idx if t_idx >= 0 else 0)
            fb = getattr(panel, f"ui_{prov}_fetch_btn", None)
            if fb is not None:
                fb.setEnabled(True)
                fb.setText("🔄")
            fs = getattr(panel, f"ui_{prov}_fetch_status", None)
            if fs is not None:
                fs.setText("")

        for attr in (
            "ui_openrouter_fetch_btn",
            "ui_media_openrouter_fetch_btn",
            "ui_media_gemini_fetch_btn",
            "ui_voice_gemini_fetch_btn",
            "ui_voice_piper_fetch_btn",
        ):
            btn = getattr(panel, attr, None)
            if btn is not None:
                btn.setEnabled(True)
                btn.setText("🔄")
        for attr in (
            "ui_openrouter_fetch_status",
            "ui_media_openrouter_fetch_status",
            "ui_media_gemini_fetch_status",
            "ui_voice_gemini_fetch_status",
            "ui_voice_piper_fetch_status",
        ):
            lbl = getattr(panel, attr, None)
            if lbl is not None:
                lbl.setText("")
        for attr in (
            "ui_openrouter_custom_powerful_model",
            "ui_openrouter_custom_model",
            "ui_openrouter_custom_light_model",
            "ui_voice_gemini_custom_model",
        ):
            ce = getattr(panel, attr, None)
            if ce is not None:
                ce.clear()
                ce.hide()
        for t_attr, t_def in (
            ("ui_openrouter_powerful_thinking_level", "high"),
            ("ui_openrouter_thinking_level", "low"),
            ("ui_openrouter_light_thinking_level", "low"),
        ):
            tc = getattr(panel, t_attr, None)
            if tc is not None and tc.count() > 0:
                t_idx = tc.findText(t_def)
                tc.setCurrentIndex(t_idx if t_idx >= 0 else 0)
        for attr in (
            "ui_openrouter_provider",
            "ui_openrouter_model",
            "ui_openrouter_thinking_level",
            "ui_openrouter_light_provider",
            "ui_openrouter_light_model",
        ):
            cb = getattr(panel, attr, None)
            if cb is not None and cb.view() is not None:
                cb.view().setMaximumHeight(650)

        # Reset voice accordion to Piper default.
        panel._select_voice_provider("piper")
        if hasattr(panel, "ui_tts_base_voice"):
            panel.ui_tts_base_voice.setCurrentIndex(0)
        if hasattr(panel, "ui_tts_custom_voice_id"):
            panel.ui_tts_custom_voice_id.hide()

        # Reset media provider accordion to none selected.
        panel.selected_media_provider = ""
        panel._update_media_accordion("")

        # Reset social accounts & advanced accordions.
        for tool_id, card in getattr(panel, "social_cards", {}).items():
            card.checkbox.setChecked(False)
            card.set_expanded(False)

        if hasattr(panel, "ui_whatsapp_adv_container"):
            panel.ui_whatsapp_adv_container.hide()
            panel.ui_whatsapp_adv_toggle_btn.setText("▶ Advanced Whatsapp Settings")
        if hasattr(panel, "ui_wa_pulse_all_dms"):
            panel.ui_wa_pulse_all_dms.setChecked(False)
            panel.ui_wa_number_whitelist_container.show()
        if hasattr(panel, "ui_wa_pulse_all_groups"):
            panel.ui_wa_pulse_all_groups.setChecked(False)
            panel.ui_wa_group_whitelist_container.show()
        if hasattr(panel, "ui_wa_pulse_on_mentions"):
            panel.ui_wa_pulse_on_mentions.setChecked(False)
        if hasattr(panel, "ui_wa_buffer"):
            panel.ui_wa_buffer.setValue(30)
        if hasattr(panel, "ui_whatsapp_whitelist"):
            panel.ui_whatsapp_whitelist.clear()
        if hasattr(panel, "ui_whatsapp_group_whitelist"):
            panel.ui_whatsapp_group_whitelist.clear()

        if hasattr(panel, "ui_email_pulse_adv_container"):
            panel.ui_email_pulse_adv_container.hide()
            panel.ui_email_pulse_adv_toggle_btn.setText("▶ Advanced Email Settings")
        if hasattr(panel, "ui_email_adv_container"):
            panel.ui_email_adv_container.hide()
            panel.ui_email_adv_toggle_btn.setText("▶ Advanced Server Settings")
        if hasattr(panel, "ui_email_check_interval"):
            panel.ui_email_check_interval.setValue(60)
        if hasattr(panel, "ui_email_buffer"):
            panel.ui_email_buffer.setValue(30)
        if hasattr(panel, "ui_email_pulse_all"):
            panel.ui_email_pulse_all.setChecked(False)
            panel.ui_email_whitelist_container.show()
        if hasattr(panel, "ui_email_whitelist"):
            panel.ui_email_whitelist.clear()
        if hasattr(panel, "ui_email_provider"):
            idx_gmail = panel.ui_email_provider.findText("Gmail / Google Workspace")
            if idx_gmail >= 0:
                panel.ui_email_provider.setCurrentIndex(idx_gmail)
        if hasattr(panel, "ui_email_archive_local"):
            panel.ui_email_archive_local.setChecked(True)
        if hasattr(panel, "ui_email_delete_from_server"):
            panel.ui_email_delete_from_server.setChecked(False)
        if hasattr(panel, "ui_email_password"):
            panel.ui_email_password.setEchoMode(QLineEdit.Password)
            panel.ui_email_pass_toggle_btn.setText("👁")
        if hasattr(panel, "ui_email_auth_password_radio"):
            panel.ui_email_auth_password_radio.setChecked(True)
            panel.ui_email_oauth_container.hide()
            panel.ui_email_password_container.show()

        # Re-select default preset ('amy') only when a previous test modified preset-controlled fields.
        orig_preset_state = getattr(panel, "_pytest_orig_preset_state", None)
        if orig_preset_state is None or _snapshot_preset_ui_state(panel) != orig_preset_state:
            panel.select_preset("amy", populate_ui=True)
        panel.config = ConfigManager()
        panel.load_system_config()
    finally:
        panel._is_loading = False


@pytest.fixture(scope="session")
def _session_settings_panel(qapp):
    """Build one SettingsPanelWidget per worker session for fast GUI tests."""
    from gui.settings_panel import SettingsPanelWidget

    panel = SettingsPanelWidget()
    panel._pytest_keep_alive = True
    panel._pytest_orig_openrouter_models = list(panel._openrouter_models_list)
    panel._pytest_orig_openrouter_image_models = list(panel._openrouter_image_models_list)
    panel._pytest_orig_or_provider = panel.ui_openrouter_provider.currentText()
    panel._pytest_orig_or_light_provider = panel.ui_openrouter_light_provider.currentText()
    panel._pytest_orig_preset_state = _snapshot_preset_ui_state(panel)
    panel._pytest_orig_combo_items = {}
    for _prov in ("gemini", "claude", "chatgpt", "deepseek"):
        for _suf in ("powerful_model", "model", "light_model"):
            _cb = getattr(panel, f"ui_{_prov}_{_suf}", None)
            if _cb is not None:
                panel._pytest_orig_combo_items[f"ui_{_prov}_{_suf}"] = [
                    _cb.itemText(i) for i in range(_cb.count())
                ]
    for _attr in ("ui_media_gemini_model", "ui_voice_gemini_model", "ui_voice_piper_model"):
        _cb = getattr(panel, _attr, None)
        if _cb is not None:
            panel._pytest_orig_combo_items[_attr] = [
                _cb.itemText(i) for i in range(_cb.count())
            ]
    if hasattr(panel, "whatsapp_timer") and panel.whatsapp_timer.isActive():
        panel.whatsapp_timer.stop()
    yield panel
    destroy_qt_widget(panel)


@pytest.fixture
def settings_panel(_session_settings_panel):
    """Function-scoped reset wrapper around the shared SettingsPanelWidget."""
    reset_settings_panel(_session_settings_panel)
    try:
        yield _session_settings_panel
    finally:
        _session_settings_panel.hide()
        _session_settings_panel.settings = None
        _session_settings_panel.agent_manager = None


@pytest.fixture(autouse=True)
def _release_chroma_systems_after_test():
    """Stop and evict ChromaDB systems created during each test to prevent FD exhaustion."""
    ssc_mod = sys.modules.get("chromadb.api.shared_system_client")
    if ssc_mod is not None:
        existing_keys = set(ssc_mod.SharedSystemClient._identifier_to_system.keys())
    else:
        existing_keys = set()

    yield

    ssc_mod = sys.modules.get("chromadb.api.shared_system_client")
    if ssc_mod is None:
        return
    ssc_cls = ssc_mod.SharedSystemClient
    new_keys = [k for k in list(ssc_cls._identifier_to_system.keys()) if k not in existing_keys]
    if not new_keys:
        return
    for key in new_keys:
        sys_obj = ssc_cls._identifier_to_system.pop(key, None)
        if hasattr(ssc_cls, "_identifier_to_refcount"):
            ssc_cls._identifier_to_refcount.pop(key, None)
        if sys_obj is not None:
            try:
                sys_obj.stop()
            except Exception:
                pass
    gc.collect()


@pytest.fixture(autouse=True)
def _reset_logger_agent_context():
    """Prevent agent_id_var ContextVar from leaking across tests on the main thread."""
    lc_mod = sys.modules.get("core.logger_config")
    token = lc_mod.agent_id_var.set(None) if lc_mod is not None and hasattr(lc_mod, "agent_id_var") else None
    yield
    lc_mod = sys.modules.get("core.logger_config")
    if lc_mod is not None and hasattr(lc_mod, "agent_id_var"):
        if token is not None:
            try:
                lc_mod.agent_id_var.reset(token)
            except Exception:
                lc_mod.agent_id_var.set(None)
        else:
            lc_mod.agent_id_var.set(None)
    if lc_mod is not None and hasattr(lc_mod, "set_active_websearch_agent_id"):
        lc_mod.set_active_websearch_agent_id(None)
