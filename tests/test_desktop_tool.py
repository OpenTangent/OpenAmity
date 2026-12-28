"""Offline unit tests for DesktopManager, DesktopSkill Engram, and manual wiring."""

from __future__ import annotations

import json
import os
import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

from PIL import Image, features as pil_features
import pytest

from core.cerebrum import Cerebrum
from core.desktop import (
    BTN_LEFT,
    CACHE_PRUNE_INTERVAL_S,
    DEFAULT_SCREENSHOT_MAX_DIM,
    DesktopManager,
    MAX_BATCH_ACTIONS,
    OverlayElement,
    PortalCancelledError,
    PortalError,
    PortalSessionInfo,
    SCREEN_UNCHANGED_NOTE,
    StreamInfo,
    WindowInfo,
    char_to_keysym,
    modifier_to_keysym,
)
from core.engram_manager import EngramManager
from core.settings_manager import SettingsManager
from tools.system_tool import SystemTool


# ---------------------------------------------------------------------------
# Fakes & Helpers
# ---------------------------------------------------------------------------


class _FakeSettings:
    def __init__(self, initial: dict | None = None):
        self.data = dict(initial or {})
        self.save_calls = 0

    def get(self, key: str, default=None):
        return self.data.get(key, default)

    def set(self, key: str, value):
        self.data[key] = value

    def save(self):
        self.save_calls += 1


class _FakePortalBackend:
    def __init__(
        self,
        *,
        on_restore_token=None,
        on_user_interrupt=None,
        fail_with: Exception | None = None,
        clipboard_enabled: bool = True,
        new_restore_token: str = "tok_rotated_2",
    ):
        self.on_restore_token = on_restore_token
        self.on_user_interrupt = on_user_interrupt
        self.fail_with = fail_with
        self.clipboard_enabled = clipboard_enabled
        self.new_restore_token = new_restore_token
        self.is_active = False
        self.start_calls: list[dict] = []
        self.events: list[tuple] = []
        self.closed = False
        self.clipboard_texts: list[str] = []

    def start(self, *, target="monitor", persist_session=True, restore_token=None, **_kwargs):
        self.start_calls.append(
            {
                "target": target,
                "persist_session": persist_session,
                "restore_token": restore_token,
            }
        )
        if self.fail_with is not None:
            raise self.fail_with
        self.is_active = True
        if self.new_restore_token and self.on_restore_token is not None:
            self.on_restore_token(self.new_restore_token)
        return PortalSessionInfo(
            session_handle="/org/freedesktop/portal/desktop/session/s1",
            devices=3,
            streams=(
                StreamInfo(
                    node_id=42,
                    size=(1920, 1080),
                    logical_size=(1920, 1080),
                    position=(0, 0),
                ),
            ),
            clipboard_enabled=self.clipboard_enabled,
            restore_token=self.new_restore_token,
            pipewire_fd=99,
        )

    def notify_pointer_motion_absolute(self, lx: float, ly: float, **_kwargs):
        self.events.append(("motion", round(lx, 2), round(ly, 2)))

    def notify_pointer_button(self, button_code: int, pressed: bool):
        self.events.append(("button", button_code, pressed))

    def notify_pointer_axis_discrete(self, axis: int, steps: int):
        self.events.append(("axis_discrete", axis, steps))

    def notify_pointer_axis(self, dx: float, dy: float, *, finish: bool = False):
        self.events.append(("axis", dx, dy, finish))

    def notify_keyboard_keysym(self, keysym: int, pressed: bool):
        self.events.append(("key", keysym, pressed))

    def set_clipboard_text(self, text: str) -> bool:
        self.clipboard_texts.append(text)
        return self.clipboard_enabled

    def close(self):
        self.is_active = False
        self.closed = True


class _FakeGrabber:
    def __init__(self, pw_fd: int, node_id: int):
        self.pw_fd = pw_fd
        self.node_id = node_id
        self.started = False
        self.stopped = False

    def start(self):
        self.started = True

    def get_latest_image(self, *, timeout: float = 3.0) -> Image.Image:
        return Image.new("RGB", (1920, 1080), color=(30, 40, 50))

    def stop(self):
        self.stopped = True


class _FakeShortcutWatcher:
    def __init__(self, *, preferred_trigger: str, on_user_interrupt=None):
        self.preferred_trigger = preferred_trigger
        self.on_user_interrupt = on_user_interrupt
        self.started = False
        self.stopped = False

    def start(self) -> bool:
        self.started = True
        return True

    def stop(self):
        self.stopped = True


class _FakeX11Backend:
    def __init__(self, **_kwargs):
        self.is_active = False
        self.events: list[tuple] = []

    def start(self) -> tuple[int, int]:
        self.is_active = True
        return (1280, 720)

    def capture_image(self) -> Image.Image:
        return Image.new("RGB", (1280, 720), color=(10, 20, 30))

    def notify_pointer_motion_absolute(self, lx: float, ly: float):
        self.events.append(("motion", round(lx, 2), round(ly, 2)))

    def notify_pointer_button(self, button_code: int, pressed: bool):
        self.events.append(("button", button_code, pressed))

    def notify_pointer_axis_discrete(self, axis: int, steps: int):
        self.events.append(("axis_discrete", axis, steps))

    def notify_keyboard_keysym(self, keysym: int, pressed: bool):
        self.events.append(("key", keysym, pressed))

    def close(self):
        self.is_active = False


class _FakeGrounder:
    def __init__(self, elements: list[OverlayElement] | None = None, windows: list[WindowInfo] | None = None):
        self.elements = elements or []
        self.windows = windows or []

    def is_available(self) -> bool:
        return bool(self.elements or self.windows)

    def extract_active_window_elements(self, **_kwargs) -> list[OverlayElement]:
        return list(self.elements)

    def list_open_windows(self) -> list[WindowInfo]:
        return list(self.windows)

    def close(self):
        pass


def _make_orchestrator(settings=None):
    pulse_emit = MagicMock()
    append_conv = MagicMock()
    return SimpleNamespace(
        agent_id="desktop_test_agent",
        agent_name="Amity",
        settings_manager=settings,
        pulse_engine=SimpleNamespace(trigger_pulse=SimpleNamespace(emit=pulse_emit)),
        append_to_conversation=append_conv,
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_lazy_start_and_restore_token_rotation(tmp_path):
    created_backends: list[_FakePortalBackend] = []
    settings = _FakeSettings(
        {
            "core.desktop.persist_session": True,
            "core.desktop.restore_token": "tok_old_1",
        }
    )

    def portal_factory(**kwargs):
        b = _FakePortalBackend(**kwargs)
        created_backends.append(b)
        return b

    mgr = DesktopManager(
        orchestrator=_make_orchestrator(settings),
        portal_backend_factory=portal_factory,
        grabber_factory=_FakeGrabber,
        grounder=_FakeGrounder(),
        shortcut_watcher_factory=_FakeShortcutWatcher,
        sleep_fn=lambda _s: None,
        cache_dir=str(tmp_path),
    )

    # Never opens portal on __init__
    assert created_backends == []
    assert mgr.is_active is False

    # First look() lazily opens monitor session and rotates restore_token
    res = mgr.look()
    assert len(created_backends) == 1
    assert created_backends[0].start_calls[0]["target"] == "monitor"
    assert created_backends[0].start_calls[0]["restore_token"] == "tok_old_1"
    assert settings.get("core.desktop.restore_token") == "tok_rotated_2"
    assert settings.save_calls == 1
    assert "media" in res and os.path.isfile(res["media"][0])

    # Explicit virtual & window targets
    v_res = mgr.start(target="virtual", restore_session=False)
    assert v_res["status"] == "started"
    assert v_res["target"] == "virtual"
    assert created_backends[-1].start_calls[0]["restore_token"] is None

    w_res = mgr.start(target="window")
    assert w_res["target"] == "window"
    mgr.shutdown()


def test_restore_token_not_saved_when_persist_disabled(tmp_path):
    settings = _FakeSettings(
        {
            "core.desktop.persist_session": False,
            "core.desktop.restore_token": "tok_existing",
        }
    )
    mgr = DesktopManager(
        settings_manager=settings,
        portal_backend_factory=lambda **kw: _FakePortalBackend(**kw),
        grabber_factory=_FakeGrabber,
        grounder=_FakeGrounder(),
        shortcut_watcher_factory=_FakeShortcutWatcher,
        cache_dir=str(tmp_path),
    )
    res = mgr.start(target="monitor")
    assert res["status"] == "started"
    assert settings.get("core.desktop.restore_token") == "tok_existing"
    assert settings.save_calls == 0
    mgr.shutdown()


def test_x11_fallback_policy(monkeypatch, tmp_path):
    monkeypatch.setattr("core.desktop.manager.is_x11_fallback_available", lambda env=None: True)

    # Cancelled portal dialog must NOT fall back to X11
    mgr_cancel = DesktopManager(
        portal_backend_factory=lambda **kw: _FakePortalBackend(
            fail_with=PortalCancelledError("cancelled"), **kw
        ),
        x11_backend_factory=_FakeX11Backend,
        grounder=_FakeGrounder(),
        env={"XDG_SESSION_TYPE": "x11", "DISPLAY": ":0"},
        cache_dir=str(tmp_path),
    )
    cancel_res = mgr_cancel.start()
    assert "error" in cancel_res
    assert "cancelled" in cancel_res["error"].lower()

    # Portal unavailable on X11 falls back to X11FallbackBackend
    mgr_x11 = DesktopManager(
        portal_backend_factory=lambda **kw: _FakePortalBackend(
            fail_with=PortalError("no portal"), **kw
        ),
        x11_backend_factory=_FakeX11Backend,
        grounder=_FakeGrounder(),
        env={"XDG_SESSION_TYPE": "x11", "DISPLAY": ":0"},
        cache_dir=str(tmp_path),
    )
    x11_res = mgr_x11.start()
    assert x11_res["status"] == "started"
    assert x11_res["backend"] == "x11"
    assert x11_res["logical_size"] == [1280, 720]
    look_res = mgr_x11.look(overlay="clean")
    assert "media" in look_res
    mgr_x11.shutdown()


def test_look_zoom_multimodal_and_low_token_mode(tmp_path):
    settings = _FakeSettings(
        {
            "core.desktop.screenshot_max_dimension": 640,
            "core.low-token-mode": False,
        }
    )
    mgr = DesktopManager(
        settings_manager=settings,
        portal_backend_factory=lambda **kw: _FakePortalBackend(**kw),
        grabber_factory=_FakeGrabber,
        grounder=_FakeGrounder(),
        shortcut_watcher_factory=_FakeShortcutWatcher,
        cache_dir=str(tmp_path),
    )
    look_res = mgr.look(overlay="grid")
    assert "media" in look_res and len(look_res["media"]) == 1
    with Image.open(look_res["media"][0]) as im:
        assert max(im.size) == 640

    zoom_res = mgr.zoom(100, 100, 300, 300)
    assert "media" in zoom_res and os.path.isfile(zoom_res["media"][0])

    # Low Token Mode omits media attachment
    settings.set("core.low-token-mode", True)
    lt_look = mgr.look(overlay="grid")
    assert "media" not in lt_look
    assert "Low Token Mode active" in lt_look["result"]
    lt_zoom = mgr.zoom(100, 100, 300, 300)
    assert "media" not in lt_zoom
    mgr.shutdown()


def test_som_element_click_and_drags(tmp_path):
    backend = _FakePortalBackend()
    elements = [
        OverlayElement(1, 100, 200, 200, 300, "push button: Save"),
        OverlayElement(2, 300, 200, 400, 300, "push button: Cancel"),
        OverlayElement(3, 500, 200, 600, 300, "entry: Name"),
    ]
    mgr = DesktopManager(
        portal_backend_factory=lambda **kw: backend,
        grabber_factory=_FakeGrabber,
        grounder=_FakeGrounder(elements=elements),
        shortcut_watcher_factory=_FakeShortcutWatcher,
        sleep_fn=lambda _s: None,
        cache_dir=str(tmp_path),
    )

    look_res = mgr.look(overlay="auto")
    assert "overlay=som" in look_res["result"]
    assert "[1] push button: Save" in look_res["result"]

    # Click element_id=1 -> center (150, 250) norm -> (288.0, 270.0) logical on 1920x1080
    backend.events.clear()
    click_res = mgr.click(element_id=1, screenshot=False)
    assert click_res["status"] == "ok"
    assert ("motion", 288.0, 270.0) in backend.events
    assert ("button", BTN_LEFT, True) in backend.events
    assert ("button", BTN_LEFT, False) in backend.events

    # Linear drag with modifier
    backend.events.clear()
    drag_res = mgr.drag(100, 100, 500, 500, modifiers=["shift"], duration_ms=100, screenshot=False)
    assert drag_res["status"] == "ok"
    shift_ks = modifier_to_keysym("shift")
    assert ("key", shift_ks, True) in backend.events
    assert ("key", shift_ks, False) in backend.events

    # Multi-subpath SVG drag lifts button between M subpaths
    backend.events.clear()
    svg_res = mgr.drag_path(
        svg_path="M 100 100 L 200 100 M 300 300 L 400 300",
        duration_ms=200,
        screenshot=False,
    )
    assert svg_res["status"] == "ok"
    assert svg_res["strokes"] == 2
    btn_downs = [e for e in backend.events if e == ("button", BTN_LEFT, True)]
    btn_ups = [e for e in backend.events if e == ("button", BTN_LEFT, False)]
    assert len(btn_downs) == 2
    assert len(btn_ups) == 2
    mgr.shutdown()


def test_mid_drag_user_interrupt_releases_inputs_and_notifies(tmp_path):
    backend = _FakePortalBackend()
    orch = _make_orchestrator()
    statuses: list[dict] = []

    mgr = DesktopManager(
        orchestrator=orch,
        portal_backend_factory=lambda **kw: backend,
        grabber_factory=_FakeGrabber,
        grounder=_FakeGrounder(),
        shortcut_watcher_factory=_FakeShortcutWatcher,
        cache_dir=str(tmp_path),
    )
    mgr.add_state_listener(statuses.append)
    mgr.start()
    assert statuses[-1]["active"] is True

    # Trigger interrupt deterministically mid-drag AFTER button & modifier are pressed
    drag_button_pressed = threading.Event()
    orig_btn = backend.notify_pointer_button

    def _on_btn(button_code: int, pressed: bool):
        orig_btn(button_code, pressed)
        if pressed:
            drag_button_pressed.set()

    backend.notify_pointer_button = _on_btn

    def trigger_when_held():
        assert drag_button_pressed.wait(timeout=2.0)
        time.sleep(0.02)
        mgr.interrupt_by_user(trigger="global_shortcut")

    t = threading.Thread(target=trigger_when_held, daemon=True)
    t.start()
    res = mgr.drag(
        100,
        100,
        900,
        900,
        modifiers=["ctrl"],
        duration_ms=2000,
        screenshot=False,
    )
    t.join(timeout=2.0)

    assert res["interrupted"] is True
    assert res["reason"] == "user_override"
    assert res["trigger"] == "global_shortcut"
    assert "[USER_INTERRUPT]" in res["message"]

    # Held button & modifier were released
    ctrl_ks = modifier_to_keysym("ctrl")
    assert ("button", BTN_LEFT, False) in backend.events
    assert ("key", ctrl_ks, False) in backend.events

    # UI state listener fired interrupted=True, active=False
    assert statuses[-1]["active"] is False
    assert statuses[-1]["interrupted"] is True

    # [SYSTEM_NOTIFICATION] emitted via pulse_engine & GUI notice
    orch.append_to_conversation.assert_called_once()
    orch.pulse_engine.trigger_pulse.emit.assert_called_once()
    pulse_prompt = orch.pulse_engine.trigger_pulse.emit.call_args[0][0]
    assert pulse_prompt.startswith("[SYSTEM_NOTIFICATION]")

    # Latch blocks subsequent calls until explicit start()
    for blocked in (
        mgr.look(),
        mgr.click(x=100, y=100),
        mgr.move(100, 100),
        mgr.drag(10, 10, 20, 20),
    ):
        assert blocked["interrupted"] is True
        assert "[USER_INTERRUPT]" in blocked["message"]

    # Explicit start() clears latch
    restarted = mgr.start(target="monitor")
    assert restarted["status"] == "started"
    assert mgr.interrupted_by_user is False
    mgr.shutdown()


def test_24h_cache_pruning(tmp_path):
    cache_dir = tmp_path / "desktop_cache"
    cache_dir.mkdir()
    stale = cache_dir / "old_shot.png"
    fresh = cache_dir / "new_shot.png"
    stale.write_bytes(b"old")
    fresh.write_bytes(b"new")

    old_ts = time.time() - (25 * 3600)
    os.utime(stale, (old_ts, old_ts))

    mgr = DesktopManager(
        portal_backend_factory=lambda **kw: _FakePortalBackend(**kw),
        grabber_factory=_FakeGrabber,
        grounder=_FakeGrounder(),
        shortcut_watcher_factory=_FakeShortcutWatcher,
        cache_dir=str(cache_dir),
    )
    mgr.look(overlay="clean")
    assert not stale.exists()
    assert fresh.exists()
    mgr.shutdown()


def test_engram_loading_hot_commands_and_manual(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg_data"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg_config"))
    SettingsManager.clear_instances()
    agent_id = "desktop_engram_agent"
    sm = SettingsManager(agent_id=agent_id)
    em = EngramManager(auto_reap=False)

    resolved = em.resolve_for_agent(agent_id, include_disabled=False)
    assert "desktop" in resolved
    assert resolved["desktop"].manifest["hot_commands"] == ["look", "act"]
    assert resolved["desktop"].manifest["loading"] == "deferred"
    assert "act" in resolved["desktop"].manifest["directory_summary"]

    orch = SimpleNamespace(
        agent_id=agent_id,
        agent_uid="+OA-DESK-0001",
        settings_manager=sm,
        engram_manager=em,
        _is_sleep_cycle=False,
        is_paused=False,
        get_fatigue=lambda: 0.0,
    )
    cer = Cerebrum(orchestrator=orch, settings_manager=sm, engram_manager=em, agent_id=agent_id)
    orch.cerebrum = cer

    assert "Desktop" in cer.tools
    hot_names = {d["name"] for d in cer.get_all_tool_declarations(include_deferred=False)}
    all_names = {d["name"] for d in cer.get_all_tool_declarations(include_deferred=True)}
    assert "Desktop_look" in hot_names
    assert "Desktop_act" in hot_names
    assert "Desktop_drag_path" not in hot_names
    assert len([n for n in all_names if n.startswith("Desktop_")]) == 13

    desktop_tool = cer.tools["Desktop"]
    desktop_tool.manager = MagicMock()
    desktop_tool.on_agent_pause()
    desktop_tool.manager.shutdown.assert_called_once()

    # Manual lookup
    sys_tool = SystemTool(orchestrator=orch)
    manual_txt = sys_tool.execute("read_manual", topic="desktop")
    assert "Desktop_look" in manual_txt
    assert "Desktop_act" in manual_txt
    assert "wait" in manual_txt
    assert "resolution" in manual_txt
    assert "WebP" in manual_txt
    assert "[USER_INTERRUPT]" in manual_txt
    assert sys_tool.execute("read_manual", topic="gui") == manual_txt


def test_agent_name_resolves_from_settings_not_uuid(tmp_path):
    settings = _FakeSettings({"core.agent.name": "Amity"})
    orch = SimpleNamespace(agent_id="a6e10303-2420-4855-803b-d86c6ca61d4e", settings_manager=settings)
    mgr = DesktopManager(
        orchestrator=orch,
        portal_backend_factory=lambda **kw: _FakePortalBackend(**kw),
        grabber_factory=_FakeGrabber,
        grounder=_FakeGrounder(),
        shortcut_watcher_factory=_FakeShortcutWatcher,
        cache_dir=str(tmp_path),
    )
    assert mgr.agent_name == "Amity"
    assert mgr.get_status()["agent_name"] == "Amity"
    mgr.shutdown()


def test_multi_agent_desktop_contention_notifies_second_agent(tmp_path):
    settings_a = _FakeSettings({"core.agent.name": "Amity"})
    settings_b = _FakeSettings({"core.agent.name": "Dex"})
    mgr_a = DesktopManager(
        agent_id="agent_amity",
        settings_manager=settings_a,
        portal_backend_factory=lambda **kw: _FakePortalBackend(**kw),
        grabber_factory=_FakeGrabber,
        grounder=_FakeGrounder(),
        shortcut_watcher_factory=_FakeShortcutWatcher,
        cache_dir=str(tmp_path / "a"),
    )
    mgr_b = DesktopManager(
        agent_id="agent_dex",
        settings_manager=settings_b,
        portal_backend_factory=lambda **kw: _FakePortalBackend(**kw),
        grabber_factory=_FakeGrabber,
        grounder=_FakeGrounder(),
        shortcut_watcher_factory=_FakeShortcutWatcher,
        cache_dir=str(tmp_path / "b"),
    )
    try:
        res_a = mgr_a.start(target="monitor")
        assert res_a["status"] == "started"

        # Second agent is cleanly blocked and informed WHICH agent owns the desktop
        res_b = mgr_b.look()
        assert "error" in res_b
        assert "Amity" in res_b["error"]
        assert res_b["in_use_by"] == "Amity"
        assert res_b["in_use_by_agent_id"] == "agent_amity"
        assert res_b["in_use_target"] == "monitor"

        # Once Agent A stops, Agent B can acquire cleanly
        mgr_a.stop()
        res_b2 = mgr_b.start(target="monitor")
        assert res_b2["status"] == "started"
    finally:
        mgr_a.shutdown()
        mgr_b.shutdown()


def test_desktop_move_vector_path_and_svg_without_button_press(tmp_path):
    backend = _FakePortalBackend()
    mgr = DesktopManager(
        portal_backend_factory=lambda **kw: backend,
        grabber_factory=_FakeGrabber,
        grounder=_FakeGrounder(),
        shortcut_watcher_factory=_FakeShortcutWatcher,
        sleep_fn=lambda _s: None,
        cache_dir=str(tmp_path),
    )
    try:
        mgr.start()
        backend.events.clear()
        res = mgr.move(
            points=[[500, 300], [650, 500], [500, 700], [350, 500], [500, 300]],
            smooth=True,
            duration_ms=1000,
        )
        assert res["status"] == "ok"
        assert res["strokes"] == 1
        motions = [e for e in backend.events if e[0] == "motion"]
        buttons = [e for e in backend.events if e[0] == "button"]
        assert len(motions) >= 10
        assert buttons == []

        # SVG arc circle hover via single call
        backend.events.clear()
        res_svg = mgr.move(
            svg_path="M 630 500 A 130 250 0 1 0 370 500 A 130 250 0 1 0 630 500",
            duration_ms=1500,
        )
        assert res_svg["status"] == "ok"
        assert len([e for e in backend.events if e[0] == "motion"]) >= 15
        assert [e for e in backend.events if e[0] == "button"] == []
    finally:
        mgr.shutdown()


def test_view_only_mode_allows_observation_and_blocks_all_inputs(tmp_path):
    backend = _FakePortalBackend()
    settings = _FakeSettings({"core.desktop.allow_interactions": False, "core.agent.name": "Amity"})
    mgr = DesktopManager(
        settings_manager=settings,
        portal_backend_factory=lambda **kw: backend,
        grabber_factory=_FakeGrabber,
        grounder=_FakeGrounder(),
        shortcut_watcher_factory=_FakeShortcutWatcher,
        cache_dir=str(tmp_path),
    )
    try:
        # Observation tools remain fully functional in view-only mode
        look_res = mgr.look(overlay="grid")
        assert "media" in look_res
        assert mgr.get_status()["allow_interactions"] is False

        zoom_res = mgr.zoom(0, 0, 500, 500)
        assert "media" in zoom_res

        wins_res = mgr.list_windows()
        assert "windows" in wins_res

        # Every mutating mouse/keyboard action is blocked without emitting backend events
        backend.events.clear()
        for blocked in (
            mgr.click(x=100, y=100),
            mgr.move(x=200, y=200),
            mgr.move(points=[[100, 100], [300, 300]], smooth=True, duration_ms=300),
            mgr.drag(100, 100, 400, 400),
            mgr.drag_path(points=[[100, 100], [200, 200]]),
            mgr.scroll(dy=-3),
            mgr.type_text("hello"),
            mgr.press_key("Return"),
            mgr.act([{"action": "click", "x": 100, "y": 100}]),
        ):
            assert blocked.get("view_only") is True
            assert "view-only mode" in blocked.get("error", "")
        assert backend.events == []

        # Toggling allow_interactions back to True re-enables control immediately
        settings.set("core.desktop.allow_interactions", True)
        ok_move = mgr.move(x=250, y=250, duration_ms=0)
        assert ok_move["status"] == "ok"
    finally:
        mgr.shutdown()


def test_user_interrupt_message_guides_explicit_desktop_start(tmp_path):
    backend = _FakePortalBackend()
    mgr = DesktopManager(
        portal_backend_factory=lambda **kw: backend,
        grabber_factory=_FakeGrabber,
        grounder=_FakeGrounder(),
        shortcut_watcher_factory=_FakeShortcutWatcher,
        cache_dir=str(tmp_path),
    )
    try:
        mgr.start()
        res = mgr.interrupt_by_user(trigger="global_shortcut")
        assert res["interrupted"] is True
        assert "Desktop_start()" in res["message"]
        # Lazy look remains latched paused until explicit start()
        blocked = mgr.look()
        assert blocked["interrupted"] is True
        assert "Desktop_start()" in blocked["message"]
        # Explicit start() clears the latch cleanly
        resumed = mgr.start()
        assert resumed["status"] == "started"
    finally:
        mgr.shutdown()


def test_post_action_settle_delays_and_settled_frame_selection(tmp_path):
    sleeps: list[float] = []

    class _AdvancingGrabber:
        def __init__(self, *_a, **_kw):
            self.frame_seq = 1
            self.fresh_calls = 0
            self.latest_calls = 0

        def start(self):
            pass

        def stop(self):
            pass

        def _current_image(self) -> Image.Image:
            # Distinct brightness per frame_seq so each settled frame reflects a real repaint
            level = (self.frame_seq * 40) % 240
            return Image.new("RGB", (640, 360), (level, (level + 60) % 256, 20))

        def get_latest_jpeg(self):
            import io
            buf = io.BytesIO()
            self._current_image().save(buf, format="JPEG")
            return buf.getvalue()

        def get_latest_image(self, timeout=3.0):
            self.latest_calls += 1
            return self._current_image()

        def get_fresh_image(self, after_seq=0, timeout=0.45):
            self.fresh_calls += 1
            return self._current_image()

    grabber_holder: list[_AdvancingGrabber] = []

    def _make_grabber(*args, **kwargs):
        g = _AdvancingGrabber(*args, **kwargs)
        grabber_holder.append(g)
        return g

    def _fake_sleep(secs: float):
        sleeps.append(secs)
        # Simulate compositor delivering a fresh painted frame during settle window
        if grabber_holder and secs >= 0.12:
            grabber_holder[-1].frame_seq += 1

    mgr = DesktopManager(
        portal_backend_factory=lambda **kw: _FakePortalBackend(**kw),
        grabber_factory=_make_grabber,
        grounder=_FakeGrounder(),
        shortcut_watcher_factory=_FakeShortcutWatcher,
        sleep_fn=_fake_sleep,
        cache_dir=str(tmp_path),
    )
    try:
        mgr.start()
        sleeps.clear()
        mgr.click(x=500, y=500, screenshot=True)
        assert any(abs(s - 0.15) < 1e-6 for s in sleeps)
        # Frame advanced during settle -> latest settled frame grabbed immediately (no get_fresh_image stall)
        assert grabber_holder[-1].fresh_calls == 0
        assert grabber_holder[-1].latest_calls == 1

        sleeps.clear()
        mgr.press_key("Return", screenshot=True)
        assert any(abs(s - 0.15) < 1e-6 for s in sleeps)
        assert grabber_holder[-1].fresh_calls == 0
        assert grabber_holder[-1].latest_calls == 2

        sleeps.clear()
        mgr.type_text("hi", screenshot=True)
        assert any(abs(s - 0.12) < 1e-6 for s in sleeps)
        assert grabber_holder[-1].latest_calls == 3

        sleeps.clear()
        mgr.scroll(dy=-2, screenshot=True)
        assert any(abs(s - 0.12) < 1e-6 for s in sleeps)
        assert grabber_holder[-1].latest_calls == 4

        sleeps.clear()
        mgr.drag(100, 100, 200, 200, duration_ms=100, screenshot=True)
        assert any(abs(s - 0.20) < 1e-6 for s in sleeps)
        assert grabber_holder[-1].latest_calls == 5

        sleeps.clear()
        mgr.drag_path(points=[[100, 100], [200, 200]], duration_ms=200, screenshot=True)
        assert any(abs(s - 0.30) < 1e-6 for s in sleeps)
        assert grabber_holder[-1].fresh_calls == 0
        assert grabber_holder[-1].latest_calls == 6
    finally:
        mgr.shutdown()


def test_look_and_zoom_save_persistent_clean_screenshots(tmp_path):
    class _HiResGrabber:
        def __init__(self, *_a, **_kw):
            self.frame_seq = 1

        def start(self):
            pass

        def stop(self):
            pass

        def get_latest_image(self, timeout=3.0):
            # Solid sunshine-yellow 2000x1000 frame to verify full-res clean saving (no grid/crosshair)
            return Image.new("RGB", (2000, 1000), (255, 221, 0))

        def get_fresh_image(self, after_seq=0, timeout=0.45):
            return self.get_latest_image()

    settings = _FakeSettings({"core.agent.name": "Amity"})
    mgr = DesktopManager(
        settings_manager=settings,
        portal_backend_factory=lambda **kw: _FakePortalBackend(**kw),
        grabber_factory=_HiResGrabber,
        grounder=_FakeGrounder(),
        shortcut_watcher_factory=_FakeShortcutWatcher,
        cache_dir=str(tmp_path / "cache"),
        pictures_dir=str(tmp_path / "exports"),
    )
    try:
        full_out = tmp_path / "exports" / "full_shot"
        res_full = mgr.look(overlay="auto", save_path=str(full_out))
        expected_full = str(full_out) + ".png"
        assert res_full["saved_path"] == expected_full
        assert os.path.isfile(expected_full)
        with Image.open(expected_full) as saved_img:
            # Full native resolution preserved (not downscaled to 1280) and completely unannotated
            assert saved_img.size == (2000, 1000)
            assert saved_img.getpixel((1000, 500)) == (255, 221, 0)

        crop_out = tmp_path / "exports" / "smiley_crop.png"
        res_crop = mgr.zoom(250, 250, 750, 750, save_path=str(crop_out))
        assert res_crop["saved_path"] == str(crop_out)
        assert os.path.isfile(crop_out)
        with Image.open(crop_out) as crop_img:
            # Native-res clean crop: 50% of 2000x1000 = 1000x500, zero grid/crosshair
            assert crop_img.size == (1000, 500)
            assert crop_img.getpixel((500, 250)) == (255, 221, 0)
            assert crop_img.getpixel((10, 10)) == (255, 221, 0)

        # Backwards-compatible default zoom (no save_path) still draws grid/sub-grid
        res_grid = mgr.zoom(250, 250, 750, 750)
        assert "saved_path" not in res_grid
        assert "sub-grid" in res_grid["result"]
    finally:
        mgr.shutdown()


# ---------------------------------------------------------------------------
# Phase 1: Desktop Fast Path Core (WebP, Tiers, Throttling, Fast Input, Act, Suppression)
# ---------------------------------------------------------------------------


def test_temp_screenshots_webp_default_and_jpeg_fallback(tmp_path, monkeypatch):
    mgr = DesktopManager(
        portal_backend_factory=lambda **kw: _FakePortalBackend(**kw),
        grabber_factory=_FakeGrabber,
        grounder=_FakeGrounder(),
        shortcut_watcher_factory=_FakeShortcutWatcher,
        cache_dir=str(tmp_path),
    )
    try:
        assert mgr.screenshot_max_dim == DEFAULT_SCREENSHOT_MAX_DIM == 854

        # Default temp inspection frame uses WebP at 480p (854x480)
        res = mgr.look(overlay="grid")
        webp_path = res["media"][0]
        assert webp_path.endswith(".webp")
        raw = open(webp_path, "rb").read()
        assert raw[:4] == b"RIFF" and raw[8:12] == b"WEBP"
        with Image.open(webp_path) as im:
            assert im.size == (854, 480)

        # Default zoom temp crop uses WebP at 768px target
        z_res = mgr.zoom(100, 100, 500, 500)
        z_path = z_res["media"][0]
        assert z_path.endswith(".webp")
        with Image.open(z_path) as zim:
            assert max(zim.size) == 768

        # Simulate Pillow build without WebP -> automatic JPEG fallback
        monkeypatch.setattr(pil_features, "check", lambda feat: False if feat == "webp" else True)
        jpg_res = mgr.look(overlay="clean")
        jpg_path = jpg_res["media"][0]
        assert jpg_path.endswith(".jpg")
        assert open(jpg_path, "rb").read(3) == b"\xff\xd8\xff"
        with Image.open(jpg_path) as jim:
            assert jim.size == (854, 480)
    finally:
        mgr.shutdown()


def test_resolution_tiers_look_and_zoom(tmp_path):
    mgr = DesktopManager(
        portal_backend_factory=lambda **kw: _FakePortalBackend(**kw),
        grabber_factory=_FakeGrabber,
        grounder=_FakeGrounder(),
        shortcut_watcher_factory=_FakeShortcutWatcher,
        cache_dir=str(tmp_path),
    )
    try:
        for tier in ("low", "fast", "auto"):
            res = mgr.look(overlay="clean", resolution=tier)
            with Image.open(res["media"][0]) as im:
                assert im.size == (854, 480)

        res_high = mgr.look(overlay="clean", resolution="high")
        with Image.open(res_high["media"][0]) as im:
            assert im.size == (1280, 720)

        res_full = mgr.look(overlay="clean", resolution="full")
        with Image.open(res_full["media"][0]) as im:
            assert im.size == (1920, 1080)

        bad_look = mgr.look(resolution="ultra_8k")
        assert "error" in bad_look

        # Zoom target scaling: 768 default ('low'), 1024 for 'high' / 'full'
        z_low = mgr.zoom(200, 200, 400, 400, resolution="low")
        with Image.open(z_low["media"][0]) as im:
            assert max(im.size) == 768

        for hi_tier in ("high", "full"):
            z_hi = mgr.zoom(200, 200, 400, 400, resolution=hi_tier)
            with Image.open(z_hi["media"][0]) as im:
                assert max(im.size) == 1024

        bad_zoom = mgr.zoom(200, 200, 400, 400, resolution="bad")
        assert "error" in bad_zoom
    finally:
        mgr.shutdown()


def test_throttled_cache_pruning_and_compact_visual_response(tmp_path, monkeypatch):
    fake_now = [1000.0]
    monkeypatch.setattr("core.desktop.manager.time.monotonic", lambda: fake_now[0])

    mgr = DesktopManager(
        portal_backend_factory=lambda **kw: _FakePortalBackend(**kw),
        grabber_factory=_FakeGrabber,
        grounder=_FakeGrounder(),
        shortcut_watcher_factory=_FakeShortcutWatcher,
        cache_dir=str(tmp_path),
    )
    prune_calls = 0
    orig_prune = mgr.clear_expired_cache

    def _counting_prune(*args, **kwargs):
        nonlocal prune_calls
        prune_calls += 1
        return orig_prune(*args, **kwargs)

    monkeypatch.setattr(mgr, "clear_expired_cache", _counting_prune)
    try:
        start_res = mgr.start()
        assert prune_calls == 1
        assert "24 hours" in start_res.get("cache_note", "")

        # Consecutive looks within 10 minutes do NOT re-prune
        look1 = mgr.look(overlay="grid")
        fake_now[0] += 60.0
        look2 = mgr.look(overlay="grid")
        assert prune_calls == 1

        # Repeated 24h boilerplate trimmed from per-frame visual output
        assert "temporary cache files" not in look1["result"]
        assert "automatically deleted after 24 hours" not in look2["result"]

        # Once >= 10 minutes elapse, next temp frame triggers one prune
        fake_now[0] += CACHE_PRUNE_INTERVAL_S
        mgr.look(overlay="grid")
        assert prune_calls == 2
    finally:
        mgr.shutdown()


def test_snappy_fast_motion_and_typing_defaults(tmp_path):
    backend = _FakePortalBackend(clipboard_enabled=True)
    sleeps: list[float] = []
    mgr = DesktopManager(
        portal_backend_factory=lambda **kw: backend,
        grabber_factory=_FakeGrabber,
        grounder=_FakeGrounder(),
        shortcut_watcher_factory=_FakeShortcutWatcher,
        sleep_fn=sleeps.append,
        cache_dir=str(tmp_path),
    )
    try:
        mgr.start()

        # fast=True warps directly in a single motion event without glide
        backend.events.clear()
        mgr.click(x=100, y=100, screenshot=False, fast=True)
        motions = [e for e in backend.events if e[0] == "motion"]
        assert len(motions) == 1

        # Even with fast=False, moving <= 2.0 normalized units skips multi-step glide
        backend.events.clear()
        mgr.click(x=101.0, y=101.0, screenshot=False, fast=False)
        motions_short = [e for e in backend.events if e[0] == "motion"]
        assert len(motions_short) == 1

        # fast=True on scroll also warps directly in 1 motion event
        backend.events.clear()
        mgr.scroll(x=800, y=800, dy=-3, screenshot=False, fast=True)
        assert len([e for e in backend.events if e[0] == "motion"]) == 1

        # Default type_text interval_ms is 3ms (0.003s), and <=40 chars types key-by-key
        sleeps.clear()
        backend.clipboard_texts.clear()
        mgr.type_text("hello", screenshot=False)
        assert backend.clipboard_texts == []
        assert any(abs(s - 0.003) < 1e-6 for s in sleeps)

        # >40 chars with clipboard_enabled auto-pastes via clipboard
        long_text = "x" * 41
        backend.clipboard_texts.clear()
        mgr.type_text(long_text, screenshot=False)
        assert backend.clipboard_texts == [long_text]
    finally:
        mgr.shutdown()


def test_desktop_act_batch_sequence_wait_and_screen_changed(tmp_path):
    frame_color = [(30, 40, 50)]

    class _ColorGrabber:
        def __init__(self, *_a, **_kw):
            self.frame_seq = 1

        def start(self):
            pass

        def stop(self):
            pass

        def get_latest_image(self, timeout=3.0):
            return Image.new("RGB", (1920, 1080), frame_color[0])

        def get_fresh_image(self, after_seq=0, timeout=0.45):
            return self.get_latest_image()

    backend = _FakePortalBackend()
    sleeps: list[float] = []
    elements = [
        OverlayElement(1, 100, 200, 200, 300, "entry: Search"),
        OverlayElement(2, 300, 200, 400, 300, "push button: Go"),
        OverlayElement(3, 500, 200, 600, 300, "push button: Clear"),
    ]
    mgr = DesktopManager(
        portal_backend_factory=lambda **kw: backend,
        grabber_factory=_ColorGrabber,
        grounder=_FakeGrounder(elements=elements),
        shortcut_watcher_factory=_FakeShortcutWatcher,
        sleep_fn=sleeps.append,
        cache_dir=str(tmp_path),
    )
    try:
        # Initial look populates SoM elements & baseline raw thumb
        mgr.look(overlay="auto")

        # 1) Unchanged screen triggers screen_changed=False + note
        sleeps.clear()
        backend.events.clear()
        unchanged = mgr.act(
            actions=[
                {"action": "click", "element_id": 1},
                {"action": "wait", "ms": 250},
                {"action": "type", "text": "abc", "submit": True},
                {"action": "key", "combo": "Ctrl+a"},
                {"action": "scroll", "x": 500, "y": 500, "dy": -2},
                {"action": "move", "x": 600, "y": 600},
                {"action": "drag", "start_x": 100, "start_y": 100, "end_x": 200, "end_y": 200, "duration_ms": 50},
                {"action": "wait", "ms": 99999},  # clamped to 5000ms
            ],
            resolution="low",
        )
        assert unchanged["completed_steps"] == 8
        assert unchanged["total_steps"] == 8
        assert unchanged["screen_changed"] is False
        assert SCREEN_UNCHANGED_NOTE in unchanged["result"]
        assert "media" in unchanged and unchanged["media"][0].endswith(".webp")
        # Wait steps slept 0.25s and clamped 99999ms -> 5.0s
        assert any(abs(s - 0.25) < 1e-6 for s in sleeps)
        assert any(abs(s - 5.0) < 1e-6 for s in sleeps)

        # 2) Changed screen yields screen_changed=True and omits unchanged note
        orig_key = backend.notify_keyboard_keysym

        def _mutating_key(ks, pressed):
            orig_key(ks, pressed)
            frame_color[0] = (200, 210, 220)

        backend.notify_keyboard_keysym = _mutating_key
        changed_res = mgr.act(
            actions=[{"action": "key", "combo": "Return"}],
            resolution="high",
            settle_ms=50,
        )
        assert changed_res["completed_steps"] == 1
        assert changed_res["screen_changed"] is True
        assert SCREEN_UNCHANGED_NOTE not in changed_res["result"]
        with Image.open(changed_res["media"][0]) as im:
            assert im.size == (1280, 720)

        # 3) Dispatch through DesktopSkill.execute("act", ...), "look", "zoom"
        from engrams.tools.desktop.engram.tool import DesktopSkill

        skill = DesktopSkill(orchestrator=None)
        skill.manager = mgr
        via_skill = skill.execute(
            "act",
            actions=[{"action": "wait", "ms": 0}],
            screenshot=False,
        )
        assert via_skill["status"] == "ok"
        assert via_skill["completed_steps"] == 1

        look_via_skill = skill.execute("look", overlay="clean", resolution="high")
        with Image.open(look_via_skill["media"][0]) as im:
            assert im.size == (1280, 720)

        zoom_via_skill = skill.execute("zoom", x1=100, y1=100, x2=400, y2=400, resolution="high")
        with Image.open(zoom_via_skill["media"][0]) as im:
            assert max(im.size) == 1024
    finally:
        mgr.shutdown()


def test_desktop_act_validation_limits_error_screenshot_and_interrupt(tmp_path):
    backend = _FakePortalBackend()
    mgr = DesktopManager(
        portal_backend_factory=lambda **kw: backend,
        grabber_factory=_FakeGrabber,
        grounder=_FakeGrounder(),
        shortcut_watcher_factory=_FakeShortcutWatcher,
        sleep_fn=lambda _s: None,
        cache_dir=str(tmp_path),
    )
    try:
        # Empty & over-limit batches rejected
        assert "error" in mgr.act([])
        assert "error" in mgr.act([{"action": "wait", "ms": 0}] * (MAX_BATCH_ACTIONS + 1))
        assert "error" in mgr.act([{"action": "wait", "ms": 0}], resolution="bogus")
        assert "error" in mgr.act([{"action": "wait", "ms": 0}], overlay="bogus")
        assert "error" in mgr.act([{"action": "wait", "ms": 0}], settle_ms="not_int")

        # stop_on_error=True stops immediately and attaches a failure screenshot
        err_res = mgr.act(
            [
                {"action": "click", "x": 100, "y": 100},
                {"action": "click", "element_id": 999},  # unknown element
                {"action": "type", "text": "must not run"},
            ],
            stop_on_error=True,
            screenshot=True,
        )
        assert "error" in err_res
        assert err_res["completed_steps"] == 1
        assert err_res["total_steps"] == 3
        assert err_res["failed_step_index"] == 1
        assert "media" in err_res and os.path.isfile(err_res["media"][0])
        assert not any(e[0] == "key" for e in backend.events)

        # stop_on_error=False continues past invalid step
        backend.events.clear()
        cont_res = mgr.act(
            [
                {"action": "unknown_op"},
                {"action": "click", "x": 200, "y": 200},
            ],
            stop_on_error=False,
            screenshot=False,
        )
        assert cont_res["completed_steps"] == 1
        assert cont_res["total_steps"] == 2
        assert cont_res["failed_step_index"] == 0
        assert any(e[0] == "button" for e in backend.events)

        # Mid-batch [USER_INTERRUPT] during a wait step aborts immediately before next step
        def _interrupt_on_wait(secs: float):
            if secs >= 0.04:
                mgr.interrupt_by_user(trigger="global_shortcut")

        mgr._sleep_fn = _interrupt_on_wait
        backend.events.clear()
        int_res = mgr.act(
            [
                {"action": "click", "x": 300, "y": 300},
                {"action": "wait", "ms": 50},
                {"action": "type", "text": "should never execute"},
            ],
            screenshot=True,
        )
        assert int_res["interrupted"] is True
        assert "[USER_INTERRUPT]" in int_res["message"]
        assert not any(e[0] == "key" for e in backend.events)
    finally:
        mgr.shutdown()


def test_orchestrator_suppresses_intermediate_desktop_screenshots():
    from core.orchestrator import AmityOrchestrator

    def _run_turn(calls):
        orch = AmityOrchestrator.__new__(AmityOrchestrator)
        orch.agent_id = "desktop_suppress_agent"
        orch._is_sleep_cycle = False
        orch._is_aborted = MagicMock(return_value=False)
        orch.get_fatigue = lambda: 0.0
        orch.is_paused = False
        orch.on_tool_started = MagicMock()
        orch.on_tool_finished = MagicMock()
        orch.on_tool_execution_finished = MagicMock()

        captured = []

        def _exec(fn_name, fn_args, call_id=None):
            captured.append((fn_name, fn_args))
            return {"status": "ok"}

        fake_tool = SimpleNamespace(icon="🖥️", color="#10B981", is_command_async=lambda *a: False)
        orch.cerebrum = SimpleNamespace(
            tools={"Desktop": fake_tool, "Tools": fake_tool, "Speaker": fake_tool},
            execute_tool_call=_exec,
        )
        orch._async_tool_execution(calls, 0.0)
        return captured

    # 1. Direct multi-call: click followed by type -> click gets screenshot=False, type untouched
    click_args = {"x": 100, "y": 200}
    type_args = {"text": "hello"}
    cap = _run_turn(
        [
            SimpleNamespace(name="Desktop_click", args=click_args),
            SimpleNamespace(name="Desktop_type", args=type_args),
        ]
    )
    assert cap[0] == ("Desktop_click", {"x": 100, "y": 200, "screenshot": False})
    assert cap[1] == ("Desktop_type", {"text": "hello"})
    assert "screenshot" not in click_args  # original dict not mutated

    # 2. Explicit screenshot=True on intermediate call is preserved
    cap_explicit = _run_turn(
        [
            SimpleNamespace(name="Desktop_click", args={"x": 100, "y": 200, "screenshot": True}),
            SimpleNamespace(name="Desktop_type", args={"text": "hello"}),
        ]
    )
    assert cap_explicit[0][1]["screenshot"] is True

    # 3. Desktop_act followed by Desktop_look suppresses Desktop_act screenshot
    cap_act = _run_turn(
        [
            SimpleNamespace(name="Desktop_act", args={"actions": [{"action": "click", "x": 10, "y": 20}]}),
            SimpleNamespace(name="Desktop_look", args={"resolution": "high"}),
        ]
    )
    assert cap_act[0][1]["screenshot"] is False
    assert cap_act[1][1] == {"resolution": "high"}

    # 4. Tools_invoke with dict AND JSON-string arguments both suppressed; explicit True preserved
    inner_dict = {"x": 50, "y": 60}
    cap_inv = _run_turn(
        [
            SimpleNamespace(
                name="Tools_invoke",
                args={"tool_name": "Desktop_click", "arguments": inner_dict},
            ),
            SimpleNamespace(
                name="Tools_invoke",
                args={"tool_name": "Desktop_type", "arguments": json.dumps({"text": "abc"})},
            ),
            SimpleNamespace(
                name="Tools_invoke",
                args={"tool_name": "Desktop_key", "arguments": json.dumps({"combo": "Return", "screenshot": True})},
            ),
            SimpleNamespace(name="Desktop_look", args={}),
        ]
    )
    assert cap_inv[0][1]["arguments"] == {"x": 50, "y": 60, "screenshot": False}
    assert "screenshot" not in inner_dict  # original nested dict not mutated
    assert cap_inv[1][1]["arguments"] == {"text": "abc", "screenshot": False}
    # Explicit screenshot=True inside JSON-string arguments preserved (not suppressed)
    assert cap_inv[2][1]["arguments"] == json.dumps({"combo": "Return", "screenshot": True})

    # 5. Non-Desktop or Desktop_stop trailing call does NOT suppress click screenshot
    cap_non_desk = _run_turn(
        [
            SimpleNamespace(name="Desktop_click", args={"x": 10, "y": 20}),
            SimpleNamespace(name="Speaker_output_text", args={"text": "Done"}),
        ]
    )
    assert "screenshot" not in cap_non_desk[0][1]

    cap_stop = _run_turn(
        [
            SimpleNamespace(name="Desktop_click", args={"x": 10, "y": 20}),
            SimpleNamespace(name="Desktop_stop", args={}),
        ]
    )
    assert "screenshot" not in cap_stop[0][1]


def test_look_passes_use_backoff_for_auto_and_bypasses_for_explicit_som(tmp_path):
    recorded_kwargs: list[dict] = []

    class _RecordingGrounder(_FakeGrounder):
        def extract_active_window_elements(self, **kwargs):
            recorded_kwargs.append(dict(kwargs))
            if kwargs.get("use_backoff"):
                return []
            return [OverlayElement(1, 100, 100, 200, 200, "push button: CanvasMenu")]

    mgr = DesktopManager(
        portal_backend_factory=lambda **kw: _FakePortalBackend(**kw),
        grabber_factory=_FakeGrabber,
        grounder=_RecordingGrounder(),
        shortcut_watcher_factory=_FakeShortcutWatcher,
        cache_dir=str(tmp_path),
    )
    try:
        res_auto = mgr.look(overlay="auto")
        assert "overlay=grid" in res_auto["result"]
        assert recorded_kwargs[-1]["use_backoff"] is True

        res_som = mgr.look(overlay="som")
        assert "overlay=som" in res_som["result"]
        assert "[1] push button: CanvasMenu" in res_som["result"]
        assert recorded_kwargs[-1]["use_backoff"] is False
    finally:
        mgr.shutdown()


def test_look_aspect_ratio_and_pixel_coord_space_move_and_drag_path(tmp_path):
    class _QhdPortalBackend(_FakePortalBackend):
        def start(self, **kwargs):
            info = super().start(**kwargs)
            return PortalSessionInfo(
                session_handle=info.session_handle,
                devices=info.devices,
                streams=(
                    StreamInfo(
                        node_id=42,
                        size=(2560, 1440),
                        logical_size=(2560, 1440),
                        position=(0, 0),
                    ),
                ),
                clipboard_enabled=info.clipboard_enabled,
                restore_token=info.restore_token,
                pipewire_fd=info.pipewire_fd,
            )

    backend = _QhdPortalBackend()
    mgr = DesktopManager(
        portal_backend_factory=lambda **kw: backend,
        grabber_factory=_FakeGrabber,
        grounder=_FakeGrounder(),
        shortcut_watcher_factory=_FakeShortcutWatcher,
        sleep_fn=lambda _s: None,
        cache_dir=str(tmp_path),
    )
    try:
        look_res = mgr.look(overlay="grid")
        assert "logical_size=2560x1440 (aspect=1.78)" in look_res["result"]

        # Move in logical pixel space: (1280, 720) -> normalized (500.0, 500.0)
        backend.events.clear()
        move_res = mgr.move(x=640, y=360, duration_ms=0, coord_space="pixels")
        assert move_res["status"] == "ok"
        assert move_res["cursor"] == [250.0, 250.0]
        assert ("motion", 640.0, 360.0) in backend.events

        # Invalid coord_space on move returns error payload cleanly
        bad_move = mgr.move(x=100, y=100, duration_ms=0, coord_space="bogus")
        assert "error" in bad_move

        # Drag true circle of radius 200px centered at (1280, 720) on 2560x1440
        backend.events.clear()
        circle_svg = "M 1480 720 A 200 200 0 1 0 1080 720 A 200 200 0 1 0 1480 720"
        drag_res = mgr.drag_path(
            svg_path=circle_svg,
            duration_ms=400,
            coord_space="pixels",
            screenshot=False,
        )
        assert drag_res["status"] == "ok"
        # Collect motion events while left button is held
        held = False
        stroke_pts: list[tuple[float, float]] = []
        for ev in backend.events:
            if ev == ("button", BTN_LEFT, True):
                held = True
            elif ev == ("button", BTN_LEFT, False):
                held = False
            elif held and ev[0] == "motion":
                stroke_pts.append((ev[1], ev[2]))
        assert len(stroke_pts) >= 15
        xs = [p[0] for p in stroke_pts]
        ys = [p[1] for p in stroke_pts]
        assert (max(xs) - min(xs)) == pytest.approx(400.0, abs=10.0)
        assert (max(ys) - min(ys)) == pytest.approx(400.0, abs=10.0)

        # Tool execute() forwards coord_space on both move and drag_path
        from engrams.tools.desktop.engram.tool import DesktopSkill

        skill = DesktopSkill(orchestrator=None)
        skill.manager = mgr
        via_move = skill.execute("move", x=1920, y=1080, duration_ms=0, coord_space="pixels")
        assert via_move["status"] == "ok"
        assert via_move["cursor"] == [750.0, 750.0]

        via_drag = skill.execute(
            "drag_path",
            points=[[640, 360], [1920, 1080]],
            coord_space="pixels",
            duration_ms=150,
            screenshot=False,
        )
        assert via_drag["status"] == "ok"
    finally:
        mgr.shutdown()


def test_post_action_adaptive_recheck_and_universal_screen_changed(tmp_path):
    import io

    class _ScriptedGrabber:
        """Serves scripted RGB colors per call to test immediate change, delayed repaint, and unchanged."""

        def __init__(self, *_a, **_kw):
            self.frame_seq = 1
            self.current_color = (20, 20, 20)
            self.delayed_color: tuple[int, int, int] | None = None
            self.fresh_calls: list[tuple[int, float]] = []

        def start(self):
            pass

        def stop(self):
            pass

        def _img(self, color):
            return Image.new("RGB", (640, 360), color)

        def get_latest_jpeg(self):
            buf = io.BytesIO()
            self._img(self.current_color).save(buf, format="JPEG")
            return buf.getvalue()

        def get_latest_image(self, timeout=3.0):
            return self._img(self.current_color)

        def get_fresh_image(self, after_seq=0, timeout=0.45):
            self.fresh_calls.append((after_seq, timeout))
            if self.delayed_color is not None:
                self.current_color = self.delayed_color
                self.delayed_color = None
                self.frame_seq += 1
            return self._img(self.current_color)

    grabber_holder: list[_ScriptedGrabber] = []
    sleeps: list[float] = []

    def _make_grabber(*args, **kwargs):
        g = _ScriptedGrabber(*args, **kwargs)
        grabber_holder.append(g)
        return g

    backend = _FakePortalBackend()
    mgr = DesktopManager(
        portal_backend_factory=lambda **kw: backend,
        grabber_factory=_make_grabber,
        grounder=_FakeGrounder(),
        shortcut_watcher_factory=_FakeShortcutWatcher,
        sleep_fn=sleeps.append,
        cache_dir=str(tmp_path),
    )
    try:
        mgr.start()
        g = grabber_holder[-1]

        # 1. Immediate change during settle -> zero extra re-check wait (fresh_calls == [])
        def _repaint_during_settle(secs: float):
            sleeps.append(secs)
            if secs >= 0.15:
                g.current_color = (200, 200, 200)
                g.frame_seq += 1

        mgr._sleep_fn = _repaint_during_settle
        g.fresh_calls.clear()
        res_fast = mgr.press_key("Ctrl+z", screenshot=True)
        assert res_fast["screen_changed"] is True
        assert SCREEN_UNCHANGED_NOTE not in res_fast["result"]
        assert g.fresh_calls == []

        # 2. Delayed repaint (e.g. GIMP Ctrl+Z arriving on keepalive/next frame):
        #    first capture still sees stale (200,200,200), single re-check catches (80,180,220)
        g.frame_seq += 1
        g.delayed_color = (80, 180, 220)
        g.fresh_calls.clear()
        sleeps.clear()

        def _advance_seq_only_during_settle(secs: float):
            sleeps.append(secs)
            # First frame arrives during settle with stale pixels (before delayed repaint commits)
            if secs >= 0.15:
                g.frame_seq += 1

        mgr._sleep_fn = _advance_seq_only_during_settle
        res_delayed = mgr.press_key("Ctrl+z", screenshot=True)
        assert any(abs(s - 0.15) < 1e-6 for s in sleeps)
        assert len(g.fresh_calls) == 1
        assert g.fresh_calls[0][1] == pytest.approx(0.25)
        assert res_delayed["screen_changed"] is True
        assert SCREEN_UNCHANGED_NOTE not in res_delayed["result"]

        # 3. Genuinely unchanged screen -> single re-check, screen_changed=False + note
        g.delayed_color = None
        g.fresh_calls.clear()
        res_same = mgr.click(x=500, y=500, screenshot=True)
        assert len(g.fresh_calls) == 1
        assert g.fresh_calls[0][1] == pytest.approx(0.25)
        assert res_same["screen_changed"] is False
        assert res_same["result"].count(SCREEN_UNCHANGED_NOTE) == 1

        # 4. Desktop_act: no duplicate SCREEN_UNCHANGED_NOTE & key settle bumped to 0.15s
        sleeps.clear()
        g.fresh_calls.clear()
        act_res = mgr.act([{"action": "key", "combo": "Ctrl+z"}], screenshot=True)
        assert any(abs(s - 0.15) < 1e-6 for s in sleeps)
        assert act_res["screen_changed"] is False
        assert act_res["result"].count(SCREEN_UNCHANGED_NOTE) == 1
    finally:
        mgr.shutdown()


def test_desktop_tool_declarations_signpost_and_coord_space_schema():
    from engrams.tools.desktop.engram.tool import DesktopSkill

    skill = DesktopSkill(orchestrator=None)
    decls = {d["name"]: d for d in skill.get_tool_declarations()}

    act_desc = decls["Desktop_act"]["description"]
    for tool_name in ("Desktop_drag_path", "Desktop_zoom", "Desktop_windows", "Desktop_stop"):
        assert tool_name in act_desc

    for name in ("Desktop_drag_path", "Desktop_move"):
        props = decls[name]["parameters"]["properties"]
        assert "coord_space" in props
        assert "pixels" in props["coord_space"]["description"]
        assert "normalized" in props["coord_space"]["description"]

    drag_path_props = decls["Desktop_drag_path"]["parameters"]["properties"]
    assert "hold_start_ms" in drag_path_props
    assert "hold_end_ms" in drag_path_props


def test_no_phantom_crosshair_before_first_pointer_move(tmp_path, monkeypatch):
    import core.desktop.manager as dm

    overlay_cursors: list[tuple[float, float] | None] = []
    zoom_cursors: list[tuple[float, float] | None] = []

    orig_overlay = dm.render_desktop_overlay
    orig_zoom = dm.render_zoom_crop

    def _spy_overlay(image, *args, **kwargs):
        overlay_cursors.append(kwargs.get("cursor_norm"))
        return orig_overlay(image, *args, **kwargs)

    def _spy_zoom(image, *args, **kwargs):
        zoom_cursors.append(kwargs.get("cursor_norm"))
        return orig_zoom(image, *args, **kwargs)

    monkeypatch.setattr(dm, "render_desktop_overlay", _spy_overlay)
    monkeypatch.setattr(dm, "render_zoom_crop", _spy_zoom)

    mgr = DesktopManager(
        portal_backend_factory=lambda **kw: _FakePortalBackend(**kw),
        grabber_factory=_FakeGrabber,
        grounder=_FakeGrounder(),
        shortcut_watcher_factory=_FakeShortcutWatcher,
        sleep_fn=lambda _s: None,
        cache_dir=str(tmp_path),
    )
    try:
        assert mgr._cursor_known is False

        # Initial look & zoom before any move must omit cursor crosshair
        look_init = mgr.look(overlay="grid")
        assert overlay_cursors[-1] is None
        assert "cursor=unknown" in look_init["result"]

        mgr.zoom(100, 100, 400, 400)
        assert zoom_cursors[-1] is None

        # Moving pointer sets _cursor_known=True and draws crosshair at actual coordinates
        mgr.move(x=250, y=350, duration_ms=0)
        assert mgr._cursor_known is True

        look_after = mgr.look(overlay="grid")
        assert overlay_cursors[-1] == (250.0, 350.0)
        assert "cursor=(250.0, 350.0)" in look_after["result"]

        mgr.zoom(100, 100, 500, 500)
        assert zoom_cursors[-1] == (250.0, 350.0)

        # stop() resets _cursor_known back to False
        mgr.stop()
        assert mgr._cursor_known is False

        # Re-starting session keeps _cursor_known=False until next move
        mgr.start()
        assert mgr._cursor_known is False
        mgr.look(overlay="grid")
        assert overlay_cursors[-1] is None
    finally:
        mgr.shutdown()
        assert mgr._cursor_known is False


def test_fast_warp_settle_and_act_click_to_key_type_focus_pacing(tmp_path):
    from core.desktop.manager import ACT_CLICK_FOCUS_SETTLE_S, FAST_WARP_SETTLE_S

    backend = _FakePortalBackend()
    timeline: list[tuple] = []

    orig_motion = backend.notify_pointer_motion_absolute
    orig_btn = backend.notify_pointer_button
    orig_key = backend.notify_keyboard_keysym

    def _rec_motion(lx, ly, **kw):
        timeline.append(("motion", round(lx, 1), round(ly, 1)))
        return orig_motion(lx, ly, **kw)

    def _rec_btn(code, pressed):
        timeline.append(("button", code, pressed))
        return orig_btn(code, pressed)

    def _rec_key(ks, pressed):
        timeline.append(("key", ks, pressed))
        return orig_key(ks, pressed)

    backend.notify_pointer_motion_absolute = _rec_motion
    backend.notify_pointer_button = _rec_btn
    backend.notify_keyboard_keysym = _rec_key

    def _rec_sleep(secs: float):
        timeline.append(("sleep", round(secs, 6)))

    mgr = DesktopManager(
        portal_backend_factory=lambda **kw: backend,
        grabber_factory=_FakeGrabber,
        grounder=_FakeGrounder(),
        shortcut_watcher_factory=_FakeShortcutWatcher,
        sleep_fn=_rec_sleep,
        cache_dir=str(tmp_path),
    )
    try:
        mgr.start()

        # 1. fast=True warp moving >1 norm unit sleeps 0.018s AFTER motion and BEFORE button_down
        timeline.clear()
        mgr.click(x=200, y=200, fast=True, screenshot=False)
        motion_idx = next(i for i, e in enumerate(timeline) if e[0] == "motion")
        warp_sleep_idx = next(
            i for i, e in enumerate(timeline)
            if e[0] == "sleep" and abs(e[1] - FAST_WARP_SETTLE_S) < 1e-6
        )
        btn_down_idx = next(i for i, e in enumerate(timeline) if e == ("button", BTN_LEFT, True))
        assert motion_idx < warp_sleep_idx < btn_down_idx

        # 2. fast=True when already at target (<=1.0 norm unit, cursor known) skips 0.018s settle
        timeline.clear()
        mgr.click(x=200.5, y=200.5, fast=True, screenshot=False)
        assert not any(
            e[0] == "sleep" and abs(e[1] - FAST_WARP_SETTLE_S) < 1e-6
            for e in timeline
        )

        # 3. act(): click immediately followed by key inserts 0.030s focus settle
        timeline.clear()
        mgr.act(
            actions=[
                {"action": "click", "x": 300, "y": 300},
                {"action": "key", "combo": "Ctrl+a"},
            ],
            screenshot=False,
        )
        btn_up_idx = next(i for i, e in enumerate(timeline) if e == ("button", BTN_LEFT, False))
        focus_sleep_idx = next(
            i for i, e in enumerate(timeline)
            if e[0] == "sleep" and abs(e[1] - ACT_CLICK_FOCUS_SETTLE_S) < 1e-6
        )
        first_key_idx = next(i for i, e in enumerate(timeline) if e[0] == "key")
        assert btn_up_idx < focus_sleep_idx < first_key_idx

        # 4. act(): click immediately followed by type also inserts 0.030s focus settle
        timeline.clear()
        mgr.act(
            actions=[
                {"action": "click", "x": 400, "y": 400},
                {"action": "type", "text": "a"},
            ],
            screenshot=False,
        )
        assert any(
            e[0] == "sleep" and abs(e[1] - ACT_CLICK_FOCUS_SETTLE_S) < 1e-6
            for e in timeline
        )

        # 5. act(): explicit wait between click and type omits extra 0.030s focus settle
        timeline.clear()
        mgr.act(
            actions=[
                {"action": "click", "x": 500, "y": 500},
                {"action": "wait", "ms": 50},
                {"action": "type", "text": "a"},
            ],
            screenshot=False,
        )
        assert any(e[0] == "sleep" and abs(e[1] - 0.050) < 1e-6 for e in timeline)
        assert not any(
            e[0] == "sleep" and abs(e[1] - ACT_CLICK_FOCUS_SETTLE_S) < 1e-6
            for e in timeline
        )

        # 6. act(): consecutive clicks / click-to-move omit 0.030s focus settle
        timeline.clear()
        mgr.act(
            actions=[
                {"action": "click", "x": 500, "y": 500},
                {"action": "click", "x": 550, "y": 550},
                {"action": "move", "x": 600, "y": 600},
            ],
            screenshot=False,
        )
        assert not any(
            e[0] == "sleep" and abs(e[1] - ACT_CLICK_FOCUS_SETTLE_S) < 1e-6
            for e in timeline
        )
    finally:
        mgr.shutdown()


def test_type_text_repeated_character_min_interval(tmp_path):
    from core.desktop.manager import REPEATED_KEY_MIN_INTERVAL_S

    backend = _FakePortalBackend(clipboard_enabled=False)
    timeline: list[tuple] = []

    orig_key = backend.notify_keyboard_keysym

    def _rec_key(ks, pressed):
        timeline.append(("key", ks, pressed))
        return orig_key(ks, pressed)

    backend.notify_keyboard_keysym = _rec_key

    def _rec_sleep(secs: float):
        timeline.append(("sleep", round(secs, 6)))

    mgr = DesktopManager(
        portal_backend_factory=lambda **kw: backend,
        grabber_factory=_FakeGrabber,
        grounder=_FakeGrounder(),
        shortcut_watcher_factory=_FakeShortcutWatcher,
        sleep_fn=_rec_sleep,
        cache_dir=str(tmp_path),
    )
    try:
        mgr.start()

        # "100" at interval_ms=3: 3ms between '1' and '0', >=12ms between '0' and '0'
        timeline.clear()
        res = mgr.type_text("100", interval_ms=3, screenshot=False)
        assert res["status"] == "ok"
        sleeps = [e[1] for e in timeline if e[0] == "sleep"]
        assert len(sleeps) == 2
        assert sleeps[0] == pytest.approx(0.003)
        assert sleeps[1] >= REPEATED_KEY_MIN_INTERVAL_S
        assert sleeps[1] == pytest.approx(0.012)

        # Verify ordering: '1' up -> 3ms -> '0' down/up -> 12ms -> '0' down/up
        assert timeline == [
            ("key", ord("1"), True),
            ("key", ord("1"), False),
            ("sleep", 0.003),
            ("key", ord("0"), True),
            ("key", ord("0"), False),
            ("sleep", 0.012),
            ("key", ord("0"), True),
            ("key", ord("0"), False),
        ]

        # Even at interval_ms=0, repeated adjacent characters still wait >=12ms
        timeline.clear()
        mgr.type_text("100", interval_ms=0, screenshot=False)
        sleeps_zero = [e[1] for e in timeline if e[0] == "sleep"]
        assert sleeps_zero == [pytest.approx(0.012)]

        # Higher interval_ms (20ms) is preserved for both distinct and repeated chars
        timeline.clear()
        mgr.type_text("100", interval_ms=20, screenshot=False)
        sleeps_slow = [e[1] for e in timeline if e[0] == "sleep"]
        assert sleeps_slow == [pytest.approx(0.020), pytest.approx(0.020)]
    finally:
        mgr.shutdown()


def test_screen_changed_localized_hybrid_and_zoom_refreshes_thumb(tmp_path):
    w, h = 64, 36
    base = bytearray([100] * (w * h))

    # 1. Identical frame -> False
    assert DesktopManager._screen_changed(bytes(base), bytes(base)) is False

    # 2. Localized 5x5 patch (25 pixels) changing by +40/255 -> True
    #    (Global mean is 25*40/(2304*255) = 0.434/255, well below 1.5/255!)
    patch = bytearray(base)
    for py in range(10, 15):
        for px in range(20, 25):
            patch[py * w + px] = 140
    assert DesktopManager._screen_changed(bytes(base), bytes(patch)) is True

    # 3. Uniform ±2 quantization noise across entire 64x36 frame -> False
    noisy = bytearray(102 if (i % 2 == 0) else 98 for i in range(w * h))
    assert DesktopManager._screen_changed(bytes(base), bytes(noisy)) is False

    # 4. Tiny 1–2 pixel cursor blink (even 255/255 delta) -> False
    blink = bytearray(base)
    blink[0] = 255
    blink[1] = 0
    assert DesktopManager._screen_changed(bytes(base), bytes(blink)) is False

    # 5. Broad subtle shift (+5 across frame) -> True via global mean rule
    broad = bytearray([105] * (w * h))
    assert DesktopManager._screen_changed(bytes(base), bytes(broad)) is True

    # 6. zoom() refreshes _last_raw_thumb from full uncropped raw_img
    current_color = [(30, 30, 30)]

    class _DynamicGrabber:
        def __init__(self, *_a, **_kw):
            self.frame_seq = 1

        def start(self):
            pass

        def stop(self):
            pass

        def get_latest_image(self, timeout=3.0):
            return Image.new("RGB", (1920, 1080), current_color[0])

    mgr = DesktopManager(
        portal_backend_factory=lambda **kw: _FakePortalBackend(**kw),
        grabber_factory=_DynamicGrabber,
        grounder=_FakeGrounder(),
        shortcut_watcher_factory=_FakeShortcutWatcher,
        cache_dir=str(tmp_path),
    )
    try:
        mgr.look(overlay="clean")
        thumb_before = mgr._last_raw_thumb
        assert thumb_before is not None

        current_color[0] = (200, 200, 200)
        mgr.zoom(100, 100, 300, 300)
        thumb_after = mgr._last_raw_thumb
        assert thumb_after is not None
        assert DesktopManager._screen_changed(thumb_before, thumb_after) is True
    finally:
        mgr.shutdown()


def test_drag_path_hold_start_and_hold_end_dwell_and_interrupt(tmp_path):
    backend = _FakePortalBackend()
    timeline: list[tuple] = []

    orig_motion = backend.notify_pointer_motion_absolute
    orig_btn = backend.notify_pointer_button

    def _rec_motion(lx, ly, **kw):
        timeline.append(("motion", round(lx, 1), round(ly, 1)))
        return orig_motion(lx, ly, **kw)

    def _rec_btn(code, pressed):
        timeline.append(("button", code, pressed))
        return orig_btn(code, pressed)

    backend.notify_pointer_motion_absolute = _rec_motion
    backend.notify_pointer_button = _rec_btn

    def _rec_sleep(secs: float):
        timeline.append(("sleep", round(secs, 6)))

    mgr = DesktopManager(
        portal_backend_factory=lambda **kw: backend,
        grabber_factory=_FakeGrabber,
        grounder=_FakeGrounder(),
        shortcut_watcher_factory=_FakeShortcutWatcher,
        sleep_fn=_rec_sleep,
        cache_dir=str(tmp_path),
    )
    try:
        mgr.start()

        # 1. Default dwell: hold_start_ms=20 after button_down, hold_end_ms=35 before button_up
        timeline.clear()
        res = mgr.drag_path(
            points=[[100, 100], [300, 100]],
            duration_ms=200,
            screenshot=False,
        )
        assert res["status"] == "ok"
        down_idx = timeline.index(("button", BTN_LEFT, True))
        up_idx = timeline.index(("button", BTN_LEFT, False))
        assert timeline[down_idx + 1] == ("sleep", 0.02)
        assert timeline[up_idx - 1] == ("sleep", 0.035)

        # 2. Custom hold_start_ms / hold_end_ms via DesktopSkill.execute("drag_path", ...)
        from engrams.tools.desktop.engram.tool import DesktopSkill

        skill = DesktopSkill(orchestrator=None)
        skill.manager = mgr
        timeline.clear()
        res_custom = skill.execute(
            "drag_path",
            svg_path="M 100 100 L 200 100 M 300 300 L 400 300",
            duration_ms=200,
            hold_start_ms=45,
            hold_end_ms=70,
            screenshot=False,
        )
        assert res_custom["status"] == "ok"
        assert res_custom["strokes"] == 2
        downs = [i for i, e in enumerate(timeline) if e == ("button", BTN_LEFT, True)]
        ups = [i for i, e in enumerate(timeline) if e == ("button", BTN_LEFT, False)]
        assert len(downs) == 2 and len(ups) == 2
        for d_i, u_i in zip(downs, ups):
            assert timeline[d_i + 1] == ("sleep", 0.045)
            assert timeline[u_i - 1] == ("sleep", 0.07)

        # 3. Interrupt during hold_end_ms dwell still releases mouse button cleanly
        def _interrupt_on_end_dwell(secs: float):
            timeline.append(("sleep", round(secs, 6)))
            if abs(secs - 0.09) < 1e-6:
                mgr.interrupt_by_user(trigger="global_shortcut")

        mgr._sleep_fn = _interrupt_on_end_dwell
        timeline.clear()
        int_res = mgr.drag_path(
            points=[[100, 100], [200, 100]],
            duration_ms=100,
            hold_start_ms=10,
            hold_end_ms=90,
            screenshot=False,
        )
        assert int_res["interrupted"] is True
        assert ("button", BTN_LEFT, False) in timeline
    finally:
        mgr.shutdown()


def test_scroll_sign_convention_semantic_direction_and_invert_scroll(tmp_path, monkeypatch):
    """Verify canonical +dy=down default, semantic direction/steps, and swapped-scroll inversion."""
    from core.desktop.portal_backend import AXIS_HORIZONTAL, AXIS_VERTICAL
    from engrams.tools.desktop.engram.tool import DesktopSkill

    backend = _FakePortalBackend()
    settings = _FakeSettings()
    mgr = DesktopManager(
        settings_manager=settings,
        portal_backend_factory=lambda **kw: backend,
        grabber_factory=lambda *a, **kw: _FakeGrabber(*a, **kw),
        grounder=_FakeGrounder([]),
        shortcut_watcher_factory=lambda **kw: _FakeShortcutWatcher(**kw),
        sleep_fn=lambda _s: None,
        cache_dir=str(tmp_path),
        platform="linux",
        env={},
    )
    try:
        assert mgr.start()["status"] == "started"
        assert mgr.invert_scroll is False

        # 1. Default scroll() scrolls down (+3 on AXIS_VERTICAL)
        backend.events.clear()
        res_default = mgr.scroll(screenshot=False)
        assert res_default == {"status": "ok", "dx": 0.0, "dy": 3.0, "inverted": False}
        assert ("axis_discrete", AXIS_VERTICAL, 3) in backend.events

        # 2. Horizontal-only scroll(dx=4) does not add unwanted vertical scroll
        backend.events.clear()
        res_h = mgr.scroll(dx=4, screenshot=False)
        assert res_h == {"status": "ok", "dx": 4.0, "dy": 0.0, "inverted": False}
        assert backend.events == [("axis_discrete", AXIS_HORIZONTAL, 4)]

        # 3. Semantic directions via scroll() and Desktop_act
        backend.events.clear()
        assert mgr.scroll(direction="down", steps=5, screenshot=False)["dy"] == 5.0
        assert mgr.scroll(direction="up", steps=2, screenshot=False)["dy"] == -2.0
        assert mgr.scroll(direction="right", steps=4, screenshot=False)["dx"] == 4.0
        assert mgr.scroll(direction="left", steps=3, screenshot=False)["dx"] == -3.0
        assert backend.events == [
            ("axis_discrete", AXIS_VERTICAL, 5),
            ("axis_discrete", AXIS_VERTICAL, -2),
            ("axis_discrete", AXIS_HORIZONTAL, 4),
            ("axis_discrete", AXIS_HORIZONTAL, -3),
        ]

        bad = mgr.scroll(direction="diagonal", screenshot=False)
        assert "error" in bad

        backend.events.clear()
        act_res = mgr.act(
            actions=[{"action": "scroll", "x": 500, "y": 500, "direction": "down", "steps": 6}],
            screenshot=False,
        )
        assert act_res["status"] == "ok"
        assert ("axis_discrete", AXIS_VERTICAL, 6) in backend.events

        # 4. Swapped/inverted scroll via setting core.desktop.invert_scroll=True
        settings.data["core.desktop.invert_scroll"] = True
        assert mgr.invert_scroll is True
        backend.events.clear()
        inv_res = mgr.scroll(direction="down", steps=5, screenshot=False)
        assert inv_res == {"status": "ok", "dx": 0.0, "dy": 5.0, "inverted": True}
        assert ("axis_discrete", AXIS_VERTICAL, -5) in backend.events

        # Smooth axis also respects invert_scroll
        backend.events.clear()
        mgr.scroll(direction="right", steps=2, smooth=True, screenshot=False)
        assert ("axis", -2.0, 0.0, True) in backend.events

        # 5. Env var OPENAMITY_DESKTOP_INVERT_SCROLL fallback when setting unset
        settings.data.pop("core.desktop.invert_scroll", None)
        mgr_env = DesktopManager(
            settings_manager=settings,
            portal_backend_factory=lambda **kw: _FakePortalBackend(),
            grabber_factory=lambda *a, **kw: _FakeGrabber(*a, **kw),
            grounder=_FakeGrounder([]),
            shortcut_watcher_factory=lambda **kw: _FakeShortcutWatcher(**kw),
            sleep_fn=lambda _s: None,
            cache_dir=str(tmp_path),
            platform="linux",
            env={"OPENAMITY_DESKTOP_INVERT_SCROLL": "1"},
        )
        assert mgr_env.invert_scroll is True

        # 6. macOS (Apple) auto-defaults to invert_scroll=True when natural scrolling is on,
        #    and False when com.apple.swipescrolldirection returns 0.
        class _FakeCompleted:
            def __init__(self, returncode, stdout):
                self.returncode = returncode
                self.stdout = stdout

        monkeypatch.setattr(
            "core.desktop.manager.subprocess.run",
            lambda *a, **kw: _FakeCompleted(0, "1\n"),
        )
        mgr_mac_nat = DesktopManager(
            settings_manager=settings,
            platform="darwin",
            env={},
            cache_dir=str(tmp_path),
        )
        assert mgr_mac_nat.invert_scroll is True

        monkeypatch.setattr(
            "core.desktop.manager.subprocess.run",
            lambda *a, **kw: _FakeCompleted(0, "0\n"),
        )
        mgr_mac_std = DesktopManager(
            settings_manager=settings,
            platform="darwin",
            env={},
            cache_dir=str(tmp_path),
        )
        assert mgr_mac_std.invert_scroll is False

        # 7. DesktopSkill schema & execute forwarding
        skill = DesktopSkill(orchestrator=None)
        skill.manager = mgr
        decls = {d["name"]: d for d in skill.get_tool_declarations()}
        scroll_props = decls["Desktop_scroll"]["parameters"]["properties"]
        assert "direction" in scroll_props and "steps" in scroll_props
        assert "+down, -up; default 3" in scroll_props["dy"]["description"]
        act_props = decls["Desktop_act"]["parameters"]["properties"]["actions"]["items"]["properties"]
        assert "direction" in act_props and "steps" in act_props
        assert "+down, -up; default 3" in act_props["dy"]["description"]

        backend.events.clear()
        exec_res = skill.execute("scroll", direction="down", steps=4, screenshot=False)
        assert exec_res == {"status": "ok", "dx": 0.0, "dy": 4.0, "inverted": False}
        assert ("axis_discrete", AXIS_VERTICAL, 4) in backend.events
    finally:
        mgr.shutdown()


def test_screen_diff_fraction_continuous_metrics_and_tool_formatting(tmp_path):
    """Verify continuous screen_diff_fraction (0.0..1.0) and concise DesktopSkill formatting."""
    from PIL import ImageDraw
    from engrams.tools.desktop.engram.tool import DesktopSkill

    w, h = 64, 36
    base = bytearray([240] * (w * h))

    # 1. Missing / mismatched buffers -> None
    assert DesktopManager._screen_diff_metrics(None, bytes(base)) == (None, None)
    assert DesktopManager._screen_diff_metrics(bytes(base), b"short") == (None, None)
    assert DesktopManager._screen_diff_fraction(None, bytes(base)) is None

    # 2. Identical frame and ±2 quantization noise -> 0.0
    assert DesktopManager._screen_diff_metrics(bytes(base), bytes(base)) == (False, 0.0)
    noisy = bytearray(242 if (i % 2 == 0) else 238 for i in range(w * h))
    assert DesktopManager._screen_diff_metrics(bytes(base), bytes(noisy)) == (False, 0.0)

    # 3. Tiny localized GIMP canvas stroke (5 thumb pixels < 12-px threshold):
    #    screen_changed stays backward-compatible False, while screen_diff_fraction > 0
    tiny_stroke = bytearray(base)
    for px in range(20, 25):
        tiny_stroke[18 * w + px] = 200
    tiny_changed, tiny_frac = DesktopManager._screen_diff_metrics(bytes(base), bytes(tiny_stroke))
    assert tiny_changed is False
    assert tiny_frac == pytest.approx(round(5 / (w * h), 6))
    assert 0.0 < tiny_frac < 0.01

    # 4. Larger localized patch (5x5 = 25 px) and big half-screen / full-screen changes scale monotonically
    patch = bytearray(base)
    for py in range(10, 15):
        for px in range(20, 25):
            patch[py * w + px] = 180
    patch_changed, patch_frac = DesktopManager._screen_diff_metrics(bytes(base), bytes(patch))
    assert patch_changed is True
    assert patch_frac == pytest.approx(round(25 / (w * h), 6))
    assert patch_frac > tiny_frac

    half = bytearray(base)
    for idx in range((w * h) // 2):
        half[idx] = 40
    half_changed, half_frac = DesktopManager._screen_diff_metrics(bytes(base), bytes(half))
    assert half_changed is True
    assert half_frac == pytest.approx(0.5)
    assert half_frac > patch_frac

    full_changed, full_frac = DesktopManager._screen_diff_metrics(bytes(base), bytes([30] * (w * h)))
    assert full_changed is True
    assert full_frac == 1.0

    # 5. End-to-end through DesktopManager and DesktopSkill.execute()
    canvas_holder = [Image.new("RGB", (1920, 1080), (245, 245, 245))]

    class _CanvasGrabber:
        def __init__(self, *_a, **_kw):
            self.frame_seq = 1

        def start(self):
            pass

        def stop(self):
            pass

        def get_latest_image(self, timeout=3.0):
            return canvas_holder[0].copy()

        def get_fresh_image(self, after_seq=0, timeout=0.45):
            return canvas_holder[0].copy()

    backend = _FakePortalBackend()
    mgr = DesktopManager(
        portal_backend_factory=lambda **kw: backend,
        grabber_factory=_CanvasGrabber,
        grounder=_FakeGrounder(),
        shortcut_watcher_factory=_FakeShortcutWatcher,
        sleep_fn=lambda _s: None,
        cache_dir=str(tmp_path),
    )
    skill = DesktopSkill(orchestrator=None)
    skill.manager = mgr

    try:
        # Look does not include screen_diff_fraction or [diff=...]
        look_res = skill.execute("look", overlay="clean")
        assert "screen_diff_fraction" not in look_res
        assert "[diff=" not in look_res["result"]

        # Unchanged frame -> screen_changed=False, screen_diff_fraction=0.0, concise [diff=0.0000]
        same_res = skill.execute("click", x=500, y=500, screenshot=True)
        assert same_res["screen_changed"] is False
        assert same_res["screen_diff_fraction"] == 0.0
        assert "[diff=0.0000]" in same_res["result"]
        assert SCREEN_UNCHANGED_NOTE in same_res["result"]

        # Tiny localized brush stroke on 1920x1080 canvas -> small positive screen_diff_fraction
        orig_btn = backend.notify_pointer_button

        def _paint_tiny_stroke(code, pressed):
            orig_btn(code, pressed)
            if not pressed:
                img = canvas_holder[0].copy()
                draw = ImageDraw.Draw(img)
                draw.rectangle([900, 500, 960, 540], fill=(20, 20, 20))
                canvas_holder[0] = img

        backend.notify_pointer_button = _paint_tiny_stroke
        stroke_res = skill.execute("click", x=500, y=500, screenshot=True)
        stroke_frac = stroke_res["screen_diff_fraction"]
        assert isinstance(stroke_frac, float)
        assert 0.0 < stroke_frac < 0.05
        assert f"[diff={stroke_frac:.4f}]" in stroke_res["result"]

        # Big full-screen repaint via Desktop_act -> screen_changed=True & much larger diff
        orig_key = backend.notify_keyboard_keysym

        def _repaint_all(ks, pressed):
            orig_key(ks, pressed)
            if not pressed:
                canvas_holder[0] = Image.new("RGB", (1920, 1080), (30, 40, 50))

        backend.notify_keyboard_keysym = _repaint_all
        big_res = skill.execute("act", actions=[{"action": "key", "combo": "Return"}], screenshot=True)
        assert big_res["screen_changed"] is True
        assert big_res["screen_diff_fraction"] == 1.0
        assert big_res["screen_diff_fraction"] > stroke_frac
        assert "[diff=1.0000]" in big_res["result"]

        # Desktop_act stop_on_error failure screenshot also exposes & formats screen_diff_fraction
        backend.notify_pointer_button = orig_btn
        fail_res = skill.execute(
            "act",
            actions=[{"action": "click", "element_id": 999}],
            stop_on_error=True,
            screenshot=True,
        )
        assert "error" in fail_res
        assert fail_res["screen_changed"] is False
        assert fail_res["screen_diff_fraction"] == 0.0
        assert "[diff=0.0000]" in fail_res["result"]

        # Non-screenshot action does not fabricate diff tag
        no_shot = skill.execute("click", x=100, y=100, screenshot=False)
        assert "screen_diff_fraction" not in no_shot
    finally:
        mgr.shutdown()
