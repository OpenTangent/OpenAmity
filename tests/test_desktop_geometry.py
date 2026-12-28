"""Offline unit tests for Sprint 1 desktop geometry, keysyms, and Pillow overlays."""

from __future__ import annotations

import math
from PIL import Image, ImageChops
import pytest

from core.desktop import (
    BTN_EXTRA,
    BTN_LEFT,
    BTN_MIDDLE,
    BTN_RIGHT,
    BTN_SIDE,
    OverlayElement,
    ParsedKeyCombo,
    char_to_keysym,
    clamp_norm,
    compute_zoom_grid_ticks,
    logical_to_norm,
    norm_to_logical,
    normalize_modifier,
    normalize_modifiers,
    parse_key_combo,
    parse_svg_path_to_polylines,
    render_desktop_overlay,
    render_zoom_crop,
    resample_polyline,
    resolve_key,
    resolve_mouse_button,
    sample_drag_path,
    sample_linear_drag,
    sample_move,
    sample_svg_path,
    sample_waypoints,
    text_to_keysyms,
)


# ---------------------------------------------------------------------------
# keysyms.py
# ---------------------------------------------------------------------------


def test_mouse_buttons_and_aliases():
    assert BTN_LEFT == 0x110
    assert BTN_RIGHT == 0x111
    assert BTN_MIDDLE == 0x112
    assert BTN_SIDE == 0x113
    assert BTN_EXTRA == 0x114

    assert resolve_mouse_button("left") == BTN_LEFT
    assert resolve_mouse_button("RIGHT") == BTN_RIGHT
    assert resolve_mouse_button("middle") == BTN_MIDDLE
    assert resolve_mouse_button("primary") == BTN_LEFT
    assert resolve_mouse_button("back") == BTN_SIDE
    assert resolve_mouse_button("forward") == BTN_EXTRA
    assert resolve_mouse_button(BTN_RIGHT) == BTN_RIGHT

    with pytest.raises(ValueError):
        resolve_mouse_button("unknown_btn")
    with pytest.raises(ValueError):
        resolve_mouse_button(0)
    with pytest.raises(ValueError):
        resolve_mouse_button(True)


def test_modifier_normalization():
    assert normalize_modifier("Control") == "ctrl"
    assert normalize_modifier("Ctrl_L") == "ctrl"
    assert normalize_modifier("SHIFT") == "shift"
    assert normalize_modifier("Option") == "alt"
    assert normalize_modifier("Meta") == "super"
    assert normalize_modifier("Win") == "super"
    assert normalize_modifier("Command") == "super"

    assert normalize_modifiers(["Ctrl", "meta", "control", "Shift"]) == [
        "ctrl",
        "super",
        "shift",
    ]
    assert normalize_modifiers(None) == []

    with pytest.raises(ValueError):
        normalize_modifier("not_a_mod")


def test_named_keys_and_unicode():
    assert resolve_key("Return") == 0xFF0D
    assert resolve_key("Enter") == 0xFF0D
    assert resolve_key("Escape") == 0xFF1B
    assert resolve_key("Esc") == 0xFF1B
    assert resolve_key("Tab") == 0xFF09
    assert resolve_key("BackSpace") == 0xFF08
    assert resolve_key("Delete") == 0xFFFF
    assert resolve_key("Insert") == 0xFF63
    assert resolve_key("Home") == 0xFF50
    assert resolve_key("End") == 0xFF57
    assert resolve_key("Page_Up") == 0xFF55
    assert resolve_key("Page_Down") == 0xFF56
    assert resolve_key("Left") == 0xFF51
    assert resolve_key("Up") == 0xFF52
    assert resolve_key("Right") == 0xFF53
    assert resolve_key("Down") == 0xFF54
    assert resolve_key("Space") == 0x0020
    assert resolve_key(" ") == 0x0020

    for idx in range(1, 13):
        assert resolve_key(f"F{idx}") == 0xFFBE + (idx - 1)

    assert char_to_keysym("a") == ord("a")
    assert char_to_keysym("é") == (0x01000000 | ord("é"))
    assert char_to_keysym("€") == (0x01000000 | ord("€"))
    assert char_to_keysym("😀") == (0x01000000 | ord("😀"))

    with pytest.raises(ValueError):
        char_to_keysym("\x00")
    with pytest.raises(ValueError):
        char_to_keysym("ab")


def test_parse_key_combo_and_text():
    assert parse_key_combo("Ctrl+Shift+P") == ParsedKeyCombo(
        modifiers=(0xFFE3, 0xFFE1), key=ord("P")
    )
    assert parse_key_combo("Alt+F4") == ParsedKeyCombo(modifiers=(0xFFE9,), key=0xFFC1)
    assert parse_key_combo("Return") == ParsedKeyCombo(modifiers=(), key=0xFF0D)
    assert parse_key_combo("Super") == ParsedKeyCombo(modifiers=(), key=0xFFEB)
    assert parse_key_combo("Ctrl++") == ParsedKeyCombo(modifiers=(0xFFE3,), key=ord("+"))
    assert parse_key_combo("+") == ParsedKeyCombo(modifiers=(), key=ord("+"))
    assert parse_key_combo(" ") == ParsedKeyCombo(modifiers=(), key=0x0020)
    # Duplicate modifiers deduplicated
    assert parse_key_combo("Ctrl+Control+a") == ParsedKeyCombo(modifiers=(0xFFE3,), key=ord("a"))

    for bad in ("", "   ", "Ctrl+", "+a", "a+b", "Ctrl+UnknownKey"):
        with pytest.raises(ValueError):
            parse_key_combo(bad)

    syms = text_to_keysyms("Hi\r\né!")
    assert syms == [ord("H"), ord("i"), 0xFF0D, 0x01000000 | ord("é"), ord("!")]


# ---------------------------------------------------------------------------
# path_sampler.py
# ---------------------------------------------------------------------------


def test_coordinate_clamping_and_transforms():
    assert clamp_norm(-50.0, 1200.0) == (0.0, 1000.0)
    assert clamp_norm(500.0, 250.0) == (500.0, 250.0)

    with pytest.raises(ValueError):
        clamp_norm(float("nan"), 100.0)
    with pytest.raises(ValueError):
        clamp_norm(100.0, float("inf"))

    lx, ly = norm_to_logical(500.0, 250.0, 1920, 1080)
    assert lx == pytest.approx(960.0)
    assert ly == pytest.approx(270.0)

    nx, ny = logical_to_norm(960.0, 270.0, 1920, 1080)
    assert nx == pytest.approx(500.0)
    assert ny == pytest.approx(250.0)

    with pytest.raises(ValueError):
        norm_to_logical(100, 100, 0, 1080)


def test_sample_move_smoothstep_and_linear_drag():
    pts = sample_move((0, 0), (100, 0), duration_ms=150, hz=60.0)
    assert pts[0] == (0.0, 0.0)
    assert pts[-1] == (100.0, 0.0)
    assert len(pts) >= 9
    # Smoothstep accelerates slowly at the start and decelerates at the end.
    d0 = pts[1][0] - pts[0][0]
    d_mid = pts[len(pts) // 2 + 1][0] - pts[len(pts) // 2][0]
    assert d_mid > d0

    assert sample_move((10, 20), (1200, -5), duration_ms=0) == [(1000.0, 0.0)]

    drag = sample_linear_drag((100, 200), (700, 200), duration_ms=350, hz=60.0)
    assert drag[0] == (100.0, 200.0)
    assert drag[-1] == (700.0, 200.0)
    steps = [drag[i + 1][0] - drag[i][0] for i in range(len(drag) - 1)]
    assert all(s == pytest.approx(steps[0], rel=1e-5) for s in steps)


def test_sample_waypoints_polyline_and_catmull_rom():
    poly = sample_waypoints([(0, 0), (100, 0), (100, 100)], smooth=False, duration_ms=200, hz=50.0)
    assert poly[0] == (0.0, 0.0)
    assert poly[-1] == (100.0, 100.0)
    # Uniform arc-length spacing.
    seg_dists = [math.hypot(poly[i + 1][0] - poly[i][0], poly[i + 1][1] - poly[i][1]) for i in range(len(poly) - 1)]
    assert max(seg_dists) - min(seg_dists) < 1e-4

    # Smooth Catmull-Rom with duplicate point and near-boundary overshoot clamping.
    curved = sample_waypoints(
        [(10, 10), (10, 10), (500, 0), (990, 10), (990, 500)],
        smooth=True,
        duration_ms=400,
        hz=60.0,
    )
    assert len(curved) >= 20
    assert curved[0] == (10.0, 10.0)
    assert curved[-1] == (990.0, 500.0)
    for x, y in curved:
        assert 0.0 <= x <= 1000.0
        assert 0.0 <= y <= 1000.0

    with pytest.raises(ValueError):
        sample_waypoints([(100, 100)])


def test_svg_path_commands_and_multi_subpath():
    # Covers M/m, L/l, H/h, V/v, Q/q, T/t, C/c, S/s, A/a (compact flags), Z/z.
    d = (
        "M 100 100 L 200 100 h 50 v 50 l -50 50 H 100 V 150 Z "
        "M 300 300 Q 350 200 400 300 T 500 300 "
        "C 550 200 600 400 650 300 S 750 400 800 300 "
        "A 50 50 0 01900 300"
    )
    raw = parse_svg_path_to_polylines(d)
    assert len(raw) == 2
    assert raw[0][0] == (100.0, 100.0)
    assert raw[0][-1] == (100.0, 100.0)  # Closed by Z
    assert raw[1][0] == (300.0, 300.0)
    assert raw[1][-1] == pytest.approx((900.0, 300.0), abs=1e-6)

    strokes = sample_svg_path(d, duration_ms=600, hz=60.0)
    assert len(strokes) == 2
    for stroke in strokes:
        assert len(stroke) >= 2
        for x, y in stroke:
            assert 0.0 <= x <= 1000.0
            assert 0.0 <= y <= 1000.0

    # Arc-length uniformity on second stroke (curved chord lengths stay tightly clustered)
    # and exact uniformity on a straight SVG stroke.
    s1 = strokes[1]
    dists = [math.hypot(s1[i + 1][0] - s1[i][0], s1[i + 1][1] - s1[i][1]) for i in range(len(s1) - 1)]
    assert max(dists) / min(dists) < 1.15

    straight_svg = sample_svg_path("M 0 0 L 600 0", duration_ms=300, hz=60.0)[0]
    s_dists = [
        math.hypot(straight_svg[i + 1][0] - straight_svg[i][0], straight_svg[i + 1][1] - straight_svg[i][1])
        for i in range(len(straight_svg) - 1)
    ]
    assert max(s_dists) - min(s_dists) < 1e-4

    # Relative subpath m and invalid inputs.
    rel_strokes = sample_drag_path(svg_path="M 100 100 l 50 0 m 100 50 l 0 50 z", duration_ms=300)
    assert len(rel_strokes) == 2
    assert rel_strokes[1][0] == pytest.approx((250.0, 150.0))

    for bad_svg in ("", "   ", "L 100 100", "M 100", "M 100 100 X 10 10"):
        with pytest.raises(ValueError):
            sample_svg_path(bad_svg)

    with pytest.raises(ValueError):
        sample_drag_path()
    with pytest.raises(ValueError):
        sample_drag_path(points=[(0, 0), (10, 10)], svg_path="M 0 0 L 10 10")


def test_resample_polyline_edge_cases():
    assert resample_polyline([], 5) == []
    assert resample_polyline([(10, 20)], 5) == [(10.0, 20.0)]
    zero_len = resample_polyline([(50, 50), (50, 50)], 4)
    assert len(zero_len) == 4
    assert all(p == (50.0, 50.0) for p in zero_len)


# ---------------------------------------------------------------------------
# overlay.py
# ---------------------------------------------------------------------------


def _images_differ(a: Image.Image, b: Image.Image) -> bool:
    diff = ImageChops.difference(a.convert("RGB"), b.convert("RGB"))
    return diff.getbbox() is not None


def test_render_desktop_overlay_modes_and_scaling():
    src = Image.new("RGB", (2560, 1440), color=(40, 50, 60))

    clean = render_desktop_overlay(src, mode="clean", max_dim=1280)
    assert clean.size == (1280, 720)
    # Input image must not be mutated.
    assert src.size == (2560, 1440)
    assert not _images_differ(clean, src.resize((1280, 720), Image.Resampling.LANCZOS))

    # Never upscales smaller images.
    small = Image.new("RGB", (640, 480), color=(20, 20, 20))
    small_clean = render_desktop_overlay(small, mode="clean", max_dim=1280)
    assert small_clean.size == (640, 480)

    grid = render_desktop_overlay(src, mode="grid", cursor_norm=(500, 500), max_dim=1280)
    assert grid.size == (1280, 720)
    assert _images_differ(grid, clean)

    # SoM with edge/corner elements to verify anti-clipping.
    elements = [
        OverlayElement(id=1, x1=0, y1=0, x2=80, y2=40, label="TopLeft"),
        {"id": 2, "bbox": [940, 960, 1000, 1000], "label": "BottomRight"},
    ]
    som = render_desktop_overlay(
        src, mode="som", cursor_norm=(250, 750), elements=elements, max_dim=1280
    )
    assert som.size == (1280, 720)
    assert _images_differ(som, clean)

    with pytest.raises(ValueError):
        render_desktop_overlay(src, mode="invalid_mode")


def test_render_zoom_crop_and_global_ticks():
    ticks = compute_zoom_grid_ticks(210, 390)
    assert ticks
    assert all(210 <= t <= 390 for t in ticks)

    src = Image.new("RGB", (1920, 1080), color=(30, 30, 30))
    zoomed = render_zoom_crop(
        src, 200, 200, 400, 400, cursor_norm=(300, 300), target_size=1024
    )
    assert max(zoomed.size) == 1024
    # 200/1000 * 1920 = 384 px wide, 200/1000 * 1080 = 216 px tall -> ~16:9 aspect
    assert zoomed.size[0] == 1024
    assert zoomed.size[1] == 576

    # Cursor outside crop still renders cleanly without error.
    zoomed_no_cursor = render_zoom_crop(
        src, 200, 200, 400, 400, cursor_norm=(900, 900), target_size=1024
    )
    assert _images_differ(zoomed, zoomed_no_cursor)

    with pytest.raises(ValueError):
        render_zoom_crop(src, 500, 200, 500, 400)
    with pytest.raises(ValueError):
        render_zoom_crop(src, 200, 500, 400, 300)


def test_zero_copy_rgba_overlay_480p_defaults_and_non_mutation():
    """Verify Phase 1 zero-copy ImageDraw(base, 'RGBA') at 854x480 and 768px zoom."""
    src = Image.new("RGB", (1920, 1080), color=(40, 50, 60))
    src_copy = src.copy()

    # Default max_dim is 854 (480p on 16:9)
    clean_default = render_desktop_overlay(src, mode="clean")
    assert clean_default.mode == "RGB"
    assert clean_default.size == (854, 480)
    assert not _images_differ(src, src_copy)

    # Grid mode renders translucent alpha-blended lines directly onto RGB base
    grid_480 = render_desktop_overlay(src, mode="grid", cursor_norm=(500, 500))
    assert grid_480.mode == "RGB"
    assert grid_480.size == (854, 480)
    assert _images_differ(grid_480, clean_default)
    assert not _images_differ(src, src_copy)
    # Check a grid line pixel at x=50% (not on cursor center): should be blended between (40,50,60) and cyan (0,230,255)
    sample_px = grid_480.getpixel((int(round(0.2 * 854)), 120))
    assert sample_px != (40, 50, 60)
    assert sample_px != (0, 230, 255)  # Truly alpha-blended, not opaque overwrite

    # SoM mode at 480p with edge badges stays RGB and renders legible high-contrast pills
    elements = [
        OverlayElement(id=1, x1=0, y1=0, x2=90, y2=45, label="Menu"),
        OverlayElement(id=2, x1=450, y1=450, x2=560, y2=520, label="Submit"),
        OverlayElement(id=3, x1=930, y1=950, x2=1000, y2=1000, label="Close"),
    ]
    som_480 = render_desktop_overlay(src, mode="som", cursor_norm=(300, 300), elements=elements)
    assert som_480.mode == "RGB"
    assert som_480.size == (854, 480)
    assert _images_differ(som_480, clean_default)
    assert not _images_differ(src, src_copy)

    # Default zoom target_size is 768
    zoom_default = render_zoom_crop(src, 200, 200, 400, 400, cursor_norm=(300, 300))
    assert zoom_default.mode == "RGB"
    assert max(zoom_default.size) == 768
    assert not _images_differ(src, src_copy)


def test_sample_drag_path_pixel_coord_space_and_circle_aspect():
    # True circle of radius 200 logical pixels centered at (1280, 720) on 2560x1440
    circle_svg = "M 1480 720 A 200 200 0 1 0 1080 720 A 200 200 0 1 0 1480 720"
    strokes = sample_drag_path(
        svg_path=circle_svg,
        duration_ms=800,
        hz=60.0,
        coord_space="pixels",
        logical_size=(2560, 1440),
    )
    assert len(strokes) == 1
    pts = strokes[0]
    assert len(pts) >= 40

    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    dx_norm = max(xs) - min(xs)
    dy_norm = max(ys) - min(ys)
    assert dy_norm / dx_norm == pytest.approx(2560.0 / 1440.0, rel=0.02)

    # Every sampled normalized point maps back to a 200px-radius circle in logical space
    for nx, ny in pts:
        assert 0.0 <= nx <= 1000.0
        assert 0.0 <= ny <= 1000.0
        lx, ly = norm_to_logical(nx, ny, 2560, 1440)
        assert math.hypot(lx - 1280.0, ly - 720.0) == pytest.approx(200.0, abs=2.0)

    # Polyline and Catmull-Rom spline in pixel space clamp to [0..w, 0..h] before conversion
    poly_px = sample_drag_path(
        points=[(-50, 720), (1280, 720), (3000, 1600)],
        smooth=False,
        duration_ms=300,
        coord_space="pixels",
        logical_size=(2560, 1440),
    )[0]
    assert poly_px[0] == pytest.approx((0.0, 500.0))
    assert poly_px[-1] == pytest.approx((1000.0, 1000.0))

    smooth_px = sample_drag_path(
        points=[(640, 360), (1280, 720), (1920, 360), (1920, 1080)],
        smooth=True,
        duration_ms=400,
        coord_space="pixels",
        logical_size=(2560, 1440),
    )[0]
    assert smooth_px[0] == pytest.approx((250.0, 250.0))
    assert smooth_px[-1] == pytest.approx((750.0, 750.0))
    for nx, ny in smooth_px:
        assert 0.0 <= nx <= 1000.0 and 0.0 <= ny <= 1000.0

    # Backwards-compatible default ("normalized") remains identical
    norm_default = sample_drag_path(points=[(100, 200), (500, 600)], duration_ms=200)
    norm_explicit = sample_drag_path(
        points=[(100, 200), (500, 600)], duration_ms=200, coord_space="normalized"
    )
    assert norm_default == norm_explicit

    # Validation errors
    with pytest.raises(ValueError):
        sample_drag_path(points=[(0, 0), (10, 10)], coord_space="unknown")
    with pytest.raises(ValueError):
        sample_drag_path(points=[(0, 0), (10, 10)], coord_space="pixels", logical_size=None)
    with pytest.raises(ValueError):
        sample_drag_path(points=[(0, 0), (10, 10)], coord_space="pixels", logical_size=(0, 1440))
    with pytest.raises(ValueError):
        sample_drag_path(svg_path="M 0 0 L 10 10", coord_space="pixels", logical_size=(2560, -1))


def test_grid_and_som_y_axis_labels_on_right_edge_leaving_left_dock_clear():
    bg = (40, 50, 60)
    src = Image.new("RGB", (1280, 720), color=bg)

    # 1. Grid overlay: Y-axis pill labels (100..900 and bottom 1000) moved to right edge
    grid = render_desktop_overlay(src, mode="grid", cursor_norm=None, max_dim=1280)
    w, h = grid.size
    assert (w, h) == (1280, 720)

    # At y=500 (mid-screen), horizontal grid line is 1-2px thick at py, so py-4 and py+4
    # on the left edge (x=6) must remain pure background (no left pill box).
    py_500 = int(round(0.5 * (h - 1)))
    assert grid.getpixel((6, py_500 - 4)) == bg
    assert grid.getpixel((6, py_500 + 4)) == bg
    # Bottom-left corner stays clear of the old bottom-left "1000" pill
    assert grid.getpixel((6, h - 6)) == bg

    # Corresponding right-edge area has the "500" pill and bottom-right "1000" pill
    right_500_changed = any(
        grid.getpixel((x, py_500 - 4)) != bg for x in range(w - 35, w - 2)
    )
    assert right_500_changed
    bottom_right_changed = any(
        grid.getpixel((x, h - 8)) != bg for x in range(w - 40, w - 2)
    )
    assert bottom_right_changed

    # 2. SoM overlay: entire left strip below top ticks (x in 0..30, y in 30..h-1) untouched
    som = render_desktop_overlay(src, mode="som", cursor_norm=None, elements=[], max_dim=1280)
    for y in range(30, h, 3):
        for x in (0, 2, 6, 12, 20):
            assert som.getpixel((x, y)) == bg

    # Right edge in SoM mode carries ticks and 200/400/600/800 pill labels
    for tick in (200, 400, 600, 800):
        py = int(round((tick / 1000.0) * (h - 1)))
        assert som.getpixel((w - 2, py)) != bg
        pill_present = any(
            som.getpixel((x, py)) != bg for x in range(w - 50, w - 12)
        )
        assert pill_present


def test_low_res_grid_overlay_clears_left_dock_and_uses_subtle_lines():
    """Verify 480p (854x480) grid keeps Ubuntu's left dock strip clean with crisp 1px lines."""
    for bg in ((40, 50, 60), (240, 240, 240)):
        src = Image.new("RGB", (1920, 1080), color=bg)
        grid = render_desktop_overlay(src, mode="grid", cursor_norm=None, max_dim=854)
        w, h = grid.size
        assert (w, h) == (854, 480)

        # Entire left dock strip below top-left "0" corner pill (x=0..34, y=24..h-1)
        # must stay 100% pure background — zero horizontal grid lines or label noise.
        for tick in range(100, 1000, 100):
            py = int(round((tick / 1000.0) * (h - 1)))
            for x in (0, 6, 16, 28, 34):
                assert grid.getpixel((x, py)) == bg
                assert grid.getpixel((x, py - 1)) == bg
                assert grid.getpixel((x, py + 1)) == bg
        for y in range(24, h, 4):
            for x in (2, 12, 24, 34):
                assert grid.getpixel((x, y)) == bg

        # Horizontal grid lines render cleanly past the dock strip as crisp 1px blended lines
        py_500 = int(round(0.5 * (h - 1)))
        assert grid.getpixel((200, py_500)) != bg
        assert grid.getpixel((200, py_500)) != (0, 230, 255)
        assert grid.getpixel((200, py_500 - 1)) == bg
        assert grid.getpixel((200, py_500 + 1)) == bg

        # Vertical grid lines at 480p are also crisp 1px blended lines
        px_200 = int(round(0.2 * (w - 1)))
        assert grid.getpixel((px_200, 120)) != bg
        assert grid.getpixel((px_200, 120)) != (0, 230, 255)
        assert grid.getpixel((px_200 - 1, 120)) == bg
        assert grid.getpixel((px_200 + 1, 120)) == bg

        # Right-edge Y-axis labels remain intact
        assert any(grid.getpixel((x, py_500)) != bg for x in range(w - 30, w - 2))

    # High-res (1280x720) grid also clears the left dock strip while preserving main grid lines
    bg = (40, 50, 60)
    grid_hd = render_desktop_overlay(Image.new("RGB", (1920, 1080), color=bg), mode="grid", max_dim=1280)
    w_hd, h_hd = grid_hd.size
    assert (w_hd, h_hd) == (1280, 720)
    py_hd = int(round(0.5 * (h_hd - 1)))
    for x in (0, 10, 30, 50):
        assert grid_hd.getpixel((x, py_hd)) == bg
    assert grid_hd.getpixel((200, py_hd)) != bg

    # Low-res SoM mode also keeps left dock strip completely clear
    som_480 = render_desktop_overlay(
        Image.new("RGB", (1920, 1080), color=bg), mode="som", cursor_norm=None, elements=[], max_dim=854
    )
    for y in range(24, 480, 4):
        for x in (0, 6, 16, 28, 34):
            assert som_480.getpixel((x, y)) == bg
