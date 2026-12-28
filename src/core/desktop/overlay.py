"""Pillow-based visual grounding overlays for Desktop_look and Desktop_zoom.

Zero Qt / PySide6 dependencies. Renders normalized 0..1000 coordinate grids,
edge ticks, cursor crosshairs, Set-of-Marks numbered bounding boxes, and
high-resolution region crops with global 0..1000 sub-grid labels.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping, Sequence

from PIL import Image, ImageDraw, ImageFont

from .path_sampler import NORM_MAX, NORM_MIN, clamp_norm

OVERLAY_MODES = frozenset({"grid", "som", "clean"})
# Keep the narrow left Ubuntu dock strip (~4.5% of screen width, well left of x=100)
# free of horizontal grid bars and label clutter.
LEFT_DOCK_CLEAR_NORM = 45.0
LOW_RES_MAX_DIM = 960


@dataclass(frozen=True)
class OverlayElement:
    """Normalized [0..1000] UI element box for Set-of-Marks rendering."""

    id: int
    x1: float
    y1: float
    x2: float
    y2: float
    label: str = ""


def _load_font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _text_size(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.ImageFont | ImageFont.FreeTypeFont,
) -> tuple[int, int]:
    bbox = draw.textbbox((0, 0), text, font=font)
    return max(1, int(bbox[2] - bbox[0])), max(1, int(bbox[3] - bbox[1]))


def _draw_pill_label(
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    text: str,
    font: ImageFont.ImageFont | ImageFont.FreeTypeFont,
    *,
    img_w: int,
    img_h: int,
    bg_color: tuple[int, int, int, int],
    fg_color: tuple[int, int, int, int] = (255, 255, 255, 255),
    border_color: tuple[int, int, int, int] | None = None,
    pad_x: int = 4,
    pad_y: int = 2,
) -> None:
    bbox = draw.textbbox((0, 0), text, font=font)
    tw = max(1, int(bbox[2] - bbox[0]))
    th = max(1, int(bbox[3] - bbox[1]))
    box_w = tw + 2 * pad_x
    box_h = th + 2 * pad_y
    bx = max(0, min(img_w - box_w, x))
    by = max(0, min(img_h - box_h, y))
    draw.rectangle(
        [bx, by, bx + box_w - 1, by + box_h - 1],
        fill=bg_color,
        outline=border_color,
        width=1 if border_color else 0,
    )
    draw.text((bx + pad_x - bbox[0], by + pad_y - bbox[1]), text, font=font, fill=fg_color)


def _resize_max_dim(image: Image.Image, max_dim: int | None) -> Image.Image:
    rgb = image if image.mode == "RGB" else image.convert("RGB")
    if max_dim is None or max_dim <= 0:
        return rgb.copy() if rgb is image else rgb
    w, h = rgb.size
    longest = max(w, h)
    if longest <= max_dim:
        return rgb.copy() if rgb is image else rgb
    scale = max_dim / float(longest)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return rgb.resize((new_w, new_h), Image.Resampling.LANCZOS)


def _norm_to_px(nx: float, ny: float, w: int, h: int) -> tuple[int, int]:
    cx, cy = clamp_norm(nx, ny)
    px = int(round((cx / NORM_MAX) * max(1, w - 1)))
    py = int(round((cy / NORM_MAX) * max(1, h - 1)))
    return px, py


def _draw_cursor_crosshair(
    draw: ImageDraw.ImageDraw,
    cursor_norm: tuple[float, float],
    w: int,
    h: int,
    *,
    bounds: tuple[float, float, float, float] = (NORM_MIN, NORM_MIN, NORM_MAX, NORM_MAX),
) -> None:
    x1, y1, x2, y2 = bounds
    cx, cy = clamp_norm(cursor_norm[0], cursor_norm[1])
    if not (x1 <= cx <= x2 and y1 <= cy <= y2):
        return
    span_x = max(1e-6, x2 - x1)
    span_y = max(1e-6, y2 - y1)
    px = int(round(((cx - x1) / span_x) * max(1, w - 1)))
    py = int(round(((cy - y1) / span_y) * max(1, h - 1)))

    arm = max(10, min(20, int(round(min(w, h) * 0.025))))
    r = max(4, arm // 3)

    # Outer dark outline for high contrast on light or dark backgrounds.
    draw.line([(px - arm, py), (px + arm, py)], fill=(0, 0, 0, 230), width=4)
    draw.line([(px, py - arm), (px, py + arm)], fill=(0, 0, 0, 230), width=4)
    draw.ellipse([px - r - 1, py - r - 1, px + r + 1, py + r + 1], outline=(0, 0, 0, 230), width=3)

    # Inner bright cyan-white crosshair.
    draw.line([(px - arm, py), (px + arm, py)], fill=(0, 255, 220, 255), width=2)
    draw.line([(px, py - arm), (px, py + arm)], fill=(0, 255, 220, 255), width=2)
    draw.ellipse([px - r, py - r, px + r, py + r], outline=(255, 60, 60, 255), width=2)


def _draw_grid_overlay(
    draw: ImageDraw.ImageDraw,
    w: int,
    h: int,
    font: ImageFont.ImageFont | ImageFont.FreeTypeFont,
) -> None:
    low_res = max(w, h) <= LOW_RES_MAX_DIM
    # Start horizontal grid lines past the narrow left Ubuntu dock strip so small
    # dock icons stay crisp and free of horizontal grid/WebP chroma clutter.
    h_start_x = _norm_to_px(LEFT_DOCK_CLEAR_NORM, 0, w, h)[0]
    shadow_width = 1 if low_res else 2
    shadow_fill = (0, 0, 0, 45) if low_res else (0, 0, 0, 75)
    line_fill = (0, 230, 255, 85) if low_res else (0, 230, 255, 110)
    pill_bg = (15, 23, 42, 185) if low_res else (15, 23, 42, 210)
    pad_x = 2 if low_res else 3

    for tick in range(100, 1000, 100):
        px, py = _norm_to_px(tick, tick, w, h)
        # Dual-tone translucent lines visible on both bright and dark themes.
        draw.line([(px, 0), (px, h - 1)], fill=shadow_fill, width=shadow_width)
        draw.line([(px, 0), (px, h - 1)], fill=line_fill, width=1)
        draw.line([(h_start_x, py), (w - 1, py)], fill=shadow_fill, width=shadow_width)
        draw.line([(h_start_x, py), (w - 1, py)], fill=line_fill, width=1)

        label = str(tick)
        tw, th = _text_size(draw, label, font)
        _draw_pill_label(
            draw,
            px - tw // 2 - pad_x,
            2,
            label,
            font,
            img_w=w,
            img_h=h,
            bg_color=pill_bg,
            fg_color=(125, 249, 255, 255),
            pad_x=pad_x,
            pad_y=1,
        )
        # Right-edge Y-axis labels keep Ubuntu's left dock icons unobstructed.
        box_w = tw + 2 * pad_x
        _draw_pill_label(
            draw,
            w - box_w - 2,
            py - th // 2 - 1,
            label,
            font,
            img_w=w,
            img_h=h,
            bg_color=pill_bg,
            fg_color=(125, 249, 255, 255),
            pad_x=pad_x,
            pad_y=1,
        )

    # Corner 0 and 1000 markers (keep left edge clear below top-left "0").
    _draw_pill_label(
        draw, 2, 2, "0", font, img_w=w, img_h=h,
        bg_color=pill_bg, fg_color=(125, 249, 255, 255), pad_x=pad_x, pad_y=1,
    )
    tw_1000, th_1000 = _text_size(draw, "1000", font)
    box_w_1000 = tw_1000 + 2 * pad_x
    box_h_1000 = th_1000 + 2
    _draw_pill_label(
        draw, w - box_w_1000 - 2, 2, "1000", font, img_w=w, img_h=h,
        bg_color=pill_bg, fg_color=(125, 249, 255, 255), pad_x=pad_x, pad_y=1,
    )
    _draw_pill_label(
        draw, w - box_w_1000 - 2, h - box_h_1000 - 2, "1000", font, img_w=w, img_h=h,
        bg_color=pill_bg, fg_color=(125, 249, 255, 255), pad_x=pad_x, pad_y=1,
    )


def _draw_edge_ticks(
    draw: ImageDraw.ImageDraw,
    w: int,
    h: int,
    font: ImageFont.ImageFont | ImageFont.FreeTypeFont,
) -> None:
    low_res = max(w, h) <= LOW_RES_MAX_DIM
    tick_len = max(5, min(10, int(round(min(w, h) * 0.012))))
    tick_width = 1 if low_res else 2
    pill_bg = (15, 23, 42, 185) if low_res else (15, 23, 42, 200)
    for tick in range(100, 1000, 100):
        px, py = _norm_to_px(tick, tick, w, h)
        draw.line([(px, 0), (px, tick_len)], fill=(0, 230, 255, 200), width=tick_width)
        # Right-edge Y-axis tick keeps Ubuntu's left dock unobstructed in SoM mode.
        draw.line([(w - 1 - tick_len, py), (w - 1, py)], fill=(0, 230, 255, 200), width=tick_width)
        if tick in (200, 400, 600, 800):
            label = str(tick)
            tw, th = _text_size(draw, label, font)
            _draw_pill_label(
                draw, px - tw // 2 - 2, tick_len + 1, label, font,
                img_w=w, img_h=h, bg_color=pill_bg,
                fg_color=(180, 245, 255, 255), pad_x=2, pad_y=1,
            )
            box_w = tw + 4
            _draw_pill_label(
                draw, w - 1 - tick_len - 1 - box_w, py - th // 2 - 1, label, font,
                img_w=w, img_h=h, bg_color=pill_bg,
                fg_color=(180, 245, 255, 255), pad_x=2, pad_y=1,
            )


def _coerce_element(el: OverlayElement | Mapping[str, Any]) -> OverlayElement:
    if isinstance(el, OverlayElement):
        return el
    if isinstance(el, Mapping):
        eid = int(el["id"])
        if "bbox" in el:
            bx1, by1, bx2, by2 = el["bbox"]
        else:
            bx1, by1, bx2, by2 = el["x1"], el["y1"], el["x2"], el["y2"]
        return OverlayElement(
            id=eid,
            x1=float(bx1),
            y1=float(by1),
            x2=float(bx2),
            y2=float(by2),
            label=str(el.get("label", "")),
        )
    raise TypeError(f"Unsupported element type: {type(el).__name__}")


_SOM_PALETTE: tuple[tuple[int, int, int], ...] = (
    (220, 38, 38),   # red
    (37, 99, 235),   # blue
    (5, 150, 105),   # emerald
    (217, 119, 6),   # amber
    (124, 58, 237),  # violet
    (219, 39, 119),  # pink
)


def _draw_som_elements(
    draw: ImageDraw.ImageDraw,
    elements: Sequence[OverlayElement | Mapping[str, Any]],
    w: int,
    h: int,
    font: ImageFont.ImageFont | ImageFont.FreeTypeFont,
) -> None:
    for raw_el in elements:
        el = _coerce_element(raw_el)
        x1, y1 = clamp_norm(min(el.x1, el.x2), min(el.y1, el.y2))
        x2, y2 = clamp_norm(max(el.x1, el.x2), max(el.y1, el.y2))
        px1, py1 = _norm_to_px(x1, y1, w, h)
        px2, py2 = _norm_to_px(x2, y2, w, h)
        if px2 <= px1:
            px2 = min(w - 1, px1 + 1)
        if py2 <= py1:
            py2 = min(h - 1, py1 + 1)

        r, g, b = _SOM_PALETTE[el.id % len(_SOM_PALETTE)]
        draw.rectangle([px1, py1, px2, py2], outline=(r, g, b, 235), width=2)

        tag = f"[{el.id}]"
        tw, th = _text_size(draw, tag, font)
        badge_h = th + 4
        # Place badge just above top-left if room; otherwise inside top-left, clamped.
        badge_y = py1 - badge_h if py1 >= badge_h else py1
        _draw_pill_label(
            draw,
            px1,
            badge_y,
            tag,
            font,
            img_w=w,
            img_h=h,
            bg_color=(r, g, b, 235),
            fg_color=(255, 255, 255, 255),
            border_color=(255, 255, 255, 200),
            pad_x=4,
            pad_y=2,
        )


def render_desktop_overlay(
    image: Image.Image,
    mode: str = "grid",
    cursor_norm: tuple[float, float] | None = None,
    elements: Sequence[OverlayElement | Mapping[str, Any]] | None = None,
    max_dim: int = 854,
) -> Image.Image:
    """Render a desktop screenshot with ``grid``, ``som``, or ``clean`` overlay."""
    if mode not in OVERLAY_MODES:
        raise ValueError(f"Unsupported overlay mode {mode!r}; expected one of {sorted(OVERLAY_MODES)}")

    base = _resize_max_dim(image, max_dim)
    if mode == "clean":
        return base

    w, h = base.size
    draw = ImageDraw.Draw(base, "RGBA")
    font_size = max(11, min(16, int(round(min(w, h) * 0.015))))
    font = _load_font(font_size)

    if mode == "grid":
        _draw_grid_overlay(draw, w, h, font)
    elif mode == "som":
        _draw_edge_ticks(draw, w, h, font)
        if elements:
            _draw_som_elements(draw, elements, w, h, font)

    if cursor_norm is not None:
        _draw_cursor_crosshair(draw, cursor_norm, w, h)

    return base


def compute_zoom_grid_ticks(
    start: float,
    end: float,
    target_divisions: int = 8,
) -> list[float]:
    """Choose clean global 0..1000 tick coordinates inside ``[start, end]``."""
    span = end - start
    if span <= 0:
        return []
    raw_step = span / max(2, target_divisions)
    nice_steps = (1.0, 2.0, 5.0, 10.0, 20.0, 25.0, 50.0, 100.0, 200.0, 250.0)
    step = next((s for s in nice_steps if s >= raw_step), 250.0)
    first_idx = int(math.ceil(start / step))
    last_idx = int(math.floor(end / step))
    ticks: list[float] = []
    for idx in range(first_idx, last_idx + 1):
        val = round(idx * step, 6)
        if start <= val <= end:
            ticks.append(val)
    return ticks


def _format_tick(val: float) -> str:
    if abs(val - round(val)) < 1e-6:
        return str(int(round(val)))
    return f"{val:.1f}"


def render_zoom_crop(
    image: Image.Image,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    cursor_norm: tuple[float, float] | None = None,
    target_size: int | None = 768,
    *,
    clean: bool = False,
) -> Image.Image:
    """Crop normalized region ``[x1..x2, y1..y2]`` with optional global 0..1000 sub-grid."""
    nx1, ny1 = clamp_norm(x1, y1)
    nx2, ny2 = clamp_norm(x2, y2)
    if nx1 >= nx2 or ny1 >= ny2:
        raise ValueError(f"Invalid zoom bounds: ({nx1}, {ny1})..({nx2}, {ny2})")
    if target_size is not None and target_size <= 0:
        raise ValueError(f"target_size must be > 0, got {target_size}")

    rgb = image if image.mode == "RGB" else image.convert("RGB")
    src_w, src_h = rgb.size
    left = max(0, min(src_w - 1, int(math.floor((nx1 / NORM_MAX) * src_w))))
    top = max(0, min(src_h - 1, int(math.floor((ny1 / NORM_MAX) * src_h))))
    right = max(left + 1, min(src_w, int(math.ceil((nx2 / NORM_MAX) * src_w))))
    bottom = max(top + 1, min(src_h, int(math.ceil((ny2 / NORM_MAX) * src_h))))

    cropped = rgb.crop((left, top, right, bottom))
    if target_size is None:
        zoomed = cropped
        out_w, out_h = zoomed.size
    else:
        cw, ch = cropped.size
        scale = target_size / float(max(cw, ch))
        out_w = max(1, int(round(cw * scale)))
        out_h = max(1, int(round(ch * scale)))
        zoomed = cropped.resize((out_w, out_h), Image.Resampling.LANCZOS)

    if clean:
        return zoomed

    draw = ImageDraw.Draw(zoomed, "RGBA")
    font_size = max(11, min(16, int(round(min(out_w, out_h) * 0.018))))
    font = _load_font(font_size)

    span_x = nx2 - nx1
    span_y = ny2 - ny1

    for tx in compute_zoom_grid_ticks(nx1, nx2):
        px = int(round(((tx - nx1) / span_x) * max(1, out_w - 1)))
        draw.line([(px, 0), (px, out_h - 1)], fill=(0, 0, 0, 80), width=2)
        draw.line([(px, 0), (px, out_h - 1)], fill=(255, 220, 0, 125), width=1)
        label = _format_tick(tx)
        tw, _ = _text_size(draw, label, font)
        _draw_pill_label(
            draw, px - tw // 2 - 3, 2, label, font,
            img_w=out_w, img_h=out_h,
            bg_color=(15, 23, 42, 210), fg_color=(255, 230, 100, 255),
            pad_x=3, pad_y=1,
        )

    for ty in compute_zoom_grid_ticks(ny1, ny2):
        py = int(round(((ty - ny1) / span_y) * max(1, out_h - 1)))
        draw.line([(0, py), (out_w - 1, py)], fill=(0, 0, 0, 80), width=2)
        draw.line([(0, py), (out_w - 1, py)], fill=(255, 220, 0, 125), width=1)
        label = _format_tick(ty)
        _, th = _text_size(draw, label, font)
        _draw_pill_label(
            draw, 2, py - th // 2 - 1, label, font,
            img_w=out_w, img_h=out_h,
            bg_color=(15, 23, 42, 210), fg_color=(255, 230, 100, 255),
            pad_x=3, pad_y=1,
        )

    if cursor_norm is not None:
        _draw_cursor_crosshair(
            draw, cursor_norm, out_w, out_h, bounds=(nx1, ny1, nx2, ny2)
        )

    return zoomed
