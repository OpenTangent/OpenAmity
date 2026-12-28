"""Normalized coordinate transforms, spline interpolation, and SVG path sampling.

Pure-Python geometry module operating in normalized 0..1000 screen coordinates
and converting to/from stream logical pixel coordinates.
"""

from __future__ import annotations

import math
import re
from typing import Sequence

NORM_MIN: float = 0.0
NORM_MAX: float = 1000.0
DEFAULT_SAMPLE_HZ: float = 60.0
COORD_SPACES = frozenset({"normalized", "pixels"})

MAX_SAMPLE_COUNT: int = 2000
MAX_WAYPOINTS: int = 1024
MAX_SVG_PATH_LENGTH: int = 16_384
MAX_SVG_COMMANDS: int = 1024
MAX_SVG_SUBPATHS: int = 64
MAX_TOTAL_SVG_SAMPLES: int = 2000

Point = tuple[float, float]

_SVG_CMD_CHARS = frozenset("MmLlHhVvQqTtCcSsAaZz")
_SVG_NUM_RE = re.compile(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?")


def _validate_finite(val: float, name: str) -> float:
    f = float(val)
    if not math.isfinite(f):
        raise ValueError(f"{name} must be finite, got {val!r}")
    return f


def clamp_norm(x: float, y: float) -> Point:
    """Validate finite coordinates and clamp them to [0.0, 1000.0]."""
    fx = _validate_finite(x, "x")
    fy = _validate_finite(y, "y")
    return (
        min(NORM_MAX, max(NORM_MIN, fx)),
        min(NORM_MAX, max(NORM_MIN, fy)),
    )


def _clamp_bounds(x: float, y: float, max_x: float, max_y: float) -> Point:
    """Validate finite coordinates and clamp them to ``[0.0, max_x] x [0.0, max_y]``."""
    fx = _validate_finite(x, "x")
    fy = _validate_finite(y, "y")
    return (
        min(max_x, max(0.0, fx)),
        min(max_y, max(0.0, fy)),
    )


def _resolve_coord_space(
    coord_space: str,
    logical_size: tuple[float, float] | None,
) -> tuple[str, tuple[float, float] | None]:
    """Validate ``coord_space`` and ``logical_size`` for path sampling."""
    if not isinstance(coord_space, str):
        raise ValueError(
            f"Unsupported coord_space {coord_space!r}; expected 'normalized' or 'pixels'"
        )
    space = coord_space.strip().lower()
    if space not in COORD_SPACES:
        raise ValueError(
            f"Unsupported coord_space {coord_space!r}; expected 'normalized' or 'pixels'"
        )
    if space == "pixels":
        if logical_size is None or len(logical_size) != 2:
            raise ValueError(
                "coord_space='pixels' requires a valid logical_size=(w, h) with w > 0, h > 0"
            )
        lw = _validate_finite(logical_size[0], "logical_w")
        lh = _validate_finite(logical_size[1], "logical_h")
        if lw <= 0 or lh <= 0:
            raise ValueError(
                f"coord_space='pixels' requires logical dimensions > 0, got ({lw}, {lh})"
            )
        return (space, (lw, lh))
    return (space, None)


def norm_to_logical(
    nx: float,
    ny: float,
    logical_w: float,
    logical_h: float,
    *,
    clamp: bool = True,
) -> Point:
    """Convert normalized [0..1000] coordinates to stream logical coordinates."""
    lw = _validate_finite(logical_w, "logical_w")
    lh = _validate_finite(logical_h, "logical_h")
    if lw <= 0 or lh <= 0:
        raise ValueError(f"logical dimensions must be > 0, got ({lw}, {lh})")
    if clamp:
        cx, cy = clamp_norm(nx, ny)
    else:
        cx = _validate_finite(nx, "nx")
        cy = _validate_finite(ny, "ny")
    return ((cx / NORM_MAX) * lw, (cy / NORM_MAX) * lh)


def logical_to_norm(
    lx: float,
    ly: float,
    logical_w: float,
    logical_h: float,
    *,
    clamp: bool = True,
) -> Point:
    """Convert stream logical coordinates to normalized [0..1000] coordinates."""
    lw = _validate_finite(logical_w, "logical_w")
    lh = _validate_finite(logical_h, "logical_h")
    if lw <= 0 or lh <= 0:
        raise ValueError(f"logical dimensions must be > 0, got ({lw}, {lh})")
    fx = _validate_finite(lx, "lx")
    fy = _validate_finite(ly, "ly")
    nx = (fx / lw) * NORM_MAX
    ny = (fy / lh) * NORM_MAX
    return clamp_norm(nx, ny) if clamp else (nx, ny)


def _dist(a: Point, b: Point) -> float:
    return math.hypot(b[0] - a[0], b[1] - a[1])


def _polyline_length(points: Sequence[Point]) -> float:
    if len(points) < 2:
        return 0.0
    return sum(_dist(points[i], points[i + 1]) for i in range(len(points) - 1))


def _sample_count(duration_ms: int, hz: float, *, min_samples: int = 2) -> int:
    min_s = max(1, min(int(min_samples), MAX_SAMPLE_COUNT))
    if duration_ms <= 0:
        return min_s
    rate = _validate_finite(hz, "hz")
    if rate <= 0:
        raise ValueError(f"hz must be > 0, got {hz}")
    # Guard against huge integer duration_ms causing float overflow or OOM.
    max_dur_ms = (MAX_SAMPLE_COUNT / rate) * 1000.0
    if duration_ms >= max_dur_ms:
        return MAX_SAMPLE_COUNT
    raw = int(round((duration_ms / 1000.0) * rate)) + 1
    return min(MAX_SAMPLE_COUNT, max(min_s, raw))


def resample_polyline(points: Sequence[Point], num_samples: int) -> list[Point]:
    """Resample a polyline to ``num_samples`` uniformly spaced by Euclidean arc length."""
    if not points:
        return []
    if num_samples <= 1 or len(points) == 1:
        return [(float(points[0][0]), float(points[0][1]))]

    pts = [(float(p[0]), float(p[1])) for p in points]
    cum_len: list[float] = [0.0]
    for i in range(len(pts) - 1):
        cum_len.append(cum_len[-1] + _dist(pts[i], pts[i + 1]))

    total_len = cum_len[-1]
    if total_len <= 1e-9:
        return [pts[0]] * (num_samples - 1) + [pts[-1]]

    out: list[Point] = [pts[0]]
    seg_idx = 0
    last_seg = len(pts) - 2
    for k in range(1, num_samples - 1):
        target = (k / (num_samples - 1)) * total_len
        while seg_idx < last_seg and cum_len[seg_idx + 1] < target:
            seg_idx += 1
        seg_start = cum_len[seg_idx]
        seg_end = cum_len[seg_idx + 1]
        seg_len = seg_end - seg_start
        if seg_len <= 1e-12:
            out.append(pts[seg_idx])
        else:
            t = (target - seg_start) / seg_len
            p0, p1 = pts[seg_idx], pts[seg_idx + 1]
            out.append((p0[0] + t * (p1[0] - p0[0]), p0[1] + t * (p1[1] - p0[1])))
    out.append(pts[-1])
    return out


def sample_move(
    start: Point,
    end: Point,
    duration_ms: int = 150,
    hz: float = DEFAULT_SAMPLE_HZ,
) -> list[Point]:
    """Sample a smoothstep-eased pointer hover path from ``start`` to ``end``."""
    p0 = clamp_norm(start[0], start[1])
    p1 = clamp_norm(end[0], end[1])
    if duration_ms <= 0:
        return [p1]
    n = _sample_count(duration_ms, hz, min_samples=2)
    out: list[Point] = []
    for i in range(n):
        t = i / (n - 1)
        ease = t * t * (3.0 - 2.0 * t)
        out.append((
            p0[0] + ease * (p1[0] - p0[0]),
            p0[1] + ease * (p1[1] - p0[1]),
        ))
    return out


def sample_linear_drag(
    start: Point,
    end: Point,
    duration_ms: int = 350,
    hz: float = DEFAULT_SAMPLE_HZ,
) -> list[Point]:
    """Sample a uniform-speed straight-line drag from ``start`` to ``end``."""
    p0 = clamp_norm(start[0], start[1])
    p1 = clamp_norm(end[0], end[1])
    n = _sample_count(duration_ms, hz, min_samples=2)
    return resample_polyline([p0, p1], n)


# ---------------------------------------------------------------------------
# Centripetal Catmull-Rom Spline
# ---------------------------------------------------------------------------

def _catmull_rom_segment(
    p0: Point,
    p1: Point,
    p2: Point,
    p3: Point,
    steps: int = 24,
) -> list[Point]:
    """Evaluate a centripetal Catmull-Rom segment (alpha=0.5) from p1 to p2."""
    alpha = 0.5

    def _tj(ti: float, a: Point, b: Point) -> float:
        d = max(_dist(a, b), 1e-6)
        return ti + (d ** alpha)

    t0 = 0.0
    t1 = _tj(t0, p0, p1)
    t2 = _tj(t1, p1, p2)
    t3 = _tj(t2, p2, p3)

    pts: list[Point] = []
    for i in range(steps):
        t = t1 + (i / steps) * (t2 - t1)

        def _lerp_pt(a: Point, b: Point, ta: float, tb: float) -> Point:
            denom = tb - ta
            if abs(denom) < 1e-12:
                return a
            w1 = (tb - t) / denom
            w2 = (t - ta) / denom
            return (w1 * a[0] + w2 * b[0], w1 * a[1] + w2 * b[1])

        a1 = _lerp_pt(p0, p1, t0, t1)
        a2 = _lerp_pt(p1, p2, t1, t2)
        a3 = _lerp_pt(p2, p3, t2, t3)
        b1 = _lerp_pt(a1, a2, t0, t2)
        b2 = _lerp_pt(a2, a3, t1, t3)
        pts.append(_lerp_pt(b1, b2, t1, t2))
    return pts


def _dedup_consecutive(points: Sequence[Point], eps: float = 1e-6) -> list[Point]:
    out: list[Point] = [points[0]]
    for pt in points[1:]:
        if _dist(out[-1], pt) > eps:
            out.append(pt)
    return out


def sample_waypoints(
    points: Sequence[Point],
    *,
    smooth: bool = False,
    duration_ms: int = 600,
    hz: float = DEFAULT_SAMPLE_HZ,
    coord_space: str = "normalized",
    logical_size: tuple[float, float] | None = None,
) -> list[Point]:
    """Sample a waypoint polyline or centripetal Catmull-Rom spline at ``hz``."""
    space, lsize = _resolve_coord_space(coord_space, logical_size)
    if len(points) < 2:
        raise ValueError("points must contain at least 2 waypoints")
    if len(points) > MAX_WAYPOINTS:
        raise ValueError(f"points exceeds maximum of {MAX_WAYPOINTS} waypoints")

    if space == "pixels":
        assert lsize is not None
        max_x, max_y = lsize
        clamp_fn = lambda x, y: _clamp_bounds(x, y, max_x, max_y)
    else:
        clamp_fn = clamp_norm

    clamped = [clamp_fn(p[0], p[1]) for p in points]
    n = _sample_count(duration_ms, hz, min_samples=2)

    if not smooth or len(clamped) == 2:
        sampled = resample_polyline(clamped, n)
    else:
        deduped = _dedup_consecutive(clamped)
        if len(deduped) < 2:
            sampled = [clamped[0]] * n
        elif len(deduped) == 2:
            sampled = resample_polyline(deduped, n)
        else:
            # Reflect phantom endpoints so the curve enters/leaves smoothly.
            start_phantom = (
                2.0 * deduped[0][0] - deduped[1][0],
                2.0 * deduped[0][1] - deduped[1][1],
            )
            end_phantom = (
                2.0 * deduped[-1][0] - deduped[-2][0],
                2.0 * deduped[-1][1] - deduped[-2][1],
            )
            ext = [start_phantom, *deduped, end_phantom]

            dense: list[Point] = []
            for i in range(len(deduped) - 1):
                dense.extend(
                    _catmull_rom_segment(ext[i], ext[i + 1], ext[i + 2], ext[i + 3], steps=24)
                )
            dense.append(deduped[-1])

            dense_clamped = [clamp_fn(p[0], p[1]) for p in dense]
            sampled = resample_polyline(dense_clamped, n)

    if space == "pixels":
        assert lsize is not None
        lw, lh = lsize
        return [logical_to_norm(p[0], p[1], lw, lh) for p in sampled]
    return sampled


# ---------------------------------------------------------------------------
# Pure-Python SVG 'd' Path Parser & Curve Flattening
# ---------------------------------------------------------------------------

def _flatten_quad_bezier(
    p0: Point, p1: Point, p2: Point, flatness: float
) -> list[Point]:
    chord = _dist(p0, p2)
    ctrl_len = _dist(p0, p1) + _dist(p1, p2)
    if ctrl_len - chord <= flatness * 0.25 or chord < 1e-6:
        return [p2]
    steps = max(4, min(64, int(math.ceil(ctrl_len / max(flatness, 0.25)))))
    pts: list[Point] = []
    for i in range(1, steps + 1):
        t = i / steps
        mt = 1.0 - t
        x = mt * mt * p0[0] + 2.0 * mt * t * p1[0] + t * t * p2[0]
        y = mt * mt * p0[1] + 2.0 * mt * t * p1[1] + t * t * p2[1]
        pts.append((x, y))
    return pts


def _flatten_cubic_bezier(
    p0: Point, p1: Point, p2: Point, p3: Point, flatness: float
) -> list[Point]:
    chord = _dist(p0, p3)
    ctrl_len = _dist(p0, p1) + _dist(p1, p2) + _dist(p2, p3)
    if ctrl_len - chord <= flatness * 0.25 or chord < 1e-6:
        return [p3]
    steps = max(6, min(96, int(math.ceil(ctrl_len / max(flatness, 0.25)))))
    pts: list[Point] = []
    for i in range(1, steps + 1):
        t = i / steps
        mt = 1.0 - t
        mt2 = mt * mt
        t2 = t * t
        x = mt2 * mt * p0[0] + 3.0 * mt2 * t * p1[0] + 3.0 * mt * t2 * p2[0] + t2 * t * p3[0]
        y = mt2 * mt * p0[1] + 3.0 * mt2 * t * p1[1] + 3.0 * mt * t2 * p2[1] + t2 * t * p3[1]
        pts.append((x, y))
    return pts


def _flatten_svg_arc(
    p0: Point,
    rx: float,
    ry: float,
    x_axis_rotation_deg: float,
    large_arc_flag: int,
    sweep_flag: int,
    p1: Point,
    flatness: float,
) -> list[Point]:
    """Convert SVG elliptical arc (F.6.5/F.6.6) into a polyline."""
    x1, y1 = p0
    x2, y2 = p1
    if math.hypot(x2 - x1, y2 - y1) < 1e-9:
        return []
    rx = abs(rx)
    ry = abs(ry)
    if rx < 1e-9 or ry < 1e-9:
        return [p1]

    phi = math.radians(x_axis_rotation_deg % 360.0)
    cos_phi = math.cos(phi)
    sin_phi = math.sin(phi)

    dx2 = (x1 - x2) * 0.5
    dy2 = (y1 - y2) * 0.5
    x1p = cos_phi * dx2 + sin_phi * dy2
    y1p = -sin_phi * dx2 + cos_phi * dy2

    # Scale radii up if too small to reach between endpoints.
    rx_sq = rx * rx
    ry_sq = ry * ry
    x1p_sq = x1p * x1p
    y1p_sq = y1p * y1p
    lam = x1p_sq / rx_sq + y1p_sq / ry_sq
    if lam > 1.0:
        scale = math.sqrt(lam)
        rx *= scale
        ry *= scale
        rx_sq = rx * rx
        ry_sq = ry * ry

    num = max(0.0, rx_sq * ry_sq - rx_sq * y1p_sq - ry_sq * x1p_sq)
    den = rx_sq * y1p_sq + ry_sq * x1p_sq
    factor = math.sqrt(num / den) if den > 1e-12 else 0.0
    if bool(large_arc_flag) == bool(sweep_flag):
        factor = -factor

    cxp = factor * (rx * y1p) / ry
    cyp = factor * -(ry * x1p) / rx

    cx = cos_phi * cxp - sin_phi * cyp + (x1 + x2) * 0.5
    cy = sin_phi * cxp + cos_phi * cyp + (y1 + y2) * 0.5

    def _vec_angle(ux: float, uy: float, vx: float, vy: float) -> float:
        dot = ux * vx + uy * vy
        mag = math.hypot(ux, uy) * math.hypot(vx, vy)
        if mag < 1e-12:
            return 0.0
        cos_a = max(-1.0, min(1.0, dot / mag))
        ang = math.acos(cos_a)
        if ux * vy - uy * vx < 0.0:
            ang = -ang
        return ang

    ux = (x1p - cxp) / rx
    uy = (y1p - cyp) / ry
    vx = (-x1p - cxp) / rx
    vy = (-y1p - cyp) / ry

    theta1 = _vec_angle(1.0, 0.0, ux, uy)
    dtheta = _vec_angle(ux, uy, vx, vy)

    if not sweep_flag and dtheta > 0.0:
        dtheta -= 2.0 * math.pi
    elif sweep_flag and dtheta < 0.0:
        dtheta += 2.0 * math.pi

    arc_len_est = abs(dtheta) * max(rx, ry)
    steps = max(4, min(128, int(math.ceil(arc_len_est / max(flatness, 0.25)))))
    pts: list[Point] = []
    for i in range(1, steps + 1):
        theta = theta1 + (i / steps) * dtheta
        cos_t = math.cos(theta)
        sin_t = math.sin(theta)
        x = cx + cos_phi * (rx * cos_t) - sin_phi * (ry * sin_t)
        y = cy + sin_phi * (rx * cos_t) + cos_phi * (ry * sin_t)
        pts.append((x, y))
    return pts


class _SvgPathScanner:
    """Character scanner for SVG 'd' path data, including compact arc flags."""

    def __init__(self, d: str) -> None:
        self.d = d
        self.n = len(d)
        self.pos = 0

    def skip_ws_commas(self) -> None:
        while self.pos < self.n and (self.d[self.pos].isspace() or self.d[self.pos] == ","):
            self.pos += 1

    def peek_is_command(self) -> bool:
        self.skip_ws_commas()
        return self.pos < self.n and self.d[self.pos] in _SVG_CMD_CHARS

    def has_more(self) -> bool:
        self.skip_ws_commas()
        return self.pos < self.n

    def read_command(self) -> str:
        self.skip_ws_commas()
        if self.pos >= self.n:
            raise ValueError("Unexpected end of SVG path")
        ch = self.d[self.pos]
        if ch not in _SVG_CMD_CHARS:
            raise ValueError(f"Expected SVG path command at index {self.pos}, got {ch!r}")
        self.pos += 1
        return ch

    def read_number(self) -> float:
        self.skip_ws_commas()
        m = _SVG_NUM_RE.match(self.d, self.pos)
        if m is None:
            raise ValueError(f"Expected number in SVG path at index {self.pos}")
        self.pos = m.end()
        val = float(m.group(0))
        if not math.isfinite(val):
            raise ValueError(f"Non-finite number in SVG path: {m.group(0)!r}")
        return val

    def read_flag(self) -> int:
        self.skip_ws_commas()
        if self.pos >= self.n or self.d[self.pos] not in ("0", "1"):
            raise ValueError(f"Expected SVG arc flag ('0' or '1') at index {self.pos}")
        flag = int(self.d[self.pos])
        self.pos += 1
        return flag


def parse_svg_path_to_polylines(
    svg_path: str,
    *,
    flatness: float = 0.5,
) -> list[list[Point]]:
    """Parse an SVG ``d`` path string into one polyline per subpath.

    Supports ``M/m, L/l, H/h, V/v, Q/q, T/t, C/c, S/s, A/a, Z/z``.
    """
    if not isinstance(svg_path, str) or not svg_path.strip():
        raise ValueError("svg_path must be a non-empty string")
    if len(svg_path) > MAX_SVG_PATH_LENGTH:
        raise ValueError(
            f"svg_path length {len(svg_path)} exceeds maximum of {MAX_SVG_PATH_LENGTH} characters"
        )

    scanner = _SvgPathScanner(svg_path)
    strokes: list[list[Point]] = []
    current_stroke: list[Point] = []

    cx, cy = 0.0, 0.0
    sx, sy = 0.0, 0.0
    last_cmd = ""
    last_ctrl: Point | None = None
    cmd_count = 0
    subpath_count = 0

    def _finish_stroke() -> None:
        nonlocal current_stroke
        if current_stroke:
            strokes.append(current_stroke)
            current_stroke = []

    while scanner.has_more():
        prev_pos = scanner.pos
        cmd_count += 1
        if cmd_count > MAX_SVG_COMMANDS:
            raise ValueError(
                f"SVG path exceeds maximum of {MAX_SVG_COMMANDS} commands"
            )

        if scanner.peek_is_command():
            cmd = scanner.read_command()
        elif last_cmd:
            # Implicit repeated command; M/m repeats as L/l per SVG spec.
            cmd = "L" if last_cmd == "M" else ("l" if last_cmd == "m" else last_cmd)
        else:
            if not strokes and not current_stroke:
                raise ValueError("SVG path must begin with an M/m command")
            raise ValueError(
                f"Unexpected token in SVG path at index {scanner.pos}; expected command letter"
            )

        if not strokes and not current_stroke and cmd not in ("M", "m"):
            raise ValueError(f"SVG path must begin with M/m, got {cmd!r}")

        if cmd in ("M", "m"):
            subpath_count += 1
            if subpath_count > MAX_SVG_SUBPATHS:
                raise ValueError(
                    f"SVG path exceeds maximum of {MAX_SVG_SUBPATHS} subpaths"
                )
            _finish_stroke()
            x = scanner.read_number()
            y = scanner.read_number()
            if cmd == "m":
                x += cx
                y += cy
            cx, cy = x, y
            sx, sy = x, y
            current_stroke = [(cx, cy)]
            last_ctrl = None
            last_cmd = cmd
        elif cmd in ("Z", "z"):
            if current_stroke and _dist((cx, cy), (sx, sy)) > 1e-6:
                current_stroke.append((sx, sy))
            cx, cy = sx, sy
            last_ctrl = None
            # Per SVG spec, Z/z takes no arguments and cannot be implicitly repeated.
            last_cmd = ""
        elif cmd in ("L", "l"):
            x = scanner.read_number()
            y = scanner.read_number()
            if cmd == "l":
                x += cx
                y += cy
            cx, cy = x, y
            current_stroke.append((cx, cy))
            last_ctrl = None
            last_cmd = cmd
        elif cmd in ("H", "h"):
            x = scanner.read_number()
            if cmd == "h":
                x += cx
            cx = x
            current_stroke.append((cx, cy))
            last_ctrl = None
            last_cmd = cmd
        elif cmd in ("V", "v"):
            y = scanner.read_number()
            if cmd == "v":
                y += cy
            cy = y
            current_stroke.append((cx, cy))
            last_ctrl = None
            last_cmd = cmd
        elif cmd in ("Q", "q"):
            qx = scanner.read_number()
            qy = scanner.read_number()
            x = scanner.read_number()
            y = scanner.read_number()
            if cmd == "q":
                qx += cx
                qy += cy
                x += cx
                y += cy
            current_stroke.extend(_flatten_quad_bezier((cx, cy), (qx, qy), (x, y), flatness))
            last_ctrl = (qx, qy)
            cx, cy = x, y
            last_cmd = cmd
        elif cmd in ("T", "t"):
            if last_cmd in ("Q", "q", "T", "t") and last_ctrl is not None:
                qx = 2.0 * cx - last_ctrl[0]
                qy = 2.0 * cy - last_ctrl[1]
            else:
                qx, qy = cx, cy
            x = scanner.read_number()
            y = scanner.read_number()
            if cmd == "t":
                x += cx
                y += cy
            current_stroke.extend(_flatten_quad_bezier((cx, cy), (qx, qy), (x, y), flatness))
            last_ctrl = (qx, qy)
            cx, cy = x, y
            last_cmd = cmd
        elif cmd in ("C", "c"):
            x1 = scanner.read_number()
            y1 = scanner.read_number()
            x2 = scanner.read_number()
            y2 = scanner.read_number()
            x = scanner.read_number()
            y = scanner.read_number()
            if cmd == "c":
                x1 += cx
                y1 += cy
                x2 += cx
                y2 += cy
                x += cx
                y += cy
            current_stroke.extend(
                _flatten_cubic_bezier((cx, cy), (x1, y1), (x2, y2), (x, y), flatness)
            )
            last_ctrl = (x2, y2)
            cx, cy = x, y
            last_cmd = cmd
        elif cmd in ("S", "s"):
            if last_cmd in ("C", "c", "S", "s") and last_ctrl is not None:
                x1 = 2.0 * cx - last_ctrl[0]
                y1 = 2.0 * cy - last_ctrl[1]
            else:
                x1, y1 = cx, cy
            x2 = scanner.read_number()
            y2 = scanner.read_number()
            x = scanner.read_number()
            y = scanner.read_number()
            if cmd == "s":
                x2 += cx
                y2 += cy
                x += cx
                y += cy
            current_stroke.extend(
                _flatten_cubic_bezier((cx, cy), (x1, y1), (x2, y2), (x, y), flatness)
            )
            last_ctrl = (x2, y2)
            cx, cy = x, y
            last_cmd = cmd
        elif cmd in ("A", "a"):
            rx = scanner.read_number()
            ry = scanner.read_number()
            rot = scanner.read_number()
            large_arc = scanner.read_flag()
            sweep = scanner.read_flag()
            x = scanner.read_number()
            y = scanner.read_number()
            if cmd == "a":
                x += cx
                y += cy
            current_stroke.extend(
                _flatten_svg_arc((cx, cy), rx, ry, rot, large_arc, sweep, (x, y), flatness)
            )
            last_ctrl = None
            cx, cy = x, y
            last_cmd = cmd
        else:
            raise ValueError(f"Unsupported SVG path command: {cmd!r}")

        if scanner.pos <= prev_pos:
            raise ValueError(f"SVG parser failed to advance at index {scanner.pos}")

    _finish_stroke()
    if not strokes:
        raise ValueError("SVG path produced no strokes")
    return strokes


def sample_svg_path(
    svg_path: str,
    *,
    duration_ms: int = 600,
    hz: float = DEFAULT_SAMPLE_HZ,
    coord_space: str = "normalized",
    logical_size: tuple[float, float] | None = None,
) -> list[list[Point]]:
    """Parse an SVG ``d`` string and uniformly arc-length resample each subpath stroke."""
    space, lsize = _resolve_coord_space(coord_space, logical_size)
    raw_strokes = parse_svg_path_to_polylines(svg_path)
    if space == "pixels":
        assert lsize is not None
        lw, lh = lsize
        clamped_strokes = [[_clamp_bounds(p[0], p[1], lw, lh) for p in stroke] for stroke in raw_strokes]
    else:
        clamped_strokes = [[clamp_norm(p[0], p[1]) for p in stroke] for stroke in raw_strokes]

    total_samples = min(
        MAX_TOTAL_SVG_SAMPLES,
        _sample_count(duration_ms, hz, min_samples=2 * len(clamped_strokes)),
    )
    lengths = [_polyline_length(s) for s in clamped_strokes]
    total_len = sum(lengths)

    counts: list[int] = []
    for stroke, seg_len in zip(clamped_strokes, lengths):
        if len(stroke) == 1:
            counts.append(2)
        elif total_len <= 1e-9:
            counts.append(max(2, total_samples // len(clamped_strokes)))
        else:
            counts.append(max(2, int(round(total_samples * (seg_len / total_len)))))

    # Enforce strict global sample budget across all subpaths.
    excess = sum(counts) - MAX_TOTAL_SVG_SAMPLES
    if excess > 0:
        for idx in sorted(range(len(counts)), key=lambda i: counts[i], reverse=True):
            reducible = counts[idx] - 2
            if reducible <= 0:
                continue
            drop = min(reducible, excess)
            counts[idx] -= drop
            excess -= drop
            if excess <= 0:
                break

    sampled: list[list[Point]] = []
    for stroke, count in zip(clamped_strokes, counts):
        if len(stroke) == 1:
            resampled = [stroke[0], stroke[0]]
        else:
            resampled = resample_polyline(stroke, count)
        if space == "pixels":
            assert lsize is not None
            lw, lh = lsize
            sampled.append([logical_to_norm(p[0], p[1], lw, lh) for p in resampled])
        else:
            sampled.append(resampled)
    return sampled


def sample_drag_path(
    *,
    points: Sequence[Point] | None = None,
    svg_path: str | None = None,
    smooth: bool = False,
    duration_ms: int = 600,
    hz: float = DEFAULT_SAMPLE_HZ,
    coord_space: str = "normalized",
    logical_size: tuple[float, float] | None = None,
) -> list[list[Point]]:
    """Unified entry point returning a list of strokes for ``Desktop_drag_path``."""
    _resolve_coord_space(coord_space, logical_size)
    if (points is None) == (svg_path is None):
        raise ValueError("Provide exactly one of 'points' or 'svg_path'")
    if svg_path is not None:
        return sample_svg_path(
            svg_path,
            duration_ms=duration_ms,
            hz=hz,
            coord_space=coord_space,
            logical_size=logical_size,
        )
    assert points is not None
    return [
        sample_waypoints(
            points,
            smooth=smooth,
            duration_ms=duration_ms,
            hz=hz,
            coord_space=coord_space,
            logical_size=logical_size,
        )
    ]
