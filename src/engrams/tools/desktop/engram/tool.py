"""DesktopSkill Engram tool providing Linux desktop GUI perception and control."""

from __future__ import annotations

import logging
from typing import Any, Dict, List

from core.cerebrum import Tool
from core.desktop.manager import DesktopManager

logger = logging.getLogger("tool.Desktop")


class DesktopSkill(Tool):
    """Unified Linux desktop GUI-use tool (Wayland/X11 portal + PipeWire + AT-SPI2 SoM)."""

    name = "Desktop"
    icon = "🖥️"
    color = "#10B981"
    async_commands = []
    sleep_exempt = False
    required_capabilities = ("gui", "filesystem_agent")
    description = (
        "Observe and control the Linux desktop using normalized 0-1000 coordinates, "
        "Set-of-Marks element grounding, high-res region zoom, smooth mouse motion, "
        "straight/SVG vector drags, scrolling, and keyboard input."
    )
    commands = [
        "start",
        "stop",
        "look",
        "act",
        "zoom",
        "click",
        "move",
        "drag",
        "drag_path",
        "scroll",
        "type",
        "key",
        "windows",
    ]

    def __init__(self, orchestrator=None):
        super().__init__(orchestrator)
        self.manager = DesktopManager(orchestrator=self.orchestrator)

    def on_agent_pause(self):
        if getattr(self, "manager", None) is not None:
            try:
                self.shutdown()
            except Exception as exc:
                logger.debug("DesktopSkill.on_agent_pause warning: %s", exc)

    def shutdown(self):
        """Release held inputs, stop PipeWire capture, and close portal session."""
        if getattr(self, "manager", None) is not None:
            try:
                self.manager.shutdown()
            except Exception as exc:
                logger.error("Error shutting down DesktopManager: %s", exc, exc_info=True)

    def get_manual_entry(self) -> str:
        return (
            f"- **{self.name}**: {self.description}\n"
            f"  Commands: {', '.join(self.commands)}"
        )

    def get_tool_declarations(self) -> List[Dict[str, Any]]:
        return [
            {
                "name": "Desktop_start",
                "description": "Start or restore desktop control session (read manual 'desktop' before multi-step flows).",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "target": {
                            "type": "STRING",
                            "description": "'monitor' (default), 'window', or 'virtual'.",
                        },
                        "restore_session": {
                            "type": "BOOLEAN",
                            "description": "Reuse saved restore_token (default True).",
                        },
                    },
                },
            },
            {
                "name": "Desktop_stop",
                "description": "Release held inputs, stop capture, and close desktop control session.",
                "parameters": {"type": "OBJECT", "properties": {}},
            },
            {
                "name": "Desktop_look",
                "description": "Capture current desktop frame with optional SoM/grid overlay, element list, or persistent full-res save_path for sharing.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "overlay": {
                            "type": "STRING",
                            "description": "'auto' (default), 'som', 'grid', or 'clean'.",
                        },
                        "resolution": {
                            "type": "STRING",
                            "description": "'low' (default, 480p), 'high' (720p), or 'full' (1080p).",
                        },
                        "save_path": {
                            "type": "STRING",
                            "description": "Optional persistent path under ~/Pictures/<YourName>/ for a full-res clean screenshot (disabled in view-only mode).",
                        },
                    },
                },
            },
            {
                "name": "Desktop_act",
                "description": (
                    "Execute a clustered sequence of desktop actions (click, type, key, scroll, move, drag, wait) "
                    "in one turn, capturing one final screenshot. "
                    "For SVG/spline drawing, crops, or session control, discover Desktop_drag_path, Desktop_zoom, Desktop_windows, Desktop_stop."
                ),
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "actions": {
                            "type": "ARRAY",
                            "description": "Ordered list of action objects executed sequentially (max 25).",
                            "items": {
                                "type": "OBJECT",
                                "properties": {
                                    "action": {
                                        "type": "STRING",
                                        "enum": ["click", "type", "key", "scroll", "move", "drag", "wait"],
                                        "description": "Step action type.",
                                    },
                                    "x": {"type": "NUMBER", "description": "Normalized X (0-1000) for click/move/scroll."},
                                    "y": {"type": "NUMBER", "description": "Normalized Y (0-1000) for click/move/scroll."},
                                    "element_id": {"type": "INTEGER", "description": "SoM element ID from Desktop_look (for click)."},
                                    "button": {"type": "STRING", "description": "'left' (default), 'middle', or 'right'."},
                                    "clicks": {"type": "INTEGER", "description": "Click count 1..3 (default 1)."},
                                    "modifiers": {"type": "ARRAY", "items": {"type": "STRING"}},
                                    "text": {"type": "STRING", "description": "Text for 'type'."},
                                    "paste": {"type": "BOOLEAN", "description": "Clipboard paste for 'type'."},
                                    "submit": {"type": "BOOLEAN", "description": "Press Return after 'type'."},
                                    "combo": {"type": "STRING", "description": "Key/chord for 'key' (e.g. 'Ctrl+l', 'Return')."},
                                    "hold_ms": {"type": "INTEGER", "description": "Optional key hold duration ms."},
                                    "direction": {"type": "STRING", "enum": ["down", "up", "left", "right"], "description": "Semantic scroll direction (overrides dx/dy sign)."},
                                    "steps": {"type": "NUMBER", "description": "Scroll step count for 'direction' (default 3)."},
                                    "dx": {"type": "NUMBER", "description": "Horizontal scroll steps (+right, -left)."},
                                    "dy": {"type": "NUMBER", "description": "Vertical scroll steps (+down, -up; default 3)."},
                                    "start_x": {"type": "NUMBER"},
                                    "start_y": {"type": "NUMBER"},
                                    "end_x": {"type": "NUMBER"},
                                    "end_y": {"type": "NUMBER"},
                                    "duration_ms": {"type": "INTEGER", "description": "Optional motion/drag duration ms."},
                                    "ms": {"type": "INTEGER", "description": "Wait duration ms for 'wait' (0..5000)."},
                                },
                                "required": ["action"],
                            },
                        },
                        "screenshot": {"type": "BOOLEAN", "description": "Capture one settled frame after sequence (default True)."},
                        "overlay": {"type": "STRING", "description": "'auto' (default), 'som', 'grid', or 'clean'."},
                        "resolution": {"type": "STRING", "description": "'low' (default, 480p), 'high' (720p), or 'full' (1080p)."},
                        "fast": {"type": "BOOLEAN", "description": "Skip pointer glides between steps (default True)."},
                        "settle_ms": {"type": "INTEGER", "description": "Optional post-sequence settle delay ms (default auto)."},
                        "stop_on_error": {"type": "BOOLEAN", "description": "Stop on first step error (default True)."},
                    },
                    "required": ["actions"],
                },
            },
            {
                "name": "Desktop_zoom",
                "description": "High-res crop of normalized 0-1000 region (x1,y1)..(x2,y2) with global sub-grid or clean persistent save_path.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "x1": {"type": "NUMBER", "description": "Left X (0-1000)."},
                        "y1": {"type": "NUMBER", "description": "Top Y (0-1000)."},
                        "x2": {"type": "NUMBER", "description": "Right X (0-1000)."},
                        "y2": {"type": "NUMBER", "description": "Bottom Y (0-1000)."},
                        "overlay": {
                            "type": "STRING",
                            "description": "'auto' (clean when save_path set, else 'grid'), 'grid', or 'clean'.",
                        },
                        "resolution": {
                            "type": "STRING",
                            "description": "'low' (default, 768px) or 'high'/'full' (1024px).",
                        },
                        "save_path": {
                            "type": "STRING",
                            "description": "Optional persistent path under ~/Pictures/<YourName>/ for a native-res clean cropped screenshot (disabled in view-only mode).",
                        },
                    },
                    "required": ["x1", "y1", "x2", "y2"],
                },
            },
            {
                "name": "Desktop_click",
                "description": "Click normalized (x,y) or AT-SPI2 element_id.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "x": {"type": "NUMBER", "description": "Normalized X (0-1000)."},
                        "y": {"type": "NUMBER", "description": "Normalized Y (0-1000)."},
                        "element_id": {"type": "INTEGER", "description": "SoM element ID from Desktop_look."},
                        "button": {"type": "STRING", "description": "'left' (default), 'middle', or 'right'."},
                        "clicks": {"type": "INTEGER", "description": "Click count 1..3 (default 1)."},
                        "modifiers": {
                            "type": "ARRAY",
                            "items": {"type": "STRING"},
                            "description": "Optional modifiers (e.g. ['ctrl', 'shift']).",
                        },
                        "screenshot": {"type": "BOOLEAN", "description": "Capture frame after click (default True)."},
                        "fast": {"type": "BOOLEAN", "description": "Skip pointer glide before clicking (default False)."},
                    },
                },
            },
            {
                "name": "Desktop_move",
                "description": "Smoothly hover pointer to (x,y) or along a waypoint/spline/SVG vector path without clicking.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "x": {"type": "NUMBER", "description": "Target X for straight hover (0-1000 normalized or logical pixel)."},
                        "y": {"type": "NUMBER", "description": "Target Y for straight hover (0-1000 normalized or logical pixel)."},
                        "points": {
                            "type": "ARRAY",
                            "items": {
                                "type": "ARRAY",
                                "items": {"type": "NUMBER"},
                            },
                            "description": "Optional list of [x, y] waypoints for smooth hover path.",
                        },
                        "svg_path": {"type": "STRING", "description": "Optional SVG path d string (M/L/H/V/Q/C/A/Z) for smooth hover path."},
                        "smooth": {"type": "BOOLEAN", "description": "Use Catmull-Rom spline for points (default False)."},
                        "coord_space": {
                            "type": "STRING",
                            "description": "'normalized' (default, 0-1000; stretches horizontally on widescreen) or 'pixels' (1:1 logical pixels using logical_size from Desktop_look for true circles/arcs).",
                        },
                        "duration_ms": {"type": "INTEGER", "description": "Total motion duration ms (default 150; up to 30000 for paths)."},
                    },
                },
            },
            {
                "name": "Desktop_drag",
                "description": "Time-paced straight-line drag between normalized coordinates.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "start_x": {"type": "NUMBER", "description": "Start X (0-1000)."},
                        "start_y": {"type": "NUMBER", "description": "Start Y (0-1000)."},
                        "end_x": {"type": "NUMBER", "description": "End X (0-1000)."},
                        "end_y": {"type": "NUMBER", "description": "End Y (0-1000)."},
                        "button": {"type": "STRING", "description": "'left' (default), 'middle', or 'right'."},
                        "duration_ms": {"type": "INTEGER", "description": "Drag duration ms (default 350)."},
                        "hold_start_ms": {"type": "INTEGER", "description": "Dwell ms before drag (default 60)."},
                        "hold_end_ms": {"type": "INTEGER", "description": "Dwell ms before release (default 60)."},
                        "modifiers": {
                            "type": "ARRAY",
                            "items": {"type": "STRING"},
                            "description": "Optional held modifiers.",
                        },
                        "screenshot": {"type": "BOOLEAN", "description": "Capture frame after drag (default True)."},
                    },
                    "required": ["start_x", "start_y", "end_x", "end_y"],
                },
            },
            {
                "name": "Desktop_drag_path",
                "description": "Drag along waypoint polyline/spline or multi-subpath SVG d path (0-1000 normalized or 1:1 logical pixels).",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "points": {
                            "type": "ARRAY",
                            "items": {
                                "type": "ARRAY",
                                "items": {"type": "NUMBER"},
                            },
                            "description": "List of [x, y] waypoints.",
                        },
                        "svg_path": {"type": "STRING", "description": "SVG path d string (M/L/H/V/Q/C/A/Z)."},
                        "smooth": {"type": "BOOLEAN", "description": "Use Catmull-Rom spline for points (default False)."},
                        "coord_space": {
                            "type": "STRING",
                            "description": "'normalized' (default, 0-1000; stretches horizontally on widescreen) or 'pixels' (1:1 logical pixels using logical_size from Desktop_look for true circles/arcs).",
                        },
                        "button": {"type": "STRING", "description": "'left' (default), 'middle', or 'right'."},
                        "duration_ms": {"type": "INTEGER", "description": "Total path duration ms (default 600)."},
                        "hold_start_ms": {"type": "INTEGER", "description": "Dwell ms after press before dragging (default 20)."},
                        "hold_end_ms": {"type": "INTEGER", "description": "Dwell ms before release after each stroke (default 35)."},
                        "modifiers": {
                            "type": "ARRAY",
                            "items": {"type": "STRING"},
                            "description": "Optional held modifiers.",
                        },
                        "screenshot": {"type": "BOOLEAN", "description": "Capture frame after drag (default True)."},
                    },
                },
            },
            {
                "name": "Desktop_scroll",
                "description": "Scroll vertically/horizontally at (x,y) or current pointer (+dy=down, -dy=up, or pass semantic direction).",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "x": {"type": "NUMBER", "description": "Optional normalized X (0-1000)."},
                        "y": {"type": "NUMBER", "description": "Optional normalized Y (0-1000)."},
                        "direction": {"type": "STRING", "enum": ["down", "up", "left", "right"], "description": "Semantic scroll direction (overrides dx/dy sign)."},
                        "steps": {"type": "NUMBER", "description": "Scroll step count when using 'direction' (default 3)."},
                        "dx": {"type": "NUMBER", "description": "Horizontal scroll steps (+right, -left; default 0)."},
                        "dy": {"type": "NUMBER", "description": "Vertical scroll steps (+down, -up; default 3)."},
                        "smooth": {"type": "BOOLEAN", "description": "Use smooth axis scroll (default False)."},
                        "screenshot": {"type": "BOOLEAN", "description": "Capture frame after scroll (default True)."},
                        "fast": {"type": "BOOLEAN", "description": "Skip pointer glide before scrolling (default False)."},
                    },
                },
            },
            {
                "name": "Desktop_type",
                "description": "Type Unicode text or paste via clipboard, optionally pressing Return.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "text": {"type": "STRING", "description": "Text to type."},
                        "paste": {"type": "BOOLEAN", "description": "Use clipboard paste (default False)."},
                        "submit": {"type": "BOOLEAN", "description": "Press Return after typing (default False)."},
                        "interval_ms": {"type": "INTEGER", "description": "Delay ms between keys (default 3)."},
                        "screenshot": {"type": "BOOLEAN", "description": "Capture frame after typing (default True)."},
                    },
                    "required": ["text"],
                },
            },
            {
                "name": "Desktop_key",
                "description": "Send a key or chord (e.g. 'Ctrl+Shift+P', 'Alt+F4', 'Return', 'Escape').",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "combo": {"type": "STRING", "description": "Key or modifier+key chord."},
                        "hold_ms": {"type": "INTEGER", "description": "Optional hold duration ms (default 0)."},
                        "screenshot": {"type": "BOOLEAN", "description": "Capture frame after key (default True)."},
                    },
                    "required": ["combo"],
                },
            },
            {
                "name": "Desktop_windows",
                "description": "List open desktop windows and active focus via AT-SPI2.",
                "parameters": {"type": "OBJECT", "properties": {}},
            },
        ]

    @staticmethod
    def _format_result(res: Any) -> Any:
        """Surface continuous ``screen_diff_fraction`` concisely in ``result`` text when present."""
        if not isinstance(res, dict):
            return res
        diff = res.get("screen_diff_fraction")
        text = res.get("result")
        if (
            isinstance(diff, (int, float))
            and not isinstance(diff, bool)
            and isinstance(text, str)
        ):
            tag = f"[diff={float(diff):.4f}]"
            if tag not in text:
                formatted = dict(res)
                if "\n" in text:
                    head, tail = text.split("\n", 1)
                    formatted["result"] = f"{head} {tag}\n{tail}"
                else:
                    formatted["result"] = f"{text} {tag}"
                return formatted
        return res

    def execute(self, command: str, *args, **kwargs) -> Any:
        return self._format_result(self._dispatch(command, *args, **kwargs))

    def _dispatch(self, command: str, *args, **kwargs) -> Any:
        cmd = str(command or "").strip()
        if cmd == "start":
            return self.manager.start(
                target=kwargs.get("target", args[0] if args else "monitor"),
                restore_session=bool(kwargs.get("restore_session", True)),
            )
        if cmd == "stop":
            return self.manager.stop()
        if cmd == "look":
            return self.manager.look(
                overlay=kwargs.get("overlay", args[0] if args else "auto"),
                save_path=kwargs.get("save_path"),
                resolution=kwargs.get("resolution", "low"),
            )
        if cmd == "act":
            actions = kwargs.get("actions", args[0] if args else None)
            return self.manager.act(
                actions=actions,
                screenshot=bool(kwargs.get("screenshot", True)),
                overlay=kwargs.get("overlay", "auto"),
                resolution=kwargs.get("resolution", "low"),
                fast=bool(kwargs.get("fast", True)),
                settle_ms=kwargs.get("settle_ms"),
                stop_on_error=bool(kwargs.get("stop_on_error", True)),
            )
        if cmd == "zoom":
            x1 = kwargs.get("x1", args[0] if len(args) > 0 else None)
            y1 = kwargs.get("y1", args[1] if len(args) > 1 else None)
            x2 = kwargs.get("x2", args[2] if len(args) > 2 else None)
            y2 = kwargs.get("y2", args[3] if len(args) > 3 else None)
            if None in (x1, y1, x2, y2):
                return {"error": "Missing required parameters x1, y1, x2, y2."}
            return self.manager.zoom(
                x1,
                y1,
                x2,
                y2,
                overlay=kwargs.get("overlay", "auto"),
                save_path=kwargs.get("save_path"),
                resolution=kwargs.get("resolution", "low"),
            )
        if cmd == "click":
            return self.manager.click(
                x=kwargs.get("x"),
                y=kwargs.get("y"),
                element_id=kwargs.get("element_id"),
                button=kwargs.get("button", "left"),
                clicks=kwargs.get("clicks", 1),
                modifiers=kwargs.get("modifiers"),
                screenshot=bool(kwargs.get("screenshot", True)),
                fast=bool(kwargs.get("fast", False)),
            )
        if cmd == "move":
            x = kwargs.get("x", args[0] if len(args) > 0 else None)
            y = kwargs.get("y", args[1] if len(args) > 1 else None)
            points = kwargs.get("points")
            svg_path = kwargs.get("svg_path")
            if points is None and svg_path is None and (x is None or y is None):
                return {"error": "Provide either ('x' and 'y'), 'points', or 'svg_path'."}
            default_dur = 600 if (points is not None or svg_path is not None) else 150
            return self.manager.move(
                x=x,
                y=y,
                duration_ms=int(kwargs.get("duration_ms", default_dur)),
                points=points,
                svg_path=svg_path,
                smooth=bool(kwargs.get("smooth", False)),
                coord_space=kwargs.get("coord_space", "normalized"),
            )
        if cmd == "drag":
            sx = kwargs.get("start_x", args[0] if len(args) > 0 else None)
            sy = kwargs.get("start_y", args[1] if len(args) > 1 else None)
            ex = kwargs.get("end_x", args[2] if len(args) > 2 else None)
            ey = kwargs.get("end_y", args[3] if len(args) > 3 else None)
            if None in (sx, sy, ex, ey):
                return {"error": "Missing required parameters start_x, start_y, end_x, end_y."}
            return self.manager.drag(
                sx,
                sy,
                ex,
                ey,
                button=kwargs.get("button", "left"),
                duration_ms=int(kwargs.get("duration_ms", 350)),
                hold_start_ms=int(kwargs.get("hold_start_ms", 60)),
                hold_end_ms=int(kwargs.get("hold_end_ms", 60)),
                modifiers=kwargs.get("modifiers"),
                screenshot=bool(kwargs.get("screenshot", True)),
            )
        if cmd == "drag_path":
            return self.manager.drag_path(
                points=kwargs.get("points"),
                svg_path=kwargs.get("svg_path"),
                smooth=bool(kwargs.get("smooth", False)),
                button=kwargs.get("button", "left"),
                duration_ms=int(kwargs.get("duration_ms", 600)),
                modifiers=kwargs.get("modifiers"),
                screenshot=bool(kwargs.get("screenshot", True)),
                coord_space=kwargs.get("coord_space", "normalized"),
                hold_start_ms=int(
                    20 if kwargs.get("hold_start_ms") is None else kwargs["hold_start_ms"]
                ),
                hold_end_ms=int(
                    35 if kwargs.get("hold_end_ms") is None else kwargs["hold_end_ms"]
                ),
            )
        if cmd == "scroll":
            return self.manager.scroll(
                x=kwargs.get("x"),
                y=kwargs.get("y"),
                dx=kwargs.get("dx"),
                dy=kwargs.get("dy"),
                direction=kwargs.get("direction"),
                steps=kwargs.get("steps"),
                smooth=bool(kwargs.get("smooth", False)),
                screenshot=bool(kwargs.get("screenshot", True)),
                fast=bool(kwargs.get("fast", False)),
            )
        if cmd == "type":
            text = kwargs.get("text", args[0] if args else None)
            if text is None:
                return {"error": "Missing required parameter 'text'."}
            return self.manager.type_text(
                text=str(text),
                paste=bool(kwargs.get("paste", False)),
                submit=bool(kwargs.get("submit", False)),
                interval_ms=int(kwargs.get("interval_ms", 3)),
                screenshot=bool(kwargs.get("screenshot", True)),
            )
        if cmd == "key":
            combo = kwargs.get("combo", args[0] if args else None)
            if not combo:
                return {"error": "Missing required parameter 'combo'."}
            return self.manager.press_key(
                combo=str(combo),
                hold_ms=int(kwargs.get("hold_ms", 0)),
                screenshot=bool(kwargs.get("screenshot", True)),
            )
        if cmd == "windows":
            return self.manager.list_windows()
        return {"error": f"Unknown command: {cmd}"}
