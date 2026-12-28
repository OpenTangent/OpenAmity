"""X11 keysym, Linux evdev mouse button, and key-combo helpers.

Pure-Python lookup and parsing utilities with zero external dependencies.
Used by DesktopSkill / Portal backend to translate agent key combos, Unicode
text, and mouse button names into X11 keysyms and evdev button codes.
"""

from __future__ import annotations

from typing import Iterable, NamedTuple

# ---------------------------------------------------------------------------
# Linux evdev mouse button codes (<linux/input-event-codes.h>)
# ---------------------------------------------------------------------------

BTN_LEFT: int = 0x110
BTN_RIGHT: int = 0x111
BTN_MIDDLE: int = 0x112
BTN_SIDE: int = 0x113
BTN_EXTRA: int = 0x114

MOUSE_BUTTONS: dict[str, int] = {
    "left": BTN_LEFT,
    "primary": BTN_LEFT,
    "btn_left": BTN_LEFT,
    "1": BTN_LEFT,
    "right": BTN_RIGHT,
    "secondary": BTN_RIGHT,
    "btn_right": BTN_RIGHT,
    "3": BTN_RIGHT,
    "middle": BTN_MIDDLE,
    "wheel": BTN_MIDDLE,
    "btn_middle": BTN_MIDDLE,
    "2": BTN_MIDDLE,
    "back": BTN_SIDE,
    "side": BTN_SIDE,
    "btn_side": BTN_SIDE,
    "4": BTN_SIDE,
    "forward": BTN_EXTRA,
    "extra": BTN_EXTRA,
    "btn_extra": BTN_EXTRA,
    "5": BTN_EXTRA,
}


def resolve_mouse_button(button: str | int) -> int:
    """Resolve a mouse button name or evdev code to its Linux evdev integer code."""
    if isinstance(button, bool):
        raise ValueError(f"Invalid mouse button: {button!r}")
    if isinstance(button, int):
        if button <= 0:
            raise ValueError(f"Invalid mouse button code: {button}")
        return button
    if not isinstance(button, str):
        raise ValueError(f"Invalid mouse button type: {type(button).__name__}")
    key = button.strip().lower().replace("-", "_").replace(" ", "_")
    if key in MOUSE_BUTTONS:
        return MOUSE_BUTTONS[key]
    raise ValueError(f"Unknown mouse button: {button!r}")


# ---------------------------------------------------------------------------
# Modifiers (normalized canonical names + X11 keysyms)
# ---------------------------------------------------------------------------

MODIFIER_KEYSYMS: dict[str, int] = {
    "ctrl": 0xFFE3,   # XK_Control_L
    "shift": 0xFFE1,  # XK_Shift_L
    "alt": 0xFFE9,    # XK_Alt_L
    "super": 0xFFEB,  # XK_Super_L
}

MODIFIER_ALIASES: dict[str, str] = {
    "ctrl": "ctrl",
    "control": "ctrl",
    "control_l": "ctrl",
    "ctrl_l": "ctrl",
    "shift": "shift",
    "shift_l": "shift",
    "alt": "alt",
    "alt_l": "alt",
    "option": "alt",
    "super": "super",
    "super_l": "super",
    "meta": "super",
    "meta_l": "super",
    "win": "super",
    "windows": "super",
    "cmd": "super",
    "command": "super",
    "logo": "super",
}


def normalize_modifier(name: str) -> str:
    """Normalize a modifier name (e.g. 'Control', 'Meta', 'Win') to canonical form."""
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"Invalid modifier name: {name!r}")
    key = name.strip().lower().replace("-", "_").replace(" ", "_")
    canonical = MODIFIER_ALIASES.get(key)
    if canonical is None:
        raise ValueError(f"Unknown modifier: {name!r}")
    return canonical


def normalize_modifiers(modifiers: Iterable[str] | None) -> list[str]:
    """Normalize and deduplicate an iterable of modifier names, preserving order."""
    if modifiers is None:
        return []
    seen: set[str] = set()
    result: list[str] = []
    for mod in modifiers:
        canonical = normalize_modifier(mod)
        if canonical not in seen:
            seen.add(canonical)
            result.append(canonical)
    return result


def modifier_to_keysym(name: str) -> int:
    """Return the X11 keysym for a modifier name."""
    return MODIFIER_KEYSYMS[normalize_modifier(name)]


# ---------------------------------------------------------------------------
# X11 Named Keysyms (keysymdef.h / XF86keysym.h)
# ---------------------------------------------------------------------------

def _build_named_keysyms() -> dict[str, int]:
    table: dict[str, int] = {
        # Whitespace & editing
        "return": 0xFF0D,
        "enter": 0xFF0D,
        "escape": 0xFF1B,
        "esc": 0xFF1B,
        "tab": 0xFF09,
        "iso_left_tab": 0xFE20,
        "backtab": 0xFE20,
        "backspace": 0xFF08,
        "delete": 0xFFFF,
        "del": 0xFFFF,
        "insert": 0xFF63,
        "ins": 0xFF63,
        "space": 0x0020,
        "spacebar": 0x0020,
        # Navigation
        "home": 0xFF50,
        "end": 0xFF57,
        "page_up": 0xFF55,
        "pageup": 0xFF55,
        "pgup": 0xFF55,
        "prior": 0xFF55,
        "page_down": 0xFF56,
        "pagedown": 0xFF56,
        "pgdn": 0xFF56,
        "next": 0xFF56,
        "left": 0xFF51,
        "arrowleft": 0xFF51,
        "up": 0xFF52,
        "arrowup": 0xFF52,
        "right": 0xFF53,
        "arrowright": 0xFF53,
        "down": 0xFF54,
        "arrowdown": 0xFF54,
        # Locks & system
        "caps_lock": 0xFFE5,
        "capslock": 0xFFE5,
        "num_lock": 0xFF7F,
        "numlock": 0xFF7F,
        "scroll_lock": 0xFF14,
        "scrolllock": 0xFF14,
        "print": 0xFF61,
        "printscreen": 0xFF61,
        "print_screen": 0xFF61,
        "sys_req": 0xFF15,
        "pause": 0xFF13,
        "break": 0xFF6B,
        "menu": 0xFF67,
        # Right-side / explicit modifiers
        "control_l": 0xFFE3,
        "control_r": 0xFFE4,
        "ctrl_r": 0xFFE4,
        "shift_l": 0xFFE1,
        "shift_r": 0xFFE2,
        "alt_l": 0xFFE9,
        "alt_r": 0xFFEA,
        "iso_level3_shift": 0xFE03,
        "super_l": 0xFFEB,
        "super_r": 0xFFEC,
        "meta_l": 0xFFE7,
        "meta_r": 0xFFE8,
        # Keypad
        "kp_enter": 0xFF8D,
        "kp_add": 0xFFAB,
        "kp_subtract": 0xFFAD,
        "kp_multiply": 0xFFAA,
        "kp_divide": 0xFFAF,
        "kp_decimal": 0xFFAE,
        # XF86 Media & Brightness
        "xf86monbrightnessup": 0x1008FF02,
        "xf86monbrightnessdown": 0x1008FF03,
        "xf86audiolowervolume": 0x1008FF11,
        "xf86audiomute": 0x1008FF12,
        "xf86audioraisevolume": 0x1008FF13,
        "xf86audioplay": 0x1008FF14,
        "xf86audiostop": 0x1008FF15,
        "xf86audioprev": 0x1008FF16,
        "xf86audionext": 0x1008FF17,
        # Punctuation aliases
        "plus": 0x002B,
        "minus": 0x002D,
        "comma": 0x002C,
        "period": 0x002E,
        "slash": 0x002F,
        "backslash": 0x005C,
        "equal": 0x003D,
        "semicolon": 0x003B,
        "apostrophe": 0x0027,
        "grave": 0x0060,
        "bracketleft": 0x005B,
        "bracketright": 0x005D,
    }
    # Function keys F1..F24 (XK_F1 = 0xFFBE)
    for n in range(1, 25):
        table[f"f{n}"] = 0xFFBE + (n - 1)
    # Keypad digits KP_0..KP_9 (XK_KP_0 = 0xFFB0)
    for d in range(10):
        table[f"kp_{d}"] = 0xFFB0 + d
    return table


NAMED_KEYSYMS: dict[str, int] = _build_named_keysyms()

_CONTROL_CHAR_KEYSYMS: dict[str, int] = {
    "\n": 0xFF0D,   # Return
    "\r": 0xFF0D,   # Return
    "\t": 0xFF09,   # Tab
    "\b": 0xFF08,   # BackSpace
    "\x1b": 0xFF1B, # Escape
}


def char_to_keysym(ch: str) -> int:
    """Convert a single character to its X11 keysym.

    Printable ASCII (0x20..0x7E) maps to its code point; non-ASCII Unicode
    (>= 0xA0) maps to ``0x01000000 | ord(ch)``. Whitespace control characters
    ``\\n``, ``\\r``, ``\\t``, ``\\b``, and ``\\x1b`` map to their standard
    X11 keysyms; other control characters raise ``ValueError``.
    """
    if not isinstance(ch, str) or len(ch) != 1:
        raise ValueError(f"Expected a single character, got {ch!r}")
    if ch in _CONTROL_CHAR_KEYSYMS:
        return _CONTROL_CHAR_KEYSYMS[ch]
    cp = ord(ch)
    if 0x20 <= cp <= 0x7E:
        return cp
    if cp >= 0xA0:
        return 0x01000000 | cp
    raise ValueError(f"Unsupported control character: {ch!r} (U+{cp:04X})")


def resolve_key(key: str) -> int:
    """Resolve a single key name, modifier name, or character to an X11 keysym."""
    if not isinstance(key, str) or not key:
        raise ValueError(f"Invalid key: {key!r}")

    # Preserve single space character before stripping.
    if len(key) == 1:
        return char_to_keysym(key)

    stripped = key.strip()
    if not stripped:
        raise ValueError(f"Invalid blank key: {key!r}")
    if len(stripped) == 1:
        return char_to_keysym(stripped)

    norm = stripped.lower().replace("-", "_").replace(" ", "_")
    if norm in NAMED_KEYSYMS:
        return NAMED_KEYSYMS[norm]
    if norm in MODIFIER_ALIASES:
        return MODIFIER_KEYSYMS[MODIFIER_ALIASES[norm]]
    raise ValueError(f"Unknown key name: {key!r}")


class ParsedKeyCombo(NamedTuple):
    """Parsed key chord consisting of modifier keysyms and a primary key keysym."""

    modifiers: tuple[int, ...]
    key: int


def parse_key_combo(combo: str) -> ParsedKeyCombo:
    """Parse a key or chord string such as 'Ctrl+Shift+P', 'Alt+F4', or 'Return'.

    Supports trailing '+' in chords like 'Ctrl++' or standalone '+'.
    Deduplicates modifiers while preserving order.
    """
    if not isinstance(combo, str) or not combo:
        raise ValueError(f"Key combo must be a non-empty string, got {combo!r}")

    if combo == "+":
        return ParsedKeyCombo(modifiers=(), key=char_to_keysym("+"))
    if combo == " ":
        return ParsedKeyCombo(modifiers=(), key=char_to_keysym(" "))

    if not combo.strip():
        raise ValueError(f"Key combo cannot be whitespace-only: {combo!r}")

    # Handle trailing literal '+' such as "Ctrl++" or "Ctrl+Shift++".
    if combo.endswith("++"):
        prefix = combo[:-2]
        parts = [p.strip() for p in prefix.split("+")] if prefix else []
        parts.append("+")
    else:
        parts = [p.strip() for p in combo.split("+")]

    if any(p == "" for p in parts):
        raise ValueError(f"Malformed key combo: {combo!r}")

    if len(parts) == 1:
        return ParsedKeyCombo(modifiers=(), key=resolve_key(parts[0]))

    mod_keysyms: list[int] = []
    seen_mods: set[str] = set()
    for mod_part in parts[:-1]:
        canonical = normalize_modifier(mod_part)
        if canonical not in seen_mods:
            seen_mods.add(canonical)
            mod_keysyms.append(MODIFIER_KEYSYMS[canonical])

    primary_keysym = resolve_key(parts[-1])
    return ParsedKeyCombo(modifiers=tuple(mod_keysyms), key=primary_keysym)


def text_to_keysyms(text: str) -> list[int]:
    """Convert a string of text into an ordered sequence of X11 keysyms.

    Windows-style CRLF (``\\r\\n``) is collapsed into a single ``Return`` keysym.
    """
    if not isinstance(text, str):
        raise ValueError(f"Expected str, got {type(text).__name__}")
    normalized = text.replace("\r\n", "\n")
    return [char_to_keysym(ch) for ch in normalized]
