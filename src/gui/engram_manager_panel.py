"""Minimal Local Engram Manager UI & Peer Commons Review Dialog (Open Amity v0.4.0 Step 04b).

Strictly offline-first (zero network/registry calls) and scoped to the active agent:
- Lists resolved Tier 0 / Tier 1 / Tier 2 Engrams for the active agent via `EngramManager`
- Displays trust_tier, tier badge, system_protected lock badge, quarantined badge + last-fault
  diagnostic summary (with human "Reset Quarantine" action), fork-drift warning badge
  ("Upstream updated — review diff") with offline unified diff viewer, and capability pills
- Supports per-agent enable/disable of non-protected Engrams persisted via `engram_state.json`
- Supports local `.oap` import (canary staging + capability check into Tier 1 or active agent Tier 2)
  and Tier 2 export (to local `.oap` path or `engram_commons/`)
- Provides Local Peer Commons (`engram_commons/`) browser & review dialog showing `RATIONALE.md`,
  capability diff, and `VALIDATION_REPORT.json` test summary, requiring explicit human confirmation
  before cross-agent adoption.
"""

from __future__ import annotations

import difflib
import json
import logging
import os
import zipfile
from typing import Any, Dict, Iterable, List, Optional, Tuple

from PySide6.QtCore import QEvent, QObject, Qt, Signal
from PySide6.QtGui import QFont, QFontMetrics, QTextLayout
from PySide6.QtWidgets import (
    QButtonGroup,
    QDialog,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSizePolicy,
    QSplitter,
    QTabBar,
    QVBoxLayout,
    QWidget,
)

from core.engram_manager import (
    EngramCapabilityError,
    EngramError,
    EngramGovernanceError,
    EngramManager,
    ResolvedEngram,
    UpstreamDriftReport,
)
from core.oap_archive import (
    OapValidationError,
    inspect_oap_archive,
    pack_oap_archive,
)
from core.runtime_governance import (
    DEFAULT_ON_CAPABILITIES,
    EXPLICIT_OPT_IN_CAPABILITIES,
    EngramTier,
    RuntimeGovernanceGuard,
)

try:
    from gui.theme import (
        BG_BUTTON,
        BG_BUTTON_HOVER,
        BG_CARD,
        BG_DARK,
        BG_INPUT,
        BORDER_BUTTON,
        BORDER_COLOR,
        BORDER_INPUT,
        CHAT_MONO_FONT_FAMILY,
        MODERN_SCROLLBAR_STYLE,
        PRIMARY_ACCENT_COLOR,
        SECONDARY_ACCENT_COLOR,
        TEXT_DISABLED,
        TEXT_MUTED,
        TEXT_PRIMARY,
        TEXT_SECONDARY,
    )
except ImportError:
    PRIMARY_ACCENT_COLOR = "#a12924"
    SECONDARY_ACCENT_COLOR = "#f7e3a5"
    BG_DARK = "#1a1a1a"
    BG_CARD = "#242424"
    BG_INPUT = "#383838"
    BG_BUTTON = "#484848"
    BG_BUTTON_HOVER = "#585858"
    BORDER_COLOR = "#3c3c3c"
    BORDER_INPUT = "#585858"
    BORDER_BUTTON = "#666666"
    TEXT_PRIMARY = "#eeeeee"
    TEXT_SECONDARY = "#cccccc"
    TEXT_MUTED = "#aaaaaa"
    TEXT_DISABLED = "#777777"
    CHAT_MONO_FONT_FAMILY = "Ubuntu Mono"
    MODERN_SCROLLBAR_STYLE = ""

logger = logging.getLogger("gui.engram_manager_panel")

MAX_PREVIEW_BYTES = 65536
_DIFF_TEXT_EXTENSIONS = (".py", ".json", ".md", ".txt")
_DIFF_SKIP_DIRS = {"__pycache__", ".git", ".pytest_cache", ".mypy_cache", ".cache"}

# Responsive Credit-Card Grid Geometry (landscape ~1.58:1 proportion)
MIN_CARD_WIDTH = 280
MAX_CARD_WIDTH = 360
MIN_CARD_HEIGHT = 180
GRID_SPACING = 12

# Canonical Pillar-to-Type Classification, Order & Badge Palettes
# (key, singular_label, plural_label, bg, border, fg)
ENGRAM_TYPE_DEFS: Tuple[Tuple[str, str, str, str, str, str], ...] = (
    ("cognitive_workers", "Cognitive Worker", "Cognitive Workers", "#2b213a", "#6f4ca8", "#d1b3ff"),
    ("tools", "Tool", "Tools", "#1c2b3a", "#3a6d9c", "#90caf9"),
    ("cognitive_organs", "Mind Organ", "Mind Organs", "#36212c", "#8f4468", "#f48fb1"),
    ("voice_workers", "Voice", "Voice", "#1b3036", "#2f788a", "#80deea"),
    ("media_workers", "Media Worker", "Media Workers", "#332718", "#8c622b", "#ffcc80"),
    ("agents", "Agent Preset", "Agent Presets", "#2a2c1c", "#787e34", "#dce775"),
    ("gui", "GUI Extension", "GUI", "#262933", "#586380", "#b0bec5"),
    ("other", "Other", "Other", "#2a2a2e", "#52525a", "#cccccc"),
)
ENGRAM_TYPE_ORDER: Tuple[str, ...] = tuple(entry[0] for entry in ENGRAM_TYPE_DEFS)
ENGRAM_TYPE_META: Dict[str, Tuple[str, str, str, str, str]] = {
    key: (singular, plural, bg, border, fg)
    for key, singular, plural, bg, border, fg in ENGRAM_TYPE_DEFS
}
ENGRAM_TYPE_INDEX: Dict[str, int] = {key: idx for idx, key in enumerate(ENGRAM_TYPE_ORDER)}
CORE_ENGRAM_TYPES: Tuple[str, ...] = (
    "cognitive_workers",
    "tools",
    "cognitive_organs",
    "voice_workers",
    "media_workers",
    "agents",
)
DYNAMIC_ENGRAM_TYPES: Tuple[str, ...] = ("gui", "other")
_KNOWN_PILLAR_KEYS = frozenset(k for k in ENGRAM_TYPE_ORDER if k != "other")


# ---------------------------------------------------------------------------
# Pure-Python Offline Inspection & Formatting Helpers
# ---------------------------------------------------------------------------
def get_engram_type_keys(resolved: Any) -> List[str]:
    """Derives canonical Engram type keys in display order from truthy `resolved.pillars`."""
    pillars = resolved.pillars if hasattr(resolved, "pillars") else (resolved if isinstance(resolved, dict) else {})
    if not isinstance(pillars, dict):
        return ["other"]

    active_keys = [str(k) for k, v in pillars.items() if v]
    if not active_keys:
        return ["other"]

    active_set = set(active_keys)
    ordered: List[str] = [key for key in ENGRAM_TYPE_ORDER if key != "other" and key in active_set]
    has_unknown = any(k not in _KNOWN_PILLAR_KEYS for k in active_keys)
    if has_unknown or not ordered:
        ordered.append("other")
    return ordered


def get_primary_engram_type(resolved: Any) -> str:
    """Returns the lowest-canonical-order Engram type key for sorting and primary badge display."""
    keys = get_engram_type_keys(resolved)
    return keys[0] if keys else "other"


def format_engram_type_label(type_key: str, plural: bool = False) -> str:
    """Formats a canonical Engram type key into its singular card badge or plural tab label."""
    meta = ENGRAM_TYPE_META.get(type_key, ENGRAM_TYPE_META["other"])
    return meta[1] if plural else meta[0]


def get_engram_type_order(type_key: str) -> int:
    """Returns the canonical sort order index for a given Engram type key."""
    return ENGRAM_TYPE_INDEX.get(type_key, ENGRAM_TYPE_INDEX["other"])


def get_engram_type_palette(type_key: str) -> Tuple[str, str, str]:
    """Returns `(bg, border, fg)` palette hex colors for a canonical Engram type key."""
    meta = ENGRAM_TYPE_META.get(type_key, ENGRAM_TYPE_META["other"])
    return meta[2], meta[3], meta[4]


def format_tier_label(tier: EngramTier) -> str:
    if tier == EngramTier.SYSTEM:
        return "Tier 0 · System"
    if tier == EngramTier.HOST_SHARED:
        return "Tier 1 · Shared"
    return "Tier 2 · Private"


def format_compact_tier_label(tier: EngramTier) -> str:
    """Compact secondary metadata tier label for credit-card layout."""
    if tier == EngramTier.SYSTEM:
        return "T0 · System"
    if tier == EngramTier.HOST_SHARED:
        return "T1 · Shared"
    return "T2 · Private"


def _elide_multiline(text: str, font: QFont, max_width: int, max_lines: int = 2) -> str:
    """Wraps text into at most `max_lines` lines, eliding the final line cleanly with `…`."""
    cleaned = " ".join(str(text or "").split())
    if not cleaned or max_width <= 0 or max_lines <= 0:
        return cleaned

    fm = QFontMetrics(font)
    text_layout = QTextLayout(cleaned, font)
    text_layout.beginLayout()
    lines: List[str] = []
    for idx in range(max_lines):
        line = text_layout.createLine()
        if not line.isValid():
            break
        line.setLineWidth(float(max_width))
        start = line.textStart()
        length = line.textLength()
        if idx == max_lines - 1 and (start + length) < len(cleaned):
            remaining = cleaned[start:]
            lines.append(fm.elidedText(remaining, Qt.ElideRight, max_width))
        else:
            lines.append(cleaned[start : start + length].rstrip())
    text_layout.endLayout()
    return "\n".join(lines) if lines else cleaned


def format_quarantine_summary(
    quarantine_record: Optional[Dict[str, Any]],
    fallback_reason: str = "",
) -> str:
    """Formats a clear human-readable last-fault diagnostic summary for a quarantined Engram."""
    rec = quarantine_record if isinstance(quarantine_record, dict) else {}
    diag = rec.get("diagnostics") if isinstance(rec.get("diagnostics"), dict) else {}

    lines: List[str] = []
    reason = str(rec.get("reason") or fallback_reason or "").strip()
    hook_name = str(diag.get("hook_name") or "").strip()
    exc_type = str(diag.get("exception_type") or "").strip()
    exc_msg = str(diag.get("message") or "").strip()

    if reason:
        lines.append(reason)
    elif exc_type or exc_msg:
        prefix = f"Hook '{hook_name}': " if hook_name else ""
        lines.append(f"{prefix}{exc_type}: {exc_msg}".strip(": "))
    else:
        lines.append("Auto-quarantined due to repeated faults.")

    detail_parts: List[str] = []
    if hook_name and hook_name not in (lines[0] if lines else ""):
        detail_parts.append(f"Hook: {hook_name}")
    if exc_type and exc_type not in (lines[0] if lines else ""):
        detail_parts.append(f"Error: {exc_type}" + (f" ({exc_msg})" if exc_msg else ""))
    fault_count = diag.get("fault_count")
    if isinstance(fault_count, int) and fault_count > 0:
        detail_parts.append(f"Faults: {fault_count}")
    rb_ver = diag.get("rollback_version")
    if rb_ver:
        detail_parts.append(f"Rollback restored: v{rb_ver}")
    if detail_parts:
        lines.append(" · ".join(detail_parts))

    frames = diag.get("frames")
    if isinstance(frames, list) and frames:
        rendered_frames = [
            f"{f.get('file', '?')}:{f.get('line', 0)} ({f.get('function', '?')})"
            for f in frames[-3:]
            if isinstance(f, dict)
        ]
        if rendered_frames:
            lines.append("Trace: " + " -> ".join(rendered_frames))

    ts = str(rec.get("timestamp") or "").strip()
    if ts:
        lines.append(f"Quarantined at: {ts}")

    return "\n".join(lines)


def _read_zip_text_bounded(
    zf: zipfile.ZipFile,
    member_name: str,
    max_bytes: int = MAX_PREVIEW_BYTES,
) -> Optional[str]:
    """Reads a UTF-8 text member from an open ZIP archive without writing to disk."""
    try:
        info = zf.getinfo(member_name)
    except KeyError:
        return None
    if info.is_dir():
        return None
    with zf.open(info, mode="r") as fh:
        raw = fh.read(max_bytes + 1)
    truncated = len(raw) > max_bytes
    text = raw[:max_bytes].decode("utf-8", errors="replace")
    if truncated:
        text += "\n\n... [truncated]"
    return text


def format_validation_report_summary(
    report_data: Any,
    *,
    has_tests: bool = False,
) -> str:
    """Formats VALIDATION_REPORT.json into a concise human-readable test summary."""
    if report_data is None:
        if has_tests:
            return "No VALIDATION_REPORT.json bundled (archive includes tests/ files)."
        return "No VALIDATION_REPORT.json bundled and no tests/ directory detected."

    if isinstance(report_data, str):
        return report_data.strip() or "Empty VALIDATION_REPORT.json."

    if not isinstance(report_data, dict):
        return json.dumps(report_data, indent=2)

    lines: List[str] = []
    status = report_data.get("status")
    passed_flag = report_data.get("ok")
    if status is not None:
        lines.append(f"Status: {status}")
    elif isinstance(passed_flag, bool):
        lines.append(f"Status: {'PASSED' if passed_flag else 'FAILED'}")

    count_parts: List[str] = []
    for key, label in (
        ("passed", "Passed"),
        ("failed", "Failed"),
        ("errors", "Errors"),
        ("skipped", "Skipped"),
        ("total", "Total"),
    ):
        val = report_data.get(key)
        if isinstance(val, int) and not isinstance(val, bool):
            count_parts.append(f"{label}: {val}")
    if count_parts:
        lines.append(" · ".join(count_parts))

    for meta_key, label in (
        ("summary", "Summary"),
        ("runner", "Runner"),
        ("timestamp", "Timestamp"),
        ("duration_ms", "Duration (ms)"),
    ):
        val = report_data.get(meta_key)
        if val not in (None, ""):
            lines.append(f"{label}: {val}")

    tests_list = report_data.get("tests")
    if isinstance(tests_list, list) and tests_list:
        lines.append("")
        lines.append("Tests:")
        for entry in tests_list[:20]:
            if isinstance(entry, dict):
                name = entry.get("name") or entry.get("nodeid") or "test"
                outcome = entry.get("outcome") or entry.get("status") or ""
                lines.append(f"  - {name}" + (f" [{outcome}]" if outcome else ""))
            else:
                lines.append(f"  - {entry}")

    if not lines:
        return json.dumps(report_data, indent=2, sort_keys=True)
    return "\n".join(lines)


def inspect_commons_archive(
    archive_path: str,
    *,
    existing_resolved: Optional[ResolvedEngram] = None,
    governance: Optional[RuntimeGovernanceGuard] = None,
    agent_id: str = "",
    settings_manager: Optional[Any] = None,
    target_tier: EngramTier = EngramTier.AGENT_PRIVATE,
) -> Dict[str, Any]:
    """Inspects an `.oap` archive strictly offline without unpacking any files to disk.

    Returns verification metadata, `RATIONALE.md` text, `VALIDATION_REPORT.json` summary,
    capability diff against `existing_resolved`, and capability-ceiling evaluation.
    """
    info = inspect_oap_archive(archive_path)
    info["archive_path"] = os.path.abspath(archive_path)
    info["filename"] = os.path.basename(archive_path)

    rationale_text = ""
    validation_report: Any = None
    has_validation_report = False

    if os.path.isfile(archive_path) and zipfile.is_zipfile(archive_path):
        try:
            with zipfile.ZipFile(archive_path, mode="r") as zf:
                rat = _read_zip_text_bounded(zf, "RATIONALE.md")
                if rat is not None:
                    rationale_text = rat
                val_raw = _read_zip_text_bounded(zf, "VALIDATION_REPORT.json")
                if val_raw is not None:
                    has_validation_report = True
                    try:
                        validation_report = json.loads(val_raw)
                    except Exception:
                        validation_report = val_raw
        except Exception as exc:
            logger.debug(f"inspect_commons_archive: Failed reading metadata from {archive_path}: {exc}")

    requested_caps = sorted(set(info.get("required_capabilities", [])))
    existing_caps = sorted(set(existing_resolved.required_capabilities)) if existing_resolved else []

    added_caps = sorted(set(requested_caps) - set(existing_caps))
    removed_caps = sorted(set(existing_caps) - set(requested_caps))
    unchanged_caps = sorted(set(requested_caps) & set(existing_caps))
    elevated_caps = [c for c in requested_caps if c in EXPLICIT_OPT_IN_CAPABILITIES]

    cap_check: Dict[str, Any] = {"allowed": True, "denied": [], "reason": ""}
    if governance is not None and agent_id and info.get("valid"):
        res = governance.validate_capabilities(
            agent_id,
            requested_caps,
            settings_manager=settings_manager,
            tier=target_tier,
        )
        cap_check = {
            "allowed": res.allowed,
            "denied": list(res.denied_capabilities),
            "unknown": list(res.unknown_capabilities),
            "reason": res.reason,
        }

    info["rationale_text"] = rationale_text
    info["has_validation_report"] = has_validation_report
    info["validation_report"] = validation_report
    info["validation_summary"] = format_validation_report_summary(
        validation_report,
        has_tests=bool(info.get("has_tests", False)),
    )
    info["capability_diff"] = {
        "existing": existing_caps,
        "requested": requested_caps,
        "added": added_caps,
        "removed": removed_caps,
        "unchanged": unchanged_caps,
        "elevated": elevated_caps,
    }
    info["capability_check"] = cap_check
    return info


def _collect_diffable_files(root_dir: str) -> Dict[str, str]:
    """Collects relative text file paths under an Engram directory for local diffing."""
    files: Dict[str, str] = {}
    if not root_dir or not os.path.isdir(root_dir):
        return files
    abs_root = os.path.abspath(root_dir)
    for cur, dirs, filenames in os.walk(abs_root, followlinks=False):
        dirs[:] = sorted(
            d for d in dirs if d not in _DIFF_SKIP_DIRS and not d.startswith((".staging_", ".rollback_"))
        )
        for fname in sorted(filenames):
            if not fname.endswith(_DIFF_TEXT_EXTENSIONS):
                continue
            full = os.path.join(cur, fname)
            if os.path.islink(full):
                continue
            rel = os.path.relpath(full, abs_root).replace(os.sep, "/")
            files[rel] = full
    return files


def compute_fork_drift_diff(
    local_dir: str,
    upstream_dir: str,
    *,
    local_label: str = "Tier 2 Fork",
    upstream_label: str = "Upstream",
) -> str:
    """Computes an offline unified diff between an agent's Tier 2 fork and upstream Tier 0/1."""
    local_files = _collect_diffable_files(local_dir)
    upstream_files = _collect_diffable_files(upstream_dir)
    all_rels = sorted(set(local_files.keys()) | set(upstream_files.keys()))

    chunks: List[str] = []
    for rel in all_rels:
        local_lines: List[str] = []
        up_lines: List[str] = []
        if rel in local_files:
            try:
                with open(local_files[rel], "r", encoding="utf-8", errors="replace") as fh:
                    local_lines = fh.read().splitlines(keepends=True)
            except OSError:
                local_lines = []
        if rel in upstream_files:
            try:
                with open(upstream_files[rel], "r", encoding="utf-8", errors="replace") as fh:
                    up_lines = fh.read().splitlines(keepends=True)
            except OSError:
                up_lines = []

        if local_lines == up_lines:
            continue
        diff_iter = difflib.unified_diff(
            local_lines,
            up_lines,
            fromfile=f"{local_label}/{rel}",
            tofile=f"{upstream_label}/{rel}",
            n=3,
        )
        diff_text = "".join(diff_iter)
        if diff_text:
            chunks.append(diff_text)

    if not chunks:
        return "No textual file differences detected between the Tier 2 fork and upstream."
    full_diff = "\n".join(chunks)
    if len(full_diff) > MAX_PREVIEW_BYTES:
        return full_diff[:MAX_PREVIEW_BYTES] + "\n\n... [diff truncated]"
    return full_diff


def _make_pill(
    text: str,
    *,
    bg: str,
    border: str,
    fg: str,
    tooltip: str = "",
    object_name: str = "",
    padding: str = "2px 7px",
    font_size: str = "11px",
) -> QLabel:
    lbl = QLabel(text)
    if object_name:
        lbl.setObjectName(object_name)
    lbl.setStyleSheet(
        f"background-color: {bg}; "
        f"border: 1px solid {border}; "
        f"color: {fg}; "
        "border-radius: 4px; "
        f"padding: {padding}; "
        f"font-size: {font_size}; "
        "font-weight: bold;"
    )
    if tooltip:
        lbl.setToolTip(tooltip)
    return lbl


# ---------------------------------------------------------------------------
# Dialogs: Fork-Drift Diff, Local .oap Import, Peer Commons Review
# ---------------------------------------------------------------------------
class ForkDriftDiffDialog(QDialog):
    """Read-only offline diff viewer comparing a Tier 2 fork against its updated upstream."""

    def __init__(
        self,
        *,
        engram_id: str,
        drift_report: UpstreamDriftReport,
        diff_text: str,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"Upstream Diff — {engram_id}")
        self.resize(780, 540)
        self.setStyleSheet(f"""
            QDialog {{
                background-color: {BG_DARK};
                color: {TEXT_PRIMARY};
            }}
            QPlainTextEdit {{
                background-color: #141418;
                color: #e6edf3;
                border: 1px solid {BORDER_COLOR};
                border-radius: 6px;
                font-family: '{CHAT_MONO_FONT_FAMILY}', monospace;
                font-size: 12px;
                padding: 8px;
            }}
            QPushButton {{
                background-color: {BG_BUTTON};
                color: #FFFFFF;
                border: 1px solid {BORDER_BUTTON};
                border-radius: 5px;
                padding: 6px 14px;
            }}
            QPushButton:hover {{
                background-color: {BG_BUTTON_HOVER};
            }}
            {MODERN_SCROLLBAR_STYLE}
        """)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 16, 18, 16)
        layout.setSpacing(10)

        lbl_head = QLabel(
            f"<b>{engram_id}</b> — Forked from v{drift_report.forked_from_version}, "
            f"upstream {format_tier_label(drift_report.upstream_tier)} is now v{drift_report.upstream_version}"
        )
        lbl_head.setWordWrap(True)
        layout.addWidget(lbl_head)

        self.txt_diff = QPlainTextEdit()
        self.txt_diff.setReadOnly(True)
        self.txt_diff.setPlainText(diff_text)
        layout.addWidget(self.txt_diff, 1)

        btn_row = QHBoxLayout()
        btn_row.addStretch()
        self.btn_close = QPushButton("Close")
        self.btn_close.clicked.connect(self.accept)
        btn_row.addWidget(self.btn_close)
        layout.addLayout(btn_row)


class OapImportDialog(QDialog):
    """Offline confirmation & tier-selection dialog for local `.oap` sideloading."""

    def __init__(
        self,
        *,
        archive_path: str,
        agent_id: str,
        agent_name: str,
        engram_manager: EngramManager,
        settings_manager: Optional[Any] = None,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.archive_path = os.path.abspath(archive_path)
        self.agent_id = agent_id
        self.agent_name = agent_name or agent_id
        self.engram_manager = engram_manager
        self.settings_manager = settings_manager

        self.setWindowTitle("Import Local .oap Engram")
        self.resize(560, 420)
        self._build_ui()
        self._load_inspection()

    def _build_ui(self) -> None:
        self.setStyleSheet(f"""
            QDialog {{
                background-color: {BG_DARK};
                color: {TEXT_PRIMARY};
                font-size: 13px;
            }}
            QFrame#importCard {{
                background-color: {BG_CARD};
                border: 1px solid {BORDER_COLOR};
                border-radius: 6px;
            }}
            QLabel {{
                background-color: transparent;
                color: {TEXT_PRIMARY};
            }}
            QPushButton {{
                background-color: {BG_BUTTON};
                color: #FFFFFF;
                border: 1px solid {BORDER_BUTTON};
                border-radius: 5px;
                padding: 7px 14px;
            }}
            QPushButton:hover {{
                background-color: {BG_BUTTON_HOVER};
            }}
            QPushButton:disabled {{
                background-color: #2c2c2c;
                color: {TEXT_DISABLED};
                border-color: #3a3a3a;
            }}
            {MODERN_SCROLLBAR_STYLE}
        """)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 16, 20, 16)
        layout.setSpacing(12)

        lbl_title = QLabel("Import Local .oap Package (Offline)")
        lbl_title.setStyleSheet("font-size: 16px; font-weight: bold; color: #FFFFFF;")
        layout.addWidget(lbl_title)

        card = QFrame()
        card.setObjectName("importCard")
        c_layout = QVBoxLayout(card)
        c_layout.setContentsMargins(14, 12, 14, 12)
        c_layout.setSpacing(8)

        self.lbl_file = QLabel(f"Archive: {os.path.basename(self.archive_path)}")
        self.lbl_file.setWordWrap(True)
        self.lbl_file.setStyleSheet(f"color: {TEXT_SECONDARY}; font-family: '{CHAT_MONO_FONT_FAMILY}', monospace;")
        c_layout.addWidget(self.lbl_file)

        self.lbl_summary = QLabel("")
        self.lbl_summary.setWordWrap(True)
        c_layout.addWidget(self.lbl_summary)

        self.lbl_caps = QLabel("")
        self.lbl_caps.setWordWrap(True)
        c_layout.addWidget(self.lbl_caps)

        self.lbl_cap_check = QLabel("")
        self.lbl_cap_check.setWordWrap(True)
        c_layout.addWidget(self.lbl_cap_check)

        layout.addWidget(card)

        tier_card = QFrame()
        tier_card.setObjectName("importCard")
        t_layout = QVBoxLayout(tier_card)
        t_layout.setContentsMargins(14, 12, 14, 12)
        t_layout.setSpacing(6)

        lbl_tier = QLabel("Target Installation Tier:")
        lbl_tier.setStyleSheet("font-weight: bold;")
        t_layout.addWidget(lbl_tier)

        self.tier_group = QButtonGroup(self)
        self.rb_tier2 = QRadioButton(f"Tier 2 · Agent-Private (only '{self.agent_name}')")
        self.rb_tier1 = QRadioButton("Tier 1 · Host-Shared (human-managed, opt-in per agent)")
        self.rb_tier2.setChecked(True)
        self.tier_group.addButton(self.rb_tier2)
        self.tier_group.addButton(self.rb_tier1)
        t_layout.addWidget(self.rb_tier2)
        t_layout.addWidget(self.rb_tier1)
        self.rb_tier2.toggled.connect(self._update_capability_check)
        self.rb_tier1.toggled.connect(self._update_capability_check)

        layout.addWidget(tier_card)
        layout.addStretch(1)

        btn_row = QHBoxLayout()
        btn_row.addStretch()
        self.btn_cancel = QPushButton("Cancel")
        self.btn_cancel.clicked.connect(self.reject)
        btn_row.addWidget(self.btn_cancel)

        self.btn_install = QPushButton("Install Engram")
        self.btn_install.setStyleSheet(
            f"background-color: {PRIMARY_ACCENT_COLOR}; border-color: {PRIMARY_ACCENT_COLOR}; font-weight: bold;"
        )
        self.btn_install.clicked.connect(self.accept)
        btn_row.addWidget(self.btn_install)
        layout.addLayout(btn_row)

    def selected_tier(self) -> EngramTier:
        if self.rb_tier1.isChecked():
            return EngramTier.HOST_SHARED
        return EngramTier.AGENT_PRIVATE

    def _load_inspection(self) -> None:
        self.info = inspect_oap_archive(self.archive_path)
        if not self.info.get("valid"):
            self.lbl_summary.setText(f"✕ Invalid .oap archive: {self.info.get('error', 'Unknown error')}")
            self.lbl_summary.setStyleSheet("color: #ef9a9a; font-weight: bold;")
            self.lbl_caps.setText("")
            self.lbl_cap_check.setText("")
            self.btn_install.setEnabled(False)
            return

        active_pillars = [k for k, v in (self.info.get("pillars") or {}).items() if v]
        pillar_str = ", ".join(active_pillars) if active_pillars else "none"
        self.lbl_summary.setText(
            f"✓ SHA-256 Verified · {self.info['engram_id']} v{self.info['version']} "
            f"(trust_tier: {self.info['trust_tier']}, pillars: {pillar_str}, "
            f"{self.info['file_count']} files)"
        )
        self.lbl_summary.setStyleSheet("color: #a5d6a7; font-weight: bold;")

        caps = list(self.info.get("required_capabilities", []))
        if caps:
            self.lbl_caps.setText("Requested Capabilities: " + ", ".join(caps))
        else:
            self.lbl_caps.setText("Requested Capabilities: none")

        self._update_capability_check()

    def _update_capability_check(self) -> None:
        if not getattr(self, "info", None) or not self.info.get("valid"):
            self.btn_install.setEnabled(False)
            return

        if not self.info.get("core_compatible", True):
            self.lbl_cap_check.setText(
                f"✕ Requires core >= {self.info.get('min_core_version', '?')}."
            )
            self.lbl_cap_check.setStyleSheet("color: #ef9a9a;")
            self.btn_install.setEnabled(False)
            return

        caps = list(self.info.get("required_capabilities", []))
        cap_res = self.engram_manager.governance.validate_capabilities(
            self.agent_id,
            caps,
            settings_manager=self.settings_manager,
            tier=self.selected_tier(),
        )
        if cap_res.allowed:
            self.lbl_cap_check.setText("✓ Capabilities permitted by active agent policy.")
            self.lbl_cap_check.setStyleSheet("color: #81c784;")
            self.btn_install.setEnabled(True)
        else:
            self.lbl_cap_check.setText(f"⚠ Capability check blocked: {cap_res.reason}")
            self.lbl_cap_check.setStyleSheet("color: #ffcc80;")
            self.btn_install.setEnabled(False)


class PeerCommonsReviewDialog(QDialog):
    """Offline Local Peer Commons (`engram_commons/`) browser & human-confirmed adoption dialog."""

    engram_adopted = Signal(object)  # Emits ResolvedEngram on confirmed adoption

    def __init__(
        self,
        *,
        agent_id: str,
        agent_name: str,
        engram_manager: EngramManager,
        settings_manager: Optional[Any] = None,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.agent_id = agent_id
        self.agent_name = agent_name or agent_id
        self.engram_manager = engram_manager
        self.settings_manager = settings_manager
        self.bundles: List[Dict[str, Any]] = []
        self.selected_info: Optional[Dict[str, Any]] = None
        self.adopted_engram: Optional[ResolvedEngram] = None

        self.setWindowTitle(f"Local Peer Engram Commons — {self.agent_name}")
        self.resize(860, 580)
        self._build_ui()
        self.refresh_bundles()

    def _build_ui(self) -> None:
        self.setStyleSheet(f"""
            QDialog {{
                background-color: {BG_DARK};
                color: {TEXT_PRIMARY};
                font-size: 13px;
            }}
            QListWidget {{
                background-color: {BG_CARD};
                color: {TEXT_PRIMARY};
                border: 1px solid {BORDER_COLOR};
                border-radius: 6px;
                padding: 4px;
            }}
            QListWidget::item {{
                padding: 8px 10px;
                border-radius: 4px;
            }}
            QListWidget::item:selected {{
                background-color: #362626;
                border: 1px solid {PRIMARY_ACCENT_COLOR};
                color: #FFFFFF;
            }}
            QFrame#reviewBox {{
                background-color: {BG_CARD};
                border: 1px solid {BORDER_COLOR};
                border-radius: 6px;
            }}
            QPlainTextEdit {{
                background-color: #16161a;
                color: {TEXT_PRIMARY};
                border: 1px solid {BORDER_COLOR};
                border-radius: 4px;
                font-family: '{CHAT_MONO_FONT_FAMILY}', monospace;
                font-size: 12px;
                padding: 6px;
            }}
            QLabel {{
                background-color: transparent;
                color: {TEXT_PRIMARY};
            }}
            QPushButton {{
                background-color: {BG_BUTTON};
                color: #FFFFFF;
                border: 1px solid {BORDER_BUTTON};
                border-radius: 5px;
                padding: 7px 14px;
            }}
            QPushButton:hover {{
                background-color: {BG_BUTTON_HOVER};
            }}
            QPushButton:disabled {{
                background-color: #2c2c2c;
                color: {TEXT_DISABLED};
                border-color: #3a3a3a;
            }}
            {MODERN_SCROLLBAR_STYLE}
        """)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 16, 18, 16)
        layout.setSpacing(12)

        header = QHBoxLayout()
        lbl_title = QLabel("Local Peer Engram Commons (engram_commons/)")
        lbl_title.setStyleSheet("font-size: 17px; font-weight: bold; color: #FFFFFF;")
        header.addWidget(lbl_title)
        header.addStretch()

        self.btn_refresh = QPushButton("Refresh")
        self.btn_refresh.clicked.connect(self.refresh_bundles)
        header.addWidget(self.btn_refresh)
        layout.addLayout(header)

        lbl_note = QLabel(
            "Peer-exported .oap archives are strictly offline and untrusted until reviewed. "
            "Cross-agent adoption requires explicit human confirmation."
        )
        lbl_note.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 12px;")
        lbl_note.setWordWrap(True)
        layout.addWidget(lbl_note)

        splitter = QSplitter(Qt.Horizontal)

        # Left pane: list of .oap bundles
        self.bundle_list = QListWidget()
        self.bundle_list.setMinimumWidth(240)
        self.bundle_list.currentRowChanged.connect(self._on_bundle_selected)
        splitter.addWidget(self.bundle_list)

        # Right pane: inspection view
        right_box = QFrame()
        right_box.setObjectName("reviewBox")
        r_layout = QVBoxLayout(right_box)
        r_layout.setContentsMargins(14, 12, 14, 12)
        r_layout.setSpacing(8)

        self.lbl_bundle_title = QLabel("Select a peer .oap bundle to review")
        self.lbl_bundle_title.setStyleSheet("font-size: 15px; font-weight: bold; color: #FFFFFF;")
        self.lbl_bundle_title.setWordWrap(True)
        r_layout.addWidget(self.lbl_bundle_title)

        self.lbl_verify_status = QLabel("")
        self.lbl_verify_status.setWordWrap(True)
        r_layout.addWidget(self.lbl_verify_status)

        lbl_cap_hdr = QLabel("Capability Diff:")
        lbl_cap_hdr.setStyleSheet("font-weight: bold; font-size: 12px;")
        r_layout.addWidget(lbl_cap_hdr)

        self.lbl_cap_diff = QLabel("")
        self.lbl_cap_diff.setWordWrap(True)
        self.lbl_cap_diff.setStyleSheet(
            f"background-color: #18181c; border: 1px solid {BORDER_COLOR}; "
            "border-radius: 4px; padding: 6px 8px; font-size: 12px;"
        )
        r_layout.addWidget(self.lbl_cap_diff)

        lbl_rat_hdr = QLabel("RATIONALE.md (Peer-Authored — Plain Text):")
        lbl_rat_hdr.setStyleSheet("font-weight: bold; font-size: 12px;")
        r_layout.addWidget(lbl_rat_hdr)

        self.txt_rationale = QPlainTextEdit()
        self.txt_rationale.setReadOnly(True)
        self.txt_rationale.setMinimumHeight(110)
        r_layout.addWidget(self.txt_rationale, 1)

        lbl_val_hdr = QLabel("VALIDATION_REPORT.json Test Summary:")
        lbl_val_hdr.setStyleSheet("font-weight: bold; font-size: 12px;")
        r_layout.addWidget(lbl_val_hdr)

        self.txt_validation = QPlainTextEdit()
        self.txt_validation.setReadOnly(True)
        self.txt_validation.setMinimumHeight(90)
        r_layout.addWidget(self.txt_validation, 1)

        # Target tier selector
        tier_row = QHBoxLayout()
        lbl_target = QLabel("Adopt into:")
        lbl_target.setStyleSheet("font-weight: bold;")
        tier_row.addWidget(lbl_target)

        self.tier_group = QButtonGroup(self)
        self.rb_tier2 = QRadioButton(f"Active Agent Tier 2 ({self.agent_name})")
        self.rb_tier1 = QRadioButton("Tier 1 (Host-Shared)")
        self.rb_tier2.setChecked(True)
        self.tier_group.addButton(self.rb_tier2)
        self.tier_group.addButton(self.rb_tier1)
        self.rb_tier2.toggled.connect(self._refresh_selected_preview)
        self.rb_tier1.toggled.connect(self._refresh_selected_preview)
        tier_row.addWidget(self.rb_tier2)
        tier_row.addWidget(self.rb_tier1)
        tier_row.addStretch()
        r_layout.addLayout(tier_row)

        splitter.addWidget(right_box)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 2)
        layout.addWidget(splitter, 1)

        footer = QHBoxLayout()
        self.lbl_status = QLabel("")
        self.lbl_status.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 12px;")
        footer.addWidget(self.lbl_status, 1)

        self.btn_close = QPushButton("Close")
        self.btn_close.clicked.connect(self.reject)
        footer.addWidget(self.btn_close)

        self.btn_adopt = QPushButton("Adopt Engram...")
        self.btn_adopt.setEnabled(False)
        self.btn_adopt.setStyleSheet(
            f"background-color: {PRIMARY_ACCENT_COLOR}; border-color: {PRIMARY_ACCENT_COLOR}; font-weight: bold;"
        )
        self.btn_adopt.clicked.connect(self._on_adopt_clicked)
        footer.addWidget(self.btn_adopt)

        layout.addLayout(footer)

    def selected_tier(self) -> EngramTier:
        if self.rb_tier1.isChecked():
            return EngramTier.HOST_SHARED
        return EngramTier.AGENT_PRIVATE

    def refresh_bundles(self) -> None:
        self.bundle_list.clear()
        self.bundles = []
        self.selected_info = None

        commons_dir = self.engram_manager.commons_dir
        oap_files: List[str] = []
        if commons_dir and os.path.isdir(commons_dir):
            try:
                for entry in sorted(os.scandir(commons_dir), key=lambda e: e.name):
                    if entry.is_file(follow_symlinks=False) and entry.name.endswith(".oap"):
                        oap_files.append(entry.path)
            except OSError:
                oap_files = []

        resolved_map = self.engram_manager.resolve_for_agent(
            self.agent_id,
            include_disabled=True,
            require_tier1_opt_in=True,
        )

        for fpath in oap_files:
            preview = inspect_oap_archive(fpath)
            eid = preview.get("engram_id", "")
            existing = resolved_map.get(eid) if eid else None
            detailed = inspect_commons_archive(
                fpath,
                existing_resolved=existing,
                governance=self.engram_manager.governance,
                agent_id=self.agent_id,
                settings_manager=self.settings_manager,
                target_tier=self.selected_tier(),
            )
            self.bundles.append(detailed)
            if detailed.get("valid"):
                label = f"{detailed['engram_id']} v{detailed['version']}\n{detailed['filename']}"
            else:
                label = f"[Invalid] {detailed['filename']}"
            item = QListWidgetItem(label)
            item.setData(Qt.UserRole, detailed["archive_path"])
            self.bundle_list.addItem(item)

        if self.bundles:
            self.bundle_list.setCurrentRow(0)
            self.lbl_status.setText(f"{len(self.bundles)} peer bundle(s) found in engram_commons/.")
        else:
            self.lbl_bundle_title.setText("No peer .oap bundles in engram_commons/")
            self.lbl_verify_status.setText("Agents can export Tier 2 Engrams to engram_commons/ for review.")
            self.lbl_cap_diff.setText("—")
            self.txt_rationale.setPlainText("")
            self.txt_validation.setPlainText("")
            self.btn_adopt.setEnabled(False)
            self.lbl_status.setText("engram_commons/ is currently empty.")

    def _on_bundle_selected(self, row: int) -> None:
        if row < 0 or row >= len(self.bundles):
            self.selected_info = None
            self.btn_adopt.setEnabled(False)
            return
        self.selected_info = self.bundles[row]
        self._render_selected_info(self.selected_info)

    def _refresh_selected_preview(self) -> None:
        row = self.bundle_list.currentRow()
        if row < 0 or row >= len(self.bundles):
            return
        fpath = self.bundles[row]["archive_path"]
        resolved_map = self.engram_manager.resolve_for_agent(
            self.agent_id,
            include_disabled=True,
            require_tier1_opt_in=True,
        )
        eid = self.bundles[row].get("engram_id", "")
        detailed = inspect_commons_archive(
            fpath,
            existing_resolved=resolved_map.get(eid) if eid else None,
            governance=self.engram_manager.governance,
            agent_id=self.agent_id,
            settings_manager=self.settings_manager,
            target_tier=self.selected_tier(),
        )
        self.bundles[row] = detailed
        self.selected_info = detailed
        self._render_selected_info(detailed)

    def _render_selected_info(self, info: Dict[str, Any]) -> None:
        if not info.get("valid"):
            self.lbl_bundle_title.setText(f"Invalid Archive: {info.get('filename', '')}")
            self.lbl_verify_status.setText(f"✕ Verification failed: {info.get('error', 'Invalid .oap')}")
            self.lbl_verify_status.setStyleSheet("color: #ef9a9a; font-weight: bold;")
            self.lbl_cap_diff.setText("Cannot evaluate capabilities for an invalid archive.")
            self.txt_rationale.setPlainText(info.get("rationale_text", ""))
            self.txt_validation.setPlainText(info.get("validation_summary", ""))
            self.btn_adopt.setEnabled(False)
            return

        eid = info.get("engram_id", "unknown")
        ver = info.get("version", "0.0.0")
        trust = info.get("trust_tier", "")
        author = info.get("author_uid") or "unspecified"
        active_pillars = [k for k, v in (info.get("pillars") or {}).items() if v]
        pillar_str = ", ".join(active_pillars) if active_pillars else "none"

        self.lbl_bundle_title.setText(f"{eid} v{ver}  ({trust})")
        self.lbl_verify_status.setText(
            f"✓ SHA-256 Verified · Author: {author} · Pillars: {pillar_str} · {info.get('file_count', 0)} files"
        )
        self.lbl_verify_status.setStyleSheet("color: #81c784; font-weight: bold;")

        diff = info.get("capability_diff") or {}
        added = diff.get("added") or []
        removed = diff.get("removed") or []
        unchanged = diff.get("unchanged") or []
        elevated = diff.get("elevated") or []

        diff_lines: List[str] = []
        if added:
            diff_lines.append("+ Added: " + ", ".join(added))
        if removed:
            diff_lines.append("- Removed: " + ", ".join(removed))
        if unchanged:
            diff_lines.append("= Unchanged: " + ", ".join(unchanged))
        if not diff_lines:
            diff_lines.append("No capabilities requested.")
        if elevated:
            diff_lines.append("⚠ Explicit opt-in capabilities: " + ", ".join(elevated))

        cap_check = info.get("capability_check") or {"allowed": True, "reason": ""}
        if not cap_check.get("allowed", True):
            diff_lines.append(f"✕ Policy blocked: {cap_check.get('reason', '')}")

        self.lbl_cap_diff.setText("\n".join(diff_lines))

        rationale = info.get("rationale_text") or ""
        self.txt_rationale.setPlainText(
            rationale if rationale.strip() else "[No RATIONALE.md found in archive]"
        )
        self.txt_validation.setPlainText(info.get("validation_summary") or "")

        can_adopt = bool(
            info.get("valid")
            and info.get("core_compatible", True)
            and cap_check.get("allowed", True)
        )
        self.btn_adopt.setEnabled(can_adopt)

    def _confirm_adoption(self, info: Dict[str, Any], target_tier: EngramTier) -> bool:
        """Prompts for explicit human confirmation before installing a peer .oap archive."""
        eid = info.get("engram_id", "unknown")
        ver = info.get("version", "")
        caps = ", ".join(info.get("required_capabilities", [])) or "none"
        target_desc = (
            f"Tier 2 (Private to '{self.agent_name}')"
            if target_tier == EngramTier.AGENT_PRIVATE
            else "Tier 1 (Host-Shared — opt-in per agent)"
        )
        reply = QMessageBox.question(
            self,
            "Confirm Cross-Agent Engram Adoption",
            (
                f"Adopt peer Engram '{eid}' (v{ver}) into {target_desc}?\n\n"
                f"Requested capabilities: {caps}\n\n"
                "Peer Engrams execute in-process Python under cooperative-fault isolation. "
                "Confirm only after reviewing RATIONALE.md, the capability diff, and test summary."
            ),
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        return reply == QMessageBox.Yes

    def _on_adopt_clicked(self) -> None:
        if not self.selected_info or not self.selected_info.get("valid"):
            return

        target_tier = self.selected_tier()
        if not self._confirm_adoption(self.selected_info, target_tier):
            self.lbl_status.setText("Adoption cancelled — no changes were made.")
            return

        archive_path = self.selected_info["archive_path"]
        try:
            resolved = self.engram_manager.install_oap(
                archive_path,
                tier=target_tier,
                agent_id=self.agent_id,
                actor="human",
                settings_manager=self.settings_manager,
                enable_for_agent=True,
            )
        except (EngramGovernanceError, EngramCapabilityError, OapValidationError, EngramError) as exc:
            self.lbl_status.setText(f"Adoption failed: {exc}")
            QMessageBox.warning(self, "Engram Adoption Failed", str(exc))
            return
        except Exception as exc:
            self.lbl_status.setText(f"Adoption error: {exc}")
            QMessageBox.critical(self, "Engram Adoption Error", str(exc))
            return

        self.adopted_engram = resolved
        self.lbl_status.setText(
            f"Adopted '{resolved.engram_id}' v{resolved.version} into {format_tier_label(resolved.tier)}."
        )
        self.engram_adopted.emit(resolved)
        self.accept()


# ---------------------------------------------------------------------------
# Engram Card Widget (Credit-Card Landscape Layout & Green Active Paradigm)
# ---------------------------------------------------------------------------
class EngramCardWidget(QFrame):
    """Compact credit-card-proportioned dark card representing one resolved Engram."""

    toggle_requested = Signal(str, bool)
    reset_quarantine_requested = Signal(str)
    review_diff_requested = Signal(str)
    export_oap_requested = Signal(str)
    export_commons_requested = Signal(str)

    def __init__(
        self,
        resolved: ResolvedEngram,
        *,
        quarantine_record: Optional[Dict[str, Any]] = None,
        drift_report: Optional[UpstreamDriftReport] = None,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.resolved = resolved
        self.engram_id = resolved.engram_id
        self.quarantine_record = quarantine_record
        self.drift_report = drift_report
        self.capability_pills: List[QLabel] = []

        self.type_keys: List[str] = get_engram_type_keys(resolved)
        self.primary_type: str = self.type_keys[0] if self.type_keys else "other"
        self.is_active: bool = bool(resolved.system_protected or resolved.enabled) and not bool(
            resolved.quarantined
        )
        self.is_toggleable: bool = not bool(resolved.system_protected) and not bool(resolved.quarantined)
        self._full_description: str = str(resolved.manifest.get("description") or "").strip()

        self.setObjectName("engramCard")
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.setMinimumWidth(MIN_CARD_WIDTH)
        self.setMaximumWidth(MAX_CARD_WIDTH)
        self.setMinimumHeight(MIN_CARD_HEIGHT)
        self.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Minimum)

        if self.is_toggleable:
            self.setCursor(Qt.PointingHandCursor)
            self.setFocusPolicy(Qt.StrongFocus)
            self.setToolTip(
                "Click to disable this Engram for the active agent."
                if self.is_active
                else "Click to enable this Engram for the active agent."
            )
        else:
            self.setCursor(Qt.ArrowCursor)
            self.setFocusPolicy(Qt.NoFocus)
            if self.resolved.system_protected:
                self.setToolTip("System-protected Tier 0 Engrams cannot be disabled.")
            elif self.resolved.quarantined:
                self.setToolTip("Quarantined Engram — reset quarantine before re-enabling.")

        self._build_ui()

    def _build_ui(self) -> None:
        has_drift = self.drift_report is not None and self.drift_report.is_upstream_newer

        # Governance alert border precedence:
        # Quarantined (red) > Fork Drift when enabled (amber) > Active (green) > Inactive (muted)
        hover_bg = ""
        hover_border = ""
        if self.resolved.quarantined:
            border = "#a12924"
            bg = "#271b1b"
        elif self.is_active and has_drift:
            border = "#8a6220"
            bg = BG_CARD
            hover_bg = "#292929"
            hover_border = "#b7791f"
        elif self.is_active:
            border = "#2e7d32"
            bg = BG_CARD
            hover_bg = "#292929"
            hover_border = "#3d9a42"
        else:
            border = "#333333"
            bg = "#202020"
            hover_bg = "#272727"
            hover_border = "#4a4a4a"

        hover_css = ""
        if self.is_toggleable and hover_bg and hover_border:
            hover_css = f"""
                QFrame#engramCard:hover {{
                    background-color: {hover_bg};
                    border: 1px solid {hover_border};
                }}
            """

        self.setStyleSheet(f"""
            QFrame#engramCard {{
                background-color: {bg};
                border: 1px solid {border};
                border-radius: 7px;
            }}
            {hover_css}
            QLabel {{
                background-color: transparent;
                color: {TEXT_PRIMARY};
            }}
        """)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 10, 12, 10)
        layout.setSpacing(6)

        # 1. Top Row: Prominent Engram Type badge (left) + Active/Quarantined pill (right)
        top_row = QHBoxLayout()
        top_row.setSpacing(6)

        type_bg, type_border, type_fg = get_engram_type_palette(self.primary_type)
        primary_label = format_engram_type_label(self.primary_type, plural=False)
        if len(self.type_keys) > 1:
            extra_count = len(self.type_keys) - 1
            type_badge_text = f"{primary_label} +{extra_count}"
            all_type_labels = ", ".join(
                format_engram_type_label(k, plural=False) for k in self.type_keys
            )
            type_tooltip = f"Engram Types: {all_type_labels}"
        else:
            type_badge_text = primary_label
            type_tooltip = f"Engram Type: {primary_label}"

        self.badge_type = _make_pill(
            type_badge_text,
            bg=type_bg,
            border=type_border,
            fg=type_fg,
            tooltip=type_tooltip,
            object_name="typeBadge",
            padding="2px 8px",
            font_size="11px",
        )
        top_row.addWidget(self.badge_type, 0, Qt.AlignVCenter)
        top_row.addStretch(1)

        self.badge_active: Optional[QLabel] = None
        self.badge_quarantined: Optional[QLabel] = None
        if self.resolved.quarantined:
            self.badge_quarantined = _make_pill(
                "⚠ Quarantined",
                bg="#4a1818",
                border="#c62828",
                fg="#ffcdd2",
                tooltip="Auto-quarantined after repeated faults. Inspect diagnostic summary below.",
                object_name="quarantinedBadge",
                padding="2px 8px",
                font_size="11px",
            )
            top_row.addWidget(self.badge_quarantined, 0, Qt.AlignVCenter)
        elif self.is_active:
            self.badge_active = _make_pill(
                "✓ Active",
                bg="#1b3820",
                border="#2e7d32",
                fg="#81c784",
                tooltip=(
                    "Core system-protected Engram (always active)."
                    if self.resolved.system_protected
                    else "Enabled for the active agent — click card to disable."
                ),
                object_name="activeBadge",
                padding="2px 8px",
                font_size="11px",
            )
            top_row.addWidget(self.badge_active, 0, Qt.AlignVCenter)
        else:
            self.badge_active = _make_pill(
                "Inactive",
                bg="#262626",
                border="#444444",
                fg="#888888",
                tooltip="Disabled for the active agent — click card to enable.",
                object_name="activeBadge",
                padding="2px 8px",
                font_size="11px",
            )
            top_row.addWidget(self.badge_active, 0, Qt.AlignVCenter)

        layout.addLayout(top_row)

        # 2. Identity Block: Bold display_name + monospace engram_id · vX.Y.Z
        identity_col = QVBoxLayout()
        identity_col.setContentsMargins(0, 0, 0, 0)
        identity_col.setSpacing(1)

        display_name = str(self.resolved.manifest.get("display_name") or "").strip()
        title_str = display_name if display_name else self.resolved.engram_id
        self.lbl_name = QLabel(title_str)
        self.lbl_name.setWordWrap(True)
        self.lbl_name.setStyleSheet(
            f"font-size: 14px; font-weight: bold; color: {'#FFFFFF' if self.is_active or self.resolved.quarantined else '#CCCCCC'};"
        )
        identity_col.addWidget(self.lbl_name)

        id_ver_text = f"{self.resolved.engram_id} · v{self.resolved.version}"
        self.lbl_id_ver = QLabel(id_ver_text)
        self.lbl_id_ver.setStyleSheet(
            f"font-family: '{CHAT_MONO_FONT_FAMILY}', monospace; font-size: 11px; color: {TEXT_MUTED};"
        )
        if self.resolved.forked_from_version:
            fork_tip = f"Forked from v{self.resolved.forked_from_version}"
            if has_drift and self.drift_report is not None:
                fork_tip += f" (upstream v{self.drift_report.upstream_version})"
            self.lbl_id_ver.setToolTip(fork_tip)
        identity_col.addWidget(self.lbl_id_ver)

        layout.addLayout(identity_col)

        # 3. Compact 2-line max description (elided if >2 lines, full text in tooltip)
        self.lbl_description: Optional[QLabel] = None
        if self._full_description:
            self.lbl_description = QLabel("")
            self.lbl_description.setObjectName("engramDescriptionLabel")
            self.lbl_description.setWordWrap(True)
            self.lbl_description.setStyleSheet(f"color: {TEXT_SECONDARY}; font-size: 11.5px;")
            self.lbl_description.setToolTip(self._full_description)
            self._update_description_elide()
            layout.addWidget(self.lbl_description)

        # 4. Governance & Metadata Row: compact Tier, Trust, optional System Protected / Drift
        meta_row = QHBoxLayout()
        meta_row.setSpacing(5)

        if self.resolved.tier == EngramTier.SYSTEM:
            tier_bg, tier_border, tier_fg = "#1d2c3b", "#3b6c9c", "#90caf9"
        elif self.resolved.tier == EngramTier.HOST_SHARED:
            # Cyan-slate tint avoids green colour collision with Active badge/border
            tier_bg, tier_border, tier_fg = "#1d2e33", "#3b6e7a", "#80cbc4"
        else:
            tier_bg, tier_border, tier_fg = "#2c203b", "#7e57c2", "#ce93d8"

        self.badge_tier = _make_pill(
            format_compact_tier_label(self.resolved.tier),
            bg=tier_bg,
            border=tier_border,
            fg=tier_fg,
            tooltip=format_tier_label(self.resolved.tier),
            object_name="tierBadge",
            padding="1px 6px",
            font_size="10.5px",
        )
        meta_row.addWidget(self.badge_tier)

        trust_val = self.resolved.trust_tier or "unknown"
        self.badge_trust = _make_pill(
            trust_val,
            bg="#2b2b30",
            border="#4a4a52",
            fg=TEXT_SECONDARY,
            tooltip=f"Trust tier: {trust_val}",
            object_name="trustBadge",
            padding="1px 6px",
            font_size="10.5px",
        )
        meta_row.addWidget(self.badge_trust)
        meta_row.addStretch(1)
        layout.addLayout(meta_row)

        # Optional Governance Sub-Row (wraps cleanly without crowding Tier/Trust)
        self.badge_protected: Optional[QLabel] = None
        self.badge_drift: Optional[QLabel] = None
        if self.resolved.system_protected or has_drift:
            gov_row = QHBoxLayout()
            gov_row.setSpacing(5)
            if self.resolved.system_protected:
                self.badge_protected = _make_pill(
                    "🔒 System Protected",
                    bg="#2f2a1d",
                    border="#8f7432",
                    fg=SECONDARY_ACCENT_COLOR,
                    tooltip="Core system-protected Engram cannot be disabled, shadowed, or removed.",
                    object_name="protectedBadge",
                    padding="1px 6px",
                    font_size="10.5px",
                )
                gov_row.addWidget(self.badge_protected)
            if has_drift and self.drift_report is not None:
                self.badge_drift = _make_pill(
                    "⚠ Upstream updated — review diff",
                    bg="#422f12",
                    border="#b7791f",
                    fg="#ffd54f",
                    tooltip=(
                        f"Forked from v{self.drift_report.forked_from_version}; "
                        f"upstream {format_tier_label(self.drift_report.upstream_tier)} is now "
                        f"v{self.drift_report.upstream_version}."
                    ),
                    object_name="driftBadge",
                    padding="1px 6px",
                    font_size="10.5px",
                )
                gov_row.addWidget(self.badge_drift)
            gov_row.addStretch(1)
            layout.addLayout(gov_row)

        # 5. Capabilities Row: up to 3 pills inline + '+N' overflow pill with full tooltip
        caps_row = QHBoxLayout()
        caps_row.setSpacing(4)

        caps = list(self.resolved.required_capabilities)
        if caps:
            visible_caps = caps[:3]
            overflow_caps = caps[3:]
            for cap in visible_caps:
                if cap in EXPLICIT_OPT_IN_CAPABILITIES:
                    pill = _make_pill(
                        cap,
                        bg="#3a2817",
                        border="#8c5a2b",
                        fg="#ffcc80",
                        tooltip=f"Explicit human opt-in capability: {cap}",
                        object_name=f"capPill_{cap}",
                        padding="1px 6px",
                        font_size="10.5px",
                    )
                else:
                    pill = _make_pill(
                        cap,
                        bg="#232930",
                        border="#3c4854",
                        fg="#cfd8dc",
                        tooltip=f"Default-on capability: {cap}",
                        object_name=f"capPill_{cap}",
                        padding="1px 6px",
                        font_size="10.5px",
                    )
                self.capability_pills.append(pill)
                caps_row.addWidget(pill)

            if overflow_caps:
                has_elevated_overflow = any(c in EXPLICIT_OPT_IN_CAPABILITIES for c in overflow_caps)
                ov_pill = _make_pill(
                    f"+{len(overflow_caps)}",
                    bg="#3a2817" if has_elevated_overflow else "#232930",
                    border="#8c5a2b" if has_elevated_overflow else "#3c4854",
                    fg="#ffcc80" if has_elevated_overflow else TEXT_SECONDARY,
                    tooltip="All capabilities: " + ", ".join(caps),
                    object_name="capPill_overflow",
                    padding="1px 6px",
                    font_size="10.5px",
                )
                self.capability_pills.append(ov_pill)
                caps_row.addWidget(ov_pill)
        else:
            none_pill = _make_pill(
                "none",
                bg="#222222",
                border="#383838",
                fg=TEXT_MUTED,
                tooltip="No capabilities requested",
                object_name="capPill_none",
                padding="1px 6px",
                font_size="10.5px",
            )
            self.capability_pills.append(none_pill)
            caps_row.addWidget(none_pill)

        caps_row.addStretch(1)
        layout.addLayout(caps_row)

        layout.addStretch(1)

        # 6. Conditional Footer: Quarantine diagnostics + Reset Quarantine and/or action buttons
        self.quarantine_box: Optional[QFrame] = None
        self.lbl_quarantine_summary: Optional[QLabel] = None
        self.btn_reset_quarantine: Optional[QPushButton] = None
        if self.resolved.quarantined:
            self.quarantine_box = QFrame()
            self.quarantine_box.setObjectName("quarantineBox")
            self.quarantine_box.setStyleSheet(
                "QFrame#quarantineBox { "
                "background-color: #1f1212; "
                "border: 1px solid #7f2323; "
                "border-radius: 5px; "
                "}"
            )
            q_layout = QVBoxLayout(self.quarantine_box)
            q_layout.setContentsMargins(8, 7, 8, 7)
            q_layout.setSpacing(6)

            summary_text = format_quarantine_summary(
                self.quarantine_record,
                fallback_reason=self.resolved.quarantine_reason,
            )
            self.lbl_quarantine_summary = QLabel(summary_text)
            self.lbl_quarantine_summary.setObjectName("quarantineSummaryLabel")
            self.lbl_quarantine_summary.setWordWrap(True)
            self.lbl_quarantine_summary.setTextInteractionFlags(Qt.TextSelectableByMouse)
            self.lbl_quarantine_summary.setStyleSheet(
                f"color: #ffcdd2; font-family: '{CHAT_MONO_FONT_FAMILY}', monospace; font-size: 10.5px;"
            )
            q_layout.addWidget(self.lbl_quarantine_summary)

            q_btn_row = QHBoxLayout()
            q_btn_row.addStretch(1)
            self.btn_reset_quarantine = QPushButton("Reset Quarantine")
            self.btn_reset_quarantine.setObjectName("btnResetQuarantine")
            self.btn_reset_quarantine.setCursor(Qt.PointingHandCursor)
            self.btn_reset_quarantine.setStyleSheet(
                "QPushButton { background-color: #5e2424; border: 1px solid #a12924; "
                "color: #FFFFFF; border-radius: 4px; padding: 4px 10px; font-size: 11px; font-weight: bold; } "
                "QPushButton:hover { background-color: #7c2d2d; }"
            )
            self.btn_reset_quarantine.clicked.connect(
                lambda checked=False: self.reset_quarantine_requested.emit(self.engram_id)
            )
            q_btn_row.addWidget(self.btn_reset_quarantine)
            q_layout.addLayout(q_btn_row)
            layout.addWidget(self.quarantine_box)

        self.btn_review_diff: Optional[QPushButton] = None
        self.btn_export_oap: Optional[QPushButton] = None
        self.btn_export_commons: Optional[QPushButton] = None

        is_tier2 = self.resolved.tier == EngramTier.AGENT_PRIVATE
        if has_drift or is_tier2:
            small_btn_css = (
                "QPushButton { background-color: #333333; color: #EEEEEE; border: 1px solid #555555; "
                "border-radius: 4px; padding: 3px 8px; font-size: 11px; } "
                "QPushButton:hover { background-color: #444444; color: #FFFFFF; border-color: #777777; }"
            )

            if has_drift:
                drift_btn_row = QHBoxLayout()
                drift_btn_row.setSpacing(6)
                drift_btn_row.addStretch(1)
                self.btn_review_diff = QPushButton("Review Diff")
                self.btn_review_diff.setObjectName("btnReviewDiff")
                self.btn_review_diff.setCursor(Qt.PointingHandCursor)
                self.btn_review_diff.setStyleSheet(
                    "QPushButton { background-color: #422f12; color: #ffd54f; border: 1px solid #b7791f; "
                    "border-radius: 4px; padding: 3px 9px; font-size: 11px; font-weight: bold; } "
                    "QPushButton:hover { background-color: #5a4018; }"
                )
                self.btn_review_diff.clicked.connect(
                    lambda checked=False: self.review_diff_requested.emit(self.engram_id)
                )
                drift_btn_row.addWidget(self.btn_review_diff)
                layout.addLayout(drift_btn_row)

            if is_tier2:
                export_row = QHBoxLayout()
                export_row.setSpacing(6)
                export_row.addStretch(1)

                self.btn_export_oap = QPushButton("Export .oap...")
                self.btn_export_oap.setObjectName("btnExportOap")
                self.btn_export_oap.setCursor(Qt.PointingHandCursor)
                self.btn_export_oap.setStyleSheet(small_btn_css)
                self.btn_export_oap.clicked.connect(
                    lambda checked=False: self.export_oap_requested.emit(self.engram_id)
                )
                export_row.addWidget(self.btn_export_oap)

                self.btn_export_commons = QPushButton("Share to Commons")
                self.btn_export_commons.setObjectName("btnExportCommons")
                self.btn_export_commons.setCursor(Qt.PointingHandCursor)
                self.btn_export_commons.setStyleSheet(small_btn_css)
                self.btn_export_commons.clicked.connect(
                    lambda checked=False: self.export_commons_requested.emit(self.engram_id)
                )
                export_row.addWidget(self.btn_export_commons)

                layout.addLayout(export_row)

    def _update_description_elide(self) -> None:
        if self.lbl_description is None or not self._full_description:
            return
        inner_w = max(MIN_CARD_WIDTH, self.width()) - 28
        elided = _elide_multiline(self._full_description, self.lbl_description.font(), inner_w, max_lines=2)
        if self.lbl_description.text() != elided:
            self.lbl_description.setText(elided)

    def toggle(self) -> bool:
        """Emits a toggle request when the card is toggleable; no-op for protected/quarantined cards."""
        if not self.is_toggleable:
            return False
        self.toggle_requested.emit(self.engram_id, not self.is_active)
        return True

    def _is_interactive_child(self, widget: Optional[QWidget]) -> bool:
        cur = widget
        while cur is not None and cur is not self:
            if isinstance(cur, QPushButton):
                return True
            if self.quarantine_box is not None and cur is self.quarantine_box:
                return True
            if isinstance(cur, QLabel) and bool(cur.textInteractionFlags() & Qt.TextSelectableByMouse):
                return True
            cur = cur.parentWidget()
        return False

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.LeftButton and self.is_toggleable:
            pos = event.position().toPoint() if hasattr(event, "position") else event.pos()
            child = self.childAt(pos)
            if not self._is_interactive_child(child):
                self.toggle()
                event.accept()
                return
        super().mousePressEvent(event)

    def keyPressEvent(self, event) -> None:
        if self.is_toggleable and event.key() in (Qt.Key_Return, Qt.Key_Enter, Qt.Key_Space):
            self.toggle()
            event.accept()
            return
        super().keyPressEvent(event)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._update_description_elide()


# ---------------------------------------------------------------------------
# Main Panel: EngramManagerPanel
# ---------------------------------------------------------------------------
class EngramManagerPanel(QWidget):
    """Per-agent offline-first Local Engram Manager panel."""

    close_requested = Signal()
    engrams_changed = Signal(str)  # Emits agent_id when state or installed Engrams change

    def __init__(
        self,
        agent_manager: Optional[Any] = None,
        engram_manager: Optional[EngramManager] = None,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("engramManagerPanel")
        self.agent_manager = agent_manager
        self.engram_manager = engram_manager or EngramManager()
        self.agent_id: Optional[str] = None
        self._resolved: Dict[str, ResolvedEngram] = {}
        self._drift_map: Dict[str, UpstreamDriftReport] = {}
        self._agent_state: Dict[str, Any] = {}
        self.cards: Dict[str, EngramCardWidget] = {}
        self._ordered_cards: List[EngramCardWidget] = []
        self._empty_label: Optional[QLabel] = None
        self.current_column_count: int = 1
        self._current_card_width: int = MIN_CARD_WIDTH

        self._build_ui()

    def _build_ui(self) -> None:
        self.setStyleSheet(f"""
            EngramManagerPanel, QWidget#engramManagerPanel {{
                background-color: {BG_DARK};
                color: {TEXT_PRIMARY};
                font-size: 13px;
            }}
            QLabel {{
                background-color: transparent;
                color: {TEXT_PRIMARY};
            }}
            QLineEdit {{
                background-color: {BG_INPUT};
                color: #FFFFFF;
                border: 1px solid {BORDER_INPUT};
                border-radius: 5px;
                padding: 6px 10px;
            }}
            QLineEdit:focus {{
                border: 1px solid {PRIMARY_ACCENT_COLOR};
            }}
            QPushButton {{
                background-color: {BG_BUTTON};
                color: #FFFFFF;
                border: 1px solid {BORDER_BUTTON};
                border-radius: 5px;
                padding: 6px 12px;
            }}
            QPushButton:hover {{
                background-color: {BG_BUTTON_HOVER};
                border-color: #888888;
            }}
            QPushButton#panelCloseBtn {{
                background-color: transparent;
                color: #AAAAAA;
                border: none;
                font-size: 18px;
                font-weight: bold;
                padding: 0px;
                margin: 0px;
                border-radius: 15px;
                font-family: 'Ubuntu', 'DejaVu Sans', 'Noto Sans Symbols', 'Noto Sans Symbols2', 'FreeSans', sans-serif;
            }}
            QPushButton#panelCloseBtn:hover {{
                color: #FFFFFF;
                background-color: #383838;
            }}
            QTabBar#engramTypeTabBar {{
                background-color: transparent;
                border: none;
                border-bottom: 1px solid #2e2e2e;
            }}
            QTabBar#engramTypeTabBar::tab {{
                background-color: transparent;
                color: {TEXT_MUTED};
                border: none;
                border-bottom: 2px solid transparent;
                padding: 7px 12px;
                margin-right: 4px;
                font-size: 12.5px;
                font-weight: 500;
            }}
            QTabBar#engramTypeTabBar::tab:hover {{
                color: {TEXT_PRIMARY};
                background-color: #242428;
                border-top-left-radius: 5px;
                border-top-right-radius: 5px;
            }}
            QTabBar#engramTypeTabBar::tab:selected {{
                color: #FFFFFF;
                font-weight: bold;
                background-color: #252022;
                border-top-left-radius: 5px;
                border-top-right-radius: 5px;
                border-bottom: 2px solid {PRIMARY_ACCENT_COLOR};
            }}
            QScrollArea, QScrollArea > QWidget > QWidget {{
                background-color: transparent;
                border: none;
            }}
            {MODERN_SCROLLBAR_STYLE}
        """)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(30, 20, 30, 18)
        layout.setSpacing(10)

        # Header Row
        header_row = QHBoxLayout()
        header_text_col = QVBoxLayout()
        header_text_col.setSpacing(2)

        self.lbl_title = QLabel("Engram Manager")
        self.lbl_title.setStyleSheet("font-size: 22px; font-weight: bold; color: #FFFFFF;")
        header_text_col.addWidget(self.lbl_title)

        self.lbl_agent_scope = QLabel("No active agent selected")
        self.lbl_agent_scope.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 13px;")
        header_text_col.addWidget(self.lbl_agent_scope)

        header_row.addLayout(header_text_col, 1)

        self.btn_close = QPushButton("✕")
        self.btn_close.setObjectName("panelCloseBtn")
        self.btn_close.setFixedSize(30, 30)
        self.btn_close.setCursor(Qt.PointingHandCursor)
        self.btn_close.clicked.connect(self.close_requested.emit)
        header_row.addWidget(self.btn_close, 0, Qt.AlignTop)
        layout.addLayout(header_row)

        # Toolbar Row: Search, Import .oap, Peer Commons, Refresh
        toolbar = QHBoxLayout()
        toolbar.setSpacing(8)

        self.txt_search = QLineEdit()
        self.txt_search.setPlaceholderText("Filter by name, ID, type, tier, or capability...")
        self.txt_search.textChanged.connect(self._rebuild_visible_cards)
        toolbar.addWidget(self.txt_search, 1)

        self.btn_import_oap = QPushButton("Import .oap...")
        self.btn_import_oap.setCursor(Qt.PointingHandCursor)
        self.btn_import_oap.clicked.connect(lambda checked=False: self.open_import_oap_dialog())
        toolbar.addWidget(self.btn_import_oap)

        self.btn_peer_commons = QPushButton("Peer Commons...")
        self.btn_peer_commons.setCursor(Qt.PointingHandCursor)
        self.btn_peer_commons.clicked.connect(lambda checked=False: self.open_peer_commons_dialog())
        toolbar.addWidget(self.btn_peer_commons)

        self.btn_refresh = QPushButton("Refresh")
        self.btn_refresh.setCursor(Qt.PointingHandCursor)
        self.btn_refresh.clicked.connect(self.refresh)
        toolbar.addWidget(self.btn_refresh)

        layout.addLayout(toolbar)

        # Horizontal Engram Type Filter Tab Bar (between toolbar and card grid)
        self.type_tab_bar = QTabBar()
        self.type_tab_bar.setObjectName("engramTypeTabBar")
        self.type_tab_bar.setExpanding(False)
        self.type_tab_bar.setDrawBase(False)
        self.type_tab_bar.setUsesScrollButtons(True)
        self.type_tab_bar.setElideMode(Qt.ElideNone)
        self.type_tab_bar.setCursor(Qt.PointingHandCursor)
        self.type_tab_bar.currentChanged.connect(self._rebuild_visible_cards)
        layout.addWidget(self.type_tab_bar)

        # Scroll Area for Responsive Multi-Column Engram Card Grid
        self.scroll_area = QScrollArea()
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setFrameShape(QFrame.NoFrame)
        self.scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.scroll_area.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)

        self.cards_container = QWidget()
        self.cards_layout = QGridLayout(self.cards_container)
        self.cards_layout.setContentsMargins(0, 4, 4, 4)
        self.cards_layout.setHorizontalSpacing(GRID_SPACING)
        self.cards_layout.setVerticalSpacing(GRID_SPACING)
        self.cards_layout.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        self.scroll_area.setWidget(self.cards_container)
        self.scroll_area.viewport().installEventFilter(self)
        layout.addWidget(self.scroll_area, 1)

        # Status Footer
        footer_row = QHBoxLayout()
        self.lbl_status = QLabel("Offline-first local Engram governance.")
        self.lbl_status.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 12px;")
        footer_row.addWidget(self.lbl_status, 1)

        self.btn_done = QPushButton("Done")
        self.btn_done.setMinimumWidth(90)
        self.btn_done.setCursor(Qt.PointingHandCursor)
        self.btn_done.clicked.connect(self.close_requested.emit)
        footer_row.addWidget(self.btn_done)
        layout.addLayout(footer_row)

        self._rebuild_type_tabs()

    # ------------------------------------------------------------------
    # Context Helpers
    # ------------------------------------------------------------------
    def _get_agent_display_name(self, agent_id: Optional[str]) -> str:
        if not agent_id:
            return "Unknown Agent"
        if self.agent_manager is not None and hasattr(self.agent_manager, "get_agent_name"):
            try:
                name = self.agent_manager.get_agent_name(agent_id)
                if name:
                    return str(name)
            except Exception:
                pass
        return str(agent_id)

    def _get_active_settings_manager(self) -> Optional[Any]:
        if not self.agent_id or self.agent_manager is None:
            return None
        try:
            orch = self.agent_manager.get_orchestrator(self.agent_id)
            return getattr(orch, "settings_manager", None) if orch is not None else None
        except Exception:
            return None

    def _count_commons_bundles(self) -> int:
        cdir = self.engram_manager.commons_dir
        if not cdir or not os.path.isdir(cdir):
            return 0
        try:
            return sum(
                1
                for entry in os.scandir(cdir)
                if entry.is_file(follow_symlinks=False) and entry.name.endswith(".oap")
            )
        except OSError:
            return 0

    # ------------------------------------------------------------------
    # Scoping, Type Tabs & Refresh
    # ------------------------------------------------------------------
    def set_agent_id(self, agent_id: Optional[str]) -> None:
        """Scopes the panel to `agent_id` and refreshes the resolved Engram list."""
        self.agent_id = agent_id
        self.refresh()

    def _selected_type_filter(self) -> Optional[str]:
        idx = self.type_tab_bar.currentIndex()
        if idx < 0 or idx >= self.type_tab_bar.count():
            return None
        return self.type_tab_bar.tabData(idx)

    def _rebuild_type_tabs(self) -> None:
        """Rebuilds the type filter QTabBar with live counts, preserving selection if still present."""
        previous_type = self._selected_type_filter()

        counts: Dict[str, int] = {k: 0 for k in ENGRAM_TYPE_ORDER}
        for resolved in self._resolved.values():
            for tkey in get_engram_type_keys(resolved):
                counts[tkey] = counts.get(tkey, 0) + 1

        tab_specs: List[Tuple[str, Optional[str]]] = [
            (f"All Engrams ({len(self._resolved)})", None),
        ]
        for tkey in CORE_ENGRAM_TYPES:
            label = format_engram_type_label(tkey, plural=True)
            tab_specs.append((f"{label} ({counts.get(tkey, 0)})", tkey))
        for tkey in DYNAMIC_ENGRAM_TYPES:
            cnt = counts.get(tkey, 0)
            if cnt > 0:
                label = format_engram_type_label(tkey, plural=True)
                tab_specs.append((f"{label} ({cnt})", tkey))

        self.type_tab_bar.blockSignals(True)
        try:
            while self.type_tab_bar.count() > 0:
                self.type_tab_bar.removeTab(0)

            target_index = 0
            for idx, (text, data) in enumerate(tab_specs):
                self.type_tab_bar.addTab(text)
                self.type_tab_bar.setTabData(idx, data)
                if previous_type is not None and data == previous_type:
                    target_index = idx

            self.type_tab_bar.setCurrentIndex(target_index)
        finally:
            self.type_tab_bar.blockSignals(False)

    def refresh(self) -> None:
        """Reloads resolved Tier 0/1/2 Engrams, quarantine state, and upstream drift for active agent."""
        commons_count = self._count_commons_bundles()
        self.btn_peer_commons.setText(
            f"Peer Commons ({commons_count})" if commons_count > 0 else "Peer Commons..."
        )

        if not self.agent_id:
            self._resolved = {}
            self._drift_map = {}
            self._agent_state = {}
            self.lbl_agent_scope.setText("No active agent selected")
            self._rebuild_type_tabs()
            self._rebuild_visible_cards()
            return

        self._resolved = self.engram_manager.resolve_for_agent(
            self.agent_id,
            include_disabled=True,
            require_tier1_opt_in=True,
        )
        self._agent_state = self.engram_manager.load_agent_state(self.agent_id)
        drift_reports = self.engram_manager.check_upstream_drift(self.agent_id)
        self._drift_map = {r.engram_id: r for r in drift_reports}

        agent_name = self._get_agent_display_name(self.agent_id)
        t0_n = sum(1 for e in self._resolved.values() if e.tier == EngramTier.SYSTEM)
        t1_n = sum(1 for e in self._resolved.values() if e.tier == EngramTier.HOST_SHARED)
        t2_n = sum(1 for e in self._resolved.values() if e.tier == EngramTier.AGENT_PRIVATE)
        q_n = sum(1 for e in self._resolved.values() if e.quarantined)
        d_n = sum(1 for r in self._drift_map.values() if r.is_upstream_newer)

        summary = (
            f"Agent: {agent_name} ({self.agent_id}) · {len(self._resolved)} Engrams "
            f"(T2: {t2_n}, T1: {t1_n}, T0: {t0_n})"
        )
        alerts: List[str] = []
        if q_n:
            alerts.append(f"{q_n} quarantined")
        if d_n:
            alerts.append(f"{d_n} upstream drift")
        if alerts:
            summary += " · ⚠ " + ", ".join(alerts)
        self.lbl_agent_scope.setText(summary)

        self._rebuild_type_tabs()
        self._rebuild_visible_cards()

    def _clear_cards(self) -> None:
        while self.cards_layout.count():
            item = self.cards_layout.takeAt(0)
            w = item.widget()
            if w is not None:
                # Hide and deleteLater without setParent(None) to avoid transient top-level
                # windows triggering GNOME Mutter's 15s Wayland startup busy cursor.
                w.hide()
                w.deleteLater()
        self.cards.clear()
        self._ordered_cards.clear()
        self._empty_label = None

    def _matches_filter(self, resolved: ResolvedEngram) -> bool:
        selected_type = self._selected_type_filter()
        type_keys = get_engram_type_keys(resolved)
        if selected_type is not None and selected_type not in type_keys:
            return False

        query = self.txt_search.text().strip().lower()
        if not query:
            return True

        type_labels: List[str] = []
        for tkey in type_keys:
            type_labels.append(format_engram_type_label(tkey, plural=False))
            type_labels.append(format_engram_type_label(tkey, plural=True))

        is_active = bool(resolved.system_protected or resolved.enabled) and not bool(resolved.quarantined)

        haystack_parts = [
            resolved.engram_id,
            str(resolved.manifest.get("display_name") or ""),
            str(resolved.manifest.get("description") or ""),
            resolved.trust_tier,
            format_tier_label(resolved.tier),
            format_compact_tier_label(resolved.tier),
            " ".join(resolved.required_capabilities),
            " ".join(k for k, v in resolved.pillars.items() if v),
            " ".join(type_labels),
        ]
        if resolved.quarantined:
            haystack_parts.append("quarantined")
        if resolved.system_protected:
            haystack_parts.append("protected")
        if is_active:
            haystack_parts.append("active")

        haystack = " ".join(haystack_parts).lower()
        if query in haystack:
            return True
        if not is_active and len(query) >= 4 and "inactive".startswith(query):
            return True
        return False

    def _sort_key(self, resolved: ResolvedEngram) -> Tuple[int, int, int, str, str]:
        drift = self._drift_map.get(resolved.engram_id)
        has_drift = bool(drift is not None and drift.is_upstream_newer)
        type_order_index = get_engram_type_order(get_primary_engram_type(resolved))
        display_name = str(resolved.manifest.get("display_name") or "").strip() or resolved.engram_id
        return (
            type_order_index,
            0 if resolved.quarantined else 1,
            0 if has_drift else 1,
            display_name.lower(),
            resolved.engram_id.lower(),
        )

    def _available_grid_width(self) -> int:
        vp_w = (
            self.scroll_area.viewport().width()
            if getattr(self, "scroll_area", None) is not None
            and self.scroll_area.viewport() is not None
            else 0
        )
        outer_margins = self.layout().contentsMargins() if self.layout() is not None else None
        outer_pad = (outer_margins.left() + outer_margins.right()) if outer_margins is not None else 60
        expected_scroll_w = max(0, self.width() - outer_pad)
        panel_fallback_w = max(0, expected_scroll_w - 12)

        # Use live viewport width once layout has synchronized it with panel width;
        # otherwise fall back cleanly to panel width so resizes reflow immediately.
        if self.isVisible() and vp_w > 0 and abs(vp_w - expected_scroll_w) <= 40:
            raw_w = vp_w
        elif expected_scroll_w > 0:
            raw_w = panel_fallback_w
        else:
            raw_w = vp_w

        grid_margins = self.cards_layout.contentsMargins()
        return max(0, raw_w - grid_margins.left() - grid_margins.right())

    def _compute_column_count(self) -> int:
        avail_w = self._available_grid_width()
        return max(1, (avail_w + GRID_SPACING) // (MIN_CARD_WIDTH + GRID_SPACING))

    def _compute_card_width(self, cols: int) -> int:
        avail_w = self._available_grid_width()
        safe_cols = max(1, cols)
        raw = (avail_w - GRID_SPACING * (safe_cols - 1)) // safe_cols
        return max(MIN_CARD_WIDTH, min(MAX_CARD_WIDTH, raw))

    def _relayout_grid(self, force: bool = False) -> None:
        cols = self._compute_column_count()
        card_w = self._compute_card_width(cols)
        if (
            not force
            and cols == self.current_column_count
            and card_w == self._current_card_width
        ):
            return

        self.current_column_count = cols
        self._current_card_width = card_w

        # Remove items from layout without deleting card widgets
        while self.cards_layout.count():
            self.cards_layout.takeAt(0)

        prev_cols = max(self.cards_layout.columnCount(), cols + 2)
        for c in range(prev_cols):
            self.cards_layout.setColumnStretch(c, 0)
            self.cards_layout.setColumnMinimumWidth(c, 0)
        prev_rows = max(self.cards_layout.rowCount(), 2)
        for r in range(prev_rows):
            self.cards_layout.setRowStretch(r, 0)

        if self._empty_label is not None:
            self.cards_layout.addWidget(self._empty_label, 0, 0, 1, cols, Qt.AlignTop)
            self.cards_layout.setColumnStretch(0, 1)
            self.cards_layout.setRowStretch(1, 1)
            return

        if not self._ordered_cards:
            return

        for idx, card in enumerate(self._ordered_cards):
            row = idx // cols
            col = idx % cols
            card.setFixedWidth(card_w)
            self.cards_layout.addWidget(card, row, col, Qt.AlignTop)

        total_rows = (len(self._ordered_cards) + cols - 1) // cols
        self.cards_layout.setColumnStretch(cols, 1)
        self.cards_layout.setRowStretch(total_rows, 1)

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if watched is self.scroll_area.viewport() and event.type() == QEvent.Resize:
            self._relayout_grid()
        return super().eventFilter(watched, event)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._relayout_grid()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self._relayout_grid(force=True)

    def _rebuild_visible_cards(self) -> None:
        self._clear_cards()
        quarantined_map = (
            self._agent_state.get("quarantined", {})
            if isinstance(getattr(self, "_agent_state", None), dict)
            else {}
        )

        visible = [
            eng for eng in self._resolved.values() if self._matches_filter(eng)
        ]
        visible.sort(key=self._sort_key)

        if not visible:
            self._empty_label = QLabel(
                "No Engrams match the current filter."
                if self.agent_id
                else "Select an agent to inspect its resolved Engrams."
            )
            self._empty_label.setStyleSheet(f"color: {TEXT_MUTED}; padding: 18px;")
            self._empty_label.setAlignment(Qt.AlignCenter)
            self._relayout_grid(force=True)
            return

        for resolved in visible:
            card = EngramCardWidget(
                resolved,
                quarantine_record=quarantined_map.get(resolved.engram_id),
                drift_report=self._drift_map.get(resolved.engram_id),
                parent=self.cards_container,
            )
            card.toggle_requested.connect(self.toggle_engram)
            card.reset_quarantine_requested.connect(self.reset_quarantine)
            card.review_diff_requested.connect(self.open_fork_drift_diff)
            card.export_oap_requested.connect(self._on_export_oap_clicked)
            card.export_commons_requested.connect(self._on_export_commons_clicked)
            self._ordered_cards.append(card)
            self.cards[resolved.engram_id] = card

        self._relayout_grid(force=True)

    def get_visible_engram_ids(self) -> List[str]:
        """Returns the list of Engram IDs currently rendered in the panel."""
        return list(self.cards.keys())

    # ------------------------------------------------------------------
    # Governance Actions: Toggle, Quarantine Reset, Fork-Drift Diff
    # ------------------------------------------------------------------
    def toggle_engram(self, engram_id: str, enabled: bool) -> bool:
        """Enables or disables a non-protected Engram strictly for the active agent."""
        if not self.agent_id:
            return False
        try:
            self.engram_manager.set_engram_enabled(self.agent_id, engram_id, bool(enabled))
        except EngramGovernanceError as exc:
            self.lbl_status.setText(f"Blocked: {exc}")
            self.refresh()
            return False
        except Exception as exc:
            self.lbl_status.setText(f"Error toggling '{engram_id}': {exc}")
            self.refresh()
            return False

        action_word = "Enabled" if enabled else "Disabled"
        self.lbl_status.setText(f"{action_word} '{engram_id}' for agent '{self._get_agent_display_name(self.agent_id)}'.")
        self.refresh()
        self.engrams_changed.emit(self.agent_id)
        return True

    def reset_quarantine(self, engram_id: str) -> bool:
        """Clears quarantine state and fault streak for a Tier 2 Engram on the active agent."""
        if not self.agent_id:
            return False
        try:
            self.engram_manager.clear_quarantine(self.agent_id, engram_id)
        except Exception as exc:
            self.lbl_status.setText(f"Failed resetting quarantine for '{engram_id}': {exc}")
            return False

        self.lbl_status.setText(f"Reset quarantine for '{engram_id}'.")
        self.refresh()
        self.engrams_changed.emit(self.agent_id)
        return True

    def open_fork_drift_diff(self, engram_id: str) -> Optional[str]:
        """Opens the offline unified diff dialog for a drifted Tier 2 fork."""
        if not self.agent_id:
            return None
        resolved = self._resolved.get(engram_id)
        drift = self._drift_map.get(engram_id)
        if resolved is None or drift is None:
            return None

        upstream_map = self.engram_manager.discover_tier(drift.upstream_tier)
        upstream_entry = upstream_map.get(engram_id)
        if upstream_entry is None:
            QMessageBox.information(self, "Upstream Not Found", f"Upstream Engram '{engram_id}' could not be located.")
            return None

        diff_text = compute_fork_drift_diff(
            resolved.path,
            upstream_entry[0],
            local_label=f"tier2/{engram_id} (v{resolved.version})",
            upstream_label=f"{format_tier_label(drift.upstream_tier)}/{engram_id} (v{drift.upstream_version})",
        )
        dlg = ForkDriftDiffDialog(
            engram_id=engram_id,
            drift_report=drift,
            diff_text=diff_text,
            parent=self,
        )
        dlg.exec()
        return diff_text

    # ------------------------------------------------------------------
    # Offline .oap Import, Export & Peer Commons Review
    # ------------------------------------------------------------------
    def import_oap_file(
        self,
        archive_path: str,
        tier: EngramTier = EngramTier.AGENT_PRIVATE,
        *,
        settings_manager: Optional[Any] = None,
    ) -> Optional[ResolvedEngram]:
        """Installs a local `.oap` archive via EngramManager canary staging + capability check."""
        if not self.agent_id:
            return None
        sm = settings_manager if settings_manager is not None else self._get_active_settings_manager()
        try:
            resolved = self.engram_manager.install_oap(
                archive_path,
                tier=tier,
                agent_id=self.agent_id,
                actor="human",
                settings_manager=sm,
                enable_for_agent=True,
            )
        except (EngramGovernanceError, EngramCapabilityError, OapValidationError, EngramError) as exc:
            self.lbl_status.setText(f"Import rejected: {exc}")
            raise

        self.lbl_status.setText(
            f"Imported '{resolved.engram_id}' v{resolved.version} into {format_tier_label(resolved.tier)}."
        )
        self.refresh()
        self.engrams_changed.emit(self.agent_id)
        return resolved

    def open_import_oap_dialog(self, archive_path: Optional[str] = None) -> Optional[ResolvedEngram]:
        """Selects a local `.oap` file, displays verification/capabilities, and installs on confirmation."""
        if not self.agent_id:
            return None
        chosen = archive_path
        if not chosen:
            chosen, _ = QFileDialog.getOpenFileName(
                self,
                "Select Local Engram Archive (.oap)",
                os.path.expanduser("~"),
                "Open Amity Engram (*.oap);;All Files (*)",
            )
        if not chosen:
            return None

        dlg = OapImportDialog(
            archive_path=chosen,
            agent_id=self.agent_id,
            agent_name=self._get_agent_display_name(self.agent_id),
            engram_manager=self.engram_manager,
            settings_manager=self._get_active_settings_manager(),
            parent=self,
        )
        if dlg.exec() != QDialog.Accepted:
            self.lbl_status.setText("Import cancelled.")
            return None

        try:
            return self.import_oap_file(chosen, tier=dlg.selected_tier())
        except Exception as exc:
            QMessageBox.warning(self, "Engram Import Failed", str(exc))
            return None

    def export_engram_to_path(self, engram_id: str, dest_path: str) -> Optional[str]:
        """Exports the active agent's Tier 2 Engram to a local `.oap` path."""
        if not self.agent_id:
            return None
        t2_map = self.engram_manager.discover_tier(EngramTier.AGENT_PRIVATE, agent_id=self.agent_id)
        if engram_id not in t2_map:
            raise FileNotFoundError(f"Tier 2 Engram '{engram_id}' not found for agent '{self.agent_id}'.")
        src_path, _ = t2_map[engram_id]
        if not dest_path.endswith(".oap"):
            dest_path += ".oap"
        result = pack_oap_archive(src_path, dest_path, require_rationale=False)
        out_path = result["archive_path"]
        self.lbl_status.setText(f"Exported '{engram_id}' to {out_path}.")
        return out_path

    def export_engram_to_commons(
        self,
        engram_id: str,
        *,
        rationale: Optional[str] = None,
        validation_report: Optional[Dict[str, Any]] = None,
    ) -> Optional[str]:
        """Exports the active agent's Tier 2 Engram into Local Peer Commons (`engram_commons/`)."""
        if not self.agent_id:
            return None
        out_path = self.engram_manager.export_to_commons(
            engram_id,
            self.agent_id,
            rationale=rationale,
            validation_report=validation_report,
        )
        self.lbl_status.setText(f"Shared '{engram_id}' to engram_commons/: {os.path.basename(out_path)}")
        self.refresh()
        return out_path

    def _on_export_oap_clicked(self, engram_id: str) -> None:
        if not self.agent_id:
            return
        resolved = self._resolved.get(engram_id)
        default_name = f"{engram_id}-{resolved.version}.oap" if resolved else f"{engram_id}.oap"
        default_dest = os.path.join(os.path.expanduser("~"), default_name)
        dest_path, _ = QFileDialog.getSaveFileName(
            self,
            f"Export Tier 2 Engram '{engram_id}'",
            default_dest,
            "Open Amity Engram (*.oap)",
        )
        if not dest_path:
            return
        try:
            self.export_engram_to_path(engram_id, dest_path)
        except Exception as exc:
            self.lbl_status.setText(f"Export failed: {exc}")
            QMessageBox.warning(self, "Export Failed", str(exc))

    def _on_export_commons_clicked(self, engram_id: str) -> None:
        if not self.agent_id:
            return
        resolved = self._resolved.get(engram_id)
        rationale_override: Optional[str] = None
        if resolved is not None:
            rat_file = os.path.join(resolved.path, "RATIONALE.md")
            has_rationale = os.path.isfile(rat_file) and os.path.getsize(rat_file) > 0
            if not has_rationale:
                text, ok = QInputDialog.getMultiLineText(
                    self,
                    f"Share '{engram_id}' to Peer Commons",
                    "RATIONALE.md is required for engram_commons/. Describe what this Engram does and why it is safe:",
                    "",
                )
                if not ok or not text.strip():
                    self.lbl_status.setText("Share to Commons cancelled (RATIONALE.md is required).")
                    return
                rationale_override = text.strip()
        try:
            self.export_engram_to_commons(engram_id, rationale=rationale_override)
        except Exception as exc:
            self.lbl_status.setText(f"Share to Commons failed: {exc}")
            QMessageBox.warning(self, "Share to Commons Failed", str(exc))

    def open_peer_commons_dialog(self) -> Optional[ResolvedEngram]:
        """Opens the offline Local Peer Commons review dialog scoped to the active agent."""
        if not self.agent_id:
            return None
        dlg = PeerCommonsReviewDialog(
            agent_id=self.agent_id,
            agent_name=self._get_agent_display_name(self.agent_id),
            engram_manager=self.engram_manager,
            settings_manager=self._get_active_settings_manager(),
            parent=self,
        )
        dlg.exec()
        if dlg.adopted_engram is not None:
            self.lbl_status.setText(
                f"Adopted '{dlg.adopted_engram.engram_id}' v{dlg.adopted_engram.version} "
                f"into {format_tier_label(dlg.adopted_engram.tier)}."
            )
            self.refresh()
            self.engrams_changed.emit(self.agent_id)
            return dlg.adopted_engram
        self.refresh()
        return None
