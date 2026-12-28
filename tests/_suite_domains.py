"""Shared rule-driven test suite classification (pure stdlib; zero pytest imports).

Used by BOTH:
- `tests/conftest.py` (`pytest_collection_modifyitems`) to auto-apply markers
  (`unit`, `core`, `tools`, `workers`, `gui`, `integration`, `slow`, `evals`)
- `scripts/run_tests.py` to select domain/tier test files dynamically without a
  hardcoded `DOMAIN_MAP` that can drift or orphan new test files.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import re
from typing import Dict, FrozenSet, Iterable, List, Set, Tuple

ALL_DOMAINS: Tuple[str, ...] = (
    "core",
    "tools",
    "workers",
    "gui",
    "integration",
    "evals",
)

# File-name rules for domain auto-classification (zero exhaustive file lists;
# any unmatched file fails closed into `core` so 0 files can ever be orphaned).
_GUI_EXACT_NAMES: FrozenSet[str] = frozenset(
    {
        "test_agent_presets.py",
        "test_chat_formatter.py",
        "test_chat_gui_limits.py",
        "test_chatroom_gui_components.py",
        "test_main_window_menu.py",
        "test_prompt_text_edit.py",
        "test_thinking_cards.py",
        "test_tool_pips.py",
    }
)

_WORKER_EXTRA_NAMES: FrozenSet[str] = frozenset(
    {
        "test_media_culling.py",
        "test_subagent_tool.py",
        "test_v041_m0_caching_and_telemetry.py",
    }
)

_TOOL_PREFIXES: Tuple[str, ...] = (
    "test_browser_",
    "test_contacts_",
    "test_email_",
    "test_mastodon_",
    "test_moltbook_",
    "test_speaker_",
    "test_web_search_",
    "test_whatsapp_",
)

_TOOL_EXTRA_NAMES: FrozenSet[str] = frozenset(
    {
        "test_chatroom.py",
        "test_deferred_tool_loading.py",
        "test_step13_salons_and_commons.py",
        "test_step15_engram_forge.py",
        "test_step16b_core_proposals.py",
    }
)

_CORE_MULTI_DOMAIN_NAMES: FrozenSet[str] = frozenset(
    {
        "test_async_backup.py",
        "test_autonomous_sleep_reliability.py",
        "test_chatroom.py",
        "test_deferred_tool_loading.py",
        "test_email_pulse_routing.py",
        "test_media_culling.py",
        "test_pause_agent.py",
        "test_session_cache.py",
        "test_speech_card_playback.py",
        "test_tts_decoupling.py",
        "test_user_interjection.py",
        "test_v041_m0_caching_and_telemetry.py",
        "test_whatsapp_pulse_routing.py",
    }
)

# Nested-pytest subprocess tests in Forge & CIP tagged `slow` alongside Camoucat browser tests.
_SLOW_FORGE_TESTS: FrozenSet[str] = frozenset(
    {
        "test_end_to_end_autonomous_lifecycle_memory_lens_and_tool",
        "test_loopback_guard_blocks_external_network_in_forge_test_runner",
        "test_capability_ceiling_monotonicity_network_and_subprocess",
        "test_deferred_hot_reload_and_manual_rollback",
        "test_fault_isolation_auto_quarantine_runtime_error_and_timeout",
        "test_privacy_gate_untrusted_peer_wrapping_and_human_confirmed_adoption",
        "test_oaa_v4_backup_round_trip_preserves_tier2_and_rollback_excludes_staging",
        "test_all_scaffold_kinds_contract_tripwires_and_tamper_guards",
    }
)

_SLOW_CIP_TESTS: FrozenSet[str] = frozenset(
    {
        "test_end_to_end_cip_lifecycle_and_tamper_detection_on_fixture_repo",
        "test_real_repo_isolated_verify_zero_live_mutation_and_cerebrum_tool_e2e",
        "test_hard_veto_and_goodhart_regression_rejection",
        "test_verify_prototype_enforces_loopback_guard_and_strips_api_keys",
        "test_real_repo_verify_prototype_runs_full_eval_contracts_with_engrams_isolation",
    }
)

_GUI_FIXTURES: FrozenSet[str] = frozenset({"qapp", "settings_panel"})

# Fast line-level scanners (avoids full AST parsing of 53k LOC on every invocation)
_TOP_IMPORT_PYSIDE_RE = re.compile(r"^(?:from\s+PySide6(?:\.\S+)?\s+import|import\s+PySide6(?:\.\S+)?\b)")
_TOP_IMPORT_GUI_RE = re.compile(r"^(?:from\s+gui(?:\.\S+)?\s+import|import\s+gui(?:\.\S+)?\b)")
_MARK_RE = re.compile(r"\bpytest\.mark\.([A-Za-z_][A-Za-z0-9_]*)\b")
_TEST_DEF_RE = re.compile(r"^(?:\s*)(?:async\s+)?def\s+(test_[A-Za-z0-9_]*)\s*\(([^)]*)")
_PARAM_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


@dataclass(frozen=True)
class TestFileInfo:
    rel_path: str
    filename: str
    imports_pyside6: bool
    imports_gui_top_level: bool
    explicit_file_markers: FrozenSet[str]
    test_params: Dict[str, FrozenSet[str]]
    explicit_item_markers: Dict[str, FrozenSet[str]]

    @property
    def has_gui_tests(self) -> bool:
        if (
            self.imports_pyside6
            or self.imports_gui_top_level
            or "gui" in self.explicit_file_markers
            or self.filename.endswith(("_gui.py", "_accordion.py"))
            or self.filename in _GUI_EXACT_NAMES
        ):
            return True
        for name, params in self.test_params.items():
            if params & _GUI_FIXTURES:
                return True
            if "gui" in self.explicit_item_markers.get(name, frozenset()):
                return True
        return False

    @property
    def is_pure_gui_file(self) -> bool:
        if (
            self.imports_pyside6
            or self.imports_gui_top_level
            or "gui" in self.explicit_file_markers
            or self.filename.endswith(("_gui.py", "_accordion.py"))
            or self.filename in _GUI_EXACT_NAMES
        ):
            return True
        if not self.test_params:
            return False
        return all(
            bool(params & _GUI_FIXTURES)
            or ("gui" in self.explicit_item_markers.get(name, frozenset()))
            for name, params in self.test_params.items()
        )

    @property
    def is_pure_integration_file(self) -> bool:
        return "integration" in self.explicit_file_markers

    @property
    def is_pure_slow_file(self) -> bool:
        return "slow" in self.explicit_file_markers


@lru_cache(maxsize=512)
def _inspect_cached(abs_path_str: str, rel_path: str, mtime_ns: int) -> TestFileInfo:
    lines = Path(abs_path_str).read_text(encoding="utf-8", errors="replace").splitlines()

    imports_pyside6 = False
    imports_gui_top_level = False
    file_markers: Set[str] = set()
    test_params: Dict[str, FrozenSet[str]] = {}
    item_markers: Dict[str, FrozenSet[str]] = {}

    pending_decorators: Set[str] = set()
    in_pytestmark = False
    bracket_depth = 0
    i = 0
    n_lines = len(lines)

    while i < n_lines:
        line = lines[i]
        stripped = line.strip()

        if in_pytestmark:
            file_markers.update(_MARK_RE.findall(line))
            bracket_depth += line.count("[") + line.count("(") - line.count("]") - line.count(")")
            if bracket_depth <= 0:
                in_pytestmark = False
            i += 1
            continue

        if not stripped or stripped.startswith("#"):
            i += 1
            continue

        if not line[0].isspace():
            if _TOP_IMPORT_PYSIDE_RE.match(line):
                imports_pyside6 = True
                pending_decorators.clear()
                i += 1
                continue
            if _TOP_IMPORT_GUI_RE.match(line):
                imports_gui_top_level = True
                pending_decorators.clear()
                i += 1
                continue
            if stripped.startswith("pytestmark") and "=" in stripped:
                file_markers.update(_MARK_RE.findall(line))
                bracket_depth = line.count("[") + line.count("(") - line.count("]") - line.count(")")
                if bracket_depth > 0:
                    in_pytestmark = True
                pending_decorators.clear()
                i += 1
                continue

        if stripped.startswith("@"):
            pending_decorators.update(_MARK_RE.findall(stripped))
            i += 1
            continue

        m = _TEST_DEF_RE.match(line)
        if m:
            func_name = m.group(1)
            sig_text = m.group(2)
            # Handle multi-line test function signatures cleanly
            if ")" not in line[m.start(2) :]:
                j = i + 1
                while j < n_lines and ")" not in lines[j]:
                    sig_text += " " + lines[j]
                    j += 1
                if j < n_lines:
                    sig_text += " " + lines[j].split(")", 1)[0]
            params: Set[str] = set()
            for raw_arg in sig_text.split(","):
                part = raw_arg.strip().split(":", 1)[0].split("=", 1)[0].strip().lstrip("*")
                pm = _PARAM_NAME_RE.match(part)
                if pm:
                    params.add(pm.group(0))
            test_params[func_name] = frozenset(params)
            if pending_decorators:
                item_markers[func_name] = frozenset(pending_decorators)
                pending_decorators.clear()
            i += 1
            continue

        if not line[0].isspace():
            pending_decorators.clear()
        i += 1

    return TestFileInfo(
        rel_path=rel_path,
        filename=Path(rel_path).name,
        imports_pyside6=imports_pyside6,
        imports_gui_top_level=imports_gui_top_level,
        explicit_file_markers=frozenset(file_markers),
        test_params=test_params,
        explicit_item_markers=item_markers,
    )


def inspect_test_file(repo_root: Path, rel_path: str) -> TestFileInfo:
    norm_rel = rel_path.replace("\\", "/")
    abs_path = (repo_root / norm_rel).resolve()
    mtime_ns = abs_path.stat().st_mtime_ns if abs_path.exists() else 0
    return _inspect_cached(str(abs_path), norm_rel, mtime_ns)


def discover_all_test_files(repo_root: Path) -> List[str]:
    """Dynamically discover all executable pytest files under `tests/**/test_*.py`."""
    tests_dir = repo_root / "tests"
    found: List[str] = []
    if not tests_dir.exists():
        return found
    for path in sorted(tests_dir.rglob("test_*.py")):
        parts = path.relative_to(repo_root).parts
        if any(p == "__pycache__" or p.startswith(".") for p in parts):
            continue
        found.append(path.relative_to(repo_root).as_posix())
    return found


def is_slow_test_item(
    rel_path: str,
    test_originalname: str,
    existing_markers: Iterable[str] = (),
) -> bool:
    """Return True if a test item belongs to the `slow` tier."""
    if "slow" in existing_markers:
        return True
    fname = Path(rel_path).name
    if fname in {"test_browser_tool.py", "test_browser_accessibility.py"}:
        return True
    if fname == "test_step16b_core_proposals.py" and (
        test_originalname.startswith("test_real_repo_")
        or test_originalname in _SLOW_CIP_TESTS
    ):
        return True
    if fname == "test_step15_engram_forge.py" and test_originalname in _SLOW_FORGE_TESTS:
        return True
    return False


def _is_gui_named_file(fname: str) -> bool:
    return fname.endswith(("_gui.py", "_accordion.py")) or fname in _GUI_EXACT_NAMES


def classify_file_domains(repo_root: Path, rel_path: str) -> Set[str]:
    """Rule-driven domain classification for a test module (guarantees >= 1 domain)."""
    norm_rel = rel_path.replace("\\", "/")
    info = inspect_test_file(repo_root, norm_rel)
    fname = info.filename
    domains: Set[str] = set()

    # 1. Eval Tier A contract suites
    if norm_rel.startswith("tests/evals/"):
        return {"evals"}

    # 2. Real external process / browser / HTTP server integration suites
    if info.is_pure_integration_file:
        return {"integration"}

    # 3. GUI tests (pure GUI modules or mixed modules containing qapp/settings_panel tests)
    if info.has_gui_tests:
        domains.add("gui")

    # 4. Cognitive workers
    if (
        fname.endswith("_worker.py")
        or fname in _WORKER_EXTRA_NAMES
        or "workers" in info.explicit_file_markers
    ):
        domains.add("workers")

    # 5. Tools & channel bridges (excluding pure GUI settings panels)
    if not info.is_pure_gui_file and (
        fname.endswith("_tool.py")
        or fname.startswith(_TOOL_PREFIXES)
        or fname in _TOOL_EXTRA_NAMES
        or "tools" in info.explicit_file_markers
    ):
        domains.add("tools")

    # 6. Core backend (multi-domain core files, step tests, or fail-closed fallback)
    if (
        "core" in info.explicit_file_markers
        or fname in _CORE_MULTI_DOMAIN_NAMES
        or (fname.startswith("test_step") and not info.is_pure_gui_file)
    ):
        domains.add("core")

    # Mixed file with headless non-tool/non-worker tests -> also belongs to `core`
    if not info.is_pure_gui_file and domains == {"gui"}:
        domains.add("core")

    # Fail-closed invariant: no test file can ever be orphaned
    if not domains:
        domains.add("core")

    return domains


def classify_item_markers_fast(
    rel_path: str,
    test_originalname: str,
    fixturenames: Iterable[str],
    module_imports_pyside6: bool,
    module_imports_gui: bool,
    existing_markers: Iterable[str],
) -> Set[str]:
    """Zero-I/O auto-marker computation used inside `conftest.py` collection hook."""
    norm_rel = rel_path.replace("\\", "/")
    fname = Path(norm_rel).name
    existing = set(existing_markers)
    fixtures = set(fixturenames)

    markers: Set[str] = set()

    if norm_rel.startswith("tests/evals/") or "evals" in existing:
        markers.add("evals")

    if "integration" in existing:
        markers.add("integration")

    if is_slow_test_item(norm_rel, test_originalname, existing):
        markers.add("slow")

    is_pure_gui_file = (
        module_imports_pyside6
        or module_imports_gui
        or _is_gui_named_file(fname)
    )
    is_gui_item = (
        "gui" in existing
        or bool(fixtures & _GUI_FIXTURES)
        or is_pure_gui_file
    )
    if is_gui_item:
        markers.add("gui")

    if "evals" not in markers and "integration" not in markers:
        if (
            fname.endswith("_worker.py")
            or fname in _WORKER_EXTRA_NAMES
            or "workers" in existing
        ) and not is_gui_item:
            markers.add("workers")

        if not is_pure_gui_file and (
            fname.endswith("_tool.py")
            or fname.startswith(_TOOL_PREFIXES)
            or fname in _TOOL_EXTRA_NAMES
            or "tools" in existing
        ):
            markers.add("tools")

        if not is_pure_gui_file and (
            "core" in existing
            or fname in _CORE_MULTI_DOMAIN_NAMES
            or fname.startswith("test_step")
        ):
            markers.add("core")

        # Mixed file headless test (not worker/tool) -> belongs to `core`
        if not is_gui_item and not (markers & {"core", "tools", "workers"}):
            markers.add("core")

    # Fail-closed domain guarantee at item level
    if not (markers & set(ALL_DOMAINS)):
        markers.add("core")

    # Default `unit` marker: everything that is neither `slow` nor `integration`
    if "slow" not in markers and "integration" not in markers:
        markers.add("unit")

    return markers
