"""Integrity contracts for `scripts/run_tests.py` and `tests/_suite_domains.py`.

Prevents runner drift by asserting:
1. 100% of `tests/**/test_*.py` modules belong to at least one canonical domain
   (`core`, `tools`, `workers`, `gui`, `integration`, `evals`) — ZERO orphaned files.
2. 100% of `src/engrams/<pillar>/<engram_id>/` directories resolve to >= 1 existing
   test file under `resolve_tests_for_changed_files()`.
3. Critical core modules (`src/core/cerebrum.py`, `src/core/telemetry_store.py`)
   resolve to their required contract tests under `--changed`, and every entry in
   `FILE_TO_TEST_MAP` points to existing test files (zero dead paths).
4. `workers` domain files are 100% headless (zero top-level PySide6 / GUI imports
   or `qapp`/`settings_panel` fixtures), and `test_whatsapp_daemon.py` is classified
   under `tools` (not `integration`).
"""

from pathlib import Path

from _suite_domains import (
    ALL_DOMAINS,
    classify_file_domains,
    discover_all_test_files,
    inspect_test_file,
)
from scripts.run_tests import (
    FILE_TO_TEST_MAP,
    REPO_ROOT_PATH,
    get_all_domain_mappings,
    get_domain_test_files,
    resolve_tests_for_changed_files,
)


def test_zero_orphaned_test_files_across_all_domains():
    """Every `tests/**/test_*.py` file must belong to >= 1 canonical domain."""
    all_files = discover_all_test_files(REPO_ROOT_PATH)
    assert len(all_files) >= 90

    domain_map = get_all_domain_mappings()
    assert tuple(domain_map.keys()) == ALL_DOMAINS

    covered = set()
    for dom, files in domain_map.items():
        assert len(files) >= 1, f"Domain {dom!r} unexpectedly has 0 files"
        covered.update(files)

    orphans = sorted(set(all_files) - covered)
    assert orphans == [], f"Orphaned test files not in any domain: {orphans}"


def test_all_engram_subtrees_mapped_in_changed_resolver():
    """100% of `src/engrams/<pillar>/<engram_id>/` directories must resolve to >= 1 existing test."""
    engrams_root = REPO_ROOT_PATH / "src" / "engrams"
    assert engrams_root.is_dir()

    engram_dirs = sorted(
        d
        for pillar_dir in engrams_root.iterdir()
        if pillar_dir.is_dir() and pillar_dir.name != "__pycache__"
        for d in pillar_dir.iterdir()
        if d.is_dir() and d.name != "__pycache__"
    )
    assert len(engram_dirs) >= 49, f"Expected >= 49 built-in Engrams, found {len(engram_dirs)}"

    unmapped = []
    for ed in engram_dirs:
        rel_dir = ed.relative_to(REPO_ROOT_PATH).as_posix()
        # Simulate editing either a Python module or manifest.json inside the engram
        probe_files = [
            p.relative_to(REPO_ROOT_PATH).as_posix()
            for p in sorted(ed.rglob("*.py"))
            if p.name != "__init__.py"
        ]
        if not probe_files:
            probe_files = [f"{rel_dir}/manifest.json"]
        resolved = resolve_tests_for_changed_files([probe_files[0]])
        existing = [t for t in resolved if (REPO_ROOT_PATH / t).exists()]
        if not existing:
            unmapped.append((rel_dir, probe_files[0]))

    assert unmapped == [], f"Unmapped src/engrams/** directories under --changed: {unmapped}"


def test_critical_core_mappings_and_no_dead_paths():
    """Verify cerebrum.py, telemetry_store.py, and all FILE_TO_TEST_MAP entries point to live files."""
    cerebrum_tests = resolve_tests_for_changed_files(["src/core/cerebrum.py"])
    assert "tests/test_deferred_tool_loading.py" in cerebrum_tests

    telemetry_tests = resolve_tests_for_changed_files(["src/core/telemetry_store.py"])
    assert "tests/test_v041_m0_caching_and_telemetry.py" in telemetry_tests
    assert "tests/evals/contracts/test_eval_tier_a_contracts.py" in telemetry_tests

    dead_targets = []
    for src_path, test_list in FILE_TO_TEST_MAP.items():
        for test_path in test_list:
            if not (REPO_ROOT_PATH / test_path).exists():
                dead_targets.append((src_path, test_path))
    assert dead_targets == [], f"Dead test paths in FILE_TO_TEST_MAP: {dead_targets}"


def test_workers_domain_is_headless_and_whatsapp_daemon_reclassified():
    """Workers domain must contain zero GUI/PySide6 tests; whatsapp_daemon must not be integration."""
    worker_files = get_domain_test_files("workers")
    assert len(worker_files) >= 5
    for wf in worker_files:
        info = inspect_test_file(REPO_ROOT_PATH, wf)
        assert not info.imports_pyside6, f"Worker test {wf} imports PySide6 at top level"
        assert not info.has_gui_tests, f"Worker test {wf} contains embedded GUI tests"

    wa_domains = classify_file_domains(REPO_ROOT_PATH, "tests/test_whatsapp_daemon.py")
    assert "tools" in wa_domains
    assert "integration" not in wa_domains

    integration_files = set(get_domain_test_files("integration"))
    assert "tests/test_whatsapp_daemon.py" not in integration_files
    assert {
        "tests/test_browser_tool.py",
        "tests/test_browser_accessibility.py",
        "tests/test_pulse_hook_server.py",
    }.issubset(integration_files)
