import os
import shutil
import stat
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest


from config import paths
from core import browser_manager as bm


@pytest.fixture
def restore_fpgen_state():
    """Snapshots and restores camoucat/camoucore fpgen_model and fpgen module state around tests."""
    fpgen_model = bm._import_fpgen_model()

    orig_fpgen_data_dir = fpgen_model.fpgen_data_dir
    orig_ready = fpgen_model._ready
    orig_modules = {k: v for k, v in sys.modules.items() if k == "fpgen" or k.startswith("fpgen.")}
    orig_camoucat_fp = sys.modules.get("camoucat.fingerprints")
    orig_fp_generator = getattr(orig_camoucat_fp, "_FP_GENERATOR", None) if orig_camoucat_fp else None

    orig_attrs = {}
    for mod_name, mod in orig_modules.items():
        orig_attrs[mod_name] = dict(mod.__dict__)

    try:
        yield fpgen_model
    finally:
        fpgen_model.fpgen_data_dir = orig_fpgen_data_dir
        fpgen_model._ready = orig_ready
        for k in list(sys.modules.keys()):
            if k == "fpgen" or k.startswith("fpgen."):
                if k not in orig_modules:
                    sys.modules.pop(k, None)
        for mod_name, mod in orig_modules.items():
            sys.modules[mod_name] = mod
            mod.__dict__.clear()
            mod.__dict__.update(orig_attrs[mod_name])
        if orig_camoucat_fp is not None:
            orig_camoucat_fp._FP_GENERATOR = orig_fp_generator


def _seed_pinned_model_offline(target_dir: Path) -> bool:
    """Copies the pinned compressed fpgen model files from the local venv into target_dir."""
    fpgen_model = bm._import_fpgen_model()

    default_dir = bm._get_default_fpgen_data_dir()
    if default_dir is None:
        return False
    required = list(fpgen_model.PIN["file_sha256"].keys())
    if not all((default_dir / name).is_file() for name in required):
        return False
    target_dir.mkdir(parents=True, exist_ok=True)
    for name in required:
        shutil.copy2(default_dir / name, target_dir / name)
    return True


def test_get_fpgen_data_dir_default_and_env_override(tmp_path, monkeypatch):
    cache_root = tmp_path / "xdg_cache"
    monkeypatch.setenv("XDG_CACHE_HOME", str(cache_root))
    monkeypatch.delenv("CAMOUCAT_FPGEN_DATA", raising=False)
    monkeypatch.delenv("CAMOUFOX_FPGEN_DATA", raising=False)

    assert paths.get_fpgen_data_dir() == os.path.join(str(cache_root), "camoucat", "fpgen_data")

    # Whitespace-only env var falls back to default
    monkeypatch.setenv("CAMOUCAT_FPGEN_DATA", "   ")
    assert paths.get_fpgen_data_dir() == os.path.join(str(cache_root), "camoucat", "fpgen_data")

    # Legacy CAMOUFOX_FPGEN_DATA fallback still works when CAMOUCAT_FPGEN_DATA is empty
    legacy_dir = tmp_path / "legacy_fpgen"
    monkeypatch.setenv("CAMOUFOX_FPGEN_DATA", str(legacy_dir))
    assert paths.get_fpgen_data_dir() == str(legacy_dir)

    # Explicit non-empty CAMOUCAT_FPGEN_DATA override wins over legacy
    custom_dir = tmp_path / "custom_fpgen"
    monkeypatch.setenv("CAMOUCAT_FPGEN_DATA", str(custom_dir))
    assert paths.get_fpgen_data_dir() == str(custom_dir)


def test_should_redirect_detection_env_flatpak_and_readonly(tmp_path, monkeypatch):
    writable_default = tmp_path / "writable_site_packages" / "fpgen" / "data"
    writable_default.mkdir(parents=True)

    monkeypatch.delenv("CAMOUCAT_FPGEN_DATA", raising=False)
    monkeypatch.delenv("CAMOUFOX_FPGEN_DATA", raising=False)
    monkeypatch.delenv("FLATPAK_ID", raising=False)
    monkeypatch.setattr(bm, "_get_default_fpgen_data_dir", lambda: writable_default)
    real_exists = os.path.exists
    monkeypatch.setattr(
        os.path,
        "exists",
        lambda p: False if p == "/.flatpak-info" else real_exists(p),
    )

    # Normal writable local environment -> no redirection needed
    assert bm._should_redirect_fpgen_data_dir() is False
    assert bm.ensure_writable_fpgen_data_dir() is None

    # 1. Explicit CAMOUCAT_FPGEN_DATA triggers redirection
    monkeypatch.setenv("CAMOUCAT_FPGEN_DATA", str(tmp_path / "override"))
    assert bm._should_redirect_fpgen_data_dir() is True
    monkeypatch.delenv("CAMOUCAT_FPGEN_DATA", raising=False)

    # 2. FLATPAK_ID triggers redirection
    monkeypatch.setenv("FLATPAK_ID", "com.openamity.OpenAmity")
    assert bm._should_redirect_fpgen_data_dir() is True
    monkeypatch.delenv("FLATPAK_ID", raising=False)

    # 3. /.flatpak-info marker triggers redirection
    monkeypatch.setattr(
        os.path,
        "exists",
        lambda p: True if p == "/.flatpak-info" else real_exists(p),
    )
    assert bm._should_redirect_fpgen_data_dir() is True
    monkeypatch.setattr(
        os.path,
        "exists",
        lambda p: False if p == "/.flatpak-info" else real_exists(p),
    )

    # 4. Read-only mount (ST_RDONLY via statvfs) triggers redirection
    if hasattr(os, "statvfs") and hasattr(os, "ST_RDONLY"):
        monkeypatch.setattr(
            os,
            "statvfs",
            lambda _p: SimpleNamespace(f_flag=os.ST_RDONLY),
        )
        assert bm._is_dir_writable(writable_default) is False
        assert bm._should_redirect_fpgen_data_dir() is True


def test_is_dir_writable_detects_readonly_dir_and_missing_child(tmp_path):
    ro_parent = tmp_path / "ro_pkg"
    ro_parent.mkdir()
    ro_data = ro_parent / "data"

    # Make parent read-only (0555); 'data' does not exist yet
    ro_parent.chmod(stat.S_IRUSR | stat.S_IXUSR | stat.S_IRGRP | stat.S_IXGRP | stat.S_IROTH | stat.S_IXOTH)
    try:
        if os.geteuid() == 0:
            pytest.skip("Root user bypasses POSIX 0555 write restrictions")
        assert bm._is_dir_writable(ro_data) is False
    finally:
        ro_parent.chmod(stat.S_IRWXU)


def test_end_to_end_fpgen_redirection_from_readonly_dir_offline(tmp_path, monkeypatch, restore_fpgen_state):
    fpgen_model = restore_fpgen_state

    target_dir = tmp_path / "xdg_cache" / "camoucat" / "fpgen_data"
    if not _seed_pinned_model_offline(target_dir):
        pytest.skip("Local .venv fpgen/data pinned model files not present for offline test")

    # Simulate a read-only site-packages fpgen/data directory
    ro_source_dir = tmp_path / "app_site_packages" / "fpgen" / "data"
    ro_source_dir.mkdir(parents=True)
    ro_source_dir.chmod(stat.S_IRUSR | stat.S_IXUSR)

    try:
        # Remove fpgen from sys.modules to exercise the cold-import FPGEN_NO_INIT guard
        for mod_name in [k for k in list(sys.modules.keys()) if k == "fpgen" or k.startswith("fpgen.")]:
            sys.modules.pop(mod_name, None)

        # Import camoucat.fingerprints BEFORE overriding XDG_CACHE_HOME so camoucore's
        # module-level INSTALL_DIR binds to the session's symlinked cache, not tmp_path.
        import camoucat.fingerprints as camoucat_fp

        monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg_cache"))
        monkeypatch.setenv("FLATPAK_ID", "com.openamity.OpenAmity")
        monkeypatch.delenv("CAMOUCAT_FPGEN_DATA", raising=False)
        monkeypatch.delenv("CAMOUFOX_FPGEN_DATA", raising=False)
        monkeypatch.delenv("FPGEN_NO_INIT", raising=False)
        monkeypatch.setattr(bm, "_get_default_fpgen_data_dir", lambda: ro_source_dir)
        fpgen_model._ready = False

        # Pre-seed camoucat.fingerprints._FP_GENERATOR with a sentinel to verify reset

        sentinel_gen = object()
        camoucat_fp._FP_GENERATOR = sentinel_gen

        redirected = bm.ensure_writable_fpgen_data_dir()

        assert redirected == target_dir
        assert camoucat_fp._FP_GENERATOR is None
        # Env var restored cleanly
        assert "FPGEN_NO_INIT" not in os.environ
        # Read-only source directory untouched
        assert list(ro_source_dir.iterdir()) == []
        # Pinned model stamped inside writable target_dir
        assert (target_dir / fpgen_model.STAMP).is_file()
        assert fpgen_model._ready is True
        assert fpgen_model.fpgen_data_dir() == target_dir

        # Verify all fpgen module globals and derived structures point to target_dir
        import importlib

        fpgen = importlib.import_module("fpgen")
        fpgen_generator = importlib.import_module("fpgen.generator")
        fpgen_pkgman = importlib.import_module("fpgen.pkgman")
        fpgen_trace = importlib.import_module("fpgen.trace")
        fpgen_unpacker = importlib.import_module("fpgen.unpacker")
        fpgen_utils = importlib.import_module("fpgen.utils")

        assert fpgen_pkgman.DATA_DIR == target_dir
        assert fpgen_pkgman.NETWORK_FILE == target_dir / "fingerprint-network.json"
        assert fpgen_pkgman.VALUES_JSON == target_dir / "values.json"
        assert fpgen_pkgman.VALUES_DATA == target_dir / "values.dat"
        assert all(k.parent == target_dir and v.parent == target_dir for k, v in fpgen_pkgman.FILE_PAIRS.items())

        assert fpgen_unpacker.VALUES_JSON == target_dir / "values.json"
        assert fpgen_unpacker.VALUES_DATA == target_dir / "values.dat"
        assert fpgen_unpacker.VALUE_PAIRS

        assert fpgen_utils.NETWORK_FILE == target_dir / "fingerprint-network.json"
        assert fpgen_utils.NETWORK is not None
        assert sys.modules["fpgen.trace"].NETWORK is fpgen_utils.NETWORK
        assert fpgen_trace.NETWORK is fpgen_utils.NETWORK
        assert fpgen_generator.NETWORK is fpgen_utils.NETWORK
        assert fpgen.__network__ is fpgen_utils.NETWORK

        # load_fpgen(), fpgen.generate(), and fpgen.trace() work cleanly without touching ro_source_dir
        loaded = fpgen_model.load_fpgen()
        assert loaded is fpgen
        generated = fpgen.generate()
        assert isinstance(generated, dict)
        assert generated
        traced = fpgen.trace("os")
        assert isinstance(traced, list) and len(traced) > 0
        cf_fp = camoucat_fp.generate_fingerprint(os="linux")
        assert isinstance(cf_fp, dict) and cf_fp
        assert list(ro_source_dir.iterdir()) == []
    finally:
        ro_source_dir.chmod(stat.S_IRWXU)


def test_fpgen_redirection_preserves_existing_fpgen_no_init_and_is_idempotent(
    tmp_path, monkeypatch, restore_fpgen_state
):
    fpgen_model = restore_fpgen_state
    target_dir = tmp_path / "cache" / "camoucat" / "fpgen_data"
    if not _seed_pinned_model_offline(target_dir):
        pytest.skip("Local .venv fpgen/data pinned model files not present for offline test")

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setenv("CAMOUCAT_FPGEN_DATA", str(target_dir))
    monkeypatch.setenv("FPGEN_NO_INIT", "preserve_me")
    fpgen_model._ready = False

    first = bm.ensure_writable_fpgen_data_dir()
    assert first == target_dir
    assert os.environ.get("FPGEN_NO_INIT") == "preserve_me"

    # Second call must take the idempotent fast path without reinstalling or rebuilding the network
    import fpgen.utils as fpgen_utils

    ensure_spy = MagicMock(side_effect=AssertionError("ensure_fpgen_model should not be called again"))
    network_spy = MagicMock(side_effect=AssertionError("BayesianNetwork should not be rebuilt"))
    monkeypatch.setattr(fpgen_model, "ensure_fpgen_model", ensure_spy)
    monkeypatch.setattr(fpgen_utils, "BayesianNetwork", network_spy)

    second = bm.ensure_writable_fpgen_data_dir()
    assert second == target_dir
    ensure_spy.assert_not_called()
    network_spy.assert_not_called()


def test_fpgen_redirection_failure_does_not_mark_ready(tmp_path, monkeypatch, restore_fpgen_state):
    fpgen_model = restore_fpgen_state
    target_dir = tmp_path / "cache" / "camoucat" / "fpgen_fail"
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setenv("CAMOUCAT_FPGEN_DATA", str(target_dir))
    fpgen_model._ready = True

    def _boom(*_args, **_kwargs):
        raise RuntimeError("simulated model install failure")

    monkeypatch.setattr(fpgen_model, "ensure_fpgen_model", _boom)

    with pytest.raises(RuntimeError, match="simulated model install failure"):
        bm.ensure_writable_fpgen_data_dir()

    assert fpgen_model._ready is False


def test_browser_manager_timeout_budget_accounts_for_fpgen_model_download(tmp_path, monkeypatch):
    mgr = bm.BrowserManager()
    monkeypatch.setattr(mgr, "_ensure_event_loop", lambda: None)
    monkeypatch.setattr(mgr, "_is_camoucat_available", lambda: True)

    captured_timeouts = []

    class _FakeFuture:
        def result(self, timeout=None):
            captured_timeouts.append(timeout)
            return "ok"

        def cancel(self):
            pass

    monkeypatch.setattr(bm.asyncio, "run_coroutine_threadsafe", lambda coro, loop: _FakeFuture())

    # Model missing -> extended timeout budget (page_timeout + 120)
    monkeypatch.setattr(mgr, "_is_fpgen_model_available", lambda: False)
    assert mgr._run_async(object()) == "ok"
    assert captured_timeouts[-1] == mgr.page_timeout_seconds + 120

    # Model ready -> standard timeout budget (page_timeout + 10)
    monkeypatch.setattr(mgr, "_is_fpgen_model_available", lambda: True)
    assert mgr._run_async(object()) == "ok"
    assert captured_timeouts[-1] == mgr.page_timeout_seconds + 10


def test_flatpak_launcher_exports_camoucat_fpgen_data():
    repo_root = Path(__file__).resolve().parent.parent
    launcher = (repo_root / "run_OpenAmity.sh").read_text(encoding="utf-8")
    assert 'export CAMOUCAT_FPGEN_DATA="${CAMOUCAT_FPGEN_DATA:-${CAMOUFOX_FPGEN_DATA:-$XDG_CACHE_HOME/camoucat/fpgen_data}}"' in launcher
    assert 'mkdir -p "$CAMOUCAT_FPGEN_DATA"' in launcher
