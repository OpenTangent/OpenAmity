"""Headless unit tests for Flatpak persistence links, desktop registration, and cache seeding (`src/config/paths.py`)."""

from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import patch

import pytest

from config import paths


def test_ensure_flatpak_persistence_links_success_noop_and_error_handling(tmp_path, monkeypatch, caplog):
    fake_home = tmp_path / "home"
    fake_home.mkdir()
    xdg_cache = tmp_path / "xdg_cache"
    xdg_data = tmp_path / "xdg_data"
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setenv("XDG_CACHE_HOME", str(xdg_cache))
    monkeypatch.setenv("XDG_DATA_HOME", str(xdg_data))

    # 1. Outside Flatpak (FLATPAK_ID unset) -> strict no-op
    monkeypatch.delenv("FLATPAK_ID", raising=False)
    paths.ensure_flatpak_persistence_links()
    assert not (fake_home / ".cache").exists()
    assert not (fake_home / ".local" / "share").exists()

    # 2. Inside Flatpak -> creates persistent symlinks ~/.cache -> XDG_CACHE_HOME and ~/.local/share -> XDG_DATA_HOME
    monkeypatch.setenv("FLATPAK_ID", "com.openamity.OpenAmity")
    paths.ensure_flatpak_persistence_links()
    assert (fake_home / ".cache").is_symlink()
    assert os.readlink(fake_home / ".cache") == str(xdg_cache)
    assert (fake_home / ".local" / "share").is_symlink()
    assert os.readlink(fake_home / ".local" / "share") == str(xdg_data)

    # Idempotent re-run does not fail when links already exist
    paths.ensure_flatpak_persistence_links()

    # 3. Symlink failure (e.g. read-only / permission error) logs warning without crashing startup
    fake_home2 = tmp_path / "home2"
    fake_home2.mkdir()
    monkeypatch.setenv("HOME", str(fake_home2))
    with patch("os.symlink", side_effect=PermissionError("read-only home")):
        with caplog.at_level("WARNING", logger="config.paths"):
            paths.ensure_flatpak_persistence_links()
    assert any("Failed to set up Flatpak persistence links" in rec.message for rec in caplog.records)


def test_desktop_app_id_dev_entry_escaping_and_openrouter_cache_seeding(tmp_path, monkeypatch):
    # Desktop App ID switches cleanly between Dev and Flatpak
    monkeypatch.delenv("FLATPAK_ID", raising=False)
    assert paths.get_desktop_app_id() == paths.DEV_DESKTOP_APP_ID
    monkeypatch.setenv("FLATPAK_ID", "com.openamity.OpenAmity")
    assert paths.get_desktop_app_id() == "com.openamity.OpenAmity"

    # FreeDesktop Exec escaping handles spaces, %, $, quotes, and backslashes
    assert paths._escape_desktop_exec_arg("/opt/plain/run.sh") == "/opt/plain/run.sh"
    escaped = paths._escape_desktop_exec_arg('/home/user/My "App" $100%/run.sh')
    assert escaped.startswith('"') and escaped.endswith('"')
    assert "%%" in escaped and '\\$' in escaped and '\\"' in escaped

    # ensure_dev_desktop_entry skips inside Flatpak, writes idempotently outside Flatpak
    assert paths.ensure_dev_desktop_entry() is None
    monkeypatch.delenv("FLATPAK_ID", raising=False)
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg"))
    written = paths.ensure_dev_desktop_entry()
    assert written is not None and os.path.isfile(written)
    # Second call hits byte-identical early return
    assert paths.ensure_dev_desktop_entry() == written

    # OpenRouter model & image model cache seeding
    monkeypatch.setattr(paths, "get_app_data_dir", lambda: str(tmp_path / "app_data"))
    m_cache = paths.ensure_openrouter_models_cache()
    i_cache = paths.ensure_openrouter_image_models_cache()
    assert os.path.isfile(m_cache) and os.path.getsize(m_cache) > 0
    assert os.path.isfile(i_cache) and os.path.getsize(i_cache) > 0

    # Agent base dir requires non-empty agent_id
    with pytest.raises(ValueError):
        paths.get_base_dir_for("")
    assert paths.get_fpgen_data_dir().endswith(os.path.join("camoufox", "fpgen_data"))
    monkeypatch.setenv("CAMOUFOX_FPGEN_DATA", str(tmp_path / "custom_fpgen"))
    assert paths.get_fpgen_data_dir() == str(tmp_path / "custom_fpgen")
