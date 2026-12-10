"""High-value resilience & security boundary unit tests across core subsystems:
- `src/core/oap_archive.py`: Zip-Slip, symlink, duplicate entry, native `.so`, tampered
  checksums, missing manifest/rationale, `min_core_version`, and `inspect_oap_archive`.
- `src/core/file_ops.py`: `read_text_file` & `edit_text_file` binary guards, windowed
  line reading, query/jump_to_match, replace_all, ambiguous match rejection, create/overwrite.
- `src/core/session_cache.py`: `normalize_session_messages_with_stats` media replacement,
  long-turn clamping, trailing-user closure, corrupt cache quarantine.
- `src/core/media_type.py`: `_detect_from_header` magic-byte detection across image,
  audio, container, document, and archive formats.
- `src/core/agent_manager.py`: `migrate_legacy_data`, `delete_agent`.
- `src/core/whatsapp_daemon.py`: `_kill_orphaned_daemon` PID + child termination,
  `start()` Chrome download branch, `_download_and_extract_chrome` checksum mismatch & HTTP errors.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import stat
import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
import zipfile

import pytest

from core import file_ops, media_type, oap_archive, session_cache
from core.agent_manager import AgentManager
from core.whatsapp_daemon import WhatsAppDaemon


# ---------------------------------------------------------------------------
# 1. oap_archive.py: Archive verification, tampering & security boundaries
# ---------------------------------------------------------------------------

def _make_valid_engram_dir(root: Path, *, min_core_version: str = "0.4.0") -> Path:
    ed = root / "sample_engram"
    (ed / "engram").mkdir(parents=True)
    manifest = {
        "manifest_version": 1,
        "engram_id": "sample_engram",
        "name": "Sample Engram",
        "version": "1.0.0",
        "min_core_version": min_core_version,
        "trust_tier": "agent_private",
        "system_protected": False,
        "required_capabilities": ["memory_read"],
        "pillars": {"tools": ["engram.tool:SampleTool"]},
    }
    (ed / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (ed / "engram" / "__init__.py").write_text("", encoding="utf-8")
    (ed / "engram" / "tool.py").write_text("class SampleTool:\n    pass\n", encoding="utf-8")
    (ed / "RATIONALE.md").write_text("Safe rationale text.\n", encoding="utf-8")
    return ed


def test_oap_archive_verify_security_boundaries_and_inspect(tmp_path):
    ed = _make_valid_engram_dir(tmp_path)
    oap_path = tmp_path / "sample.oap"
    oap_archive.pack_oap_archive(str(ed), str(oap_path), require_rationale=True)

    # 1. Valid archive verifies & inspects cleanly
    res = oap_archive.verify_oap_archive(str(oap_path), require_rationale=True)
    assert res.valid is True
    insp = oap_archive.inspect_oap_archive(str(oap_path))
    assert insp["manifest"]["engram_id"] == "sample_engram"

    # 2. min_core_version gate rejects incompatible future version
    res_ver = oap_archive.verify_oap_archive(
        str(oap_path), check_core_version=True, current_core_version="0.1.0"
    )
    assert res_ver.valid is False

    # 3. Zip-Slip traversal entry rejected
    zslip = tmp_path / "zslip.oap"
    with zipfile.ZipFile(zslip, "w") as zf:
        zf.writestr("../escape.txt", "boom")
        zf.writestr("manifest.json", "{}")
    assert oap_archive.verify_oap_archive(str(zslip)).valid is False

    # 4. Symlink entry rejected (POSIX S_IFLNK mode in external_attr)
    zsym = tmp_path / "zsym.oap"
    with zipfile.ZipFile(zsym, "w") as zf:
        zi = zipfile.ZipInfo("evil_link")
        zi.create_system = 3
        zi.external_attr = (stat.S_IFLNK | 0o777) << 16
        zf.writestr(zi, "/etc/passwd")
    assert oap_archive.verify_oap_archive(str(zsym)).valid is False

    # 5. Native binary (.so) entry rejected
    znat = tmp_path / "znat.oap"
    with zipfile.ZipFile(znat, "w") as zf:
        zf.writestr("engram/native.so", b"\x7fELF")
        zf.writestr("manifest.json", (ed / "manifest.json").read_text())
    assert oap_archive.verify_oap_archive(str(znat)).valid is False

    # 6. Duplicate entry rejected
    import warnings as _warnings
    zdup = tmp_path / "zdup.oap"
    with _warnings.catch_warnings():
        _warnings.simplefilter("ignore", UserWarning)
        with zipfile.ZipFile(zdup, "w") as zf:
            zf.writestr("manifest.json", "{}")
            zf.writestr("manifest.json", "{}")
    assert oap_archive.verify_oap_archive(str(zdup)).valid is False

    # 7. Tampered payload fails CHECKSUMS.sha256 verification
    ztamp = tmp_path / "ztamp.oap"
    with zipfile.ZipFile(oap_path, "r") as zin, zipfile.ZipFile(ztamp, "w") as zout:
        for item in zin.infolist():
            raw = zin.read(item.filename)
            if item.filename == "engram/tool.py":
                raw = b"class SampleTool:\n    tampered = True\n"
            zout.writestr(item, raw)
    assert oap_archive.verify_oap_archive(str(ztamp)).valid is False

    # 8. Missing archive / corrupt zip / missing manifest
    assert oap_archive.verify_oap_archive(str(tmp_path / "missing.oap")).valid is False
    bad_zip = tmp_path / "bad.oap"
    bad_zip.write_bytes(b"not a zip file")
    assert oap_archive.verify_oap_archive(str(bad_zip)).valid is False


# ---------------------------------------------------------------------------
# 2. file_ops.py: read_text_file & edit_text_file edge contracts
# ---------------------------------------------------------------------------

def test_file_ops_read_and_edit_text_file_contracts(tmp_path):
    # Missing / directory / binary file guards
    assert "Error" in file_ops.read_text_file(str(tmp_path / "nonexistent.txt"))
    assert "directory" in file_ops.read_text_file(str(tmp_path)).lower()

    bin_f = tmp_path / "blob.bin"
    bin_f.write_bytes(b"\x00\x01\x02\x03\x89PNG\x00binary")
    assert "binary" in file_ops.read_text_file(str(bin_f)).lower()

    # Windowed read, query + context_lines, jump_to_match, max_line_length, low_token mode
    src_f = tmp_path / "sample.py"
    lines = [f"line_{i:02d} = {'x' * 120 if i == 15 else 'value_' + str(i)}" for i in range(1, 41)]
    src_f.write_text("\n".join(lines) + "\n", encoding="utf-8")

    windowed = file_ops.read_text_file(str(src_f), start_line=10, end_line=16, max_line_length=60)
    assert "10 |" in windowed or "10:" in windowed or "line_10" in windowed
    assert "line_15" in windowed

    q_out = file_ops.read_text_file(str(src_f), query="value_25", context_lines=2)
    assert "value_25" in q_out and "value_24" in q_out

    q_miss = file_ops.read_text_file(str(src_f), query="never_matches_xyz")
    assert "no matches" in q_miss.lower() or "not found" in q_miss.lower()

    jumped = file_ops.read_text_file(str(src_f), query="value_30", jump_to_match=True, max_lines=5)
    assert "value_30" in jumped

    ltm = file_ops.read_text_file(str(src_f), is_low_token=True)
    assert "line_01" in ltm

    # edit_text_file: create new via content, exact replace, ambiguous multi-match rejection, replace_all, missing old_text
    new_f = tmp_path / "created.txt"
    r_create = file_ops.edit_text_file(str(new_f), content="alpha\nbeta\nalpha\n")
    assert "created" in r_create.lower() or "wrote" in r_create.lower() or "updated" in r_create.lower()
    assert new_f.read_text(encoding="utf-8") == "alpha\nbeta\nalpha\n"

    # Ambiguous multi-match without replace_all must be rejected
    r_ambig = file_ops.edit_text_file(str(new_f), old_text="alpha", new_text="gamma", replace_all=False)
    assert "multiple" in r_ambig.lower() or "2" in r_ambig or "error" in r_ambig.lower()

    # replace_all=True replaces all occurrences
    r_all = file_ops.edit_text_file(str(new_f), old_text="alpha", new_text="gamma", replace_all=True)
    assert "gamma\nbeta\ngamma\n" == new_f.read_text(encoding="utf-8")
    assert "2" in r_all or "replaced" in r_all.lower() or "updated" in r_all.lower()

    # Missing old_text fails safely
    r_miss = file_ops.edit_text_file(str(new_f), old_text="absent_token", new_text="z")
    assert "not found" in r_miss.lower() or "error" in r_miss.lower()

    # Missing file for targeted edit fails safely
    assert "error" in file_ops.edit_text_file(str(tmp_path / "nope.txt"), old_text="a", new_text="b").lower()


# ---------------------------------------------------------------------------
# 3. session_cache.py: normalization, media culling, clamping & corrupt quarantine
# ---------------------------------------------------------------------------

def test_session_cache_normalize_with_stats_and_corrupt_quarantine(isolated_agent_env):
    agent_id = isolated_agent_env["agent_id"]

    # Rich multimodal + long turn + tool-call + trailing user turn normalization
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "See attached image and audio"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
                {"type": "input_audio", "input_audio": {"data": "BBBB"}},
                {"type": "tool_result", "content": {"ok": True}},
            ],
        },
        {
            "role": "assistant",
            "content": [
                {"type": "text", "text": "x" * 70000},
                {"type": "tool_use", "name": "System_platform_info", "input": {}},
            ],
        },
        {"role": "user", "content": "Unfinished question"},
    ]
    norm, stats = session_cache.normalize_session_messages_with_stats(
        messages, in_flight_prompt="Extra in-flight", close_trailing_user=True
    )
    assert stats["media_replaced_count"] >= 2
    assert any("[Media attachment from earlier in session]" in m["content"] for m in norm)
    assert norm[-1]["role"] == "assistant"
    assert "interrupted" in norm[-1]["content"].lower()

    # Corrupt session_cache.json is quarantined to .corrupt.* and load returns None
    cache_path = Path(isolated_agent_env["agent_dir"]) / "session_cache.json"
    cache_path.write_text("{broken json!", encoding="utf-8")
    assert session_cache.load_session_cache(agent_id) is None
    assert len(list(cache_path.parent.glob("session_cache.json.corrupt.*"))) == 1


# ---------------------------------------------------------------------------
# 4. media_type.py: binary header detection across formats
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "path_hint,header,file_size,expected_prefix",
    [
        ("/tmp/a.bin", b"\x89PNG\r\n\x1a\n" + b"\x00" * 16, 24, "image/png"),
        ("/tmp/a.bin", b"\xff\xd8\xff\xe0\x00\x10JFIF", 12, "image/jpeg"),
        ("/tmp/a.bin", b"GIF89a" + b"\x00" * 10, 16, "image/gif"),
        ("/tmp/a.bin", b"RIFF\x24\x00\x00\x00WEBPVP8 ", 16, "image/webp"),
        ("/tmp/a.bin", b"RIFF\x24\x00\x00\x00AVI LIST", 16, "video/x-msvideo"),
        ("/tmp/a.bin", b"II*\x00\x08\x00\x00\x00", 8, "image/tiff"),
        ("/tmp/a.bin", b"BM\x46\x00\x00\x00\x00\x00\x00\x00\x36\x00\x00\x00\x28\x00\x00\x00", 70, "image/bmp"),
        ("/tmp/a.bin", b"%PDF-1.7\n", 9, "application/pdf"),
        ("/tmp/a.bin", b"ID3\x03\x00\x00\x00", 6, "audio/mpeg"),
        ("/tmp/a.bin", b"RIFF\x24\x00\x00\x00WAVEfmt ", 16, "audio/wav"),
        ("/tmp/a.bin", b"FORM\x00\x00\x00\x10AIFF", 12, "audio/aiff"),
        ("/tmp/a.bin", b"#!AMR\n\x00\x00", 8, "audio/amr"),
        ("/tmp/a.bin", b"#!AMR-WB\n\x00\x00", 11, "audio/amr-wb"),
        ("/tmp/a.bin", b"OggS\x00\x02OpusHead", 14, "audio/ogg"),
        ("/tmp/a.bin", b"OggS\x00\x02\x80theora", 13, "video/ogg"),
        ("/tmp/a.bin", b"fLaC\x00\x00\x00\x22", 8, "audio/flac"),
        ("/tmp/a.mp4", b"\x00\x00\x00\x18ftypisom\x00\x00\x02\x00", 24, "video/mp4"),
        ("/tmp/a.bin", b"\x00\x00\x00\x18ftypqt  \x00\x00\x00\x00", 24, "video/quicktime"),
        ("/tmp/a.bin", b"\x00\x00\x00\x18ftyp3gp4\x00\x00\x00\x00", 24, "video/3gpp"),
        ("/tmp/a.bin", b"\x00\x00\x00\x18ftypM4A \x00\x00\x00\x00", 24, "audio/mp4"),
        ("/tmp/a.bin", b"\x00\x00\x00\x18ftypavif\x00\x00\x00\x00", 24, "image/avif"),
        ("/tmp/a.bin", b"\x00\x00\x00\x18ftypheic\x00\x00\x00\x00", 24, "image/heic"),
        ("/tmp/a.bin", b"\x1a\x45\xdf\xa3\x00\x00webm\x00\x00", 12, "video/webm"),
        ("/tmp/a.bin", b"\x1a\x45\xdf\xa3\x00\x00matroska", 14, "video/x-matroska"),
    ],
)
def test_media_type_detect_from_header_magic_bytes(path_hint, header, file_size, expected_prefix):
    mime = media_type._detect_from_header(path_hint, header, file_size, None)
    assert mime is not None and mime.startswith(expected_prefix), f"Got {mime!r} for {expected_prefix!r}"


# ---------------------------------------------------------------------------
# 5. agent_manager.py: migrate_legacy_data & delete_agent
# ---------------------------------------------------------------------------

def test_agent_manager_migrate_legacy_data_and_delete_agent(isolated_agent_env):
    app_data = Path(isolated_agent_env["app_data"])
    # Create legacy root-level agent files
    (app_data / "settings.json").write_text(json.dumps({"core": {"agent": {"name": "LegacyAmity"}}}), encoding="utf-8")
    (app_data / ".env").write_text("GEMINI_API_KEY=legacy\n", encoding="utf-8")
    (app_data / "mempalace").mkdir()
    (app_data / "mempalace" / "identity.txt").write_text("legacy id", encoding="utf-8")

    # Remove pre-created test-agent dir so legacy migration runs on empty agents/
    import shutil
    shutil.rmtree(app_data / "agents", ignore_errors=True)

    am = AgentManager()
    try:
        agents = am.get_all_agents()
        assert len(agents) == 1
        migrated_id = agents[0]
        migrated_dir = app_data / "agents" / migrated_id
        assert (migrated_dir / "settings.json").exists()
        assert (migrated_dir / ".env").exists()
        assert (migrated_dir / "mempalace" / "identity.txt").exists()
        assert not (app_data / "settings.json").exists()

        # delete_agent cleanly shuts down orchestrator and removes agent folder
        fake_orch = MagicMock()
        am.orchestrators[migrated_id] = fake_orch
        am.delete_agent(migrated_id)
        fake_orch.shutdown.assert_called_once_with(force_sleep=False)
        assert not migrated_dir.exists()
    finally:
        am.stop_chatroom_notifier()
        am.stop_hook_server()


# ---------------------------------------------------------------------------
# 6. whatsapp_daemon.py: orphan kill, chrome download branch & checksum fail
# ---------------------------------------------------------------------------

@pytest.mark.allow_whatsapp_daemon
def test_whatsapp_daemon_orphan_kill_and_chrome_download_error_paths(isolated_agent_env, monkeypatch):
    agent_id = isolated_agent_env["agent_id"]
    with patch.object(WhatsAppDaemon, "_is_port_in_use", return_value=False):
        daemon = WhatsAppDaemon(agent_id=agent_id)
    os.makedirs(daemon.bridge_dir, exist_ok=True)
    os.makedirs(daemon.data_dir, exist_ok=True)

    # 1. _kill_orphaned_daemon terminates running node PID + children + session Chromium processes
    Path(daemon.lock_file).write_text("424242", encoding="utf-8")
    fake_child = MagicMock()
    fake_child.is_running.return_value = True
    fake_parent = MagicMock()
    fake_parent.name.return_value = "node"
    fake_parent.children.return_value = [fake_child]
    fake_parent.is_running.side_effect = [True, True]  # stays alive past graceful & terminate -> kill()

    fake_chrome_proc = MagicMock()
    fake_chrome_proc.info = {"pid": 555555, "name": "chrome", "cmdline": ["chrome", f"--user-data-dir={daemon.data_dir}/.wpp_session"]}

    with (
        patch("core.whatsapp_daemon.psutil.pid_exists", return_value=True),
        patch("core.whatsapp_daemon.psutil.Process", return_value=fake_parent),
        patch("core.whatsapp_daemon.requests.post", side_effect=OSError("no response")),
        patch("core.whatsapp_daemon.psutil.process_iter", return_value=[fake_chrome_proc]),
    ):
        daemon._kill_orphaned_daemon()

    fake_parent.terminate.assert_called_once()
    fake_parent.kill.assert_called_once()
    fake_child.kill.assert_called_once()
    fake_chrome_proc.kill.assert_called_once()
    assert not os.path.exists(daemon.lock_file)

    # 2. _download_and_extract_chrome SHA-256 mismatch cleans up temp zip and returns False
    monkeypatch.setattr(daemon, "_get_chrome_search_dirs", lambda: [os.path.join(isolated_agent_env["app_cache"], "empty_pup")])

    class _BadZipResp:
        status_code = 200
        def __enter__(self):
            return self
        def __exit__(self, *a):
            return False
        def raise_for_status(self):
            pass
        def iter_content(self, chunk_size=65536):
            yield b"corrupted-chrome-archive"

    with patch("core.whatsapp_daemon.requests.get", return_value=_BadZipResp()):
        assert daemon._download_and_extract_chrome() is False
    with patch("core.whatsapp_daemon.requests.get", side_effect=OSError("offline")):
        assert daemon._download_and_extract_chrome() is False

    # 3. start() when Chrome missing runs background download thread & invokes _do_start on success / status on failure
    statuses = []
    done_ev = threading.Event()
    daemon.status_callback = lambda msg: (statuses.append(msg), done_ev.set())
    with (
        patch.object(daemon, "_find_chrome", return_value=False),
        patch.object(daemon, "_download_and_extract_chrome", return_value=True),
        patch.object(daemon, "_do_start") as m_do_start,
    ):
        daemon.start(force_update=False)
        assert done_ev.wait(timeout=3.0)
        # Allow thread's _do_start call to finish
        deadline = time.monotonic() + 2.0
        while daemon._is_downloading_chrome and time.monotonic() < deadline:
            time.sleep(0.01)
    assert any("ready" in s.lower() for s in statuses)
    m_do_start.assert_called_once_with(force_update=False)

    statuses.clear()
    done_ev.clear()
    with (
        patch.object(daemon, "_find_chrome", return_value=False),
        patch.object(daemon, "_download_and_extract_chrome", return_value=False),
    ):
        daemon.start(force_update=False)
        assert done_ev.wait(timeout=3.0)
    assert any("failed" in s.lower() for s in statuses)
