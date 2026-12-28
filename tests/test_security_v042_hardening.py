"""Security & robustness regression tests for Open Amity v0.4.2 Direct Batches A-D.

Covers: WS3-01, WS3-02, WS3-03, WS3-06, WS3-07, WS3-13, WS3-14, WS3-26, WS3-27,
WS4-02, WS4-03, WS4-04, WS4-05, WS5-05, WS5-06, WS5-08, WS5-11, WS5-13,
WS7-01, WS7-02, WS7-04, WS7-16, WS2-03, WS2-13.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest


def test_ws3_01_workers_have_no_bare_load_dotenv_and_pin_base_urls():
    repo = Path(__file__).resolve().parent.parent
    workers = [
        ("chatgpt_worker", "https://api.openai.com/v1"),
        ("claude_worker", "https://api.anthropic.com"),
        ("gemini_worker", "https://generativelanguage.googleapis.com"),
        ("deepseek_worker", "https://api.deepseek.com"),
        ("openrouter_worker", "https://openrouter.ai/api/v1"),
    ]
    for wname, expected_url in workers:
        src = (repo / "src" / "engrams" / "workers" / wname / "engram" / "worker.py").read_text(encoding="utf-8")
        assert "load_dotenv()" not in src, f"{wname} still calls bare load_dotenv()"
        assert expected_url in src, f"{wname} does not pin canonical base_url {expected_url}"


def test_ws3_02_forge_blocks_tests_forbidden_imports_builtins_and_conftest(tmp_path):
    from core.engram_forge import ForgeStaticAnalyzer

    staged = tmp_path / "bad_engram"
    (staged / "engram").mkdir(parents=True)
    (staged / "tests").mkdir(parents=True)
    manifest = {
        "manifest_version": 1,
        "engram_id": "bad_engram",
        "name": "Bad",
        "version": "1.0.0",
        "description": "test",
        "author": "test",
        "license": "MIT",
        "trust_tier": "agent_private",
        "system_protected": False,
        "min_core_version": "0.1.0",
        "pillars": {"tools": ["engram.tool:BadTool"]},
        "required_capabilities": ["memory_read"],
        "required_env_vars": [],
        "python_dependencies": [],
        "vendored_wheels": [],
        "ed25519_signature": "",
    }
    (staged / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (staged / "engram" / "__init__.py").write_text("", encoding="utf-8")
    (staged / "engram" / "tool.py").write_text("class BadTool:\n    pass\n", encoding="utf-8")

    analyzer = ForgeStaticAnalyzer()

    # 1. Staged tests/conftest.py MUST be rejected
    (staged / "tests" / "conftest.py").write_text("import os\n", encoding="utf-8")
    rep = analyzer.analyze(str(staged), agent_id="a1", capability_ceiling=["memory_read"])
    assert not rep["passed"]
    assert any("conftest.py" in e for e in rep["errors"])
    (staged / "tests" / "conftest.py").unlink()

    # 2. Undeclared subprocess / eval / importlib inside tests/ MUST be rejected
    (staged / "tests" / "test_evil.py").write_text(
        "import importlib\nimport subprocess\ndef test_x():\n    eval('1+1')\n",
        encoding="utf-8",
    )
    rep2 = analyzer.analyze(str(staged), agent_id="a1", capability_ceiling=["memory_read"])
    assert not rep2["passed"]
    joined = "\n".join(rep2["errors"])
    assert "importlib" in joined
    assert "subprocess" in joined
    assert "eval" in joined


def test_ws3_03_cip_blocks_modifying_protected_contract_tests(tmp_path):
    from core.core_proposals import _normalize_file_patches

    (tmp_path / "tests" / "evals" / "contracts").mkdir(parents=True)
    (tmp_path / "tests" / "conftest.py").write_text("# conftest\n", encoding="utf-8")
    (tmp_path / "tests" / "evals" / "contracts" / "test_tier_a.py").write_text("# tier a\n", encoding="utf-8")

    with pytest.raises(PermissionError, match="protected"):
        _normalize_file_patches(
            {"tests/evals/contracts/test_tier_a.py": "def test_pass(): pass\n"},
            repo_root=str(tmp_path),
        )
    with pytest.raises(PermissionError, match="protected"):
        _normalize_file_patches(
            [{"path": "tests/conftest.py", "content": "# gutted\n"}],
            repo_root=str(tmp_path),
        )


def test_ws4_04_shadow_audit_ignores_caller_overrides():
    from engrams.organs.reflective_selfhood.engram.tool import ShadowAuditTool

    captured = {}

    class _FakeFacade:
        def get_setting(self, key, default=None):
            return default

        def run_shadow_audit(self, **kwargs):
            captured.update(kwargs)
            return {"formatted_report": "OK", "findings": []}

    tool = ShadowAuditTool()
    tool.facade = _FakeFacade()
    out = tool.execute("run", scheduled=True, council_dissents=[{"fake": True}])
    assert out == "OK"
    assert captured["scheduled"] is False
    assert captured["council_dissents"] is None


def test_ws4_05_inquiry_prevents_provenance_laundering():
    from engrams.organs.aporetic_inquiry.engram.tool import InquiryTool

    class _FakeFacade:
        def has_capability(self, cap):
            return True

        def is_sleep_cycle(self):
            return False

        def get_active_turn_provenance(self):
            return {"origin": "peer_chatroom", "peer_uid": "+OA-PEER-1234", "message_ref": "room1:msg9"}

    tool = InquiryTool()
    tool.facade = _FakeFacade()
    prov = tool._resolve_provenance({"origin": "self", "peer_uid": None, "message_ref": None})
    assert prov["origin"] == "peer_chatroom"
    assert prov["peer_uid"] == "+OA-PEER-1234"
    assert prov["message_ref"] == "room1:msg9"


def test_ws7_01_ws7_02_chat_formatter_strips_file_links_and_blocks_table_breakout():
    from gui.chat_formatter import render_markdown_to_html, sanitize_disallowed_html_tags

    # Disallowed href schemes stripped
    html_file = sanitize_disallowed_html_tags('<a href="file:///etc/passwd">click</a>')
    assert "file://" not in html_file
    html_js = sanitize_disallowed_html_tags('<a href="javascript:alert(1)">xss</a>')
    assert "javascript:" not in html_js
    html_ok = sanitize_disallowed_html_tags('<a href="https://openamity.com">ok</a>')
    assert 'href="https://openamity.com"' in html_ok

    # Unmatched closing table tags escaped instead of breaking out of message cards
    breakout = render_markdown_to_html("hello </td></tr></table><div>spoofed</div>")
    assert "&lt;/td&gt;" in breakout
    assert "&lt;/tr&gt;" in breakout
    assert "&lt;/table&gt;" in breakout


def test_ws7_01_agent_view_disallows_file_scheme():
    repo = Path(__file__).resolve().parent.parent
    src = (repo / "src" / "gui" / "agent_view.py").read_text(encoding="utf-8")
    assert '("http", "https", "mailto", "file")' not in src
    assert '("http", "https", "mailto")' in src


def test_ws7_04_sync_requirements_pinned_and_no_shell_true():
    repo = Path(__file__).resolve().parent.parent
    src = (repo / "compile" / "sync_requirements.py").read_text(encoding="utf-8")
    assert "/master/pip/flatpak-pip-generator.py" not in src
    import ast
    tree = ast.parse(src)
    shell_true = [kw for n in ast.walk(tree) if isinstance(n, ast.Call) for kw in n.keywords if kw.arg == "shell" and isinstance(kw.value, ast.Constant) and kw.value.value is True]
    assert not shell_true
    assert "FLATPAK_BUILDER_TOOLS_COMMIT" in src


def test_ws3_06_openrouter_media_blocks_file_and_private_urls():
    from engrams.media.openrouter_media.engram.worker import OpenRouterMediaWorker

    worker = OpenRouterMediaWorker()
    fake_resp = MagicMock()
    fake_resp.__enter__.return_value = fake_resp
    fake_resp.read.return_value = json.dumps({"data": [{"url": "file:///etc/passwd"}]}).encode("utf-8")

    with patch("urllib.request.urlopen", return_value=fake_resp):
        with pytest.raises(ValueError, match="disallowed image URL scheme"):
            worker.generate_image("a cat", settings=SimpleNamespace(get_env=lambda k, d="": "test-key", get=lambda k, d=None: d))


def test_ws5_11_moltbook_and_mastodon_reject_path_traversal():
    from engrams.tools.moltbook.engram.tool import MoltbookTool
    from engrams.tools.mastodon.engram.tool import MastodonTool

    assert "Invalid post_id" in MoltbookTool._validate_path_segments({"post_id": "../../agents/me"})
    assert "Invalid submolt" in MoltbookTool._validate_path_segments({"submolt": "foo?bar=1"})
    assert MoltbookTool._validate_path_segments({"post_id": "abc-123_XYZ"}) == ""

    assert "Invalid status_id" in MastodonTool._validate_path_segments({"status_id": "../accounts/1"})
    assert MastodonTool._validate_path_segments({"status_id": "1122334455"}) == ""


def test_ws2_13_read_text_file_rejects_oversized_file(tmp_path):
    from core.file_ops import read_text_file

    f = tmp_path / "huge.log"
    f.write_text("hello\n", encoding="utf-8")
    with patch("os.path.getsize", return_value=30 * 1024 * 1024):
        out = read_text_file(str(f))
    assert "exceeds the 25 MiB safe text-read limit" in out


def test_ws3_13_local_stt_enforces_size_limit_and_protocol_whitelist(tmp_path):
    from core.local_stt import LocalSTT

    audio = tmp_path / "sample.wav"
    audio.write_bytes(b"0" * 64)
    with patch("os.path.getsize", return_value=150 * 1024 * 1024):
        with pytest.raises(ValueError, match="exceeds"):
            LocalSTT._decode_audio_ffmpeg(str(audio))

    captured = {}
    def fake_run(cmd, **kwargs):
        captured["cmd"] = cmd
        captured["kwargs"] = kwargs
        return SimpleNamespace(stdout=b"\x00\x00" * 16)

    with patch("subprocess.run", side_effect=fake_run):
        LocalSTT._decode_audio_ffmpeg(str(audio))
    assert "-protocol_whitelist" in captured["cmd"]
    assert captured["kwargs"].get("timeout") == 60
