"""Security & reliability regression tests for Remediation Sprint 1A.

Covers:
- WS5-01: WhatsApp bridge loopback bind, bearer token auth, removal of /eval & unsafe Chromium flags
- WS5-02: Browser_navigate SSRF & scheme blocking + Playwright route SSRF interceptor
- WS5-03: Pinned wppconnect-wa.js release URL, mandatory SHA-256 verification, atomic replace, default-off auto-update
- WS5-04: Outbound file path confinement for WhatsApp_send and Browser_upload
- WS5-07: CGNAT IP blocking, hop-by-hop redirect SSRF prevention, DNS pinning, 20 MB image cap
- WS5-12: AddressBookManager.lookup_by_number degenerate empty/short-suffix collision prevention
- WS5-20: Browser_type fast-fill on contenteditable elements (instant=True)
"""

from __future__ import annotations

import asyncio
import hashlib
import ipaddress
import json
import os
import socket
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from core import web_markdown
from core.address_book import AddressBookManager
from core.browser_manager import BrowserManager
from core.whatsapp_daemon import (
    WPP_EXPECTED_SHA256,
    WPP_WA_JS_URL,
    WPP_WA_JS_VERSION,
    WhatsAppDaemon,
    validate_outbound_file_path,
)
from engrams.tools.browser.engram.tool import (
    MAX_IMAGE_DOWNLOAD_BYTES,
    BrowserSkill,
)
from tools.whatsapp_tool import WhatsAppSkill


def _mock_addrinfo(ip: str, port: int = 443):
    family = socket.AF_INET6 if ":" in ip else socket.AF_INET
    sockaddr = (ip, port, 0, 0) if family == socket.AF_INET6 else (ip, port)
    return [(family, socket.SOCK_STREAM, 6, "", sockaddr)]


# =============================================================================
# WS5-01 — WhatsApp Bridge Auth, Loopback Binding & Removal of /eval
# =============================================================================


class TestWS501WhatsAppBridgeAuth:
    @pytest.mark.allow_whatsapp_daemon
    def test_daemon_generates_per_launch_token_and_passes_via_env_only(self, tmp_path):
        daemon = WhatsAppDaemon(port=3091, agent_id="agent-ws501")
        src_bridge = tmp_path / "src_bridge"
        src_bridge.mkdir()
        (src_bridge / "server.js").write_text("// stub\n", encoding="utf-8")
        daemon.source_bridge_dir = str(src_bridge)
        daemon.bridge_dir = str(tmp_path / "bridge")
        daemon.data_dir = str(tmp_path / "data")
        daemon.lock_file = str(tmp_path / "bridge" / "daemon.pid")
        daemon.port_file = str(tmp_path / "bridge" / "daemon.port")
        initial_token = daemon.auth_token
        assert isinstance(initial_token, str) and len(initial_token) >= 32
        assert daemon.get_headers() == {"Authorization": f"Bearer {initial_token}"}
        assert WhatsAppDaemon.get_auth_headers("agent-ws501") == {
            "Authorization": f"Bearer {initial_token}"
        }

        captured = {}

        def fake_popen(cmd, **kwargs):
            captured["cmd"] = cmd
            captured["env"] = kwargs.get("env", {})
            proc = MagicMock()
            proc.pid = 424242
            proc.stdout = MagicMock()
            proc.stdout.readline.return_value = ""
            proc.stderr = MagicMock()
            proc.stderr.readline.return_value = ""
            proc.poll.return_value = 0
            proc.wait.return_value = 0
            return proc

        status_resp = MagicMock()
        status_resp.status_code = 200
        status_resp.json.return_value = {"ready": True}

        with (
            patch.object(daemon, "_kill_orphaned_daemon"),
            patch.object(daemon, "_ensure_chrome_executable_permissions"),
            patch.object(daemon, "_find_chrome_executable", return_value=None),
            patch("subprocess.Popen", side_effect=fake_popen),
            patch("requests.get", return_value=status_resp) as mock_get,
        ):
            daemon._do_start(force_update=False)

        # Token rotates on launch, is passed via env, and NEVER appears on CLI args
        assert daemon.auth_token != initial_token
        assert captured["env"]["WA_BRIDGE_AUTH_TOKEN"] == daemon.auth_token
        assert captured["env"]["WA_JS_EXPECTED_SHA256"] == WPP_EXPECTED_SHA256
        assert all(daemon.auth_token not in str(arg) for arg in captured["cmd"])

        # Ready poll includes Authorization Bearer header
        mock_get.assert_called()
        _, kwargs = mock_get.call_args
        assert kwargs["headers"] == {"Authorization": f"Bearer {daemon.auth_token}"}

    def test_whatsapp_tool_sends_bearer_headers_on_bridge_calls(self, tmp_path):
        mock_orch = MagicMock()
        mock_orch.agent_id = "agent-ws501-tool"
        mock_orch.settings_manager = MagicMock()
        mock_orch.settings_manager.get.return_value = False

        daemon_inst = MagicMock()
        daemon_inst.base_url = "http://localhost:3092"
        daemon_inst.data_dir = str(tmp_path / "wa_data")
        daemon_inst.is_downloading_chrome = False
        daemon_inst.get_headers.return_value = {"Authorization": "Bearer test-secret-xyz"}

        status_resp = MagicMock()
        status_resp.status_code = 200
        status_resp.json.return_value = {"ready": True}

        post_resp = MagicMock()
        post_resp.status_code = 200
        post_resp.json.return_value = {"success": True}

        with patch("core.whatsapp_daemon.WhatsAppDaemon", return_value=daemon_inst):
            tool = WhatsAppSkill(orchestrator=mock_orch)

        with (
            patch("requests.get", return_value=status_resp) as mock_get,
            patch("requests.post", return_value=post_resp) as mock_post,
        ):
            res = tool.execute("send", target="123456789@c.us", message="hi")

        assert "successfully" in res
        assert mock_get.call_args[1]["headers"] == {"Authorization": "Bearer test-secret-xyz"}
        assert mock_post.call_args[1]["headers"] == {"Authorization": "Bearer test-secret-xyz"}

    def test_settings_panel_polling_uses_whatsapp_auth_headers(self):
        settings_panel_path = Path(__file__).resolve().parents[1] / "src" / "gui" / "settings_panel.py"
        src = settings_panel_path.read_text(encoding="utf-8")
        assert "WhatsAppDaemon.get_auth_headers(agent_id)" in src

    def test_server_js_has_no_eval_and_binds_loopback(self):
        server_js_path = (
            Path(__file__).resolve().parents[1] / "src" / "tools" / "whatsapp_node" / "server.js"
        )
        src = server_js_path.read_text(encoding="utf-8")
        assert "app.post('/eval'" not in src
        assert 'app.post("/eval"' not in src
        assert "--disable-web-security" not in src
        assert "setBypassCSP(true)" not in src
        assert "app.listen(port, '127.0.0.1'" in src


# =============================================================================
# WS5-02 — Browser_navigate SSRF & Scheme Blocking + Route Interceptor
# =============================================================================


class TestWS502BrowserNavigateSSRF:
    @pytest.mark.parametrize(
        "blocked_url",
        [
            "file:///etc/passwd",
            "FILE:///home/user/.ssh/id_rsa",
            "data:text/html,<script>alert(1)</script>",
            "javascript:alert(1)",
            "about:blank",
            "chrome://settings",
            "view-source:https://example.com",
            "ftp://example.com/file.txt",
            "http://127.0.0.1:3000/unread",
            "http://localhost:3000/status",
            "http://169.254.169.254/latest/meta-data/",
            "http://100.64.0.1/internal",
            "http://100.100.100.200/latest/meta-data/",
            "http://[::1]:3000/",
        ],
    )
    def test_navigate_blocks_disallowed_schemes_and_private_targets(self, blocked_url):
        bm = BrowserManager(orchestrator=SimpleNamespace(agent_id="agent-ws502", agent_name="Amity", settings_manager=None))
        bm._ensure_browser_async = AsyncMock()
        res = asyncio.run(bm._navigate_async(blocked_url))
        assert isinstance(res, dict)
        assert "error" in res
        assert res["error"].startswith("Error:")
        bm._ensure_browser_async.assert_not_awaited()

    def test_navigate_blocks_dns_resolved_private_ip(self, monkeypatch):
        monkeypatch.setattr(
            socket,
            "getaddrinfo",
            lambda host, port, *a, **kw: _mock_addrinfo("10.0.0.5", port or 443),
        )
        bm = BrowserManager(orchestrator=SimpleNamespace(agent_id="agent-ws502", agent_name="Amity", settings_manager=None))
        bm._ensure_browser_async = AsyncMock()
        res = asyncio.run(bm._navigate_async("https://rebind.evil.example/secret"))
        assert isinstance(res, dict)
        assert "SSRF" in res["error"]
        bm._ensure_browser_async.assert_not_awaited()

    def test_navigate_allows_public_http_and_https(self, monkeypatch):
        monkeypatch.setattr(
            socket,
            "getaddrinfo",
            lambda host, port, *a, **kw: _mock_addrinfo("93.184.216.34", port or 443),
        )
        bm = BrowserManager(orchestrator=SimpleNamespace(agent_id="agent-ws502", agent_name="Amity", settings_manager=None))
        safe_url, err = bm.validate_navigation_url("example.com/docs")
        assert err is None
        assert safe_url == "https://example.com/docs"

    def test_route_ssrf_interceptor_aborts_private_and_file_requests(self, monkeypatch):
        def fake_getaddrinfo(host, port, *a, **kw):
            if host == "public.example.com":
                return _mock_addrinfo("93.184.216.34", port or 443)
            return _mock_addrinfo("127.0.0.1", port or 80)

        monkeypatch.setattr(socket, "getaddrinfo", fake_getaddrinfo)
        bm = BrowserManager(orchestrator=SimpleNamespace(agent_id="agent-ws502", agent_name="Amity", settings_manager=None))

        # 1. Subresource to internal host -> aborted
        route_internal = MagicMock()
        route_internal.request.url = "http://internal.corp/api"
        route_internal.request.is_navigation_request.return_value = False
        route_internal.abort = AsyncMock()
        route_internal.continue_ = AsyncMock()
        asyncio.run(bm._handle_route_ssrf(route_internal))
        route_internal.abort.assert_awaited_once_with("blockedbyclient")
        route_internal.continue_.assert_not_awaited()

        # 2. Navigation to file:// -> aborted
        route_file = MagicMock()
        route_file.request.url = "file:///etc/passwd"
        route_file.request.is_navigation_request.return_value = True
        route_file.abort = AsyncMock()
        route_file.continue_ = AsyncMock()
        asyncio.run(bm._handle_route_ssrf(route_file))
        route_file.abort.assert_awaited_once_with("blockedbyclient")

        # 3. Navigation to data: -> aborted; inline data: image subresource -> allowed
        route_data_nav = MagicMock()
        route_data_nav.request.url = "data:text/html,<h1>hi</h1>"
        route_data_nav.request.is_navigation_request.return_value = True
        route_data_nav.abort = AsyncMock()
        route_data_nav.continue_ = AsyncMock()
        asyncio.run(bm._handle_route_ssrf(route_data_nav))
        route_data_nav.abort.assert_awaited_once_with("blockedbyclient")

        route_data_img = MagicMock()
        route_data_img.request.url = "data:image/png;base64,iVBORw0KGgo="
        route_data_img.request.is_navigation_request.return_value = False
        route_data_img.abort = AsyncMock()
        route_data_img.continue_ = AsyncMock()
        asyncio.run(bm._handle_route_ssrf(route_data_img))
        route_data_img.continue_.assert_awaited_once()

        # 4. Public HTTPS request -> allowed
        route_pub = MagicMock()
        route_pub.request.url = "https://public.example.com/app.js"
        route_pub.request.is_navigation_request.return_value = False
        route_pub.abort = AsyncMock()
        route_pub.continue_ = AsyncMock()
        asyncio.run(bm._handle_route_ssrf(route_pub))
        route_pub.continue_.assert_awaited_once()

        # 5. Explicitly allowlisted local target -> allowed
        bm._get_setting = lambda key, default=None: (
            ["127.0.0.1", "localhost"] if key == "ssrf-allowlist" else default
        )
        route_allow = MagicMock()
        route_allow.request.url = "http://localhost:8080/app"
        route_allow.request.is_navigation_request.return_value = True
        route_allow.abort = AsyncMock()
        route_allow.continue_ = AsyncMock()
        asyncio.run(bm._handle_route_ssrf(route_allow))
        route_allow.continue_.assert_awaited_once()

    def test_browser_skill_blocks_file_url_before_camoucat_download(self):
        mock_orch = MagicMock()
        mock_orch.agent_id = "agent-ws502-skill"
        mock_orch.pulse_engine = MagicMock()

        skill = BrowserSkill(orchestrator=mock_orch)
        with patch.object(skill.manager, "ensure_camoucat_async_download") as mock_dl:
            res = skill.execute("navigate", url="file:///etc/passwd")
        assert isinstance(res, dict)
        assert "error" in res
        assert "file://" in res["error"].lower()
        mock_dl.assert_not_called()


# =============================================================================
# WS5-03 — Pinned wppconnect-wa.js Release & Mandatory SHA-256 Verification
# =============================================================================


class TestWS503WppUpdateVerification:
    def test_wpp_url_is_version_pinned_not_latest(self):
        assert f"/releases/download/v{WPP_WA_JS_VERSION}/wppconnect-wa.js" in WPP_WA_JS_URL
        assert "releases/latest/download" not in WPP_WA_JS_URL
        assert len(WPP_EXPECTED_SHA256) == 64

    def test_update_engine_asset_disabled_by_default_when_setting_unset(self):
        daemon = WhatsAppDaemon(port=3093, agent_id="agent-ws503-default")
        fake_settings = MagicMock()
        fake_settings.get.side_effect = lambda key, default=None: default

        with (
            patch("core.whatsapp_daemon.SettingsManager", return_value=fake_settings),
            patch("requests.get") as mock_get,
        ):
            assert daemon.update_engine_asset(force=False) is False
        mock_get.assert_not_called()

    def test_update_engine_asset_rejects_checksum_mismatch_without_clobbering_existing(self):
        daemon = WhatsAppDaemon(port=3094, agent_id="agent-ws503-mismatch")
        os.makedirs(daemon.data_dir, exist_ok=True)
        existing_file = Path(daemon.data_dir) / "wppconnect-wa.js"
        existing_file.write_bytes(b"// trusted existing bundle")

        bad_resp = MagicMock()
        bad_resp.status_code = 200
        bad_resp.content = b"alert('compromised');" * 5000

        with patch("requests.get", return_value=bad_resp) as mock_get:
            ok = daemon.update_engine_asset(force=True)

        assert ok is False
        mock_get.assert_called_once_with(WPP_WA_JS_URL, timeout=30)
        assert existing_file.read_bytes() == b"// trusted existing bundle"

    def test_update_engine_asset_installs_atomically_on_valid_sha256(self):
        daemon = WhatsAppDaemon(port=3095, agent_id="agent-ws503-valid")
        os.makedirs(daemon.data_dir, exist_ok=True)
        payload = b"/* verified wa-js */" * 4000
        payload_hash = hashlib.sha256(payload).hexdigest()

        good_resp = MagicMock()
        good_resp.status_code = 200
        good_resp.content = payload

        with (
            patch("core.whatsapp_daemon.WPP_EXPECTED_SHA256", payload_hash),
            patch("requests.get", return_value=good_resp),
        ):
            ok = daemon.update_engine_asset(force=True)

        assert ok is True
        dst = Path(daemon.data_dir) / "wppconnect-wa.js"
        assert dst.read_bytes() == payload
        # Ensure no stray temp files remain
        stray = [p for p in Path(daemon.data_dir).iterdir() if p.name.endswith(".tmp")]
        assert stray == []


# =============================================================================
# WS5-04 — Outbound File Confinement (WhatsApp_send & Browser_upload)
# =============================================================================


class TestWS504OutboundFileConfinement:
    def test_allows_agent_sandboxed_directories_and_blocks_sensitive_and_symlinks(
        self, tmp_path, monkeypatch
    ):
        fake_home = tmp_path / "home"
        fake_home.mkdir()
        monkeypatch.setenv("HOME", str(fake_home))

        # Approved agent sandboxed folders
        docs_dir = fake_home / "Documents" / "Amity"
        pics_dir = fake_home / "Pictures" / "Amity"
        dl_dir = fake_home / "Downloads" / "Amity"
        for d in (docs_dir, pics_dir, dl_dir):
            d.mkdir(parents=True)

        ok_doc = docs_dir / "report.pdf"
        ok_doc.write_bytes(b"%PDF-1.7\nhello")
        ok_pic = pics_dir / "photo.png"
        ok_pic.write_bytes(b"\x89PNG\r\n\x1a\n")
        ok_dl = dl_dir / "archive.txt"
        ok_dl.write_text("safe text", encoding="utf-8")

        for allowed_file in (ok_doc, ok_pic, ok_dl):
            real_p, err = validate_outbound_file_path(
                str(allowed_file), agent_id="agent-a", agent_name="Amity"
            )
            assert err is None
            assert real_p == os.path.realpath(str(allowed_file))

        # Sensitive files outside allowed dirs
        ssh_dir = fake_home / ".ssh"
        ssh_dir.mkdir()
        ssh_key = ssh_dir / "id_rsa"
        ssh_key.write_text("PRIVATE KEY", encoding="utf-8")
        real_p, err = validate_outbound_file_path(
            str(ssh_key), agent_id="agent-a", agent_name="Amity"
        )
        assert real_p is None and err and "denied" in err.lower()

        # Sensitive file even inside an approved folder (.env, api_keys.json)
        env_inside = docs_dir / ".env"
        env_inside.write_text("SECRET=123", encoding="utf-8")
        real_p, err = validate_outbound_file_path(
            str(env_inside), agent_id="agent-a", agent_name="Amity"
        )
        assert real_p is None and err and "denied" in err.lower()

        api_keys_inside = docs_dir / "api_keys.json"
        api_keys_inside.write_text('{"openai":"sk-test"}', encoding="utf-8")
        real_p, err = validate_outbound_file_path(
            str(api_keys_inside), agent_id="agent-a", agent_name="Amity"
        )
        assert real_p is None and err and "denied" in err.lower()

        # Symlink inside approved dir pointing outside -> blocked via realpath()
        outside_secret = tmp_path / "outside_secret.txt"
        outside_secret.write_text("top secret", encoding="utf-8")
        symlink_escape = docs_dir / "innocent.txt"
        symlink_escape.symlink_to(outside_secret)
        real_p, err = validate_outbound_file_path(
            str(symlink_escape), agent_id="agent-a", agent_name="Amity"
        )
        assert real_p is None and err and "denied" in err.lower()

        # Symlink inside approved dir pointing to ~/.ssh/id_rsa -> blocked
        symlink_ssh = docs_dir / "key_alias.txt"
        symlink_ssh.symlink_to(ssh_key)
        real_p, err = validate_outbound_file_path(
            str(symlink_ssh), agent_id="agent-a", agent_name="Amity"
        )
        assert real_p is None and err and "denied" in err.lower()

        # Other agent's media directory -> blocked (cross-agent isolation)
        from config import paths

        other_media = Path(paths.get_browser_screenshot_dir("agent-b"))
        other_media.mkdir(parents=True, exist_ok=True)
        other_file = other_media / "other.png"
        other_file.write_bytes(b"\x89PNG\r\n\x1a\n")
        real_p, err = validate_outbound_file_path(
            str(other_file), agent_id="agent-a", agent_name="Amity"
        )
        assert real_p is None and err and "another agent" in err.lower()

        # Own agent's media directory -> allowed
        own_media = Path(paths.get_browser_screenshot_dir("agent-a"))
        own_media.mkdir(parents=True, exist_ok=True)
        own_file = own_media / "shot.png"
        own_file.write_bytes(b"\x89PNG\r\n\x1a\n")
        real_p, err = validate_outbound_file_path(
            str(own_file), agent_id="agent-a", agent_name="Amity"
        )
        assert err is None and real_p == os.path.realpath(str(own_file))

    def test_whatsapp_send_blocks_disallowed_media_path_and_allows_agent_uploads(
        self, tmp_path, monkeypatch
    ):
        fake_home = tmp_path / "home"
        (fake_home / ".ssh").mkdir(parents=True)
        ssh_key = fake_home / ".ssh" / "id_rsa"
        ssh_key.write_text("SECRET_KEY", encoding="utf-8")
        monkeypatch.setenv("HOME", str(fake_home))

        mock_orch = MagicMock()
        mock_orch.agent_id = "agent-ws504-wa"
        mock_orch.settings_manager = MagicMock()
        mock_orch.settings_manager.get.side_effect = lambda k, d=None: (
            "Amity" if k == "core.agent.name" else d
        )

        wa_data_dir = tmp_path / "wa_data"
        uploads_dir = wa_data_dir / "uploads"
        uploads_dir.mkdir(parents=True)
        ok_img = uploads_dir / "cat.jpg"
        ok_img.write_bytes(b"\xff\xd8\xff\xe0hello")

        daemon_inst = MagicMock()
        daemon_inst.base_url = "http://localhost:3096"
        daemon_inst.data_dir = str(wa_data_dir)
        daemon_inst.is_downloading_chrome = False
        daemon_inst.get_headers.return_value = {"Authorization": "Bearer tok"}

        status_resp = MagicMock()
        status_resp.json.return_value = {"ready": True}
        post_resp = MagicMock()
        post_resp.json.return_value = {"success": True}

        with patch("core.whatsapp_daemon.WhatsAppDaemon", return_value=daemon_inst):
            tool = WhatsAppSkill(orchestrator=mock_orch)

        with (
            patch("requests.get", return_value=status_resp),
            patch("requests.post", return_value=post_resp) as mock_post,
        ):
            # Disallowed sensitive file -> rejected before POST
            denied = tool.execute("send", target="123456789@c.us", media_path=str(ssh_key))
            assert "denied" in denied.lower()
            mock_post.assert_not_called()

            # Allowed upload inside agent uploads dir -> succeeds
            ok_res = tool.execute("send", target="123456789@c.us", media_path=str(ok_img))
            assert "successfully" in ok_res
            mock_post.assert_called_once()

    def test_browser_upload_blocks_sensitive_files_before_launching_browser(
        self, tmp_path, monkeypatch
    ):
        fake_home = tmp_path / "home"
        (fake_home / ".aws").mkdir(parents=True)
        aws_creds = fake_home / ".aws" / "credentials"
        aws_creds.write_text("[default]\naws_secret_access_key=xyz", encoding="utf-8")
        monkeypatch.setenv("HOME", str(fake_home))

        bm = BrowserManager(orchestrator=SimpleNamespace(agent_id="agent-ws504-browser", agent_name="Amity", settings_manager=None))
        bm._ensure_browser_async = AsyncMock()

        res = asyncio.run(bm._upload_async(str(aws_creds)))
        assert isinstance(res, dict)
        assert "denied" in res["error"].lower()
        bm._ensure_browser_async.assert_not_awaited()


# =============================================================================
# WS5-07 — CGNAT Gap, Redirect Bypass, Unbounded Disk Fill & DNS Pinning
# =============================================================================


class TestWS507SsrfAndDownloadHardening:
    @pytest.mark.parametrize(
        "cgnat_or_non_global_ip",
        [
            "100.64.0.1",
            "100.100.100.200",  # Alibaba Cloud metadata (RFC 6598 CGNAT)
            "100.127.255.254",
            "::ffff:100.64.0.1",
            "192.0.2.1",        # TEST-NET-1
            "198.18.0.1",       # Benchmarking
            "127.0.0.1",
            "169.254.169.254",
        ],
    )
    def test_is_forbidden_ip_blocks_cgnat_and_non_global(self, cgnat_or_non_global_ip):
        ip_obj = ipaddress.ip_address(cgnat_or_non_global_ip)
        assert web_markdown._is_forbidden_ip(ip_obj) is True

    @pytest.mark.parametrize("public_ip", ["93.184.216.34", "1.1.1.1", "2606:2800:220:1:248:1893:25c8:1946"])
    def test_is_forbidden_ip_allows_global_public_ips(self, public_ip):
        ip_obj = ipaddress.ip_address(public_ip)
        assert web_markdown._is_forbidden_ip(ip_obj) is False

    def test_web_markdown_blocks_302_redirect_to_localhost_before_sending_second_request(
        self, monkeypatch
    ):
        def fake_getaddrinfo(host, port, *a, **kw):
            if host == "public.example.com":
                return _mock_addrinfo("93.184.216.34", port or 443)
            return _mock_addrinfo("127.0.0.1", port or 80)

        monkeypatch.setattr(socket, "getaddrinfo", fake_getaddrinfo)

        redirect_resp = MagicMock()
        redirect_resp.status_code = 302
        redirect_resp.headers = {"Location": "http://127.0.0.1:3000/shutdown"}
        redirect_resp.url = "https://public.example.com/start"

        fake_client = MagicMock()
        fake_client.get.return_value = redirect_resp

        with patch("primp.Client", return_value=fake_client) as mock_primp_cls:
            res = web_markdown.fetch_page_as_markdown("https://public.example.com/start")

        assert res.startswith("Error:")
        assert "SSRF" in res
        # primp must be instantiated with follow_redirects=False
        assert mock_primp_cls.call_args[1]["follow_redirects"] is False
        # Must NOT have issued a second HTTP request to 127.0.0.1
        assert fake_client.get.call_count == 1

    def test_download_image_blocks_302_redirect_to_internal_ip_before_following(
        self, tmp_path, monkeypatch
    ):
        def fake_getaddrinfo(host, port, *a, **kw):
            if host == "cdn.example.com":
                return _mock_addrinfo("93.184.216.34", port or 443)
            return _mock_addrinfo("169.254.169.254", port or 80)

        monkeypatch.setattr(socket, "getaddrinfo", fake_getaddrinfo)

        skill = BrowserSkill(orchestrator=None)
        skill._get_cache_dir = lambda: str(tmp_path)

        redir = MagicMock()
        redir.status_code = 302
        redir.headers = {"Location": "http://169.254.169.254/latest/meta-data/"}
        redir.url = "https://cdn.example.com/pic.png"

        with patch("requests.get", return_value=redir) as mock_get:
            res = skill._cmd_download_image(url="https://cdn.example.com/pic.png")

        assert isinstance(res, str) and res.startswith("Error:")
        assert "SSRF" in res
        assert mock_get.call_count == 1
        assert mock_get.call_args[1]["allow_redirects"] is False

    def test_download_image_enforces_20mb_streaming_cap_and_cleans_partial_file(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.setattr(
            socket,
            "getaddrinfo",
            lambda host, port, *a, **kw: _mock_addrinfo("93.184.216.34", port or 443),
        )
        skill = BrowserSkill(orchestrator=None)
        skill._get_cache_dir = lambda: str(tmp_path)

        oversized_resp = MagicMock()
        oversized_resp.status_code = 200
        oversized_resp.headers = {}
        oversized_resp.url = "https://cdn.example.com/huge.png"
        # Stream chunks totaling > 20 MB
        one_mb = b"x" * (1024 * 1024)
        oversized_resp.iter_content.return_value = iter([one_mb] * 21)

        with patch("requests.get", return_value=oversized_resp):
            res = skill._cmd_download_image(url="https://cdn.example.com/huge.png")

        assert isinstance(res, str) and "exceeded maximum allowed" in res.lower()
        assert list(tmp_path.iterdir()) == []
        assert MAX_IMAGE_DOWNLOAD_BYTES == 20 * 1024 * 1024

    def test_pinned_dns_context_pins_urllib3_connection_target_ip(self):
        from urllib3.util import connection as urllib3_conn

        web_markdown._install_urllib3_dns_pin_hook()
        recorded = []

        def fake_orig(address, timeout=None, source_address=None, socket_options=None):
            recorded.append(address)
            return MagicMock()

        orig_saved = web_markdown._URLLIB3_ORIG_CREATE_CONNECTION
        # Re-install wrapper around fake_orig temporarily
        try:
            web_markdown._URLLIB3_ORIG_CREATE_CONNECTION = None
            urllib3_conn.create_connection = fake_orig
            with web_markdown.pinned_dns_context("rebind.example.com", ["93.184.216.34"]):
                urllib3_conn.create_connection(("rebind.example.com", 443))
            assert recorded == [("93.184.216.34", 443)]
        finally:
            web_markdown._URLLIB3_ORIG_CREATE_CONNECTION = None
            urllib3_conn.create_connection = orig_saved
            web_markdown._install_urllib3_dns_pin_hook()


# =============================================================================
# WS5-12 — AddressBookManager.lookup_by_number Whitelist Bypass Prevention
# =============================================================================


class TestWS512AddressBookLookupHardening:
    def test_rejects_empty_zero_punctuation_and_short_suffix_collisions(self, tmp_path):
        ab = AddressBookManager(agent_id="agent-ws512")
        ab.file_path = str(tmp_path / "address_book.json")
        ab.save_data(
            {
                "contacts": [
                    {"name": "EmptyNum", "phone_number": "", "relationship": "Owner"},
                    {"name": "ZeroNum", "phone_number": "000", "relationship": "Owner"},
                    {"name": "PlusOnly", "phone_number": "+", "relationship": "Owner"},
                    {"name": "ShortExt", "phone_number": "1234", "relationship": "Owner"},
                    {"name": "RealAlice", "phone_number": "+27 82 123 4567", "relationship": "Friend"},
                    {"name": "InternalBot", "phone_number": "+OA-ABCD-1234", "relationship": "Peer"},
                ]
            }
        )

        # Stranger's phone must NOT match EmptyNum, ZeroNum, PlusOnly, or ShortExt
        assert ab.lookup_by_number("27829991234@c.us") is None
        assert ab.lookup_by_number("15559990000@c.us") is None
        # Degenerate query inputs must return None
        assert ab.lookup_by_number("") is None
        assert ab.lookup_by_number("000") is None
        assert ab.lookup_by_number("+@c.us") is None
        assert ab.lookup_by_number("4567@c.us") is None

        # Valid >= 7-digit local vs international matches still work
        found_local = ab.lookup_by_number("0821234567")
        assert found_local is not None and found_local["name"] == "RealAlice"

        found_jid = ab.lookup_by_number("27821234567@c.us")
        assert found_jid is not None and found_jid["name"] == "RealAlice"

        # Exact match for short code or non-numeric +OA- UID works ONLY on exact match
        found_exact_short = ab.lookup_by_number("1234")
        assert found_exact_short is not None and found_exact_short["name"] == "ShortExt"

        found_uid = ab.lookup_by_number("+OA-ABCD-1234")
        assert found_uid is not None and found_uid["name"] == "InternalBot"
        assert ab.lookup_by_number("1234") != found_uid


# =============================================================================
# WS5-20 — Browser_type contenteditable Fast-Fill (instant=True)
# =============================================================================


class TestWS520ContentEditableFastFill:
    def test_instant_type_on_contenteditable_uses_fast_insert_not_per_char_loop(self):
        bm = BrowserManager(orchestrator=SimpleNamespace(agent_id="agent-ws520", agent_name="Amity", settings_manager=SimpleNamespace(get=lambda k, d=None: True if "humanize" in k else d)))
        bm._ensure_browser_async = AsyncMock()
        bm._extract_pruned_tree_async = AsyncMock(return_value=("Page tree", []))

        long_text = "Imgur caption " * 40  # 560 chars
        state = {"text": ""}

        async def fake_eval(script, *args):
            if "isContentEditable" in script and "execCommand" not in script and "selectNodeContents" not in script and "innerText" not in script:
                return True
            if "innerText" in script and "execCommand" not in script:
                return state["text"]
            return None

        locator = MagicMock()
        locator.count = AsyncMock(return_value=1)
        locator.wait_for = AsyncMock()
        locator.focus = AsyncMock()
        locator.fill = AsyncMock()
        locator.evaluate = AsyncMock(side_effect=fake_eval)

        page = MagicMock()
        page.locator.return_value = locator
        page.keyboard = MagicMock()
        page.keyboard.type = AsyncMock()
        page.keyboard.press = AsyncMock()

        async def fake_insert_text(val):
            state["text"] = val

        page.keyboard.insert_text = AsyncMock(side_effect=fake_insert_text)
        bm._active_page = page

        t0 = time.monotonic()
        res = asyncio.run(bm._type_text_async(1, long_text, press_enter=False, instant=True))
        elapsed = time.monotonic() - t0

        assert res == "Page tree"
        assert state["text"] == long_text
        page.keyboard.insert_text.assert_awaited_once_with(long_text)
        page.keyboard.type.assert_not_awaited()
        locator.fill.assert_not_awaited()
        assert elapsed < 2.0

    def test_instant_type_on_contenteditable_falls_back_to_dom_exec_command_if_insert_text_fails(self):
        bm = BrowserManager(orchestrator=SimpleNamespace(agent_id="agent-ws520-fb", agent_name="Amity", settings_manager=SimpleNamespace(get=lambda k, d=None: True if "humanize" in k else d)))
        bm._ensure_browser_async = AsyncMock()
        bm._extract_pruned_tree_async = AsyncMock(return_value=("Page tree", []))

        long_text = "Fallback contenteditable text " * 15
        fallback_calls = []

        async def fake_eval(script, *args):
            if "execCommand" in script:
                fallback_calls.append(args[0])
                return None
            if "isContentEditable" in script and "selectNodeContents" not in script and "innerText" not in script:
                return True
            return ""

        locator = MagicMock()
        locator.count = AsyncMock(return_value=1)
        locator.wait_for = AsyncMock()
        locator.focus = AsyncMock()
        locator.fill = AsyncMock()
        locator.evaluate = AsyncMock(side_effect=fake_eval)

        page = MagicMock()
        page.locator.return_value = locator
        page.keyboard = MagicMock()
        page.keyboard.type = AsyncMock()
        page.keyboard.insert_text = AsyncMock(side_effect=RuntimeError("insert_text unsupported"))
        bm._active_page = page

        res = asyncio.run(bm._type_text_async(1, long_text, press_enter=False, instant=True))
        assert res == "Page tree"
        assert fallback_calls == [long_text]
        page.keyboard.type.assert_not_awaited()

    def test_instant_type_on_standard_input_preserves_locator_fill(self):
        bm = BrowserManager(orchestrator=SimpleNamespace(agent_id="agent-ws520-input", agent_name="Amity", settings_manager=SimpleNamespace(get=lambda k, d=None: True if "humanize" in k else d)))
        bm._ensure_browser_async = AsyncMock()
        bm._extract_pruned_tree_async = AsyncMock(return_value=("Page tree", []))

        locator = MagicMock()
        locator.count = AsyncMock(return_value=1)
        locator.wait_for = AsyncMock()
        locator.focus = AsyncMock()
        locator.fill = AsyncMock()
        locator.evaluate = AsyncMock(return_value=False)

        page = MagicMock()
        page.locator.return_value = locator
        page.keyboard = MagicMock()
        page.keyboard.type = AsyncMock()
        page.keyboard.insert_text = AsyncMock()
        bm._active_page = page

        res = asyncio.run(bm._type_text_async(2, "hello world", press_enter=False, instant=True))
        assert res == "Page tree"
        locator.fill.assert_awaited_once_with("hello world", timeout=bm.action_timeout_ms)
        page.keyboard.type.assert_not_awaited()
        page.keyboard.insert_text.assert_not_awaited()
