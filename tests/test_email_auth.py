"""Unit tests for `src/core/email_auth.py`:
- `build_xoauth2_string` (bytes & base64 RFC 7628)
- `OAuth2TokenManager` caching, 60s expiry refresh, HTTP error & exception paths
- `exchange_authorization_code` URL extraction, HTTP errors & exceptions
- Loopback `OAuthCallbackHandler` success, CSRF state mismatch, error & 404
- `execute_desktop_oauth_flow` full loopback flow, denial, bind error & timeout
"""

from __future__ import annotations

import base64
from http.server import HTTPServer
import socket
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from unittest.mock import MagicMock, patch

import pytest

from core.email_auth import (
    OAuth2TokenManager,
    OAuthCallbackHandler,
    build_xoauth2_string,
    exchange_authorization_code,
    execute_desktop_oauth_flow,
)


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_build_xoauth2_string_bytes_and_base64():
    raw = build_xoauth2_string("alice@example.com", "ya29.token", as_base64=False)
    assert raw == b"user=alice@example.com\x01auth=Bearer ya29.token\x01\x01"

    b64 = build_xoauth2_string("alice@example.com", "ya29.token", as_base64=True)
    assert isinstance(b64, str)
    assert base64.b64decode(b64) == raw


def test_oauth2_token_manager_caching_refresh_expiry_and_errors():
    mgr = OAuth2TokenManager()

    # 1. Missing credentials
    ok, msg = mgr.get_access_token("", "sec", "ref")
    assert ok is False
    assert "Missing OAuth2" in msg

    # 2. First fetch caches token; second call within TTL does NOT hit HTTP again
    mock_resp = MagicMock(status_code=200)
    mock_resp.json.return_value = {"access_token": "tok-1", "expires_in": 3600}
    with patch("core.email_auth.requests.post", return_value=mock_resp) as m_post:
        ok1, tok1 = mgr.get_access_token("cid", "csec", "rtok")
        ok2, tok2 = mgr.get_access_token("cid", "csec", "rtok")
        assert (ok1, tok1) == (True, "tok-1")
        assert (ok2, tok2) == (True, "tok-1")
        assert m_post.call_count == 1

    # 3. Within 60s expiry buffer triggers automatic refresh
    mgr._expires_at = time.time() + 30.0
    mock_resp2 = MagicMock(status_code=200)
    mock_resp2.json.return_value = {"access_token": "tok-2", "expires_in": 3600}
    with patch("core.email_auth.requests.post", return_value=mock_resp2) as m_post:
        ok3, tok3 = mgr.get_access_token("cid", "csec", "rtok")
        assert (ok3, tok3) == (True, "tok-2")
        assert m_post.call_count == 1

    # 4. Missing access_token in 200 payload
    mgr._expires_at = 0.0
    mock_empty = MagicMock(status_code=200)
    mock_empty.json.return_value = {"expires_in": 3600}
    with patch("core.email_auth.requests.post", return_value=mock_empty):
        ok4, err4 = mgr.get_access_token("cid", "csec", "rtok")
        assert ok4 is False
        assert "did not contain an access_token" in err4

    # 5. Non-200 HTTP error
    mock_401 = MagicMock(status_code=401, text="invalid_grant")
    with patch("core.email_auth.requests.post", return_value=mock_401):
        ok5, err5 = mgr.get_access_token("cid", "csec", "rtok")
        assert ok5 is False
        assert "401" in err5 and "invalid_grant" in err5

    # 6. Network exception
    with patch("core.email_auth.requests.post", side_effect=ConnectionError("offline")):
        ok6, err6 = mgr.get_access_token("cid", "csec", "rtok")
        assert ok6 is False
        assert "offline" in err6


def test_exchange_authorization_code_paths():
    ok, data = exchange_authorization_code("", "sec", "code")
    assert ok is False and "required" in data["error"]

    # Extracts code from pasted full callback URL
    mock_resp = MagicMock(status_code=200)
    mock_resp.json.return_value = {"access_token": "acc", "refresh_token": "ref"}
    with patch("core.email_auth.requests.post", return_value=mock_resp) as m_post:
        ok, tokens = exchange_authorization_code(
            "cid", "csec", "http://localhost:8080/callback?code=AUTH123&scope=mail"
        )
        assert ok is True
        assert tokens["refresh_token"] == "ref"
        assert m_post.call_args.kwargs["data"]["code"] == "AUTH123"

    # Non-200 error
    with patch("core.email_auth.requests.post", return_value=MagicMock(status_code=400, text="bad_code")):
        ok, err = exchange_authorization_code("cid", "csec", "BAD")
        assert ok is False and "400" in err["error"]

    # Exception
    with patch("core.email_auth.requests.post", side_effect=RuntimeError("boom")):
        ok, err = exchange_authorization_code("cid", "csec", "AUTH")
        assert ok is False and "boom" in err["error"]


def test_loopback_oauth_callback_handler_success_csrf_error_and_404():
    server = HTTPServer(("127.0.0.1", 0), OAuthCallbackHandler)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
    t.start()

    try:
        # 1. Valid code + matching CSRF state -> 200
        OAuthCallbackHandler.code = None
        OAuthCallbackHandler.error = None
        OAuthCallbackHandler.expected_state = "csrf-secret-123"
        with urllib.request.urlopen(
            f"http://127.0.0.1:{port}/callback?code=GOOD_CODE&state=csrf-secret-123", timeout=3
        ) as resp:
            assert resp.status == 200
            assert b"Authentication Successful" in resp.read()
        assert OAuthCallbackHandler.code == "GOOD_CODE"
        assert OAuthCallbackHandler.error is None

        # 2. CSRF state mismatch -> 400 and code NOT accepted
        OAuthCallbackHandler.code = None
        OAuthCallbackHandler.error = None
        OAuthCallbackHandler.expected_state = "csrf-secret-123"
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(
                f"http://127.0.0.1:{port}/callback?code=HIJACKED&state=wrong-state", timeout=3
            )
        assert exc_info.value.code == 400
        assert OAuthCallbackHandler.code is None
        assert OAuthCallbackHandler.error == "state_mismatch"

        # 3. Missing CSRF state when expected_state is armed -> 400
        OAuthCallbackHandler.code = None
        OAuthCallbackHandler.error = None
        with pytest.raises(urllib.error.HTTPError) as exc_info2:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/callback?code=HIJACKED", timeout=3)
        assert exc_info2.value.code == 400
        assert OAuthCallbackHandler.error == "state_mismatch"

        # 4. OAuth error query param -> 400
        OAuthCallbackHandler.code = None
        OAuthCallbackHandler.error = None
        OAuthCallbackHandler.expected_state = None
        with pytest.raises(urllib.error.HTTPError) as exc_info3:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/callback?error=access_denied", timeout=3)
        assert exc_info3.value.code == 400
        assert OAuthCallbackHandler.error == "access_denied"

        # 5. Unrelated path without code/error -> 404
        with pytest.raises(urllib.error.HTTPError) as exc_info4:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/favicon.ico", timeout=3)
        assert exc_info4.value.code == 404
    finally:
        OAuthCallbackHandler.expected_state = None
        server.shutdown()
        server.server_close()
        t.join(timeout=2.0)


def test_execute_desktop_oauth_flow_success_denial_bind_failure_and_timeout():
    # 1. Missing creds
    ok, err = execute_desktop_oauth_flow("", "")
    assert ok is False and "required" in err["error"]

    # 2. Full loopback success (simulating browser redirect with real CSRF state)
    port = _find_free_port()

    def _simulate_browser_success(auth_url: str):
        parsed = urllib.parse.urlparse(auth_url)
        q = urllib.parse.parse_qs(parsed.query)
        state = q["state"][0]
        def _hit():
            urllib.request.urlopen(
                f"http://127.0.0.1:{port}/callback?code=DESKTOP_CODE&state={state}", timeout=3
            ).read()
        threading.Thread(target=_hit, daemon=True).start()
        return True

    mock_token_resp = MagicMock(status_code=200)
    mock_token_resp.json.return_value = {"access_token": "live-tok", "refresh_token": "live-ref"}
    with (
        patch("core.email_auth.webbrowser.open", side_effect=_simulate_browser_success),
        patch("core.email_auth.requests.post", return_value=mock_token_resp),
    ):
        ok, tokens = execute_desktop_oauth_flow("cid", "csec", port=port, timeout_seconds=5)
    assert ok is True
    assert tokens["access_token"] == "live-tok"
    assert OAuthCallbackHandler.expected_state is None

    # 3. User denial callback
    port2 = _find_free_port()

    def _simulate_browser_deny(_auth_url: str):
        def _hit():
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port2}/callback?error=user_denied", timeout=3)
            except urllib.error.HTTPError:
                pass
        threading.Thread(target=_hit, daemon=True).start()
        return True

    with patch("core.email_auth.webbrowser.open", side_effect=_simulate_browser_deny):
        ok2, err2 = execute_desktop_oauth_flow("cid", "csec", port=port2, timeout_seconds=5)
    assert ok2 is False
    assert "user_denied" in err2["error"]

    # 4. Bind failure across all hosts
    with patch("core.email_auth.HTTPServer", side_effect=OSError("address in use")):
        ok3, err3 = execute_desktop_oauth_flow("cid", "csec", port=port2, timeout_seconds=1)
    assert ok3 is False
    assert "Failed to bind" in err3["error"]

    # 5. Timeout (0s loop skips handle_request immediately -> instant deterministic timeout)
    port3 = _find_free_port()
    with patch("core.email_auth.webbrowser.open", return_value=True):
        ok4, err4 = execute_desktop_oauth_flow("cid", "csec", port=port3, timeout_seconds=0)
    assert ok4 is False
    assert "timed out" in err4["error"]
