"""Unit tests for MastodonTool covering all 8 commands, credentials, low-token caps, and errors."""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from engrams.tools.mastodon.engram.tool import MastodonTool


def _make_orch(env: dict, low_token: bool = False):
    sm = MagicMock()
    sm.get_env.side_effect = lambda k, d=None: env.get(k, d)
    sm.get.side_effect = lambda k, d=None: low_token if k == "core.low-token-mode" else d
    return SimpleNamespace(settings_manager=sm, agent_id="masto-agent")


def test_mastodon_init_credential_modes_and_declarations():
    # 1. Missing credentials -> client is None, execute returns credential error
    t_none = MastodonTool(_make_orch({}))
    assert t_none.client is None
    assert "credentials not found" in t_none.execute("post_status", text="hi")

    decls = {d["name"] for d in t_none.get_tool_declarations()}
    assert decls == {f"Mastodon_{cmd}" for cmd in MastodonTool.commands}
    assert len(decls) == 8

    # 2. Access token only
    with patch("engrams.tools.mastodon.engram.tool.Mastodon") as m_cls:
        t_tok = MastodonTool(_make_orch({"MASTODON_ACCESS_TOKEN": "tok-1"}))
        assert t_tok.client is m_cls.return_value
        m_cls.assert_called_once_with(access_token="tok-1", api_base_url="https://mastodon.social")

    # 3. Full client_key + client_secret + access_token + custom instance
    with patch("engrams.tools.mastodon.engram.tool.Mastodon") as m_cls:
        t_full = MastodonTool(
            _make_orch(
                {
                    "MASTODON_CLIENT_KEY": "ck",
                    "MASTODON_CLIENT_SECRET": "cs",
                    "MASTODON_ACCESS_TOKEN": "tok-2",
                    "MASTODON_API_BASE_URL": "https://fosstodon.org",
                }
            )
        )
        assert t_full.client is m_cls.return_value
        m_cls.assert_called_once_with(
            client_id="ck",
            client_secret="cs",
            access_token="tok-2",
            api_base_url="https://fosstodon.org",
        )


def test_mastodon_all_eight_commands_and_error_paths():
    with patch("engrams.tools.mastodon.engram.tool.Mastodon") as m_cls:
        client = MagicMock()
        m_cls.return_value = client
        tool = MastodonTool(_make_orch({"MASTODON_ACCESS_TOKEN": "tok"}))

    # 1. post_status
    assert "Error" in tool.execute("post_status")
    client.status_post.return_value = {"id": "101", "url": "https://mastodon.social/@a/101"}
    res_post = tool.execute("post_status", text="Hello Fediverse!")
    assert "101" in res_post and "https://mastodon.social/@a/101" in res_post
    client.status_post.assert_called_with(status="Hello Fediverse!")

    # 2. get_notifications (reads marker, fetches since_id, updates marker)
    client.markers_get.return_value = {"notifications": {"last_read_id": "50"}}
    client.notifications.return_value = [
        {
            "id": 55,
            "type": "mention",
            "created_at": "2026-12-08T10:00:00Z",
            "account": {"acct": "alice"},
            "status": {"id": "900", "content": "<p>@bot hi</p>"},
        },
        {
            "id": 52,
            "type": "follow",
            "created_at": "2026-12-08T09:00:00Z",
            "account": {"acct": "bob"},
        },
    ]
    notifs = json.loads(tool.execute("get_notifications", limit=10))
    assert len(notifs) == 2
    assert notifs[0]["status_id"] == "900"
    assert "status_id" not in notifs[1]
    client.notifications.assert_called_with(limit=10, since_id="50")
    client.markers_set.assert_called_with("notifications", 55)

    # Marker errors degrade cleanly without failing notifications fetch
    client.markers_get.side_effect = RuntimeError("markers unavailable")
    client.markers_set.side_effect = RuntimeError("markers write fail")
    notifs2 = json.loads(tool.execute("get_notifications", limit=3))
    assert len(notifs2) == 2
    client.markers_get.side_effect = None
    client.markers_set.side_effect = None

    # 3. get_status_context
    assert "Error" in tool.execute("get_status_context")
    client.status_context.return_value = {
        "ancestors": [{"id": "1", "account": {"acct": "u1"}, "content": "root", "created_at": "t0"}],
        "descendants": [{"id": "3", "account": {"acct": "u2"}, "content": "reply", "created_at": "t1"}],
    }
    ctx = json.loads(tool.execute("get_status_context", status_id="2"))
    assert ctx["ancestors"][0]["id"] == "1"
    assert ctx["descendants"][0]["account"] == "u2"

    # 4. reply_to_status
    assert "Error" in tool.execute("reply_to_status", status_id="2")
    client.status_post.return_value = {"id": "102", "url": "https://mastodon.social/@a/102"}
    rep = tool.execute("reply_to_status", status_id="2", text="Great point")
    assert "Successfully replied" in rep and "102" in rep
    client.status_post.assert_called_with(status="Great point", in_reply_to_id="2")

    # 5. search (statuses, accounts, hashtags)
    assert "Error" in tool.execute("search")
    client.search.return_value = {
        "statuses": [{"id": "s1", "account": {"acct": "dev"}, "content": "openamity"}],
        "accounts": [{"id": "a1", "acct": "dev", "display_name": "Dev", "note": "bio"}],
        "hashtags": [{"name": "openamity"}],
    }
    assert json.loads(tool.execute("search", query="openamity", result_type="statuses"))[0]["id"] == "s1"
    assert json.loads(tool.execute("search", query="openamity", result_type="accounts"))[0]["acct"] == "dev"
    assert json.loads(tool.execute("search", query="openamity", result_type="hashtags")) == ["openamity"]

    # 6. favorite_status
    assert "Error" in tool.execute("favorite_status")
    assert "favorited status 99" in tool.execute("favorite_status", status_id="99")
    client.status_favorite.assert_called_with("99")

    # 7. boost_status
    assert "Error" in tool.execute("boost_status")
    assert "boosted status 99" in tool.execute("boost_status", status_id="99")
    client.status_reblog.assert_called_with("99")

    # 8. get_timeline (home, local, public, invalid)
    sample_status = [{"id": "t1", "account": {"acct": "alice"}, "content": "hi", "created_at": "now"}]
    client.timeline_home.return_value = sample_status
    client.timeline_local.return_value = sample_status
    client.timeline_public.return_value = sample_status
    assert json.loads(tool.execute("get_timeline", timeline_type="home", limit=8))[0]["id"] == "t1"
    assert json.loads(tool.execute("get_timeline", timeline_type="local", limit=8))[0]["id"] == "t1"
    assert json.loads(tool.execute("get_timeline", timeline_type="public", limit=8))[0]["id"] == "t1"
    assert "Invalid timeline_type" in tool.execute("get_timeline", timeline_type="federated")

    # Unknown command + API exception handling
    assert "Unknown command" in tool.execute("unknown_op")
    client.status_favorite.side_effect = RuntimeError("503 Service Unavailable")
    err_out = tool.execute("favorite_status", status_id="99")
    assert "Error executing Mastodon command 'favorite_status'" in err_out
    assert "503 Service Unavailable" in err_out


def test_mastodon_low_token_mode_caps_limits():
    with patch("engrams.tools.mastodon.engram.tool.Mastodon") as m_cls:
        client = MagicMock()
        m_cls.return_value = client
        tool = MastodonTool(_make_orch({"MASTODON_ACCESS_TOKEN": "tok"}, low_token=True))

    client.markers_get.return_value = {}
    client.notifications.return_value = []
    tool.execute("get_notifications", limit=20)
    client.notifications.assert_called_with(limit=5, since_id=None)

    client.timeline_home.return_value = []
    tool.execute("get_timeline", timeline_type="home", limit=20)
    client.timeline_home.assert_called_with(limit=5)

    client.search.return_value = {"hashtags": [{"name": f"tag{i}"} for i in range(10)]}
    tags = json.loads(tool.execute("search", query="tag", result_type="hashtags"))
    assert len(tags) == 5
