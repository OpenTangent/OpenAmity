import os
import sys
import tempfile
from unittest.mock import MagicMock, patch
import pytest


from tools.whatsapp_tool import WhatsAppSkill


@pytest.fixture
def mock_whatsapp_tool(tmp_path):
    """Fixture providing a WhatsAppSkill instance with mocked daemon and ready status."""
    mock_orch = MagicMock()
    mock_orch.agent_id = "test-agent-wa"
    mock_settings = MagicMock()
    mock_settings.get.side_effect = lambda key, default=None: {
        "core.tts.provider": "piper",
        "core.tts.piper.model-name-piper": "en_GB-cori-high",
    }.get(key, default)
    mock_orch.settings_manager = mock_settings

    mock_status_resp = MagicMock()
    mock_status_resp.json.return_value = {"ready": True}

    wa_data_dir = tmp_path / "dummy_wa_data"
    wa_data_dir.mkdir(parents=True, exist_ok=True)

    with patch("core.whatsapp_daemon.WhatsAppDaemon") as mock_daemon_cls:
        daemon_instance = MagicMock()
        daemon_instance.base_url = "http://127.0.0.1:3000"
        daemon_instance.data_dir = str(wa_data_dir)
        daemon_instance.is_downloading_chrome = False
        mock_daemon_cls.return_value = daemon_instance

        with patch("requests.get", return_value=mock_status_resp):
            tool = WhatsAppSkill(orchestrator=mock_orch)
            yield tool, mock_orch


def test_whatsapp_tool_declarations(mock_whatsapp_tool):
    tool, _ = mock_whatsapp_tool
    decls = tool.get_tool_declarations()
    names = [d["name"] for d in decls]
    assert "WhatsApp_send_voice" in names
    assert "WhatsApp_send" in names
    assert "WhatsApp_send_location" in names
    assert "WhatsApp_send_contact" in names
    assert "WhatsApp_vote_poll" in names
    assert "WhatsApp_unread" in names


def test_whatsapp_send_voice_with_piper_tts(mock_whatsapp_tool):
    tool, mock_orch = mock_whatsapp_tool

    def fake_synth(text, output_path, agent_id=None, settings=None, voice=None):
        with open(output_path, "wb") as f:
            f.write(b"OggOpusDummyAudioData")
        return output_path

    mock_status_resp = MagicMock()
    mock_status_resp.json.return_value = {"ready": True}
    mock_post_resp = MagicMock()
    mock_post_resp.json.return_value = {"success": True, "target": "123456789@c.us"}

    with patch("core.audio_output.synthesize_speech_to_file", side_effect=fake_synth) as mock_synth_fn:
        with patch("requests.get", return_value=mock_status_resp):
            with patch("requests.post", return_value=mock_post_resp) as mock_post:
                result = tool.execute("send_voice", target="Alice", message="Hello from Piper voice notes!")

                assert result == "Voice message sent to Alice successfully."
                mock_synth_fn.assert_called_once()
                call_kwargs = mock_synth_fn.call_args[1]
                assert call_kwargs["text"] == "Hello from Piper voice notes!"
                assert call_kwargs["agent_id"] == "test-agent-wa"
                assert call_kwargs["settings"] == mock_orch.settings_manager

                mock_post.assert_called_once()
                args, kwargs = mock_post.call_args
                assert args[0] == "http://127.0.0.1:3000/send"
                assert kwargs["data"]["target"] == "Alice"
                assert kwargs["data"]["isVoice"] == "true"
                assert "media" in kwargs["files"]


def test_whatsapp_send_voice_with_reply_to(mock_whatsapp_tool):
    tool, _ = mock_whatsapp_tool

    def fake_synth(text, output_path, agent_id=None, settings=None, voice=None):
        with open(output_path, "wb") as f:
            f.write(b"OggOpusDummyAudioData")
        return output_path

    mock_status_resp = MagicMock()
    mock_status_resp.json.return_value = {"ready": True}
    mock_post_resp = MagicMock()
    mock_post_resp.json.return_value = {"success": True}

    with patch("core.audio_output.synthesize_speech_to_file", side_effect=fake_synth):
        with patch("requests.get", return_value=mock_status_resp):
            with patch("requests.post", return_value=mock_post_resp) as mock_post:
                result = tool.execute("send_voice", target="Bob", message="Replying to your note", reply_to="msg_98765")
                assert "successfully" in result
                assert mock_post.call_args[1]["data"]["reply_to"] == "msg_98765"


def test_whatsapp_send_voice_synthesis_failure(mock_whatsapp_tool):
    tool, _ = mock_whatsapp_tool

    mock_status_resp = MagicMock()
    mock_status_resp.json.return_value = {"ready": True}

    with patch("core.audio_output.synthesize_speech_to_file", side_effect=RuntimeError("Piper ONNX model missing")):
        with patch("requests.get", return_value=mock_status_resp):
            result = tool.execute("send_voice", target="Dave", message="Will fail synthesis")
            assert "Failed to generate TTS audio: Piper ONNX model missing" in result


def test_whatsapp_send_voice_bridge_error_response(mock_whatsapp_tool):
    tool, _ = mock_whatsapp_tool

    def fake_synth(text, output_path, agent_id=None, settings=None, voice=None):
        with open(output_path, "wb") as f:
            f.write(b"OggOpusDummyAudioData")
        return output_path

    mock_status_resp = MagicMock()
    mock_status_resp.json.return_value = {"ready": True}
    mock_post_resp = MagicMock()
    mock_post_resp.json.return_value = {"error": "Target contact not found on WhatsApp"}

    with patch("core.audio_output.synthesize_speech_to_file", side_effect=fake_synth):
        with patch("requests.get", return_value=mock_status_resp):
            with patch("requests.post", return_value=mock_post_resp):
                result = tool.execute("send_voice", target="InvalidUser", message="Test message")
                assert result == "Error: Target contact not found on WhatsApp"


def test_whatsapp_send_voice_missing_parameters(mock_whatsapp_tool):
    tool, _ = mock_whatsapp_tool
    mock_status_resp = MagicMock()
    mock_status_resp.json.return_value = {"ready": True}
    with patch("requests.get", return_value=mock_status_resp):
        result = tool.execute("send_voice", target="", message="")
        assert "Usage: send_voice <target> <message text to speak>" in result


def test_whatsapp_unread_with_voice_message_attaches_media(mock_whatsapp_tool, tmp_path):
    tool, _ = mock_whatsapp_tool
    voice_file = tmp_path / "voice_msg.ogg"
    voice_file.write_bytes(b"OggS" + b"\x00" * 50)

    mock_status_resp = MagicMock()
    mock_status_resp.json.return_value = {"ready": True}

    mock_unread_resp = MagicMock()
    mock_unread_resp.json.return_value = {
        "unread": [
            {
                "id": "msg_001",
                "chatId": "123456789@c.us",
                "chatName": "Alice",
                "senderName": "Alice",
                "senderNumber": "123456789",
                "content": "",
                "type": "ptt",
                "hasMedia": True,
                "mediaPath": str(voice_file)
            }
        ]
    }

    def fake_get(url, *args, **kwargs):
        if url.endswith("/status"):
            return mock_status_resp
        elif url.endswith("/unread"):
            return mock_unread_resp
        return MagicMock()

    with patch("requests.get", side_effect=fake_get):
        res = tool.execute("unread")
        assert isinstance(res, dict)
        assert "result" in res
        assert "media" in res
        assert str(voice_file) in res["media"]
        assert "Voice message audio has been attached" in res["result"]
        assert "Media_transcribe_audio" in res["result"]


def test_whatsapp_unread_without_media_returns_string(mock_whatsapp_tool):
    tool, _ = mock_whatsapp_tool
    mock_status_resp = MagicMock()
    mock_status_resp.json.return_value = {"ready": True}

    mock_unread_resp = MagicMock()
    mock_unread_resp.json.return_value = {
        "unread": [
            {
                "id": "msg_002",
                "chatId": "123456789@c.us",
                "chatName": "Bob",
                "senderName": "Bob",
                "senderNumber": "123456789",
                "content": "Hello there!",
                "type": "chat",
                "hasMedia": False
            }
        ]
    }

    def fake_get(url, *args, **kwargs):
        if url.endswith("/status"):
            return mock_status_resp
        elif url.endswith("/unread"):
            return mock_unread_resp
        return MagicMock()

    with patch("requests.get", side_effect=fake_get):
        res = tool.execute("unread")
        assert isinstance(res, str)
        assert "Bob (+123456789): Hello there!" in res
        assert "Unread Messages:" in res


def test_whatsapp_unread_with_location_message(mock_whatsapp_tool):
    tool, _ = mock_whatsapp_tool
    mock_status_resp = MagicMock()
    mock_status_resp.json.return_value = {"ready": True}

    mock_unread_resp = MagicMock()
    mock_unread_resp.json.return_value = {
        "unread": [
            {
                "id": "false_12345@c.us_LOC001",
                "chatId": "123456789@c.us",
                "chatName": "Andrew",
                "senderName": "Andrew",
                "senderNumber": "123456789",
                "content": "[Location Pin: Latitude: -29.7408043 | Longitude: 30.831676 | Maps: https://maps.google.com/?q=-29.7408043,30.831676]",
                "type": "location",
                "hasMedia": False,
                "location": {
                    "lat": -29.7408043,
                    "lng": 30.831676,
                    "name": "",
                    "address": "",
                    "comment": "",
                    "url": "",
                    "isLive": False
                }
            }
        ]
    }

    def fake_get(url, *args, **kwargs):
        if url.endswith("/status"):
            return mock_status_resp
        elif url.endswith("/unread"):
            return mock_unread_resp
        return MagicMock()

    with patch("requests.get", side_effect=fake_get):
        res = tool.execute("unread")
        # Location message should not attach media files
        assert isinstance(res, str)
        assert "[Location Pin: Latitude: -29.7408043 | Longitude: 30.831676 | Maps: https://maps.google.com/?q=-29.7408043,30.831676]" in res
        assert "WhatsApp_send_location" in res


def test_whatsapp_send_location_success(mock_whatsapp_tool):
    tool, _ = mock_whatsapp_tool
    mock_status_resp = MagicMock()
    mock_status_resp.json.return_value = {"ready": True}

    mock_post_resp = MagicMock()
    mock_post_resp.json.return_value = {"success": True, "target": "123456789@c.us"}

    with patch("requests.get", return_value=mock_status_resp):
        with patch("requests.post", return_value=mock_post_resp) as mock_post:
            result = tool.execute(
                "send_location",
                target="Alice",
                latitude=-29.740804,
                longitude=30.831676,
                name="Kloof Gorge",
                address="Kloof, KwaZulu-Natal",
                url="https://example.com"
            )

            assert result == "Location pin sent to Alice successfully."
            mock_post.assert_called_once()
            args, kwargs = mock_post.call_args
            assert args[0] == "http://127.0.0.1:3000/send_location"
            payload = kwargs["json"]
            assert payload["target"] == "Alice"
            assert payload["lat"] == -29.740804
            assert payload["lng"] == 30.831676
            assert payload["name"] == "Kloof Gorge"
            assert payload["address"] == "Kloof, KwaZulu-Natal"
            assert payload["url"] == "https://example.com"


def test_whatsapp_send_location_with_reply_to(mock_whatsapp_tool):
    tool, _ = mock_whatsapp_tool
    mock_status_resp = MagicMock()
    mock_status_resp.json.return_value = {"ready": True}

    mock_post_resp = MagicMock()
    mock_post_resp.json.return_value = {"success": True}

    with patch("requests.get", return_value=mock_status_resp):
        with patch("requests.post", return_value=mock_post_resp) as mock_post:
            result = tool.execute(
                "send_location",
                target="Bob",
                latitude=51.5074,
                longitude=-0.1278,
                reply_to="msg_pin_123"
            )
            assert "successfully" in result
            assert mock_post.call_args[1]["json"]["reply_to"] == "msg_pin_123"


def test_whatsapp_send_location_missing_parameters(mock_whatsapp_tool):
    tool, _ = mock_whatsapp_tool
    mock_status_resp = MagicMock()
    mock_status_resp.json.return_value = {"ready": True}

    with patch("requests.get", return_value=mock_status_resp):
        res1 = tool.execute("send_location", target="")
        assert "Usage: send_location" in res1

        res2 = tool.execute("send_location", target="Charlie", latitude="not_a_number", longitude=10.0)
        assert "Error: Latitude and longitude must be valid numbers." in res2


def test_whatsapp_send_location_bridge_error(mock_whatsapp_tool):
    tool, _ = mock_whatsapp_tool
    mock_status_resp = MagicMock()
    mock_status_resp.json.return_value = {"ready": True}

    mock_post_resp = MagicMock()
    mock_post_resp.json.return_value = {"error": "Target not found"}

    with patch("requests.get", return_value=mock_status_resp):
        with patch("requests.post", return_value=mock_post_resp):
            res = tool.execute("send_location", target="Unknown", latitude=10.0, longitude=20.0)
            assert res == "Error: Target not found"


def test_whatsapp_send_contact_success(mock_whatsapp_tool):
    tool, _ = mock_whatsapp_tool
    mock_status_resp = MagicMock()
    mock_status_resp.json.return_value = {"ready": True}

    mock_post_resp = MagicMock()
    mock_post_resp.json.return_value = {"success": True, "target": "123456789@c.us"}

    with patch("requests.get", return_value=mock_status_resp):
        with patch("requests.post", return_value=mock_post_resp) as mock_post:
            result = tool.execute(
                "send_contact",
                target="Alice",
                contact_name="Bob Smith",
                contact_phone="+1234567890"
            )

            assert result == "Contact card for Bob Smith sent to Alice successfully."
            mock_post.assert_called_once()
            args, kwargs = mock_post.call_args
            assert args[0] == "http://127.0.0.1:3000/send_contact"
            payload = kwargs["json"]
            assert payload["target"] == "Alice"
            assert payload["name"] == "Bob Smith"
            assert payload["phone"] == "+1234567890"


def test_whatsapp_send_contact_with_org_and_email(mock_whatsapp_tool):
    tool, _ = mock_whatsapp_tool
    mock_status_resp = MagicMock()
    mock_status_resp.json.return_value = {"ready": True}

    mock_post_resp = MagicMock()
    mock_post_resp.json.return_value = {"success": True}

    with patch("requests.get", return_value=mock_status_resp):
        with patch("requests.post", return_value=mock_post_resp) as mock_post:
            result = tool.execute(
                "send_contact",
                target="Alice",
                contact_name="Bob Smith",
                contact_phone="+1234567890",
                organization="Acme Corp",
                email="bob@example.com"
            )
            assert "successfully" in result
            payload = mock_post.call_args[1]["json"]
            assert payload["organization"] == "Acme Corp"
            assert payload["email"] == "bob@example.com"


def test_whatsapp_send_contact_with_reply_to(mock_whatsapp_tool):
    tool, _ = mock_whatsapp_tool
    mock_status_resp = MagicMock()
    mock_status_resp.json.return_value = {"ready": True}

    mock_post_resp = MagicMock()
    mock_post_resp.json.return_value = {"success": True}

    with patch("requests.get", return_value=mock_status_resp):
        with patch("requests.post", return_value=mock_post_resp) as mock_post:
            result = tool.execute(
                "send_contact",
                target="Alice",
                contact_name="Bob",
                contact_phone="+1234567890",
                reply_to="msg_contact_ref"
            )
            assert "successfully" in result
            assert mock_post.call_args[1]["json"]["reply_to"] == "msg_contact_ref"


def test_whatsapp_send_contact_with_raw_vcard(mock_whatsapp_tool):
    tool, _ = mock_whatsapp_tool
    mock_status_resp = MagicMock()
    mock_status_resp.json.return_value = {"ready": True}

    mock_post_resp = MagicMock()
    mock_post_resp.json.return_value = {"success": True}

    sample_vcard = "BEGIN:VCARD\nVERSION:3.0\nFN:Dr. Charlie\nTEL;waid=999:+999\nEND:VCARD"
    with patch("requests.get", return_value=mock_status_resp):
        with patch("requests.post", return_value=mock_post_resp) as mock_post:
            result = tool.execute(
                "send_contact",
                target="Dave",
                vcard=sample_vcard
            )
            assert "successfully" in result
            assert mock_post.call_args[1]["json"]["vcard"] == sample_vcard


def test_whatsapp_send_contact_multi_batch(mock_whatsapp_tool):
    tool, _ = mock_whatsapp_tool
    mock_status_resp = MagicMock()
    mock_status_resp.json.return_value = {"ready": True}

    mock_post_resp = MagicMock()
    mock_post_resp.json.return_value = {"success": True}

    batch = [
        {"name": "Alice", "phone": "+111"},
        {"name": "Bob", "phone": "+222"}
    ]
    with patch("requests.get", return_value=mock_status_resp):
        with patch("requests.post", return_value=mock_post_resp) as mock_post:
            result = tool.execute(
                "send_contact",
                target="Group1",
                contacts=batch
            )
            assert "2 contacts sent to Group1 successfully." in result
            assert mock_post.call_args[1]["json"]["contacts"] == batch


def test_whatsapp_send_contact_missing_parameters(mock_whatsapp_tool):
    tool, _ = mock_whatsapp_tool
    mock_status_resp = MagicMock()
    mock_status_resp.json.return_value = {"ready": True}

    with patch("requests.get", return_value=mock_status_resp):
        res1 = tool.execute("send_contact", target="")
        assert "Usage: send_contact" in res1

        res2 = tool.execute("send_contact", target="Dave")
        assert "Usage: send_contact" in res2


def test_whatsapp_send_contact_bridge_error(mock_whatsapp_tool):
    tool, _ = mock_whatsapp_tool
    mock_status_resp = MagicMock()
    mock_status_resp.json.return_value = {"ready": True}

    mock_post_resp = MagicMock()
    mock_post_resp.json.return_value = {"error": "Target contact not found on WhatsApp"}

    with patch("requests.get", return_value=mock_status_resp):
        with patch("requests.post", return_value=mock_post_resp):
            res = tool.execute("send_contact", target="Invalid", contact_name="Ghost", contact_phone="+000")
            assert res == "Error: Target contact not found on WhatsApp"


def test_whatsapp_unread_with_single_contact_card(mock_whatsapp_tool):
    tool, _ = mock_whatsapp_tool
    mock_status_resp = MagicMock()
    mock_status_resp.json.return_value = {"ready": True}

    mock_unread_resp = MagicMock()
    mock_unread_resp.json.return_value = {
        "unread": [
            {
                "id": "false_12345@c.us_VCARD001",
                "chatId": "123456789@c.us",
                "chatName": "Andrew",
                "senderName": "Andrew",
                "senderNumber": "123456789",
                "content": "[Contact Card: Name: Bob Smith | Phone: +1234567890 | WhatsApp ID: 1234567890@c.us | Org: Acme Corp]",
                "type": "vcard",
                "hasMedia": False,
                "contacts": [
                    {
                        "name": "Bob Smith",
                        "phone": "+1234567890",
                        "whatsappId": "1234567890@c.us",
                        "org": "Acme Corp"
                    }
                ]
            }
        ]
    }

    def fake_get(url, *args, **kwargs):
        if url.endswith("/status"):
            return mock_status_resp
        elif url.endswith("/unread"):
            return mock_unread_resp
        return MagicMock()

    with patch("requests.get", side_effect=fake_get):
        res = tool.execute("unread")
        # Contact cards must not be treated as binary media downloads
        assert isinstance(res, str)
        assert "[Contact Card: Name: Bob Smith | Phone: +1234567890 | WhatsApp ID: 1234567890@c.us | Org: Acme Corp]" in res
        assert "WhatsApp_send_contact" in res


def test_whatsapp_unread_with_multi_contact_cards(mock_whatsapp_tool):
    tool, _ = mock_whatsapp_tool
    mock_status_resp = MagicMock()
    mock_status_resp.json.return_value = {"ready": True}

    mock_unread_resp = MagicMock()
    mock_unread_resp.json.return_value = {
        "unread": [
            {
                "id": "false_12345@c.us_VCARD002",
                "chatId": "123456789@c.us",
                "chatName": "Andrew",
                "senderName": "Andrew",
                "senderNumber": "123456789",
                "content": "[Contact Cards (2): 1. Name: Alice | Phone: +111 | WhatsApp ID: 111@c.us ; 2. Name: Bob | Phone: +222 | WhatsApp ID: 222@c.us]",
                "type": "multi_vcard",
                "hasMedia": False,
                "contacts": [
                    {"name": "Alice", "phone": "+111", "whatsappId": "111@c.us"},
                    {"name": "Bob", "phone": "+222", "whatsappId": "222@c.us"}
                ]
            }
        ]
    }

    def fake_get(url, *args, **kwargs):
        if url.endswith("/status"):
            return mock_status_resp
        elif url.endswith("/unread"):
            return mock_unread_resp
        return MagicMock()

    with patch("requests.get", side_effect=fake_get):
        res = tool.execute("unread")
        assert isinstance(res, str)
        assert "[Contact Cards (2): 1. Name: Alice | Phone: +111 | WhatsApp ID: 111@c.us ; 2. Name: Bob | Phone: +222 | WhatsApp ID: 222@c.us]" in res
        assert "WhatsApp_send_contact" in res


def test_whatsapp_unread_includes_timestamp(mock_whatsapp_tool):
    tool, _ = mock_whatsapp_tool
    mock_status_resp = MagicMock()
    mock_status_resp.json.return_value = {"ready": True}

    # Epoch timestamp: 1729864238
    raw_ts = 1729864238
    expected_ts = WhatsAppSkill._format_timestamp(raw_ts)

    mock_unread_resp = MagicMock()
    mock_unread_resp.json.return_value = {
        "unread": [
            {
                "id": "msg_ts_001",
                "chatId": "123456789@c.us",
                "chatName": "Alice",
                "senderName": "Alice",
                "senderNumber": "123456789",
                "content": "Checking in on the project!",
                "type": "chat",
                "hasMedia": False,
                "timestamp": raw_ts
            }
        ]
    }

    def fake_get(url, *args, **kwargs):
        if url.endswith("/status"):
            return mock_status_resp
        elif url.endswith("/unread"):
            return mock_unread_resp
        return MagicMock()

    with patch("requests.get", side_effect=fake_get):
        res = tool.execute("unread")
        assert isinstance(res, str)
        assert f"[TIMESTAMP: {expected_ts}]" in res
        assert f"- [CHANNEL: WHATSAPP_DM] [SOURCE_ID: 123456789@c.us] [Alice] [TIMESTAMP: {expected_ts}] Alice (+123456789): Checking in on the project! (MsgID: msg_ts_001)" in res


def test_whatsapp_recent_includes_timestamp(mock_whatsapp_tool):
    tool, _ = mock_whatsapp_tool
    mock_status_resp = MagicMock()
    mock_status_resp.json.return_value = {"ready": True}

    raw_ts = 1729864238
    expected_ts = WhatsAppSkill._format_timestamp(raw_ts)

    mock_recent_resp = MagicMock()
    mock_recent_resp.json.return_value = {
        "messages": [
            {
                "id": "msg_recent_001",
                "chatId": "group123@g.us",
                "chatName": "Developers",
                "senderName": "Bob",
                "senderNumber": "987654321",
                "content": "PR is ready for review",
                "type": "chat",
                "hasMedia": False,
                "timestamp": raw_ts
            }
        ]
    }

    def fake_get(url, *args, **kwargs):
        if url.endswith("/status"):
            return mock_status_resp
        elif "/recent" in url:
            return mock_recent_resp
        return MagicMock()

    with patch("requests.get", side_effect=fake_get):
        res = tool.execute("recent", n=10)
        assert isinstance(res, str)
        assert f"[TIMESTAMP: {expected_ts}]" in res
        assert f"- [CHANNEL: WHATSAPP_GROUP] [SOURCE_ID: group123@g.us] [Developers] [TIMESTAMP: {expected_ts}] Bob (+987654321): PR is ready for review (MsgID: msg_recent_001)" in res


def test_whatsapp_recent_chat_includes_timestamp(mock_whatsapp_tool):
    tool, _ = mock_whatsapp_tool
    mock_status_resp = MagicMock()
    mock_status_resp.json.return_value = {"ready": True}

    raw_ts = 1729864238
    expected_ts = WhatsAppSkill._format_timestamp(raw_ts)

    mock_recent_resp = MagicMock()
    mock_recent_resp.json.return_value = {
        "messages": [
            {
                "id": "msg_chat_001",
                "chatId": "alice@c.us",
                "chatName": "Alice",
                "senderName": "Alice",
                "senderNumber": "111222333",
                "content": "Hey there!",
                "type": "chat",
                "hasMedia": False,
                "timestamp": raw_ts
            }
        ]
    }

    def fake_get(url, *args, **kwargs):
        if url.endswith("/status"):
            return mock_status_resp
        elif "/recent" in url:
            return mock_recent_resp
        return MagicMock()

    with patch("requests.get", side_effect=fake_get):
        res = tool.execute("recent_chat", target="Alice", n=5)
        assert isinstance(res, str)
        assert f"[TIMESTAMP: {expected_ts}]" in res
        assert f"- [CHANNEL: WHATSAPP_DM] [SOURCE_ID: alice@c.us] [Alice] [TIMESTAMP: {expected_ts}] Alice (+111222333): Hey there! (MsgID: msg_chat_001)" in res


def test_whatsapp_message_missing_timestamp_always_included(mock_whatsapp_tool):
    tool, _ = mock_whatsapp_tool
    mock_status_resp = MagicMock()
    mock_status_resp.json.return_value = {"ready": True}

    mock_unread_resp = MagicMock()
    mock_unread_resp.json.return_value = {
        "unread": [
            {
                "id": "msg_no_ts",
                "chatId": "user123@c.us",
                "chatName": "Charlie",
                "senderName": "Charlie",
                "senderNumber": "444555666",
                "content": "Message without timestamp field",
                "type": "chat",
                "hasMedia": False
                # Notice: no timestamp or t field
            }
        ]
    }

    def fake_get(url, *args, **kwargs):
        if url.endswith("/status"):
            return mock_status_resp
        elif url.endswith("/unread"):
            return mock_unread_resp
        return MagicMock()

    with patch("requests.get", side_effect=fake_get):
        res = tool.execute("unread")
        assert isinstance(res, str)
        assert "[TIMESTAMP: Unknown]" in res
        assert "Charlie (+444555666): Message without timestamp field (MsgID: msg_no_ts)" in res


def test_whatsapp_format_timestamp_varieties():
    # 1. POSIX timestamp in seconds (int and float)
    res_int = WhatsAppSkill._format_timestamp(1729864238)
    assert len(res_int) == 19
    assert res_int[4] == "-" and res_int[7] == "-" and res_int[10] == " " and res_int[13] == ":"

    res_float = WhatsAppSkill._format_timestamp(1729864238.0)
    assert res_float == res_int

    # 2. POSIX timestamp in milliseconds (> 1e11)
    res_ms = WhatsAppSkill._format_timestamp(1729864238000)
    assert res_ms == res_int

    # 3. Numeric string
    res_str = WhatsAppSkill._format_timestamp("1729864238")
    assert res_str == res_int

    # 4. ISO 8601 string
    res_iso = WhatsAppSkill._format_timestamp("2026-10-25T15:50:38+00:00")
    assert len(res_iso) == 19
    assert res_iso[4] == "-" and res_iso[7] == "-" and res_iso[10] == " "

    # 5. datetime object
    from datetime import datetime, timezone
    now_dt = datetime.now(timezone.utc)
    res_dt = WhatsAppSkill._format_timestamp(now_dt)
    assert len(res_dt) == 19

    # 6. Fallback cases (None, 0, empty, negative, invalid text, overflow) must NOT fabricate now()
    for invalid in [None, 0, "", "   ", -100, "invalid-timestamp", 1e30]:
        res_fb = WhatsAppSkill._format_timestamp(invalid)
        assert res_fb == "Unknown"


def test_whatsapp_unread_poll_creation_message(mock_whatsapp_tool):
    tool, _ = mock_whatsapp_tool
    mock_status_resp = MagicMock()
    mock_status_resp.json.return_value = {"ready": True}

    mock_unread_resp = MagicMock()
    mock_unread_resp.json.return_value = {
        "unread": [
            {
                "id": "false_120363024851923214@g.us_3EB06A0D0FACB842E129_196477657813247@lid",
                "chatId": "120363024851923214@g.us",
                "chatName": "+1 Intelligence",
                "senderName": "Chris",
                "senderNumber": "27739992353",
                "timestamp": 1776158101,
                "type": "poll_creation",
                "hasMedia": False,
                "content": (
                    '[Poll: "Which release is a bigger gaming event to you?" | '
                    'Type: Single Choice (max 1) | '
                    'Options: [0] "GTA: VI" (0 votes) ; [1] "Elder Scrolls VI: Sentinel" (1 vote: Chris) | '
                    'Your Vote: None]'
                ),
                "poll": {
                    "question": "Which release is a bigger gaming event to you?",
                    "selectableOptionsCount": 1,
                    "allowMultipleAnswers": False,
                    "totalVotes": 1,
                    "myVotes": [],
                    "options": [
                        {"localId": 0, "name": "GTA: VI", "voteCount": 0, "voters": [], "selectedByMe": False},
                        {"localId": 1, "name": "Elder Scrolls VI: Sentinel", "voteCount": 1, "voters": ["Chris"], "selectedByMe": False},
                    ],
                },
            }
        ]
    }

    def fake_get(url, *args, **kwargs):
        if url.endswith("/status"):
            return mock_status_resp
        elif url.endswith("/unread"):
            return mock_unread_resp
        return MagicMock()

    with patch("requests.get", side_effect=fake_get):
        with patch("requests.post") as mock_post:
            res = tool.execute("unread")
            assert isinstance(res, str)
            assert 'Which release is a bigger gaming event to you?' in res
            assert 'Type: Single Choice (max 1)' in res
            assert '[0] "GTA: VI" (0 votes)' in res
            assert '[1] "Elder Scrolls VI: Sentinel" (1 vote: Chris)' in res
            assert 'Your Vote: None' in res
            assert "MsgID: false_120363024851923214@g.us_3EB06A0D0FACB842E129_196477657813247@lid" in res
            assert "WhatsApp_vote_poll" in res
            mock_post.assert_not_called()


def test_whatsapp_recent_poll_structured_fallback(mock_whatsapp_tool):
    tool, _ = mock_whatsapp_tool
    mock_status_resp = MagicMock()
    mock_status_resp.json.return_value = {"ready": True}

    mock_recent_resp = MagicMock()
    mock_recent_resp.json.return_value = {
        "messages": [
            {
                "id": "poll_multi_001",
                "chatId": "group999@g.us",
                "chatName": "Dev Team",
                "senderName": "Alice",
                "senderNumber": "111222333",
                "timestamp": 1776158200,
                "type": "poll_creation",
                "hasMedia": True,  # Even if True, poll_creation must not trigger media download
                "content": "",  # Empty content tests Python _format_poll_content fallback
                "poll": {
                    "question": "Which days work for the sprint retro?",
                    "selectableOptionsCount": 0,
                    "allowMultipleAnswers": True,
                    "totalVotes": 3,
                    "myVotes": [1],
                    "options": [
                        {"localId": 0, "name": "Monday", "voteCount": 1, "voters": ["Alice"], "selectedByMe": False},
                        {"localId": 1, "name": "Wednesday", "voteCount": 2, "voters": ["Alice", "You"], "selectedByMe": True},
                    ],
                },
            }
        ]
    }

    def fake_get(url, *args, **kwargs):
        if url.endswith("/status"):
            return mock_status_resp
        elif "/recent" in url:
            return mock_recent_resp
        return MagicMock()

    with patch("requests.get", side_effect=fake_get):
        with patch("requests.post") as mock_post:
            res = tool.execute("recent", count=5)
            assert isinstance(res, str)
            assert '[Poll: "Which days work for the sprint retro?"' in res
            assert "Type: Multiple Choice" in res
            assert '[0] "Monday" (1 vote: Alice)' in res
            assert '[1] "Wednesday" (2 votes: Alice, You)' in res
            assert 'Your Vote: [1] "Wednesday"' in res
            mock_post.assert_not_called()


def test_whatsapp_vote_poll_by_option_id_and_text(mock_whatsapp_tool):
    tool, _ = mock_whatsapp_tool
    mock_status_resp = MagicMock()
    mock_status_resp.json.return_value = {"ready": True}

    mock_post_resp = MagicMock()
    mock_post_resp.json.return_value = {
        "success": True,
        "msgId": "poll_msg_123",
        "question": "Which release is a bigger gaming event to you?",
        "selectedOptions": [
            {"localId": 1, "name": "Elder Scrolls VI: Sentinel"}
        ],
    }

    with patch("requests.get", return_value=mock_status_resp):
        with patch("requests.post", return_value=mock_post_resp) as mock_post:
            # 1. Vote using list of integer option IDs
            res = tool.execute("vote_poll", msgId="poll_msg_123", options=[1])
            assert res == 'Voted for [1] "Elder Scrolls VI: Sentinel" in poll "Which release is a bigger gaming event to you?" successfully.'
            mock_post.assert_called_once_with(
                "http://127.0.0.1:3000/vote_poll",
                json={"msgId": "poll_msg_123", "options": ["1"]},
                headers={},
                timeout=15,
            )

            # 2. Vote using single option string
            mock_post.reset_mock()
            res2 = tool.execute("vote_poll", msgId="poll_msg_123", options="Elder Scrolls VI: Sentinel")
            assert 'Voted for [1] "Elder Scrolls VI: Sentinel"' in res2
            mock_post.assert_called_once_with(
                "http://127.0.0.1:3000/vote_poll",
                json={"msgId": "poll_msg_123", "options": ["Elder Scrolls VI: Sentinel"]},
                headers={},
                timeout=15,
            )

            # 3. Vote using JSON array string
            mock_post.reset_mock()
            res3 = tool.execute("vote_poll", msgId="poll_msg_123", options='["0", "1"]')
            assert "Voted for" in res3
            mock_post.assert_called_once_with(
                "http://127.0.0.1:3000/vote_poll",
                json={"msgId": "poll_msg_123", "options": ["0", "1"]},
                headers={},
                timeout=15,
            )


def test_whatsapp_vote_poll_retract_vote(mock_whatsapp_tool):
    tool, _ = mock_whatsapp_tool
    mock_status_resp = MagicMock()
    mock_status_resp.json.return_value = {"ready": True}

    mock_post_resp = MagicMock()
    mock_post_resp.json.return_value = {
        "success": True,
        "msgId": "poll_msg_123",
        "question": "Which release is a bigger gaming event to you?",
        "selectedOptions": [],
    }

    with patch("requests.get", return_value=mock_status_resp):
        with patch("requests.post", return_value=mock_post_resp) as mock_post:
            res = tool.execute("vote_poll", msgId="poll_msg_123", options=[])
            assert res == 'Retracted vote from poll "Which release is a bigger gaming event to you?" successfully.'
            mock_post.assert_called_once_with(
                "http://127.0.0.1:3000/vote_poll",
                json={"msgId": "poll_msg_123", "options": []},
                headers={},
                timeout=15,
            )


def test_whatsapp_vote_poll_missing_params_and_error(mock_whatsapp_tool):
    tool, _ = mock_whatsapp_tool
    mock_status_resp = MagicMock()
    mock_status_resp.json.return_value = {"ready": True}

    with patch("requests.get", return_value=mock_status_resp):
        assert tool.execute("vote_poll") == "Usage: vote_poll <msgId> <options>"
        assert tool.execute("vote_poll", msgId="poll_msg_123") == "Usage: vote_poll <msgId> <options>"
        assert tool.execute("vote_poll", msgId="poll_msg_123", options="   ") == "Usage: vote_poll <msgId> <options>"

        mock_err_resp = MagicMock()
        mock_err_resp.json.return_value = {
            "error": 'Poll only allows selecting up to 1 option(s), but 2 were provided.'
        }
        with patch("requests.post", return_value=mock_err_resp):
            res = tool.execute("vote_poll", msgId="poll_msg_123", options=["0", "1"])
            assert res == "Error: Poll only allows selecting up to 1 option(s), but 2 were provided."


def test_get_visible_unread_count_success_and_zero(mock_whatsapp_tool):
    tool, _ = mock_whatsapp_tool

    resp_zero = MagicMock()
    resp_zero.status_code = 200
    resp_zero.json.return_value = {"visibleCount": 0}

    with patch("requests.post", return_value=resp_zero) as mock_post:
        count = tool.get_visible_unread_count(
            chat_ids=["123@c.us"],
            msg_ids=["false_123@c.us_M1"],
            stanza_ids=["M1"],
            has_untracked=False,
        )
        assert count == 0
        mock_post.assert_called_once_with(
            "http://127.0.0.1:3000/unread/visible_count",
            json={
                "chatIds": ["123@c.us"],
                "msgIds": ["false_123@c.us_M1"],
                "stanzaIds": ["M1"],
                "hasUntracked": False,
            },
            headers={},
            timeout=10,
        )

    resp_two = MagicMock()
    resp_two.status_code = 200
    resp_two.json.return_value = {"visibleCount": 2}
    with patch("requests.post", return_value=resp_two):
        assert tool.get_visible_unread_count(chat_ids=["123@c.us"]) == 2


def test_get_visible_unread_count_503_and_exception_fail_closed(mock_whatsapp_tool):
    import requests as req_lib

    tool, _ = mock_whatsapp_tool

    resp_503 = MagicMock()
    resp_503.status_code = 503
    with patch("requests.post", return_value=resp_503):
        assert tool.get_visible_unread_count(chat_ids=["123@c.us"]) == 0

    with patch("requests.post", side_effect=req_lib.exceptions.ConnectionError("refused")):
        assert tool.get_visible_unread_count(chat_ids=["123@c.us"]) == 0


def test_get_visible_unread_count_404_fallback_filters_non_messages(mock_whatsapp_tool):
    tool, _ = mock_whatsapp_tool

    resp_404 = MagicMock()
    resp_404.status_code = 404

    resp_unread = MagicMock()
    resp_unread.status_code = 200
    resp_unread.json.return_value = {
        "unread": [
            {"id": "false_111@g.us_GP2", "chatId": "111@g.us", "type": "gp2", "content": ""},
            {"id": "false_111@g.us_REV1", "chatId": "111@g.us", "type": "revoked", "content": ""},
            {"id": "false_222@c.us_REAL1", "chatId": "222@c.us", "type": "chat", "content": "Hello"},
        ]
    }

    with patch("requests.post", return_value=resp_404), patch("requests.get", return_value=resp_unread):
        assert tool.get_visible_unread_count(msg_ids=["false_111@g.us_REV1"], stanza_ids=["REV1"]) == 0
        assert tool.get_visible_unread_count(msg_ids=["false_222@c.us_REAL1"], stanza_ids=["REAL1"]) == 1
        assert tool.get_visible_unread_count(chat_ids=["111@g.us"], has_untracked=True) == 0
        assert tool.get_visible_unread_count(chat_ids=["222@c.us"], has_untracked=True) == 1


def test_whatsapp_unread_filters_non_message_and_revoked_items(mock_whatsapp_tool):
    tool, _ = mock_whatsapp_tool
    mock_status_resp = MagicMock()
    mock_status_resp.json.return_value = {"ready": True}

    mock_only_non_msgs = MagicMock()
    mock_only_non_msgs.json.return_value = {
        "unread": [
            {"id": "false_111@g.us_GP2", "chatId": "111@g.us", "type": "gp2", "content": ""},
            {"id": "false_222@c.us_E2E", "chatId": "222@c.us", "type": "e2e_notification", "content": ""},
            {"id": "false_222@c.us_REV", "chatId": "222@c.us", "type": "revoked", "content": ""},
            {"id": "false_222@c.us_EMPTY", "chatId": "222@c.us", "type": "chat", "content": "   "},
        ]
    }

    def fake_get_empty(url, *args, **kwargs):
        if url.endswith("/status"):
            return mock_status_resp
        return mock_only_non_msgs

    with patch("requests.get", side_effect=fake_get_empty):
        assert tool.execute("unread") == "No unread messages."

    mock_mixed = MagicMock()
    mock_mixed.json.return_value = {
        "unread": [
            {"id": "false_111@g.us_GP2", "chatId": "111@g.us", "type": "gp2", "content": ""},
            {
                "id": "false_222@c.us_REAL1",
                "chatId": "222@c.us",
                "chatName": "Alice",
                "senderName": "Alice",
                "senderNumber": "222",
                "content": "Actual message",
                "type": "chat",
                "hasMedia": False,
            },
        ]
    }

    def fake_get_mixed(url, *args, **kwargs):
        if url.endswith("/status"):
            return mock_status_resp
        return mock_mixed

    with patch("requests.get", side_effect=fake_get_mixed):
        res = tool.execute("unread")
        assert isinstance(res, str)
        assert "Actual message" in res
        assert "GP2" not in res


def test_whatsapp_on_message_revoked_forwarding(mock_whatsapp_tool):
    tool, _ = mock_whatsapp_tool
    revoked_events = []
    tool.message_revoked_callback = lambda **kw: revoked_events.append(kw)

    tool._on_message_revoked(
        msg_id="false_123@c.us_ABC",
        msg_stanza_id="ABC",
        chat_id="123@c.us",
        revoke_type="sender_revoke",
    )
    assert revoked_events == [
        {
            "msg_id": "false_123@c.us_ABC",
            "msg_stanza_id": "ABC",
            "chat_id": "123@c.us",
            "revoke_type": "sender_revoke",
        }
    ]


def test_js_browser_serialize_message_media_captions_in_node():
    """Regression: serializeMsgInBrowser extracts media captions and never leaks base64 msg.body thumbnails."""
    import json
    import re
    import shutil
    import subprocess

    node_bin = shutil.which("node")
    if not node_bin:
        pytest.skip("node binary not available")

    server_js_path = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "src", "tools", "whatsapp_node", "server.js")
    )
    with open(server_js_path, "r", encoding="utf-8") as f:
        src = f.read()

    match = re.search(
        r"(const browserSerializeMessage = `[\s\S]*?`;)\s*\n\s*async function downloadAndSaveMedia",
        src,
    )
    assert match is not None, "Could not locate browserSerializeMessage in server.js"
    helper_decl = match.group(1)

    node_script = r"""
const assert = require('assert');
const helperStr = (new Function(process.env.HELPER_DECL + '; return browserSerializeMessage;'))();
eval(helperStr);

global.window = {
    WPP: {
        contact: {
            get: async (id) => ({ name: 'Alice', pushname: 'Alice' }),
            getPnLidEntry: async () => null
        }
    }
};

(async () => {
    const fakeJpegThumb = '/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAgGBgcGBQgHBwcJCQgKDBQNDAsLDBkSEw8UHRofHh0aHBwgJC4nICIsIxwcKDcpLDAxNDQ0Hyc5PTgyPC4zNDL/wAALCAABAAEBAREA/8QAFAABAAAAAAAAAAAAAAAAAAAACf/EABQQAQAAAAAAAAAAAAAAAAAAAAD/2gAIAQEAAD8AVN//2Q==';
    const fakePngThumb = 'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==';
    const chat = { id: { _serialized: '120363024851923214@g.us', user: '120363024851923214' }, name: 'Dev Group' };

    // 1. Image with base64 thumbnail in body AND caption with @mention -> caption preserved, zero base64 leaked
    const imgRes = await serializeMsgInBrowser({
        id: { _serialized: 'false_120363024851923214@g.us_IMG1' },
        chatId: { _serialized: '120363024851923214@g.us' },
        from: { _serialized: '27821112222@c.us' },
        author: { _serialized: '27821112222@c.us' },
        notifyName: 'Alice',
        type: 'image',
        isMedia: true,
        hasMedia: true,
        body: fakeJpegThumb,
        caption: 'Look at this schematic @Amity!',
        t: 1776158101
    }, chat);
    assert.strictEqual(imgRes.type, 'image');
    assert.strictEqual(imgRes.hasMedia, true);
    assert.strictEqual(imgRes.content, 'Look at this schematic @Amity!');
    assert.strictEqual(imgRes.caption, 'Look at this schematic @Amity!');
    assert.ok(!imgRes.content.includes('/9j/'));

    // 2. Video and document with base64 thumbnail in body AND caption
    const vidRes = await serializeMsgInBrowser({
        id: { _serialized: 'false_120363024851923214@g.us_VID1' },
        chatId: { _serialized: '120363024851923214@g.us' },
        from: { _serialized: '27821112222@c.us' },
        notifyName: 'Bob',
        type: 'video',
        isMedia: true,
        body: fakeJpegThumb,
        caption: 'Demo clip for @262320127250573',
        t: 1776158102
    }, chat);
    assert.strictEqual(vidRes.content, 'Demo clip for @262320127250573');
    assert.strictEqual(vidRes.caption, 'Demo clip for @262320127250573');
    assert.strictEqual(vidRes.hasMedia, true);

    const docRes = await serializeMsgInBrowser({
        id: { _serialized: 'false_120363024851923214@g.us_DOC1' },
        chatId: { _serialized: '120363024851923214@g.us' },
        from: { _serialized: '27821112222@c.us' },
        notifyName: 'Carol',
        type: 'document',
        hasMedia: true,
        body: fakePngThumb,
        caption: 'Q4 budget spreadsheet',
        t: 1776158103
    }, chat);
    assert.strictEqual(docRes.content, 'Q4 budget spreadsheet');
    assert.strictEqual(docRes.caption, 'Q4 budget spreadsheet');
    assert.ok(!docRes.content.includes('iVBOR'));

    // 3. Caption stored only in msg._data.caption, msg.attributes.caption, or msg.get('caption')
    const dataCapRes = await serializeMsgInBrowser({
        id: { _serialized: 'false_120363024851923214@g.us_IMG2' },
        chatId: { _serialized: '120363024851923214@g.us' },
        from: { _serialized: '27821112222@c.us' },
        notifyName: 'Alice',
        type: 'image',
        isMedia: true,
        body: fakeJpegThumb,
        _data: { caption: 'Caption inside _data' },
        t: 1776158104
    }, chat);
    assert.strictEqual(dataCapRes.content, 'Caption inside _data');
    assert.strictEqual(dataCapRes.caption, 'Caption inside _data');

    const attrCapRes = await serializeMsgInBrowser({
        id: { _serialized: 'false_120363024851923214@g.us_IMG3' },
        chatId: { _serialized: '120363024851923214@g.us' },
        from: { _serialized: '27821112222@c.us' },
        notifyName: 'Alice',
        type: 'image',
        isMedia: true,
        body: fakeJpegThumb,
        attributes: { caption: 'Caption inside attributes' },
        t: 1776158105
    }, chat);
    assert.strictEqual(attrCapRes.content, 'Caption inside attributes');
    assert.strictEqual(attrCapRes.caption, 'Caption inside attributes');

    const getterCapRes = await serializeMsgInBrowser({
        id: { _serialized: 'false_120363024851923214@g.us_IMG4' },
        chatId: { _serialized: '120363024851923214@g.us' },
        from: { _serialized: '27821112222@c.us' },
        notifyName: 'Alice',
        type: 'video',
        body: fakeJpegThumb,
        get: (k) => (k === 'caption' ? 'Caption via getter()' : undefined),
        t: 1776158106
    }, chat);
    assert.strictEqual(getterCapRes.content, 'Caption via getter()');
    assert.strictEqual(getterCapRes.caption, 'Caption via getter()');

    // 4. Image / sticker / ptv with base64 thumbnail in body and NO caption -> content == '', caption == ''
    const noCapImg = await serializeMsgInBrowser({
        id: { _serialized: 'false_120363024851923214@g.us_IMG5' },
        chatId: { _serialized: '120363024851923214@g.us' },
        from: { _serialized: '27821112222@c.us' },
        notifyName: 'Alice',
        type: 'image',
        isMedia: true,
        hasMedia: true,
        body: fakeJpegThumb,
        t: 1776158107
    }, chat);
    assert.strictEqual(noCapImg.content, '');
    assert.strictEqual(noCapImg.caption, '');
    assert.strictEqual(noCapImg.hasMedia, true);

    const ptvRes = await serializeMsgInBrowser({
        id: { _serialized: 'false_120363024851923214@g.us_PTV1' },
        chatId: { _serialized: '120363024851923214@g.us' },
        from: { _serialized: '27821112222@c.us' },
        notifyName: 'Alice',
        type: 'ptv',
        body: fakeJpegThumb,
        t: 1776158108
    }, chat);
    assert.strictEqual(ptvRes.type, 'ptv');
    assert.strictEqual(ptvRes.hasMedia, true);
    assert.strictEqual(ptvRes.content, '');
    assert.strictEqual(ptvRes.caption, '');

    // Media message with msg.comment fallback when caption absent
    const commentRes = await serializeMsgInBrowser({
        id: { _serialized: 'false_120363024851923214@g.us_IMG6' },
        chatId: { _serialized: '120363024851923214@g.us' },
        from: { _serialized: '27821112222@c.us' },
        notifyName: 'Alice',
        type: 'image',
        isMedia: true,
        body: fakeJpegThumb,
        comment: 'Fallback comment text',
        t: 1776158109
    }, chat);
    assert.strictEqual(commentRes.content, 'Fallback comment text');
    assert.strictEqual(commentRes.caption, '');

    // 5. Regular text chat message -> content == msg.body unchanged
    const textRes = await serializeMsgInBrowser({
        id: { _serialized: 'false_120363024851923214@g.us_TXT1' },
        chatId: { _serialized: '120363024851923214@g.us' },
        from: { _serialized: '27821112222@c.us' },
        notifyName: 'Alice',
        type: 'chat',
        isMedia: false,
        hasMedia: false,
        body: 'Hello world! Plain text unchanged.',
        t: 1776158110
    }, chat);
    assert.strictEqual(textRes.type, 'chat');
    assert.strictEqual(textRes.hasMedia, false);
    assert.strictEqual(textRes.content, 'Hello world! Plain text unchanged.');
    assert.strictEqual(textRes.caption, '');

    console.log(JSON.stringify({ ok: true }));
})().catch(err => {
    console.error(err);
    process.exit(1);
});
"""
    env = dict(os.environ, HELPER_DECL=helper_decl)
    proc = subprocess.run([node_bin, "-e", node_script], capture_output=True, text=True, env=env, timeout=15)
    assert proc.returncode == 0, f"Node serializeMsgInBrowser test failed: {proc.stderr}\n{proc.stdout}"
    data = json.loads(proc.stdout.strip().splitlines()[-1])
    assert data == {"ok": True}


def test_whatsapp_format_media_captions_across_unread_recent_and_recent_chat(mock_whatsapp_tool, tmp_path):
    tool, _ = mock_whatsapp_tool
    img_file = tmp_path / "photo.jpg"
    img_file.write_bytes(b"\xff\xd8\xff\xe0" + b"\x00" * 32)
    vid_file = tmp_path / "clip.mp4"
    vid_file.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 32)

    mock_status_resp = MagicMock()
    mock_status_resp.json.return_value = {"ready": True}

    raw_ts = 1776158101
    expected_ts = WhatsAppSkill._format_timestamp(raw_ts)

    sample_messages = [
        {
            "id": "msg_img_cap",
            "chatId": "120363024851923214@g.us",
            "chatName": "Dev Group",
            "senderName": "Alice",
            "senderNumber": "27821112222",
            "timestamp": raw_ts,
            "type": "image",
            "hasMedia": True,
            "mediaPath": str(img_file),
            "content": "Check this screenshot @Amity",
            "caption": "Check this screenshot @Amity",
        },
        {
            "id": "msg_vid_nocap",
            "chatId": "120363024851923214@g.us",
            "chatName": "Dev Group",
            "senderName": "Bob",
            "senderNumber": "27823334444",
            "timestamp": raw_ts,
            "type": "video",
            "hasMedia": True,
            "mediaPath": str(vid_file),
            "content": "",
            "caption": "",
        },
        {
            "id": "msg_doc_cap_only",
            "chatId": "120363024851923214@g.us",
            "chatName": "Dev Group",
            "senderName": "Carol",
            "senderNumber": "27825556666",
            "timestamp": raw_ts,
            "type": "document",
            "hasMedia": True,
            "mediaPath": None,
            "content": "",
            "caption": "Updated architecture PDF",
        },
    ]

    mock_unread_resp = MagicMock()
    mock_unread_resp.json.return_value = {"unread": sample_messages}
    mock_recent_resp = MagicMock()
    mock_recent_resp.json.return_value = {"messages": sample_messages}

    def fake_get(url, *args, **kwargs):
        if url.endswith("/status"):
            return mock_status_resp
        if url.endswith("/unread"):
            return mock_unread_resp
        if "/recent" in url:
            return mock_recent_resp
        return MagicMock()

    expected_img_line = (
        f"- [CHANNEL: WHATSAPP_GROUP] [SOURCE_ID: 120363024851923214@g.us] [Dev Group] "
        f"[TIMESTAMP: {expected_ts}] Alice (+27821112222): [Image (Path: {img_file})] "
        f"Check this screenshot @Amity (MsgID: msg_img_cap)"
    )
    expected_vid_line = (
        f"- [CHANNEL: WHATSAPP_GROUP] [SOURCE_ID: 120363024851923214@g.us] [Dev Group] "
        f"[TIMESTAMP: {expected_ts}] Bob (+27823334444): [Video (Path: {vid_file})] "
        f"(MsgID: msg_vid_nocap)"
    )
    expected_doc_line = (
        f"- [CHANNEL: WHATSAPP_GROUP] [SOURCE_ID: 120363024851923214@g.us] [Dev Group] "
        f"[TIMESTAMP: {expected_ts}] Carol (+27825556666): [Media: document] "
        f"Updated architecture PDF (MsgID: msg_doc_cap_only)"
    )

    with patch("requests.get", side_effect=fake_get):
        for res in (
            tool.execute("unread"),
            tool.execute("recent", n=10),
            tool.execute("recent_chat", target="Dev Group", n=10),
        ):
            assert isinstance(res, str)
            assert expected_img_line in res
            assert expected_vid_line in res
            assert expected_doc_line in res
            # No ugly double spaces when a media message has no caption
            assert f"[Video (Path: {vid_file})]  (MsgID:" not in res


def test_whatsapp_format_message_line_defensively_strips_leaked_base64(mock_whatsapp_tool, tmp_path):
    tool, _ = mock_whatsapp_tool
    img_file = tmp_path / "thumb.jpg"
    img_file.write_bytes(b"\xff\xd8\xff\xe0" + b"\x00" * 16)

    leaked_blobs = [
        "/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAgGBgcGBQgHBwcJCQgKDBQNDAsLDBkSEw8UHRofHh0a",
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9aw==",
        "R0lGODlhAQABAIAAAAAAAP///yH5BAEAAAAALAAAAAABAAEAAAIBRAA7",
        "UklGRhIAAABXRUJQVlA4TAYAAAAvAAAAAAfQ//73v/+BiOh/AAA=",
        "AbCdEfGhIjKlMnOpQrStUvWxYz0123456789+/AbCdEfGhIjKlMnOpQrStUvWxYz0123456789+/AbCdEfGhIjKlMnOpQrStUvWxYz0123==",
    ]

    for idx, blob in enumerate(leaked_blobs):
        # 1. Legacy payload leaks base64 into content alongside caption -> caption shown, base64 stripped
        line_with_cap = tool._format_message_line(
            {
                "id": f"msg_leak_cap_{idx}",
                "chatId": "123@c.us",
                "chatName": "Alice",
                "senderName": "Alice",
                "senderNumber": "123",
                "timestamp": 1776158101,
                "type": "image",
                "hasMedia": True,
                "mediaPath": str(img_file),
                "content": blob,
                "caption": "Here is the real caption!",
            }
        )
        assert blob[:12] not in line_with_cap
        assert f"[Image (Path: {img_file})] Here is the real caption! (MsgID: msg_leak_cap_{idx})" in line_with_cap

        # 2. Legacy payload leaks base64 into content with NO caption -> base64 stripped, no double space
        line_no_cap = tool._format_message_line(
            {
                "id": f"msg_leak_nocap_{idx}",
                "chatId": "123@c.us",
                "chatName": "Alice",
                "senderName": "Alice",
                "senderNumber": "123",
                "timestamp": 1776158101,
                "type": "image",
                "hasMedia": True,
                "mediaPath": str(img_file),
                "content": blob,
            }
        )
        assert blob[:12] not in line_no_cap
        assert f"[Image (Path: {img_file})] (MsgID: msg_leak_nocap_{idx})" in line_no_cap
        assert f"[Image (Path: {img_file})]  (MsgID:" not in line_no_cap

    # 3. Normal captions (including long text, URLs, and excited repeated letters) must NOT be stripped
    normal_captions = [
        "Check https://example.com/some/very/long/path/with/query?a=1&b=2",
        "A" * 120,
        "Look at this photo from our hike in Kloof Gorge!",
    ]
    for idx, cap in enumerate(normal_captions):
        line = tool._format_message_line(
            {
                "id": f"msg_normal_{idx}",
                "chatId": "123@c.us",
                "chatName": "Alice",
                "senderName": "Alice",
                "senderNumber": "123",
                "timestamp": 1776158101,
                "type": "image",
                "hasMedia": True,
                "mediaPath": str(img_file),
                "content": cap,
                "caption": cap,
            }
        )
        assert f"[Image (Path: {img_file})] {cap} (MsgID: msg_normal_{idx})" in line



def test_whatsapp_surfaces_message_reactions_in_unread_and_recent_chat(mock_whatsapp_tool):
    tool, _ = mock_whatsapp_tool

    # Single & multi-sender reactions formatted cleanly before (MsgID: ...)
    line = tool._format_message_line(
        {
            "id": "msg_rx_1",
            "chatId": "120363000000000001@g.us",
            "chatName": "Project Team",
            "senderName": "Sam",
            "senderNumber": "27820000103",
            "timestamp": 1776158101,
            "type": "chat",
            "content": "Thinking things through..",
            "reactions": [
                {"emoji": "👍", "count": 2, "senders": ["Alice", "Bob"], "hasReactionByMe": False},
                {"emoji": "🎯", "count": 1, "senders": ["You"], "hasReactionByMe": True},
                {"emoji": "", "count": 0, "senders": []},
            ],
        }
    )
    assert "Thinking things through.. [Reactions: 👍 (Alice, Bob), 🎯 (You)] (MsgID: msg_rx_1)" in line

    # Messages without reactions keep exact legacy format without a [Reactions:] tag
    plain_line = tool._format_message_line(
        {
            "id": "msg_rx_2",
            "chatId": "123@c.us",
            "chatName": "Alice",
            "senderName": "Alice",
            "senderNumber": "123",
            "timestamp": 1776158102,
            "type": "chat",
            "content": "Plain message",
            "reactions": [],
        }
    )
    assert "[Reactions:" not in plain_line
    assert "Plain message (MsgID: msg_rx_2)" in plain_line

    # Count-only fallback when sender names are omitted
    count_only = tool._format_reactions_suffix([{"emoji": "🔥", "count": 3, "senders": []}])
    assert count_only == " [Reactions: 🔥 x3]"


def test_whatsapp_resolves_unambiguous_address_book_target_and_skips_oa_uids(mock_whatsapp_tool, tmp_path):
    tool, mock_orch = mock_whatsapp_tool
    from core.address_book import AddressBookManager

    ab_file = tmp_path / "address_book.json"
    mgr = AddressBookManager(filepath=str(ab_file))
    mgr.add_contact("+27820000101", "Jordan Taylor", "Owner")
    mgr.add_contact("+OA-1234-5678", "Nova", "Agent")
    mgr.add_contact("+27820000001", "Chris Alpha", "Friend")
    mgr.add_contact("+27820000002", "Chris Beta", "Friend")

    with patch("core.address_book.AddressBookManager", return_value=mgr):
        # Unambiguous partial name resolves to phone
        assert tool._resolve_target_from_address_book("Jordan") == "+27820000101"
        # +OA chatroom UID is never mistaken for a WhatsApp target
        assert tool._resolve_target_from_address_book("Nova") == "Nova"
        # Ambiguous partial match is left untouched for bridge recency tie-breaking
        assert tool._resolve_target_from_address_book("Chris") == "Chris"
        # Explicit JIDs and phone numbers are never rewritten
        assert tool._resolve_target_from_address_book("100000000000102@lid") == "100000000000102@lid"
        assert tool._resolve_target_from_address_book("+27820000102") == "+27820000102"


def test_whatsapp_format_bridge_error_surfaces_details(mock_whatsapp_tool):
    tool, _ = mock_whatsapp_tool
    assert tool._format_bridge_error({"error": "Recent extraction failed", "details": "Chat not found for 123@c.us"}) == (
        "Error: Recent extraction failed (Chat not found for 123@c.us)"
    )
    assert tool._format_bridge_error({"error": "Target not found"}) == "Error: Target not found"
