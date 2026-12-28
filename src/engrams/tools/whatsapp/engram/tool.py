import json
import logging
import os
import re
import subprocess
import requests
from datetime import datetime, timezone
from typing import List, Dict, Any
from core.cerebrum import Tool
from core.cache_manager import CacheManager
from core.whatsapp_daemon import (
    WhatsAppDaemon,
    extract_whatsapp_stanza_id,
    is_visible_whatsapp_message,
    validate_outbound_file_path,
)


class WhatsAppSkill(Tool):
    name = "WhatsApp"
    icon = "💬"
    color = "#25D366"
    async_commands = []
    sleep_exempt = False
    required_capabilities = ("network", "filesystem_agent", "pulse_emit")
    description = "Allows you to read and send WhatsApp messages. Note: If you encounter a protocol mismatch error, try WhatsApp_reset_connection to download the latest WPPConnect engine patch and restart the server."
    commands = [
        "unread (Fetch all unread messages)",
        "recent [n] (Fetch n most recent messages, default 30)",
        "recent_chat <target> [n] (Fetch n recent messages from a specific target/contact/group)",
        "send <target> <message> (Send a text message)",
        "send_voice <target> <message> (Send a text message that gets converted to voice/TTS and sent)",
        "send_location <target> <latitude> <longitude> [name] [address] [url] (Send a location pin with GPS coordinates)",
        "send_contact <target> <contact_name> <contact_phone> [organization] [email] (Send a contact card / vCard)",
        "vote_poll <msgId> <options> (Vote in a WhatsApp poll by message ID and option ID(s) or option text(s))",
        "react <msgId> <reaction> (React to a specific message with an emoji)",
        "mark_read <chatId> (Mark a chat as read)",
        "reset_connection (Clears WhatsApp cache, checks for engine updates, and restarts the server if stuck in a QR loop)"
    ]

    def __init__(self, orchestrator=None):
        super().__init__(orchestrator)
        from core.whatsapp_daemon import WhatsAppDaemon
        agent_id = self.orchestrator.agent_id if self.orchestrator else None
        self.daemon = WhatsAppDaemon(agent_id=agent_id)
        self.daemon.message_callback = self._on_message_received
        self.daemon.message_revoked_callback = self._on_message_revoked
        self.daemon.status_callback = self._on_status_notice
        self.base_url = self.daemon.base_url
        self.data_dir = self.daemon.data_dir
        self.transcriber = None
        self.daemon.start()

    def register_pulse_trigger(self, pulse_engine):
        if pulse_engine is None:
            return
        self.message_received_callback = pulse_engine.handle_whatsapp_message
        self.message_revoked_callback = pulse_engine.handle_whatsapp_message_revoked
        pulse_engine.whatsapp_visible_unread_checker = self.get_visible_unread_count

    def unregister_pulse_trigger(self, pulse_engine):
        self.message_received_callback = None
        self.message_revoked_callback = None
        if pulse_engine is not None and getattr(pulse_engine, "whatsapp_visible_unread_checker", None) == self.get_visible_unread_count:
            pulse_engine.whatsapp_visible_unread_checker = None

    def _on_status_notice(self, notice: str):
        if hasattr(self, 'orchestrator') and self.orchestrator:
            if hasattr(self.orchestrator, 'append_to_conversation'):
                self.orchestrator.append_to_conversation("System", notice)
            elif hasattr(self.orchestrator, 'on_message_appended') and self.orchestrator.on_message_appended:
                self.orchestrator.on_message_appended.emit("System", notice)

    def _on_message_received(self, sender_id, sender_name, **kwargs):
        if hasattr(self, 'message_received_callback') and self.message_received_callback:
            self.message_received_callback(sender_id, sender_name, **kwargs)

    def _on_message_revoked(self, **kwargs):
        if hasattr(self, 'message_revoked_callback') and self.message_revoked_callback:
            self.message_revoked_callback(**kwargs)

    def _bridge_headers(self) -> Dict[str, str]:
        """Returns HTTP Authorization headers for authenticating with the local WhatsApp bridge."""
        daemon = getattr(self, "daemon", None)
        if daemon is not None and hasattr(daemon, "get_headers"):
            try:
                hdrs = daemon.get_headers()
                if isinstance(hdrs, dict):
                    return hdrs
            except Exception:
                pass
        agent_id = getattr(self.orchestrator, "agent_id", None) if getattr(self, "orchestrator", None) else None
        return WhatsAppDaemon.get_auth_headers(agent_id)

    def get_visible_unread_count(self, chat_ids=None, msg_ids=None, stanza_ids=None, has_untracked: bool = False) -> int:
        """Returns the count of visible unread user messages matching the pending pulse batch (fail-closed to 0)."""
        if getattr(self.daemon, "is_downloading_chrome", False) is True:
            return 0

        clean_chat_ids = [str(c).strip() for c in (chat_ids or []) if str(c or "").strip()]
        clean_msg_ids = [str(m).strip() for m in (msg_ids or []) if str(m or "").strip()]
        clean_stanza_ids = [str(s).strip() for s in (stanza_ids or []) if str(s or "").strip()]

        try:
            res = requests.post(
                f"{self.base_url}/unread/visible_count",
                json={
                    "chatIds": clean_chat_ids,
                    "msgIds": clean_msg_ids,
                    "stanzaIds": clean_stanza_ids,
                    "hasUntracked": bool(has_untracked),
                },
                headers=self._bridge_headers(),
                timeout=10,
            )
            if res.status_code == 200:
                data = res.json()
                val = data.get("visibleCount", 0)
                if isinstance(val, (int, float)) and not isinstance(val, bool):
                    return max(0, int(val))
                return 0

            if res.status_code == 404:
                unread_res = requests.get(
                    f"{self.base_url}/unread",
                    headers=self._bridge_headers(),
                    timeout=10,
                )
                if unread_res.status_code != 200:
                    return 0
                unread_data = unread_res.json()
                raw_unread = unread_data.get("unread")
                if "error" in unread_data or not isinstance(raw_unread, list):
                    return 0
                visible_msgs = [m for m in raw_unread if is_visible_whatsapp_message(m)]

                chat_id_set = set(clean_chat_ids)
                msg_id_set = set(clean_msg_ids)
                stanza_id_set = set(clean_stanza_ids)
                matched_msg_count = 0
                matched_chat_count = 0
                for m in visible_msgs:
                    m_id = str(m.get("id") or "").strip()
                    m_stanza = extract_whatsapp_stanza_id(m.get("id"))
                    m_chat_candidates = {
                        str(m.get(k) or "").strip()
                        for k in ("chatId", "sender", "from")
                        if m.get(k)
                    }
                    if (m_id and m_id in msg_id_set) or (m_stanza and m_stanza in stanza_id_set):
                        matched_msg_count += 1
                    if m_chat_candidates & chat_id_set:
                        matched_chat_count += 1

                if not has_untracked and (msg_id_set or stanza_id_set):
                    return matched_msg_count
                if chat_id_set:
                    return matched_chat_count
                return len(visible_msgs)

            logging.debug(
                f"WhatsAppSkill: /unread/visible_count returned HTTP {res.status_code}; treating visible unread count as 0."
            )
            return 0
        except Exception as e:
            logging.debug(f"WhatsAppSkill: Failed to verify visible unread count: {e}")
            return 0

    def get_tool_declarations(self) -> List[Dict[str, Any]]:
        return [
            {
                "name": "WhatsApp_unread",
                "description": "Fetch unread messages with timestamps.",
                "parameters": {"type": "OBJECT", "properties": {}}
            },
            {
                "name": "WhatsApp_recent",
                "description": "Fetch n most recent messages across all chats.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "n": {"type": "INTEGER", "description": "Limit (default 30)."}
                    }
                }
            },
            {
                "name": "WhatsApp_recent_chat",
                "description": "Fetch recent messages from a target chat.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "target": {"type": "STRING", "description": "Name, phone, or ID."},
                        "n": {"type": "INTEGER", "description": "Limit (default 30)."}
                    },
                    "required": ["target"]
                }
            },
            {
                "name": "WhatsApp_send",
                "description": "Send message/media. Pass reply_to MsgID when replying; mention by phone (no '+') or plain name—never LID.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "target": {"type": "STRING", "description": "Name, phone, or ID."},
                        "message": {"type": "STRING", "description": "Text or caption."},
                        "media_path": {"type": "STRING", "description": "File path (max 16MB)."},
                        "reply_to": {"type": "STRING", "description": "MsgID."}
                    },
                    "required": ["target"]
                }
            },
            {
                "name": "WhatsApp_send_voice",
                "description": "Send TTS voice note (pass reply_to MsgID when replying).",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "target": {"type": "STRING", "description": "Name, phone, or ID."},
                        "message": {"type": "STRING", "description": "Transcript."},
                        "reply_to": {"type": "STRING", "description": "MsgID."}
                    },
                    "required": ["target", "message"]
                }
            },
            {
                "name": "WhatsApp_send_location",
                "description": "Send GPS location pin.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "target": {"type": "STRING", "description": "Name, phone, or ID."},
                        "latitude": {"type": "NUMBER", "description": "Latitude."},
                        "longitude": {"type": "NUMBER", "description": "Longitude."},
                        "name": {"type": "STRING", "description": "Place name."},
                        "address": {"type": "STRING", "description": "Address."},
                        "url": {"type": "STRING", "description": "URL."},
                        "reply_to": {"type": "STRING", "description": "MsgID."}
                    },
                    "required": ["target", "latitude", "longitude"]
                }
            },
            {
                "name": "WhatsApp_send_contact",
                "description": "Send vCard contact(s).",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "target": {"type": "STRING", "description": "Name, phone, or ID."},
                        "contact_name": {"type": "STRING", "description": "Full name."},
                        "contact_phone": {"type": "STRING", "description": "Phone/JID."},
                        "organization": {"type": "STRING", "description": "Org."},
                        "email": {"type": "STRING", "description": "Email."},
                        "vcard": {"type": "STRING", "description": "Raw RFC 2426 vCard."},
                        "contacts": {"type": "STRING", "description": "JSON list of {name, phone}."},
                        "reply_to": {"type": "STRING", "description": "MsgID."}
                    },
                    "required": ["target"]
                }
            },
            {
                "name": "WhatsApp_vote_poll",
                "description": "Vote in a poll by option ID ('0') or exact text ([] retracts).",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "msgId": {
                            "type": "STRING",
                            "description": "Poll MsgID."
                        },
                        "options": {
                            "type": "ARRAY",
                            "items": {"type": "STRING"},
                            "description": "Option IDs/names or []."
                        }
                    },
                    "required": ["msgId", "options"]
                }
            },
            {
                "name": "WhatsApp_mark_read",
                "description": "Mark chat as read after handling.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "chatId": {"type": "STRING", "description": "Chat ID."}
                    },
                    "required": ["chatId"]
                }
            },
            {
                "name": "WhatsApp_react",
                "description": "React with an emoji to a message (use sparingly).",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "msgId": {"type": "STRING", "description": "MsgID."},
                        "reaction": {"type": "STRING", "description": "Emoji."}
                    },
                    "required": ["msgId", "reaction"]
                }
            },
            {
                "name": "WhatsApp_reset_connection",
                "description": "Restart WhatsApp bridge, clear caches, and update WA-JS.",
                "parameters": {"type": "OBJECT", "properties": {}}
            },
        ]

    def get_auth_status(self) -> Dict[str, Any]:
        try:
            res = requests.get(
                f"{self.base_url}/status",
                headers=self._bridge_headers(),
                timeout=10,
            )
            if res.status_code == 200:
                return res.json()
        except requests.exceptions.RequestException:
            pass
        return {"ready": False, "qr": None}

    @classmethod
    def _format_timestamp(cls, raw_timestamp: Any) -> str:
        """
        Formats a raw timestamp (Unix epoch seconds/ms, numeric string, ISO string, datetime, or None)
        into a standardized local datetime string: YYYY-MM-DD HH:MM:SS.
        Returns "Unknown" when missing or unparseable instead of fabricating the current time.
        """
        dt = None
        if raw_timestamp is not None:
            if isinstance(raw_timestamp, (int, float)):
                if raw_timestamp > 0:
                    try:
                        ts = raw_timestamp / 1000.0 if raw_timestamp > 1e11 else float(raw_timestamp)
                        dt = datetime.fromtimestamp(ts, tz=timezone.utc).astimezone()
                    except Exception:
                        dt = None
            elif isinstance(raw_timestamp, str):
                clean = raw_timestamp.strip()
                if clean:
                    if clean.lstrip("-").replace(".", "", 1).isdigit():
                        try:
                            val = float(clean)
                            if val > 0:
                                ts = val / 1000.0 if val > 1e11 else val
                                dt = datetime.fromtimestamp(ts, tz=timezone.utc).astimezone()
                        except Exception:
                            dt = None
                    else:
                        try:
                            iso_str = clean.replace("Z", "+00:00")
                            dt = datetime.fromisoformat(iso_str)
                            if dt.tzinfo:
                                dt = dt.astimezone()
                            else:
                                dt = dt.replace(tzinfo=timezone.utc).astimezone()
                        except Exception:
                            dt = None
            elif isinstance(raw_timestamp, datetime):
                if raw_timestamp.tzinfo:
                    dt = raw_timestamp.astimezone()
                else:
                    dt = raw_timestamp.replace(tzinfo=timezone.utc).astimezone()

        if dt is None:
            return "Unknown"

        return dt.strftime("%Y-%m-%d %H:%M:%S")

    @classmethod
    def _format_poll_content(cls, poll: Dict[str, Any]) -> str:
        question = poll.get("question") or poll.get("pollName") or "Untitled Poll"
        raw_selectable = poll.get("selectableOptionsCount")
        if raw_selectable is None:
            raw_selectable = 0 if poll.get("allowMultipleAnswers", False) else 1
        if raw_selectable == 1:
            type_label = "Single Choice (max 1)"
        elif isinstance(raw_selectable, int) and raw_selectable > 1:
            type_label = f"Multiple Choice (max {raw_selectable})"
        else:
            type_label = "Multiple Choice"

        options = poll.get("options") or []
        opt_summaries = []
        option_by_id = {}
        my_voted_ids = list(poll.get("myVotes") or [])
        for idx, opt in enumerate(options):
            if isinstance(opt, dict):
                lid = opt.get("localId", idx)
                name = opt.get("name", f"Option {idx}")
                vcount = opt.get("voteCount", 0)
                voters = opt.get("voters") or []
                if opt.get("votedByMe") and lid not in my_voted_ids:
                    my_voted_ids.append(lid)
            else:
                lid = idx
                name = str(opt)
                vcount = 0
                voters = []
            option_by_id[lid] = name
            vote_word = "1 vote" if vcount == 1 else f"{vcount} votes"
            voter_detail = f"{vote_word}: {', '.join(str(v) for v in voters)}" if voters else vote_word
            opt_summaries.append(f'[{lid}] "{name}" ({voter_detail})')

        if my_voted_ids:
            my_vote_summary = ", ".join(
                f'[{lid}] "{option_by_id[lid]}"' if lid in option_by_id else f"[{lid}]"
                for lid in my_voted_ids
            )
        else:
            my_vote_summary = "None"

        return (
            f'[Poll: "{question}" | Type: {type_label} | '
            f'Options: {" ; ".join(opt_summaries)} | Your Vote: {my_vote_summary}]'
        )

    @classmethod
    def _format_reactions_suffix(cls, reactions: Any) -> str:
        """Formats aggregated WhatsApp message reactions as a compact inline suffix."""
        if not isinstance(reactions, list) or not reactions:
            return ""
        parts = []
        for item in reactions:
            if not isinstance(item, dict):
                continue
            emoji = str(item.get("emoji") or item.get("aggregateEmoji") or "").strip()
            if not emoji:
                continue
            raw_senders = item.get("senders") or []
            senders = [str(s).strip() for s in raw_senders if isinstance(s, str) and s.strip()]
            raw_count = item.get("count")
            try:
                count = int(raw_count) if raw_count is not None else len(senders)
            except (TypeError, ValueError):
                count = len(senders)
            if count <= 0 and not senders:
                if item.get("hasReactionByMe"):
                    senders = ["You"]
                    count = 1
                else:
                    continue
            if senders:
                extra = count - len(senders)
                sender_str = ", ".join(senders)
                if extra > 0:
                    sender_str = f"{sender_str} +{extra}"
                parts.append(f"{emoji} ({sender_str})")
            elif count > 1:
                parts.append(f"{emoji} x{count}")
            else:
                parts.append(emoji)
        if not parts:
            return ""
        return f" [Reactions: {', '.join(parts)}]"

    _MEDIA_MESSAGE_TYPES = frozenset({
        "image", "video", "document", "sticker", "ptt", "audio", "ptv",
    })
    _BASE64_MEDIA_PREFIXES = ("/9j/", "iVBORw0KGgo", "R0lGOD", "UklGR")
    _BASE64_CHARS_RE = re.compile(r"^[A-Za-z0-9+/]+={0,2}$")

    @classmethod
    def _looks_like_base64_blob(cls, text: Any) -> bool:
        """Returns True if text looks like a leaked raw base64 media thumbnail blob."""
        if not isinstance(text, str):
            return False
        s = text.strip()
        if not s or any(ch.isspace() for ch in s):
            return False
        if s.startswith("data:") and ";base64," in s[:64]:
            payload = s.split(";base64,", 1)[1]
            return len(payload) >= 12 and bool(cls._BASE64_CHARS_RE.fullmatch(payload))
        if not cls._BASE64_CHARS_RE.fullmatch(s):
            return False
        if len(s) >= 12 and s.startswith(cls._BASE64_MEDIA_PREFIXES):
            return True
        if len(s) >= 100:
            has_upper = any("A" <= ch <= "Z" for ch in s)
            has_lower = any("a" <= ch <= "z" for ch in s)
            has_digit_or_sym = any(("0" <= ch <= "9") or ch in "+/=" for ch in s)
            if has_upper and has_lower and has_digit_or_sym:
                return True
        return False

    def _format_message_line(self, msg: Dict[str, Any], media_files: list = None, max_media: int = None) -> str:
        raw_content = msg.get('content', '')
        content = raw_content if isinstance(raw_content, str) else ('' if raw_content is None else str(raw_content))
        raw_caption = msg.get('caption', '')
        caption = raw_caption if isinstance(raw_caption, str) else ''
        msg_type = str(msg.get('type') or 'chat').strip().lower()

        if msg_type in ['location', 'live_location']:
            # Location messages are structured and omit raw map thumbnails
            pass
        elif msg_type in ['vcard', 'multi_vcard', 'contact']:
            # Contact card messages are structured and omit raw vcards/media
            pass
        elif msg_type in ['poll_creation', 'poll'] or isinstance(msg.get('poll'), dict):
            # Poll messages are structured and omit media
            if not content and isinstance(msg.get('poll'), dict):
                content = self._format_poll_content(msg['poll'])
        else:
            media_path = msg.get('mediaPath')
            has_existing_media_file = bool(media_path and os.path.exists(media_path))
            is_media = bool(
                has_existing_media_file
                or msg.get('hasMedia')
                or msg.get('isMedia')
                or msg_type in self._MEDIA_MESSAGE_TYPES
            )
            if is_media:
                clean_caption = caption.strip()
                clean_content = content.strip()
                if not clean_content or self._looks_like_base64_blob(clean_content):
                    media_text = clean_caption
                else:
                    media_text = clean_content

                if has_existing_media_file:
                    if msg_type in ['ptt', 'audio']:
                        media_tag = f"[Voice Message (Path: {media_path})]"
                        if media_files is not None:
                            if max_media is None or len(media_files) < max_media:
                                media_files.append(media_path)
                    elif msg_type in ['image', 'document', 'video']:
                        media_tag = f"[{msg_type.capitalize()} (Path: {media_path})]"
                    else:
                        media_tag = f"[Media: {msg_type} (Path: {media_path})]"
                else:
                    media_tag = f"[Media: {msg_type}]"

                content = f"{media_tag} {media_text}" if media_text else media_tag
            elif not content and caption:
                content = caption

        chat_id = msg.get('chatId', '')
        channel_type = "WHATSAPP_GROUP" if str(chat_id).endswith("@g.us") else "WHATSAPP_DM"
        sender_display = f"{msg['senderName']} (+{msg['senderNumber']})" if msg.get(
            'senderNumber') else msg.get('senderName', 'Unknown')
        chat_name = msg.get('chatName', '')
        raw_ts = msg.get('timestamp') if msg.get('timestamp') is not None else msg.get('t')
        timestamp_str = self._format_timestamp(raw_ts)
        msg_id = msg.get('id', '')
        reactions_suffix = self._format_reactions_suffix(msg.get('reactions'))
        return f"- [CHANNEL: {channel_type}] [SOURCE_ID: {chat_id}] [{chat_name}] [TIMESTAMP: {timestamp_str}] {sender_display}: {content}{reactions_suffix} (MsgID: {msg_id})\n"

    @staticmethod
    def _format_bridge_error(data: Any) -> str:
        """Formats a bridge JSON error payload, surfacing details when present."""
        if not isinstance(data, dict):
            return f"Error: {data}"
        err = str(data.get("error", "Unknown error"))
        details = data.get("details")
        if details:
            details_str = str(details).strip()
            if details_str and details_str not in err:
                return f"Error: {err} ({details_str})"
        return f"Error: {err}"

    def _resolve_target_from_address_book(self, target: Any) -> Any:
        """Resolves an unambiguous human name to a phone/WhatsApp ID via the agent's Address Book."""
        if not isinstance(target, str):
            return target
        stripped = target.strip()
        if not stripped:
            return target
        # Do not rewrite explicit JIDs or phone-like inputs
        if "@" in stripped or re.fullmatch(r"[\d+\-\s()]{7,}", stripped):
            return target

        try:
            from core.address_book import AddressBookManager
            agent_id = getattr(self.orchestrator, "agent_id", None) if getattr(self, "orchestrator", None) else None
            manager = AddressBookManager(agent_id=agent_id)
            matches = manager.lookup_by_name(stripped)
            if not matches:
                return target

            def extract_whatsapp_target(contact: dict):
                custom = contact.get("custom_fields") if isinstance(contact.get("custom_fields"), dict) else {}
                wa_id = custom.get("whatsapp_id")
                if isinstance(wa_id, str) and wa_id.strip():
                    return wa_id.strip()
                phone = str(contact.get("phone_number") or "").strip()
                if not phone:
                    return None
                upper_phone = phone.upper()
                if upper_phone.startswith("+OA-") or upper_phone.startswith("OA-"):
                    return None
                digits = re.sub(r"\D", "", phone)
                if len(digits) < 7:
                    return None
                return phone

            valid = []
            for c in matches:
                resolved = extract_whatsapp_target(c)
                if resolved:
                    valid.append((c, resolved))
            if not valid:
                return target

            lower_target = stripped.lower()
            exact = [res for c, res in valid if str(c.get("name", "")).strip().lower() == lower_target]
            if len(exact) == 1:
                return exact[0]
            if len(valid) == 1:
                return valid[0][1]
        except Exception:
            pass
        return target

    def execute(self, command: str, *args, **kwargs) -> Any:
        if getattr(self.daemon, "is_downloading_chrome", False) is True:
            return "[System Notice: WhatsApp bridge is currently completing its one-time browser engine download. Please retry in a moment.]"

        if command in ["unread", "recent", "recent_chat"]:
            CacheManager.clear_expired(os.path.join(
                self.data_dir, 'uploads'), max_age_days=1.0)

        if command == "reset_connection":
            try:
                self.daemon.restart()
                return "WhatsApp server restarted. Please check the terminal if a new QR code is required."
            except Exception as e:
                return f"Failed to reset connection: {e}"

        try:
            status = requests.get(
                f"{self.base_url}/status",
                headers=self._bridge_headers(),
                timeout=10,
            ).json()
            if not status.get("ready"):
                return "WhatsApp client is still initializing or not ready. If it is stuck, use WhatsApp_reset_connection to fix it."
        except requests.exceptions.RequestException:
            if getattr(self.daemon, "is_downloading_chrome", False) is True:
                return "[System Notice: WhatsApp bridge is currently completing its one-time browser engine download. Please retry in a moment.]"
            return "WhatsApp bridge is not running. If it crashed, use WhatsApp_reset_connection to restart it."

        if command == "unread":
            try:
                res = requests.get(
                    f"{self.base_url}/unread",
                    headers=self._bridge_headers(),
                    timeout=15,
                )
                data = res.json()
                if "error" in data:
                    return self._format_bridge_error(data)

                unread = [m for m in data.get("unread", []) if is_visible_whatsapp_message(m)]

                if hasattr(self, 'orchestrator') and self.orchestrator:
                    is_low_token = self.orchestrator.settings_manager.get(
                        "core.low-token-mode", False)
                else:
                    is_low_token = False

                if is_low_token and len(unread) > 5:
                    unread = unread[:5]

                if not unread:
                    return "No unread messages."

                output = "Unread Messages:\n"
                media_files = []
                for msg in unread:
                    output += self._format_message_line(msg, media_files=media_files)

                if media_files:
                    output += "\n[SYSTEM NOTE: Voice message audio has been attached to your multimodal context. If your multimodal audio input fails to understand or process it, use the Media_transcribe_audio tool to transcribe the voice note. To respond, use WhatsApp_send, WhatsApp_send_voice, WhatsApp_send_location, WhatsApp_send_contact, or WhatsApp_vote_poll.]"
                    return {
                        "result": output,
                        "media": media_files
                    }
                else:
                    output += "\n[SYSTEM NOTE: If you need to view or listen to any media attachments, use the Media_read tool. To respond, use WhatsApp_send, WhatsApp_send_voice, WhatsApp_send_location, WhatsApp_send_contact, or WhatsApp_vote_poll.]"
                    return output
            except Exception as e:
                return f"Failed to fetch unread messages: {e}"

        elif command == "recent":
            n = kwargs.get('n') or (args[0] if len(args) > 0 else 30)
            if hasattr(self, 'orchestrator') and self.orchestrator:
                is_low_token = self.orchestrator.settings_manager.get(
                    "core.low-token-mode", False)
            else:
                is_low_token = False
            if is_low_token:
                n = min(int(n), 5)

            try:
                res = requests.get(
                    f"{self.base_url}/recent?n={n}",
                    headers=self._bridge_headers(),
                    timeout=15,
                )
                data = res.json()
                if "error" in data:
                    return self._format_bridge_error(data)

                messages = data.get("messages", [])
                if not messages:
                    return "No recent messages."

                output = f"Recent Messages (Last {len(messages)}):\n"
                media_files = []
                for msg in messages:
                    output += self._format_message_line(msg, media_files=media_files, max_media=5)

                if media_files:
                    output += "\n[SYSTEM NOTE: Voice message audio has been attached to your multimodal context. If your multimodal audio input fails to understand or process it, use the Media_transcribe_audio tool to transcribe the voice note. To respond, use WhatsApp_send, WhatsApp_send_voice, WhatsApp_send_location, WhatsApp_send_contact, or WhatsApp_vote_poll.]"
                    return {
                        "result": output,
                        "media": media_files
                    }
                else:
                    output += "\n[SYSTEM NOTE: If you need to view or listen to any media attachments, use the Media_read tool. To respond, use WhatsApp_send, WhatsApp_send_voice, WhatsApp_send_location, WhatsApp_send_contact, or WhatsApp_vote_poll.]"
                    return output
            except Exception as e:
                return f"Failed to fetch recent messages: {e}"

        elif command == "recent_chat":
            target = kwargs.get('target') or (args[0] if args else None)
            if not target:
                return "Usage: recent_chat <target> [n]"
            n = kwargs.get('n') or (args[1] if len(args) > 1 else 30)
            if hasattr(self, 'orchestrator') and self.orchestrator:
                is_low_token = self.orchestrator.settings_manager.get(
                    "core.low-token-mode", False)
            else:
                is_low_token = False
            if is_low_token:
                n = min(int(n), 5)

            try:
                target = self._resolve_target_from_address_book(target)

                import urllib.parse
                safe_target = urllib.parse.quote(target)
                res = requests.get(
                    f"{self.base_url}/recent?n={n}&target={safe_target}",
                    headers=self._bridge_headers(),
                    timeout=15,
                )
                data = res.json()
                if "error" in data:
                    return self._format_bridge_error(data)

                messages = data.get("messages", [])
                if not messages:
                    return f"No recent messages for {target}."

                output = f"Recent Messages for {target} (Last {len(messages)}):\n"
                media_files = []
                for msg in messages:
                    output += self._format_message_line(msg, media_files=media_files, max_media=5)

                if media_files:
                    output += "\n[SYSTEM NOTE: Voice message audio has been attached to your multimodal context. If your multimodal audio input fails to understand or process it, use the Media_transcribe_audio tool to transcribe the voice note. To respond, use WhatsApp_send, WhatsApp_send_voice, WhatsApp_send_location, WhatsApp_send_contact, or WhatsApp_vote_poll.]"
                    return {
                        "result": output,
                        "media": media_files
                    }
                else:
                    output += "\n[SYSTEM NOTE: If you need to view or listen to any media attachments, use the Media_read tool. To respond, use WhatsApp_send, WhatsApp_send_voice, WhatsApp_send_location, WhatsApp_send_contact, or WhatsApp_vote_poll.]"
                    return output
            except Exception as e:
                return f"Failed: {e}"

        elif command == "send":
            target = kwargs.get('target')
            message = kwargs.get('message', "")
            media_path = kwargs.get('media_path')
            reply_to = kwargs.get('reply_to')

            if not target and len(args) >= 1:
                target = args[0]
                if len(args) >= 2:
                    message = " ".join(args[1:])

            if not target or (not message and not media_path):
                return "Usage: send <target> <message> [media_path]"

            try:
                target = self._resolve_target_from_address_book(target)

                payload = {"target": target, "text": message}
                if reply_to:
                    payload["reply_to"] = reply_to

                if media_path:
                    agent_id = getattr(self.orchestrator, "agent_id", None) if getattr(self, "orchestrator", None) else None
                    agent_name = None
                    if getattr(self, "orchestrator", None) and getattr(self.orchestrator, "settings_manager", None):
                        try:
                            raw_name = self.orchestrator.settings_manager.get("core.agent.name", "")
                            if isinstance(raw_name, str) and raw_name.strip():
                                agent_name = raw_name.strip()
                        except Exception:
                            pass
                    extra_dirs = []
                    if getattr(self, "data_dir", None):
                        extra_dirs.append(os.path.join(self.data_dir, "uploads"))

                    real_media_path, path_err = validate_outbound_file_path(
                        media_path,
                        agent_id=agent_id,
                        agent_name=agent_name,
                        extra_allowed_dirs=extra_dirs,
                        max_bytes=16 * 1024 * 1024,
                    )
                    if path_err is not None or not real_media_path:
                        return path_err or f"Error: Media file not allowed at {media_path}"

                    from core.media_type import detect_mime_type
                    mime_type = detect_mime_type(real_media_path, fallback_mime="application/octet-stream") or "application/octet-stream"

                    with open(real_media_path, 'rb') as f:
                        filename = os.path.basename(real_media_path)
                        files = {'media': (filename, f, mime_type)}
                        data_payload = {"target": target}
                        if message:
                            data_payload["text"] = message
                        if reply_to:
                            data_payload["reply_to"] = reply_to

                        res = requests.post(
                            f"{self.base_url}/send",
                            data=data_payload,
                            files=files,
                            headers=self._bridge_headers(),
                            timeout=60,
                        )
                else:
                    res = requests.post(
                        f"{self.base_url}/send",
                        json=payload,
                        headers=self._bridge_headers(),
                        timeout=15,
                    )

                data = res.json()
                if "error" in data:
                    return self._format_bridge_error(data)
                return f"Message sent to {target} successfully."
            except Exception as e:
                return f"Failed to send message: {e}"

        elif command == "send_voice":
            target = kwargs.get('target')
            message = kwargs.get('message')
            reply_to = kwargs.get('reply_to')

            if not target and len(args) >= 2:
                target = args[0]
                message = " ".join(args[1:])

            if not target or not message:
                return "Usage: send_voice <target> <message text to speak>"

            try:
                target = self._resolve_target_from_address_book(target)

                import tempfile
                from core.audio_output import synthesize_speech_to_file

                settings = getattr(self.orchestrator, 'settings_manager', None) if hasattr(
                    self, 'orchestrator') and self.orchestrator else None
                agent_id = getattr(self.orchestrator, 'agent_id', None) if hasattr(
                    self, 'orchestrator') and self.orchestrator else None

                temp_fd, temp_ogg = tempfile.mkstemp(suffix=".ogg")
                os.close(temp_fd)

                try:
                    audio_path = synthesize_speech_to_file(
                        text=message,
                        output_path=temp_ogg,
                        agent_id=agent_id,
                        settings=settings
                    )

                    if os.path.exists(audio_path) and os.path.getsize(audio_path) > 0:
                        with open(audio_path, 'rb') as f:
                            files = {'media': ('voice.ogg', f, 'audio/ogg')}
                            data = {'target': target, 'isVoice': 'true'}
                            if reply_to:
                                data['reply_to'] = reply_to

                            res = requests.post(
                                f"{self.base_url}/send",
                                data=data,
                                files=files,
                                headers=self._bridge_headers(),
                                timeout=30,
                            )
                            res_data = res.json()

                        if "error" in res_data:
                            return self._format_bridge_error(res_data)
                        return f"Voice message sent to {target} successfully."
                    else:
                        return "Failed to convert TTS audio to OGG."
                except Exception as e:
                    return f"Failed to generate TTS audio: {e}"
                finally:
                    if os.path.exists(temp_ogg):
                        os.remove(temp_ogg)

            except Exception as e:
                return f"Failed to send voice message: {e}"

        elif command == "send_location":
            target = kwargs.get('target')
            lat = kwargs.get('latitude') if kwargs.get('latitude') is not None else kwargs.get('lat')
            lng = kwargs.get('longitude') if kwargs.get('longitude') is not None else kwargs.get('lng')
            name = kwargs.get('name')
            address = kwargs.get('address')
            url = kwargs.get('url')
            reply_to = kwargs.get('reply_to')

            if not target and len(args) >= 1:
                target = args[0]
            if lat is None and len(args) >= 2:
                lat = args[1]
            if lng is None and len(args) >= 3:
                lng = args[2]
            if not name and len(args) >= 4:
                name = args[3]
            if not address and len(args) >= 5:
                address = args[4]
            if not url and len(args) >= 6:
                url = args[5]

            if not target or lat is None or lng is None:
                return "Usage: send_location <target> <latitude> <longitude> [name] [address] [url]"

            try:
                lat = float(lat)
                lng = float(lng)
            except (ValueError, TypeError):
                return "Error: Latitude and longitude must be valid numbers."

            try:
                target = self._resolve_target_from_address_book(target)

                payload = {
                    "target": target,
                    "lat": lat,
                    "lng": lng
                }
                if name:
                    payload["name"] = name
                if address:
                    payload["address"] = address
                if url:
                    payload["url"] = url
                if reply_to:
                    payload["reply_to"] = reply_to

                res = requests.post(
                    f"{self.base_url}/send_location",
                    json=payload,
                    headers=self._bridge_headers(),
                    timeout=15,
                )
                data = res.json()
                if "error" in data:
                    return self._format_bridge_error(data)
                return f"Location pin sent to {target} successfully."
            except Exception as e:
                return f"Failed to send location pin: {e}"

        elif command == "send_contact":
            target = kwargs.get('target')
            contact_name = kwargs.get('contact_name') or kwargs.get('name')
            contact_phone = kwargs.get('contact_phone') or kwargs.get('phone') or kwargs.get('contact_id')
            organization = kwargs.get('organization') or kwargs.get('org')
            email = kwargs.get('email')
            vcard = kwargs.get('vcard')
            contacts = kwargs.get('contacts')
            reply_to = kwargs.get('reply_to')

            if not target and len(args) >= 1:
                target = args[0]
            if not contact_name and len(args) >= 2:
                contact_name = args[1]
            if not contact_phone and len(args) >= 3:
                contact_phone = args[2]
            if not organization and len(args) >= 4:
                organization = args[3]
            if not email and len(args) >= 5:
                email = args[4]

            if not target or (not contact_name and not contact_phone and not vcard and not contacts):
                return "Usage: send_contact <target> <contact_name> <contact_phone> [organization] [email]"

            try:
                target = self._resolve_target_from_address_book(target)

                # If contact_name is given without contact_phone or vcard or contacts, try Address Book
                if not contact_phone and contact_name and not vcard and not contacts:
                    resolved_contact = self._resolve_target_from_address_book(contact_name)
                    if resolved_contact and resolved_contact != contact_name:
                        contact_phone = resolved_contact

                if isinstance(contacts, str):
                    try:
                        contacts = json.loads(contacts)
                    except Exception:
                        pass

                payload = {"target": target}
                if contact_name:
                    payload["name"] = contact_name
                if contact_phone:
                    payload["phone"] = contact_phone
                if organization:
                    payload["organization"] = organization
                if email:
                    payload["email"] = email
                if vcard:
                    payload["vcard"] = vcard
                if contacts:
                    payload["contacts"] = contacts
                if reply_to:
                    payload["reply_to"] = reply_to

                res = requests.post(
                    f"{self.base_url}/send_contact",
                    json=payload,
                    headers=self._bridge_headers(),
                    timeout=15,
                )
                data = res.json()
                if "error" in data:
                    return self._format_bridge_error(data)
                label = contact_name or (f"{len(contacts)} contacts" if isinstance(contacts, list) else "Contact card")
                return f"Contact card for {label} sent to {target} successfully."
            except Exception as e:
                return f"Failed to send contact card: {e}"

        elif command in ["vote_poll", "vote"]:
            msg_id = (
                kwargs.get("msgId")
                or kwargs.get("msg_id")
                or kwargs.get("poll_id")
            )
            has_options_kwarg = "options" in kwargs or "option" in kwargs
            raw_options = (
                kwargs.get("options")
                if "options" in kwargs
                else kwargs.get("option")
            )

            if not msg_id and len(args) >= 1:
                msg_id = args[0]
                if not has_options_kwarg and len(args) >= 2:
                    raw_options = list(args[1:])
                    has_options_kwarg = True

            if not msg_id or not has_options_kwarg or raw_options is None or isinstance(raw_options, bool):
                return "Usage: vote_poll <msgId> <options>"

            normalized_options: list[str] = []
            if isinstance(raw_options, (int, float)):
                normalized_options = [str(int(raw_options))]
            elif isinstance(raw_options, str):
                stripped = raw_options.strip()
                if not stripped:
                    return "Usage: vote_poll <msgId> <options>"
                if stripped.startswith("[") and stripped.endswith("]"):
                    try:
                        parsed = json.loads(stripped)
                        if isinstance(parsed, list):
                            normalized_options = [
                                str(int(x)) if isinstance(x, (int, float)) and not isinstance(x, bool) else str(x).strip()
                                for x in parsed
                                if x is not None and not isinstance(x, bool) and str(x).strip()
                            ]
                        else:
                            normalized_options = [stripped]
                    except Exception:
                        normalized_options = [stripped]
                else:
                    normalized_options = [stripped]
            elif isinstance(raw_options, (list, tuple, set)):
                for item in raw_options:
                    if item is None or isinstance(item, bool):
                        continue
                    if isinstance(item, (int, float)):
                        normalized_options.append(str(int(item)))
                    else:
                        item_str = str(item).strip()
                        if item_str:
                            normalized_options.append(item_str)
            else:
                return "Usage: vote_poll <msgId> <options>"

            try:
                res = requests.post(
                    f"{self.base_url}/vote_poll",
                    json={"msgId": msg_id, "options": normalized_options},
                    headers=self._bridge_headers(),
                    timeout=15,
                )
                data = res.json()
                if "error" in data:
                    return self._format_bridge_error(data)

                poll_question = data.get("question") or ""
                selected_opts = data.get("selectedOptions")
                if isinstance(selected_opts, list):
                    if not selected_opts:
                        if poll_question:
                            return f'Retracted vote from poll "{poll_question}" successfully.'
                        return "Retracted vote from poll successfully."
                    labels = [
                        f'[{opt.get("localId")}] "{opt.get("name")}"'
                        if isinstance(opt, dict) and opt.get("localId") is not None
                        else str(opt.get("name") if isinstance(opt, dict) else opt)
                        for opt in selected_opts
                    ]
                    joined = ", ".join(labels)
                    if poll_question:
                        return f'Voted for {joined} in poll "{poll_question}" successfully.'
                    return f"Voted for {joined} successfully."

                if not normalized_options:
                    return "Retracted vote from poll successfully."
                return f"Voted for {', '.join(normalized_options)} successfully."
            except Exception as e:
                return f"Failed to vote in poll: {e}"

        elif command == "react":
            msg_id = kwargs.get('msgId')
            reaction = kwargs.get('reaction')

            if not msg_id and len(args) >= 2:
                msg_id = args[0]
                reaction = args[1]

            if not msg_id or not reaction:
                return "Usage: react <msgId> <reaction>"

            try:
                res = requests.post(
                    f"{self.base_url}/react",
                    json={"msgId": msg_id, "reaction": reaction},
                    headers=self._bridge_headers(),
                    timeout=10,
                )
                data = res.json()
                if "error" in data:
                    return self._format_bridge_error(data)
                return f"Reacted with {reaction} successfully."
            except Exception as e:
                return f"Failed to react: {e}"

        elif command == "mark_read":
            chat_id = kwargs.get('chatId') or (args[0] if args else None)
            if not chat_id:
                return "Usage: mark_read <chatId>"
            try:
                res = requests.post(
                    f"{self.base_url}/mark_read",
                    json={"chatId": chat_id},
                    headers=self._bridge_headers(),
                    timeout=10,
                )
                data = res.json()
                if "error" in data:
                    return self._format_bridge_error(data)
                return f"Chat {chat_id} marked as read."
            except Exception as e:
                return f"Failed to mark as read: {e}"

        return f"Unknown command: {command}"

    def shutdown(self):
        if hasattr(self, 'daemon') and self.daemon:
            self.daemon.stop()

    def __del__(self):
        self.shutdown()

