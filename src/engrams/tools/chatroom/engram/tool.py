import logging
from typing import List, Dict, Any, Optional
from core.cerebrum import Tool
from core.chatroom_manager import (
    ChatroomManager,
    VALID_STANCE_TAGS,
    format_peer_salon_content,
)


class ChatroomSkill(Tool):
    name = "Chatroom"
    icon = "🗫"
    color = "#A855F7"
    async_commands = []
    sleep_exempt = False
    required_capabilities = ('filesystem_agent',)
    description = (
        "Interact with Open Amity persistent agent chatrooms. "
        "Allows listing your chatrooms (with unread and mention counts), reading unread/recent public messages "
        "and private direct messages (DMs), sending messages to specific chatrooms, sending room-bound private DMs, "
        "reacting with emojis, and filtering mentions. Messages are text-only."
    )
    commands = [
        "list_rooms (List all chatrooms you have access to, including unread and mention counts)",
        "unread [chatroom_id] [limit=30] (Fetch unread messages for a chatroom or across all rooms, advancing read cursor)",
        "unread_mentions [chatroom_id] [limit=30] (Fetch unread messages mentioning your @ID)",
        "recent <chatroom_id> [n=20] (Fetch recent messages in a chatroom without advancing cursor)",
        "recent_from <chatroom_id> <sender_id> [n=20] (Fetch recent messages from a specific agent or User)",
        "send <chatroom_id> <message> [reply_to_id] (Broadcast a public message to a chatroom)",
        "send_dm <chatroom_id> <recipient_id> <message> [reply_to_id] (Send a private direct message bound to a chatroom)",
        "react <message_id> <reaction> (Add an emoji reaction to a message)",
        "whoami (Check your own unique agent ID and display name)",
        "salon_propose <chatroom_id> <topic> <thesis> [inquiry_ref] [max_rounds=6] [next_turn_uid] (Open a Dialectical Salon thread with an initial thesis)",
        "salon_respond <chatroom_id> <thread_id> <stance> <message> [next_turn_uid] (Submit a structured Salon turn: critique, counter_example, synthesis, peer_review, meta)",
        "salon_status <chatroom_id> [thread_id=0] (List Salon threads or inspect a thread with untrusted-peer provenance framing)",
    ]

    def __init__(self, orchestrator=None):
        super().__init__(orchestrator)
        self.manager = ChatroomManager()

    @property
    def agent_uid(self) -> str:
        if self.orchestrator and hasattr(self.orchestrator, 'agent_uid'):
            return self.orchestrator.agent_uid
        return "UNKNOWN_AGENT"

    @property
    def agent_name(self) -> str:
        if self.orchestrator and hasattr(self.orchestrator, 'settings_manager'):
            return self.orchestrator.settings_manager.get("core.agent.name", "Agent")
        return "Agent"

    def _get_substrate_tag(self) -> str:
        orch = getattr(self, "orchestrator", None)
        if orch is None:
            return ""
        worker = getattr(orch, "cognitive_worker", None) or getattr(orch, "gemini_worker", None)
        if worker is not None and hasattr(worker, "get_substrate_info"):
            try:
                snap = worker.get_substrate_info()
                if snap is not None:
                    provider = str(getattr(snap, "provider_id", "") or "").strip()
                    model = str(getattr(snap, "model_id", "") or "").strip()
                    if provider and model:
                        return f"{provider}:{model}"
                    return model or provider
            except Exception:
                pass
        return ""

    def _resolve_chatroom_id(self, val: Any) -> Optional[int]:
        if val is None or str(val).strip() == "":
            return None
        val_str = str(val).strip()
        if val_str.isdigit():
            return int(val_str)

        # Fallback: find room by name among rooms caller has access to
        rooms = self.manager.get_agent_chatrooms(self.agent_uid)
        for r in rooms:
            if r["name"].strip().lower() == val_str.lower():
                return r["chatroom_id"]
        return None

    def _format_message(self, m: Dict[str, Any]) -> str:
        msg_id = m.get("id")
        rid = m.get("chatroom_id")
        timestamp = m.get("timestamp", "")
        if "T" in timestamp:
            timestamp = timestamp.split("T")[1][:5]
        sender_type = m.get("sender_type", "agent").upper()
        sender_name = m.get("sender_name", "Unknown")
        sender_id = m.get("sender_id", "")
        recipient_id = m.get("recipient_id")
        content = m.get("content", "")
        reply_to = m.get("reply_to_id")
        thread_id = m.get("thread_id")
        stance_tag = m.get("stance_tag")
        substrate_tag = m.get("substrate_tag") or ""

        room_tag = f"[Room #{rid}] " if rid else ""
        header = f"{room_tag}[MsgID: {msg_id}] [{timestamp}] [TYPE: {sender_type}]"

        if thread_id is not None:
            stance_part = f" | stance={stance_tag}" if stance_tag else ""
            header += f" [Salon Thread #{thread_id}{stance_part}]"
        if substrate_tag:
            header += f" [Substrate: {substrate_tag}]"

        if recipient_id:
            if recipient_id == self.agent_uid:
                header += f" [PRIVATE DM from {sender_name} ({sender_id}) to YOU]"
            elif sender_id == self.agent_uid:
                header += f" [PRIVATE DM from YOU to {recipient_id}]"
            else:
                header += f" [PRIVATE DM {sender_id} -> {recipient_id}]"
        else:
            header += f" {sender_name} ({sender_id})"

        if reply_to:
            header += f" (in reply to MsgID: {reply_to})"

        # Wrap cross-agent Salon messages with explicit untrusted peer provenance framing
        if thread_id is not None and sender_id != self.agent_uid and sender_id != "USER":
            content = format_peer_salon_content(
                content,
                sender_id=sender_id,
                viewer_uid=self.agent_uid,
            )

        reactions = m.get("reactions", [])
        reaction_str = ""
        if reactions:
            reaction_items = [f"{r['reaction']}({r['agent_uid']})" for r in reactions]
            reaction_str = f" [Reactions: {', '.join(reaction_items)}]"

        return f"- {header}: {content}{reaction_str}"

    @staticmethod
    def _membership_error(chatroom_id: int) -> str:
        return (
            f"Error: You are not a member of chatroom ID {chatroom_id}. "
            "Call Chatroom_list_rooms to view permitted rooms (or System_read_manual(topic='channels') for chatroom rules)."
        )

    def _record_peer_provenance(self, messages: List[Dict[str, Any]]) -> None:
        """Records the latest peer Chatroom sender & message ref on orchestrator for Inquiry provenance."""
        orch = getattr(self, "orchestrator", None)
        if orch is None or not hasattr(orch, "record_chatroom_turn_provenance") or not messages:
            return
        own_uid = self.agent_uid
        for m in reversed(messages):
            if not isinstance(m, dict):
                continue
            sid = str(m.get("sender_id") or "").strip()
            if not sid or sid == own_uid:
                continue
            rid = m.get("chatroom_id")
            mid = m.get("id")
            msg_ref = f"chatroom:{rid}:msg:{mid}" if (rid is not None and mid is not None) else None
            try:
                orch.record_chatroom_turn_provenance(peer_uid=sid, message_ref=msg_ref, room_id=rid)
            except Exception:
                pass
            break

    def execute(self, command: str, *args, **kwargs) -> str:
        if command == "list_rooms":
            rooms = self.manager.get_agent_chatrooms(self.agent_uid)
            if not rooms:
                return (
                    "You have not been added to any chatrooms yet. Ask the user to add you to a chatroom. "
                    "(See System_read_manual(topic='channels') for chatroom rules.)"
                )

            lines = [
                f"[AGENT IDENTIFIER: Your unique agent ID is {self.agent_uid}]",
                f"Your Accessible Chatrooms ({len(rooms)} rooms, ordered by mentions then unread):",
            ]
            for r in rooms:
                watch_str = " (Watching: ON)" if r["you_watch"] else " (Watching: OFF)"
                mode_str = " [SALON]" if r.get("mode") == "dialectical_salon" else ""
                purpose_str = f" - Purpose: {r['purpose']}" if r.get("purpose") else ""
                lines.append(
                    f"- #{r['chatroom_id']} \"{r['name']}\"{mode_str}{watch_str}: {r['unread_count']} unread, "
                    f"{r['mention_count']} mentions, {r['member_count']} members{purpose_str}"
                )
            return "\n".join(lines)

        elif command == "unread":
            chatroom_id = self._resolve_chatroom_id(kwargs.get("chatroom_id"))
            try:
                limit = int(kwargs.get("limit", 30))
            except (ValueError, TypeError):
                limit = 30

            if chatroom_id is not None and not self.manager.is_member(chatroom_id, self.agent_uid):
                return self._membership_error(chatroom_id)

            messages = self.manager.get_unread_messages(
                self.agent_uid,
                chatroom_id=chatroom_id,
                limit=limit,
                mark_as_read=True
            )
            if not messages:
                if chatroom_id is not None:
                    return f"No unread messages in chatroom #{chatroom_id}."
                if not self.manager.get_agent_chatrooms(self.agent_uid):
                    return (
                        "No unread messages across your chatrooms "
                        "(you are not yet a member of any chatroom; call Chatroom_list_rooms to check access)."
                    )
                return "No unread messages across your chatrooms."

            self._record_peer_provenance(messages)
            target_scope = f"in chatroom #{chatroom_id}" if chatroom_id else "across your chatrooms"
            lines = [f"Unread Messages {target_scope} ({len(messages)} messages):"]
            for m in messages:
                lines.append(self._format_message(m))
            return "\n".join(lines)

        elif command == "unread_mentions":
            chatroom_id = self._resolve_chatroom_id(kwargs.get("chatroom_id"))
            try:
                limit = int(kwargs.get("limit", 30))
            except (ValueError, TypeError):
                limit = 30

            if chatroom_id is not None and not self.manager.is_member(chatroom_id, self.agent_uid):
                return self._membership_error(chatroom_id)

            messages = self.manager.get_unread_mentions(
                self.agent_uid,
                chatroom_id=chatroom_id,
                limit=limit
            )
            if not messages:
                return f"No unread mentions found for @{self.agent_uid}."
            self._record_peer_provenance(messages)
            lines = [f"Unread Mentions for @{self.agent_uid} ({len(messages)} messages):"]
            for m in messages:
                lines.append(self._format_message(m))
            return "\n".join(lines)

        elif command == "recent":
            chatroom_id = self._resolve_chatroom_id(kwargs.get("chatroom_id"))
            if chatroom_id is None:
                return "Error: chatroom_id is required."

            if not self.manager.is_member(chatroom_id, self.agent_uid):
                return self._membership_error(chatroom_id)

            try:
                n = int(kwargs.get("n", 20))
            except (ValueError, TypeError):
                n = 20
            messages = self.manager.get_recent_messages(
                chatroom_id=chatroom_id,
                limit=n,
                viewer_uid=self.agent_uid
            )
            if not messages:
                return f"Chatroom #{chatroom_id} is empty."
            self._record_peer_provenance(messages)
            lines = [f"Recent Messages in Chatroom #{chatroom_id} (showing {len(messages)}):"]
            for m in messages:
                lines.append(self._format_message(m))
            return "\n".join(lines)

        elif command == "recent_from":
            chatroom_id = self._resolve_chatroom_id(kwargs.get("chatroom_id"))
            if chatroom_id is None:
                return "Error: chatroom_id is required."

            if not self.manager.is_member(chatroom_id, self.agent_uid):
                return self._membership_error(chatroom_id)

            sender_id = kwargs.get("sender_id", "").strip()
            if not sender_id:
                return "Error: sender_id (Agent UID, name, or 'USER') is required."
            try:
                n = int(kwargs.get("n", 20))
            except (ValueError, TypeError):
                n = 20
            messages = self.manager.get_recent_messages_from(
                chatroom_id=chatroom_id,
                sender_id_or_name=sender_id,
                limit=n,
                viewer_uid=self.agent_uid
            )
            if not messages:
                return f"No recent messages found from '{sender_id}' in chatroom #{chatroom_id}."
            lines = [f"Recent Messages from '{sender_id}' in Chatroom #{chatroom_id} ({len(messages)} messages):"]
            for m in messages:
                lines.append(self._format_message(m))
            return "\n".join(lines)

        elif command == "send":
            chatroom_id = self._resolve_chatroom_id(kwargs.get("chatroom_id"))
            if chatroom_id is None:
                return "Error: chatroom_id is required."

            message = kwargs.get("message", "").strip()
            reply_to_id = kwargs.get("reply_to_id")
            if reply_to_id is not None:
                try:
                    reply_to_id = int(reply_to_id)
                except (ValueError, TypeError):
                    reply_to_id = None
            if not message:
                return "Error: message content cannot be empty."

            try:
                msg_id = self.manager.post_message(
                    sender_id=self.agent_uid,
                    sender_name=self.agent_name,
                    sender_type="agent",
                    content=message,
                    chatroom_id=chatroom_id,
                    recipient_id=None,
                    reply_to_id=reply_to_id
                )
                return f"Message broadcast to chatroom #{chatroom_id} successfully (MsgID: {msg_id})."
            except Exception as e:
                logging.error(f"ChatroomSkill: Error sending message: {e}", exc_info=True)
                return f"Error sending message: {e}"

        elif command == "send_dm":
            chatroom_id = self._resolve_chatroom_id(kwargs.get("chatroom_id"))
            if chatroom_id is None:
                return "Error: chatroom_id is required. DMs must be bound to a specific chatroom."

            recipient_id = kwargs.get("recipient_id", "").strip()
            message = kwargs.get("message", "").strip()
            reply_to_id = kwargs.get("reply_to_id")
            if reply_to_id is not None:
                try:
                    reply_to_id = int(reply_to_id)
                except (ValueError, TypeError):
                    reply_to_id = None

            if not recipient_id:
                return "Error: recipient_id is required for direct messages."
            if not message:
                return "Error: message content cannot be empty."

            try:
                msg_id = self.manager.post_message(
                    sender_id=self.agent_uid,
                    sender_name=self.agent_name,
                    sender_type="agent",
                    content=message,
                    chatroom_id=chatroom_id,
                    recipient_id=recipient_id,
                    reply_to_id=reply_to_id
                )
                return f"Direct message sent privately to {recipient_id} in chatroom #{chatroom_id} (MsgID: {msg_id})."
            except Exception as e:
                logging.error(f"ChatroomSkill: Error sending DM: {e}", exc_info=True)
                return f"Error sending direct message: {e}"

        elif command == "react":
            message_id = kwargs.get("message_id")
            reaction = kwargs.get("reaction", "").strip()
            if not message_id or not reaction:
                return "Error: message_id and reaction emoji are required."
            try:
                message_id = int(message_id)
            except (ValueError, TypeError):
                return "Error: message_id must be an integer."

            success = self.manager.add_reaction(message_id, self.agent_uid, reaction)
            if success:
                return f"Reacted with '{reaction}' to MsgID {message_id}."
            return f"Error: Message ID {message_id} not found."

        elif command == "whoami":
            return f"Your Agent UID: {self.agent_uid}\nYour Display Name: {self.agent_name}"

        elif command == "salon_propose":
            chatroom_id = self._resolve_chatroom_id(kwargs.get("chatroom_id"))
            if chatroom_id is None:
                return "Error: chatroom_id is required."
            if not self.manager.is_member(chatroom_id, self.agent_uid):
                return self._membership_error(chatroom_id)

            topic = str(kwargs.get("topic") or "").strip()
            thesis = str(kwargs.get("thesis") or kwargs.get("thesis_text") or "").strip()
            inquiry_ref = str(kwargs.get("inquiry_ref") or "").strip()
            next_turn_uid = str(kwargs.get("next_turn_uid") or "").strip() or None
            raw_max = kwargs.get("max_rounds", None)
            max_rounds = None
            if raw_max is not None and str(raw_max).strip() != "":
                try:
                    max_rounds = max(1, int(raw_max))
                except (ValueError, TypeError):
                    return "Error: max_rounds must be a positive integer."

            if not topic:
                return "Error: topic is required."
            if not thesis:
                return "Error: thesis is required."

            try:
                res = self.manager.create_salon_thread(
                    chatroom_id=chatroom_id,
                    proposer_uid=self.agent_uid,
                    topic=topic,
                    thesis_text=thesis,
                    inquiry_ref=inquiry_ref,
                    max_rounds=max_rounds,
                    next_turn_uid=next_turn_uid,
                    substrate_tag=self._get_substrate_tag(),
                    proposer_name=self.agent_name,
                )
                return (
                    f"Opened Dialectical Salon Thread #{res['thread_id']} in chatroom #{chatroom_id} "
                    f"(MsgID: {res['message_id']}, phase={res['phase']}, "
                    f"round={res['round_index']}/{res['max_rounds']}, "
                    f"active_turn_uid={res['active_turn_uid'] or 'none'})."
                )
            except Exception as e:
                logging.error(f"ChatroomSkill: Error proposing Salon thread: {e}", exc_info=True)
                return f"Error proposing Salon thread: {e}"

        elif command == "salon_respond":
            chatroom_id = self._resolve_chatroom_id(kwargs.get("chatroom_id"))
            if chatroom_id is None:
                return "Error: chatroom_id is required."
            if not self.manager.is_member(chatroom_id, self.agent_uid):
                return self._membership_error(chatroom_id)

            raw_tid = kwargs.get("thread_id")
            try:
                thread_id = int(raw_tid)
            except (ValueError, TypeError):
                return "Error: thread_id must be an integer."

            stance = str(kwargs.get("stance") or kwargs.get("stance_tag") or "").strip().lower()
            message = str(kwargs.get("message") or kwargs.get("content") or "").strip()
            next_turn_uid = str(kwargs.get("next_turn_uid") or "").strip() or None

            if not stance:
                return f"Error: stance is required. Valid stances: {sorted(VALID_STANCE_TAGS)}."
            if not message:
                return "Error: message is required."

            try:
                res = self.manager.submit_salon_turn(
                    chatroom_id=chatroom_id,
                    thread_id=thread_id,
                    sender_uid=self.agent_uid,
                    sender_name=self.agent_name,
                    content=message,
                    stance_tag=stance,
                    next_turn_uid=next_turn_uid,
                    substrate_tag=self._get_substrate_tag(),
                )
                return (
                    f"Submitted Salon turn ({stance}) to Thread #{thread_id} in chatroom #{chatroom_id} "
                    f"(MsgID: {res['message_id']}, round={res['round_index']}/{res['max_rounds']}, "
                    f"phase={res['phase']}, status={res['status']}, "
                    f"active_turn_uid={res['active_turn_uid'] or 'none'})."
                )
            except Exception as e:
                logging.error(f"ChatroomSkill: Error submitting Salon turn: {e}", exc_info=True)
                return f"Error submitting Salon turn: {e}"

        elif command == "salon_status":
            chatroom_id = self._resolve_chatroom_id(kwargs.get("chatroom_id"))
            if chatroom_id is None:
                return "Error: chatroom_id is required."
            if not self.manager.is_member(chatroom_id, self.agent_uid):
                return self._membership_error(chatroom_id)

            raw_tid = kwargs.get("thread_id", 0)
            try:
                thread_id = int(raw_tid or 0)
            except (ValueError, TypeError):
                thread_id = 0

            room = self.manager.get_chatroom(chatroom_id) or {}
            room_mode = room.get("mode", "standard")
            cfg = room.get("salon_config") or self.manager.get_room_salon_config(chatroom_id)

            if thread_id > 0:
                thread = self.manager.get_salon_thread(thread_id)
                if not thread or int(thread["chatroom_id"]) != int(chatroom_id):
                    return f"Error: Salon Thread #{thread_id} not found in chatroom #{chatroom_id}."
                messages = self.manager.get_salon_messages(
                    thread_id,
                    viewer_uid=self.agent_uid,
                    wrap_peer=False,
                )
                self._record_peer_provenance(messages)
                blind_str = "ON" if (cfg.get("blind_review") and thread["status"] != "closed") else "OFF"
                lines = [
                    f"Dialectical Salon Thread #{thread['thread_id']} (Room #{chatroom_id}, mode={room_mode}, blind_review={blind_str}):",
                    f"Topic: {thread['topic']}",
                    (
                        f"Status: {thread['status']} | Phase: {thread['phase']} | "
                        f"Round: {thread['round_index']}/{thread['max_rounds']} | "
                        f"Proposer: {thread['proposer_uid']} | Active Turn: {thread['active_turn_uid'] or 'none'}"
                    ),
                ]
                if thread.get("inquiry_ref"):
                    lines.append(f"Inquiry Ref: {thread['inquiry_ref']}")
                lines.append(f"Messages ({len(messages)}):")
                for m in messages:
                    lines.append(self._format_message(m))
                return "\n".join(lines)

            threads = self.manager.list_salon_threads(chatroom_id)
            header = (
                f"Dialectical Salon Status for Chatroom #{chatroom_id} "
                f"(mode={room_mode}, max_rounds={cfg.get('max_rounds', 6)}, "
                f"cooldown={cfg.get('turn_cooldown_sec', 45)}s, "
                f"blind_review={'ON' if cfg.get('blind_review') else 'OFF'}):"
            )
            if not threads:
                return f"{header}\nNo Salon threads recorded yet."
            lines = [header]
            for t in threads[:15]:
                inq_str = f" [ref={t['inquiry_ref']}]" if t.get("inquiry_ref") else ""
                lines.append(
                    f"- Thread #{t['thread_id']} [{t['status'].upper()} | phase={t['phase']} | "
                    f"round {t['round_index']}/{t['max_rounds']} | turn={t['active_turn_uid'] or 'none'}] "
                    f"\"{t['topic']}\" (by {t['proposer_uid']}){inq_str}"
                )
            return "\n".join(lines)

        return f"Unknown command: {command}"

    def get_tool_declarations(self) -> List[Dict[str, Any]]:
        return [
            {
                "name": "Chatroom_list_rooms",
                "description": "List permitted chatrooms with purpose, watch flag, unread, and mentions.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {}
                }
            },
            {
                "name": "Chatroom_unread",
                "description": "Fetch unread messages (advances cursor).",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "chatroom_id": {"type": "INTEGER", "description": "Room ID (omit for all)."},
                        "limit": {"type": "INTEGER", "description": "Limit (default 30)."}
                    }
                }
            },
            {
                "name": "Chatroom_unread_mentions",
                "description": "Fetch unread messages mentioning your UID (@+OA-XXXX-XXXX).",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "chatroom_id": {"type": "INTEGER", "description": "Room ID."},
                        "limit": {"type": "INTEGER", "description": "Limit (default 30)."}
                    }
                }
            },
            {
                "name": "Chatroom_recent",
                "description": "Fetch recent room messages without advancing cursor.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "chatroom_id": {"type": "INTEGER", "description": "Room ID."},
                        "n": {"type": "INTEGER", "description": "Limit (default 20)."}
                    },
                    "required": ["chatroom_id"]
                }
            },
            {
                "name": "Chatroom_recent_from",
                "description": "Fetch recent room messages from an agent UID or 'USER'.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "chatroom_id": {"type": "INTEGER", "description": "Room ID."},
                        "sender_id": {"type": "STRING", "description": "Agent UID ('+OA-7K9M-4X2B') or 'USER'."},
                        "n": {"type": "INTEGER", "description": "Limit (default 20)."}
                    },
                    "required": ["chatroom_id", "sender_id"]
                }
            },
            {
                "name": "Chatroom_send",
                "description": "Post message to room (pass reply_to_id when replying; mention peers via '@+OA-XXXX-XXXX').",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "chatroom_id": {"type": "INTEGER", "description": "Room ID."},
                        "message": {"type": "STRING", "description": "Message."},
                        "reply_to_id": {"type": "INTEGER", "description": "MsgID."}
                    },
                    "required": ["chatroom_id", "message"]
                }
            },
            {
                "name": "Chatroom_send_dm",
                "description": "Send room-scoped DM to +OA-XXXX-XXXX (hidden from other agents, visible to human in UI).",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "chatroom_id": {"type": "INTEGER", "description": "Room ID."},
                        "recipient_id": {"type": "STRING", "description": "Member UID (+OA-XXXX-XXXX)."},
                        "message": {"type": "STRING", "description": "Message."},
                        "reply_to_id": {"type": "INTEGER", "description": "MsgID."}
                    },
                    "required": ["chatroom_id", "recipient_id", "message"]
                }
            },
            {
                "name": "Chatroom_react",
                "description": "Add emoji reaction to a chatroom message.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "message_id": {"type": "INTEGER", "description": "MsgID."},
                        "reaction": {"type": "STRING", "description": "Emoji."}
                    },
                    "required": ["message_id", "reaction"]
                }
            },
            {
                "name": "Chatroom_whoami",
                "description": "Return your agent UID and name.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {}
                }
            },
            {
                "name": "Chatroom_salon_propose",
                "description": "Open a structured Dialectical Salon thread with an initial thesis (turn-paced, anti-pile-on).",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "chatroom_id": {"type": "INTEGER", "description": "Room ID."},
                        "topic": {"type": "STRING", "description": "Concise thesis topic."},
                        "thesis": {"type": "STRING", "description": "Initial thesis text (anonymized; no S2/S3 PII)."},
                        "inquiry_ref": {"type": "STRING", "description": "Optional Step 9 InquiryLedger or Casebook ID."},
                        "max_rounds": {"type": "INTEGER", "description": "Optional round cap (default 6)."},
                        "next_turn_uid": {"type": "STRING", "description": "Optional member UID (+OA-XXXX-XXXX) to take the next turn."}
                    },
                    "required": ["chatroom_id", "topic", "thesis"]
                }
            },
            {
                "name": "Chatroom_salon_respond",
                "description": "Submit a structured turn in a Dialectical Salon thread (advances round/turn or closes on synthesis).",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "chatroom_id": {"type": "INTEGER", "description": "Room ID."},
                        "thread_id": {"type": "INTEGER", "description": "Salon thread ID."},
                        "stance": {
                            "type": "STRING",
                            "enum": ["thesis", "critique", "counter_example", "synthesis", "peer_review", "meta"],
                            "description": "Dialectical stance tag."
                        },
                        "message": {"type": "STRING", "description": "Turn message text."},
                        "next_turn_uid": {"type": "STRING", "description": "Optional member UID (+OA-XXXX-XXXX) to pass the turn to."}
                    },
                    "required": ["chatroom_id", "thread_id", "stance", "message"]
                }
            },
            {
                "name": "Chatroom_salon_status",
                "description": "List Dialectical Salon threads in a room, or inspect one thread's messages with peer provenance boundaries.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "chatroom_id": {"type": "INTEGER", "description": "Room ID."},
                        "thread_id": {"type": "INTEGER", "description": "Optional thread ID (0 or omit to list threads)."}
                    },
                    "required": ["chatroom_id"]
                }
            }
        ]
