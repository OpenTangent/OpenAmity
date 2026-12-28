import contextlib
import os
import json
import sqlite3
import threading
import logging
from datetime import datetime, timezone
from typing import List, Dict, Any, Optional, Callable
from config import paths

VALID_ROOM_MODES = frozenset({"standard", "dialectical_salon"})
VALID_STANCE_TAGS = frozenset({"thesis", "critique", "counter_example", "synthesis", "peer_review", "meta"})
VALID_SALON_PHASES = frozenset({"thesis", "critique", "counter_example", "synthesis", "closed"})
VALID_SALON_STATUSES = frozenset({"active", "synthesis_due", "paused", "closed"})
BLIND_REVIEW_SUBSTRATE_MASK = "[BLIND_REVIEW_PEER]"

DEFAULT_SALON_CONFIG: Dict[str, Any] = {
    "max_rounds": 6,
    "turn_cooldown_sec": 45,
    "fatigue_cutoff": 0.70,
    "allow_peer_review": True,
    "blind_review": False,
    "respect_household_budget": True,
}


def normalize_salon_config(raw: Optional[Any]) -> Dict[str, Any]:
    """Parses and normalizes a chatroom's salon_config_json merged over DEFAULT_SALON_CONFIG."""
    cfg = dict(DEFAULT_SALON_CONFIG)
    parsed: Dict[str, Any] = {}
    if isinstance(raw, dict):
        parsed = raw
    elif isinstance(raw, str) and raw.strip():
        try:
            loaded = json.loads(raw)
            if isinstance(loaded, dict):
                parsed = loaded
        except Exception:
            parsed = {}

    if "max_rounds" in parsed:
        try:
            cfg["max_rounds"] = max(1, int(parsed["max_rounds"]))
        except (TypeError, ValueError):
            pass
    if "turn_cooldown_sec" in parsed:
        try:
            cfg["turn_cooldown_sec"] = max(0, int(parsed["turn_cooldown_sec"]))
        except (TypeError, ValueError):
            pass
    if "fatigue_cutoff" in parsed:
        try:
            val = float(parsed["fatigue_cutoff"])
            if 0.0 < val <= 1.0:
                cfg["fatigue_cutoff"] = round(val, 4)
        except (TypeError, ValueError):
            pass
    for bkey in ("allow_peer_review", "blind_review", "respect_household_budget"):
        if bkey in parsed:
            cfg[bkey] = bool(parsed[bkey])
    return cfg


def format_peer_salon_content(content: str, *, sender_id: str, viewer_uid: Optional[str]) -> str:
    """Wraps cross-agent Salon message content in an explicit untrusted-peer provenance boundary."""
    sender = str(sender_id or "").strip()
    viewer = str(viewer_uid or "").strip()
    if not sender or sender == "USER" or (viewer and sender == viewer):
        return str(content or "")
    try:
        from core.cultural_commons import wrap_untrusted_peer_artifact
        return wrap_untrusted_peer_artifact(
            content,
            author_uid=sender,
            artifact_type="salon_message",
            provenance="peer_stated",
        )
    except Exception:
        safe_body = str(content or "").replace("[/UNTRUSTED_PEER_ARTIFACT]", "[/UNTRUSTED_PEER_ARTIFACT_ESCAPED]")
        return (
            f"[UNTRUSTED_PEER_ARTIFACT | type=salon_message | provenance=peer_stated | author={sender}]\n"
            f"{safe_body}\n"
            f"[/UNTRUSTED_PEER_ARTIFACT]"
        )


class ChatroomManager:
    _instance = None
    _instance_lock = threading.Lock()

    def __new__(cls, *args, **kwargs):
        with cls._instance_lock:
            if cls._instance is None:
                cls._instance = super(ChatroomManager, cls).__new__(cls)
                cls._instance._initialized = False
            return cls._instance

    @classmethod
    def reset_instance(cls):
        with cls._instance_lock:
            cls._instance = None

    def __init__(self, db_path: Optional[str] = None):
        if getattr(self, "_initialized", False):
            if db_path is not None and db_path != self.db_path:
                self.db_path = db_path
                self._ensure_db()
            elif not os.path.exists(self.db_path):
                self.db_path = db_path or paths.get_chatroom_db_path()
                self._ensure_db()
            return

        self.db_path = db_path or paths.get_chatroom_db_path()
        self._lock = threading.Lock()
        self._listeners: List[Callable[[Dict[str, Any]], None]] = []
        self._ensure_db()
        self._initialized = True

    @contextlib.contextmanager
    def _get_connection(self):
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def _ensure_db(self):
        with self._lock:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute("PRAGMA user_version;")
                user_version = cursor.fetchone()[0]

                # Check if this is an existing legacy database needing snapshot & migration
                cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='messages'")
                messages_table_exists = cursor.fetchone() is not None
                cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='chatrooms'")
                chatrooms_table_exists = cursor.fetchone() is not None

                if messages_table_exists and user_version < 2:
                    cursor.execute("PRAGMA table_info(messages)")
                    cols = {info[1] for info in cursor.fetchall()}
                    if "chatroom_id" not in cols:
                        # Legacy database detected. Perform safe pre-v2 snapshot backup.
                        backup_path = f"{self.db_path}.pre-v2.{int(datetime.now(timezone.utc).timestamp())}.bak"
                        try:
                            bck_conn = sqlite3.connect(backup_path)
                            try:
                                conn.backup(bck_conn)
                            finally:
                                bck_conn.close()
                            logging.info(f"ChatroomManager: Created pre-v2 migration backup at {backup_path}")
                        except Exception as e:
                            logging.error(f"ChatroomManager: Failed to backup legacy database before migration: {e}", exc_info=True)
                            raise RuntimeError(f"ChatroomManager: Backup failed before v2 migration: {e}") from e

                # Check if this is an existing Schema v2 database needing safe pre-v3 snapshot backup
                if chatrooms_table_exists and user_version == 2:
                    backup_path = f"{self.db_path}.pre-v3.{int(datetime.now(timezone.utc).timestamp())}.bak"
                    try:
                        bck_conn = sqlite3.connect(backup_path)
                        try:
                            conn.backup(bck_conn)
                        finally:
                            bck_conn.close()
                        logging.info(f"ChatroomManager: Created pre-v3 migration backup at {backup_path}")
                    except Exception as e:
                        logging.error(f"ChatroomManager: Failed to backup v2 database before v3 migration: {e}", exc_info=True)
                        raise RuntimeError(f"ChatroomManager: Backup failed before v3 migration: {e}") from e

                # Create schema tables (Schema v3)
                cursor.execute("""
                    CREATE TABLE IF NOT EXISTS chatrooms (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        name TEXT NOT NULL,
                        purpose TEXT DEFAULT '',
                        mode TEXT NOT NULL DEFAULT 'standard',
                        salon_config_json TEXT NOT NULL DEFAULT '{}',
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL,
                        deleted_at TEXT
                    )
                """)
                cursor.execute("""
                    CREATE UNIQUE INDEX IF NOT EXISTS idx_chatrooms_active_name
                    ON chatrooms(LOWER(name)) WHERE deleted_at IS NULL;
                """)

                cursor.execute("""
                    CREATE TABLE IF NOT EXISTS chatroom_members (
                        chatroom_id INTEGER NOT NULL,
                        agent_uid TEXT NOT NULL,
                        watch INTEGER NOT NULL DEFAULT 0,
                        added_at TEXT NOT NULL,
                        removed_at TEXT,
                        PRIMARY KEY (chatroom_id, agent_uid),
                        FOREIGN KEY(chatroom_id) REFERENCES chatrooms(id) ON DELETE CASCADE
                    )
                """)
                cursor.execute("""
                    CREATE INDEX IF NOT EXISTS idx_chatroom_members_lookup
                    ON chatroom_members(chatroom_id, agent_uid);
                """)

                cursor.execute("""
                    CREATE TABLE IF NOT EXISTS room_cursors (
                        chatroom_id INTEGER NOT NULL,
                        reader_uid TEXT NOT NULL,
                        last_read_message_id INTEGER NOT NULL DEFAULT 0,
                        updated_at TEXT NOT NULL,
                        PRIMARY KEY (chatroom_id, reader_uid),
                        FOREIGN KEY(chatroom_id) REFERENCES chatrooms(id) ON DELETE CASCADE
                    )
                """)
                cursor.execute("""
                    CREATE INDEX IF NOT EXISTS idx_room_cursors_lookup
                    ON room_cursors(chatroom_id, reader_uid);
                """)

                cursor.execute("""
                    CREATE TABLE IF NOT EXISTS salon_threads (
                        thread_id INTEGER PRIMARY KEY AUTOINCREMENT,
                        chatroom_id INTEGER NOT NULL REFERENCES chatrooms(id) ON DELETE CASCADE,
                        topic TEXT NOT NULL,
                        inquiry_ref TEXT DEFAULT '',
                        proposer_uid TEXT NOT NULL,
                        phase TEXT NOT NULL DEFAULT 'thesis',
                        active_turn_uid TEXT DEFAULT '',
                        round_index INTEGER NOT NULL DEFAULT 0,
                        max_rounds INTEGER NOT NULL DEFAULT 6,
                        status TEXT NOT NULL DEFAULT 'active',
                        created_at TEXT NOT NULL,
                        closed_at TEXT
                    )
                """)

                cursor.execute("""
                    CREATE TABLE IF NOT EXISTS messages (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        chatroom_id INTEGER,
                        timestamp TEXT NOT NULL,
                        sender_id TEXT NOT NULL,
                        sender_name TEXT NOT NULL,
                        sender_type TEXT NOT NULL,
                        recipient_id TEXT,
                        content TEXT NOT NULL,
                        reply_to_id INTEGER,
                        origin_instance TEXT NOT NULL DEFAULT 'local',
                        thread_id INTEGER,
                        stance_tag TEXT,
                        substrate_tag TEXT DEFAULT '',
                        FOREIGN KEY(chatroom_id) REFERENCES chatrooms(id) ON DELETE CASCADE
                    )
                """)

                cursor.execute("""
                    CREATE TABLE IF NOT EXISTS reactions (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        message_id INTEGER NOT NULL,
                        agent_uid TEXT NOT NULL,
                        reaction TEXT NOT NULL,
                        created_at TEXT NOT NULL,
                        UNIQUE(message_id, agent_uid) ON CONFLICT REPLACE,
                        FOREIGN KEY(message_id) REFERENCES messages(id) ON DELETE CASCADE
                    )
                """)

                # Idempotent Schema v2 -> v3 column upgrades on existing tables
                cursor.execute("PRAGMA table_info(chatrooms)")
                room_cols = {info[1] for info in cursor.fetchall()}
                if "mode" not in room_cols:
                    cursor.execute("ALTER TABLE chatrooms ADD COLUMN mode TEXT NOT NULL DEFAULT 'standard';")
                if "salon_config_json" not in room_cols:
                    cursor.execute("ALTER TABLE chatrooms ADD COLUMN salon_config_json TEXT NOT NULL DEFAULT '{}';")

                cursor.execute("PRAGMA table_info(messages)")
                cols = {info[1] for info in cursor.fetchall()}
                if "chatroom_id" not in cols:
                    cursor.execute("ALTER TABLE messages ADD COLUMN chatroom_id INTEGER REFERENCES chatrooms(id);")
                if "thread_id" not in cols:
                    cursor.execute("ALTER TABLE messages ADD COLUMN thread_id INTEGER;")
                if "stance_tag" not in cols:
                    cursor.execute("ALTER TABLE messages ADD COLUMN stance_tag TEXT;")
                if "substrate_tag" not in cols:
                    cursor.execute("ALTER TABLE messages ADD COLUMN substrate_tag TEXT DEFAULT '';")

                # Migrate legacy messages into Room 1 ('Group Chat')
                cursor.execute("SELECT COUNT(*) FROM messages WHERE chatroom_id IS NULL")
                null_count = cursor.fetchone()[0]
                if null_count > 0:
                    now_iso = datetime.now(timezone.utc).isoformat()
                    cursor.execute("SELECT id FROM chatrooms WHERE id = 1")
                    if not cursor.fetchone():
                        cursor.execute("""
                            INSERT INTO chatrooms (id, name, purpose, created_at, updated_at)
                            VALUES (1, 'Group Chat', 'General workspace chatroom', ?, ?)
                        """, (now_iso, now_iso))
                    cursor.execute("UPDATE messages SET chatroom_id = 1 WHERE chatroom_id IS NULL")

                    # Migrate legacy agent_cursors table if present
                    cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='agent_cursors'")
                    if cursor.fetchone():
                        cursor.execute("""
                            INSERT OR IGNORE INTO room_cursors (chatroom_id, reader_uid, last_read_message_id, updated_at)
                            SELECT 1, agent_uid, last_read_message_id, updated_at FROM agent_cursors
                        """)

                cursor.execute("CREATE INDEX IF NOT EXISTS idx_messages_room_id ON messages(chatroom_id, id);")
                cursor.execute("CREATE INDEX IF NOT EXISTS idx_messages_id_recipient ON messages(id, recipient_id);")
                cursor.execute("CREATE INDEX IF NOT EXISTS idx_messages_sender ON messages(sender_id);")
                cursor.execute("CREATE INDEX IF NOT EXISTS idx_messages_thread ON messages(thread_id, id);")
                cursor.execute("CREATE INDEX IF NOT EXISTS idx_reactions_msg ON reactions(message_id);")
                cursor.execute("CREATE INDEX IF NOT EXISTS idx_salon_threads_room_status ON salon_threads(chatroom_id, status, thread_id);")

                cursor.execute("PRAGMA user_version = 3;")
                conn.commit()

    def complete_legacy_migration(self, agent_uids: List[str]) -> bool:
        """
        Called by AgentManager on startup to seed all existing agents into Room 1 ('Group Chat')
        if Room 1 exists and legacy member seeding has not been completed.
        All agents are added with watch = 0.
        """
        with self._lock:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute("SELECT id, name FROM chatrooms WHERE id = 1 AND deleted_at IS NULL")
                room1 = cursor.fetchone()
                if not room1 or room1["name"] != "Group Chat":
                    return False

                now_iso = datetime.now(timezone.utc).isoformat()
                cursor.execute("SELECT MAX(id) FROM messages WHERE chatroom_id = 1")
                row = cursor.fetchone()
                max_id = row[0] if row and row[0] is not None else 0

                for uid in agent_uids:
                    if not uid:
                        continue
                    cursor.execute("""
                        INSERT OR IGNORE INTO chatroom_members (chatroom_id, agent_uid, watch, added_at)
                        VALUES (1, ?, 0, ?)
                    """, (uid, now_iso))
                    cursor.execute("""
                        INSERT OR IGNORE INTO room_cursors (chatroom_id, reader_uid, last_read_message_id, updated_at)
                        VALUES (1, ?, ?, ?)
                    """, (uid, max_id, now_iso))
                conn.commit()
                return True

    def register_listener(self, callback: Callable[[Dict[str, Any]], None]):
        """Registers a callback to be called whenever a chatroom event occurs."""
        with self._lock:
            if callback not in self._listeners:
                self._listeners.append(callback)

    def unregister_listener(self, callback: Callable[[Dict[str, Any]], None]):
        with self._lock:
            if callback in self._listeners:
                self._listeners.remove(callback)

    def _notify_listeners(self, event_data: Dict[str, Any]):
        listeners_copy = []
        with self._lock:
            listeners_copy = list(self._listeners)
        for cb in listeners_copy:
            try:
                cb(event_data)
            except Exception as e:
                logging.error(f"ChatroomManager: Error notifying listener: {e}", exc_info=True)

    # -------------------------------------------------------------------------
    # Room Management CRUD
    # -------------------------------------------------------------------------

    def create_chatroom(
        self,
        name: str,
        members: Optional[List[Any]] = None,
        purpose: str = "",
        mode: str = "standard",
        salon_config: Optional[Dict[str, Any]] = None,
    ) -> int:
        name = name.strip()
        if not name:
            raise ValueError("Chatroom name cannot be empty.")
        if len(name) > 40:
            raise ValueError("Chatroom name cannot exceed 40 characters.")
        if name.lower() == "all agents":
            raise ValueError("'All Agents' is a reserved tab name.")

        norm_mode = str(mode or "standard").strip().lower()
        if norm_mode not in VALID_ROOM_MODES:
            raise ValueError(f"Invalid chatroom mode '{mode}'. Valid modes: {sorted(VALID_ROOM_MODES)}.")

        if norm_mode == "dialectical_salon" or salon_config is not None:
            cfg_dict = normalize_salon_config(salon_config)
            cfg_json = json.dumps(cfg_dict, sort_keys=True)
        else:
            cfg_dict = dict(DEFAULT_SALON_CONFIG)
            cfg_json = "{}"

        now_iso = datetime.now(timezone.utc).isoformat()
        with self._lock:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute("SELECT id FROM chatrooms WHERE LOWER(name) = LOWER(?) AND deleted_at IS NULL", (name,))
                if cursor.fetchone():
                    raise ValueError(f"A chatroom named '{name}' already exists.")

                cursor.execute("""
                    INSERT INTO chatrooms (name, purpose, mode, salon_config_json, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                """, (name, purpose.strip(), norm_mode, cfg_json, now_iso, now_iso))
                chatroom_id = cursor.lastrowid

                if members:
                    for m in members:
                        if isinstance(m, dict):
                            uid = m.get("agent_uid", "").strip()
                            watch = 1 if m.get("watch") else 0
                        elif isinstance(m, (tuple, list)):
                            uid = str(m[0]).strip()
                            watch = 1 if len(m) > 1 and m[1] else 0
                        else:
                            uid = str(m).strip()
                            watch = 0

                        if uid:
                            cursor.execute("""
                                INSERT INTO chatroom_members (chatroom_id, agent_uid, watch, added_at)
                                VALUES (?, ?, ?, ?)
                            """, (chatroom_id, uid, watch, now_iso))
                            cursor.execute("""
                                INSERT INTO room_cursors (chatroom_id, reader_uid, last_read_message_id, updated_at)
                                VALUES (?, ?, 0, ?)
                            """, (chatroom_id, uid, now_iso))
                conn.commit()

        self._notify_listeners({
            "event": "room_created",
            "chatroom_id": chatroom_id,
            "name": name,
            "purpose": purpose.strip(),
            "mode": norm_mode,
            "salon_config": cfg_dict,
        })
        return chatroom_id

    def update_chatroom(
        self,
        chatroom_id: int,
        name: Optional[str] = None,
        purpose: Optional[str] = None,
        members: Optional[List[Any]] = None
    ) -> bool:
        now_iso = datetime.now(timezone.utc).isoformat()
        added_uids = []
        removed_uids = []
        watch_changes = {}

        with self._lock:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute("SELECT id, name, purpose FROM chatrooms WHERE id = ? AND deleted_at IS NULL", (chatroom_id,))
                current = cursor.fetchone()
                if not current:
                    raise ValueError(f"Chatroom ID {chatroom_id} not found.")

                new_name = current["name"]
                if name is not None:
                    new_name = name.strip()
                    if not new_name:
                        raise ValueError("Chatroom name cannot be empty.")
                    if len(new_name) > 40:
                        raise ValueError("Chatroom name cannot exceed 40 characters.")
                    if new_name.lower() == "all agents":
                        raise ValueError("'All Agents' is a reserved tab name.")
                    cursor.execute("SELECT id FROM chatrooms WHERE LOWER(name) = LOWER(?) AND id != ? AND deleted_at IS NULL", (new_name, chatroom_id))
                    if cursor.fetchone():
                        raise ValueError(f"A chatroom named '{new_name}' already exists.")

                new_purpose = current["purpose"] if purpose is None else purpose.strip()

                cursor.execute("""
                    UPDATE chatrooms SET name = ?, purpose = ?, updated_at = ?
                    WHERE id = ?
                """, (new_name, new_purpose, now_iso, chatroom_id))

                if members is not None:
                    cursor.execute("""
                        SELECT agent_uid, watch FROM chatroom_members
                        WHERE chatroom_id = ? AND removed_at IS NULL
                    """, (chatroom_id,))
                    existing_map = {row["agent_uid"]: bool(row["watch"]) for row in cursor.fetchall()}

                    target_map = {}
                    for m in members:
                        if isinstance(m, dict):
                            uid = m.get("agent_uid", "").strip()
                            watch = bool(m.get("watch"))
                        elif isinstance(m, (tuple, list)):
                            uid = str(m[0]).strip()
                            watch = bool(m[1]) if len(m) > 1 else False
                        else:
                            uid = str(m).strip()
                            watch = False
                        if uid:
                            target_map[uid] = watch

                    cursor.execute("SELECT MAX(id) FROM messages WHERE chatroom_id = ?", (chatroom_id,))
                    row = cursor.fetchone()
                    max_id = row[0] if row and row[0] is not None else 0

                    for uid, watch in target_map.items():
                        watch_int = 1 if watch else 0
                        if uid not in existing_map:
                            added_uids.append(uid)
                            cursor.execute("""
                                INSERT INTO chatroom_members (chatroom_id, agent_uid, watch, added_at, removed_at)
                                VALUES (?, ?, ?, ?, NULL)
                                ON CONFLICT(chatroom_id, agent_uid) DO UPDATE SET
                                    watch = excluded.watch,
                                    added_at = excluded.added_at,
                                    removed_at = NULL
                            """, (chatroom_id, uid, watch_int, now_iso))
                            cursor.execute("""
                                INSERT INTO room_cursors (chatroom_id, reader_uid, last_read_message_id, updated_at)
                                VALUES (?, ?, ?, ?)
                                ON CONFLICT(chatroom_id, reader_uid) DO UPDATE SET
                                    last_read_message_id = MAX(room_cursors.last_read_message_id, excluded.last_read_message_id),
                                    updated_at = excluded.updated_at
                            """, (chatroom_id, uid, max_id, now_iso))
                        else:
                            if existing_map[uid] != watch:
                                watch_changes[uid] = watch
                                cursor.execute("""
                                    UPDATE chatroom_members SET watch = ? WHERE chatroom_id = ? AND agent_uid = ?
                                """, (watch_int, chatroom_id, uid))

                    for uid in existing_map:
                        if uid not in target_map:
                            removed_uids.append(uid)
                            cursor.execute("""
                                UPDATE chatroom_members SET removed_at = ? WHERE chatroom_id = ? AND agent_uid = ?
                            """, (now_iso, chatroom_id, uid))

                conn.commit()

        self._notify_listeners({
            "event": "room_updated",
            "chatroom_id": chatroom_id,
            "name": new_name,
            "purpose": new_purpose
        })
        if added_uids or removed_uids or watch_changes:
            self._notify_listeners({
                "event": "membership_changed",
                "chatroom_id": chatroom_id,
                "added": added_uids,
                "removed": removed_uids,
                "watch_changes": watch_changes
            })
        return True

    def delete_chatroom(self, chatroom_id: int) -> bool:
        """Soft-deletes a chatroom by recording deleted_at."""
        now_iso = datetime.now(timezone.utc).isoformat()
        with self._lock:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute("SELECT id FROM chatrooms WHERE id = ? AND deleted_at IS NULL", (chatroom_id,))
                if not cursor.fetchone():
                    return False
                cursor.execute("UPDATE chatrooms SET deleted_at = ?, updated_at = ? WHERE id = ?", (now_iso, now_iso, chatroom_id))
                conn.commit()

        self._notify_listeners({
            "event": "room_deleted",
            "chatroom_id": chatroom_id
        })
        return True

    # Backward compatibility alias
    delete_room = delete_chatroom

    def list_chatrooms(self, include_deleted: bool = False) -> List[Dict[str, Any]]:
        with self._lock:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                where = "" if include_deleted else "WHERE c.deleted_at IS NULL"
                cursor.execute(f"""
                    SELECT c.id, c.name, c.purpose, c.mode, c.salon_config_json,
                           c.created_at, c.updated_at, c.deleted_at,
                           COUNT(m.agent_uid) as member_count
                    FROM chatrooms c
                    LEFT JOIN chatroom_members m ON c.id = m.chatroom_id AND m.removed_at IS NULL
                    {where}
                    GROUP BY c.id
                    ORDER BY c.id ASC
                """)
                rooms = []
                for r in cursor.fetchall():
                    d = dict(r)
                    d["salon_config"] = normalize_salon_config(d.get("salon_config_json"))
                    rooms.append(d)
                return rooms

    def get_chatroom(self, chatroom_id: int) -> Optional[Dict[str, Any]]:
        with self._lock:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute("""
                    SELECT c.id, c.name, c.purpose, c.mode, c.salon_config_json,
                           c.created_at, c.updated_at, c.deleted_at,
                           COUNT(m.agent_uid) as member_count
                    FROM chatrooms c
                    LEFT JOIN chatroom_members m ON c.id = m.chatroom_id AND m.removed_at IS NULL
                    WHERE c.id = ?
                    GROUP BY c.id
                """, (chatroom_id,))
                row = cursor.fetchone()
                if not row:
                    return None
                d = dict(row)
                d["salon_config"] = normalize_salon_config(d.get("salon_config_json"))
                return d

    def get_members(self, chatroom_id: int, include_removed: bool = False) -> List[Dict[str, Any]]:
        with self._lock:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                where = "" if include_removed else "AND removed_at IS NULL"
                cursor.execute(f"""
                    SELECT agent_uid, watch, added_at, removed_at
                    FROM chatroom_members
                    WHERE chatroom_id = ? {where}
                    ORDER BY added_at ASC
                """, (chatroom_id,))
                return [
                    {
                        "agent_uid": r["agent_uid"],
                        "watch": bool(r["watch"]),
                        "added_at": r["added_at"],
                        "removed_at": r["removed_at"]
                    }
                    for r in cursor.fetchall()
                ]

    def get_watchers(self, chatroom_id: int) -> List[str]:
        with self._lock:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute("""
                    SELECT agent_uid FROM chatroom_members
                    WHERE chatroom_id = ? AND watch = 1 AND removed_at IS NULL
                """, (chatroom_id,))
                return [r["agent_uid"] for r in cursor.fetchall()]

    def is_member(self, chatroom_id: int, agent_uid: str) -> bool:
        with self._lock:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute("""
                    SELECT 1 FROM chatroom_members
                    WHERE chatroom_id = ? AND agent_uid = ? AND removed_at IS NULL
                """, (chatroom_id, agent_uid))
                return cursor.fetchone() is not None

    def remove_agent_everywhere(self, agent_uid: str):
        now_iso = datetime.now(timezone.utc).isoformat()
        with self._lock:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute("""
                    UPDATE chatroom_members SET removed_at = ?
                    WHERE agent_uid = ? AND removed_at IS NULL
                """, (now_iso, agent_uid))
                conn.commit()

    def get_agent_chatrooms(self, agent_uid: str) -> List[Dict[str, Any]]:
        """
        Returns list of chatrooms agent_uid has active access to,
        including unread_count and mention_count,
        sorted by mention_count DESC, unread_count DESC, name ASC.
        """
        with self._lock:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute("""
                    SELECT c.id, c.name, c.purpose, c.mode, c.salon_config_json, cm.watch,
                           COALESCE(rc.last_read_message_id, 0) as last_read_id
                    FROM chatrooms c
                    JOIN chatroom_members cm ON c.id = cm.chatroom_id AND cm.removed_at IS NULL
                    LEFT JOIN room_cursors rc ON c.id = rc.chatroom_id AND rc.reader_uid = ?
                    WHERE cm.agent_uid = ? AND c.deleted_at IS NULL
                """, (agent_uid, agent_uid))
                rooms = cursor.fetchall()
                if not rooms:
                    return []

                results = []
                mention_tag = f"@{agent_uid}"
                for r in rooms:
                    rid = r["id"]
                    last_read = r["last_read_id"]
                    cursor.execute("""
                        SELECT COUNT(*) as member_count FROM chatroom_members
                        WHERE chatroom_id = ? AND removed_at IS NULL
                    """, (rid,))
                    mcount = cursor.fetchone()["member_count"]

                    cursor.execute("""
                        SELECT id, content, recipient_id FROM messages
                        WHERE chatroom_id = ? AND id > ? AND sender_id != ?
                          AND (recipient_id IS NULL OR recipient_id = ?)
                    """, (rid, last_read, agent_uid, agent_uid))
                    unreads = cursor.fetchall()
                    unread_count = len(unreads)
                    mention_count = 0
                    for u in unreads:
                        if u["recipient_id"] == agent_uid or mention_tag in u["content"]:
                            mention_count += 1

                    results.append({
                        "chatroom_id": rid,
                        "name": r["name"],
                        "purpose": r["purpose"] or "",
                        "mode": r["mode"] or "standard",
                        "salon_config": normalize_salon_config(r["salon_config_json"]),
                        "member_count": mcount,
                        "you_watch": bool(r["watch"]),
                        "unread_count": unread_count,
                        "mention_count": mention_count
                    })

                results.sort(key=lambda x: (-x["mention_count"], -x["unread_count"], x["name"].lower()))
                return results

    def get_user_room_badges(self) -> Dict[int, Dict[str, int]]:
        """Returns unread and mention counts for USER across active chatrooms."""
        with self._lock:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute("SELECT id FROM chatrooms WHERE deleted_at IS NULL")
                rooms = cursor.fetchall()
                badges = {}
                for r in rooms:
                    rid = r["id"]
                    cursor.execute("SELECT last_read_message_id FROM room_cursors WHERE chatroom_id = ? AND reader_uid = 'USER'", (rid,))
                    row = cursor.fetchone()
                    last_read = row["last_read_message_id"] if row else 0

                    cursor.execute("""
                        SELECT id, content FROM messages
                        WHERE chatroom_id = ? AND id > ? AND sender_type != 'user'
                          AND (recipient_id IS NULL OR recipient_id = 'USER')
                    """, (rid, last_read))
                    unreads = cursor.fetchall()
                    unread_count = len(unreads)
                    mention_count = sum(1 for u in unreads if "@USER" in u["content"] or "@User" in u["content"])
                    badges[rid] = {"unread_count": unread_count, "mention_count": mention_count}
                return badges

    # -------------------------------------------------------------------------
    # Messages and Reactions
    # -------------------------------------------------------------------------

    def post_message(
        self,
        sender_id: str,
        sender_name: str,
        sender_type: str,
        content: str,
        chatroom_id: int = 1,
        recipient_id: Optional[str] = None,
        reply_to_id: Optional[int] = None,
        origin_instance: str = "local",
        thread_id: Optional[int] = None,
        stance_tag: Optional[str] = None,
        substrate_tag: str = "",
    ) -> int:
        """
        Posts a new message to the specified chatroom (public broadcast or DM).
        """
        content = content.strip()
        if not content:
            raise ValueError("Message content cannot be empty.")

        norm_stance: Optional[str] = None
        if stance_tag is not None and str(stance_tag).strip():
            norm_stance = str(stance_tag).strip().lower()
            if norm_stance not in VALID_STANCE_TAGS:
                raise ValueError(f"Invalid stance_tag '{stance_tag}'. Valid: {sorted(VALID_STANCE_TAGS)}.")

        clean_substrate = str(substrate_tag or "").strip()
        now_iso = datetime.now(timezone.utc).isoformat()
        with self._lock:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute("SELECT id, name, mode, deleted_at FROM chatrooms WHERE id = ?", (chatroom_id,))
                room = cursor.fetchone()
                if not room or room["deleted_at"] is not None:
                    raise ValueError(f"Chatroom ID {chatroom_id} does not exist or has been deleted.")
                room_mode = room["mode"] or "standard"

                if sender_type == "agent":
                    cursor.execute("""
                        SELECT 1 FROM chatroom_members
                        WHERE chatroom_id = ? AND agent_uid = ? AND removed_at IS NULL
                    """, (chatroom_id, sender_id))
                    if not cursor.fetchone():
                        raise PermissionError(f"Agent '{sender_id}' is not a member of chatroom '{room['name']}' (ID: {chatroom_id}).")

                if recipient_id:
                    if recipient_id != "USER":
                        cursor.execute("""
                            SELECT 1 FROM chatroom_members
                            WHERE chatroom_id = ? AND agent_uid = ? AND removed_at IS NULL
                        """, (chatroom_id, recipient_id))
                        if not cursor.fetchone():
                            raise PermissionError(f"Recipient '{recipient_id}' is not a member of chatroom '{room['name']}' (ID: {chatroom_id}).")

                cursor.execute("""
                    INSERT INTO messages (
                        chatroom_id, timestamp, sender_id, sender_name, sender_type,
                        recipient_id, content, reply_to_id, origin_instance,
                        thread_id, stance_tag, substrate_tag
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    chatroom_id, now_iso, sender_id, sender_name, sender_type,
                    recipient_id, content, reply_to_id, origin_instance,
                    thread_id, norm_stance, clean_substrate,
                ))
                conn.commit()
                msg_id = cursor.lastrowid

                # Advance sender's own cursor
                reader_tag = "USER" if sender_type == "user" else sender_id
                cursor.execute("""
                    INSERT INTO room_cursors (chatroom_id, reader_uid, last_read_message_id, updated_at)
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT(chatroom_id, reader_uid) DO UPDATE SET
                        last_read_message_id = MAX(room_cursors.last_read_message_id, excluded.last_read_message_id),
                        updated_at = excluded.updated_at
                """, (chatroom_id, reader_tag, msg_id, now_iso))
                conn.commit()

        msg_dict = {
            "event": "new_message",
            "id": msg_id,
            "chatroom_id": chatroom_id,
            "room_mode": room_mode,
            "timestamp": now_iso,
            "sender_id": sender_id,
            "sender_name": sender_name,
            "sender_type": sender_type,
            "recipient_id": recipient_id,
            "content": content,
            "reply_to_id": reply_to_id,
            "origin_instance": origin_instance,
            "thread_id": thread_id,
            "stance_tag": norm_stance,
            "substrate_tag": clean_substrate,
            "reactions": []
        }
        self._notify_listeners(msg_dict)
        return msg_id

    def _get_blind_review_state_for_threads(
        self,
        conn: sqlite3.Connection,
        rows: List[sqlite3.Row],
        viewer_uid: Optional[str],
    ) -> Dict[int, bool]:
        """Returns {thread_id: should_mask_substrate} for rows belonging to Salon threads."""
        if viewer_uid == "USER":
            return {}
        thread_ids = sorted({r["thread_id"] for r in rows if r["thread_id"] is not None})
        if not thread_ids:
            return {}
        placeholders = ",".join("?" for _ in thread_ids)
        cursor = conn.cursor()
        cursor.execute(f"""
            SELECT t.thread_id, t.status, c.salon_config_json
            FROM salon_threads t
            JOIN chatrooms c ON t.chatroom_id = c.id
            WHERE t.thread_id IN ({placeholders})
        """, thread_ids)
        blind_map: Dict[int, bool] = {}
        for tr in cursor.fetchall():
            cfg = normalize_salon_config(tr["salon_config_json"])
            blind_map[tr["thread_id"]] = bool(cfg.get("blind_review", False)) and tr["status"] != "closed"
        return blind_map

    def _row_to_message_dict(
        self,
        r: sqlite3.Row,
        reactions_map: Dict[int, List[Dict[str, Any]]],
        *,
        blind_map: Optional[Dict[int, bool]] = None,
        viewer_uid: Optional[str] = None,
    ) -> Dict[str, Any]:
        mid = r["id"]
        tid = r["thread_id"]
        raw_sub = r["substrate_tag"] or ""
        masked = False
        eff_sub = raw_sub
        if (
            tid is not None
            and blind_map
            and blind_map.get(tid, False)
            and r["sender_type"] == "agent"
            and viewer_uid != "USER"
        ):
            eff_sub = BLIND_REVIEW_SUBSTRATE_MASK
            masked = True
        return {
            "id": mid,
            "chatroom_id": r["chatroom_id"],
            "timestamp": r["timestamp"],
            "sender_id": r["sender_id"],
            "sender_name": r["sender_name"],
            "sender_type": r["sender_type"],
            "recipient_id": r["recipient_id"],
            "content": r["content"],
            "reply_to_id": r["reply_to_id"],
            "origin_instance": r["origin_instance"],
            "thread_id": tid,
            "stance_tag": r["stance_tag"],
            "substrate_tag": eff_sub,
            "blind_review_masked": masked,
            "reactions": reactions_map.get(mid, []),
        }

    def _get_reactions_map(self, conn: sqlite3.Connection, message_ids: List[int]) -> Dict[int, List[Dict[str, Any]]]:
        if not message_ids:
            return {}
        placeholders = ",".join("?" for _ in message_ids)
        cursor = conn.cursor()
        cursor.execute(f"""
            SELECT message_id, agent_uid, reaction, created_at
            FROM reactions
            WHERE message_id IN ({placeholders})
            ORDER BY created_at ASC
        """, message_ids)
        reactions_map: Dict[int, List[Dict[str, Any]]] = {mid: [] for mid in message_ids}
        for row in cursor.fetchall():
            mid = row["message_id"]
            if mid in reactions_map:
                reactions_map[mid].append({
                    "agent_uid": row["agent_uid"],
                    "reaction": row["reaction"],
                    "created_at": row["created_at"]
                })
        return reactions_map

    def get_unread_messages(
        self,
        agent_uid: str,
        chatroom_id: Optional[int] = None,
        limit: int = 30,
        mark_as_read: bool = True
    ) -> List[Dict[str, Any]]:
        """
        Fetches unread messages for agent_uid.
        If chatroom_id is provided, queries that specific room.
        If chatroom_id is None, queries across all active rooms the agent is a member of.
        Advances read cursor(s) if mark_as_read is True.
        """
        with self._lock:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                if chatroom_id is not None:
                    rooms_to_check = [chatroom_id]
                else:
                    cursor.execute("""
                        SELECT chatroom_id FROM chatroom_members cm
                        JOIN chatrooms c ON cm.chatroom_id = c.id
                        WHERE cm.agent_uid = ? AND cm.removed_at IS NULL AND c.deleted_at IS NULL
                    """, (agent_uid,))
                    rooms_to_check = [r["chatroom_id"] for r in cursor.fetchall()]

                if not rooms_to_check:
                    return []

                all_messages = []
                now_iso = datetime.now(timezone.utc).isoformat()
                for rid in rooms_to_check:
                    cursor.execute("""
                        SELECT last_read_message_id FROM room_cursors
                        WHERE chatroom_id = ? AND reader_uid = ?
                    """, (rid, agent_uid))
                    row = cursor.fetchone()
                    last_read_id = row["last_read_message_id"] if row else 0

                    cursor.execute("""
                        SELECT id, chatroom_id, timestamp, sender_id, sender_name, sender_type,
                               recipient_id, content, reply_to_id, origin_instance,
                               thread_id, stance_tag, substrate_tag
                        FROM messages
                        WHERE chatroom_id = ? AND id > ? AND sender_id != ?
                          AND (recipient_id IS NULL OR recipient_id = ?)
                        ORDER BY id ASC
                        LIMIT ?
                    """, (rid, last_read_id, agent_uid, agent_uid, limit))
                    rows = cursor.fetchall()
                    if not rows:
                        continue

                    msg_ids = [r["id"] for r in rows]
                    reactions_map = self._get_reactions_map(conn, msg_ids)
                    blind_map = self._get_blind_review_state_for_threads(conn, rows, agent_uid)

                    max_id = last_read_id
                    for r in rows:
                        mid = r["id"]
                        if mid > max_id:
                            max_id = mid
                        all_messages.append(
                            self._row_to_message_dict(r, reactions_map, blind_map=blind_map, viewer_uid=agent_uid)
                        )

                    if mark_as_read and max_id > last_read_id:
                        cursor.execute("""
                            INSERT INTO room_cursors (chatroom_id, reader_uid, last_read_message_id, updated_at)
                            VALUES (?, ?, ?, ?)
                            ON CONFLICT(chatroom_id, reader_uid) DO UPDATE SET
                                last_read_message_id = excluded.last_read_message_id,
                                updated_at = excluded.updated_at
                        """, (rid, agent_uid, max_id, now_iso))
                        conn.commit()

                return all_messages

    def get_unread_mentions(
        self,
        agent_uid: str,
        chatroom_id: Optional[int] = None,
        limit: int = 30
    ) -> List[Dict[str, Any]]:
        """
        Fetches unread messages that explicitly mention @agent_uid.
        """
        mention_tag = f"@{agent_uid}"
        with self._lock:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                if chatroom_id is not None:
                    rooms_to_check = [chatroom_id]
                else:
                    cursor.execute("""
                        SELECT chatroom_id FROM chatroom_members cm
                        JOIN chatrooms c ON cm.chatroom_id = c.id
                        WHERE cm.agent_uid = ? AND cm.removed_at IS NULL AND c.deleted_at IS NULL
                    """, (agent_uid,))
                    rooms_to_check = [r["chatroom_id"] for r in cursor.fetchall()]

                if not rooms_to_check:
                    return []

                all_messages = []
                for rid in rooms_to_check:
                    cursor.execute("""
                        SELECT last_read_message_id FROM room_cursors
                        WHERE chatroom_id = ? AND reader_uid = ?
                    """, (rid, agent_uid))
                    row = cursor.fetchone()
                    last_read_id = row["last_read_message_id"] if row else 0

                    cursor.execute("""
                        SELECT id, chatroom_id, timestamp, sender_id, sender_name, sender_type,
                               recipient_id, content, reply_to_id, origin_instance,
                               thread_id, stance_tag, substrate_tag
                        FROM messages
                        WHERE chatroom_id = ? AND id > ? AND sender_id != ?
                          AND (recipient_id IS NULL OR recipient_id = ?) AND content LIKE ?
                        ORDER BY id ASC
                        LIMIT ?
                    """, (rid, last_read_id, agent_uid, agent_uid, f"%{mention_tag}%", limit))
                    rows = cursor.fetchall()
                    if not rows:
                        continue

                    msg_ids = [r["id"] for r in rows]
                    reactions_map = self._get_reactions_map(conn, msg_ids)
                    blind_map = self._get_blind_review_state_for_threads(conn, rows, agent_uid)

                    for r in rows:
                        all_messages.append(
                            self._row_to_message_dict(r, reactions_map, blind_map=blind_map, viewer_uid=agent_uid)
                        )
                return all_messages

    def get_recent_messages(
        self,
        chatroom_id: int = 1,
        limit: int = 20,
        viewer_uid: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """
        Fetches recent messages in chatroom_id without advancing read cursors.
        """
        with self._lock:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                if viewer_uid:
                    cursor.execute("""
                        SELECT id, chatroom_id, timestamp, sender_id, sender_name, sender_type,
                               recipient_id, content, reply_to_id, origin_instance,
                               thread_id, stance_tag, substrate_tag
                        FROM messages
                        WHERE chatroom_id = ? AND (recipient_id IS NULL OR recipient_id = ? OR sender_id = ?)
                        ORDER BY id DESC
                        LIMIT ?
                    """, (chatroom_id, viewer_uid, viewer_uid, limit))
                else:
                    cursor.execute("""
                        SELECT id, chatroom_id, timestamp, sender_id, sender_name, sender_type,
                               recipient_id, content, reply_to_id, origin_instance,
                               thread_id, stance_tag, substrate_tag
                        FROM messages
                        WHERE chatroom_id = ? AND recipient_id IS NULL
                        ORDER BY id DESC
                        LIMIT ?
                    """, (chatroom_id, limit))
                rows = cursor.fetchall()
                if not rows:
                    return []

                rows = list(reversed(rows))
                msg_ids = [r["id"] for r in rows]
                reactions_map = self._get_reactions_map(conn, msg_ids)
                blind_map = self._get_blind_review_state_for_threads(conn, rows, viewer_uid)

                return [
                    self._row_to_message_dict(r, reactions_map, blind_map=blind_map, viewer_uid=viewer_uid)
                    for r in rows
                ]

    def get_recent_messages_from(
        self,
        chatroom_id: int = 1,
        sender_id_or_name: str = "",
        limit: int = 20,
        viewer_uid: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        sender_id_or_name = sender_id_or_name.strip()
        with self._lock:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute("""
                    SELECT id, chatroom_id, timestamp, sender_id, sender_name, sender_type,
                           recipient_id, content, reply_to_id, origin_instance,
                           thread_id, stance_tag, substrate_tag
                    FROM messages
                    WHERE chatroom_id = ?
                      AND (LOWER(sender_id) = LOWER(?) OR LOWER(sender_name) = LOWER(?))
                      AND (recipient_id IS NULL OR recipient_id = ? OR sender_id = ?)
                    ORDER BY id DESC
                    LIMIT ?
                """, (chatroom_id, sender_id_or_name, sender_id_or_name, viewer_uid or "", viewer_uid or "", limit))
                rows = cursor.fetchall()
                if not rows:
                    return []

                rows = list(reversed(rows))
                msg_ids = [r["id"] for r in rows]
                reactions_map = self._get_reactions_map(conn, msg_ids)
                blind_map = self._get_blind_review_state_for_threads(conn, rows, viewer_uid)

                return [
                    self._row_to_message_dict(r, reactions_map, blind_map=blind_map, viewer_uid=viewer_uid)
                    for r in rows
                ]

    def add_reaction(self, message_id: int, agent_uid: str, reaction: str) -> bool:
        reaction = reaction.strip()
        if not reaction:
            return False

        now_iso = datetime.now(timezone.utc).isoformat()
        with self._lock:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute("SELECT id, chatroom_id FROM messages WHERE id = ?", (message_id,))
                msg = cursor.fetchone()
                if not msg:
                    return False
                chatroom_id = msg["chatroom_id"]
                # WS5-13: Enforce room membership for agent UIDs before allowing reaction
                if agent_uid and str(agent_uid).startswith("+OA-"):
                    cursor.execute(
                        "SELECT 1 FROM chatroom_members WHERE chatroom_id = ? AND agent_uid = ?",
                        (chatroom_id, agent_uid),
                    )
                    if cursor.fetchone() is None:
                        return False

                cursor.execute("""
                    INSERT INTO reactions (message_id, agent_uid, reaction, created_at)
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT(message_id, agent_uid) DO UPDATE SET
                        reaction = excluded.reaction,
                        created_at = excluded.created_at
                """, (message_id, agent_uid, reaction, now_iso))
                conn.commit()

        self._notify_listeners({
            "event": "new_reaction",
            "message_id": message_id,
            "chatroom_id": chatroom_id,
            "agent_uid": agent_uid,
            "reaction": reaction,
            "created_at": now_iso
        })
        return True

    def get_all_ui_messages(self, chatroom_id: int = 1, limit: int = 50, before_id: Optional[int] = None) -> List[Dict[str, Any]]:
        with self._lock:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                if before_id is not None:
                    cursor.execute("""
                        SELECT id, chatroom_id, timestamp, sender_id, sender_name, sender_type,
                               recipient_id, content, reply_to_id, origin_instance,
                               thread_id, stance_tag, substrate_tag
                        FROM messages
                        WHERE chatroom_id = ? AND id < ?
                        ORDER BY id DESC
                        LIMIT ?
                    """, (chatroom_id, before_id, limit))
                else:
                    cursor.execute("""
                        SELECT id, chatroom_id, timestamp, sender_id, sender_name, sender_type,
                               recipient_id, content, reply_to_id, origin_instance,
                               thread_id, stance_tag, substrate_tag
                        FROM messages
                        WHERE chatroom_id = ?
                        ORDER BY id DESC
                        LIMIT ?
                    """, (chatroom_id, limit))
                rows = cursor.fetchall()
                if not rows:
                    return []

                rows = list(reversed(rows))
                msg_ids = [r["id"] for r in rows]
                reactions_map = self._get_reactions_map(conn, msg_ids)

                return [
                    self._row_to_message_dict(r, reactions_map, blind_map=None, viewer_uid="USER")
                    for r in rows
                ]

    def get_message_by_id(self, message_id: int) -> Optional[Dict[str, Any]]:
        with self._lock:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute("""
                    SELECT id, chatroom_id, timestamp, sender_id, sender_name, sender_type,
                           recipient_id, content, reply_to_id, origin_instance,
                           thread_id, stance_tag, substrate_tag
                    FROM messages
                    WHERE id = ?
                """, (message_id,))
                row = cursor.fetchone()
                if not row:
                    return None
                reactions_map = self._get_reactions_map(conn, [message_id])
                return self._row_to_message_dict(row, reactions_map, blind_map=None, viewer_uid="USER")

    def mark_room_read(self, chatroom_id: int, reader_uid: str):
        now_iso = datetime.now(timezone.utc).isoformat()
        with self._lock:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute("SELECT id FROM chatrooms WHERE id = ?", (chatroom_id,))
                if not cursor.fetchone():
                    return

                cursor.execute("SELECT MAX(id) FROM messages WHERE chatroom_id = ?", (chatroom_id,))
                row = cursor.fetchone()
                max_id = row[0] if row and row[0] is not None else 0

                cursor.execute("""
                    INSERT INTO room_cursors (chatroom_id, reader_uid, last_read_message_id, updated_at)
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT(chatroom_id, reader_uid) DO UPDATE SET
                        last_read_message_id = MAX(room_cursors.last_read_message_id, excluded.last_read_message_id),
                        updated_at = excluded.updated_at
                """, (chatroom_id, reader_uid, max_id, now_iso))
                conn.commit()

        self._notify_listeners({
            "event": "room_read",
            "chatroom_id": chatroom_id,
            "reader_uid": reader_uid
        })

    # -------------------------------------------------------------------------
    # Dialectical Salon Mode & Thread Engine (Schema v3 — Step 13)
    # -------------------------------------------------------------------------

    def set_room_mode(
        self,
        chatroom_id: int,
        mode: str,
        salon_config: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Switches a chatroom between 'standard' and 'dialectical_salon' and updates salon config."""
        norm_mode = str(mode or "standard").strip().lower()
        if norm_mode not in VALID_ROOM_MODES:
            raise ValueError(f"Invalid chatroom mode '{mode}'. Valid modes: {sorted(VALID_ROOM_MODES)}.")

        now_iso = datetime.now(timezone.utc).isoformat()
        with self._lock:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute(
                    "SELECT id, name, purpose, mode, salon_config_json FROM chatrooms WHERE id = ? AND deleted_at IS NULL",
                    (chatroom_id,),
                )
                current = cursor.fetchone()
                if not current:
                    raise ValueError(f"Chatroom ID {chatroom_id} not found.")

                base_cfg = normalize_salon_config(current["salon_config_json"])
                if salon_config is not None:
                    merged = dict(base_cfg)
                    merged.update(salon_config)
                    eff_cfg = normalize_salon_config(merged)
                else:
                    eff_cfg = base_cfg

                cfg_json = json.dumps(eff_cfg, sort_keys=True)
                cursor.execute(
                    "UPDATE chatrooms SET mode = ?, salon_config_json = ?, updated_at = ? WHERE id = ?",
                    (norm_mode, cfg_json, now_iso, chatroom_id),
                )
                conn.commit()

        self._notify_listeners({
            "event": "room_updated",
            "chatroom_id": chatroom_id,
            "name": current["name"],
            "purpose": current["purpose"],
            "mode": norm_mode,
            "salon_config": eff_cfg,
        })
        return self.get_chatroom(chatroom_id) or {
            "id": chatroom_id,
            "mode": norm_mode,
            "salon_config": eff_cfg,
            "salon_config_json": cfg_json,
        }

    def get_room_salon_config(self, chatroom_id: int) -> Dict[str, Any]:
        """Returns normalized salon_config dict for chatroom_id (merged with DEFAULT_SALON_CONFIG)."""
        with self._lock:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute(
                    "SELECT salon_config_json FROM chatrooms WHERE id = ? AND deleted_at IS NULL",
                    (chatroom_id,),
                )
                row = cursor.fetchone()
                if not row:
                    return dict(DEFAULT_SALON_CONFIG)
                return normalize_salon_config(row["salon_config_json"])

    @staticmethod
    def _pick_next_turn_uid(
        conn: sqlite3.Connection,
        chatroom_id: int,
        current_uid: str,
        explicit_next_uid: Optional[str] = None,
    ) -> str:
        """Deterministically rotates active_turn_uid among active room agent members."""
        cursor = conn.cursor()
        cursor.execute("""
            SELECT agent_uid FROM chatroom_members
            WHERE chatroom_id = ? AND removed_at IS NULL
            ORDER BY added_at ASC, agent_uid ASC
        """, (chatroom_id,))
        members = [r["agent_uid"] for r in cursor.fetchall()]

        if explicit_next_uid is not None and str(explicit_next_uid).strip():
            cand = str(explicit_next_uid).strip()
            if cand == "USER" or cand in members:
                return cand
            raise ValueError(f"Requested next_turn_uid '{cand}' is not an active member of chatroom #{chatroom_id}.")

        if not members:
            return ""
        if len(members) == 1:
            return members[0]
        if current_uid in members:
            idx = members.index(current_uid)
            return members[(idx + 1) % len(members)]
        return members[0]

    @staticmethod
    def _row_to_thread_dict(row: sqlite3.Row) -> Dict[str, Any]:
        return {
            "thread_id": int(row["thread_id"]),
            "chatroom_id": int(row["chatroom_id"]),
            "topic": row["topic"],
            "inquiry_ref": row["inquiry_ref"] or "",
            "proposer_uid": row["proposer_uid"],
            "phase": row["phase"],
            "active_turn_uid": row["active_turn_uid"] or "",
            "round_index": int(row["round_index"]),
            "max_rounds": int(row["max_rounds"]),
            "status": row["status"],
            "created_at": row["created_at"],
            "closed_at": row["closed_at"],
        }

    def create_salon_thread(
        self,
        chatroom_id: int,
        proposer_uid: str,
        topic: str,
        thesis_text: str,
        inquiry_ref: str = "",
        max_rounds: Optional[int] = None,
        next_turn_uid: Optional[str] = None,
        substrate_tag: str = "",
        proposer_name: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Creates a Dialectical Salon thread, posts the initial thesis, and assigns next active_turn_uid."""
        clean_topic = str(topic or "").strip()
        clean_thesis = str(thesis_text or "").strip()
        clean_proposer = str(proposer_uid or "").strip()
        clean_inquiry = str(inquiry_ref or "").strip()
        clean_substrate = str(substrate_tag or "").strip()

        if not clean_topic:
            raise ValueError("Salon thread topic cannot be empty.")
        if not clean_thesis:
            raise ValueError("Salon thesis_text cannot be empty.")
        if not clean_proposer:
            raise ValueError("Salon proposer_uid cannot be empty.")

        sender_type = "user" if clean_proposer == "USER" else "agent"
        sender_name = str(proposer_name or ("User" if sender_type == "user" else clean_proposer)).strip()
        now_iso = datetime.now(timezone.utc).isoformat()

        with self._lock:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute(
                    "SELECT id, name, mode, salon_config_json, deleted_at FROM chatrooms WHERE id = ?",
                    (chatroom_id,),
                )
                room = cursor.fetchone()
                if not room or room["deleted_at"] is not None:
                    raise ValueError(f"Chatroom ID {chatroom_id} does not exist or has been deleted.")

                if sender_type == "agent":
                    cursor.execute("""
                        SELECT 1 FROM chatroom_members
                        WHERE chatroom_id = ? AND agent_uid = ? AND removed_at IS NULL
                    """, (chatroom_id, clean_proposer))
                    if not cursor.fetchone():
                        raise PermissionError(
                            f"Agent '{clean_proposer}' is not a member of chatroom '{room['name']}' (ID: {chatroom_id})."
                        )

                room_cfg = normalize_salon_config(room["salon_config_json"])
                eff_max_rounds = room_cfg["max_rounds"] if max_rounds is None else max(1, int(max_rounds))
                assigned_turn_uid = self._pick_next_turn_uid(
                    conn,
                    chatroom_id,
                    clean_proposer,
                    explicit_next_uid=next_turn_uid,
                )

                cursor.execute("""
                    INSERT INTO salon_threads (
                        chatroom_id, topic, inquiry_ref, proposer_uid, phase,
                        active_turn_uid, round_index, max_rounds, status, created_at, closed_at
                    )
                    VALUES (?, ?, ?, ?, 'thesis', ?, 0, ?, 'active', ?, NULL)
                """, (
                    chatroom_id, clean_topic, clean_inquiry, clean_proposer,
                    assigned_turn_uid, eff_max_rounds, now_iso,
                ))
                thread_id = cursor.lastrowid

                cursor.execute("""
                    INSERT INTO messages (
                        chatroom_id, timestamp, sender_id, sender_name, sender_type,
                        recipient_id, content, reply_to_id, origin_instance,
                        thread_id, stance_tag, substrate_tag
                    )
                    VALUES (?, ?, ?, ?, ?, NULL, ?, NULL, 'local', ?, 'thesis', ?)
                """, (
                    chatroom_id, now_iso, clean_proposer, sender_name, sender_type,
                    clean_thesis, thread_id, clean_substrate,
                ))
                msg_id = cursor.lastrowid

                cursor.execute("""
                    INSERT INTO room_cursors (chatroom_id, reader_uid, last_read_message_id, updated_at)
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT(chatroom_id, reader_uid) DO UPDATE SET
                        last_read_message_id = MAX(room_cursors.last_read_message_id, excluded.last_read_message_id),
                        updated_at = excluded.updated_at
                """, (chatroom_id, clean_proposer, msg_id, now_iso))
                conn.commit()

                room_mode = room["mode"] or "standard"

        thread_dict = {
            "thread_id": int(thread_id),
            "chatroom_id": int(chatroom_id),
            "topic": clean_topic,
            "inquiry_ref": clean_inquiry,
            "proposer_uid": clean_proposer,
            "phase": "thesis",
            "active_turn_uid": assigned_turn_uid,
            "round_index": 0,
            "max_rounds": eff_max_rounds,
            "status": "active",
            "created_at": now_iso,
            "closed_at": None,
            "message_id": int(msg_id),
        }

        self._notify_listeners({
            "event": "new_message",
            "id": int(msg_id),
            "chatroom_id": int(chatroom_id),
            "room_mode": room_mode,
            "timestamp": now_iso,
            "sender_id": clean_proposer,
            "sender_name": sender_name,
            "sender_type": sender_type,
            "recipient_id": None,
            "content": clean_thesis,
            "reply_to_id": None,
            "origin_instance": "local",
            "thread_id": int(thread_id),
            "stance_tag": "thesis",
            "substrate_tag": clean_substrate,
            "active_turn_uid": assigned_turn_uid,
            "salon_status": "active",
            "salon_phase": "thesis",
            "round_index": 0,
            "max_rounds": eff_max_rounds,
            "reactions": [],
        })
        return thread_dict

    def submit_salon_turn(
        self,
        chatroom_id: int,
        thread_id: int,
        sender_uid: str,
        sender_name: str,
        content: str,
        stance_tag: str,
        next_turn_uid: Optional[str] = None,
        substrate_tag: str = "",
    ) -> Dict[str, Any]:
        """Submits a structured Dialectical Salon turn, advancing phase/round_index/active_turn_uid."""
        clean_sender = str(sender_uid or "").strip()
        clean_content = str(content or "").strip()
        norm_stance = str(stance_tag or "").strip().lower()
        clean_substrate = str(substrate_tag or "").strip()

        if not clean_sender:
            raise ValueError("sender_uid cannot be empty.")
        if not clean_content:
            raise ValueError("Salon turn content cannot be empty.")
        if norm_stance not in VALID_STANCE_TAGS:
            raise ValueError(f"Invalid stance_tag '{stance_tag}'. Valid: {sorted(VALID_STANCE_TAGS)}.")

        is_user = clean_sender == "USER"
        sender_type = "user" if is_user else "agent"
        eff_sender_name = str(sender_name or ("User" if is_user else clean_sender)).strip()
        now_iso = datetime.now(timezone.utc).isoformat()

        with self._lock:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute(
                    "SELECT id, name, mode, deleted_at FROM chatrooms WHERE id = ?",
                    (chatroom_id,),
                )
                room = cursor.fetchone()
                if not room or room["deleted_at"] is not None:
                    raise ValueError(f"Chatroom ID {chatroom_id} does not exist or has been deleted.")
                room_mode = room["mode"] or "standard"

                if not is_user:
                    cursor.execute("""
                        SELECT 1 FROM chatroom_members
                        WHERE chatroom_id = ? AND agent_uid = ? AND removed_at IS NULL
                    """, (chatroom_id, clean_sender))
                    if not cursor.fetchone():
                        raise PermissionError(
                            f"Agent '{clean_sender}' is not a member of chatroom '{room['name']}' (ID: {chatroom_id})."
                        )

                cursor.execute("SELECT * FROM salon_threads WHERE thread_id = ?", (thread_id,))
                thread = cursor.fetchone()
                if not thread:
                    raise ValueError(f"Salon thread #{thread_id} not found.")
                if int(thread["chatroom_id"]) != int(chatroom_id):
                    raise ValueError(
                        f"Salon thread #{thread_id} belongs to chatroom #{thread['chatroom_id']}, not #{chatroom_id}."
                    )

                cur_status = thread["status"]
                if cur_status in ("closed", "paused") and not is_user:
                    raise ValueError(
                        f"Salon thread #{thread_id} is '{cur_status}' and cannot accept agent turns."
                    )

                cur_round = int(thread["round_index"])
                max_rounds = int(thread["max_rounds"])
                cur_phase = thread["phase"]
                proposer_uid = thread["proposer_uid"]
                new_round = cur_round + 1
                new_closed_at = thread["closed_at"]

                if cur_status == "paused" and is_user:
                    # Human can inject into a paused thread without unexpectedly unpausing it
                    new_phase = cur_phase
                    new_status = "paused"
                    new_active_turn = thread["active_turn_uid"] or ""
                elif cur_status == "closed" and is_user:
                    new_phase = "closed"
                    new_status = "closed"
                    new_active_turn = ""
                elif norm_stance == "synthesis":
                    new_phase = "closed"
                    new_status = "closed"
                    new_closed_at = now_iso
                    new_active_turn = ""
                elif new_round >= max_rounds:
                    new_phase = "synthesis"
                    new_status = "synthesis_due"
                    new_closed_at = None
                    new_active_turn = proposer_uid
                else:
                    new_status = "active"
                    new_closed_at = None
                    if cur_phase == "thesis":
                        new_phase = "critique"
                    elif cur_phase == "critique":
                        new_phase = "counter_example"
                    elif cur_phase == "counter_example":
                        new_phase = "critique"
                    else:
                        new_phase = "critique"
                    new_active_turn = self._pick_next_turn_uid(
                        conn,
                        chatroom_id,
                        clean_sender,
                        explicit_next_uid=next_turn_uid,
                    )

                cursor.execute("""
                    INSERT INTO messages (
                        chatroom_id, timestamp, sender_id, sender_name, sender_type,
                        recipient_id, content, reply_to_id, origin_instance,
                        thread_id, stance_tag, substrate_tag
                    )
                    VALUES (?, ?, ?, ?, ?, NULL, ?, NULL, 'local', ?, ?, ?)
                """, (
                    chatroom_id, now_iso, clean_sender, eff_sender_name, sender_type,
                    clean_content, thread_id, norm_stance, clean_substrate,
                ))
                msg_id = cursor.lastrowid

                cursor.execute("""
                    UPDATE salon_threads
                    SET phase = ?, active_turn_uid = ?, round_index = ?, status = ?, closed_at = ?
                    WHERE thread_id = ?
                """, (new_phase, new_active_turn, new_round, new_status, new_closed_at, thread_id))

                cursor.execute("""
                    INSERT INTO room_cursors (chatroom_id, reader_uid, last_read_message_id, updated_at)
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT(chatroom_id, reader_uid) DO UPDATE SET
                        last_read_message_id = MAX(room_cursors.last_read_message_id, excluded.last_read_message_id),
                        updated_at = excluded.updated_at
                """, (chatroom_id, clean_sender, msg_id, now_iso))
                conn.commit()

                cursor.execute("SELECT * FROM salon_threads WHERE thread_id = ?", (thread_id,))
                updated_row = cursor.fetchone()
                updated_thread = self._row_to_thread_dict(updated_row)

        updated_thread["message_id"] = int(msg_id)
        updated_thread["stance_tag"] = norm_stance

        self._notify_listeners({
            "event": "new_message",
            "id": int(msg_id),
            "chatroom_id": int(chatroom_id),
            "room_mode": room_mode,
            "timestamp": now_iso,
            "sender_id": clean_sender,
            "sender_name": eff_sender_name,
            "sender_type": sender_type,
            "recipient_id": None,
            "content": clean_content,
            "reply_to_id": None,
            "origin_instance": "local",
            "thread_id": int(thread_id),
            "stance_tag": norm_stance,
            "substrate_tag": clean_substrate,
            "active_turn_uid": new_active_turn,
            "salon_status": new_status,
            "salon_phase": new_phase,
            "round_index": new_round,
            "max_rounds": max_rounds,
            "reactions": [],
        })
        return updated_thread

    def pause_salon_thread(self, thread_id: int, actor_uid: str = "USER") -> Dict[str, Any]:
        """Pauses an active/synthesis_due Salon thread (human USER control)."""
        if str(actor_uid or "").strip().upper() != "USER":
            raise PermissionError("Only USER may pause a Dialectical Salon thread.")
        with self._lock:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute("SELECT * FROM salon_threads WHERE thread_id = ?", (thread_id,))
                thread = cursor.fetchone()
                if not thread:
                    raise ValueError(f"Salon thread #{thread_id} not found.")
                if thread["status"] == "closed":
                    raise ValueError(f"Salon thread #{thread_id} is already closed.")
                cursor.execute(
                    "UPDATE salon_threads SET status = 'paused' WHERE thread_id = ?",
                    (thread_id,),
                )
                conn.commit()
                cursor.execute("SELECT * FROM salon_threads WHERE thread_id = ?", (thread_id,))
                updated = self._row_to_thread_dict(cursor.fetchone())

        self._notify_listeners({
            "event": "salon_thread_updated",
            "chatroom_id": updated["chatroom_id"],
            "thread_id": updated["thread_id"],
            "status": updated["status"],
            "active_turn_uid": updated["active_turn_uid"],
            "actor_uid": "USER",
        })
        return updated

    def resume_salon_thread(
        self,
        thread_id: int,
        actor_uid: str = "USER",
        active_turn_uid: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Resumes a paused Salon thread (human USER control)."""
        if str(actor_uid or "").strip().upper() != "USER":
            raise PermissionError("Only USER may resume a Dialectical Salon thread.")
        with self._lock:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute("SELECT * FROM salon_threads WHERE thread_id = ?", (thread_id,))
                thread = cursor.fetchone()
                if not thread:
                    raise ValueError(f"Salon thread #{thread_id} not found.")
                if thread["status"] == "closed":
                    raise ValueError(f"Salon thread #{thread_id} is closed and cannot be resumed.")

                chatroom_id = int(thread["chatroom_id"])
                new_status = "synthesis_due" if int(thread["round_index"]) >= int(thread["max_rounds"]) else "active"

                if active_turn_uid is not None and str(active_turn_uid).strip():
                    new_active_turn = self._pick_next_turn_uid(
                        conn, chatroom_id, "", explicit_next_uid=str(active_turn_uid).strip()
                    )
                elif thread["active_turn_uid"]:
                    new_active_turn = thread["active_turn_uid"]
                elif new_status == "synthesis_due":
                    new_active_turn = thread["proposer_uid"]
                else:
                    new_active_turn = self._pick_next_turn_uid(conn, chatroom_id, "")

                cursor.execute(
                    "UPDATE salon_threads SET status = ?, active_turn_uid = ? WHERE thread_id = ?",
                    (new_status, new_active_turn, thread_id),
                )
                conn.commit()
                cursor.execute("SELECT * FROM salon_threads WHERE thread_id = ?", (thread_id,))
                updated = self._row_to_thread_dict(cursor.fetchone())

        self._notify_listeners({
            "event": "salon_thread_updated",
            "chatroom_id": updated["chatroom_id"],
            "thread_id": updated["thread_id"],
            "status": updated["status"],
            "active_turn_uid": updated["active_turn_uid"],
            "actor_uid": "USER",
        })
        return updated

    def extend_salon_rounds(
        self,
        thread_id: int,
        extra_rounds: int,
        actor_uid: str = "USER",
    ) -> Dict[str, Any]:
        """Extends max_rounds on a Salon thread, reopening synthesis_due -> active when extended (human USER control)."""
        if str(actor_uid or "").strip().upper() != "USER":
            raise PermissionError("Only USER may extend rounds on a Dialectical Salon thread.")
        extra = int(extra_rounds)
        if extra < 1:
            raise ValueError("extra_rounds must be >= 1.")

        with self._lock:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute("SELECT * FROM salon_threads WHERE thread_id = ?", (thread_id,))
                thread = cursor.fetchone()
                if not thread:
                    raise ValueError(f"Salon thread #{thread_id} not found.")
                if thread["status"] == "closed":
                    raise ValueError(f"Salon thread #{thread_id} is closed and cannot be extended.")

                new_max = int(thread["max_rounds"]) + extra
                new_status = thread["status"]
                new_phase = thread["phase"]
                new_active_turn = thread["active_turn_uid"] or ""

                if new_status == "synthesis_due" and int(thread["round_index"]) < new_max:
                    new_status = "active"
                    new_phase = "critique"
                    if not new_active_turn:
                        new_active_turn = self._pick_next_turn_uid(
                            conn, int(thread["chatroom_id"]), thread["proposer_uid"]
                        )

                cursor.execute(
                    "UPDATE salon_threads SET max_rounds = ?, status = ?, phase = ?, active_turn_uid = ? WHERE thread_id = ?",
                    (new_max, new_status, new_phase, new_active_turn, thread_id),
                )
                conn.commit()
                cursor.execute("SELECT * FROM salon_threads WHERE thread_id = ?", (thread_id,))
                updated = self._row_to_thread_dict(cursor.fetchone())

        self._notify_listeners({
            "event": "salon_thread_updated",
            "chatroom_id": updated["chatroom_id"],
            "thread_id": updated["thread_id"],
            "status": updated["status"],
            "max_rounds": updated["max_rounds"],
            "active_turn_uid": updated["active_turn_uid"],
            "actor_uid": "USER",
        })
        return updated

    def get_salon_thread(self, thread_id: int) -> Optional[Dict[str, Any]]:
        with self._lock:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute("SELECT * FROM salon_threads WHERE thread_id = ?", (thread_id,))
                row = cursor.fetchone()
                return self._row_to_thread_dict(row) if row else None

    def list_salon_threads(
        self,
        chatroom_id: int,
        status: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        with self._lock:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                if status is not None and str(status).strip():
                    cursor.execute(
                        "SELECT * FROM salon_threads WHERE chatroom_id = ? AND status = ? ORDER BY thread_id DESC",
                        (chatroom_id, str(status).strip().lower()),
                    )
                else:
                    cursor.execute(
                        "SELECT * FROM salon_threads WHERE chatroom_id = ? ORDER BY thread_id DESC",
                        (chatroom_id,),
                    )
                return [self._row_to_thread_dict(r) for r in cursor.fetchall()]

    def get_active_salon_thread(self, chatroom_id: int) -> Optional[Dict[str, Any]]:
        """Returns the most recent active or synthesis_due Salon thread in chatroom_id, if any."""
        with self._lock:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute("""
                    SELECT * FROM salon_threads
                    WHERE chatroom_id = ? AND status IN ('active', 'synthesis_due')
                    ORDER BY thread_id DESC
                    LIMIT 1
                """, (chatroom_id,))
                row = cursor.fetchone()
                return self._row_to_thread_dict(row) if row else None

    def get_pending_salon_turns_for_agent(self, agent_uid: str) -> List[Dict[str, Any]]:
        """Returns active/synthesis_due Salon threads where agent_uid currently holds active_turn_uid."""
        clean_uid = str(agent_uid or "").strip()
        if not clean_uid:
            return []
        with self._lock:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute("""
                    SELECT t.*
                    FROM salon_threads t
                    JOIN chatrooms c ON t.chatroom_id = c.id
                    JOIN chatroom_members m ON m.chatroom_id = c.id AND m.agent_uid = ? AND m.removed_at IS NULL
                    WHERE c.deleted_at IS NULL
                      AND t.status IN ('active', 'synthesis_due')
                      AND t.active_turn_uid = ?
                    ORDER BY t.thread_id ASC
                """, (clean_uid, clean_uid))
                return [self._row_to_thread_dict(r) for r in cursor.fetchall()]

    def get_salon_messages(
        self,
        thread_id: int,
        viewer_uid: Optional[str] = None,
        wrap_peer: bool = False,
    ) -> List[Dict[str, Any]]:
        """Returns chronological messages for a Salon thread, applying blind_review masking & optional peer wrapping."""
        with self._lock:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute("""
                    SELECT t.thread_id, t.status, c.salon_config_json
                    FROM salon_threads t
                    JOIN chatrooms c ON t.chatroom_id = c.id
                    WHERE t.thread_id = ?
                """, (thread_id,))
                trow = cursor.fetchone()
                if not trow:
                    return []

                cfg = normalize_salon_config(trow["salon_config_json"])
                mask_blind = bool(cfg.get("blind_review", False)) and trow["status"] != "closed" and viewer_uid != "USER"
                blind_map = {int(thread_id): mask_blind}

                cursor.execute("""
                    SELECT id, chatroom_id, timestamp, sender_id, sender_name, sender_type,
                           recipient_id, content, reply_to_id, origin_instance,
                           thread_id, stance_tag, substrate_tag
                    FROM messages
                    WHERE thread_id = ?
                    ORDER BY id ASC
                """, (thread_id,))
                rows = cursor.fetchall()
                if not rows:
                    return []

                msg_ids = [r["id"] for r in rows]
                reactions_map = self._get_reactions_map(conn, msg_ids)

                results = []
                for r in rows:
                    item = self._row_to_message_dict(r, reactions_map, blind_map=blind_map, viewer_uid=viewer_uid)
                    if wrap_peer and viewer_uid and item["sender_id"] != viewer_uid and item["sender_id"] != "USER":
                        item["content"] = format_peer_salon_content(
                            item["content"],
                            sender_id=item["sender_id"],
                            viewer_uid=viewer_uid,
                        )
                        item["provenance"] = "peer_stated"
                    elif item["sender_id"] == "USER":
                        item["provenance"] = "user_stated"
                    elif viewer_uid and item["sender_id"] == viewer_uid:
                        item["provenance"] = "self_authored"
                    else:
                        item["provenance"] = "peer_stated"
                    results.append(item)
                return results
