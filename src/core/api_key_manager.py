import os
import json
import uuid
import secrets
import hashlib
import hmac
import logging
import threading
from datetime import datetime, timedelta
from typing import List, Dict, Any, Optional, Tuple

from config import paths
from core.state_barrier import state_barrier

logger = logging.getLogger("core.ApiKeyManager")

_PROTECTED_DIRS = frozenset({"/", "/tmp"})


def _ensure_private_dir(path: str) -> None:
    os.makedirs(path, mode=0o700, exist_ok=True)
    try:
        norm = os.path.realpath(path)
        home = os.path.realpath(os.path.expanduser("~"))
        if norm not in _PROTECTED_DIRS and norm != home:
            os.chmod(path, 0o700)
    except OSError:
        pass


class ApiKeyManager:
    """
    Manages isolated API keys per agent for third-party service integration.
    Keys are generated with high entropy, hashed with SHA-256, and stored atomically
    in the agent's state directory. Plaintext keys are never stored on disk.
    """

    LAST_USED_DEBOUNCE_SECONDS = 60.0
    _file_locks: Dict[str, threading.RLock] = {}
    _file_locks_guard = threading.Lock()

    @classmethod
    def _get_file_lock(cls, filepath: str) -> threading.RLock:
        norm_path = os.path.abspath(filepath)
        with cls._file_locks_guard:
            lock = cls._file_locks.get(norm_path)
            if lock is None:
                lock = threading.RLock()
                cls._file_locks[norm_path] = lock
            return lock

    def __init__(self, agent_id: str):
        if not agent_id:
            raise ValueError("agent_id is required for ApiKeyManager")
        self.agent_id = agent_id
        self.base_dir = paths.get_base_dir_for(agent_id)
        self.keys_file = os.path.join(self.base_dir, "api_keys.json")
        self._lock = self._get_file_lock(self.keys_file)

    def _load_keys_locked(self) -> List[Dict[str, Any]]:
        if not os.path.exists(self.keys_file):
            return []
        try:
            try:
                os.chmod(self.keys_file, 0o600)
            except OSError:
                pass
            with open(self.keys_file, "r", encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, dict) and "keys" in data and isinstance(data["keys"], list):
                    return data["keys"]
                elif isinstance(data, list):
                    return data
                return []
        except Exception as e:
            logger.error(f"Error loading {self.keys_file}: {e}", exc_info=True)
            return []

    def _load_keys(self) -> List[Dict[str, Any]]:
        with state_barrier(self.base_dir), self._lock:
            return self._load_keys_locked()

    def _save_keys_locked(self, keys: List[Dict[str, Any]]) -> None:
        _ensure_private_dir(self.base_dir)
        temp_file = f"{self.keys_file}.tmp.{uuid.uuid4().hex}"
        fd = os.open(temp_file, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            os.chmod(temp_file, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump({"keys": keys}, f, indent=2, ensure_ascii=False)
                f.flush()
                os.fsync(f.fileno())
            os.replace(temp_file, self.keys_file)
            try:
                os.chmod(self.keys_file, 0o600)
            except OSError:
                pass
        except Exception:
            if os.path.exists(temp_file):
                try:
                    os.remove(temp_file)
                except OSError:
                    pass
            raise

    def _save_keys(self, keys: List[Dict[str, Any]]) -> None:
        with state_barrier(self.base_dir), self._lock:
            self._save_keys_locked(keys)

    def generate_key(
        self,
        name: str,
        scopes: Optional[List[str]] = None,
        expires_in_days: Optional[int] = None
    ) -> Tuple[Dict[str, Any], str]:
        """
        Generates a new secure API key for the agent.
        Returns: (key_record, raw_key_string)
        Note: The raw key is returned ONLY once during generation and is never stored on disk.
        """
        clean_name = (name or "default").strip()
        assigned_scopes = list(scopes) if scopes else ["pulse:inject"]

        # High entropy token: oa_sec_ followed by 32 random bytes urlsafe
        raw_token = secrets.token_urlsafe(32)
        raw_key = f"oa_sec_{raw_token}"
        key_hash = hashlib.sha256(raw_key.encode("utf-8")).hexdigest()
        key_prefix = f"{raw_key[:10]}...{raw_key[-4:]}"
        key_id = f"key_{uuid.uuid4().hex[:8]}"

        created_at = datetime.now()
        expires_at = None
        if expires_in_days and expires_in_days > 0:
            expires_at = (created_at + timedelta(days=expires_in_days)).isoformat()

        record = {
            "key_id": key_id,
            "name": clean_name,
            "key_hash": key_hash,
            "key_prefix": key_prefix,
            "scopes": assigned_scopes,
            "created_at": created_at.isoformat(),
            "expires_at": expires_at,
            "revoked": False,
            "last_used_at": None
        }

        with state_barrier(self.base_dir), self._lock:
            keys = self._load_keys_locked()
            keys.append(record)
            self._save_keys_locked(keys)

        logger.info(f"Generated new API key '{clean_name}' ({key_id}) for agent {self.agent_id}")
        return record, raw_key

    def list_keys(self, include_revoked: bool = False) -> List[Dict[str, Any]]:
        """Returns metadata for all keys associated with this agent."""
        with state_barrier(self.base_dir), self._lock:
            keys = self._load_keys_locked()
            result = []
            for k in keys:
                if not include_revoked and k.get("revoked", False):
                    continue
                sanitized = dict(k)
                sanitized.pop("key_hash", None)
                result.append(sanitized)
            return result

    def revoke_key(self, key_id: str) -> bool:
        """Revokes a key by its ID or prefix match."""
        if not key_id:
            return False
        clean_target = key_id.strip()

        with state_barrier(self.base_dir), self._lock:
            keys = self._load_keys_locked()
            modified = False
            for k in keys:
                if k.get("key_id") == clean_target or k.get("key_prefix") == clean_target:
                    k["revoked"] = True
                    modified = True
                    logger.info(f"Revoked API key {k.get('key_id')} for agent {self.agent_id}")
                    break
            if modified:
                self._save_keys_locked(keys)
                return True
            return False

    def _should_persist_last_used(self, last_used_str: Optional[str], now: datetime) -> bool:
        if not last_used_str:
            return True
        try:
            prev_dt = datetime.fromisoformat(last_used_str)
            if prev_dt.tzinfo is not None:
                prev_dt = prev_dt.astimezone().replace(tzinfo=None)
            return (now - prev_dt).total_seconds() >= self.LAST_USED_DEBOUNCE_SECONDS
        except (ValueError, TypeError):
            return True

    def verify_key(
        self,
        raw_key: str,
        required_scope: Optional[str] = "pulse:inject"
    ) -> Tuple[bool, Optional[str], Optional[Dict[str, Any]]]:
        """
        Validates an incoming API key against stored records in constant time.
        Returns: (is_valid: bool, error_code: Optional[str], key_record: Optional[Dict])
        """
        if not raw_key or not isinstance(raw_key, str):
            return False, "MISSING_API_KEY", None

        candidate_hash = hashlib.sha256(raw_key.strip().encode("utf-8")).hexdigest()
        now = datetime.now()

        with state_barrier(self.base_dir), self._lock:
            keys = self._load_keys_locked()
            matched_record = None

            for k in keys:
                stored_hash = k.get("key_hash", "")
                if hmac.compare_digest(stored_hash, candidate_hash):
                    matched_record = k
                    break

            if not matched_record:
                return False, "INVALID_API_KEY", None

            if matched_record.get("revoked", False):
                return False, "INVALID_API_KEY", None

            expires_at_str = matched_record.get("expires_at")
            if expires_at_str:
                try:
                    exp_dt = datetime.fromisoformat(expires_at_str)
                    if exp_dt.tzinfo is not None:
                        exp_dt = exp_dt.astimezone().replace(tzinfo=None)
                    if exp_dt <= now:
                        return False, "INVALID_API_KEY", None
                except (ValueError, TypeError):
                    return False, "INVALID_API_KEY", None

            if required_scope:
                scopes = matched_record.get("scopes", [])
                if required_scope not in scopes and "*" not in scopes:
                    return False, "FORBIDDEN_SCOPE", None

            if self._should_persist_last_used(matched_record.get("last_used_at"), now):
                matched_record["last_used_at"] = now.isoformat()
                self._save_keys_locked(keys)

            sanitized = dict(matched_record)
            sanitized.pop("key_hash", None)
            return True, None, sanitized
