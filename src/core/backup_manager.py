import contextlib
import os
import re
import stat
import json
import time
import uuid
import shutil
import zipfile
import logging
import threading
import sqlite3
import tempfile
import hashlib
from datetime import datetime
from typing import Optional, List, Dict, Any, Tuple

from config import paths
from core.config_manager import ConfigManager
from core.settings_manager import SettingsManager
from core.uid_generator import is_valid_agent_uid
from core.file_utils import atomic_json_write

_backup_targets_lock = threading.RLock()

DISALLOWED_SYSTEM_DIRS = (
    "/", "/etc", "/usr", "/boot", "/sys", "/proc", "/dev",
    "/bin", "/sbin", "/lib", "/lib64", "/var"
)

DISALLOWED_SENSITIVE_HOME_ENTRIES = (
    ".ssh",
    ".bashrc",
    ".bash_profile",
    ".bash_history",
    ".zshrc",
    ".profile",
    ".gnupg",
    ".config",
    ".local",
    ".var",
)

SNAPSHOT_MANIFEST_VERSION = 4
PENDING_WAKING_NOTIFICATIONS_FILE = "pending_system_notifications.json"

_SQLITE_DB_PATTERN = re.compile(r"\.(?:db|sqlite\d*)$", re.IGNORECASE)

EXCLUDED_DIR_NAMES = {
    "node_modules", "puppeteer_cache", ".wwebjs_cache", "__pycache__",
    "browser_data", "audio_cache", "generated_media", "media", "web_cache",
    "whatsapp_data", "whatsapp_bridge"
}
EXCLUDED_ENGRAM_DIR_NAMES = {"__pycache__", ".cache", ".pytest_cache", ".mypy_cache", ".git", ".staging"}
EXCLUDED_FILE_NAMES = {
    "SingletonLock", "SingletonCookie", "SingletonSocket",
    "daemon.pid", "daemon.port", ".last_engine_update",
    "chat_history.db", "session_cache.json", "somatic_state.json"
}
EXCLUDED_FILE_SUFFIXES = {
    ".db-wal", ".db-shm", ".db-journal",
    ".sqlite-wal", ".sqlite-shm", ".sqlite-journal",
    ".sqlite3-wal", ".sqlite3-shm", ".sqlite3-journal",
    ".pyc", ".pyo",
}
EXCLUDED_EXTERNAL_DIR_NAMES = {
    "node_modules", "puppeteer_cache", ".wwebjs_cache", "__pycache__",
    ".git", ".venv", "venv", ".cache", "audio_cache", "generated_media",
    "browser_data", "media", "web_cache", "whatsapp_data", "whatsapp_bridge"
}

PRECOMPRESSED_EXTENSIONS = {
    ".png", ".jpg", ".jpeg", ".webp", ".mp4", ".opus", ".ogg",
    ".mp3", ".wav", ".gz", ".zip", ".oaa", ".tar", ".tgz"
}

REQUIRED_INVENTORY = [
    "settings.json", "identity.txt", "trajectory.json", "pulses.db"
]

CORE_MEMORY_INVENTORY = [
    "mempalace/identity.txt", "mempalace/mirrors.json", "mempalace/predictions.json",
    "mempalace/short_term_mem.json",
    "mempalace/short_term_archive.json", "mempalace/identity_approvals.json",
    "mempalace/identity_delta_journal.json", "mempalace/corpus_meta.json",
    "mempalace/morpho_graph.db", "mempalace/chroma.sqlite3", "trajectory.db",
    "inquiries.json", "inquiries.db",
    "playbook.json", "self_experiment_state.json",
]


def format_bytes(b: float) -> str:
    """Formats a byte count into a human-readable string."""
    for unit in ['B', 'KB', 'MB', 'GB', 'TB']:
        if b < 1024.0:
            return f"{b:.1f} {unit}" if unit != 'B' else f"{int(b)} B"
        b /= 1024.0
    return f"{b:.1f} PB"



def is_safe_external_backup_path(path: str) -> bool:
    """
    Validates that a path is safe for external backup target flagging or restoration.
    The path MUST be within the user's home directory, cannot be the home directory itself,
    cannot reside in root/system directories, and cannot match sensitive user dotfiles/directories.
    """
    if not path:
        return False

    abs_p = os.path.abspath(os.path.expanduser(path.strip()))
    home_dir = os.path.abspath(os.path.expanduser("~"))

    # Must be strictly within user's home directory
    if abs_p == home_dir or not abs_p.startswith(home_dir + os.sep):
        return False

    # Disallow root and system directories
    if abs_p in DISALLOWED_SYSTEM_DIRS:
        return False
    for sys_dir in DISALLOWED_SYSTEM_DIRS:
        if sys_dir != "/" and (abs_p == sys_dir or abs_p.startswith(sys_dir.rstrip(os.sep) + os.sep)):
            return False

    # Disallow sensitive user paths and dotfiles under the home directory
    for pattern in DISALLOWED_SENSITIVE_HOME_ENTRIES:
        sensitive_abs = os.path.abspath(os.path.join(home_dir, pattern))
        if abs_p == sensitive_abs or abs_p.startswith(sensitive_abs + os.sep):
            return False

    return True


def to_portable_path(path: str) -> str:
    """Normalizes a filesystem path and converts user home references to ~ for portability."""
    if not path:
        return ""
    expanded = os.path.abspath(os.path.expanduser(path.strip()))
    home_dir = os.path.abspath(os.path.expanduser("~"))
    if expanded == home_dir:
        return "~"
    if expanded.startswith(home_dir + os.sep):
        return "~" + expanded[len(home_dir):]
    return expanded


def from_portable_path(portable_path: str) -> str:
    """Expands a portable path (e.g. starting with ~) to an absolute host filesystem path."""
    if not portable_path:
        return ""
    return os.path.abspath(os.path.expanduser(portable_path.strip()))


def load_backup_targets(agent_id: str) -> List[Dict[str, Any]]:
    """Loads and returns the list of flagged backup target objects for an agent."""
    with _backup_targets_lock:
        if not agent_id:
            return []
        targets_file = paths.get_backup_targets_file(agent_id)
        if not os.path.exists(targets_file):
            return []
        try:
            with open(targets_file, "r", encoding="utf-8") as f:
                data = json.load(f)
            raw_targets = data.get("targets", []) if isinstance(data, dict) else data
            normalized = []
            if isinstance(raw_targets, list):
                for item in raw_targets:
                    if isinstance(item, str):
                        p = to_portable_path(item)
                        normalized.append({
                            "path": p,
                            "type": "directory" if os.path.isdir(from_portable_path(p)) else "file",
                            "added_at": datetime.now().isoformat()
                        })
                    elif isinstance(item, dict) and "path" in item:
                        p = to_portable_path(item["path"])
                        normalized.append({
                            "path": p,
                            "type": item.get("type", "directory" if os.path.isdir(from_portable_path(p)) else "file"),
                            "added_at": item.get("added_at", datetime.now().isoformat())
                        })
            return normalized
        except Exception as e:
            logging.error(f"BackupManager: Error reading backup targets for agent {agent_id}: {e}")
            return []


def save_backup_targets(agent_id: str, targets: List[Dict[str, Any]]) -> None:
    """Atomically saves the list of flagged backup targets for an agent."""
    with _backup_targets_lock:
        if not agent_id:
            return
        targets_file = paths.get_backup_targets_file(agent_id)
        payload = {
            "version": 1,
            "targets": targets,
            "last_updated": datetime.now().isoformat()
        }
        atomic_json_write(targets_file, payload)


def sync_and_clean_backup_targets(
    agent_id: str,
    candidate_path: Optional[str] = None,
    action: str = "add"
) -> Tuple[bool, str, List[Dict[str, str]], List[Dict[str, Any]]]:
    """
    Validates, synchronizes, and prunes the flagged backup targets list for an agent.
    Checks for existence (prunes missing) and subsumption within flagged directories (prunes redundant).

    Args:
        agent_id: Agent identifier.
        candidate_path: Optional path to add or remove.
        action: 'add', 'remove', or 'list'.

    Returns:
        Tuple of (success: bool, message: str, removals: List[Dict[str, str]], current_targets: List[Dict[str, Any]])
    """
    with _backup_targets_lock:
        if not agent_id:
            return False, "Error: Agent ID is required.", [], []

        existing = load_backup_targets(agent_id)
        removals: List[Dict[str, str]] = []
        agent_data_dir = os.path.abspath(paths.get_agent_data_dir(agent_id))
        act = (action or "add").strip().lower()

        candidate_abs = None
        candidate_portable = None
        if candidate_path:
            c_strip = candidate_path.strip()
            if not os.path.isabs(os.path.expanduser(c_strip)):
                # Relative path resolved against ~/Documents (standard agent workdir)
                candidate_abs = os.path.abspath(os.path.join(os.path.expanduser("~/Documents"), c_strip))
            else:
                candidate_abs = os.path.abspath(os.path.expanduser(c_strip))
            candidate_portable = to_portable_path(candidate_abs)

        success = True
        msg = ""

        if act == "remove":
            if not candidate_portable:
                return False, "Error: Missing path parameter to remove.", [], existing
            found = False
            new_existing = []
            for t in existing:
                if t["path"] == candidate_portable or from_portable_path(t["path"]) == candidate_abs:
                    found = True
                else:
                    new_existing.append(t)
            existing = new_existing
            msg = f"Path '{candidate_portable}' was removed from backup targets." if found else f"Path '{candidate_path}' was not found in backup targets."
            success = found

        elif act == "list":
            msg = "Backup targets verified."
            success = True

        elif act == "add":
            if not candidate_path:
                return False, "Error: Missing required path parameter for action='add'.", [], existing

            is_inside_agent_dir = (candidate_abs == agent_data_dir or candidate_abs.startswith(agent_data_dir + os.sep))
            if not is_inside_agent_dir and not is_safe_external_backup_path(candidate_abs):
                msg = f"Cannot flag '{candidate_path}': Path is protected or unsafe."
                success = False
            elif not os.path.exists(candidate_abs):
                msg = f"Cannot flag '{candidate_path}': Path does not exist on filesystem."
                success = False
            else:
                cand_type = "directory" if os.path.isdir(candidate_abs) else "file"
                existing.append({
                    "path": candidate_portable,
                    "type": cand_type,
                    "added_at": datetime.now().isoformat()
                })
                msg = f"Path '{candidate_portable}' ({cand_type}) flagged for backup."
                success = True

        else:
            return False, f"Unknown action: '{action}'. Expected 'add', 'remove', or 'list'.", [], existing

        # --- Verification and Pruning Pass ---
        # 1. Existence check ("missing")
        surviving_step1 = []
        for item in existing:
            abs_p = from_portable_path(item["path"])
            if not os.path.exists(abs_p):
                removals.append({
                    "path": item["path"],
                    "reason": "missing",
                    "detail": f"Path no longer exists on filesystem ('{abs_p}')"
                })
            else:
                item["type"] = "directory" if os.path.isdir(abs_p) else "file"
                surviving_step1.append(item)

        # 2. Self-containment check (inside agent's stateful data directory)
        surviving_step2 = []
        for item in surviving_step1:
            abs_p = from_portable_path(item["path"])
            if abs_p == agent_data_dir or abs_p.startswith(agent_data_dir + os.sep):
                removals.append({
                    "path": item["path"],
                    "reason": "redundant",
                    "detail": "Path is inside agent state directory, which is already backed up automatically"
                })
            else:
                surviving_step2.append(item)

        # 3. Deduplicate exact paths
        surviving_step3 = []
        seen_abs = set()
        for item in surviving_step2:
            abs_p = from_portable_path(item["path"])
            if abs_p in seen_abs:
                removals.append({
                    "path": item["path"],
                    "reason": "redundant",
                    "detail": "Duplicate path already flagged"
                })
            else:
                seen_abs.add(abs_p)
                surviving_step3.append(item)

        # 4. Subsumption within flagged directories ("redundant")
        # Identify directories and sort by path length ascending so parents precede children
        dir_entries = [t for t in surviving_step3 if t["type"] == "directory"]
        dir_entries.sort(key=lambda d: len(from_portable_path(d["path"])))

        redundant_dirs = set()
        for i in range(len(dir_entries)):
            parent_abs = from_portable_path(dir_entries[i]["path"])
            if dir_entries[i]["path"] in redundant_dirs:
                continue
            for j in range(i + 1, len(dir_entries)):
                child_abs = from_portable_path(dir_entries[j]["path"])
                if child_abs.startswith(parent_abs + os.sep):
                    redundant_dirs.add(dir_entries[j]["path"])
                    removals.append({
                        "path": dir_entries[j]["path"],
                        "reason": "redundant",
                        "detail": f"Subsumed by flagged parent directory '{dir_entries[i]['path']}'"
                    })

        active_dirs = [d for d in dir_entries if d["path"] not in redundant_dirs]

        final_targets = []
        for item in surviving_step3:
            if item["type"] == "directory":
                if item["path"] not in redundant_dirs:
                    final_targets.append(item)
            else:
                f_abs = from_portable_path(item["path"])
                subsumed_by = None
                for d in active_dirs:
                    d_abs = from_portable_path(d["path"])
                    if f_abs.startswith(d_abs + os.sep):
                        subsumed_by = d["path"]
                        break
                if subsumed_by:
                    removals.append({
                        "path": item["path"],
                        "reason": "redundant",
                        "detail": f"Subsumed by flagged directory '{subsumed_by}'"
                    })
                else:
                    final_targets.append(item)

        # If candidate path itself was pruned during verification, update message accordingly
        if act == "add" and candidate_portable:
            for r in removals:
                if r["path"] == candidate_portable:
                    if r["reason"] == "redundant":
                        msg = f"Path '{candidate_portable}' is redundant ({r['detail']}) and was not added."
                        success = True
                    elif r["reason"] == "missing":
                        msg = f"Path '{candidate_portable}' is missing and was not added."
                        success = False
                    break

        save_backup_targets(agent_id, final_targets)
        return success, msg, removals, final_targets


def get_default_backup_location() -> str:
    """Returns the expanded absolute path for the configured backup location."""
    config = ConfigManager()
    loc = config.get("backup-location", "~/Documents/OpenAmity/Backups")
    return os.path.expanduser(loc.strip())


def sanitize_agent_name(name: str) -> str:
    """Sanitizes an agent name for safe use in filenames."""
    if not name:
        return "Agent"
    # Replace illegal filesystem characters and path separators with underscores
    sanitized = re.sub(r'[\\/*?:"<>|\r\n\t]+', '_', name).strip()
    return sanitized if sanitized else "Agent"


def get_backup_filename(agent_name: str, datestamp: Optional[str] = None) -> str:
    """Generates a standard .oaa backup filename: <AgentName>-<datestamp>.oaa"""
    safe_name = sanitize_agent_name(agent_name)
    if not datestamp:
        datestamp = datetime.now().strftime("%Y-%m-%d")
    return f"{safe_name}-{datestamp}.oaa"


def _stream_file_to_zip(
    zip_file: zipfile.ZipFile,
    file_path: str,
    arcname: str,
    cancel_event: Optional[threading.Event] = None,
    chunk_size: int = 65536
) -> str:
    """
    Streams a file from disk into a ZipFile archive in chunks,
    computing its SHA-256 checksum incrementally without buffering the entire file into RAM.
    Selects ZIP_STORED for precompressed extensions, ZIP_DEFLATED otherwise.
    Preserves POSIX file permissions and mtime.
    Returns the SHA-256 hex digest.
    """
    ext = os.path.splitext(file_path)[1].lower()
    compress_type = zipfile.ZIP_STORED if ext in PRECOMPRESSED_EXTENSIONS else zipfile.ZIP_DEFLATED

    st = os.stat(file_path)
    mtime_tuple = datetime.fromtimestamp(st.st_mtime).timetuple()[:6]
    zinfo = zipfile.ZipInfo(arcname, date_time=mtime_tuple)
    zinfo.compress_type = compress_type
    zinfo.external_attr = (st.st_mode & 0xFFFF) << 16  # Preserve POSIX file permissions

    hasher = hashlib.sha256()
    with open(file_path, "rb") as src_f:
        with zip_file.open(zinfo, mode="w") as dst_z:
            while True:
                if cancel_event and cancel_event.is_set():
                    raise InterruptedError("Backup cancelled by request.")
                chunk = src_f.read(chunk_size)
                if not chunk:
                    break
                hasher.update(chunk)
                dst_z.write(chunk)
    return hasher.hexdigest()


def reap_stale_backup_artifacts(directories: Optional[List[str]] = None, max_age_hours: float = 24.0) -> int:
    """
    Reaps stale temporary backup files (.tmp_* and .snap_*) older than max_age_hours.
    """
    if directories is None:
        directories = [get_default_backup_location()]
    now = time.time()
    max_age_sec = max_age_hours * 3600.0
    reaped_count = 0
    for d in directories:
        if not d or not os.path.exists(d):
            continue
        try:
            for entry in os.scandir(d):
                if entry.is_file() and (".tmp_" in entry.name or ".snap_" in entry.name):
                    try:
                        st = entry.stat()
                        if (now - st.st_mtime) > max_age_sec:
                            os.remove(entry.path)
                            reaped_count += 1
                            logging.info(f"BackupManager: Reaped stale backup artifact '{entry.path}'")
                    except Exception as e:
                        logging.debug(f"BackupManager: Failed to reap {entry.path}: {e}")
        except Exception as e:
            logging.debug(f"BackupManager: Error scanning directory {d} for stale artifacts: {e}")
    return reaped_count


class BackupTask:
    def __init__(
        self,
        task_id: str,
        target: str,
        agent_id: Optional[str],
        destination_dir: str,
        call_id: Optional[str] = None
    ):
        self.task_id = task_id
        self.target = target
        self.agent_id = agent_id
        self.destination_dir = destination_dir
        self.call_id = call_id
        self.status = "in_progress"  # "in_progress", "completed", "failed", "cancelled"
        self.start_time = time.time()
        self.end_time: Optional[float] = None
        self.current_file: str = "Initializing..."
        self.current_file_index: int = 0
        self.total_files: int = 0
        self.percent: float = 0.0
        self.created_paths: List[str] = []
        self.error: Optional[str] = None
        self.cancel_event = threading.Event()
        self.thread: Optional[threading.Thread] = None

    def cancel(self):
        self.cancel_event.set()
        self.status = "cancelled"
        self.end_time = time.time()

    def is_active(self) -> bool:
        return self.status == "in_progress" and self.thread is not None and self.thread.is_alive()

    def get_elapsed_seconds(self) -> float:
        end = self.end_time if self.end_time else time.time()
        return max(0.0, end - self.start_time)

    def to_status_summary(self) -> str:
        elapsed = self.get_elapsed_seconds()
        if self.status == "in_progress":
            file_info = f" ({self.current_file_index}/{self.total_files})" if self.total_files > 0 else ""
            return (
                f"Backup Task '{self.task_id}' is IN PROGRESS:\n"
                f"- Target: '{self.target}'\n"
                f"- Elapsed Time: {elapsed:.1f}s\n"
                f"- Progress: {self.percent:.1f}%{file_info}\n"
                f"- Current File: {self.current_file}\n"
                f"- Destination: {self.destination_dir}"
            )
        elif self.status == "completed":
            lines = [
                f"Backup Task '{self.task_id}' is COMPLETED:",
                f"- Target: '{self.target}'",
                f"- Elapsed Time: {elapsed:.1f}s",
                f"- Total Files Backed Up: {self.total_files}",
                "- Created Archive(s):"
            ]
            for p in self.created_paths:
                sz = format_bytes(os.path.getsize(p)) if os.path.exists(p) else "0 B"
                lines.append(f"  • {os.path.basename(p)} ({sz}) -> {p}")
            return "\n".join(lines)
        elif self.status == "cancelled":
            return (
                f"Backup Task '{self.task_id}' was TERMINATED / CANCELLED.\n"
                f"- Elapsed Time before cancel: {elapsed:.1f}s\n"
                f"- Temporary files have been cleaned up."
            )
        elif self.status == "failed":
            return (
                f"Backup Task '{self.task_id}' FAILED:\n"
                f"- Target: '{self.target}'\n"
                f"- Elapsed Time: {elapsed:.1f}s\n"
                f"- Error: {self.error}"
            )
        return f"Backup Task '{self.task_id}' status: {self.status}"


class BackupTaskManager:
    """Thread-safe manager for tracking background backup tasks."""
    _instance = None
    _lock = threading.RLock()

    def __init__(self):
        self._tasks: Dict[str, BackupTask] = {}
        self._task_counter = 0

    @classmethod
    def get_instance(cls) -> "BackupTaskManager":
        with cls._lock:
            if cls._instance is None:
                cls._instance = cls()
            return cls._instance

    def create_task(
        self,
        target: str,
        agent_id: Optional[str],
        destination_dir: str,
        call_id: Optional[str] = None
    ) -> BackupTask:
        with self._lock:
            self._task_counter += 1
            task_id = f"backup_{self._task_counter}"
            task = BackupTask(
                task_id=task_id,
                target=target,
                agent_id=agent_id,
                destination_dir=destination_dir,
                call_id=call_id
            )
            self._tasks[task_id] = task
            return task

    def get_task(self, task_id: Optional[str] = None) -> Optional[BackupTask]:
        with self._lock:
            if task_id:
                return self._tasks.get(task_id)
            if not self._tasks:
                return None
            return list(self._tasks.values())[-1]

    def get_active_task(self) -> Optional[BackupTask]:
        with self._lock:
            for task in reversed(list(self._tasks.values())):
                if task.is_active():
                    return task
            return None

    def list_tasks(self) -> List[BackupTask]:
        with self._lock:
            return list(self._tasks.values())


def _is_sqlite_db_file(filename: str) -> bool:
    """Returns True for any SQLite database filename (*.db, *.sqlite, *.sqlite3, etc.)."""
    if not filename:
        return False
    low = filename.lower()
    if any(low.endswith(sfx) for sfx in EXCLUDED_FILE_SUFFIXES):
        return False
    return bool(_SQLITE_DB_PATTERN.search(low))


def _should_exclude_dir(dir_name: str, rel_parent: str) -> bool:
    """Returns True if `dir_name` under `rel_parent` must be pruned from .oaa backups."""
    if dir_name in EXCLUDED_DIR_NAMES:
        return True
    if dir_name.startswith((".staging_", ".rollback_")):
        return True
    norm_parent = rel_parent.replace(os.sep, "/").strip("/")
    if norm_parent == "engrams" or norm_parent.startswith("engrams/"):
        if dir_name in EXCLUDED_ENGRAM_DIR_NAMES:
            return True
    return False


def _compute_engram_dir_digest(engram_dir: str) -> str:
    """Computes a deterministic SHA-256 digest over an Engram directory's packable files."""
    hasher = hashlib.sha256()
    abs_root = os.path.abspath(engram_dir)
    if not os.path.isdir(abs_root):
        return ""
    rel_files: List[Tuple[str, str]] = []
    for root, dirs, files in os.walk(abs_root, followlinks=False):
        dirs[:] = sorted(
            d for d in dirs
            if d not in EXCLUDED_ENGRAM_DIR_NAMES and not d.startswith((".staging_", ".rollback_"))
        )
        for fname in sorted(files):
            if fname == ".DS_Store" or fname.endswith((".pyc", ".pyo")):
                continue
            full_p = os.path.join(root, fname)
            if os.path.islink(full_p) or not os.path.isfile(full_p):
                continue
            rel = os.path.relpath(full_p, abs_root).replace(os.sep, "/")
            rel_files.append((rel, full_p))
    rel_files.sort(key=lambda item: item[0])
    for rel, full_p in rel_files:
        f_hasher = hashlib.sha256()
        with open(full_p, "rb") as fh:
            while True:
                chunk = fh.read(65536)
                if not chunk:
                    break
                f_hasher.update(chunk)
        hasher.update(f"{f_hasher.hexdigest()}  {rel}\n".encode("utf-8"))
    return hasher.hexdigest()


def _collect_bundled_tier2_engrams(
    agent_dir: str,
    file_hashes: Dict[str, str],
) -> List[Dict[str, Any]]:
    """Collects structured metadata for bundled Tier 2 Engrams inside `<agent_dir>/engrams/`."""
    engrams_root = os.path.join(agent_dir, "engrams")
    if not os.path.isdir(engrams_root):
        return []
    from core.oap_archive import validate_manifest_dict

    bundled: List[Dict[str, Any]] = []
    for entry in sorted(os.scandir(engrams_root), key=lambda e: e.name):
        if not entry.is_dir(follow_symlinks=False):
            continue
        if _should_exclude_dir(entry.name, "engrams"):
            continue
        if entry.name == ".rollback":
            continue
        manifest_path = os.path.join(entry.path, "manifest.json")
        if not os.path.isfile(manifest_path):
            continue
        try:
            with open(manifest_path, "r", encoding="utf-8") as mf:
                manifest = json.load(mf)
        except Exception as exc:
            raise RuntimeError(
                f"Cannot bundle Tier 2 Engram '{entry.name}': corrupt manifest.json ({exc})"
            ) from exc
        ok, errs = validate_manifest_dict(manifest)
        if not ok:
            raise RuntimeError(
                f"Cannot bundle Tier 2 Engram '{entry.name}': invalid manifest.json ({'; '.join(errs)})"
            )
        if manifest["engram_id"] != entry.name:
            raise RuntimeError(
                f"Cannot bundle Tier 2 Engram '{entry.name}': directory name does not match "
                f"manifest engram_id '{manifest['engram_id']}'"
            )
        pillars_dict = manifest.get("pillars") or {}
        active_pillars = sorted(p for p, eps in pillars_dict.items() if eps)
        bundled.append({
            "engram_id": manifest["engram_id"],
            "version": str(manifest.get("version", "")),
            "trust_tier": str(manifest.get("trust_tier", "agent_private")),
            "pillars": active_pillars,
            "required_capabilities": list(manifest.get("required_capabilities", [])),
            "manifest_sha256": file_hashes.get(f"engrams/{entry.name}/manifest.json", ""),
        })
    return bundled


def _collect_required_tier1_engrams(
    agent_id: str,
    agent_dir: str,
    bundled_tier2_ids: Optional[set] = None,
) -> List[Dict[str, Any]]:
    """Queries EngramManager for active Tier 1 dependencies opted into by `agent_id`."""
    from core.engram_manager import EngramManager
    from core.runtime_governance import EngramTier

    bundled_ids = bundled_tier2_ids or set()
    state_path = os.path.join(agent_dir, "engrams", "engram_state.json")
    tier1_opt_in: List[str] = []
    disabled: set = set()
    if os.path.isfile(state_path):
        try:
            with open(state_path, "r", encoding="utf-8") as sf:
                state_data = json.load(sf)
            if isinstance(state_data, dict):
                tier1_opt_in = [str(x) for x in state_data.get("tier1_opt_in", []) if isinstance(x, str)]
                disabled = {str(x) for x in state_data.get("disabled_engrams", []) if isinstance(x, str)}
        except Exception:
            pass

    if not tier1_opt_in:
        return []

    em = EngramManager(auto_reap=False)
    t1_map = em.discover_tier(EngramTier.HOST_SHARED)
    required: List[Dict[str, Any]] = []
    for eid in sorted(set(tier1_opt_in)):
        if eid in disabled or eid in bundled_ids:
            continue
        t1_entry = t1_map.get(eid)
        if t1_entry is None:
            continue
        t1_path, t1_manifest = t1_entry
        required.append({
            "engram_id": eid,
            "version": str(t1_manifest.get("version", "")),
            "tier": 1,
            "sha256": _compute_engram_dir_digest(t1_path),
        })
    return required


def _evaluate_tier1_dependencies(
    required_engrams: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Checks Manifest v4 `required_engrams` against local Tier 1 packages without mutating Tier 1."""
    if not required_engrams:
        return []
    from core.engram_manager import EngramManager
    from core.runtime_governance import EngramTier

    em = EngramManager(auto_reap=False)
    local_t1 = em.discover_tier(EngramTier.HOST_SHARED)
    warnings: List[Dict[str, Any]] = []

    for req in required_engrams:
        if not isinstance(req, dict):
            continue
        eid = str(req.get("engram_id", "")).strip()
        if not eid:
            continue
        req_ver = str(req.get("version", "")).strip()
        req_sha = str(req.get("sha256", "")).strip()

        local_entry = local_t1.get(eid)
        if local_entry is None:
            warnings.append({
                "engram_id": eid,
                "required_version": req_ver,
                "installed_version": None,
                "tier": 1,
                "status": "missing",
                "message": (
                    f"Required Tier 1 Engram '{eid}' (v{req_ver or '?'}) is not installed in host packages/."
                ),
            })
            continue

        local_path, local_manifest = local_entry
        inst_ver = str(local_manifest.get("version", "")).strip()
        if req_ver and inst_ver != req_ver:
            warnings.append({
                "engram_id": eid,
                "required_version": req_ver,
                "installed_version": inst_ver,
                "tier": 1,
                "status": "version_mismatch",
                "message": (
                    f"Tier 1 Engram '{eid}' version mismatch: snapshot requires v{req_ver}, "
                    f"host has v{inst_ver}."
                ),
            })
        elif req_sha:
            local_sha = _compute_engram_dir_digest(local_path)
            if local_sha and local_sha != req_sha:
                warnings.append({
                    "engram_id": eid,
                    "required_version": req_ver,
                    "installed_version": inst_ver,
                    "tier": 1,
                    "status": "checksum_mismatch",
                    "message": (
                        f"Tier 1 Engram '{eid}' (v{inst_ver}) content hash differs from snapshot."
                    ),
                })

    return warnings


def build_restore_waking_notification(restore_warnings: List[Dict[str, Any]]) -> str:
    """Formats a concise 1-line waking `[SYSTEM_NOTIFICATION]` listing offline/mismatched Tier 1 Engrams."""
    if not restore_warnings:
        return ""
    parts = []
    for w in restore_warnings:
        eid = w.get("engram_id", "unknown")
        status = w.get("status", "missing")
        req_ver = w.get("required_version") or "?"
        inst_ver = w.get("installed_version")
        if status == "missing":
            parts.append(f"{eid} (v{req_ver} missing)")
        elif status == "version_mismatch":
            parts.append(f"{eid} (v{req_ver} required, v{inst_ver or '?'} installed)")
        else:
            parts.append(f"{eid} ({status})")
    summary = ", ".join(parts)
    return (
        f"[SYSTEM_NOTIFICATION] Restored from backup; offline/mismatched Tier 1 Engrams unavailable: "
        f"{summary}. Do not assume these capabilities are active until reinstalled."
    )


def enqueue_pending_system_notification(
    agent_id: str,
    message: str,
    *,
    notification_type: str = "system_notification",
    metadata: Optional[Dict[str, Any]] = None,
) -> bool:
    """Atomically appends a waking `[SYSTEM_NOTIFICATION]` to `pending_system_notifications.json`."""
    if not agent_id or not isinstance(message, str) or not message.strip():
        return False
    try:
        from core.state_barrier import state_barrier
        agent_dir = paths.get_agent_data_dir(agent_id)
        os.makedirs(agent_dir, exist_ok=True)
        notif_path = os.path.join(agent_dir, PENDING_WAKING_NOTIFICATIONS_FILE)
        entry: Dict[str, Any] = {
            "type": str(notification_type or "system_notification"),
            "created_at": datetime.now().isoformat(),
            "message": message.strip(),
        }
        if isinstance(metadata, dict) and metadata:
            entry["diagnostics"] = dict(metadata)
        with state_barrier(agent_dir):
            existing_items: List[Any] = []
            if os.path.isfile(notif_path):
                try:
                    with open(notif_path, "r", encoding="utf-8") as nf:
                        raw = json.load(nf)
                    if isinstance(raw, dict) and isinstance(raw.get("notifications"), list):
                        existing_items = list(raw["notifications"])
                except Exception:
                    existing_items = []
            existing_items.append(entry)
            payload = {
                "version": 1,
                "notifications": existing_items,
            }
            atomic_json_write(notif_path, payload)
        return True
    except Exception as exc:
        logging.debug(f"BackupManager: Failed enqueueing pending notification for '{agent_id}': {exc}")
        return False


def consume_pending_system_notifications(agent_id: str) -> List[str]:
    """Reads and clears any queued waking `[SYSTEM_NOTIFICATION]` messages for `agent_id`."""
    if not agent_id:
        return []
    try:
        from core.state_barrier import state_barrier
        agent_dir = paths.get_agent_data_dir(agent_id)
        notif_path = os.path.join(agent_dir, PENDING_WAKING_NOTIFICATIONS_FILE)
        if not os.path.isfile(notif_path):
            return []
        with state_barrier(agent_dir):
            if not os.path.isfile(notif_path):
                return []
            with open(notif_path, "r", encoding="utf-8") as nf:
                payload = json.load(nf)
            try:
                os.remove(notif_path)
            except OSError:
                pass
        items = payload.get("notifications", []) if isinstance(payload, dict) else []
        messages: List[str] = []
        for entry in items:
            if isinstance(entry, dict) and isinstance(entry.get("message"), str) and entry["message"].strip():
                messages.append(entry["message"].strip())
            elif isinstance(entry, str) and entry.strip():
                messages.append(entry.strip())
        return messages
    except Exception as exc:
        logging.debug(f"BackupManager: Failed consuming pending notifications for '{agent_id}': {exc}")
        return []


def _verify_staged_tier2_engrams(
    actual_root: str,
    manifest_data: Optional[Dict[str, Any]],
    restored_settings: Optional[Dict[str, Any]],
) -> Tuple[bool, str, int]:
    """Fail-closed canary verification of bundled Tier 2 Engrams inside a staged restore directory.

    Validates:
      - `bundled_tier2_engrams` presence, version, and `manifest_sha256` parity
      - Every subdirectory under `engrams/` has a valid `manifest.json` v1 matching its directory name
      - No symlinks inside `engrams/`
      - No shadowing of `system_protected: true` Tier 0 Engrams
      - Internal `CHECKSUMS.sha256` verification when present
      - `RuntimeGovernanceGuard.validate_capabilities()` against the agent's capability ceiling
      - Isolated entrypoint/preset smoke validation (`_smoke_validate_engram_dir`, zero sys.modules leak)
    """
    from core.engram_manager import EngramManager, _smoke_validate_engram_dir
    from core.oap_archive import (
        compute_file_sha256,
        parse_checksums,
        validate_manifest_dict,
    )
    from core.runtime_governance import EngramTier, RuntimeGovernanceGuard

    engrams_root = os.path.join(actual_root, "engrams")
    declared_bundled = []
    if isinstance(manifest_data, dict):
        raw_bundled = manifest_data.get("bundled_tier2_engrams")
        if raw_bundled is not None:
            if not isinstance(raw_bundled, list):
                return False, "Invalid bundled_tier2_engrams field in _snapshot_manifest.json", 0
            declared_bundled = raw_bundled

    if not os.path.isdir(engrams_root):
        if declared_bundled:
            missing_ids = [str(b.get("engram_id", "?")) for b in declared_bundled if isinstance(b, dict)]
            return False, f"Bundled Tier 2 Engrams missing from archive: {', '.join(missing_ids)}", 0
        return True, "", 0

    em = EngramManager(auto_reap=False)
    t0_map = em.discover_tier(EngramTier.SYSTEM)
    governance = RuntimeGovernanceGuard()
    agent_uid = ""
    if isinstance(restored_settings, dict):
        agent_uid = str(restored_settings.get("core", {}).get("agent", {}).get("uid", "") or "")
    agent_ref = agent_uid or (
        str(manifest_data.get("agent_id", "restored_agent"))
        if isinstance(manifest_data, dict)
        else "restored_agent"
    )

    discovered_dirs: Dict[str, str] = {}
    for entry in sorted(os.scandir(engrams_root), key=lambda e: e.name):
        if entry.is_symlink():
            return False, f"Symlink not allowed inside bundled Tier 2 engrams/: {entry.name}", 0
        if not entry.is_dir(follow_symlinks=False):
            continue
        if entry.name.startswith((".staging_", ".rollback_")) or entry.name in EXCLUDED_ENGRAM_DIR_NAMES:
            return False, f"Disallowed staging/cache directory inside bundled Tier 2 engrams/: {entry.name}", 0
        if entry.name == ".rollback":
            # Step 15: .rollback/<engram_id>/ snapshots travel with .oaa v4; verify symlink-free & valid manifests
            for rb_root, rb_dirs, rb_files in os.walk(entry.path, followlinks=False):
                for d in rb_dirs:
                    if os.path.islink(os.path.join(rb_root, d)):
                        return False, f"Symlink directory forbidden inside Tier 2 engrams/.rollback/: {d}", 0
                for f in rb_files:
                    if os.path.islink(os.path.join(rb_root, f)):
                        return False, f"Symlink file forbidden inside Tier 2 engrams/.rollback/: {f}", 0
            for rb_entry in sorted(os.scandir(entry.path), key=lambda e: e.name):
                if not rb_entry.is_dir(follow_symlinks=False):
                    continue
                rb_manifest_path = os.path.join(rb_entry.path, "manifest.json")
                if os.path.isfile(rb_manifest_path):
                    try:
                        with open(rb_manifest_path, "r", encoding="utf-8") as mf:
                            rb_manifest = json.load(mf)
                        ok_rb, rb_errs = validate_manifest_dict(rb_manifest)
                        if not ok_rb:
                            return (
                                False,
                                f"Bundled rollback Tier 2 Engram '{rb_entry.name}' failed manifest.json validation: {'; '.join(rb_errs)}",
                                0,
                            )
                    except Exception as rb_exc:
                        return False, f"Bundled rollback Tier 2 Engram '{rb_entry.name}' has corrupt manifest.json: {rb_exc}", 0
            continue
        discovered_dirs[entry.name] = entry.path

    # Verify every declared bundled Tier 2 Engram exists
    declared_by_id: Dict[str, Dict[str, Any]] = {}
    for b in declared_bundled:
        if not isinstance(b, dict) or not b.get("engram_id"):
            return False, "Malformed bundled_tier2_engrams entry in _snapshot_manifest.json", 0
        eid = str(b["engram_id"])
        declared_by_id[eid] = b
        if eid not in discovered_dirs:
            return False, f"Bundled Tier 2 Engram '{eid}' declared in manifest is missing from engrams/", 0

    verified_count = 0
    for eid, eng_path in sorted(discovered_dirs.items()):
        # Ensure no symlinks anywhere under the Tier 2 Engram directory
        for root, dirs, files in os.walk(eng_path, followlinks=False):
            for d in dirs:
                if os.path.islink(os.path.join(root, d)):
                    return False, f"Symlink directory forbidden inside Tier 2 Engram '{eid}': {d}", verified_count
            for f in files:
                if os.path.islink(os.path.join(root, f)):
                    return False, f"Symlink file forbidden inside Tier 2 Engram '{eid}': {f}", verified_count

        manifest_path = os.path.join(eng_path, "manifest.json")
        if not os.path.isfile(manifest_path):
            return False, f"Bundled Tier 2 Engram '{eid}' is missing manifest.json", verified_count

        try:
            with open(manifest_path, "r", encoding="utf-8") as mf:
                eng_manifest = json.load(mf)
        except Exception as exc:
            return False, f"Bundled Tier 2 Engram '{eid}' has corrupt manifest.json: {exc}", verified_count

        ok_m, m_errs = validate_manifest_dict(eng_manifest)
        if not ok_m:
            return (
                False,
                f"Bundled Tier 2 Engram '{eid}' failed manifest.json v1 validation: {'; '.join(m_errs)}",
                verified_count,
            )

        if eng_manifest["engram_id"] != eid:
            return (
                False,
                f"Bundled Tier 2 Engram directory '{eid}' does not match manifest engram_id "
                f"'{eng_manifest['engram_id']}'",
                verified_count,
            )

        # Reject shadowing system_protected Tier 0 Engrams
        if eid in t0_map and bool(t0_map[eid][1].get("system_protected", False)):
            return (
                False,
                f"Bundled Tier 2 Engram '{eid}' attempts to shadow system_protected Tier 0 Engram",
                verified_count,
            )

        # Verify metadata matches bundled_tier2_engrams when declared
        if eid in declared_by_id:
            decl = declared_by_id[eid]
            if decl.get("version") and str(eng_manifest.get("version")) != str(decl.get("version")):
                return (
                    False,
                    f"Bundled Tier 2 Engram '{eid}' version mismatch "
                    f"(manifest={eng_manifest.get('version')}, snapshot={decl.get('version')})",
                    verified_count,
                )
            if decl.get("manifest_sha256"):
                actual_m_sha = compute_file_sha256(manifest_path)
                if actual_m_sha != decl["manifest_sha256"]:
                    return (
                        False,
                        f"Bundled Tier 2 Engram '{eid}' manifest.json SHA-256 mismatch",
                        verified_count,
                    )

        # Verify internal CHECKSUMS.sha256 if present
        checksums_path = os.path.join(eng_path, "CHECKSUMS.sha256")
        if os.path.isfile(checksums_path):
            try:
                with open(checksums_path, "r", encoding="utf-8") as cf:
                    expected_cs = parse_checksums(cf.read())
                for rel_p, exp_sha in expected_cs.items():
                    target_f = os.path.realpath(os.path.join(eng_path, *rel_p.split("/")))
                    if not target_f.startswith(os.path.realpath(eng_path) + os.sep) or not os.path.isfile(target_f):
                        return (
                            False,
                            f"Tier 2 Engram '{eid}' missing file listed in CHECKSUMS.sha256: {rel_p}",
                            verified_count,
                        )
                    if compute_file_sha256(target_f) != exp_sha:
                        return (
                            False,
                            f"Tier 2 Engram '{eid}' CHECKSUMS.sha256 mismatch for '{rel_p}'",
                            verified_count,
                        )
            except Exception as cs_exc:
                return (
                    False,
                    f"Tier 2 Engram '{eid}' failed CHECKSUMS.sha256 verification: {cs_exc}",
                    verified_count,
                )

        # Validate declared capabilities against RuntimeGovernanceGuard
        cap_res = governance.validate_capabilities(
            agent_ref,
            eng_manifest.get("required_capabilities", []),
            settings_manager=restored_settings,
            tier=EngramTier.AGENT_PRIVATE,
        )
        if not cap_res.allowed:
            return (
                False,
                f"Bundled Tier 2 Engram '{eid}' violates capability policy: {cap_res.reason}",
                verified_count,
            )

        # Canary smoke-validate entrypoints / preset JSON in throwaway namespace
        try:
            _smoke_validate_engram_dir(eng_path, eng_manifest)
        except Exception as smoke_exc:
            return (
                False,
                f"Bundled Tier 2 Engram '{eid}' failed canary validation: {smoke_exc}",
                verified_count,
            )

        verified_count += 1

    return True, "", verified_count


def create_agent_backup(agent_id, destination_dir=None, agent_manager=None,
                        progress_callback=None, cancel_event=None):
    """Capture coherent participating state under barrier; archive outside it."""
    from core.state_barrier import state_barrier
    source = paths.get_agent_data_dir(agent_id)
    if not os.path.isdir(source):
        raise FileNotFoundError(f"Agent data directory not found: {source}")
    with tempfile.TemporaryDirectory(prefix="openamity_snapshot_stage_") as temporary:
        stage = os.path.join(temporary, "state")
        os.makedirs(stage)
        with state_barrier(source):
            for directory, dirs, files in os.walk(source):
                relative = os.path.relpath(directory, source)
                rel_norm = "" if relative == "." else relative
                dirs[:] = [d for d in dirs if not _should_exclude_dir(d, rel_norm)]
                target = os.path.join(stage, relative)
                os.makedirs(target, exist_ok=True)
                for name in files:
                    if cancel_event and cancel_event.is_set():
                        raise InterruptedError("Backup cancelled during capture")
                    if name in EXCLUDED_FILE_NAMES or name.endswith(tuple(EXCLUDED_FILE_SUFFIXES)) or name.endswith(".lock"):
                        continue
                    original = os.path.join(directory, name)
                    if os.path.islink(original):
                        if not os.path.exists(original):
                            continue
                        raise RuntimeError(f"State symlink requires explicit policy: {original}")
                    if not os.path.isfile(original):
                        continue
                    copied = os.path.join(target, name)
                    if _is_sqlite_db_file(name):
                        try:
                            with contextlib.closing(sqlite3.connect(f"file:{os.path.abspath(original)}?mode=ro", uri=True, timeout=10)) as src:
                                with contextlib.closing(sqlite3.connect(copied)) as dst:
                                    src.backup(dst)
                                    if dst.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
                                        raise RuntimeError(f"Snapshot database integrity failed: {original}")
                        except sqlite3.Error as exc:
                            raise RuntimeError(f"Snapshot failure on database {name}: {exc}") from exc
                    else:
                        with open(original, "rb") as src, open(copied, "wb") as dst:
                            while True:
                                if cancel_event and cancel_event.is_set():
                                    raise InterruptedError("Backup cancelled during capture")
                                chunk = src.read(1024 * 1024)
                                if not chunk:
                                    break
                                dst.write(chunk)
                        shutil.copystat(original, copied)
            capture = {"barrier": "cooperative-state-v1", "captured_at": datetime.now().isoformat(),
                       "external_writers": "must be quiesced; not covered"}
            atomic_json_write(os.path.join(stage, "_state_capture.json"), capture)
        return _create_agent_backup_from_source(agent_id, destination_dir, agent_manager,
                                               progress_callback, cancel_event, source_dir=stage)


def _create_agent_backup_from_source(
    agent_id: str,
    destination_dir: Optional[str] = None,
    agent_manager: Optional[Any] = None,
    progress_callback: Optional[Any] = None,
    cancel_event: Optional[threading.Event] = None,
    source_dir: Optional[str] = None
) -> str:
    """
    Creates a single compressed .oaa snapshot of an entire agent directory.

    Args:
        agent_id: The ID of the agent to backup.
        destination_dir: Optional custom destination directory. Defaults to configured location.
        agent_manager: Optional AgentManager instance.
        progress_callback: Optional callback receiving (filename: str, current_file_index: int, total_files: int)
        cancel_event: Optional threading.Event to cooperatively abort backup execution.

    Returns:
        The absolute path to the created .oaa backup file.
    """
    if cancel_event and cancel_event.is_set():
        raise InterruptedError("Backup cancelled by request.")

    agent_dir = source_dir or paths.get_agent_data_dir(agent_id)
    if not os.path.exists(agent_dir):
        raise FileNotFoundError(f"Agent data directory not found for agent '{agent_id}' at {agent_dir}")

    # Determine agent name
    agent_name = "Agent"
    if agent_manager and hasattr(agent_manager, 'get_agent_name'):
        agent_name = agent_manager.get_agent_name(agent_id)
    else:
        try:
            settings = SettingsManager(agent_id=agent_id)
            agent_name = settings.get("core.agent.name", agent_id)
        except Exception:
            agent_name = agent_id

    # Resolve destination directory
    dest_dir = destination_dir or get_default_backup_location()
    dest_dir = os.path.expanduser(dest_dir.strip())
    os.makedirs(dest_dir, exist_ok=True)

    # Clean up any stale staging artifacts from previous interrupted runs
    reap_stale_backup_artifacts([dest_dir, agent_dir])

    filename = get_backup_filename(agent_name)
    backup_path = os.path.join(dest_dir, filename)

    logging.info(f"BackupManager: Creating backup for agent '{agent_name}' ({agent_id}) at {backup_path}...")

    # Synchronize and clean backup targets before archiving
    sync_and_clean_backup_targets(agent_id, action="list")
    backup_targets = load_backup_targets(agent_id)

    eligible_internal_files = []
    for root, dirs, files in os.walk(agent_dir):
        if cancel_event and cancel_event.is_set():
            raise InterruptedError("Backup cancelled by request.")

        rel_parent = os.path.relpath(root, agent_dir)
        rel_norm = "" if rel_parent == "." else rel_parent
        # Prune excluded directories in-place so os.walk does not traverse them
        dirs[:] = [d for d in dirs if not _should_exclude_dir(d, rel_norm)]

        for file in files:
            if file in EXCLUDED_FILE_NAMES:
                continue
            if any(file.endswith(sfx) for sfx in EXCLUDED_FILE_SUFFIXES):
                continue

            full_file_path = os.path.join(root, file)

            # Check for broken symlink
            if os.path.islink(full_file_path) and not os.path.exists(full_file_path):
                continue

            eligible_internal_files.append(full_file_path)

    # Discover external flagged targets
    eligible_external_files: List[Tuple[str, str]] = []  # (full_path, arcname)
    external_manifest: Dict[str, Any] = {"version": 1, "targets": []}

    for idx, target in enumerate(backup_targets):
        if cancel_event and cancel_event.is_set():
            raise InterruptedError("Backup cancelled by request.")

        t_path = from_portable_path(target["path"])
        t_type = target.get("type", "file")
        archive_prefix = f"_external_targets/target_{idx}"
        manifest_entry = {
            "target_id": idx,
            "archive_prefix": archive_prefix,
            "target_type": t_type,
            "portable_path": target["path"]
        }

        if t_type == "file":
            if os.path.isfile(t_path):
                basename = os.path.basename(t_path)
                manifest_entry["basename"] = basename
                arcname = f"{archive_prefix}/{basename}"
                eligible_external_files.append((t_path, arcname))
                external_manifest["targets"].append(manifest_entry)
            else:
                logging.warning(f"BackupManager: Flagged file '{t_path}' does not exist during backup, skipping.")
        elif t_type == "directory":
            if os.path.isdir(t_path):
                manifest_entry["dir_name"] = os.path.basename(t_path.rstrip("/\\"))
                for root, dirs, files in os.walk(t_path):
                    if cancel_event and cancel_event.is_set():
                        raise InterruptedError("Backup cancelled by request.")
                    dirs[:] = [d for d in dirs if d not in EXCLUDED_EXTERNAL_DIR_NAMES]
                    for f in files:
                        if f in EXCLUDED_FILE_NAMES:
                            continue
                        fpath = os.path.join(root, f)
                        if os.path.islink(fpath) and not os.path.exists(fpath):
                            continue
                        rel = os.path.relpath(fpath, t_path)
                        arcname = f"{archive_prefix}/{rel}"
                        eligible_external_files.append((fpath, arcname))
                external_manifest["targets"].append(manifest_entry)
            else:
                logging.warning(f"BackupManager: Flagged directory '{t_path}' does not exist during backup, skipping.")

    total_files = len(eligible_internal_files) + len(eligible_external_files)
    if external_manifest["targets"]:
        total_files += 1

    # BP2 / Manifest v4: Dynamic SQLite store discovery & point-in-time store versions
    store_versions = {}
    legacy_db_keys = {
        "pulses.db": "pulses_db",
        "trajectory.db": "trajectory_db",
        "mempalace/chroma.sqlite3": "chroma_db",
        "mempalace/morpho_graph.db": "morpho_graph_db",
    }
    for full_f in eligible_internal_files:
        if not _is_sqlite_db_file(os.path.basename(full_f)):
            continue
        db_rel = os.path.relpath(full_f, agent_dir).replace(os.sep, "/")
        db_key = legacy_db_keys.get(db_rel, db_rel)
        try:
            with contextlib.closing(sqlite3.connect(f"file:{os.path.abspath(full_f)}?mode=ro", uri=True, timeout=2.0)) as conn:
                cur = conn.cursor()
                u_ver = cur.execute("PRAGMA user_version").fetchone()[0]
                p_cnt = cur.execute("PRAGMA page_count").fetchone()[0]
                store_versions[db_key] = {"user_version": u_ver, "page_count": p_cnt}
        except Exception as e:
            store_versions[db_key] = {"error": str(e)}

    # MemPalace corpus revision
    morpho_f = os.path.join(agent_dir, "mempalace", "morpho_graph.db")
    if os.path.exists(morpho_f):
        try:
            with contextlib.closing(sqlite3.connect(f"file:{os.path.abspath(morpho_f)}?mode=ro", uri=True, timeout=2.0)) as conn:
                cur = conn.cursor()
                row = cur.execute("SELECT value FROM morpho_meta WHERE key = 'corpus_revision'").fetchone()
                if row:
                    store_versions["corpus_revision"] = int(row[0])
        except Exception:
            pass

    # Mirrors empathy schema state
    mirrors_f = os.path.join(agent_dir, "mempalace", "mirrors.json")
    if os.path.exists(mirrors_f):
        try:
            with open(mirrors_f, "rb") as mf:
                raw_m = mf.read()
                store_versions["mirrors_hash"] = hashlib.sha256(raw_m).hexdigest()
                m_obj = json.loads(raw_m.decode("utf-8"))
                if isinstance(m_obj, dict):
                    store_versions["mirrors_count"] = len(m_obj)
                    has_v2 = any(
                        isinstance(v, dict) and ("sphere_level" in v or "perspective_cone" in v)
                        for v in m_obj.values()
                    )
                    store_versions["mirrors_schema_version"] = 2 if has_v2 else 1
        except Exception:
            pass

    # Settings hash
    settings_f = os.path.join(agent_dir, "settings.json")
    if os.path.exists(settings_f):
        try:
            with open(settings_f, "rb") as sf:
                store_versions["settings_hash"] = hashlib.sha256(sf.read()).hexdigest()
        except Exception:
            pass

    # Write compressed ZIP archive with .oaa extension
    temp_backup_path = backup_path + f".tmp_{uuid.uuid4().hex[:8]}"
    skipped_files = []
    try:
        with zipfile.ZipFile(temp_backup_path, 'w') as zip_file:
            cur_file_idx = 1
            file_hashes = {}

            # Write external manifest if targets exist
            if external_manifest["targets"]:
                zip_file.writestr("_external_manifest.json", json.dumps(external_manifest, indent=2))
                if progress_callback:
                    progress_callback("_external_manifest.json", cur_file_idx, total_files)
                cur_file_idx += 1

            # Write internal agent data files
            for full_file_path in eligible_internal_files:
                if cancel_event and cancel_event.is_set():
                    raise InterruptedError("Backup cancelled by request.")

                try:
                    st = os.stat(full_file_path)
                    # Skip special files like sockets or FIFOs
                    if stat.S_ISSOCK(st.st_mode) or stat.S_ISFIFO(st.st_mode):
                        logging.debug(f"BackupManager: Skipping non-regular file: {full_file_path}")
                        continue

                    arcname = os.path.relpath(full_file_path, agent_dir).replace(os.sep, "/")

                    # M3 / v4: Dynamic consistent SQLite database snapshotting (fail closed)
                    if _is_sqlite_db_file(os.path.basename(full_file_path)):
                        stage_snap = f"{full_file_path}.snap_{uuid.uuid4().hex[:8]}"
                        try:
                            if cancel_event and cancel_event.is_set():
                                raise InterruptedError("Backup cancelled by request.")
                            src_conn = sqlite3.connect(f"file:{os.path.abspath(full_file_path)}?mode=ro", uri=True, timeout=5.0)
                            dst_conn = sqlite3.connect(stage_snap)
                            with dst_conn:
                                src_conn.backup(dst_conn)
                            src_conn.close()
                            dst_conn.close()

                            sha = _stream_file_to_zip(zip_file, stage_snap, arcname, cancel_event=cancel_event)
                            file_hashes[arcname] = sha
                        except Exception as snap_err:
                            logging.error(f"BackupManager: SQLite snapshot failed for {full_file_path}: {snap_err}")
                            raise RuntimeError(f"Snapshot failure on database {os.path.basename(full_file_path)}: {snap_err}") from snap_err
                        finally:
                            if os.path.exists(stage_snap):
                                try:
                                    os.remove(stage_snap)
                                except Exception:
                                    pass
                    else:
                        sha = _stream_file_to_zip(zip_file, full_file_path, arcname, cancel_event=cancel_event)
                        file_hashes[arcname] = sha

                    if progress_callback:
                        progress_callback(os.path.basename(full_file_path), cur_file_idx, total_files)
                    cur_file_idx += 1
                except InterruptedError:
                    raise
                except (FileNotFoundError, PermissionError, OSError) as write_err:
                    logging.warning(
                        f"BackupManager: Skipping transient or unreadable file '{full_file_path}': {write_err}"
                    )
                    skipped_files.append({
                        "path": full_file_path,
                        "arcname": os.path.relpath(full_file_path, agent_dir),
                        "reason": str(write_err)
                    })

            # Determine actual present required inventory
            if not os.path.isfile(os.path.join(agent_dir, "settings.json")):
                raise RuntimeError("Required settings.json missing before snapshot")
            present_required = [item for item in REQUIRED_INVENTORY if os.path.exists(os.path.join(agent_dir, item))]
            for item in CORE_MEMORY_INVENTORY:
                if os.path.exists(os.path.join(agent_dir, item)):
                    present_required.append(item)

            # Collect Manifest v4 Tier 2 bundled Engrams & active Tier 1 dependencies
            bundled_tier2 = _collect_bundled_tier2_engrams(agent_dir, file_hashes)
            bundled_t2_ids = {item["engram_id"] for item in bundled_tier2}
            required_tier1 = _collect_required_tier1_engrams(
                agent_id, agent_dir, bundled_tier2_ids=bundled_t2_ids
            )

            # Write snapshot manifest v4 with cryptographic file hashes, Tier 2 inventory & Tier 1 deps
            snapshot_manifest = {
                "manifest_version": SNAPSHOT_MANIFEST_VERSION,
                "created_at": datetime.now().isoformat(),
                "agent_id": agent_id,
                "agent_name": agent_name,
                "total_eligible_files": total_files,
                "file_hashes": file_hashes,
                "store_versions": store_versions,
                "bundled_tier2_engrams": bundled_tier2,
                "required_engrams": required_tier1,
                "excluded": sorted(list(EXCLUDED_DIR_NAMES | {"engrams/<id>/.cache", "engrams/.staging"})),
                "restore_notes": {
                    "whatsapp": "WhatsApp session data is excluded by default. Re-pair via QR code upon agent restore."
                },
                "required_inventory": present_required,
                "skipped": skipped_files
            }

            # Write external flagged files
            for full_file_path, arcname in eligible_external_files:
                if cancel_event and cancel_event.is_set():
                    raise InterruptedError("Backup cancelled by request.")

                try:
                    st = os.stat(full_file_path)
                    if stat.S_ISSOCK(st.st_mode) or stat.S_ISFIFO(st.st_mode):
                        continue

                    sha = _stream_file_to_zip(zip_file, full_file_path, arcname, cancel_event=cancel_event)
                    file_hashes[arcname] = sha

                    if progress_callback:
                        progress_callback(os.path.basename(full_file_path), cur_file_idx, total_files)
                    cur_file_idx += 1
                except InterruptedError:
                    raise
                except (FileNotFoundError, PermissionError, OSError) as write_err:
                    logging.warning(
                        f"BackupManager: Skipping transient or unreadable external file '{full_file_path}': {write_err}"
                    )
                    skipped_files.append({
                        "path": full_file_path,
                        "arcname": arcname,
                        "reason": str(write_err)
                    })
            snapshot_manifest["file_hashes"] = file_hashes
            snapshot_manifest["skipped"] = skipped_files
            zip_file.writestr("_snapshot_manifest.json", json.dumps(snapshot_manifest, indent=2))

        # Atomically replace or move into destination
        os.replace(temp_backup_path, backup_path)
    except Exception as e:
        if os.path.exists(temp_backup_path):
            try:
                os.remove(temp_backup_path)
            except Exception:
                pass
        raise e

    logging.info(f"BackupManager: Successfully created backup {backup_path} ({os.path.getsize(backup_path)} bytes)")
    return os.path.abspath(backup_path)


def create_all_backups(
    destination_dir: Optional[str] = None,
    agent_manager: Optional[Any] = None,
    progress_callback: Optional[Any] = None,
    cancel_event: Optional[threading.Event] = None
) -> List[str]:
    """
    Creates .oaa backups for all active agents in the Open Amity framework.

    Returns:
        List of absolute paths to created .oaa backup files.
    """
    if agent_manager is None:
        from core.agent_manager import AgentManager
        agent_manager = AgentManager()

    agent_ids = agent_manager.get_all_agents()
    created_backups = []

    for aid in agent_ids:
        if cancel_event and cancel_event.is_set():
            logging.info("BackupManager: create_all_backups cancelled.")
            break
        try:
            path = create_agent_backup(
                aid,
                destination_dir=destination_dir,
                agent_manager=agent_manager,
                progress_callback=progress_callback,
                cancel_event=cancel_event
            )
            created_backups.append(path)
        except InterruptedError:
            logging.info("BackupManager: create_all_backups interrupted.")
            break
        except Exception as e:
            logging.error(f"BackupManager: Failed to backup agent {aid}: {e}", exc_info=True)

    return created_backups


def inspect_backup(backup_path: str) -> Dict[str, Any]:
    """
    Inspects an .oaa archive and returns metadata and validation info without fully extracting it.

    Returns:
        Dictionary containing:
        - valid: bool
        - uid: str
        - name: str
        - archetype: str
        - creation_date: str
        - file_count: int
        - archive_size: int
        - settings: dict (if found)
        - error: str (if invalid)
    """
    if not os.path.exists(backup_path):
        return {"valid": False, "error": f"File does not exist: {backup_path}"}

    if not zipfile.is_zipfile(backup_path):
        return {"valid": False, "error": "File is not a valid zip archive (.oaa)"}

    try:
        with zipfile.ZipFile(backup_path, 'r') as zip_file:
            namelist = zip_file.namelist()
            if not namelist:
                return {"valid": False, "error": "Archive is empty"}

            # Locate settings.json
            settings_entry = None
            for name in namelist:
                norm = name.replace("\\", "/").strip("/")
                if norm == "settings.json" or norm.endswith("/settings.json"):
                    settings_entry = name
                    break

            if not settings_entry:
                return {"valid": False, "error": "Archive does not contain settings.json"}

            with zip_file.open(settings_entry) as f:
                settings_data = json.load(f)

            agent_info = settings_data.get("core", {}).get("agent", {})
            uid = agent_info.get("uid", "")
            name = agent_info.get("name", "Unknown Agent")
            archetype = agent_info.get("archetype", "")
            creation_date = agent_info.get("creation-date", "")

            if not uid:
                return {"valid": False, "error": "settings.json is missing core.agent.uid"}

            # Check for _external_manifest.json
            external_manifest = None
            for entry_name in namelist:
                norm = entry_name.replace("\\", "/").strip("/")
                if norm == "_external_manifest.json" or norm.endswith("/_external_manifest.json"):
                    try:
                        with zip_file.open(entry_name) as mf:
                            external_manifest = json.load(mf)
                    except Exception:
                        pass
                    break

            # Check for _snapshot_manifest.json (v3/v4 metadata)
            snap_manifest = None
            for entry_name in namelist:
                norm = entry_name.replace("\\", "/").strip("/")
                if norm == "_snapshot_manifest.json" or norm.endswith("/_snapshot_manifest.json"):
                    try:
                        with zip_file.open(entry_name) as smf:
                            snap_manifest = json.load(smf)
                    except Exception:
                        pass
                    break

            ext_targets = external_manifest.get("targets", []) if external_manifest else []

            return {
                "valid": True,
                "uid": uid,
                "name": name,
                "archetype": archetype,
                "creation_date": creation_date,
                "file_count": len(namelist),
                "archive_size": os.path.getsize(backup_path),
                "settings": settings_data,
                "external_targets": ext_targets,
                "external_targets_count": len(ext_targets),
                "manifest_version": snap_manifest.get("manifest_version") if isinstance(snap_manifest, dict) else None,
                "bundled_tier2_engrams": list(snap_manifest.get("bundled_tier2_engrams", [])) if isinstance(snap_manifest, dict) else [],
                "required_engrams": list(snap_manifest.get("required_engrams", [])) if isinstance(snap_manifest, dict) else [],
            }
    except Exception as e:
        return {"valid": False, "error": f"Failed to read backup archive: {str(e)}"}


def restore_agent_backup(
    backup_path: str,
    agent_manager: Optional[Any] = None
) -> Tuple[bool, str, Dict[str, Any]]:
    """
    Restores an agent from an .oaa backup archive.

    If the agent's UID matches an existing agent, performs a rollback restore
    (fully deleting all existing stateful files before extracting).
    Otherwise, restores the agent as a new instance.

    Returns:
        Tuple of (success: bool, message: str, details: dict)
    """
    if agent_manager is None:
        from core.agent_manager import AgentManager
        agent_manager = AgentManager()

    info = inspect_backup(backup_path)
    if not info.get("valid"):
        return False, info.get("error", "Invalid backup archive"), {}

    # Validate snapshot before attempting any destructive teardown
    val_res = verify_snapshot_restore(backup_path)
    if not val_res.get("valid"):
        return False, f"Backup validation failed: {val_res.get('error', 'Integrity check failed')}", {"validation": val_res}

    uid = info["uid"]
    agent_name = info.get("name", "Agent")

    # Check if an agent with this UID already exists in the framework
    existing_agent_id = agent_manager.get_agent_id_by_uid(uid)
    is_rollback = (existing_agent_id is not None)

    target_agent_id = existing_agent_id if is_rollback else str(uuid.uuid4())
    target_dir = paths.get_agent_data_dir(target_agent_id)
    staging_dir = os.path.abspath(target_dir + f".restore_staging_{uuid.uuid4().hex[:8]}")

    logging.info(
        f"BackupManager: Restoring agent '{agent_name}' ({uid}) -> target_id='{target_agent_id}', "
        f"is_rollback={is_rollback}, staging_dir='{staging_dir}', target_dir='{target_dir}'"
    )

    try:
        os.makedirs(staging_dir, exist_ok=True)

        # Extract archive contents into staging directory first (canary restore)
        with zipfile.ZipFile(backup_path, 'r') as zip_file:
            # Check if there is a common root directory prefix in the zip
            namelist = [n.replace("\\", "/") for n in zip_file.namelist()]

            # Find the path prefix of settings.json
            settings_prefix = ""
            for n in namelist:
                if n == "settings.json":
                    settings_prefix = ""
                    break
                elif n.endswith("/settings.json"):
                    settings_prefix = n[:-len("settings.json")]
                    break

            # Find _external_manifest.json if present
            external_manifest = None
            for n in namelist:
                norm = n.strip("/")
                if norm == "_external_manifest.json" or norm.endswith("/_external_manifest.json"):
                    try:
                        with zip_file.open(n) as mf:
                            external_manifest = json.load(mf)
                    except Exception as me:
                        logging.warning(f"BackupManager: Could not read _external_manifest.json: {me}")
                    break

            ext_target_map = {}
            if external_manifest and "targets" in external_manifest:
                for t in external_manifest["targets"]:
                    prefix = t.get("archive_prefix", "").strip("/")
                    if prefix:
                        ext_target_map[prefix] = t

            for member in zip_file.infolist():
                norm_name = member.filename.replace("\\", "/")

                # Strip prefix if needed
                if settings_prefix and norm_name.startswith(settings_prefix):
                    rel_name = norm_name[len(settings_prefix):]
                else:
                    rel_name = norm_name

                if not rel_name or rel_name.endswith("/"):
                    continue

                if rel_name == "_external_manifest.json":
                    continue

                # Check if this member is an external target
                if rel_name.startswith("_external_targets/"):
                    matched_target = None
                    matched_prefix = None
                    for pfx, tgt in ext_target_map.items():
                        if rel_name == pfx or rel_name.startswith(pfx + "/"):
                            matched_target = tgt
                            matched_prefix = pfx
                            break

                    if not matched_target:
                        logging.warning(f"BackupManager: Unknown external target archive path {member.filename}")
                        continue

                    portable_dest = matched_target.get("portable_path", "")
                    dest_base = os.path.abspath(from_portable_path(portable_dest))
                    target_type = matched_target.get("target_type", "file")

                    if target_type == "directory":
                        sub_rel = rel_name[len(matched_prefix) + 1:]
                        out_path = os.path.abspath(os.path.join(dest_base, sub_rel))
                        # Prevent Zip Slip / escaping dest_base
                        if not (out_path == dest_base or out_path.startswith(dest_base + os.sep)):
                            logging.warning(f"BackupManager: Skipping unsafe path {member.filename} escaping {dest_base}")
                            continue
                    else:  # file
                        out_path = dest_base

                    # Prevent writing to disallowed system directories and sensitive user paths
                    if not is_safe_external_backup_path(out_path):
                        logging.warning(f"BackupManager: Skipping restoration to disallowed or unsafe path: {out_path}")
                        continue

                    os.makedirs(os.path.dirname(out_path), exist_ok=True)
                    with zip_file.open(member) as src, open(out_path, "wb") as dst:
                        shutil.copyfileobj(src, dst)

                    attr = (member.external_attr >> 16) & 0xFFFF
                    if attr:
                        try:
                            os.chmod(out_path, attr)
                        except Exception as chmod_err:
                            logging.debug(f"BackupManager: Could not set permissions on {out_path}: {chmod_err}")
                    continue

                # Ensure safe target path for internal state files inside staging_dir
                out_path = os.path.abspath(os.path.join(staging_dir, rel_name))
                abs_staging = os.path.abspath(staging_dir)
                if not (out_path == abs_staging or out_path.startswith(abs_staging + os.sep)):
                    logging.warning(f"BackupManager: Skipping unsafe archive path {member.filename}")
                    continue

                os.makedirs(os.path.dirname(out_path), exist_ok=True)
                with zip_file.open(member) as src, open(out_path, "wb") as dst:
                    shutil.copyfileobj(src, dst)

                # Restore POSIX file permissions if available in member external_attr
                attr = (member.external_attr >> 16) & 0xFFFF
                if attr:
                    try:
                        os.chmod(out_path, attr)
                    except Exception as chmod_err:
                        logging.debug(f"BackupManager: Could not set permissions on {out_path}: {chmod_err}")

        # Ensure .env exists in staging
        env_path = os.path.join(staging_dir, ".env")
        if not os.path.exists(env_path):
            with open(env_path, "w") as f:
                f.write("")

        # Ensure settings.json was successfully extracted into staging before proceeding
        if not os.path.exists(os.path.join(staging_dir, "settings.json")):
            raise RuntimeError("Restoration staging validation failed: settings.json missing from extracted files")

        # Canary-verify bundled Tier 2 Engrams inside staging_dir before touching live state
        staged_manifest = None
        staged_manifest_path = os.path.join(staging_dir, "_snapshot_manifest.json")
        if os.path.isfile(staged_manifest_path):
            with open(staged_manifest_path, "r", encoding="utf-8") as smf:
                staged_manifest = json.load(smf)
        with open(os.path.join(staging_dir, "settings.json"), "r", encoding="utf-8") as ssf:
            staged_settings = json.load(ssf)

        t2_ok, t2_err, bundled_t2_count = _verify_staged_tier2_engrams(
            staging_dir, staged_manifest, staged_settings
        )
        if not t2_ok:
            raise RuntimeError(f"Staged Tier 2 Engram canary validation failed: {t2_err}")

        # Evaluate Tier 1 dependencies (NEVER mutates host Tier 1 packages/)
        restore_warnings = list(val_res.get("restore_warnings", []))
        waking_notification = ""
        if restore_warnings:
            waking_notification = build_restore_waking_notification(restore_warnings)
            notif_payload = {
                "version": 1,
                "notifications": [
                    {
                        "type": "restore_missing_tier1_engrams",
                        "created_at": datetime.now().isoformat(),
                        "message": waking_notification,
                        "warnings": restore_warnings,
                    }
                ],
            }
            atomic_json_write(
                os.path.join(staging_dir, PENDING_WAKING_NOTIFICATIONS_FILE),
                notif_payload,
            )

        # BP4: Teardown & Cutover — only executed after successful extraction and verification into staging
        if is_rollback:
            if hasattr(agent_manager, 'orchestrators') and target_agent_id in agent_manager.orchestrators:
                orch = agent_manager.orchestrators.pop(target_agent_id)
                try:
                    if hasattr(orch, 'shutdown'):
                        orch.shutdown(force_sleep=False)
                except Exception as shutdown_err:
                    logging.warning(f"BackupManager: Warning during agent shutdown: {shutdown_err}")

            if os.path.exists(target_dir):
                logging.info(f"BackupManager: Fully deleting existing agent state at {target_dir} before cutover...")
                shutil.rmtree(target_dir, ignore_errors=True)

        from core.settings_manager import SettingsManager
        SettingsManager.remove_instance(target_agent_id)

        os.replace(staging_dir, target_dir)

        ext_count = len(external_manifest.get("targets", [])) if external_manifest else 0
        details = {
            "agent_id": target_agent_id,
            "is_rollback": is_rollback,
            "uid": uid,
            "name": agent_name,
            "target_dir": target_dir,
            "external_targets_restored": ext_count,
            "bundled_tier2_restored": bundled_t2_count,
            "restore_warnings": restore_warnings,
            "waking_notification": waking_notification,
        }

        action_word = "rolled back and restored" if is_rollback else "restored as a new agent instance"
        msg = f"Agent '{agent_name}' ({uid}) was successfully {action_word}."
        if ext_count > 0:
            msg += f" (Restored {ext_count} external backup target(s))."
        if restore_warnings:
            msg += f" Warning: {len(restore_warnings)} required Tier 1 Engram(s) missing or mismatched."
        logging.info(f"BackupManager: {msg}")
        return True, msg, details

    except Exception as e:
        logging.error(f"BackupManager: Restore failed: {e}", exc_info=True)
        return False, f"Restore failed: {str(e)}", {}
    finally:
        if os.path.exists(staging_dir):
            try:
                shutil.rmtree(staging_dir, ignore_errors=True)
            except Exception:
                pass


def verify_snapshot_restore(backup_path: str, target_dir: Optional[str] = None) -> dict:
    """
    M3 & BP3: Test restores a .oaa backup snapshot into target_dir (or isolated temp dir)
    to verify archive integrity, required inventory completeness, SQLite database consistency,
    and JSON state validity.
    """
    if not os.path.exists(backup_path):
        return {"valid": False, "error": f"Backup file not found: {backup_path}"}

    use_temp = target_dir is None
    extract_dir = target_dir or tempfile.mkdtemp(prefix="openamity_verify_restore_")
    try:
        with zipfile.ZipFile(backup_path, 'r') as zf:
            bad_crc = zf.testzip()
            if bad_crc:
                return {"valid": False, "error": f"Corrupt archive CRC in {bad_crc}"}
            archive_names = []
            for item in zf.infolist():
                name = item.filename.replace("\\", "/")
                if name.startswith("/") or ".." in name.split("/") or ":" in name.split("/")[0]:
                    return {"valid": False, "error": f"Unsafe archive path: {name}"}
                if stat.S_ISLNK(item.external_attr >> 16):
                    return {"valid": False, "error": f"Archive symlink not allowed: {name}"}
                if not item.is_dir(): archive_names.append(name)
            if len(archive_names) != len(set(archive_names)):
                return {"valid": False, "error": "Duplicate archive members"}
            zf.extractall(extract_dir)

        # Check for top-level folder wrapper if present
        actual_root = extract_dir
        for root, dirs, files in os.walk(extract_dir):
            if "settings.json" in files:
                actual_root = root
                break

        # Verify ALL discovered SQLite databases (*.db, *.sqlite*)
        dbs_checked = 0
        for root, _, files in os.walk(actual_root):
            for file in files:
                if _is_sqlite_db_file(file):
                    db_path = os.path.join(root, file)
                    try:
                        conn = sqlite3.connect(f"file:{os.path.abspath(db_path)}?mode=ro", uri=True)
                        res = conn.execute("PRAGMA integrity_check").fetchone()
                        conn.close()
                        if not res or res[0] != "ok":
                            return {"valid": False, "error": f"SQLite integrity check failed on {file}: {res}"}
                        dbs_checked += 1
                    except Exception as exc:
                        return {"valid": False, "error": f"Failed reading database {file}: {exc}"}

        # Verify critical JSON files
        json_checked = 0
        for root, _, files in os.walk(actual_root):
            for file in files:
                if file.endswith(".json") and not file.startswith("."):
                    j_path = os.path.join(root, file)
                    try:
                        with open(j_path, "r", encoding="utf-8") as f:
                            json.load(f)
                        json_checked += 1
                    except Exception as j_exc:
                        return {"valid": False, "error": f"Failed parsing JSON file {file}: {j_exc}"}

        # Verify cryptographic manifest hashes and required inventory if present
        manifest_path = os.path.join(actual_root, "_snapshot_manifest.json")
        hashes_verified = 0
        m_data: Optional[Dict[str, Any]] = None
        restored_settings: Optional[Dict[str, Any]] = None
        manifest_version: Optional[int] = None
        if os.path.exists(manifest_path):
            try:
                with open(manifest_path, "r", encoding="utf-8") as mf:
                    m_data = json.load(mf)
                manifest_version = m_data.get("manifest_version")
                file_hashes = m_data.get("file_hashes", {})
                for rel_path, expected_hash in file_hashes.items():
                    extracted_file = os.path.join(actual_root, rel_path)
                    if not os.path.exists(extracted_file):
                        return {"valid": False, "error": f"Manifest file missing from extraction: {rel_path}"}
                    hasher = hashlib.sha256()
                    with open(extracted_file, "rb") as ef:
                        while True:
                            chunk = ef.read(65536)
                            if not chunk:
                                break
                            hasher.update(chunk)
                    actual_hash = hasher.hexdigest()
                    if actual_hash != expected_hash:
                        return {"valid": False, "error": f"Cryptographic checksum mismatch for {rel_path}"}
                    hashes_verified += 1

                # BP3 / v4: Check required inventory defined in manifest (v3 & v4 compatible)
                required_inventory = set(m_data.get("required_inventory", [])) | {"settings.json"}
                if (m_data.get("manifest_version") or 0) >= 3:
                    with open(os.path.join(actual_root, "settings.json"), encoding="utf-8") as sf:
                        restored_settings = json.load(sf)
                        uid = restored_settings.get("core", {}).get("agent", {}).get("uid")
                    if not is_valid_agent_uid(uid):
                        return {"valid": False, "error": "Invalid agent UID in settings.json"}
                    wrapper = os.path.relpath(actual_root, extract_dir)
                    prefix = "" if wrapper == "." else wrapper.replace(os.sep, "/") + "/"
                    actual_files = {name[len(prefix):] for name in archive_names
                                    if name.startswith(prefix) and name[len(prefix):] not in
                                    ("_snapshot_manifest.json", "_external_manifest.json") and
                                    not name[len(prefix):].startswith("_external_targets/")}
                    if actual_files != {name for name in file_hashes if not name.startswith("_external_targets/")}:
                        return {"valid": False, "error": "Archive contents differ from manifest inventory"}
                missing_required = []
                for req_item in required_inventory:
                    req_path = os.path.join(actual_root, req_item)
                    if not os.path.exists(req_path) or os.path.getsize(req_path) == 0:
                        missing_required.append(req_item)
                if missing_required:
                    return {"valid": False, "error": f"Required inventory missing from backup: {', '.join(missing_required)}"}
            except Exception as m_err:
                return {"valid": False, "error": f"Corrupt snapshot manifest: {m_err}"}
        else:
            # Baseline required inventory for archives without manifest: settings.json with valid UID
            settings_path = os.path.join(actual_root, "settings.json")
            if not os.path.exists(settings_path):
                return {"valid": False, "error": "Required inventory missing: settings.json not found in archive"}
            try:
                with open(settings_path, "r", encoding="utf-8") as sf:
                    restored_settings = json.load(sf)
                uid = restored_settings.get("core", {}).get("agent", {}).get("uid")
                if not is_valid_agent_uid(uid):
                    return {"valid": False, "error": f"Invalid agent UID in settings.json: {uid}"}
            except Exception as se:
                return {"valid": False, "error": f"Invalid settings.json in archive: {se}"}

        if restored_settings is None and os.path.exists(os.path.join(actual_root, "settings.json")):
            try:
                with open(os.path.join(actual_root, "settings.json"), "r", encoding="utf-8") as sf:
                    restored_settings = json.load(sf)
            except Exception:
                restored_settings = None

        # Manifest v4 fail-closed canary validation for bundled Tier 2 Engrams
        t2_ok, t2_err, bundled_tier2_verified = _verify_staged_tier2_engrams(
            actual_root, m_data, restored_settings
        )
        if not t2_ok:
            return {"valid": False, "error": t2_err}

        # Evaluate Tier 1 required_engrams without mutating shared Tier 1 packages/
        required_engrams = (
            m_data.get("required_engrams", [])
            if isinstance(m_data, dict) and isinstance(m_data.get("required_engrams"), list)
            else []
        )
        restore_warnings = _evaluate_tier1_dependencies(required_engrams)

        # Verify empathy & mind structures (mempalace/mirrors.json, trajectory.db) when present
        empathy_verified = True
        mirrors_check_path = os.path.join(actual_root, "mempalace", "mirrors.json")
        if os.path.exists(mirrors_check_path):
            try:
                with open(mirrors_check_path, "r", encoding="utf-8") as mf:
                    mirrors_data = json.load(mf)
                if not isinstance(mirrors_data, dict):
                    return {"valid": False, "error": "Invalid mempalace/mirrors.json root type: expected dict"}
                for p_key, p_val in mirrors_data.items():
                    if not isinstance(p_val, dict):
                        return {"valid": False, "error": f"Invalid mirror entry for '{p_key}' in mempalace/mirrors.json"}
            except Exception as me:
                return {"valid": False, "error": f"Failed validating mempalace/mirrors.json: {me}"}

        predictions_check_path = os.path.join(actual_root, "mempalace", "predictions.json")
        if os.path.exists(predictions_check_path):
            try:
                with open(predictions_check_path, "r", encoding="utf-8") as pf:
                    preds_data = json.load(pf)
                if not isinstance(preds_data, dict) or not isinstance(preds_data.get("predictions"), list):
                    return {
                        "valid": False,
                        "error": "Invalid mempalace/predictions.json structure: expected dict with 'predictions' list",
                    }
            except Exception as pe:
                return {"valid": False, "error": f"Failed validating mempalace/predictions.json: {pe}"}

        traj_db_check_path = os.path.join(actual_root, "trajectory.db")
        if os.path.exists(traj_db_check_path):
            try:
                with contextlib.closing(sqlite3.connect(f"file:{os.path.abspath(traj_db_check_path)}?mode=ro", uri=True)) as conn:
                    # On-disk trajectory.db intentionally retains the legacy 'aspirations' table name for Trajectory goals.
                    cols = {row[1] for row in conn.execute("PRAGMA table_info(aspirations)").fetchall()}
                    if cols and not {"id", "description", "why", "sphere_level"}.issubset(cols):
                        return {
                            "valid": False,
                            "error": f"trajectory.db aspirations table missing required columns: {cols}",
                        }
            except Exception as te:
                return {"valid": False, "error": f"Failed validating trajectory.db schema: {te}"}

        return {
            "valid": True,
            "manifest_version": manifest_version,
            "databases_checked": dbs_checked,
            "json_files_checked": json_checked,
            "hashes_verified": hashes_verified,
            "bundled_tier2_verified": bundled_tier2_verified,
            "restore_warnings": restore_warnings,
            "empathy_structures_verified": empathy_verified,
            "extract_path": extract_dir
        }
    finally:
        if use_temp and os.path.exists(extract_dir):
            shutil.rmtree(extract_dir, ignore_errors=True)
