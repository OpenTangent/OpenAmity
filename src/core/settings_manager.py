import copy
import json
import os
import logging
import shutil
import threading
import uuid
try:
    from dotenv import set_key, get_key
except ImportError:
    set_key = None
    get_key = None


from core.file_utils import atomic_json_write


_PROTECTED_DIRS = frozenset({"/", "/tmp"})


def _ensure_private_dir(path: str) -> None:
    """Create directory with 0o700 and tighten permissions unless it is a shared root."""
    os.makedirs(path, mode=0o700, exist_ok=True)
    try:
        norm = os.path.realpath(path)
        home = os.path.realpath(os.path.expanduser("~"))
        if norm not in _PROTECTED_DIRS and norm != home:
            os.chmod(path, 0o700)
    except OSError:
        pass


def _ensure_private_file(path: str, initial_bytes: bytes | None = None) -> None:
    """Atomically create a secret file with 0o600 permissions or tighten an existing one."""
    dir_path = os.path.dirname(path)
    if dir_path:
        _ensure_private_dir(dir_path)
    if not os.path.exists(path):
        tmp_path = f"{path}.tmp.{uuid.uuid4().hex}"
        fd = os.open(tmp_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            os.chmod(tmp_path, 0o600)
            with os.fdopen(fd, "wb") as f:
                if initial_bytes:
                    f.write(initial_bytes)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_path, path)
        except Exception:
            if os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass
            raise
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass


class SettingsManager:
    _instances = {}
    _class_lock = threading.RLock()

    def __new__(cls, agent_id=None, settings_file="settings.json"):
        with cls._class_lock:
            from config import paths
            config_dir = paths.get_base_dir_for(agent_id)
            norm_config_dir = os.path.abspath(config_dir)
            key = (norm_config_dir, settings_file)
            if key not in cls._instances:
                instance = super().__new__(cls)
                instance._initialized = False
                instance._lock = threading.RLock()
                cls._instances[key] = instance
            return cls._instances[key]

    @classmethod
    def remove_instance(cls, agent_id=None, settings_file="settings.json"):
        with cls._class_lock:
            from config import paths
            config_dir = paths.get_base_dir_for(agent_id)
            norm_config_dir = os.path.abspath(config_dir)
            key = (norm_config_dir, settings_file)
            cls._instances.pop(key, None)

    @classmethod
    def clear_instances(cls):
        with cls._class_lock:
            cls._instances.clear()

    def __init__(self, agent_id=None, settings_file="settings.json"):
        # Never acquire state_barrier or perform I/O while holding _class_lock (prevents ABBA deadlock).
        # Global lock order is strictly: state_barrier(config_dir) -> self._lock.
        from config import paths
        from core.state_barrier import state_barrier
        config_dir = paths.get_base_dir_for(agent_id)
        _ensure_private_dir(config_dir)

        with state_barrier(config_dir), self._lock:
            if getattr(self, '_initialized', False):
                self._check_and_refresh_locked()
                return

            self.agent_id = agent_id
            self.config_dir = config_dir

            self._settings_file = os.path.join(self.config_dir, settings_file)
            self._last_mtime = 0.0
            self.default_file = os.path.join(os.path.dirname(
                os.path.dirname(__file__)), 'config', 'settings.default.json')

            self.env_file = os.path.join(self.config_dir, '.env')
            self.default_env_file = os.path.join(os.path.dirname(
                os.path.dirname(__file__)), 'config', '.env.example')

            # Ensure .env exists with strict 0o600 permissions (and tighten existing files)
            initial_env_bytes = None
            if not os.path.exists(self.env_file) and os.path.exists(self.default_env_file):
                with open(self.default_env_file, 'rb') as src:
                    initial_env_bytes = src.read()
            _ensure_private_file(self.env_file, initial_bytes=initial_env_bytes)

            self.settings = self.load_settings()
            self._initialized = True

    def _check_and_refresh_locked(self):
        if os.path.exists(self.settings_file):
            try:
                mtime = os.path.getmtime(self.settings_file)
                if mtime > getattr(self, '_last_mtime', 0.0):
                    self.settings = self.load_settings()
            except Exception:
                pass

    def _check_and_refresh(self):
        from core.state_barrier import state_barrier
        with state_barrier(self.config_dir), self._lock:
            self._check_and_refresh_locked()

    @property
    def settings_file(self):
        return self._settings_file

    @settings_file.setter
    def settings_file(self, value):
        with self._class_lock:
            old_norm = os.path.abspath(self.config_dir)
            old_key = (old_norm, os.path.basename(self._settings_file))
            SettingsManager._instances.pop(old_key, None)
            self._settings_file = value
            new_key = (old_norm, os.path.basename(value))
            SettingsManager._instances[new_key] = self
        if hasattr(self, '_lock'):
            self.refresh()

    def deep_merge(self, dict1, dict2):
        """Recursively merge dict2 into dict1."""
        for k, v in dict2.items():
            if k in dict1 and isinstance(dict1[k], dict) and isinstance(v, dict):
                self.deep_merge(dict1[k], v)
            else:
                dict1[k] = v
        return dict1

    def refresh(self):
        from core.state_barrier import state_barrier
        with state_barrier(self.config_dir), self._lock:
            self.settings = self.load_settings()

    def load_settings(self):
        from core.state_barrier import state_barrier
        with state_barrier(self.config_dir), self._lock:
            default_settings = {}
            if os.path.exists(self.default_file):
                try:
                    with open(self.default_file, "r") as f:
                        default_settings = json.load(f)
                except Exception as e:
                    logging.error(
                        f"Error loading settings.default.json: {e}", exc_info=True)

            user_settings = {}
            load_error = False
            if os.path.exists(self.settings_file):
                try:
                    with open(self.settings_file, "r") as f:
                        user_settings = json.load(f)
                    self._last_mtime = os.path.getmtime(self.settings_file)
                except Exception as e:
                    load_error = True
                    logging.error(
                        f"Error loading settings.json: {e}", exc_info=True)
                    try:
                        backup_file = self.settings_file + ".corrupt"
                        shutil.copyfile(self.settings_file, backup_file)
                        logging.warning(
                            f"Backed up corrupt settings.json to {backup_file}")
                    except Exception as backup_e:
                        logging.error(
                            f"Failed to backup corrupt settings file: {backup_e}")

            # Merge user settings into default settings
            merged_settings = self.deep_merge(
                default_settings.copy(), user_settings)

            # If user settings were missing or incomplete, rewrite them to disk
            # Skip this if there was a load error to avoid overwriting a corrupted but fixable file with defaults
            if merged_settings != user_settings and not load_error:
                try:
                    atomic_json_write(self.settings_file, merged_settings, lock=self._lock)
                    if os.path.exists(self.settings_file):
                        self._last_mtime = os.path.getmtime(self.settings_file)
                except Exception as e:
                    logging.error(
                        f"Error saving updated settings.json: {e}", exc_info=True)

            return merged_settings

    def get(self, key, default=None):
        with self._lock:
            keys = key.split('.')
            val = self.settings
            for k in keys:
                if isinstance(val, dict) and k in val:
                    val = val[k]
                else:
                    return default
            if isinstance(val, (dict, list)):
                return copy.deepcopy(val)
            return val

    def set(self, key, value):
        with self._lock:
            keys = key.split('.')
            val = self.settings
            for k in keys[:-1]:
                if k not in val or not isinstance(val[k], dict):
                    val[k] = {}
                val = val[k]
            val[keys[-1]] = value
        if key == "core.agent.name" and getattr(self, "agent_id", None):
            try:
                from core.logger_config import invalidate_agent_name
                invalidate_agent_name(self.agent_id)
            except Exception:
                pass

    def save(self):
        from core.state_barrier import state_barrier
        with state_barrier(self.config_dir), self._lock:
            try:
                atomic_json_write(self.settings_file, self.settings, lock=self._lock)
                if os.path.exists(self.settings_file):
                    self._last_mtime = os.path.getmtime(self.settings_file)
            except Exception as e:
                logging.error(
                    f"Error saving settings.json: {e}", exc_info=True)
                raise RuntimeError(f"Error saving settings.json: {e}") from e
        if getattr(self, "agent_id", None):
            try:
                from core.logger_config import invalidate_agent_name
                invalidate_agent_name(self.agent_id)
            except Exception:
                pass

    def get_perception_settings(self):
        """Returns validated `core.perception.*` transparency settings (honoring `low-token-mode`)."""
        is_low_token = bool(self.get("core.low-token-mode", False))
        substrate_notices = bool(self.get("core.perception.substrate_notices_enabled", True))
        fidelity_notices = bool(self.get("core.perception.modality_fidelity_notices", True))
        raw_buf = self.get("core.perception.trace_buffer_size", 5)
        try:
            buf_size = max(1, min(20, int(raw_buf)))
        except (TypeError, ValueError):
            buf_size = 5
        if is_low_token:
            buf_size = min(buf_size, 2)
        raw_nm = self.get("core.perception.near_miss_limit", 3)
        try:
            nm_limit = max(0, min(10, int(raw_nm)))
        except (TypeError, ValueError):
            nm_limit = 3
        return {
            "substrate_notices_enabled": substrate_notices,
            "modality_fidelity_notices": fidelity_notices,
            "trace_buffer_size": buf_size,
            "near_miss_limit": nm_limit,
            "preview_max_chars": 60 if is_low_token else 100,
            "low_token_mode": is_low_token,
        }

    def get_sleep_settings(self):
        """Returns validated `core.sleep.*` Three-Beat Sleep settings."""
        beat3_enabled = bool(self.get("core.sleep.beat3_enabled", True))
        beat3_on_emergency = bool(self.get("core.sleep.beat3_on_emergency", False))
        raw_gap = self.get("core.sleep.beat3_min_age_gap_days", 3)
        try:
            min_age_gap_days = max(0, min(365, int(raw_gap)))
        except (TypeError, ValueError):
            min_age_gap_days = 3
        raw_nov = self.get("core.sleep.beat3_min_novelty_score", 0.75)
        try:
            min_novelty_score = max(0.0, min(1.0, float(raw_nov)))
        except (TypeError, ValueError):
            min_novelty_score = 0.75
        raw_max = self.get("core.sleep.beat3_max_bridges", 3)
        try:
            max_bridges = max(1, min(10, int(raw_max)))
        except (TypeError, ValueError):
            max_bridges = 3
        return {
            "beat3_enabled": beat3_enabled,
            "beat3_on_emergency": beat3_on_emergency,
            "beat3_min_age_gap_days": min_age_gap_days,
            "beat3_min_novelty_score": min_novelty_score,
            "beat3_max_bridges": max_bridges,
        }

    def get_env(self, key, default=""):
        if get_key is None:
            return default

        with self._lock:
            # Suppress dotenv warning about missing keys to handle them gracefully
            dotenv_logger = logging.getLogger("dotenv.main")
            original_level = dotenv_logger.level
            dotenv_logger.setLevel(logging.ERROR)

            try:
                val = get_key(self.env_file, key)
            finally:
                dotenv_logger.setLevel(original_level)
        if val is not None:
            return val
        return default

    def set_env(self, key, value):
        if set_key is not None:
            from core.state_barrier import state_barrier
            with state_barrier(self.config_dir), self._lock:
                _ensure_private_file(self.env_file)
                set_key(self.env_file, key, str(value) if value is not None else "")
                try:
                    os.chmod(self.env_file, 0o600)
                except OSError:
                    pass
