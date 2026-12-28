import copy
import json
import os
import logging
import shutil
import threading
from config import paths
from core.file_utils import atomic_json_write


class ConfigManager:
    _lock = threading.RLock()

    def __init__(self, config_file=None):
        self._lock = threading.RLock()
        self.config_dir = paths.get_app_data_dir()
        os.makedirs(self.config_dir, exist_ok=True)

        self.config_file = config_file or paths.get_config_file()
        self.default_file = os.path.join(
            os.path.dirname(os.path.dirname(__file__)), 'config', 'config.default.json')

        self._last_file_sig = None
        self._dirty = False
        self.config = self.load_config()

    def _get_file_sig(self):
        try:
            st = os.stat(self.config_file)
            return (st.st_mtime_ns, st.st_size)
        except OSError:
            return None

    def deep_merge(self, dict1, dict2):
        """Recursively merge dict2 into dict1."""
        for k, v in dict2.items():
            if k in dict1 and isinstance(dict1[k], dict) and isinstance(v, dict):
                self.deep_merge(dict1[k], v)
            else:
                dict1[k] = v
        return dict1

    def load_config(self):
        with self._lock:
            default_config = {}
            if os.path.exists(self.default_file):
                try:
                    with open(self.default_file, "r", encoding="utf-8") as f:
                        default_config = json.load(f)
                except Exception as e:
                    logging.error(
                        f"Error loading config.default.json: {e}", exc_info=True)

            user_config = {}
            load_error = False
            if os.path.exists(self.config_file):
                try:
                    with open(self.config_file, "r", encoding="utf-8") as f:
                        user_config = json.load(f)
                    self._last_file_sig = self._get_file_sig()
                except Exception as e:
                    load_error = True
                    logging.error(
                        f"Error loading config.json: {e}", exc_info=True)
                    try:
                        backup_file = self.config_file + ".corrupt"
                        shutil.copyfile(self.config_file, backup_file)
                        logging.warning(
                            f"Backed up corrupt config.json to {backup_file}")
                    except Exception as backup_e:
                        logging.error(
                            f"Failed to backup corrupt config file: {backup_e}")

            # Merge user config into default config
            merged_config = self.deep_merge(
                copy.deepcopy(default_config), user_config)

            # If user config was missing or incomplete, rewrite to disk atomically
            if merged_config != user_config and not load_error:
                try:
                    atomic_json_write(self.config_file, merged_config)
                    self._last_file_sig = self._get_file_sig()
                except Exception as e:
                    logging.error(
                        f"Error saving updated config.json: {e}", exc_info=True)

            self._dirty = False
            return merged_config

    def get(self, key, default=None):
        with self._lock:
            if not self._dirty:
                current_sig = self._get_file_sig()
                if current_sig is not None and current_sig != self._last_file_sig:
                    self.config = self.load_config()
            keys = key.split('.')
            val = self.config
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
            val = self.config
            for k in keys[:-1]:
                if k not in val or not isinstance(val[k], dict):
                    val[k] = {}
                val = val[k]
            val[keys[-1]] = value
            self._dirty = True

    def save(self):
        with self._lock:
            try:
                atomic_json_write(self.config_file, self.config)
                self._last_file_sig = self._get_file_sig()
                self._dirty = False
            except Exception as e:
                logging.error(
                    f"Error saving config.json: {e}", exc_info=True)
