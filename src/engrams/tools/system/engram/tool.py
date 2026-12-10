import os
import platform
import re
import socket
import time
import getpass
import psutil
import json
import logging
import urllib.request
import threading
from datetime import datetime
from typing import List, Dict, Any, Optional

from core.cerebrum import Tool
from config import paths
from core.version import __version__


def is_microphone_available():
    try:
        import sounddevice as sd
        return len(sd.query_devices()) > 0
    except ImportError:
        try:
            import pyaudio
            p = pyaudio.PyAudio()
            try:
                return p.get_device_count() > 0
            finally:
                p.terminate()
        except Exception:
            return "Unknown (Dependencies missing)"
    except Exception as e:
        return f"Unknown ({e})"


def format_bytes(b):
    for unit in ['B', 'KB', 'MB', 'GB', 'TB']:
        if b < 1024.0:
            return f"{b:.2f} {unit}"
        b /= 1024.0
    return f"{b:.2f} PB"


def format_seconds(seconds):
    hours, remainder = divmod(int(seconds), 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours}h {minutes}m {secs}s"


def get_internal_ip() -> str:
    """
    Returns the host's primary internal IPv4 address.

    Rather than resolving the hostname (which often resolves to 127.0.1.1 on Debian/Ubuntu systems),
    this probes the OS routing table using a dummy UDP socket to identify the primary outbound
    interface's IP without transmitting packets. If that fails or produces a loopback address,
    it inspects active network interfaces via psutil, filtering out loopback and virtual/container adapters.
    """
    # 1. Routing probe via UDP socket (does not transmit any packets over the network)
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.settimeout(0.5)
            s.connect(("8.8.8.8", 80))
            candidate = s.getsockname()[0]
            if candidate and not candidate.startswith("127."):
                return candidate
    except Exception:
        pass

    # 2. Inspect active network interfaces via psutil
    try:
        stats = psutil.net_if_stats() if hasattr(psutil, "net_if_stats") else {}
        addrs = psutil.net_if_addrs()

        candidates = []
        for iface, addr_list in addrs.items():
            iface_lower = iface.lower()
            if iface_lower.startswith(("lo", "docker", "veth", "virbr", "br-", "vboxnet", "vmnet", "cni", "flannel")):
                continue
            is_up = stats[iface].isup if iface in stats else True
            for addr in addr_list:
                if addr.family == socket.AF_INET and addr.address:
                    if not addr.address.startswith(("127.", "169.254.")):
                        # Prioritize physical/LAN/WLAN interfaces
                        priority = 2 if iface_lower.startswith(("eth", "en", "wl", "wlan")) else 1
                        candidates.append((priority, is_up, addr.address))

        candidates.sort(key=lambda x: (x[0], x[1]), reverse=True)
        if candidates:
            return candidates[0][2]
    except Exception:
        pass

    # 3. Fallback to hostname resolution
    try:
        ip = socket.gethostbyname(socket.gethostname())
        if ip:
            return ip
    except Exception:
        pass

    return "127.0.0.1"


class SystemTool(Tool):
    name = "System"
    icon = "⚙️"
    color = "#78909C"
    async_commands = ["create_backup"]
    sleep_exempt = False
    sleep_exempt_commands = ("contemplate", "read_manual")
    required_capabilities = (
        "interoception",
        "deliberation",
        "filesystem_agent",
        "webhooks",
        "credentials",
    )
    description = (
        "Provides internal system information, settings, backup snapshots, and Gemini TTS voice customization.\n"
        "WARNING: System information is highly sensitive and confidential. It must NEVER be shared, leaked, or exposed "
        "to external parties via social tools (e.g., Mastodon, WhatsApp, web uploads). This information is strictly for "
        "your internal diagnostic use or for communicating directly and privately to the user via the Speaker tool."
    )
    commands = [
        "platform_info (Returns host OS, uptime, CPU/RAM usage, and version.)",
        "settings (Inspects current agent configuration and voice settings.)",
        "get_external_ip (Queries current public IP address.)",
        "create_backup [target] [backup_location] (Starts .oaa snapshot for 'self' or 'all' agents in a background thread.)",
        "check_backup_status [backup_id] (Checks the progress and status of a background backup task.)",
        "kill_backup [backup_id] (Terminates a running background backup task if it freezes.)",
        "set_custom_voice <custom_prompt> [voice_model] (Sets custom directorial voice delivery style and optional base voice or custom Voice ID.)",
        "reset_voice (Restores voice settings to baseline user configuration.)",
        "generate_api_key <name> [scopes] [expires_in_days] (Generates an isolated API key for third-party pulse injection.)",
        "list_api_keys (Lists existing API keys with metadata, scopes, and expiration.)",
        "revoke_api_key <key_id> (Revokes an API key to permanently deny access.)",
        "api_docs (Returns complete Pulse Hook API documentation and integration curl recipes.)",
        "read_manual [topic] (Reads detailed Agent Manual documentation for a specific topic or 'index'.)",
        "contemplate (Spends an autonomous cognitive cycle contemplating/reasoning without taking external action.)",
        "sleep [reason] (Explicitly invokes a sleep cycle to consolidate and clear active session memory.)"
    ]

    def get_tool_declarations(self) -> List[Dict[str, Any]]:
        manual_enum = [
            "index",
            "memory",
            "browser",
            "terminal_files",
            "channels",
            "agency_pulses",
            "backups_api",
        ]
        cerebrum = getattr(self.orchestrator, "cerebrum", None) if self.orchestrator else None
        if cerebrum is not None and hasattr(cerebrum, "get_dynamic_manual_topics"):
            try:
                dyn_topics, _ = cerebrum.get_dynamic_manual_topics()
                for key in sorted(dyn_topics.keys()):
                    if key not in manual_enum:
                        manual_enum.append(key)
            except Exception:
                pass
        return [
            {
                "name": "System_platform_info",
                "description": "Return version, time, OS, hardware, logs, network, uptime. Confidential—never share externally.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {}
                }
            },
            {
                "name": "System_settings",
                "description": "Return agent settings.json. Confidential—never share externally.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {}
                }
            },
            {
                "name": "System_get_external_ip",
                "description": "Return public IP address. Confidential—never share externally.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {}
                }
            },
            {
                "name": "System_create_backup",
                "description": "Start async .oaa backup; returns backup_id (see manual 'backups_api').",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "target": {
                            "type": "STRING",
                            "description": "'self' (default) or 'all'."
                        },
                        "backup_location": {
                            "type": "STRING",
                            "description": "Output dir (omit for default)."
                        }
                    }
                }
            },
            {
                "name": "System_check_backup_status",
                "description": "Check backup progress and path.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "backup_id": {
                            "type": "STRING",
                            "description": "Backup ID (omit for latest)."
                        }
                    }
                }
            },
            {
                "name": "System_kill_backup",
                "description": "Cancel active backup.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "backup_id": {
                            "type": "STRING",
                            "description": "Backup ID (omit for active)."
                        }
                    }
                }
            },
            {
                "name": "System_set_custom_voice",
                "description": "Set custom Gemini TTS prompt/voice (positive imperative style; no markdown headers/negative rules; see manual 'backups_api').",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "custom_prompt": {
                            "type": "STRING",
                            "description": "Delivery style prompt."
                        },
                        "voice_model": {
                            "type": "STRING",
                            "description": "Prebuilt voice or Voice ID."
                        }
                    },
                    "required": ["custom_prompt"]
                }
            },
            {
                "name": "System_reset_voice",
                "description": "Reset TTS voice to baseline settings.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {}
                }
            },
            {
                "name": "System_generate_api_key",
                "description": "Create API key (shown once) for webhook pulses via +OA-XXXX-XXXX (call System_api_docs for webhook spec).",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "name": {
                            "type": "STRING",
                            "description": "Integration label."
                        },
                        "scopes": {
                            "type": "STRING",
                            "description": "Scopes (default 'pulse:inject')."
                        },
                        "expires_in_days": {
                            "type": "INTEGER",
                            "description": "Expiry days (omit for never)."
                        }
                    },
                    "required": ["name"]
                }
            },
            {
                "name": "System_list_api_keys",
                "description": "List Pulse Hook API keys.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {}
                }
            },
            {
                "name": "System_revoke_api_key",
                "description": "Revoke API key by ID or prefix.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "key_id": {
                            "type": "STRING",
                            "description": "Key ID or prefix."
                        }
                    },
                    "required": ["key_id"]
                }
            },
            {
                "name": "System_api_docs",
                "description": "Return Pulse Hook API docs, schemas, limits, and curl recipes.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {}
                }
            },
            {
                "name": "System_read_manual",
                "description": "Read manual guide or 'index' (skip loaded topics).",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "topic": {
                            "type": "STRING",
                            "description": "Topic key or 'index'.",
                            "enum": manual_enum
                        }
                    },
                    "required": ["topic"]
                }
            },
            *([] if self.is_low_token_mode() else [{
                "name": "System_contemplate",
                "description": "Contemplate deeply by escalating next-turn reasoning effort ('medium'|'high'|'max', auto-reverts; clamped under low-token or >=70% fatigue).",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "depth": {
                            "type": "STRING",
                            "description": "Optional depth: 'medium' (default), 'high', or 'max'.",
                            "enum": ["medium", "high", "max"]
                        },
                        "focus": {
                            "type": "STRING",
                            "description": "Optional deliberation focus."
                        }
                    }
                }
            }]),
            {
                "name": "System_sleep",
                "description": "Enter silent Memory Consolidation (Sleep Cycle), resetting context and fatigue to 0%, or arm/cancel a deferred idle sleep latch (e.g. idle with no near pulses, elevated fatigue, or end of a milestone).",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "reason": {
                            "type": "STRING",
                            "description": "Optional reason for memory consolidation."
                        },
                        "after_idle_minutes": {
                            "type": "NUMBER",
                            "description": "Optional idle delay in minutes (1-240) to arm an auto-sliding deferred sleep latch without ending the active turn. Omit or pass 0 for immediate sleep."
                        },
                        "cancel_deferred": {
                            "type": "BOOLEAN",
                            "description": "Set true to cancel a previously armed deferred sleep latch."
                        }
                    }
                }
            }
        ]

    def execute(self, command: str, *args, **kwargs) -> str:
        if command == "platform_info":
            return self._get_platform_info()
        elif command == "settings":
            return self._get_settings()
        elif command == "get_external_ip":
            return self._get_external_ip()
        elif command == "create_backup":
            return self._create_backup(*args, **kwargs)
        elif command in ["check_backup_status", "backup_status"]:
            return self._check_backup_status(*args, **kwargs)
        elif command in ["kill_backup", "cancel_backup"]:
            return self._kill_backup(*args, **kwargs)
        elif command == "set_custom_voice":
            return self._set_custom_voice(*args, **kwargs)
        elif command == "reset_voice":
            return self._reset_voice(*args, **kwargs)
        elif command == "generate_api_key":
            return self._generate_api_key(*args, **kwargs)
        elif command == "list_api_keys":
            return self._list_api_keys(*args, **kwargs)
        elif command == "revoke_api_key":
            return self._revoke_api_key(*args, **kwargs)
        elif command in ["api_docs", "get_api_documentation"]:
            return self._get_api_docs(*args, **kwargs)
        elif command == "read_manual":
            return self._read_manual(*args, **kwargs)
        elif command == "contemplate":
            return self._contemplate(*args, **kwargs)
        elif command in ["sleep", "sleep_cycle"]:
            return self._sleep(*args, **kwargs)
        return f"Unknown command: {command}"

    def _get_platform_info(self) -> str:
        info = []
        info.append("=== Open Amity ===")
        info.append(f"Version: {__version__}")
        now = datetime.now().astimezone()
        tz_str = f" ({now.tzname()})" if now.tzname() else ""
        info.append(f"Current Date & Time: {now.strftime('%A, %Y-%m-%d %H:%M:%S')}{tz_str}")

        try:
            amity_uptime = time.time() - psutil.Process(os.getpid()).create_time()
            info.append(f"Amity Uptime: {format_seconds(amity_uptime)}")
        except Exception:
            pass

        info.append(f"Python Version: {platform.python_version()}")

        info.append("\n=== Operating System ===")
        info.append(
            f"OS: {platform.system()} {platform.release()} ({platform.version()})")

        try:
            os_uptime = time.time() - psutil.boot_time()
            info.append(f"OS Uptime: {format_seconds(os_uptime)}")
        except Exception:
            pass

        info.append(f"Active User: {getpass.getuser()}")
        info.append(f"Hostname: {platform.node()}")

        info.append("\n=== Hardware ===")
        info.append(f"Processor: {platform.processor()}")
        try:
            info.append(
                f"CPU Count: {psutil.cpu_count(logical=False)} cores / {psutil.cpu_count(logical=True)} threads")
            info.append(f"CPU Usage: {psutil.cpu_percent()}%")
        except Exception:
            pass

        try:
            mem = psutil.virtual_memory()
            info.append(
                f"RAM: {format_bytes(mem.used)} / {format_bytes(mem.total)} ({mem.percent}%)")
        except Exception:
            pass

        try:
            disk = psutil.disk_usage('/')
            info.append(
                f"Storage (/): {format_bytes(disk.used)} / {format_bytes(disk.total)} ({disk.percent}%)")
        except Exception:
            pass

        try:
            temps = psutil.sensors_temperatures()
            if temps:
                temp_info = []
                for name, entries in temps.items():
                    for entry in entries:
                        temp_info.append(f"{name}: {entry.current}°C")
                if temp_info:
                    info.append(f"Temperatures: {', '.join(temp_info)}")
        except Exception:
            pass

        try:
            battery = psutil.sensors_battery()
            if battery:
                info.append(
                    f"Battery: {battery.percent}% (Plugged in: {battery.power_plugged})")
        except Exception:
            pass

        info.append("\n=== Network & Peripherals ===")
        try:
            internal_ip = get_internal_ip()
            info.append(f"Internal IP: {internal_ip}")
        except Exception:
            pass

        info.append(f"Microphone Available: {is_microphone_available()}")

        info.append("\n=== File Locations ===")
        global_log = os.path.join(
            paths.get_app_data_dir(), "logs", "open_amity.log")

        agent_id = None
        if self.orchestrator:
            agent_id = self.orchestrator.agent_id

        if agent_id:
            agent_log = os.path.join(paths.get_agent_data_dir(
                agent_id), "logs", "open_amity.log")
            info.append(f"Agent Log File: {agent_log}")

        info.append(f"General Log File: {global_log}")

        if self.orchestrator and getattr(self.orchestrator, "settings_manager", None):
            info.append(
                f"Settings File: {self.orchestrator.settings_manager.settings_file}")

        return "\n".join(info)

    def _get_settings(self) -> str:
        if self.orchestrator and getattr(self.orchestrator, "settings_manager", None):
            settings_dict = self.orchestrator.settings_manager.settings
            try:
                return json.dumps(settings_dict, indent=2)
            except Exception as e:
                return f"Error serializing settings: {e}"
        return "Error: Settings manager not available."

    def _get_external_ip(self) -> str:
        try:
            req = urllib.request.Request("https://api.ipify.org")
            with urllib.request.urlopen(req, timeout=5) as response:
                ip = response.read().decode('utf-8').strip()
                return f"External IP: {ip}"
        except Exception as e:
            return f"Error fetching external IP: {e}"

    def _create_backup(self, *args, **kwargs) -> str:
        target = kwargs.get("target", "self")
        if isinstance(target, str):
            target = target.strip().lower()
        else:
            target = "self"

        custom_dest = kwargs.get("backup_location")
        if custom_dest and isinstance(custom_dest, str):
            custom_dest = custom_dest.strip()
            if not custom_dest:
                custom_dest = None

        from core.backup_manager import (
            create_agent_backup,
            create_all_backups,
            get_default_backup_location,
            BackupTaskManager
        )

        dest_dir = custom_dest or get_default_backup_location()
        call_id = kwargs.get("_call_id")
        wait = kwargs.get("wait", False)

        task_mgr = BackupTaskManager.get_instance()

        # Check if an active backup is already running
        active_task = task_mgr.get_active_task()
        if active_task:
            return (
                f"Error: A backup task ('{active_task.task_id}') is already in progress "
                f"({active_task.percent:.1f}% complete). Please wait for it to complete or "
                f"terminate it using System_kill_backup before starting a new backup."
            )

        agent_id = None
        if self.orchestrator:
            agent_id = getattr(self.orchestrator, "agent_id", None)
        if target != "all" and not agent_id:
            return "Error: Agent ID is not available from orchestrator to perform self backup."

        task = task_mgr.create_task(
            target=target,
            agent_id=agent_id,
            destination_dir=dest_dir,
            call_id=call_id
        )

        def runner():
            def on_progress(filename: str, cur_idx: int, total_idx: int):
                task.current_file = filename
                task.current_file_index = cur_idx
                task.total_files = total_idx
                if total_idx > 0:
                    task.percent = round((cur_idx / total_idx) * 100.0, 1)

            try:
                task.status = "in_progress"
                if target == "all":
                    paths_created = create_all_backups(
                        destination_dir=dest_dir,
                        progress_callback=on_progress,
                        cancel_event=task.cancel_event
                    )
                    task.created_paths = paths_created
                    if task.cancel_event.is_set():
                        task.status = "cancelled"
                    elif paths_created:
                        task.status = "completed"
                    else:
                        task.status = "failed"
                        task.error = "No backups could be created."
                else:
                    path_created = create_agent_backup(
                        agent_id,
                        destination_dir=dest_dir,
                        progress_callback=on_progress,
                        cancel_event=task.cancel_event
                    )
                    task.created_paths = [path_created]
                    task.status = "completed"
                task.end_time = time.time()
                if task.total_files > 0:
                    task.percent = 100.0

            except InterruptedError:
                task.status = "cancelled"
                task.end_time = time.time()
            except Exception as e:
                task.status = "failed"
                task.error = f"{type(e).__name__}: {str(e)}"
                task.end_time = time.time()
            finally:
                # Dismiss tool pip if call_id is active
                if task.call_id and hasattr(self, 'orchestrator') and self.orchestrator and hasattr(self.orchestrator, 'on_tool_finished'):
                    try:
                        self.orchestrator.on_tool_finished.emit(task.call_id)
                    except Exception:
                        pass

                # Send system notification pulse to agent
                if hasattr(self, 'orchestrator') and self.orchestrator and hasattr(self.orchestrator, 'pulse_engine') and self.orchestrator.pulse_engine:
                    try:
                        if task.status == "completed":
                            created_str = ", ".join(os.path.basename(p) for p in task.created_paths)
                            prompt = (
                                f"[SYSTEM_NOTIFICATION] Background Backup Task '{task.task_id}' completed successfully in {task.get_elapsed_seconds():.1f}s.\n"
                                f"Created archive(s): {created_str}\n"
                                f"Destination: {task.destination_dir}"
                            )
                            self.orchestrator.pulse_engine.trigger_pulse.emit(prompt, purpose="Backup completed")
                        elif task.status == "failed":
                            prompt = (
                                f"[SYSTEM_NOTIFICATION] Background Backup Task '{task.task_id}' failed after {task.get_elapsed_seconds():.1f}s.\n"
                                f"Error: {task.error}"
                            )
                            self.orchestrator.pulse_engine.trigger_pulse.emit(prompt, purpose="Backup failed")
                        elif task.status == "cancelled":
                            prompt = (
                                f"[SYSTEM_NOTIFICATION] Background Backup Task '{task.task_id}' was cancelled/killed."
                            )
                            self.orchestrator.pulse_engine.trigger_pulse.emit(prompt, purpose="Backup cancelled")
                    except Exception:
                        pass

        thread = threading.Thread(target=runner, name=f"BackupWorker-{task.task_id}", daemon=True)
        task.thread = thread
        thread.start()

        if wait:
            thread.join()
            if task.status == "completed":
                if target == "all":
                    lines = [f"Successfully created backup(s) for all agents in '{dest_dir}':"]
                    for p in task.created_paths:
                        sz = format_bytes(os.path.getsize(p)) if os.path.exists(p) else "0 B"
                        lines.append(f"- {os.path.basename(p)} ({sz}) -> {p}")
                    return "\n".join(lines)
                else:
                    path_created = task.created_paths[0] if task.created_paths else ""
                    sz = format_bytes(os.path.getsize(path_created)) if os.path.exists(path_created) else "0 B"
                    return f"Successfully created backup snapshot:\n- {os.path.basename(path_created)} ({sz})\nPath: {path_created}"
            elif task.status == "cancelled":
                return f"Backup task '{task.task_id}' was cancelled."
            else:
                return f"Error creating backup: {task.error}"

        return (
            f"Backup process started in background with ID: '{task.task_id}' "
            f"(Target: '{target}', Destination: '{dest_dir}'). "
            f"You can check its progress using System_check_backup_status or kill it using System_kill_backup if it freezes. "
            f"You will receive a system notification pulse when it finishes."
        )

    def _check_backup_status(self, *args, **kwargs) -> str:
        from core.backup_manager import BackupTaskManager
        task_id = kwargs.get("backup_id") or (args[0] if args else None)
        task_mgr = BackupTaskManager.get_instance()
        task = task_mgr.get_task(task_id)
        if not task:
            if task_id:
                return f"Error: No backup task found with ID '{task_id}'."
            return "No backup tasks have been initiated yet in this session."
        return task.to_status_summary()

    def _kill_backup(self, *args, **kwargs) -> str:
        from core.backup_manager import BackupTaskManager
        task_id = kwargs.get("backup_id") or (args[0] if args else None)
        task_mgr = BackupTaskManager.get_instance()
        if task_id:
            task = task_mgr.get_task(task_id)
            if not task:
                return f"Error: No backup task found with ID '{task_id}'."
        else:
            task = task_mgr.get_active_task()
            if not task:
                task = task_mgr.get_task()
                if not task:
                    return "No backup tasks found to kill."
                if not task.is_active():
                    return f"Backup task '{task.task_id}' is already {task.status}."

        if not task.is_active():
            return f"Backup task '{task.task_id}' is not running (status: {task.status})."

        task.cancel()
        if task.call_id and hasattr(self, 'orchestrator') and self.orchestrator and hasattr(self.orchestrator, 'on_tool_finished'):
            try:
                self.orchestrator.on_tool_finished.emit(task.call_id)
            except Exception:
                pass

        return (
            f"Backup task '{task.task_id}' has been signalled to terminate and cancelled. "
            f"Temporary staging files are being cleaned up."
        )

    def _get_settings_manager(self):
        if self.orchestrator and getattr(self.orchestrator, "settings_manager", None):
            return self.orchestrator.settings_manager
        from core.settings_manager import SettingsManager
        agent_id = self.orchestrator.agent_id if self.orchestrator else None
        return SettingsManager(agent_id=agent_id)

    def _set_custom_voice(self, *args, **kwargs) -> str:
        custom_prompt = kwargs.get("custom_prompt", "")
        if not custom_prompt and args:
            custom_prompt = args[0]
        custom_prompt = str(custom_prompt).strip() if custom_prompt else ""

        if not custom_prompt:
            return (
                "Error: custom_prompt parameter is required. "
                "Call System_read_manual(topic='backups_api') for Gemini TTS voice prompt guidelines."
            )

        sm = self._get_settings_manager()
        allow_override = sm.get("core.tts.gemini.allow-agent-override", True)
        if not allow_override:
            return "Permission denied: The user has disabled autonomous voice modification in the Agent Voice settings."

        voice_model = kwargs.get("voice_model", "")
        if not voice_model and len(args) > 1:
            voice_model = args[1]
        voice_model = str(voice_model).strip() if voice_model else ""

        # Sanitize prompt (remove legacy syntax like {transcript} or trailing colons)
        clean_prompt = custom_prompt.replace("{transcript}", "").strip().rstrip(":").strip()

        sm.set("core.tts.gemini.override-prompt", True)
        sm.set("core.tts.gemini.custom-prompt", clean_prompt)

        if voice_model:
            sm.set("core.tts.gemini.model-name", voice_model)
            if voice_model.startswith("voice_"):
                sm.set("core.tts.gemini.voice-selection-mode", "custom_voice_id")
                sm.set("core.tts.gemini.custom-voice-id", voice_model)
            else:
                sm.set("core.tts.gemini.voice-selection-mode", "prebuilt")

        sm.save()

        msg = f"Custom voice delivery style successfully activated: '{clean_prompt}'."
        if voice_model:
            msg += f" Base voice model set to '{voice_model}'."
        if re.search(r"(^|\n)\s*#", clean_prompt) or re.search(r"\b(do not|don't|never)\b", clean_prompt, re.IGNORECASE):
            msg += (
                " Note: Avoid markdown headers or negative rules in TTS voice prompts; "
                "call System_read_manual(topic='backups_api') for formatting guidelines."
            )
        return msg

    def _reset_voice(self, *args, **kwargs) -> str:
        sm = self._get_settings_manager()
        sm.set("core.tts.gemini.override-prompt", False)
        sm.save()
        return "Voice settings successfully reset to the user-defined baseline configuration (accent, gender, age, and style)."

    def _get_agent_id(self) -> Optional[str]:
        if self.orchestrator and getattr(self.orchestrator, "agent_id", None):
            return self.orchestrator.agent_id
        return None

    def _get_agent_uid(self) -> str:
        agent_id = self._get_agent_id()
        if not agent_id:
            return "+OA-UNKNOWN"
        sm = self._get_settings_manager()
        uid = sm.get("core.agent.uid", "")
        if not uid:
            from core.uid_generator import generate_agent_uid
            uid = generate_agent_uid()
            sm.set("core.agent.uid", uid)
            sm.save()
        return uid

    def _get_hook_server_url(self) -> str:
        from core.config_manager import ConfigManager
        cm = ConfigManager()
        host = cm.get("pulse-hooks.host", "127.0.0.1")
        port = cm.get("pulse-hooks.port", 7965)
        return f"http://{host}:{port}"

    def _generate_api_key(self, *args, **kwargs) -> str:
        agent_id = self._get_agent_id()
        if not agent_id:
            return "Error: Agent ID not available for API key generation."

        name = kwargs.get("name", "")
        if not name and args:
            name = args[0]
        name = str(name).strip() if name else ""
        if not name:
            return "Error: 'name' parameter is required for API key generation (e.g. 'HomeAssistant')."

        scopes_raw = kwargs.get("scopes", "")
        if not scopes_raw and len(args) > 1:
            scopes_raw = args[1]
        if scopes_raw and isinstance(scopes_raw, str):
            scopes = [s.strip() for s in scopes_raw.split(",") if s.strip()]
        elif isinstance(scopes_raw, list):
            scopes = scopes_raw
        else:
            scopes = ["pulse:inject"]

        expires_in_days = kwargs.get("expires_in_days", None)
        if expires_in_days is None and len(args) > 2:
            expires_in_days = args[2]
        if expires_in_days is not None:
            try:
                expires_in_days = int(expires_in_days)
            except (ValueError, TypeError):
                expires_in_days = None

        from core.api_key_manager import ApiKeyManager
        key_mgr = ApiKeyManager(agent_id=agent_id)
        record, raw_key = key_mgr.generate_key(
            name=name,
            scopes=scopes,
            expires_in_days=expires_in_days
        )

        agent_uid = self._get_agent_uid()
        server_url = self._get_hook_server_url()
        endpoint = f"{server_url}/api/v1/agents/{agent_uid}/pulses"

        exp_label = record.get("expires_at") if record.get("expires_at") else "Never (Indefinite)"

        res = [
            "=== API Key Successfully Generated ===",
            f"Key ID:       {record['key_id']}",
            f"Name:         {record['name']}",
            f"Scopes:       {', '.join(record['scopes'])}",
            f"Expires At:   {exp_label}",
            f"Created At:   {record['created_at']}",
            "",
            "CRITICAL SECURITY NOTICE:",
            f"API Key: {raw_key}",
            "Store or provide this key to your external service immediately.",
            "This secret token is NEVER stored in plaintext and CANNOT be retrieved again!",
            "",
            "=== Ready-to-Use Integration Recipe ===",
            f"Target Agent UID: {agent_uid}",
            f"Endpoint:         {endpoint}",
            "",
            "Example cURL Command:",
            f'curl -X POST "{endpoint}" \\',
            f'  -H "Authorization: Bearer {raw_key}" \\',
            '  -H "Content-Type: application/json" \\',
            '  -d \'{',
            f'    "title": "Alert from {name}",',
            '    "context": "External event details and instructions for the agent.",',
            '    "recurrence": "none"',
            '  }\'',
            "",
            "Rate Limit Notice: Maximum 1 pulse per 60 seconds per agent. Schedule collisions within +/- 1 minute are rejected."
        ]
        return "\n".join(res)

    def _list_api_keys(self, *args, **kwargs) -> str:
        agent_id = self._get_agent_id()
        if not agent_id:
            return "Error: Agent ID not available."

        from core.api_key_manager import ApiKeyManager
        key_mgr = ApiKeyManager(agent_id=agent_id)
        keys = key_mgr.list_keys(include_revoked=True)
        if not keys:
            return "No API keys are currently configured for this agent."

        lines = ["=== Agent API Keys ==="]
        now = datetime.now()
        for k in keys:
            status = "Active"
            if k.get("revoked", False):
                status = "Revoked"
            elif k.get("expires_at"):
                try:
                    exp_dt = datetime.fromisoformat(k["expires_at"])
                    if exp_dt.tzinfo is not None:
                        exp_dt = exp_dt.astimezone().replace(tzinfo=None)
                    if exp_dt <= now:
                        status = "Expired"
                except (ValueError, TypeError):
                    pass

            exp_str = k.get("expires_at") or "Never"
            last_used = k.get("last_used_at") or "Never"
            lines.append(
                f"- [{status}] ID: {k.get('key_id')} | Name: '{k.get('name')}' | Prefix: {k.get('key_prefix')} | "
                f"Scopes: {', '.join(k.get('scopes', []))} | Expires: {exp_str} | Last Used: {last_used}"
            )
        return "\n".join(lines)

    def _revoke_api_key(self, *args, **kwargs) -> str:
        agent_id = self._get_agent_id()
        if not agent_id:
            return "Error: Agent ID not available."

        key_id = kwargs.get("key_id", "")
        if not key_id and args:
            key_id = args[0]
        key_id = str(key_id).strip() if key_id else ""
        if not key_id:
            return "Error: 'key_id' parameter is required to revoke an API key."

        from core.api_key_manager import ApiKeyManager
        key_mgr = ApiKeyManager(agent_id=agent_id)
        success = key_mgr.revoke_key(key_id)
        if success:
            return f"API key '{key_id}' successfully revoked. All external requests using this key will be denied immediately."
        return f"Error: API key '{key_id}' not found."

    def _get_api_docs(self, *args, **kwargs) -> str:
        agent_uid = self._get_agent_uid()
        server_url = self._get_hook_server_url()

        docs = [
            "=== Open Amity Pulse Hook API Documentation ===",
            "",
            "### 1. Overview",
            "The Open Amity Pulse Hook System provides a secure HTTP REST interface for third-party applications,",
            "services, IoT sensors, Home Assistant automations, and GitHub webhooks to inject autonomy pulses",
            "into an agent's pulse database using their Crockford Base32 UID.",
            "",
            f"Base Server URL: {server_url}",
            f"Your Agent UID:  {agent_uid}",
            "",
            "### 2. Endpoints",
            f"1. POST /api/v1/agents/{agent_uid}/pulses",
            f"   (Alias: POST /api/v1/pulses/{agent_uid})",
            "   Injects an autonomy pulse into your pulse queue.",
            "",
            "2. GET /api/v1/health",
            "   Probe health and server status. No authentication required.",
            "",
            "### 3. Authentication & Headers",
            "- Header: 'Authorization: Bearer <API_KEY>' OR 'X-API-Key: <API_KEY>'",
            "- Header: 'Content-Type: application/json'",
            "- Note: Generate API keys using the 'System_generate_api_key' command.",
            "",
            "### 4. Request Body Schema (POST /api/v1/agents/{agent_uid}/pulses)",
            "- title: (String, required, 1-256 chars) A concise title describing the event.",
            "- context: (String, required, 1-65536 chars) Complete background details and instructions.",
            "- scheduled_time: (String, optional, ISO-8601) Target execution time. Defaults to now (immediate pulse).",
            "- recurrence: (String, optional) One of 'none', 'daily', 'weekly', 'monthly'. Defaults to 'none'.",
            "",
            "### 5. Rate Limiting & Anti-Collision Guards",
            "- 60-Second Injection Cooldown: An agent can receive at most 1 pulse injection every 60 seconds.",
            "  If exceeded, returns HTTP 429 RATE_LIMITED with a 'Retry-After' header and retry_after count.",
            "- 1-Minute Anti-Collision Guard: If the requested scheduled_time falls within +/- 60 seconds of",
            "  an existing pending/recurring pulse in your pulses.db, it is rejected with HTTP 409 PULSE_COLLISION.",
            "",
            "### 6. Consistent Error Codes",
            "- MISSING_API_KEY (401): Missing Authorization or X-API-Key header.",
            "- INVALID_API_KEY (401): Provided API key is incorrect, revoked, or expired.",
            "- FORBIDDEN_SCOPE (403): Key lacks 'pulse:inject' scope.",
            "- INVALID_UID (400): UID syntax does not match +OA-XXXX-XXXX.",
            "- AGENT_NOT_FOUND (404): No agent exists matching the requested UID.",
            "- AGENT_PAUSED (409): Target agent is currently offline/paused.",
            "- RATE_LIMITED (429): Injected within 60s of previous pulse.",
            "- PULSE_COLLISION (409): Target time collides within +/- 60s of existing pulse.",
            "- INVALID_PAYLOAD (400): Malformed JSON or invalid schema values.",
            "- PAYLOAD_TOO_LARGE (413): Payload exceeds 128KB.",
            "",
            "### 7. Example cURL Recipe",
            f'curl -X POST "{server_url}/api/v1/agents/{agent_uid}/pulses" \\',
            '  -H "Authorization: Bearer oa_sec_YOUR_KEY_HERE" \\',
            '  -H "Content-Type: application/json" \\',
            '  -d \'{',
            '    "title": "Home Security Warning",',
            '    "context": "Front motion sensor triggered while in Away mode.",',
            '    "recurrence": "none"',
            '  }\''
        ]
        return "\n".join(docs)

    def _read_manual(self, topic: str = "", *args, **kwargs) -> str:
        """Returns detailed Agent Manual documentation for the requested topic."""
        if not topic and args:
            topic = str(args[0])
        cerebrum = getattr(self.orchestrator, "cerebrum", None) if self.orchestrator else None
        if cerebrum and hasattr(cerebrum, "read_manual"):
            return cerebrum.read_manual(topic)
        from core.cerebrum import read_manual_topic
        return read_manual_topic(topic=topic)

    def _contemplate(
        self,
        *args,
        depth: Optional[str] = None,
        focus: str = "",
        **kwargs,
    ) -> str:
        """Escalates single-turn cognitive reasoning effort via `set_turn_effort_override()`.

        Backward-compatible with zero arguments (defaults to `depth="medium"`).
        Clamps to `"low"` when `core.low-token-mode` is active, fatigue >= 70%, or
        rolling household budget posture is tight. All elevated reasoning tokens flow
        honestly into `tokens_consumed` -> `add_fatigue()`, and the override auto-reverts
        unconditionally after one turn (including on error or user stop).
        """
        if args:
            first_arg = str(args[0]).strip()
            if first_arg.lower() in ("low", "medium", "high", "max"):
                if depth is None:
                    depth = first_arg
                if len(args) > 1 and not focus:
                    focus = str(args[1])
            elif not focus:
                focus = first_arg

        requested = str(depth if depth is not None else "medium").strip().lower() or "medium"
        if requested not in ("low", "medium", "high", "max"):
            return (
                f"Error: Invalid contemplation depth '{requested}'. "
                "Expected 'medium', 'high', or 'max'."
            )

        focus_clean = str(focus or "").strip()

        # Check low-token-mode, fatigue ceiling (core.deliberation.council_fatigue_cutoff, default 0.70),
        # contemplate_max_depth, and Step 5 rolling household budget posture
        is_low_token = False
        budget_posture = ""
        contemplate_max_depth = "max"
        fatigue_cutoff = 0.70
        try:
            sm = self._get_settings_manager() if self.orchestrator is not None else None
        except Exception:
            sm = None
        if sm is not None:
            try:
                is_low_token = bool(sm.get("core.low-token-mode", False))
                budget_posture = str(sm.get("core.budget.posture", "") or "").strip().lower()
                raw_max = str(sm.get("core.deliberation.contemplate_max_depth", "max") or "max").strip().lower()
                if raw_max in ("medium", "high", "max"):
                    contemplate_max_depth = raw_max
                raw_cut = sm.get("core.deliberation.council_fatigue_cutoff", 0.70)
                if isinstance(raw_cut, (int, float)) and not isinstance(raw_cut, bool):
                    fatigue_cutoff = max(0.30, min(0.90, float(raw_cut)))
            except Exception:
                pass
        elif getattr(self, "facade", None) is not None:
            is_low_token = bool(self.facade.get_setting("core.low-token-mode", False))
            budget_posture = str(self.facade.get_setting("core.budget.posture", "") or "").strip().lower()
            raw_max = str(self.facade.get_setting("core.deliberation.contemplate_max_depth", "max") or "max").strip().lower()
            if raw_max in ("medium", "high", "max"):
                contemplate_max_depth = raw_max
            raw_cut = self.facade.get_setting("core.deliberation.council_fatigue_cutoff", 0.70)
            if isinstance(raw_cut, (int, float)) and not isinstance(raw_cut, bool):
                fatigue_cutoff = max(0.30, min(0.90, float(raw_cut)))

        # Resolve live rolling household budget posture (TelemetryStore + rolling caps)
        if self.orchestrator is not None and hasattr(self.orchestrator, "get_household_budget_posture"):
            try:
                live_posture = str(self.orchestrator.get_household_budget_posture() or "").strip().lower()
                if live_posture:
                    budget_posture = live_posture
            except Exception:
                pass
        elif sm is not None and not budget_posture:
            try:
                daily_cap = int(sm.get("core.budget.rolling_daily_token_cap", 0) or 0)
                weekly_cap = int(sm.get("core.budget.rolling_weekly_token_cap", 0) or 0)
                if daily_cap > 0 or weekly_cap > 0:
                    from core.interoception import compute_household_budget_dimension
                    ts = getattr(self.orchestrator, "telemetry_store", None) if self.orchestrator is not None else None
                    if ts is None and self._get_agent_id():
                        from core.telemetry_store import TelemetryStore
                        ts = TelemetryStore(agent_id=self._get_agent_id())
                    usage = ts.get_rolling_token_usage() if ts is not None else {}
                    budget_dim = compute_household_budget_dimension(
                        token_usage=usage,
                        rolling_daily_token_cap=daily_cap,
                        rolling_weekly_token_cap=weekly_cap,
                    )
                    budget_posture = str(budget_dim.get("posture", "") or "").strip().lower()
            except Exception:
                pass

        fatigue = 0.0
        if self.orchestrator is not None and hasattr(self.orchestrator, "get_fatigue"):
            try:
                fatigue = float(self.orchestrator.get_fatigue())
            except Exception:
                fatigue = 0.0
        elif getattr(self, "facade", None) is not None and self.facade.has_capability("interoception"):
            try:
                fatigue = float(self.facade.get_fatigue())
            except Exception:
                fatigue = 0.0

        depth_rank = {"low": 0, "medium": 1, "high": 2, "max": 3}
        effective = requested
        clamp_reason = ""
        if is_low_token and requested != "low":
            effective = "low"
            clamp_reason = "core.low-token-mode is active"
        elif fatigue >= fatigue_cutoff and requested != "low":
            effective = "low"
            clamp_reason = f"fatigue is {fatigue * 100.0:.0f}% (>= {fatigue_cutoff * 100.0:.0f}% threshold)"
        elif budget_posture in ("cap_reached", "hard_cap", "exhausted") and requested != "low":
            effective = "low"
            clamp_reason = f"household budget posture is '{budget_posture}'"
        elif budget_posture in ("conserve", "tight") and requested in ("high", "max"):
            effective = "low"
            clamp_reason = f"household budget posture is '{budget_posture}'"
        elif depth_rank.get(requested, 1) > depth_rank.get(contemplate_max_depth, 3):
            effective = contemplate_max_depth
            clamp_reason = f"core.deliberation.contemplate_max_depth is '{contemplate_max_depth}'"

        applied = False
        worker = None
        if self.orchestrator is not None:
            worker = (
                getattr(self.orchestrator, "cognitive_worker", None)
                or getattr(self.orchestrator, "gemini_worker", None)
            )
        if worker is not None and hasattr(worker, "set_turn_effort_override"):
            worker.set_turn_effort_override(effective)
            applied = True
        elif getattr(self, "facade", None) is not None and self.facade.has_capability("deliberation"):
            res = self.facade.request_effort_override(effective)
            applied = res is not None

        # Emit strictly non-PII deliberation telemetry event (Step 12 §3.4)
        try:
            ts_store = getattr(self.orchestrator, "telemetry_store", None) if self.orchestrator is not None else None
            if ts_store is not None and hasattr(ts_store, "record_deliberation_event"):
                ts_store.record_deliberation_event(
                    kind="contemplate",
                    effort_depth=effective,
                    stance_count=0,
                    tokens_spent=0,
                    cross_model_used=False,
                    elapsed_ms=0,
                    aborted=False,
                    skipped_reason="",
                )
            elif getattr(self, "facade", None) is not None and self.facade.has_capability("deliberation") and hasattr(self.facade, "record_deliberation_event"):
                self.facade.record_deliberation_event(
                    kind="contemplate",
                    effort_depth=effective,
                    stance_count=0,
                    tokens_spent=0,
                    cross_model_used=False,
                    elapsed_ms=0,
                    aborted=False,
                    skipped_reason="",
                )
            elif self._get_agent_id():
                from core.telemetry_store import TelemetryStore
                TelemetryStore(agent_id=self._get_agent_id()).record_deliberation_event(
                    kind="contemplate",
                    effort_depth=effective,
                    stance_count=0,
                    tokens_spent=0,
                    cross_model_used=False,
                    elapsed_ms=0,
                    aborted=False,
                    skipped_reason="",
                )
        except Exception:
            pass

        # Concise local log trace (never polluting Speaker_*)
        clamp_tag = f", clamped_from={requested}" if clamp_reason else ""
        logging.getLogger("tool.System").info(
            f"[Contemplate escalated: depth={effective}{clamp_tag}, applied={applied}]"
        )

        focus_clause = f" Focus: {focus_clean}." if focus_clean else ""
        if clamp_reason:
            return (
                f"Contemplation depth clamped from '{requested}' to '{effective}' ({clamp_reason})."
                f"{focus_clause} Single-turn effort set to '{effective}' and will auto-revert after the next turn."
            )
        if applied:
            return (
                f"Contemplation armed: next-turn reasoning effort escalated to '{effective}' "
                f"(auto-reverts after one turn; all tokens billed to fatigue).{focus_clause}"
            )
        return f"Contemplation cycle completed (depth='{effective}').{focus_clause}"

    def _sleep(
        self,
        reason: Optional[str] = None,
        after_idle_minutes: Optional[float] = None,
        cancel_deferred: bool = False,
        *args,
        **kwargs,
    ) -> str:
        """
        Initiates an immediate Memory Consolidation (Sleep Cycle), or arms/cancels a deferred idle sleep latch.
        """
        if self.orchestrator:
            if getattr(self.orchestrator, '_is_sleep_cycle', False):
                return "Error: Memory consolidation (Sleep Cycle) is already in progress."
            if getattr(self.orchestrator, 'is_paused', False):
                return "Error: Agent is paused."

            if bool(cancel_deferred):
                if hasattr(self.orchestrator, 'cancel_deferred_sleep'):
                    cancelled = self.orchestrator.cancel_deferred_sleep()
                    if cancelled:
                        return "Deferred sleep latch cancelled."
                    return "No deferred sleep latch was armed."
                return "Deferred sleep latch cancelled."

            if after_idle_minutes is not None:
                try:
                    delay_val = float(after_idle_minutes)
                except (TypeError, ValueError):
                    return "Error: after_idle_minutes must be a valid number."
                if delay_val > 0:
                    if hasattr(self.orchestrator, 'arm_deferred_sleep'):
                        latch = self.orchestrator.arm_deferred_sleep(
                            after_idle_minutes=delay_val,
                            reason=reason,
                        )
                        armed_delay = latch.get("after_idle_minutes", delay_val) if isinstance(latch, dict) else delay_val
                        return (
                            f"Deferred sleep latch armed for {armed_delay:g} minutes of inactivity. "
                            "Continuing active turn normally."
                        )
                    return "Error: Deferred sleep latch is not supported by orchestrator."

            if hasattr(self.orchestrator, 'trigger_sleep_cycle'):
                success = self.orchestrator.trigger_sleep_cycle(reason=reason)
                if success:
                    return "Sleep cycle initiated. Concluding active turn to begin Memory Consolidation (Sleep Cycle)..."
                else:
                    return "Error: Failed to initiate sleep cycle."
            elif hasattr(self.orchestrator, 'pulse_engine') and self.orchestrator.pulse_engine:
                title = "Sleep Cycle (Memory Consolidation)"
                context = (
                    "You have explicitly initiated an autonomous Memory Consolidation (Sleep Cycle)"
                    + (f": {reason}. " if reason else ". ")
                    + "Follow the Two-Beat Protocol silently without invoking any Speaker tool."
                )
                self.orchestrator.pulse_engine.fire_pulse(title, context, "sleep_cycle")
                return "Sleep cycle initiated. Concluding active turn to begin Memory Consolidation (Sleep Cycle)..."

        return "Sleep cycle initiated."


