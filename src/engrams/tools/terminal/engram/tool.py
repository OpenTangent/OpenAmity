import subprocess
import os
import signal
import logging
import threading
import time
import tempfile
from typing import List, Dict, Any
from core.cerebrum import Tool
from core.file_ops import format_file_size, read_text_file


def _signal_process_group(process, sig) -> bool:
    """Send ``sig`` to the whole process group led by ``process``.

    Processes are launched with ``start_new_session=True`` so ``pgid == pid``.
    Falls back to signalling only the top-level PID when the group cannot be
    signalled (e.g. ``PermissionError`` for root-owned ``sudo`` children).
    Returns True if a signal was delivered.
    """
    pid = getattr(process, "pid", None)
    if not pid:
        return False
    try:
        pgid = os.getpgid(pid)
    except ProcessLookupError:
        # Leader already reaped; the group id is still the original pid.
        pgid = pid
    except OSError:
        pgid = pid
    try:
        os.killpg(pgid, sig)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        try:
            process.send_signal(sig)
            return True
        except (ProcessLookupError, PermissionError, OSError):
            return False
    except OSError:
        return False


def _terminate_process_group(process, grace: float = 2.0) -> None:
    """SIGTERM the process group, wait ``grace`` seconds, then SIGKILL it."""
    _signal_process_group(process, signal.SIGTERM)
    deadline = time.time() + grace
    while time.time() < deadline:
        if process.poll() is not None:
            break
        time.sleep(0.05)
    # Always SIGKILL the group: the leader may have exited while children linger.
    _signal_process_group(process, signal.SIGKILL)


class TerminalSkill(Tool):
    name = "Terminal"
    icon = "💻"
    color = "#F39C12"
    async_commands = ["run_async"]
    sleep_exempt = False
    required_capabilities = ('subprocess', 'filesystem_docs', 'filesystem_agent')
    description = "Allows the agent to execute bash commands on the local system."
    commands = ["run", "run_async", "check_status", "kill_task", "flag_for_backup", "read_file"]

    def __init__(self, orchestrator=None):
        super().__init__(orchestrator)
        self.persistent_sessions = {}
        self.tasks = {}
        self.task_counter = 0
        self.lock = threading.Lock()

    def get_tool_declarations(self) -> List[Dict[str, Any]]:
        return [
            {
                "name": "Terminal_run",
                "description": "Run bash command synchronously (30s timeout). Prefer Terminal_read_file for reading.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "command_str": {
                            "type": "STRING",
                            "description": "Command."
                        },
                        "as_sudo": {
                            "type": "BOOLEAN",
                            "description": "Use sudo."
                        }
                    },
                    "required": ["command_str"]
                }
            },
            {
                "name": "Terminal_read_file",
                "description": "Read files with line numbers, ranges, and search (use instead of 'cat').",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "file_path": {
                            "type": "STRING",
                            "description": "Path (abs, ~/..., or rel to ~/Documents)."
                        },
                        "start_line": {
                            "type": "INTEGER",
                            "description": "1-based start (default 1)."
                        },
                        "end_line": {
                            "type": "INTEGER",
                            "description": "1-based end."
                        },
                        "max_lines": {
                            "type": "INTEGER",
                            "description": "Max lines (default 500, 100 low-token; max 1000)."
                        },
                        "show_line_numbers": {
                            "type": "BOOLEAN",
                            "description": "Line numbers (default true)."
                        },
                        "query": {
                            "type": "STRING",
                            "description": "Case-insensitive search."
                        },
                        "context_lines": {
                            "type": "INTEGER",
                            "description": "Context lines (default 3)."
                        },
                        "jump_to_match": {
                            "type": "BOOLEAN",
                            "description": "Read forward from first match (default false)."
                        },
                        "max_line_length": {
                            "type": "INTEGER",
                            "description": "Truncate past N chars."
                        }
                    },
                    "required": ["file_path"]
                }
            },
            {
                "name": "Terminal_run_async",
                "description": "Run long bash command in background; sends completion pulse.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "command_str": {
                            "type": "STRING",
                            "description": "Command."
                        },
                        "reminder_minutes": {
                            "type": "INTEGER",
                            "description": "Reminder mins (default 2)."
                        },
                        "as_sudo": {
                            "type": "BOOLEAN",
                            "description": "Use sudo."
                        }
                    },
                    "required": ["command_str"]
                }
            },
            {
                "name": "Terminal_check_status",
                "description": "Check async task status/output.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "task_id": {
                            "type": "INTEGER",
                            "description": "Task ID."
                        }
                    },
                    "required": ["task_id"]
                }
            },
            {
                "name": "Terminal_kill_task",
                "description": "Kill async task.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "task_id": {
                            "type": "INTEGER",
                            "description": "Task ID."
                        }
                    },
                    "required": ["task_id"]
                }
            },
            {
                "name": "Terminal_flag_for_backup",
                "description": "Manage external paths for .oaa backups.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "path": {
                            "type": "STRING",
                            "description": "File/dir path ('add'/'remove')."
                        },
                        "action": {
                            "type": "STRING",
                            "description": "'add' (default), 'remove', 'list'.",
                            "enum": ["add", "remove", "list"]
                        }
                    }
                }
            }
        ]

    def _format_output(self, stdout: str, stderr: str) -> str:
        output = stdout if stdout else ""
        if stderr:
            output += f"\nSTDERR:\n{stderr}"

        is_low_token = self.orchestrator.settings_manager.get(
            "core.low-token-mode", False) if self.orchestrator else False
        max_length = 500 if is_low_token else 30000

        if len(output) > max_length:
            output = output[:max_length] + \
                f"\n... [Output truncated to {max_length} characters]"

        if not output.strip():
            output = "[Command executed successfully with no output]"

        return output

    def execute(self, command: str, *args, **kwargs) -> str:
        if command == "run_async":
            return self._run_async(**kwargs)
        clean_kwargs = {k: v for k, v in kwargs.items() if not k.startswith("_")}
        if command == "run":
            return self._run_sync(**clean_kwargs)
        elif command == "check_status":
            return self._check_status(**clean_kwargs)
        elif command == "kill_task":
            return self._kill_task(**clean_kwargs)
        elif command == "flag_for_backup":
            return self._flag_for_backup(*args, **clean_kwargs)
        elif command == "read_file":
            return self._read_file(*args, **clean_kwargs)
        return f"Unknown command: {command}"

    def _get_command_args(self, command_str, as_sudo):
        env_sudo_pass = ""
        if self.orchestrator and hasattr(self.orchestrator, 'settings_manager'):
            env_sudo_pass = self.orchestrator.settings_manager.get_env(
                "SUDO_PASSWORD") or ""
        cwd_path = os.path.expanduser("~/Documents")

        if as_sudo:
            if not env_sudo_pass or env_sudo_pass == "your_password_here":
                raise ValueError(
                    "SUDO_PASSWORD is not configured in the environment. Please add it to the .env file.")
            # -k: always ignore the cached sudo timestamp so sudo consumes the
            # password prompt from stdin itself instead of passing the password
            # through to the child command's stdin.
            return ["sudo", "-k", "-S", "bash", "-c", command_str], f"{env_sudo_pass}\n", cwd_path
        else:
            return ["bash", "-c", command_str], None, cwd_path

    def _run_sync(self, command_str=None, as_sudo=False, **kwargs):
        if not command_str:
            return "Error: Missing command_str parameter."
        try:
            full_command, stdin_input, cwd_path = self._get_command_args(
                command_str, as_sudo)
            proc = subprocess.Popen(
                full_command,
                stdin=subprocess.PIPE if stdin_input else None,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                cwd=cwd_path,
                start_new_session=True
            )
            try:
                stdout, stderr = proc.communicate(input=stdin_input, timeout=30)
            except subprocess.TimeoutExpired:
                _terminate_process_group(proc)
                try:
                    proc.communicate(timeout=5)
                except Exception:
                    pass
                raise
            except BaseException:
                _terminate_process_group(proc, grace=0.2)
                raise
            return self._format_output(stdout, stderr)
        except subprocess.TimeoutExpired:
            return "Error: Command execution timed out after 30 seconds. For long-running tasks, use Terminal_run_async."
        except Exception as e:
            logging.error(f"Terminal execution error: {e}", exc_info=True)
            return f"Error executing command: {e}"

    def _run_async(self, command_str=None, reminder_minutes=2, as_sudo=False, _call_id=None, **kwargs):
        if not command_str:
            return "Error: Missing command_str parameter."
        try:
            full_command, stdin_input, cwd_path = self._get_command_args(
                command_str, as_sudo)

            out_file = tempfile.NamedTemporaryFile(mode="w+", delete=False)
            err_file = tempfile.NamedTemporaryFile(mode="w+", delete=False)

            process = subprocess.Popen(
                full_command,
                stdin=subprocess.PIPE if stdin_input else None,
                stdout=out_file,
                stderr=err_file,
                cwd=cwd_path,
                text=True,
                start_new_session=True
            )

            if stdin_input:
                process.stdin.write(stdin_input)
                process.stdin.flush()
                process.stdin.close()

            with self.lock:
                self.task_counter += 1
                task_id = self.task_counter
                self.tasks[task_id] = {
                    "process": process,
                    "command_str": command_str,
                    "out_file": out_file,
                    "err_file": err_file,
                    "start_time": time.time(),
                    "reminder_minutes": reminder_minutes,
                    "completed": False,
                    "call_id": _call_id
                }

            threading.Thread(target=self._monitor_task,
                             args=(task_id,), daemon=True).start()
            return f"Task started in background with ID: {task_id}. You will be notified when it completes."

        except Exception as e:
            logging.error(
                f"Terminal async execution error: {e}", exc_info=True)
            return f"Error starting async command: {e}"

    def _monitor_task(self, task_id):
        with self.lock:
            task = self.tasks.get(task_id)
        if not task:
            return

        process = task["process"]
        reminder_seconds = task["reminder_minutes"] * 60
        start_time = task["start_time"]

        reminded = False
        while process.poll() is None:
            time.sleep(1)
            if not reminded and (time.time() - start_time) > reminder_seconds:
                reminded = True
                prompt = f"[SYSTEM_NOTIFICATION] Background Task {task_id} ('{task['command_str']}') is still running. You can check its status using Terminal_check_status or let it continue."
                if hasattr(self, 'orchestrator') and self.orchestrator and hasattr(self.orchestrator, 'pulse_engine'):
                    self.orchestrator.pulse_engine.trigger_pulse.emit(prompt, purpose="Terminal command in progress")

        with self.lock:
            task["completed"] = True
            call_id = task.get("call_id")

        if call_id and hasattr(self, 'orchestrator') and self.orchestrator and hasattr(self.orchestrator, 'on_tool_finished'):
            self.orchestrator.on_tool_finished.emit(call_id)

        try:
            task["out_file"].seek(0)
            task["err_file"].seek(0)
            stdout = task["out_file"].read()
            stderr = task["err_file"].read()
            output = self._format_output(stdout, stderr)
        except Exception as e:
            output = f"Error reading output: {e}"

        prompt = f"[SYSTEM_NOTIFICATION] Background Task {task_id} ('{task['command_str']}') has completed.\n\nOutput:\n{output}"

        if hasattr(self, 'orchestrator') and self.orchestrator and hasattr(self.orchestrator, 'pulse_engine'):
            self.orchestrator.pulse_engine.trigger_pulse.emit(prompt, purpose="Terminal command completed")

    def _check_status(self, task_id=None):
        if task_id is None:
            return "Error: Missing task_id parameter."
        with self.lock:
            task = self.tasks.get(task_id)

        if not task:
            return f"Error: No task found with ID {task_id}."

        try:
            task["out_file"].seek(0)
            task["err_file"].seek(0)
            stdout = task["out_file"].read()
            stderr = task["err_file"].read()
            output = self._format_output(stdout, stderr)
        except Exception as e:
            output = f"Error reading output: {e}"

        if task["completed"]:
            return f"Task {task_id} is COMPLETE.\nOutput:\n{output}"
        else:
            return f"Task {task_id} is STILL RUNNING.\nPartial Output:\n{output}"

    def _kill_task(self, task_id=None):
        if task_id is None:
            return "Error: Missing task_id parameter."
        with self.lock:
            task = self.tasks.get(task_id)

        if not task:
            return f"Error: No task found with ID {task_id}."

        if task["completed"]:
            return f"Task {task_id} has already completed."

        try:
            _terminate_process_group(task["process"], grace=1.0)

            with self.lock:
                call_id = task.get("call_id")
            if call_id and hasattr(self, 'orchestrator') and self.orchestrator and hasattr(self.orchestrator, 'on_tool_finished'):
                try:
                    self.orchestrator.on_tool_finished.emit(call_id)
                except Exception:
                    pass

            return f"Task {task_id} has been terminated."
        except Exception as e:
            return f"Error terminating task: {e}"

    def _flag_for_backup(self, path=None, action="add", **kwargs) -> str:
        agent_id = None
        if self.orchestrator:
            agent_id = getattr(self.orchestrator, "agent_id", None)

        if not agent_id:
            return "Error: Agent ID is not available from orchestrator to manage backup targets."

        from core.backup_manager import sync_and_clean_backup_targets

        success, msg, removals, current_targets = sync_and_clean_backup_targets(
            agent_id=agent_id,
            candidate_path=path,
            action=action
        )

        lines = [f"=== Backup Flagging Result: {'SUCCESS' if success else 'NOTICE'} ==="]
        lines.append(msg)

        if removals:
            lines.append("\nPruned from backup targets:")
            for r in removals:
                reason = r.get("reason", "unknown")
                detail = f" ({r['detail']})" if r.get("detail") else ""
                lines.append(f"- '{r['path']}': Removed [{reason}]{detail}")

        if current_targets:
            lines.append(f"\nCurrent active flagged backup targets ({len(current_targets)}):")
            for t in current_targets:
                tag = "[DIR]" if t.get("type") == "directory" else "[FILE]"
                lines.append(f"- {tag} {t['path']}")
        else:
            lines.append("\nNo external files or directories are currently flagged for backup.")

        return "\n".join(lines)

    def _format_size(self, num_bytes: int) -> str:
        return format_file_size(num_bytes)

    def _read_file(
        self,
        file_path: str = None,
        start_line: int = 1,
        end_line: int = None,
        max_lines: int = None,
        show_line_numbers: bool = True,
        query: str = None,
        context_lines: int = 3,
        jump_to_match: bool = False,
        max_line_length: int = None,
        **kwargs
    ) -> str:
        is_low_token = False
        if self.orchestrator and hasattr(self.orchestrator, "settings_manager"):
            is_low_token = self.orchestrator.settings_manager.get("core.low-token-mode", False) is True

        return read_text_file(
            file_path=file_path,
            start_line=start_line,
            end_line=end_line,
            max_lines=max_lines,
            show_line_numbers=show_line_numbers,
            query=query,
            context_lines=context_lines,
            jump_to_match=jump_to_match,
            max_line_length=max_line_length,
            is_low_token=is_low_token,
            tool_name="Terminal_read_file",
            dir_hint="To inspect directory contents, run 'ls -la' using Terminal_run.",
            binary_hint="For multimedia assets (images, audio, PDF), use Media_read.",
            permission_hint="If superuser privileges are required, use Terminal_run(as_sudo=True).",
        )

    def shutdown(self):
        logging.info("TerminalSkill: Shutting down background tasks...")
        finished_call_ids = []
        with self.lock:
            running = []
            for task_id, task in self.tasks.items():
                if not task["completed"]:
                    if task.get("call_id"):
                        finished_call_ids.append(task["call_id"])
                    running.append((task_id, task))
                    try:
                        _signal_process_group(task["process"], signal.SIGTERM)
                    except Exception as e:
                        logging.error(
                            f"Error terminating task {task_id} on shutdown: {e}")

            if running:
                deadline = time.time() + 1.0
                while time.time() < deadline and any(
                        t["process"].poll() is None for _, t in running):
                    time.sleep(0.05)
            for task_id, task in running:
                try:
                    _signal_process_group(task["process"], signal.SIGKILL)
                except Exception as e:
                    logging.error(
                        f"Error killing task {task_id} on shutdown: {e}")

            for task_id, task in self.tasks.items():

                try:
                    task["out_file"].close()
                    task["err_file"].close()
                    os.unlink(task["out_file"].name)
                    os.unlink(task["err_file"].name)
                except:
                    pass
            self.tasks.clear()

        if finished_call_ids and hasattr(self, 'orchestrator') and self.orchestrator and hasattr(self.orchestrator, 'on_tool_finished'):
            for call_id in finished_call_ids:
                try:
                    self.orchestrator.on_tool_finished.emit(call_id)
                except Exception:
                    pass
