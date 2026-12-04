from typing import List, Dict, Any
from core.cerebrum import Tool


class SubagentSkill(Tool):
    name = "Subagent"
    icon = "🤖"
    color = "#E040FB"
    async_commands = ["spawn", "message"]
    sleep_exempt = False
    required_capabilities = ('deliberation', 'filesystem_agent')
    description = (
        "Delegate background tasks to LLM subagents. Subagents run in a separate thread, "
        "do not share context, and are not persistent. They default to cheap 'light' models. "
        "Use this to parallelize research, offload isolated thinking, or delegate scoped file tasks. "
        "When a subagent finishes, its response will be added to your context via a [System Feedback] message. "
        "Subagents only have access to DateTime/WebSearch tools, plus optional File_read/File_edit access "
        "strictly limited to paths you permit via allowed_files."
    )
    commands = ["spawn", "message", "dispose", "status"]

    def execute(self, command: str, *args, **kwargs) -> Any:
        if not self.orchestrator:
            return "Error: Orchestrator not found."

        is_low_token = self.orchestrator.settings_manager.get(
            "core.low-token-mode", False)
        if is_low_token:
            return "Error: Subagents are disabled when Low Token Mode is active."

        if command == "spawn":
            task = kwargs.get("task_description")
            model_tier = kwargs.get("model_tier", "light")
            allowed_files = kwargs.get("allowed_files")
            call_id = kwargs.get("_call_id")
            if not task:
                return "Error: task_description is required."
            return self.orchestrator.spawn_subagent(
                task, model_tier, call_id=call_id, allowed_files=allowed_files
            )

        elif command == "message":
            sid = kwargs.get("subagent_id")
            msg = kwargs.get("message")
            call_id = kwargs.get("_call_id")
            if not sid or not msg:
                return "Error: subagent_id and message are required."
            return self.orchestrator.message_subagent(sid, msg, call_id=call_id)

        elif command == "dispose":
            sid = kwargs.get("subagent_id")
            if not sid:
                return "Error: subagent_id is required."
            return self.orchestrator.dispose_subagent(sid)

        elif command == "status":
            return self.orchestrator.list_subagents()

        return f"Unknown command: {command}"

    def get_tool_declarations(self) -> List[Dict[str, Any]]:
        is_low_token = self.orchestrator.settings_manager.get(
            "core.low-token-mode", False) if hasattr(self, 'orchestrator') and self.orchestrator else False
        if is_low_token:
            return []

        return [
            {
                "name": "Subagent_spawn",
                "description": "Spawn a background subagent (returns subagent_id); omit allowed_files for zero file access.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "task_description": {
                            "type": "STRING",
                            "description": "Task instructions."
                        },
                        "model_tier": {
                            "type": "STRING",
                            "description": "'light' (default) or 'standard'.",
                            "enum": ["light", "standard"]
                        },
                        "allowed_files": {
                            "type": "ARRAY",
                            "items": {
                                "type": "STRING"
                            },
                            "description": "Permitted file/directory paths (empty = no file access)."
                        }
                    },
                    "required": ["task_description"]
                }
            },
            {
                "name": "Subagent_message",
                "description": "Send a message to an active/idle subagent.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "subagent_id": {
                            "type": "STRING",
                            "description": "Subagent ID."
                        },
                        "message": {
                            "type": "STRING",
                            "description": "Message text."
                        }
                    },
                    "required": ["subagent_id", "message"]
                }
            },
            {
                "name": "Subagent_dispose",
                "description": "Dispose a subagent (auto-disposes after 5 min idle).",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "subagent_id": {
                            "type": "STRING",
                            "description": "Subagent ID."
                        }
                    },
                    "required": ["subagent_id"]
                }
            },
            {
                "name": "Subagent_status",
                "description": "List all active subagents.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {}
                }
            }
        ]
