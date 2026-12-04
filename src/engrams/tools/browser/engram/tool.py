import logging
from typing import List, Dict, Any, Optional

from core.cerebrum import Tool
from core.browser_manager import BrowserManager

logger = logging.getLogger("tools.BrowserSkill")


class BrowserSkill(Tool):
    """
    Camoufox-based stealth browser tool providing interactive browsing,
    Set-of-Marks visual cues, DOM accessibility tree exploration,
    tab control, and session management for Open Amity primary agents.
    """
    name = "Browser"
    icon = "🌍"
    color = "#3B82F6"
    async_commands = []
    sleep_exempt = False
    required_capabilities = ("network", "filesystem_agent")
    description = (
        "Interactive stealth web browser powered by Camoufox. Allows you to navigate websites, "
        "interact with JavaScript-rendered applications (SPAs), click buttons/links, fill forms, "
        "capture Set-of-Marks visual screenshots, manage multiple tabs, and download files."
    )
    commands = [
        "navigate",
        "go_back",
        "go_forward",
        "click",
        "type",
        "upload",
        "select",
        "hover",
        "click_coordinates",
        "press_key",
        "scroll",
        "screenshot",
        "extract_content",
        "wait",
        "list_tabs",
        "switch_tab",
        "clear_cache",
        "close"
    ]

    def __init__(self, orchestrator=None):
        super().__init__(orchestrator)
        self.manager = BrowserManager(orchestrator=self.orchestrator)

    def on_agent_pause(self):
        if getattr(self, "manager", None) is not None:
            try:
                self.shutdown()
            except Exception as e:
                logger.debug(f"BrowserSkill.on_agent_pause warning: {e}")

    def shutdown(self):
        """Cleanly releases browser context and terminates event loop thread."""
        if hasattr(self, "manager") and self.manager:
            try:
                self.manager.shutdown()
            except Exception as e:
                logger.error(f"Error shutting down BrowserManager: {e}", exc_info=True)

    def get_manual_entry(self) -> str:
        return (
            f"- **{self.name}**: {self.description}\n"
            f"  Commands: {', '.join(self.commands)}"
        )

    def get_tool_declarations(self) -> List[Dict[str, Any]]:
        return [
            {
                "name": "Browser_navigate",
                "description": "Navigate to URL; returns pruned accessibility tree with ephemeral IDs (read manual 'browser' before multi-step flows).",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "url": {
                            "type": "STRING",
                            "description": "URL."
                        },
                        "screenshot": {
                            "type": "BOOLEAN",
                            "description": "Include SoM screenshot (default False)."
                        }
                    },
                    "required": ["url"]
                }
            },
            {
                "name": "Browser_go_back",
                "description": "Go back in history; returns updated tree.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {}
                }
            },
            {
                "name": "Browser_go_forward",
                "description": "Go forward in history; returns updated tree.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {}
                }
            },
            {
                "name": "Browser_click",
                "description": "Click element by ephemeral ID; returns updated tree.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "element_id": {
                            "type": "INTEGER",
                            "description": "Element ID."
                        }
                    },
                    "required": ["element_id"]
                }
            },
            {
                "name": "Browser_type",
                "description": "Type text into an input element.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "element_id": {
                            "type": "INTEGER",
                            "description": "Element ID."
                        },
                        "text": {
                            "type": "STRING",
                            "description": "Text."
                        },
                        "press_enter": {
                            "type": "BOOLEAN",
                            "description": "Press Enter (default False)."
                        },
                        "instant": {
                            "type": "BOOLEAN",
                            "description": "Skip typing jitter (default False)."
                        }
                    },
                    "required": ["element_id", "text"]
                }
            },
            {
                "name": "Browser_upload",
                "description": "Upload local file into input/dropzone (no OS dialog).",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "file_path": {
                            "type": "STRING",
                            "description": "File path."
                        },
                        "element_id": {
                            "type": "INTEGER",
                            "description": "Element ID (omit for primary input)."
                        }
                    },
                    "required": ["file_path"]
                }
            },
            {
                "name": "Browser_select",
                "description": "Select dropdown option by label or value.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "element_id": {
                            "type": "INTEGER",
                            "description": "Element ID."
                        },
                        "value": {
                            "type": "STRING",
                            "description": "Label or value."
                        }
                    },
                    "required": ["element_id", "value"]
                }
            },
            {
                "name": "Browser_hover",
                "description": "Hover over element by ID.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "element_id": {
                            "type": "INTEGER",
                            "description": "Element ID."
                        }
                    },
                    "required": ["element_id"]
                }
            },
            {
                "name": "Browser_click_coordinates",
                "description": "Click viewport pixel coords (canvas/map fallback).",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "x": {
                            "type": "INTEGER",
                            "description": "X pixel."
                        },
                        "y": {
                            "type": "INTEGER",
                            "description": "Y pixel."
                        }
                    },
                    "required": ["x", "y"]
                }
            },
            {
                "name": "Browser_press_key",
                "description": "Send key press (e.g. 'Escape', 'Enter', 'Tab').",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "key": {
                            "type": "STRING",
                            "description": "Key name."
                        }
                    },
                    "required": ["key"]
                }
            },
            {
                "name": "Browser_scroll",
                "description": "Scroll viewport; returns updated tree.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "direction": {
                            "type": "STRING",
                            "description": "'down' (default) or 'up'."
                        },
                        "amount": {
                            "type": "INTEGER",
                            "description": "Pixels (default 500)."
                        }
                    }
                }
            },
            {
                "name": "Browser_screenshot",
                "description": "Capture temporary screenshot (deleted after 24 hours; save keepers to ~/Pictures/<YourName>/); overlays SoM IDs by default.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "high_res": {
                            "type": "BOOLEAN",
                            "description": "Full res (default False)."
                        },
                        "show_overlay_cues": {
                            "type": "BOOLEAN",
                            "description": "SoM badges (default True)."
                        },
                        "full_page": {
                            "type": "BOOLEAN",
                            "description": "Full page (default False)."
                        }
                    }
                }
            },
            {
                "name": "Browser_extract_content",
                "description": "Extract rendered page as Markdown or HTML.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "mode": {
                            "type": "STRING",
                            "description": "'markdown' (default) or 'html'."
                        }
                    }
                }
            },
            {
                "name": "Browser_wait",
                "description": "Wait for CSS selector or network idle.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "selector": {
                            "type": "STRING",
                            "description": "CSS selector (omit for idle)."
                        },
                        "timeout": {
                            "type": "INTEGER",
                            "description": "Max secs (default 10)."
                        }
                    }
                }
            },
            {
                "name": "Browser_list_tabs",
                "description": "List open tabs and active index.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {}
                }
            },
            {
                "name": "Browser_switch_tab",
                "description": "Switch to tab index; returns tree.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "index": {
                            "type": "INTEGER",
                            "description": "0-based index."
                        }
                    },
                    "required": ["index"]
                }
            },
            {
                "name": "Browser_clear_cache",
                "description": "Clear cookies, storage, and cache.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "domain": {
                            "type": "STRING",
                            "description": "Domain (omit for all)."
                        }
                    }
                }
            },
            {
                "name": "Browser_close",
                "description": "Close browser session.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {}
                }
            }
        ]

    @staticmethod
    def _annotate_browser_error(res: Any) -> Any:
        """Append a browser manual tip when stale-ID or timeout errors occur."""
        if not isinstance(res, dict):
            return res
        err = res.get("error")
        if not isinstance(err, str) or "System_read_manual" in err:
            return res
        err_low = err.lower()
        if any(tok in err_low for tok in ("not found", "stale", "timed out", "timeout")):
            updated = dict(res)
            updated["error"] = (
                err
                + "\nTip: Call System_read_manual(topic='browser') for ephemeral element ID, SPA wait, upload, and escape-hatch rules."
            )
            return updated
        return res

    def _dispatch_command(self, command: str, *args, **kwargs) -> Any:
        if command == "navigate":
            url = kwargs.get("url") or (args[0] if args else None)
            if not url:
                return {"error": "Missing 'url' parameter."}
            screenshot = bool(kwargs.get("screenshot", False))
            return self.manager.navigate(url=url, screenshot=screenshot)

        elif command == "go_back":
            return self.manager.go_back()

        elif command == "go_forward":
            return self.manager.go_forward()

        elif command == "click":
            elem_id = kwargs.get("element_id") or (args[0] if args else None)
            if elem_id is None:
                return {"error": "Missing 'element_id' parameter."}
            return self.manager.click(element_id=int(elem_id))

        elif command == "type":
            elem_id = kwargs.get("element_id") or (args[0] if args else None)
            text = kwargs.get("text") or (args[1] if len(args) > 1 else None)
            if elem_id is None or text is None:
                return {"error": "Missing 'element_id' or 'text' parameter."}
            press_enter = bool(kwargs.get("press_enter", False))
            instant = bool(kwargs.get("instant", False))
            return self.manager.type_text(
                element_id=int(elem_id),
                text=str(text),
                press_enter=press_enter,
                instant=instant
            )

        elif command == "upload":
            file_path = kwargs.get("file_path") or (args[0] if args else None)
            if not file_path:
                return {"error": "Missing 'file_path' parameter."}
            elem_id = kwargs.get("element_id") or (args[1] if len(args) > 1 else None)
            return self.manager.upload(
                file_path=str(file_path),
                element_id=int(elem_id) if elem_id is not None else None
            )

        elif command == "select":
            elem_id = kwargs.get("element_id") or (args[0] if args else None)
            value = kwargs.get("value") or (args[1] if len(args) > 1 else None)
            if elem_id is None or value is None:
                return {"error": "Missing 'element_id' or 'value' parameter."}
            return self.manager.select(element_id=int(elem_id), value=str(value))

        elif command == "hover":
            elem_id = kwargs.get("element_id") or (args[0] if args else None)
            if elem_id is None:
                return {"error": "Missing 'element_id' parameter."}
            return self.manager.hover(element_id=int(elem_id))

        elif command == "click_coordinates":
            x = kwargs.get("x") or (args[0] if args else None)
            y = kwargs.get("y") or (args[1] if len(args) > 1 else None)
            if x is None or y is None:
                return {"error": "Missing 'x' or 'y' coordinate parameters."}
            return self.manager.click_coordinates(x=int(x), y=int(y))

        elif command == "press_key":
            key = kwargs.get("key") or (args[0] if args else None)
            if not key:
                return {"error": "Missing 'key' parameter."}
            return self.manager.press_key(key=str(key))

        elif command == "scroll":
            direction = kwargs.get("direction", "down")
            amount = int(kwargs.get("amount", 500))
            return self.manager.scroll(direction=direction, amount=amount)

        elif command == "screenshot":
            high_res = bool(kwargs.get("high_res", False))
            show_overlay_cues = bool(kwargs.get("show_overlay_cues", True))
            full_page = bool(kwargs.get("full_page", False))
            return self.manager.screenshot(
                high_res=high_res,
                show_overlay_cues=show_overlay_cues,
                full_page=full_page
            )

        elif command == "extract_content":
            mode = kwargs.get("mode", "markdown")
            return self.manager.extract_content(mode=mode)

        elif command == "wait":
            selector = kwargs.get("selector")
            timeout = int(kwargs.get("timeout", 10))
            return self.manager.wait_for(selector=selector, timeout=timeout)

        elif command == "list_tabs":
            return self.manager.list_tabs()

        elif command == "switch_tab":
            index = kwargs.get("index") or (args[0] if args else None)
            if index is None:
                return {"error": "Missing 'index' parameter."}
            return self.manager.switch_tab(index=int(index))

        elif command == "clear_cache":
            domain = kwargs.get("domain")
            return self.manager.clear_cache(domain=domain)

        elif command == "close":
            return self.manager.close()

        return f"Unknown command: {command}"

    def execute(self, command: str, *args, **kwargs) -> Any:
        try:
            # Automatically prune browser screenshots and cache older than 24 hours
            if hasattr(self, "manager") and self.manager:
                try:
                    self.manager.clear_expired_cache(max_age_days=1.0)
                except Exception as e:
                    logger.debug(f"Failed to clear expired browser cache in execute: {e}")

            res = self._dispatch_command(command, *args, **kwargs)

            if getattr(self.manager, "_did_first_time_download", False):
                self.manager._did_first_time_download = False
                note = "[System Note: One-time stealth browser engine setup completed successfully; subsequent browser actions will be immediate.]\n"
                if isinstance(res, dict):
                    res = dict(res)
                    if "tree" in res:
                        res["tree"] = note + str(res["tree"])
                    elif "message" in res:
                        res["message"] = note + str(res["message"])
                elif isinstance(res, str):
                    res = note + res

            return self._annotate_browser_error(res)
        except Exception as e:
            logger.error(f"Error executing browser command '{command}': {e}", exc_info=True)
            return self._annotate_browser_error({"error": f"Command '{command}' failed: {e}"})

