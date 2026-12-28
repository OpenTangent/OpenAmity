import hashlib
import logging
import os
import re
import time
from typing import Any, Dict, List, Optional
from urllib.parse import urljoin, urlparse

import requests

from config import paths
from core.browser_manager import BrowserManager
from core.cache_manager import CacheManager
from core.cerebrum import Tool
from core.logger_config import agent_id_var, set_active_websearch_agent_id
from core.web_markdown import _validate_url, fetch_page_as_markdown, pinned_dns_context

try:
    from ddgs import DDGS
    from ddgs.exceptions import DDGSException, RatelimitException, TimeoutException
except ImportError:
    DDGS = None
    DDGSException = Exception
    RatelimitException = Exception
    TimeoutException = Exception

logger = logging.getLogger("tool.Browser")

_LIGHTWEIGHT_COMMANDS = frozenset({"search", "view_page", "download_image"})
MAX_IMAGE_DOWNLOAD_BYTES = 20 * 1024 * 1024  # 20 MB cap
MAX_IMAGE_REDIRECTS = 5
_REDIRECT_STATUS_CODES = frozenset({301, 302, 303, 307, 308})


class BrowserSkill(Tool):
    """
    Unified web tool providing lightweight DuckDuckGo search, local Markdown
    page viewing, and image downloading alongside Camoucat-based stealth
    interactive browsing, Set-of-Marks visual cues, DOM accessibility tree
    exploration, and tab control.
    """
    name = "Browser"
    icon = "🌍"
    color = "#3B82F6"
    async_commands = []
    sleep_exempt = False
    required_capabilities = ("network", "filesystem_agent")
    description = (
        "Unified web tool: search the web via DuckDuckGo (Browser_search), read static pages "
        "as clean local Markdown (Browser_view_page), download images (Browser_download_image), "
        "and drive an interactive stealth Camoucat browser for SPAs, logins, forms, SoM screenshots, and tabs."
    )
    commands = [
        "search",
        "view_page",
        "download_image",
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
        "close",
    ]

    def __init__(self, orchestrator=None):
        super().__init__(orchestrator)
        agent_id = getattr(self.orchestrator, "agent_id", None) if self.orchestrator else None
        self.cache_dir: Optional[str] = None
        if agent_id:
            self.cache_dir = os.path.join(paths.get_base_dir_for(agent_id), "web_cache")
            os.makedirs(self.cache_dir, exist_ok=True)
        self.manager = BrowserManager(orchestrator=self.orchestrator)

    def _get_cache_dir(self) -> str:
        if self.cache_dir:
            os.makedirs(self.cache_dir, exist_ok=True)
            return self.cache_dir
        agent_id = getattr(self.orchestrator, "agent_id", None) if self.orchestrator else None
        base_dir = paths.get_base_dir_for(agent_id) if agent_id else paths.get_app_data_dir()
        self.cache_dir = os.path.join(base_dir, "web_cache")
        os.makedirs(self.cache_dir, exist_ok=True)
        return self.cache_dir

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
                "name": "Browser_search",
                "description": "Search the web via DuckDuckGo for titles, URLs, and snippets.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "query": {
                            "type": "STRING",
                            "description": "Search query."
                        },
                        "max_results": {
                            "type": "INTEGER",
                            "description": "Max results (default 5, max 10)."
                        }
                    },
                    "required": ["query"]
                }
            },
            {
                "name": "Browser_view_page",
                "description": "Fetch static web page as clean local Markdown.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "url": {
                            "type": "STRING",
                            "description": "Absolute URL."
                        },
                        "mode": {
                            "type": "STRING",
                            "description": "'article' (default) or 'full'."
                        },
                        "max_chars": {
                            "type": "INTEGER",
                            "description": "Max output chars (default 30000)."
                        }
                    },
                    "required": ["url"]
                }
            },
            {
                "name": "Browser_download_image",
                "description": "Download an image URL into temporary cache for inspection.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "url": {
                            "type": "STRING",
                            "description": "Absolute image URL."
                        }
                    },
                    "required": ["url"]
                }
            },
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

    def _cmd_search(self, *args, **kwargs) -> str:
        if DDGS is None:
            return "Error: The 'ddgs' package is not installed. Please run 'pip install ddgs'."

        query = kwargs.get("query") or (args[0] if args else None)
        max_results = kwargs.get("max_results", 5)

        if not query:
            return "Error: Missing search query."

        try:
            max_results = min(int(max_results), 10)

            with DDGS() as ddgs:
                results = list(ddgs.text(query, max_results=max_results))

            if not results:
                logger.info(f"Browser (search): No results found for query '{query}'")
                return f"No results found for query: {query}"

            output = f"Search Results for '{query}':\n\n"
            for i, r in enumerate(results, 1):
                output += f"{i}. {r.get('title', 'No Title')}\n"
                output += f"   URL: {r.get('href', 'No URL')}\n"
                output += f"   Snippet: {r.get('body', 'No Snippet')}\n\n"
            return output
        except (DDGSException, Exception) as e:
            err_msg = str(e).strip()
            err_lower = err_msg.lower()

            if "no results found" in err_lower or not err_msg or err_msg == "None":
                logger.info(f"Browser (search): No results found for query '{query}'")
                return f"No results found for query: {query}"

            if isinstance(e, RatelimitException) or "rate limit" in err_lower or "429" in err_lower:
                logger.warning(f"Browser (search) rate limited for query '{query}': {e}")
                return (
                    f"Search rate limit reached while searching for '{query}'. "
                    "Please wait a moment before trying again."
                )

            if isinstance(e, TimeoutException) or "timed out" in err_lower or "timeout" in err_lower:
                logger.warning(f"Browser (search) timed out for query '{query}': {e}")
                return (
                    f"Search timed out for query: {query}. "
                    "The search service may be slow or temporarily unavailable."
                )

            logger.error(f"Browser (search) error: {e}", exc_info=True)
            return f"An error occurred during search: {e}"

    def _cmd_view_page(self, *args, **kwargs) -> str:
        url = kwargs.get("url") or (args[0] if args else None)
        if not url:
            return "Error: Missing URL."

        mode = kwargs.get("mode", "article")
        raw_max_chars = kwargs.get("max_chars", 30000)
        try:
            max_chars = int(raw_max_chars) if raw_max_chars is not None else 30000
        except (TypeError, ValueError):
            max_chars = 30000

        return fetch_page_as_markdown(str(url), mode=str(mode), max_chars=max_chars)

    def _cmd_download_image(self, *args, **kwargs) -> Any:
        url = kwargs.get("url") or (args[0] if args else None)
        if not url:
            return "Error: Missing image URL."

        url_str = str(url).strip()
        ssrf_err = _validate_url(url_str)
        if ssrf_err is not None:
            return ssrf_err

        cache_dir = self._get_cache_dir()
        CacheManager.clear_expired(cache_dir, max_age_days=1.0)

        headers = {"User-Agent": "Open Amity Browser Tool"}
        current_url = url_str
        response = None
        filepath = None

        try:
            for hop in range(MAX_IMAGE_REDIRECTS + 1):
                with pinned_dns_context():
                    response = requests.get(
                        current_url,
                        headers=headers,
                        stream=True,
                        timeout=15,
                        allow_redirects=False,
                    )

                raw_status = getattr(response, "status_code", 200)
                status_code = int(raw_status) if isinstance(raw_status, int) else 200
                if status_code in _REDIRECT_STATUS_CODES:
                    raw_headers = getattr(response, "headers", None) or {}
                    norm_headers = {str(k).lower(): str(v) for k, v in raw_headers.items()}
                    close_fn = getattr(response, "close", None)
                    if callable(close_fn):
                        try:
                            close_fn()
                        except Exception:
                            pass
                    response = None

                    location = norm_headers.get("location", "").strip()
                    if not location:
                        return f"Error: HTTP {status_code} redirect without Location header for {current_url}."
                    if hop >= MAX_IMAGE_REDIRECTS:
                        return f"Error: Too many redirects (>{MAX_IMAGE_REDIRECTS}) while downloading {url_str}."

                    next_url = urljoin(current_url, location)
                    next_err = _validate_url(next_url)
                    if next_err is not None:
                        return next_err
                    current_url = next_url
                    continue
                break

            if response is None:
                return f"Error: Too many redirects (>{MAX_IMAGE_REDIRECTS}) while downloading {url_str}."

            resp_url = getattr(response, "url", None)
            if isinstance(resp_url, str) and resp_url.strip() and resp_url.strip() != current_url:
                final_err = _validate_url(resp_url.strip())
                if final_err is not None:
                    return final_err
                current_url = resp_url.strip()

            response.raise_for_status()

            raw_headers = getattr(response, "headers", None) or {}
            norm_headers = (
                {str(k).lower(): str(v) for k, v in raw_headers.items()}
                if hasattr(raw_headers, "items")
                else {}
            )
            content_length = norm_headers.get("content-length")
            if content_length:
                try:
                    if int(content_length) > MAX_IMAGE_DOWNLOAD_BYTES:
                        return (
                            f"Error: Image size ({int(content_length)} bytes) exceeds "
                            f"maximum allowed {MAX_IMAGE_DOWNLOAD_BYTES // (1024 * 1024)}MB limit."
                        )
                except ValueError:
                    pass

            hash_str = hashlib.md5(f"{current_url}{time.time()}".encode("utf-8")).hexdigest()[:8]
            parsed_path = urlparse(current_url).path or ""
            raw_filename = os.path.basename(parsed_path.split("?")[0])
            clean_filename = re.sub(r"[^A-Za-z0-9._-]", "_", raw_filename).lstrip(".")
            if not clean_filename:
                clean_filename = "image.jpg"

            safe_filename = f"{hash_str}_{clean_filename}"
            filepath = os.path.join(cache_dir, safe_filename)

            total_bytes = 0
            with open(filepath, "wb") as f:
                for chunk in response.iter_content(chunk_size=8192):
                    if not chunk:
                        continue
                    total_bytes += len(chunk)
                    if total_bytes > MAX_IMAGE_DOWNLOAD_BYTES:
                        f.close()
                        try:
                            os.remove(filepath)
                        except OSError:
                            pass
                        filepath = None
                        return (
                            f"Error: Image download exceeded maximum allowed "
                            f"{MAX_IMAGE_DOWNLOAD_BYTES // (1024 * 1024)}MB limit."
                        )
                    f.write(chunk)

            return {
                "result": f"Image downloaded successfully from {url_str}.",
                "media": [filepath],
            }
        except requests.exceptions.RequestException as e:
            if filepath and os.path.exists(filepath):
                try:
                    os.remove(filepath)
                except OSError:
                    pass
            logger.warning(f"Browser (download_image) failed to download {url_str}: {e}")
            return f"Failed to download image {url_str}: {e}"
        except Exception as e:
            if filepath and os.path.exists(filepath):
                try:
                    os.remove(filepath)
                except OSError:
                    pass
            logger.error(f"Browser (download_image) error: {e}", exc_info=True)
            return f"Failed to download image {url_str}: {e}"
        finally:
            if response is not None:
                close_fn = getattr(response, "close", None)
                if callable(close_fn):
                    try:
                        close_fn()
                    except Exception:
                        pass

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
        agent_id = self.orchestrator.agent_id if self.orchestrator else None
        if agent_id:
            agent_id_var.set(agent_id)
            set_active_websearch_agent_id(agent_id)

        try:
            if command in _LIGHTWEIGHT_COMMANDS:
                if command == "search":
                    return self._cmd_search(*args, **kwargs)
                if command == "view_page":
                    return self._cmd_view_page(*args, **kwargs)
                if command == "download_image":
                    return self._cmd_download_image(*args, **kwargs)

            # Automatically prune browser screenshots and cache older than 24 hours
            if hasattr(self, "manager") and self.manager:
                try:
                    self.manager.clear_expired_cache(max_age_days=1.0)
                except Exception as e:
                    logger.debug(f"Failed to clear expired browser cache in execute: {e}")

            # Validate navigation URL before triggering background Camoucat setup or launch
            if command == "navigate":
                raw_url = kwargs.get("url") or (args[0] if args else None)
                if raw_url and isinstance(self.manager, BrowserManager):
                    _, nav_err = self.manager.validate_navigation_url(str(raw_url))
                    if nav_err is not None:
                        return {"error": nav_err, "url": str(raw_url)}

            # In live environments, download Camoucat asynchronously on first use so the
            # agent is immediately informed of the delay and woken by [SYSTEM_NOTIFICATION] when ready.
            if command != "close" and self.orchestrator is not None and getattr(self.orchestrator, "pulse_engine", None) is not None:
                target_summary = ""
                if command == "navigate":
                    raw_url = kwargs.get("url") or (args[0] if args else "")
                    if raw_url:
                        target_summary = str(raw_url)[:120]
                pending = self.manager.ensure_camoucat_async_download(
                    command=command,
                    target_summary=target_summary,
                )
                if pending is not None:
                    return pending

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
            if command in _LIGHTWEIGHT_COMMANDS:
                return f"Error: Command '{command}' failed: {e}"
            return self._annotate_browser_error({"error": f"Command '{command}' failed: {e}"})
        finally:
            set_active_websearch_agent_id(None)

