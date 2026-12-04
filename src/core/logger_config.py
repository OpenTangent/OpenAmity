import concurrent.futures
import contextvars
import logging
from logging.handlers import TimedRotatingFileHandler
import os
import sys

# Guarantee contextvars (such as agent_id_var) propagate into ThreadPoolExecutor worker threads
if not getattr(concurrent.futures.ThreadPoolExecutor.submit, "_is_context_preserving", False):
    _orig_tpe_submit = concurrent.futures.ThreadPoolExecutor.submit

    def _context_preserving_tpe_submit(self, fn, *args, **kwargs):
        ctx = contextvars.copy_context()
        return _orig_tpe_submit(self, ctx.run, fn, *args, **kwargs)

    _context_preserving_tpe_submit._is_context_preserving = True
    concurrent.futures.ThreadPoolExecutor.submit = _context_preserving_tpe_submit

_active_websearch_agent_id = None


def set_active_websearch_agent_id(agent_id: str | None):
    global _active_websearch_agent_id
    _active_websearch_agent_id = agent_id


def get_active_websearch_agent_id() -> str | None:
    return _active_websearch_agent_id


class PrimpLogFilter(logging.Filter):
    def filter(self, record):
        if record.name == "primp":
            record.name = "tool.WebSearch"
            if not agent_id_var.get():
                active_id = get_active_websearch_agent_id()
                if active_id:
                    agent_id_var.set(active_id)
        return True


class VerbosityFilter(logging.Filter):
    def filter(self, record):
        if record.name == "primp":
            record.name = "tool.WebSearch"
            if not agent_id_var.get():
                active_id = get_active_websearch_agent_id()
                if active_id:
                    agent_id_var.set(active_id)

        if "AFC will be disabled" in str(record.msg):
            record.levelno = logging.DEBUG
            record.levelname = "DEBUG"

        if record.levelno == logging.INFO:
            if record.name.startswith(("httpx", "httpcore", "mempalace", "urllib3", "google_genai")):
                record.levelno = logging.DEBUG
                record.levelname = "DEBUG"

        return True


class BaseFormatter(logging.Formatter):
    def get_source(self, record):
        if record.name in ("primp", "tool.WebSearch"):
            return "tool.WebSearch"

        if record.name not in ("root", "core"):
            return record.name

        path = record.pathname.replace('\\', '/')
        filename = os.path.basename(path)
        module_name = os.path.splitext(filename)[0]

        pascal_name = "".join(word.capitalize()
                              for word in module_name.split("_"))

        if "/src/core/gemini_worker.py" in path or "/src/engrams/workers/gemini_worker/" in path:
            return "geminiworker.Main"
        elif "/src/engrams/workers/" in path:
            parts = path.split("/src/engrams/workers/", 1)[1].split("/")
            worker_slug = parts[0] if parts else module_name
            worker_pascal = "".join(word.capitalize() for word in worker_slug.split("_"))
            return f"core.{worker_pascal}"
        elif "/src/engrams/tools/" in path:
            parts = path.split("/src/engrams/tools/", 1)[1].split("/")
            tool_slug = parts[0] if parts else module_name
            tool_pascal = "".join(word.capitalize() for word in tool_slug.split("_"))
            return f"tool.{tool_pascal}"
        elif "/src/core/" in path:
            if filename == "__init__.py":
                return "core.Init"
            return f"core.{pascal_name}"
        elif "/src/gui/" in path:
            if filename == "__init__.py":
                return "core.GUI"
            return f"core.GUI.{pascal_name}"
        elif "/src/tools/" in path:
            if filename == "__init__.py":
                return "tool.Init"
            clean_name = pascal_name
            if clean_name.endswith("Tool"):
                clean_name = clean_name[:-4]
            return f"tool.{clean_name}"
        elif path.endswith("main.py"):
            return "core.Init"
        else:
            return "other"


_CONSOLE_SOURCE_RESOLVER = BaseFormatter()


class ConsoleLogFilter(logging.Filter):
    """Excludes agent thoughts and routine tool execution logs from console streams.

    Thoughts and tool invocations are displayed in Conversation Thoughts Cards and
    preserved in rolling disk logs (open_amity.log), keeping the console uncluttered
    for warnings, errors, and lifecycle diagnostics.
    """

    def filter(self, record):
        if record.levelno > logging.INFO:
            return True

        name = getattr(record, "name", "") or ""
        if name.endswith(".Thoughts"):
            return False

        if getattr(record, "is_thought_or_tool", False):
            return False

        if name == "primp" or name.startswith(("tool.", "tools.")):
            return False

        if _CONSOLE_SOURCE_RESOLVER.get_source(record).startswith("tool."):
            return False

        if name.startswith("subagent."):
            try:
                msg = record.getMessage()
            except Exception:
                msg = str(getattr(record, "msg", ""))
            if "] Thought:" in msg or "] Function Calls:" in msg or msg.startswith(("Thought:", "Function Calls:")):
                return False

        return True


class FileFormatter(BaseFormatter):
    def format(self, record):
        source = self.get_source(record)
        agent_id = agent_id_var.get()
        if not agent_id and record.name in ("primp", "tool.WebSearch"):
            agent_id = get_active_websearch_agent_id()
        agent_str = f"[{get_agent_name(agent_id)}] " if agent_id else ""
        if record.levelno == logging.INFO:
            format_str = f"%(asctime)s - {agent_str}[{source}] - %(message)s"
        else:
            format_str = f"%(asctime)s - {agent_str}[{source}] - %(levelname)s - %(message)s"
        formatter = logging.Formatter(format_str)
        return formatter.format(record)


def hex_to_ansi(hex_color: str) -> str:
    try:
        clean = hex_color.lstrip("#")
        if len(clean) == 6:
            r, g, b = tuple(int(clean[i:i+2], 16) for i in (0, 2, 4))
            return f"\x1b[38;2;{r};{g};{b}m"
    except Exception:
        pass
    return "\x1b[38;2;136;136;136m"


class ColorFormatter(BaseFormatter):
    grey = "\x1b[90m"
    white = "\x1b[97m"
    yellow = "\x1b[33m"
    red = "\x1b[31m"
    bold_red = "\x1b[31;1m"
    reset = "\x1b[0m"

    SECTION_COLORS = {
        "core.TTS": "\x1b[38;2;128;128;0m",
        "geminiworker": "\x1b[38;2;155;89;182m",
    }

    FALLBACK_PALETTE = [
        "\x1b[38;2;46;204;113m",   # Emerald
        "\x1b[38;2;26;188;156m",   # Turquoise
        "\x1b[38;2;52;152;219m",   # Blue
        "\x1b[38;2;155;89;182m",   # Amethyst
        "\x1b[38;2;241;196;15m",   # Sun Flower
        "\x1b[38;2;230;126;34m",   # Carrot
        "\x1b[38;2;0;150;136m",    # Teal
        "\x1b[38;2;63;81;181m",    # Indigo
        "\x1b[38;2;156;39;176m",   # Purple
        "\x1b[38;2;255;152;0m",    # Orange
        "\x1b[38;2;139;195;74m",   # Light Green
        "\x1b[38;2;0;188;212m",    # Cyan
    ]

    def get_section_color(self, source):
        if source.startswith("tool."):
            tool_name = source[5:]
            try:
                from core.cerebrum import Tool
                tool_color = Tool.get_tool_color(tool_name, agent_id=agent_id_var.get())
                if tool_color and tool_color != "#888888":
                    return hex_to_ansi(tool_color)
            except Exception:
                pass

        if source in self.SECTION_COLORS:
            return self.SECTION_COLORS[source]

        primary_section = source.split('.')[0]
        if primary_section == "core":
            if source.startswith("core.TTS"):
                return "\x1b[38;2;128;128;0m"  # Olive
            return self.grey  # Light Grey matches INFO logs
        elif primary_section == "geminiworker":
            return "\x1b[38;2;155;89;182m"  # Amethyst

        h = sum(ord(c) for c in source)
        return self.FALLBACK_PALETTE[h % len(self.FALLBACK_PALETTE)]

    def format(self, record):
        source = self.get_source(record)

        if record.levelno <= logging.INFO:
            level_color = self.grey
        elif record.levelno == logging.WARNING:
            level_color = self.yellow
        elif record.levelno >= logging.ERROR:
            level_color = self.red
        else:
            level_color = self.reset

        section_color = self.get_section_color(source)

        agent_id = agent_id_var.get()
        if not agent_id and record.name in ("primp", "tool.WebSearch"):
            agent_id = get_active_websearch_agent_id()
        if agent_id:
            agent_name = get_agent_name(agent_id)
            colored_source = f"[{agent_name}] {section_color}[{source}]{level_color}"
        else:
            colored_source = f"{section_color}[{source}]{level_color}"

        if record.levelno == logging.INFO:
            format_str = f"%(asctime)s - {colored_source} - %(message)s"
        else:
            format_str = f"%(asctime)s - {colored_source} - %(levelname)s - %(message)s"

        formatter = logging.Formatter(
            level_color + format_str + self.reset, datefmt="%H:%M")
        return formatter.format(record)


agent_id_var = contextvars.ContextVar('agent_id', default=None)

_agent_names = {}


def get_agent_name(agent_id):
    if not agent_id:
        return None
    if agent_id in _agent_names:
        return _agent_names[agent_id]

    try:
        from core.settings_manager import SettingsManager
        sm = SettingsManager(agent_id=agent_id)
        name = sm.get("core.agent.name", agent_id)
        _agent_names[agent_id] = name
        return name
    except Exception:
        return agent_id


class AgentDispatchingHandler(logging.Handler):
    def __init__(self, retention_days=7):
        super().__init__()
        self.retention_days = retention_days
        self.handlers = {}

        # Global fallback handler
        from config import paths
        global_log_dir = os.path.join(paths.get_app_data_dir(), "logs")
        os.makedirs(global_log_dir, exist_ok=True)
        self.global_handler = self._create_handler(
            os.path.join(global_log_dir, "open_amity.log"))

    def _create_handler(self, filename):
        handler = TimedRotatingFileHandler(
            filename,
            when="midnight",
            interval=1,
            backupCount=self.retention_days,
            encoding="utf-8"
        )
        handler.setLevel(logging.DEBUG)
        handler.setFormatter(FileFormatter())
        return handler

    def emit(self, record):
        agent_id = agent_id_var.get()
        if not agent_id and record.name in ("primp", "tool.WebSearch"):
            agent_id = get_active_websearch_agent_id()
        if agent_id:
            if agent_id not in self.handlers:
                from config import paths
                agent_log_dir = os.path.join(
                    paths.get_agent_data_dir(agent_id), "logs")
                os.makedirs(agent_log_dir, exist_ok=True)
                self.handlers[agent_id] = self._create_handler(
                    os.path.join(agent_log_dir, "open_amity.log"))
            self.handlers[agent_id].emit(record)
        else:
            self.global_handler.emit(record)


EARLY_LOG_BUFFER = []


class EarlyBufferHandler(logging.Handler):
    def emit(self, record):
        EARLY_LOG_BUFFER.append(record)


early_buffer_handler = EarlyBufferHandler()


def setup_logging(retention_days=7, debug_logging=False):
    root_logger = logging.getLogger()
    root_logger.setLevel(logging.DEBUG)

    if root_logger.hasHandlers():
        root_logger.handlers.clear()

    verbosity_filter = VerbosityFilter()

    dispatch_handler = AgentDispatchingHandler(retention_days=retention_days)
    dispatch_handler.addFilter(verbosity_filter)

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.DEBUG if debug_logging else logging.INFO)
    console_handler.setFormatter(ColorFormatter())
    console_handler.addFilter(verbosity_filter)
    console_handler.addFilter(ConsoleLogFilter())

    root_logger.addHandler(dispatch_handler)
    root_logger.addHandler(console_handler)

    early_buffer_handler.setLevel(logging.DEBUG)
    root_logger.addHandler(early_buffer_handler)

    # Attach PrimpLogFilter directly to primp logger so its logs are rewritten early
    logging.getLogger("primp").addFilter(PrimpLogFilter())

    # Suppress verbose low-level debug framing from Rust networking libraries
    noisy_loggers = (
        "hickory_net",
        "hickory_resolver",
        "rustls",
        "h2",
        "hyper_util",
        "reqwest",
        "cookie_store",
    )
    for noisy in noisy_loggers:
        logging.getLogger(noisy).setLevel(logging.WARNING)

    def handle_exception(exc_type, exc_value, exc_traceback):
        if issubclass(exc_type, KeyboardInterrupt):
            sys.__excepthook__(exc_type, exc_value, exc_traceback)
            return
        root_logger.error("Uncaught exception", exc_info=(
            exc_type, exc_value, exc_traceback))

    sys.excepthook = handle_exception

    # Also handle thread exceptions
    import threading

    def handle_thread_exception(args):
        root_logger.error("Uncaught thread exception", exc_info=(
            args.exc_type, args.exc_value, args.exc_traceback))

    threading.excepthook = handle_thread_exception

    logging.captureWarnings(True)
    logging.getLogger("core").info(
        f"Logging initialized. Retaining logs for {retention_days} days.")
