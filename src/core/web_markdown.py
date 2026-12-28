"""In-house web-page-to-Markdown fetcher and adaptive HTML-to-Markdown converter.

Provides:
- ``fetch_page_as_markdown``: SSRF-safe HTTP fetching with stealth TLS
  impersonation (``primp`` with ``requests`` fallback), GitHub raw fast paths,
  content-type routing, and adaptive HTML-to-Markdown conversion.
- ``html_to_markdown``: Adaptive conversion routing between ``trafilatura``
  (for prose articles) and an in-house ``lxml.html`` structural serializer
  (for code-heavy docs, tables, and full-page mode), plus JS SPA / anti-bot
  challenge detection.
"""

from __future__ import annotations

import copy
import ipaddress
import json
import posixpath
import re
import socket
import threading
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any
from urllib.parse import urljoin, urlparse

import lxml.html
import trafilatura

MAX_RESPONSE_BYTES = 5 * 1024 * 1024
MAX_REDIRECTS = 5
_REDIRECT_STATUS_CODES = frozenset({301, 302, 303, 307, 308})
_DNS_PIN_STATE = threading.local()
_URLLIB3_HOOK_LOCK = threading.Lock()
_URLLIB3_ORIG_CREATE_CONNECTION: Any = None
DEFAULT_ACCEPT_HEADER = (
    "text/markdown, text/html;q=0.9, application/xhtml+xml;q=0.8, */*;q=0.5"
)

_RAW_TEXT_EXTENSIONS = frozenset({".md", ".markdown", ".txt", ".rst"})

_EXT_TO_LANG: dict[str, str] = {
    ".py": "python",
    ".pyi": "python",
    ".js": "javascript",
    ".mjs": "javascript",
    ".cjs": "javascript",
    ".ts": "typescript",
    ".tsx": "tsx",
    ".jsx": "jsx",
    ".rs": "rust",
    ".go": "go",
    ".java": "java",
    ".kt": "kotlin",
    ".kts": "kotlin",
    ".c": "c",
    ".h": "c",
    ".cpp": "cpp",
    ".cc": "cpp",
    ".cxx": "cpp",
    ".hpp": "cpp",
    ".cs": "csharp",
    ".rb": "ruby",
    ".php": "php",
    ".sh": "bash",
    ".bash": "bash",
    ".zsh": "zsh",
    ".fish": "fish",
    ".ps1": "powershell",
    ".json": "json",
    ".jsonc": "json",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".toml": "toml",
    ".xml": "xml",
    ".html": "html",
    ".htm": "html",
    ".css": "css",
    ".scss": "scss",
    ".less": "less",
    ".sql": "sql",
    ".r": "r",
    ".swift": "swift",
    ".scala": "scala",
    ".lua": "lua",
    ".pl": "perl",
    ".ex": "elixir",
    ".exs": "elixir",
    ".erl": "erlang",
    ".hs": "haskell",
    ".ml": "ocaml",
    ".clj": "clojure",
    ".dart": "dart",
    ".vue": "vue",
    ".svelte": "svelte",
    ".tf": "hcl",
    ".hcl": "hcl",
    ".dockerfile": "dockerfile",
    ".ini": "ini",
    ".cfg": "ini",
    ".conf": "conf",
    ".diff": "diff",
    ".patch": "diff",
    ".proto": "protobuf",
    ".graphql": "graphql",
    ".gql": "graphql",
}

_BINARY_EXACT_TYPES = frozenset(
    {
        "application/pdf",
        "application/octet-stream",
        "application/zip",
        "application/gzip",
        "application/x-gzip",
        "application/x-tar",
        "application/x-7z-compressed",
        "application/x-rar-compressed",
        "application/wasm",
        "application/x-shockwave-flash",
        "application/msword",
        "application/rtf",
    }
)

_BINARY_PREFIXES = ("image/", "video/", "audio/", "font/", "application/vnd.")

_NOISE_TAGS = frozenset(
    {
        "script",
        "style",
        "noscript",
        "svg",
        "iframe",
        "template",
        "form",
        "button",
        "input",
        "select",
        "textarea",
    }
)

_CHROME_TAGS = frozenset({"nav", "header", "footer", "aside"})

_CHALLENGE_PHRASES = (
    "just a moment",
    "enable javascript and cookies",
    "checking your browser",
    "cf-browser-verification",
    "verify you are human",
    "attention required! | cloudflare",
    "please turn javascript on and reload the page",
)

_SPA_CONTAINER_XPATHS = (
    ".//*[@id='root']",
    ".//*[@id='app']",
    ".//*[@id='__next']",
    ".//*[@id='__nuxt']",
    ".//*[@id='svelte']",
    ".//*[@data-reactroot]",
)

_GITHUB_BLOB_RE = re.compile(
    r"^https?://(?:www\.)?github\.com/([^/]+)/([^/]+)/blob/([^/]+)/(.+)$",
    re.IGNORECASE,
)
_GITHUB_ROOT_RE = re.compile(
    r"^https?://(?:www\.)?github\.com/([^/]+)/([^/?#]+?)(?:/tree/([^/?#]+))?/?(?:[?#].*)?$",
    re.IGNORECASE,
)
_BACKTICK_RUN_RE = re.compile(r"`+")
_LANG_CLASS_RE = re.compile(
    r"(?:^|\s)(?:language-|lang-|highlight-source-)([a-zA-Z0-9_+-]+)"
)
_HIDDEN_STYLE_RE = re.compile(
    r"(?:^|;)\s*(?:display\s*:\s*none|visibility\s*:\s*hidden)\s*(?:;|$)",
    re.IGNORECASE,
)
_INLINE_WHITESPACE_RE = re.compile(r"[ \t\r\n]+")


@dataclass
class _FetchResult:
    """Normalized HTTP response container."""

    status_code: int
    headers: dict[str, str]
    content: bytes
    final_url: str
    encoding: str | None = None
    error: str | None = None


def _normalize_mode(mode: str) -> str:
    """Return ``'article'`` or ``'full'`` (case-insensitive, default ``'article'``)."""
    if isinstance(mode, str):
        cleaned = mode.strip().lower()
        if cleaned in ("article", "full"):
            return cleaned
    return "article"


def _choose_fence(text: str) -> str:
    """Return a backtick fence longer than any backtick run in *text*."""
    max_run = 0
    for match in _BACKTICK_RUN_RE.finditer(text):
        run_len = len(match.group(0))
        if run_len > max_run:
            max_run = run_len
    return "`" * max(3, max_run + 1)


def _is_forbidden_ip(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    """Return True if *ip* (or its IPv4-mapped address) is non-global/unsafe.

    Using ``not addr.is_global`` also blocks RFC 6598 CGNAT (100.64.0.0/10,
    e.g. Tailscale peers and Alibaba Cloud metadata 100.100.100.200) in
    addition to loopback, RFC1918 private, link-local, multicast, reserved,
    and unspecified ranges.
    """
    candidates = [ip]
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        candidates.append(ip.ipv4_mapped)
    for addr in candidates:
        if (
            not addr.is_global
            or addr.is_loopback
            or addr.is_private
            or addr.is_link_local
            or addr.is_multicast
            or addr.is_unspecified
            or addr.is_reserved
        ):
            return True
    return False


def _resolve_and_validate_url(
    url: str,
    *,
    allowlisted_hosts: set[str] | frozenset[str] | None = None,
) -> tuple[list[str], str | None]:
    """Validate URL scheme, hostname, and resolved IPs against SSRF.

    Returns ``(resolved_ips, None)`` if safe, or ``([], 'Error: ...')`` if
    invalid/blocked. Stores the last validated ``(hostname, resolved_ips)``
    in thread-local state so callers using :func:`pinned_dns_context` can pin
    outbound TCP connections to the verified IP(s).
    """
    if not isinstance(url, str) or not url.strip():
        return [], "Error: URL must be a non-empty string."

    parsed = urlparse(url.strip())
    scheme = (parsed.scheme or "").lower()
    if scheme not in ("http", "https"):
        return (
            [],
            f"Error: Unsupported URL scheme '{parsed.scheme or ''}'. Only http and https are allowed.",
        )

    hostname = (parsed.hostname or "").strip().lower()
    if not hostname:
        return [], "Error: URL must include a valid hostname."

    allowlist = {
        h.strip().lower()
        for h in (allowlisted_hosts or ())
        if isinstance(h, str) and h.strip()
    }
    host_allowlisted = hostname in allowlist

    if not host_allowlisted and (
        hostname == "localhost" or hostname.endswith(".localhost")
    ):
        return [], f"Error: Blocked SSRF target hostname '{hostname}'."

    port = parsed.port or (443 if scheme == "https" else 80)
    try:
        addr_infos = socket.getaddrinfo(hostname, port, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        return [], f"Error: DNS resolution failed for '{hostname}': {exc}"
    except OSError as exc:
        return [], f"Error: Failed to resolve '{hostname}': {exc}"

    if not addr_infos:
        return [], f"Error: DNS resolution returned no addresses for '{hostname}'."

    resolved_ips: list[str] = []
    seen_ips: set[str] = set()
    for info in addr_infos:
        sockaddr = info[4]
        if not sockaddr:
            continue
        raw_ip = str(sockaddr[0]).split("%", 1)[0]
        try:
            ip_obj = ipaddress.ip_address(raw_ip)
        except ValueError:
            continue
        if _is_forbidden_ip(ip_obj) and not (
            host_allowlisted or raw_ip.lower() in allowlist
        ):
            return (
                [],
                f"Error: Blocked SSRF target IP '{raw_ip}' resolved from '{hostname}'.",
            )
        if raw_ip not in seen_ips:
            seen_ips.add(raw_ip)
            resolved_ips.append(raw_ip)

    if not resolved_ips:
        return [], f"Error: DNS resolution returned no valid IP addresses for '{hostname}'."

    _DNS_PIN_STATE.last_resolved = (hostname, tuple(resolved_ips))
    return resolved_ips, None


def _validate_url(
    url: str,
    *,
    allowlisted_hosts: set[str] | frozenset[str] | None = None,
) -> str | None:
    """Validate URL scheme, hostname, and resolved IPs against SSRF.

    Returns ``None`` if safe, or an ``'Error: ...'`` string if invalid/blocked.
    """
    _, err = _resolve_and_validate_url(url, allowlisted_hosts=allowlisted_hosts)
    return err


def _install_urllib3_dns_pin_hook() -> None:
    """Install a thread-local DNS-pinning wrapper on urllib3's create_connection once."""
    global _URLLIB3_ORIG_CREATE_CONNECTION
    with _URLLIB3_HOOK_LOCK:
        if _URLLIB3_ORIG_CREATE_CONNECTION is not None:
            return
        try:
            from urllib3.util import connection as urllib3_conn
        except Exception:
            return
        orig_create_connection = urllib3_conn.create_connection

        def _pinned_create_connection(
            address: tuple[str, int],
            timeout: Any = socket._GLOBAL_DEFAULT_TIMEOUT,
            source_address: Any = None,
            socket_options: Any = None,
        ) -> socket.socket:
            pins: dict[str, tuple[str, ...]] | None = getattr(
                _DNS_PIN_STATE, "pins", None
            )
            host, port = address
            norm_host = (host or "").strip().lower()
            if pins and norm_host in pins and pins[norm_host]:
                last_err: OSError | None = None
                for pinned_ip in pins[norm_host]:
                    try:
                        return orig_create_connection(
                            (pinned_ip, port),
                            timeout=timeout,
                            source_address=source_address,
                            socket_options=socket_options,
                        )
                    except OSError as exc:
                        last_err = exc
                if last_err is not None:
                    raise last_err
            return orig_create_connection(
                address,
                timeout=timeout,
                source_address=source_address,
                socket_options=socket_options,
            )

        urllib3_conn.create_connection = _pinned_create_connection  # type: ignore[assignment]
        _URLLIB3_ORIG_CREATE_CONNECTION = orig_create_connection


@contextmanager
def pinned_dns_context(
    host: str | None = None,
    ips: list[str] | tuple[str, ...] | None = None,
):
    """Pin *host* to pre-validated *ips* for requests/urllib3 connections on this thread.

    Eliminates DNS-rebinding TOCTOU between ``_validate_url`` and ``requests.get``
    while preserving TLS SNI and certificate hostname verification.
    """
    _install_urllib3_dns_pin_hook()
    prev_pins = getattr(_DNS_PIN_STATE, "pins", None)
    new_pins = dict(prev_pins) if isinstance(prev_pins, dict) else {}

    if host and ips:
        norm_host = host.strip().lower()
        ip_tuple = tuple(str(ip).strip() for ip in ips if str(ip).strip())
        if norm_host and ip_tuple:
            new_pins[norm_host] = ip_tuple
    else:
        last_resolved = getattr(_DNS_PIN_STATE, "last_resolved", None)
        if (
            isinstance(last_resolved, tuple)
            and len(last_resolved) == 2
            and last_resolved[0]
            and last_resolved[1]
        ):
            new_pins[str(last_resolved[0]).strip().lower()] = tuple(last_resolved[1])

    _DNS_PIN_STATE.pins = new_pins
    try:
        yield
    finally:
        if prev_pins is None:
            try:
                delattr(_DNS_PIN_STATE, "pins")
            except AttributeError:
                pass
        else:
            _DNS_PIN_STATE.pins = prev_pins


def _read_bounded_body(response: Any, max_bytes: int) -> tuple[bytes | None, str | None]:
    """Read response body up to *max_bytes*, supporting streaming and mocked responses."""
    headers_raw = getattr(response, "headers", None) or {}
    headers = {str(k).lower(): str(v) for k, v in headers_raw.items()}
    content_length = headers.get("content-length")
    if content_length:
        try:
            if int(content_length) > max_bytes:
                return (
                    None,
                    f"Error: Response size ({content_length} bytes) exceeds maximum allowed {max_bytes} bytes.",
                )
        except ValueError:
            pass

    chunks: list[bytes] = []
    total = 0

    iter_bytes = getattr(response, "iter_bytes", None)
    iter_content = getattr(response, "iter_content", None)
    stream_iter = None
    if callable(iter_bytes):
        try:
            stream_iter = iter_bytes(chunk_size=65536)
        except TypeError:
            stream_iter = iter_bytes()
    elif callable(iter_content):
        try:
            stream_iter = iter_content(chunk_size=65536)
        except TypeError:
            stream_iter = iter_content()

    if stream_iter is not None:
        try:
            for chunk in stream_iter:
                if not chunk:
                    continue
                if isinstance(chunk, str):
                    chunk = chunk.encode("utf-8", errors="replace")
                total += len(chunk)
                if total > max_bytes:
                    return (
                        None,
                        f"Error: Response body exceeded maximum allowed {max_bytes} bytes.",
                    )
                chunks.append(chunk)
            return b"".join(chunks), None
        except TypeError:
            pass

    content = getattr(response, "content", b"")
    if isinstance(content, str):
        content = content.encode("utf-8", errors="replace")
    elif content is None:
        content = b""
    if len(content) > max_bytes:
        return (
            None,
            f"Error: Response size ({len(content)} bytes) exceeds maximum allowed {max_bytes} bytes.",
        )
    return bytes(content), None


def _http_get(url: str, *, timeout: float = 15.0) -> _FetchResult:
    """Fetch *url* using ``primp.Client`` with fallback to ``requests.get``.

    Enforces hop-by-hop redirect SSRF validation (never auto-following redirects)
    and pins validated DNS IPs for ``requests`` connections to prevent DNS
    rebinding TOCTOU.
    """
    headers = {"Accept": DEFAULT_ACCEPT_HEADER}
    current_url = url

    for hop in range(MAX_REDIRECTS + 1):
        resolved_ips, ssrf_err = _resolve_and_validate_url(current_url)
        if ssrf_err is not None:
            return _FetchResult(
                status_code=0,
                headers={},
                content=b"",
                final_url=current_url,
                error=ssrf_err,
            )

        current_host = (urlparse(current_url).hostname or "").strip().lower()
        response: Any = None
        primp_error: Exception | None = None

        try:
            import primp  # type: ignore[import-untyped]

            client = None
            for impersonate in ("chrome_146", "random"):
                try:
                    client = primp.Client(
                        impersonate=impersonate,
                        follow_redirects=False,
                        timeout=timeout,
                    )
                    break
                except Exception as exc:
                    primp_error = exc

            if client is not None:
                try:
                    response = client.get(
                        current_url, headers=headers, timeout=timeout, stream=True
                    )
                except TypeError:
                    response = client.get(current_url, headers=headers, timeout=timeout)
        except Exception as exc:
            primp_error = exc

        if response is None:
            try:
                import requests  # type: ignore[import-untyped]

                with pinned_dns_context(current_host, resolved_ips):
                    response = requests.get(
                        current_url,
                        headers=headers,
                        timeout=timeout,
                        allow_redirects=False,
                        stream=True,
                    )
            except Exception as req_exc:
                detail = f"{req_exc}"
                if primp_error is not None:
                    detail = f"primp={primp_error}; requests={req_exc}"
                return _FetchResult(
                    status_code=0,
                    headers={},
                    content=b"",
                    final_url=current_url,
                    error=f"Error: Failed to fetch '{current_url}': {detail}",
                )

        try:
            status_code = int(getattr(response, "status_code", 0) or 0)
            raw_headers = getattr(response, "headers", None) or {}
            norm_headers = {str(k).lower(): str(v) for k, v in raw_headers.items()}
            final_url = str(getattr(response, "url", None) or current_url)
            encoding = getattr(response, "encoding", None)

            if status_code in _REDIRECT_STATUS_CODES:
                location = norm_headers.get("location", "").strip()
                if not location:
                    return _FetchResult(
                        status_code=status_code,
                        headers=norm_headers,
                        content=b"",
                        final_url=final_url,
                        error=(
                            f"Error: HTTP {status_code} redirect without Location header "
                            f"for '{current_url}'."
                        ),
                    )
                if hop >= MAX_REDIRECTS:
                    return _FetchResult(
                        status_code=status_code,
                        headers=norm_headers,
                        content=b"",
                        final_url=final_url,
                        error=f"Error: Too many redirects (>{MAX_REDIRECTS}) while fetching '{url}'.",
                    )
                next_url = urljoin(current_url, location)
                next_err = _validate_url(next_url)
                if next_err is not None:
                    return _FetchResult(
                        status_code=status_code,
                        headers=norm_headers,
                        content=b"",
                        final_url=next_url,
                        error=next_err,
                    )
                current_url = next_url
                continue

            if final_url and final_url != current_url:
                ssrf_err = _validate_url(final_url)
                if ssrf_err is not None:
                    return _FetchResult(
                        status_code=status_code,
                        headers=norm_headers,
                        content=b"",
                        final_url=final_url,
                        error=ssrf_err,
                    )

            if status_code in (403, 429, 503):
                return _FetchResult(
                    status_code=status_code,
                    headers=norm_headers,
                    content=b"",
                    final_url=final_url,
                    error=(
                        f"Error: HTTP {status_code} received for '{final_url}'. "
                        f"The site may be rate-limiting or blocking lightweight requests; "
                        f"escalate to Browser_navigate({final_url!r})."
                    ),
                )
            if status_code >= 400:
                return _FetchResult(
                    status_code=status_code,
                    headers=norm_headers,
                    content=b"",
                    final_url=final_url,
                    error=f"Error: HTTP {status_code} received for '{final_url}'.",
                )

            content_type = norm_headers.get("content-type", "").split(";", 1)[0].strip().lower()
            if content_type.startswith("image/"):
                return _FetchResult(
                    status_code=status_code,
                    headers=norm_headers,
                    content=b"",
                    final_url=final_url,
                    error=(
                        f"Error: URL returned binary image content-type '{content_type}'. "
                        f"Use Browser_download_image to download images."
                    ),
                )
            if content_type in _BINARY_EXACT_TYPES or any(
                content_type.startswith(prefix) for prefix in _BINARY_PREFIXES
            ):
                return _FetchResult(
                    status_code=status_code,
                    headers=norm_headers,
                    content=b"",
                    final_url=final_url,
                    error=(
                        f"Error: URL returned unsupported binary content-type '{content_type}'."
                    ),
                )

            body, size_err = _read_bounded_body(response, MAX_RESPONSE_BYTES)
            if size_err is not None or body is None:
                return _FetchResult(
                    status_code=status_code,
                    headers=norm_headers,
                    content=b"",
                    final_url=final_url,
                    error=size_err or "Error: Failed to read response body.",
                )

            return _FetchResult(
                status_code=status_code,
                headers=norm_headers,
                content=body,
                final_url=final_url,
                encoding=str(encoding) if encoding else None,
            )
        finally:
            close_fn = getattr(response, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    pass

    return _FetchResult(
        status_code=0,
        headers={},
        content=b"",
        final_url=current_url,
        error=f"Error: Too many redirects (>{MAX_REDIRECTS}) while fetching '{url}'.",
    )


def _decode_bytes(content: bytes, headers: dict[str, str], encoding: str | None) -> str:
    """Decode *content* using Content-Type charset, response encoding, or UTF-8 fallback."""
    ctype = headers.get("content-type", "")
    charset_match = re.search(r"charset=([^\s;\"']+)", ctype, re.IGNORECASE)
    candidates = []
    if charset_match:
        candidates.append(charset_match.group(1).strip())
    if encoding:
        candidates.append(encoding.strip())
    candidates.extend(["utf-8", "latin-1"])

    for enc in candidates:
        try:
            return content.decode(enc)
        except (LookupError, UnicodeDecodeError):
            continue
    return content.decode("utf-8", errors="replace")


def _normalize_whitespace(text: str) -> str:
    """Normalize line endings, trim trailing spaces, and collapse 3+ newlines to 2."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [line.rstrip() for line in text.split("\n")]
    joined = "\n".join(lines)
    joined = re.sub(r"\n{3,}", "\n\n", joined)
    return joined.strip()


def _truncate_markdown(text: str, max_chars: int) -> str:
    """Enforce *max_chars* cleanly at a paragraph or line boundary with a notice."""
    if max_chars <= 0 or len(text) <= max_chars:
        return text

    total_chars = len(text)
    head = text[:max_chars]

    # Prefer cutting at a paragraph boundary, then line boundary, if not too far back.
    para_idx = head.rfind("\n\n")
    if para_idx >= max_chars // 2:
        cut = head[:para_idx].rstrip()
    else:
        line_idx = head.rfind("\n")
        if line_idx >= max_chars // 2:
            cut = head[:line_idx].rstrip()
        else:
            cut = head.rstrip()

    notice = (
        f"\n\n[Truncated: showing {len(cut)} of {total_chars} characters. "
        f"Increase max_chars or use Browser_navigate for interactive inspection.]"
    )
    return f"{cut}{notice}"


def _format_output(
    body: str,
    *,
    title: str = "",
    url: str = "",
    author: str = "",
    date: str = "",
    max_chars: int = 30000,
) -> str:
    """Format the standardized Markdown output header and truncated body."""
    header_lines: list[str] = []
    if title:
        header_lines.append(f"Title: {title}")
    if url:
        header_lines.append(f"URL: {url}")
    if author:
        header_lines.append(f"Author: {author}")
    if date:
        header_lines.append(f"Date: {date}")

    normalized_body = _normalize_whitespace(body)
    if header_lines:
        full_text = "\n".join(header_lines) + "\n\nMarkdown Content:\n" + normalized_body
    else:
        full_text = "Markdown Content:\n" + normalized_body

    return _truncate_markdown(full_text, max_chars)


def _is_js_or_challenge_page(doc: lxml.html.HtmlElement) -> bool:
    """Detect Cloudflare/anti-bot challenge pages and empty JS-only SPA shells."""
    full_text_lower = " ".join(doc.itertext()).lower()
    for phrase in _CHALLENGE_PHRASES:
        if phrase in full_text_lower:
            return True

    # Compute visible text excluding script/style/noscript tags.
    clone = copy.deepcopy(doc)
    for tag in ("script", "style", "noscript"):
        for el in clone.xpath(f".//{tag}"):
            el.drop_tree()
    visible_text = _INLINE_WHITESPACE_RE.sub(" ", " ".join(clone.itertext())).strip()

    if len(visible_text) >= 150:
        return False

    has_scripts = bool(doc.xpath(".//script | .//noscript"))
    if not has_scripts:
        return False

    for xpath_expr in _SPA_CONTAINER_XPATHS:
        if doc.xpath(xpath_expr):
            return True

    noscript_text = " ".join(
        " ".join(ns.itertext()).lower() for ns in doc.xpath(".//noscript")
    )
    if "javascript" in noscript_text or "enable js" in noscript_text:
        return True

    return False


def _is_hidden_element(el: lxml.html.HtmlElement) -> bool:
    """Return True if *el* has hidden attributes or inline display:none/visibility:hidden."""
    if "hidden" in el.attrib:
        return True
    if str(el.attrib.get("aria-hidden", "")).strip().lower() == "true":
        return True
    style = el.attrib.get("style", "")
    if style and _HIDDEN_STYLE_RE.search(style):
        return True
    return False


def _clean_lxml_tree(root: lxml.html.HtmlElement, *, mode: str) -> lxml.html.HtmlElement:
    """Return a cleaned copy of *root* with noise, hidden elements, and chrome removed."""
    doc = copy.deepcopy(root)

    for el in list(doc.iter()):
        if not isinstance(el.tag, str):
            continue
        tag = el.tag.lower()
        if tag in _NOISE_TAGS or _is_hidden_element(el):
            el.drop_tree()

    if mode == "article":
        # Prefer substantial semantic main container when available.
        selected = None
        for xpath_expr in (".//article", ".//main", ".//*[@role='main']"):
            candidates = doc.xpath(xpath_expr)
            for cand in candidates:
                cand_text = _INLINE_WHITESPACE_RE.sub(
                    " ", " ".join(cand.itertext())
                ).strip()
                if len(cand_text) >= 100:
                    selected = cand
                    break
            if selected is not None:
                break

        body = doc.find(".//body")
        target = selected if selected is not None else (body if body is not None else doc)

        # Strip chrome tags (preserve <header> inside <article> if it holds a heading).
        for el in list(target.iter()):
            if el is target or not isinstance(el.tag, str):
                continue
            tag = el.tag.lower()
            if tag in _CHROME_TAGS:
                if tag == "header" and target.tag.lower() == "article":
                    if el.xpath(".//h1 | .//h2"):
                        continue
                el.drop_tree()
        return target

    body = doc.find(".//body")
    return body if body is not None else doc


def _extract_code_language(pre_el: lxml.html.HtmlElement) -> str:
    """Infer fence language from class attributes on <pre> or its child <code>."""
    candidates = [pre_el.attrib.get("class", "")]
    code_el = pre_el.find(".//code")
    if code_el is not None:
        candidates.insert(0, code_el.attrib.get("class", ""))
    for cls_str in candidates:
        if not cls_str:
            continue
        match = _LANG_CLASS_RE.search(cls_str)
        if match:
            return match.group(1).lower()
    return ""


def _serialize_inline(node: lxml.html.HtmlElement, base_url: str) -> str:
    """Serialize *node* children and text into inline Markdown."""
    parts: list[str] = []
    if node.text:
        parts.append(_INLINE_WHITESPACE_RE.sub(" ", node.text))
    for child in node:
        if not isinstance(child.tag, str):
            if child.tail:
                parts.append(_INLINE_WHITESPACE_RE.sub(" ", child.tail))
            continue
        parts.append(_serialize_node(child, base_url=base_url, list_depth=0, inline=True))
        if child.tail:
            parts.append(_INLINE_WHITESPACE_RE.sub(" ", child.tail))
    return "".join(parts)


def _serialize_table(table_el: lxml.html.HtmlElement, base_url: str) -> str:
    """Convert an HTML <table> into a GFM pipe table."""
    rows: list[list[str]] = []
    header_row_idx: int | None = None

    for tr in table_el.xpath(".//tr"):
        cells: list[str] = []
        has_th = False
        for cell in tr:
            if not isinstance(cell.tag, str):
                continue
            ctag = cell.tag.lower()
            if ctag not in ("th", "td"):
                continue
            if ctag == "th":
                has_th = True
            cell_md = _INLINE_WHITESPACE_RE.sub(
                " ", _serialize_inline(cell, base_url)
            ).strip().replace("|", "\\|")
            cells.append(cell_md)
        if cells:
            if header_row_idx is None and (
                has_th or (tr.getparent() is not None and tr.getparent().tag.lower() == "thead")
            ):
                header_row_idx = len(rows)
            rows.append(cells)

    if not rows:
        return ""

    num_cols = max(len(r) for r in rows)
    padded = [r + [""] * (num_cols - len(r)) for r in rows]

    if header_row_idx is None:
        header = padded[0]
        body_rows = padded[1:]
    else:
        header = padded[header_row_idx]
        body_rows = [r for idx, r in enumerate(padded) if idx != header_row_idx]

    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join("---" for _ in range(num_cols)) + " |",
    ]
    for r in body_rows:
        lines.append("| " + " | ".join(r) + " |")
    return "\n\n" + "\n".join(lines) + "\n\n"


def _serialize_list(
    list_el: lxml.html.HtmlElement,
    base_url: str,
    *,
    ordered: bool,
    depth: int,
) -> str:
    """Serialize <ul> or <ol> with nested list indentation."""
    lines: list[str] = []
    indent = "  " * depth
    idx = 1

    for child in list_el:
        if not isinstance(child.tag, str) or child.tag.lower() != "li":
            continue
        marker = f"{idx}." if ordered else "-"
        idx += 1

        inline_parts: list[str] = []
        nested_blocks: list[str] = []
        if child.text:
            inline_parts.append(_INLINE_WHITESPACE_RE.sub(" ", child.text))

        for sub in child:
            if not isinstance(sub.tag, str):
                if sub.tail:
                    inline_parts.append(_INLINE_WHITESPACE_RE.sub(" ", sub.tail))
                continue
            sub_tag = sub.tag.lower()
            if sub_tag in ("ul", "ol"):
                nested_blocks.append(
                    _serialize_list(
                        sub,
                        base_url,
                        ordered=(sub_tag == "ol"),
                        depth=depth + 1,
                    ).strip("\n")
                )
            else:
                inline_parts.append(
                    _serialize_node(sub, base_url=base_url, list_depth=depth, inline=True)
                )
            if sub.tail:
                inline_parts.append(_INLINE_WHITESPACE_RE.sub(" ", sub.tail))

        item_text = re.sub(r"[ \t]+", " ", "".join(inline_parts)).strip()
        lines.append(f"{indent}{marker} {item_text}".rstrip())
        for nb in nested_blocks:
            if nb:
                lines.append(nb)

    if not lines:
        return ""
    if depth == 0:
        return "\n\n" + "\n".join(lines) + "\n\n"
    return "\n" + "\n".join(lines)


def _serialize_node(
    el: lxml.html.HtmlElement,
    *,
    base_url: str,
    list_depth: int = 0,
    inline: bool = False,
) -> str:
    """Recursively serialize an ``lxml.html.HtmlElement`` into Markdown."""
    if not isinstance(el.tag, str):
        return ""

    tag = el.tag.lower()

    if tag in ("h1", "h2", "h3", "h4", "h5", "h6"):
        level = int(tag[1])
        text = _INLINE_WHITESPACE_RE.sub(" ", _serialize_inline(el, base_url)).strip()
        return f"\n\n{'#' * level} {text}\n\n" if text else ""

    if tag == "br":
        return "  \n"

    if tag == "hr":
        return "\n\n---\n\n"

    if tag in ("strong", "b"):
        inner = _serialize_inline(el, base_url).strip()
        return f"**{inner}**" if inner else ""

    if tag in ("em", "i"):
        inner = _serialize_inline(el, base_url).strip()
        return f"*{inner}*" if inner else ""

    if tag in ("del", "s"):
        inner = _serialize_inline(el, base_url).strip()
        return f"~~{inner}~~" if inner else ""

    if tag == "code":
        raw_code = "".join(el.itertext())
        if not raw_code:
            return ""
        if "`" in raw_code:
            return f"`` {raw_code} ``"
        return f"`{raw_code}`"

    if tag == "pre":
        code_text = "".join(el.itertext()).strip("\n")
        if not code_text:
            return ""
        lang = _extract_code_language(el)
        fence = _choose_fence(code_text)
        return f"\n\n{fence}{lang}\n{code_text}\n{fence}\n\n"

    if tag == "a":
        href = (el.attrib.get("href") or "").strip()
        label = _serialize_inline(el, base_url).strip()
        if (
            not href
            or href == "#"
            or href.lower().startswith("javascript:")
        ):
            return label
        resolved = urljoin(base_url, href) if base_url else href
        if not label:
            return ""
        return f"[{label}]({resolved})"

    if tag == "img":
        src = (el.attrib.get("src") or "").strip()
        if not src or src.lower().startswith("data:"):
            return ""
        resolved = urljoin(base_url, src) if base_url else src
        alt = (el.attrib.get("alt") or "").strip().replace("]", "\\]")
        return f"![{alt}]({resolved})"

    if tag == "blockquote":
        inner_parts: list[str] = []
        if el.text:
            inner_parts.append(_INLINE_WHITESPACE_RE.sub(" ", el.text))
        for child in el:
            inner_parts.append(
                _serialize_node(child, base_url=base_url, list_depth=list_depth)
            )
            if child.tail:
                inner_parts.append(_INLINE_WHITESPACE_RE.sub(" ", child.tail))
        inner = _normalize_whitespace("".join(inner_parts))
        if not inner:
            return ""
        quoted = "\n".join(
            f"> {line}" if line else ">" for line in inner.split("\n")
        )
        return f"\n\n{quoted}\n\n"

    if tag in ("ul", "ol"):
        return _serialize_list(
            el, base_url, ordered=(tag == "ol"), depth=list_depth
        )

    if tag == "table":
        return _serialize_table(el, base_url)

    if tag == "p":
        inner = re.sub(r"[ \t]+(?!\n)", " ", _serialize_inline(el, base_url)).strip()
        if not inner:
            return ""
        return f" {inner} " if inline else f"\n\n{inner}\n\n"

    # Generic container (div, section, article, main, span, etc.)
    parts: list[str] = []
    if el.text:
        parts.append(_INLINE_WHITESPACE_RE.sub(" ", el.text))
    for child in el:
        parts.append(
            _serialize_node(
                child, base_url=base_url, list_depth=list_depth, inline=inline
            )
        )
        if child.tail:
            parts.append(_INLINE_WHITESPACE_RE.sub(" ", child.tail))
    content = "".join(parts)
    class_tokens = (el.attrib.get("class") or "").split()
    if (
        tag in ("div", "section", "article", "main", "figure", "figcaption", "header", "footer", "aside")
        or "block" in class_tokens
    ):
        stripped = content.strip()
        if not stripped:
            return ""
        return f" {stripped} " if inline else f"\n\n{stripped}\n\n"
    return content


def _lxml_to_markdown(
    doc: lxml.html.HtmlElement, *, base_url: str, mode: str
) -> str:
    """Convert parsed ``lxml.html.HtmlElement`` to normalized Markdown."""
    cleaned = _clean_lxml_tree(doc, mode=mode)
    raw_md = _serialize_node(cleaned, base_url=base_url)
    return _normalize_whitespace(raw_md)


def _is_code_or_table_heavy(doc: lxml.html.HtmlElement, base_url: str) -> bool:
    """Return True if the document is code-heavy, table-heavy, or hosted on github.com."""
    host = (urlparse(base_url).hostname or "").lower()
    if host == "github.com" or host.endswith(".github.com"):
        return True

    if len(doc.xpath(".//pre")) >= 2:
        return True

    for table in doc.xpath(".//table"):
        rows = table.xpath(".//tr")
        if len(rows) >= 2:
            max_cols = max((len(r.xpath("./th | ./td")) for r in rows), default=0)
            if max_cols >= 2:
                return True

    return False


def _extract_metadata(
    doc: lxml.html.HtmlElement, html: str, base_url: str
) -> tuple[str, str, str]:
    """Extract (title, author, date) from HTML <title> and trafilatura metadata."""
    title = ""
    title_el = doc.find(".//title")
    if title_el is not None and title_el.text:
        title = _INLINE_WHITESPACE_RE.sub(" ", title_el.text).strip()

    author = ""
    date = ""
    try:
        meta = trafilatura.extract_metadata(
            html, default_url=base_url or None, extensive=False
        )
        if meta is not None:
            if not title and getattr(meta, "title", None):
                title = str(meta.title).strip()
            if getattr(meta, "author", None):
                author = str(meta.author).strip()
            if getattr(meta, "date", None):
                date = str(meta.date).strip()
    except Exception:
        pass

    return title, author, date


def html_to_markdown(
    html: str,
    *,
    base_url: str = "",
    mode: str = "article",
    max_chars: int = 30000,
) -> str:
    """Convert an HTML string to clean, structured Markdown.

    Uses ``trafilatura`` for prose articles and an in-house ``lxml.html``
    structural serializer for code-heavy pages, tables, and ``mode='full'``.
    Detects JS-only SPA shells and anti-bot challenge pages and returns an
    escalation hint for ``Browser_navigate``.
    """
    if not isinstance(html, str) or not html.strip():
        return "Error: Empty HTML content."

    norm_mode = _normalize_mode(mode)
    try:
        doc = lxml.html.fromstring(html)
    except Exception as exc:
        return f"Error: Failed to parse HTML: {exc}"

    if _is_js_or_challenge_page(doc):
        target = base_url or "the URL"
        return (
            f"Error: Page at {target} appears to require JavaScript or interactive "
            f"challenge rendering (SPA shell or anti-bot gate detected). "
            f"Escalate to Browser_navigate({base_url!r})."
        )

    title, author, date = _extract_metadata(doc, html, base_url)

    body_md = ""
    if norm_mode == "full":
        body_md = _lxml_to_markdown(doc, base_url=base_url, mode="full")
    else:
        if _is_code_or_table_heavy(doc, base_url):
            body_md = _lxml_to_markdown(doc, base_url=base_url, mode="article")
        else:
            trafilatura_md = ""
            try:
                trafilatura_md = (
                    trafilatura.extract(
                        html,
                        url=base_url or None,
                        output_format="markdown",
                        include_links=True,
                        include_tables=True,
                        include_formatting=True,
                        include_images=True,
                        favor_recall=True,
                    )
                    or ""
                )
            except Exception:
                trafilatura_md = ""

            if len(trafilatura_md.strip()) < 200:
                lxml_md = _lxml_to_markdown(doc, base_url=base_url, mode="article")
                if not trafilatura_md.strip() or len(lxml_md) >= 400:
                    body_md = lxml_md
                else:
                    body_md = trafilatura_md
            else:
                body_md = trafilatura_md

    return _format_output(
        body_md,
        title=title,
        url=base_url,
        author=author,
        date=date,
        max_chars=max_chars,
    )


def _handle_non_html_response(
    result: _FetchResult, *, max_chars: int
) -> str | None:
    """Format ``text/markdown``, ``text/plain``, or ``application/json`` responses."""
    ctype = result.headers.get("content-type", "").split(";", 1)[0].strip().lower()
    if ctype in ("text/markdown", "text/x-markdown", "text/plain"):
        text = _decode_bytes(result.content, result.headers, result.encoding)
        return _format_output(text, url=result.final_url, max_chars=max_chars)

    if ctype in ("application/json", "text/json") or ctype.endswith("+json"):
        raw_text = _decode_bytes(result.content, result.headers, result.encoding)
        try:
            parsed = json.loads(raw_text)
            pretty = json.dumps(parsed, indent=2, ensure_ascii=False)
        except Exception:
            pretty = raw_text
        fence = _choose_fence(pretty)
        fenced = f"{fence}json\n{pretty}\n{fence}"
        return _format_output(fenced, url=result.final_url, max_chars=max_chars)

    return None


def _fetch_github_blob(
    url: str,
    owner: str,
    repo: str,
    ref: str,
    path: str,
    *,
    max_chars: int,
    timeout: float,
) -> str:
    """Fetch a GitHub blob via ``raw.githubusercontent.com``."""
    raw_url = f"https://raw.githubusercontent.com/{owner}/{repo}/{ref}/{path}"
    ssrf_err = _validate_url(raw_url)
    if ssrf_err is not None:
        return ssrf_err

    result = _http_get(raw_url, timeout=timeout)
    if result.error is not None:
        return result.error

    text = _decode_bytes(result.content, result.headers, result.encoding)
    filename = posixpath.basename(path.split("?", 1)[0])
    ext = posixpath.splitext(filename)[1].lower()
    title = f"{owner}/{repo}: {path}"

    if ext in _RAW_TEXT_EXTENSIONS:
        return _format_output(text, title=title, url=url, max_chars=max_chars)

    lang = _EXT_TO_LANG.get(ext, "")
    if not lang and filename.lower() == "dockerfile":
        lang = "dockerfile"
    fence = _choose_fence(text)
    fenced = f"{fence}{lang}\n{text.rstrip()}\n{fence}"
    return _format_output(fenced, title=title, url=url, max_chars=max_chars)


def _extract_body_after_header(formatted: str) -> str:
    """Return the body portion after ``Markdown Content:\\n`` if present."""
    marker = "Markdown Content:\n"
    idx = formatted.find(marker)
    return formatted[idx + len(marker) :] if idx != -1 else formatted


def fetch_page_as_markdown(
    url: str,
    *,
    mode: str = "article",
    max_chars: int = 30000,
    timeout: float = 15.0,
) -> str:
    """Fetch *url* safely and convert it to clean Markdown.

    Enforces SSRF validation, stealth HTTP fetching, 5 MB size cap,
    GitHub raw fast paths, content-type handling, and adaptive HTML conversion.
    """
    ssrf_err = _validate_url(url)
    if ssrf_err is not None:
        return ssrf_err

    norm_mode = _normalize_mode(mode)

    blob_match = _GITHUB_BLOB_RE.match(url.strip())
    if blob_match:
        owner, repo, ref, path = blob_match.groups()
        return _fetch_github_blob(
            url, owner, repo, ref, path, max_chars=max_chars, timeout=timeout
        )

    result = _http_get(url, timeout=timeout)

    root_match = _GITHUB_ROOT_RE.match(url.strip())
    if result.error is not None:
        if root_match:
            owner, repo, _ref = root_match.groups()
            readme_url = f"https://raw.githubusercontent.com/{owner}/{repo}/HEAD/README.md"
            if _validate_url(readme_url) is None:
                readme_res = _http_get(readme_url, timeout=timeout)
                if readme_res.error is None and readme_res.content.strip():
                    readme_text = _decode_bytes(
                        readme_res.content, readme_res.headers, readme_res.encoding
                    )
                    return _format_output(
                        readme_text,
                        title=f"{owner}/{repo}",
                        url=url,
                        max_chars=max_chars,
                    )
        return result.error

    non_html = _handle_non_html_response(result, max_chars=max_chars)
    if non_html is not None:
        return non_html

    html = _decode_bytes(result.content, result.headers, result.encoding)
    converted = html_to_markdown(
        html,
        base_url=result.final_url,
        mode=norm_mode,
        max_chars=max_chars,
    )

    if root_match:
        body_only = _extract_body_after_header(converted)
        is_thin = converted.startswith("Error:") or len(body_only.strip()) < 600
        if is_thin:
            owner, repo, _ref = root_match.groups()
            readme_url = f"https://raw.githubusercontent.com/{owner}/{repo}/HEAD/README.md"
            if _validate_url(readme_url) is None:
                readme_res = _http_get(readme_url, timeout=timeout)
                if readme_res.error is None and readme_res.content.strip():
                    readme_text = _decode_bytes(
                        readme_res.content, readme_res.headers, readme_res.encoding
                    )
                    return _format_output(
                        readme_text,
                        title=f"{owner}/{repo}",
                        url=result.final_url,
                        max_chars=max_chars,
                    )

    return converted
