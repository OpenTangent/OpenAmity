import os
import re
import ssl
import socket
import time
import json
import email
import base64
import smtplib
import imaplib
import logging
import mimetypes
from email.message import EmailMessage
from email.header import decode_header
from email import policy
from typing import List, Dict, Any, Optional, Tuple

from config import paths as app_paths
from core.cerebrum import Tool
from core.email_auth import OAuth2TokenManager, build_xoauth2_string
from core.email_archive import EmailArchive, decode_mime_header, html_to_plain_text

logger = logging.getLogger("tool.Email")

_decode_mime_header = decode_mime_header
_html_to_plain_text = html_to_plain_text


MAX_ATTACHMENT_SIZE_BYTES = 25 * 1024 * 1024  # 25 MB max total attachment size (Gmail standard)


def _parse_bool_param(value: Any, default: bool = False) -> bool:
    """Safely parses boolean tool parameters (including stringified booleans)."""
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        cleaned = value.strip().lower()
        if cleaned in ("true", "1", "yes", "on"):
            return True
        if cleaned in ("false", "0", "no", "off", ""):
            return False
    return bool(value)


def _parse_imap_fetch_data(msg_data: Any) -> Tuple[Optional[bytes], bool]:
    """
    Extracts raw payload bytes and whether the IMAP \\Seen flag is set from an
    imaplib FETCH response, handling FLAGS placed either before or after literals
    without scanning message body bytes.
    """
    raw_bytes: Optional[bytes] = None
    meta_chunks: List[str] = []

    for part in msg_data or []:
        if isinstance(part, tuple):
            if len(part) >= 1 and part[0]:
                meta_chunks.append(
                    part[0].decode("ascii", errors="ignore")
                    if isinstance(part[0], bytes)
                    else str(part[0])
                )
            if len(part) >= 2 and isinstance(part[1], (bytes, bytearray)):
                payload = bytes(part[1])
                if raw_bytes is None or len(payload) > len(raw_bytes):
                    raw_bytes = payload
        elif isinstance(part, bytes):
            meta_chunks.append(part.decode("ascii", errors="ignore"))
        elif isinstance(part, str):
            meta_chunks.append(part)

    flags_str = " ".join(meta_chunks)
    flag_groups = re.findall(r"FLAGS\s*\(([^)]*)\)", flags_str, flags=re.IGNORECASE)
    target_str = " ".join(flag_groups) if flag_groups else flags_str
    is_seen = bool(re.search(r"\\seen(?![a-z0-9_-])", target_str, flags=re.IGNORECASE))
    return raw_bytes, is_seen


_IMAP_DATE_RE = re.compile(
    r"^(0?[1-9]|[12][0-9]|3[01])-(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)-[0-9]{4}$"
)
_IMAP_UID_RE = re.compile(r"^[0-9]+$")


def _quote_imap_string(value: Any) -> str:
    """Return ``value`` as a safe IMAP quoted string (including the quotes).

    Rejects CR/LF/NUL (which could break out of the quoted argument and inject
    raw IMAP protocol tokens) and escapes ``\\`` and ``"``.
    """
    text = "" if value is None else str(value)
    if "\r" in text or "\n" in text or "\x00" in text:
        raise ValueError("IMAP string must not contain CR, LF or NUL characters")
    return '"' + text.replace("\\", "\\\\").replace('"', '\\"') + '"'


def _validate_imap_search_date(value: Any) -> str:
    """Validate a strict IMAP ``DD-Mon-YYYY`` search date and return it."""
    text = str(value).strip()
    if not _IMAP_DATE_RE.match(text):
        raise ValueError("since_date must use the format DD-Mon-YYYY (e.g. 01-Jan-2025)")
    return text


def _validate_imap_uid(value: Any) -> str:
    """Validate that ``value`` is a single numeric IMAP UID (no ranges / wildcards)."""
    text = str(value).strip()
    if not _IMAP_UID_RE.match(text):
        raise ValueError(f"'{text}' is not a valid numeric IMAP UID")
    return text


# Path components that must never be sent out or written over.
_SENSITIVE_PATH_NAMES = frozenset({
    ".env", ".ssh", ".gnupg", ".aws", ".kube", ".config", ".netrc", ".git-credentials",
    ".docker", ".password-store", "api_keys.json", "credentials",
    "credentials.json", "token.json", "id_rsa", "id_ed25519", "id_ecdsa", "id_dsa",
    "authorized_keys", "known_hosts", "browser_data", "cookies.sqlite",
})


def _safe_agent_dirname(agent_name: Any) -> str:
    name = os.path.basename(str(agent_name or "Agent").replace("\\", "/").strip())
    if name in ("", ".", "..") or "\x00" in name:
        return "Agent"
    return name


def _is_sensitive_relpath(rel_path: str) -> bool:
    for part in rel_path.replace("\\", "/").split("/"):
        low = part.lower()
        if not low or low == ".":
            continue
        if low in _SENSITIVE_PATH_NAMES or low.startswith(".env"):
            return True
    return False


def _realpath_within(path: str, root: str) -> bool:
    try:
        return os.path.commonpath([path, root]) == root
    except ValueError:
        return False


def _approved_attachment_roots(agent_name: str = "Agent", agent_id: Optional[str] = None) -> List[str]:
    """Real paths of directories from which files may be attached to outbound email."""
    name = _safe_agent_dirname(agent_name)
    roots = [
        os.path.expanduser(f"~/Documents/{name}"),
        os.path.expanduser(f"~/Pictures/{name}"),
        os.path.expanduser(f"~/Downloads/{name}"),
    ]
    if agent_id:
        try:
            roots.extend([
                app_paths.get_browser_screenshot_dir(agent_id),
                app_paths.get_generated_media_dir(agent_id),
                app_paths.get_audio_cache_dir(agent_id),
            ])
        except Exception:
            pass
    try:
        import tempfile
        roots.append(tempfile.gettempdir())
    except Exception:
        pass
    return [os.path.realpath(r) for r in roots]


def _confine_to_roots(candidate: str, roots: List[str]) -> Optional[str]:
    """Return the canonical path of ``candidate`` if it is a regular, non-symlink,
    non-sensitive file inside one of ``roots``; otherwise None."""
    try:
        if os.path.islink(candidate):
            return None
        real = os.path.realpath(candidate)
    except (OSError, ValueError):
        return None
    for root in roots:
        if _realpath_within(real, root):
            rel = os.path.relpath(real, root)
            if _is_sensitive_relpath(rel):
                return None
            return real if os.path.isfile(real) else None
    return None


def _resolve_attachment_path(
    raw_path: str,
    agent_name: str = "Agent",
    agent_id: Optional[str] = None,
) -> Optional[str]:
    """Resolves an outbound attachment path or filename within the agent's approved
    directories (``~/{Documents,Pictures,Downloads}/<agent>``, agent media/cache dirs).

    Paths are canonicalised with ``os.path.realpath``; symlinks, traversal, files
    outside the approved roots and credential/secret files are rejected (None).
    """
    if not raw_path:
        return None

    raw_path = str(raw_path).strip()
    if not raw_path or "\x00" in raw_path:
        return None
    # Reject path traversal segments ('..') cleanly
    norm_parts = raw_path.replace("\\", "/").split("/")
    if ".." in norm_parts:
        return None

    roots = _approved_attachment_roots(agent_name, agent_id)
    expanded = os.path.expanduser(raw_path)

    if os.path.isabs(expanded):
        return _confine_to_roots(expanded, roots)

    # Bare/relative filename: search the agent's standard folders only
    name = _safe_agent_dirname(agent_name)
    candidate_dirs = [
        os.path.expanduser(f"~/Downloads/{name}"),
        os.path.expanduser(f"~/Documents/{name}"),
        os.path.expanduser(f"~/Pictures/{name}"),
        os.path.expanduser(f"~/Documents/{name}/.scratch"),
    ]
    for cdir in candidate_dirs:
        found = _confine_to_roots(os.path.join(cdir, expanded), roots)
        if found:
            return found

    return None


def _sanitize_attachment_filename(filename: str, fallback: str) -> str:
    """Reduce an attacker-controlled attachment name to a safe, non-hidden basename."""
    name = str(filename or "").replace("\x00", "")
    name = name.replace("\\", "/").split("/")[-1]
    name = re.sub(r'[/\\?%*:|"<>\x00-\x1f\x7f]', "_", name).strip()
    name = name.lstrip(". ").rstrip(". ")
    if not name or name in (".", ".."):
        return fallback
    return name[:200]


def _write_attachment_no_overwrite(target_dir: str, filename: str, payload: bytes) -> str:
    """Write ``payload`` into ``target_dir`` without ever overwriting or following a
    pre-existing file. Returns the final path (deduplicated with ' (n)' suffixes)."""
    real_dir = os.path.realpath(target_dir)
    stem, ext = os.path.splitext(filename)
    for attempt in range(0, 1000):
        candidate_name = filename if attempt == 0 else f"{stem} ({attempt}){ext}"
        target = os.path.join(real_dir, candidate_name)
        if os.path.dirname(os.path.realpath(target)) != real_dir:
            raise ValueError("Attachment target escapes the download directory")
        try:
            fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), 0o600)
        except FileExistsError:
            continue
        with os.fdopen(fd, "wb") as f:
            f.write(payload)
        return target
    raise FileExistsError(f"Could not find a free filename for '{filename}'")


class EmailTool(Tool):
    name = "Email"
    icon = "✉️"
    color = "#4169E1"
    async_commands = []
    sleep_exempt = False
    required_capabilities = ("network", "credentials", "filesystem_agent", "pulse_emit")
    description = (
        "Manage the agent's dedicated email account: send emails, fetch recent messages, "
        "read full emails, search mailboxes, download attachments, and organize folders. "
        "Retrieved emails are moved to a local archive and cleared from the IMAP server to "
        "prevent server mailbox quota exhaustion while preserving their unread status; "
        "reading an email does not mark it as read, so call Email_mark_as_read explicitly "
        "once you have read and handled it."
    )
    commands = [
        "send_email",
        "fetch_emails",
        "read_email",
        "search_emails",
        "download_attachment",
        "mark_as_read",
        "delete_email",
        "list_folders",
        "sync_emails"
    ]

    def __init__(self, orchestrator=None):
        super().__init__(orchestrator)
        self._token_manager = OAuth2TokenManager()
        self._archive = None
        self.email_received_callback = None
        self._monitor = None

    def register_pulse_trigger(self, pulse_engine):
        if pulse_engine is None:
            return
        self.email_received_callback = pulse_engine.handle_email_message
        pulse_engine.email_unread_checker = self.has_unread_pending_emails
        try:
            self.sync_monitor_state()
        except Exception as e:
            logger.warning(f"Failed to sync EmailMonitor state: {e}")

    def unregister_pulse_trigger(self, pulse_engine):
        self.email_received_callback = None
        if pulse_engine is not None:
            if getattr(pulse_engine, "email_unread_checker", None) == self.has_unread_pending_emails:
                pulse_engine.email_unread_checker = None
            if hasattr(pulse_engine, "cancel_pending_email_pulse"):
                pulse_engine.cancel_pending_email_pulse()

    def on_agent_pause(self):
        try:
            self.sync_monitor_state()
        except Exception as e:
            logger.debug(f"EmailTool.on_agent_pause sync warning: {e}")

    def on_agent_resume(self):
        try:
            self.sync_monitor_state()
        except Exception as e:
            logger.debug(f"EmailTool.on_agent_resume sync warning: {e}")

    @property
    def monitor(self):
        return self._monitor

    def _on_email_received(
        self,
        sender_email: str,
        sender_name: str = "",
        uid: str = "",
        message_id: str = "",
        folder: str = "INBOX",
        **kwargs,
    ):
        callback = getattr(self, "email_received_callback", None)
        if callable(callback):
            callback(
                sender_email=sender_email,
                sender_name=sender_name,
                uid=uid,
                message_id=message_id,
                folder=folder,
                **kwargs,
            )

    def sync_monitor_state(self) -> bool:
        """
        Starts, reconfigures, or stops the background IMAP EmailMonitor according to
        live settings (`core.auto-pulse.email`), credentials, and orchestrator pause state.
        """
        if self._monitor is None:
            from core.email_monitor import EmailMonitor
            self._monitor = EmailMonitor(
                email_tool=self,
                orchestrator=self.orchestrator,
                folder="INBOX",
                email_received_callback=self._on_email_received,
            )
        else:
            self._monitor.orchestrator = self.orchestrator
            self._monitor.agent_id = getattr(self.orchestrator, "agent_id", None) if self.orchestrator else None
            self._monitor.email_received_callback = self._on_email_received
        return self._monitor.sync_state()

    def has_unread_pending_emails(
        self,
        pending_emails: Optional[List[Dict[str, Any]]] = None,
        has_untracked: bool = False,
    ) -> bool:
        """
        Pre-dispatch check invoked by PulseEngine right before firing an email pulse.
        Returns False only when local archiving is active, all triggering emails are tracked,
        and every single tracked email has already been archived and marked read (`is_read == 1`).
        """
        if has_untracked or not pending_emails:
            return True

        try:
            cfg = self._get_settings()
        except Exception:
            return True

        if not cfg.get("archive_local", True):
            return True

        archive = self.archive
        if archive is None or not hasattr(archive, "find_email_read_status"):
            return True

        checked_any = False
        for item in pending_emails:
            if not isinstance(item, dict):
                return True
            uid = str(item.get("uid") or "").strip()
            msg_id = str(item.get("message_id") or "").strip()
            folder = str(item.get("folder") or "INBOX").strip() or "INBOX"
            if not uid and not msg_id:
                return True
            checked_any = True
            try:
                status = archive.find_email_read_status(
                    folder=folder,
                    message_id=msg_id,
                    server_uid=uid,
                )
            except Exception as e:
                logger.debug(f"has_unread_pending_emails archive check failed: {e}")
                return True
            # None -> still waiting on IMAP server; False -> archived and still unread
            if status is None or status is False:
                return True

        return not checked_any

    def shutdown(self):
        """Stops the background IMAP email monitor cleanly."""
        if self._monitor is not None:
            try:
                self._monitor.stop()
            except Exception as e:
                logger.debug(f"Error stopping EmailMonitor during shutdown: {e}")
            self._monitor = None

    @property
    def archive(self) -> EmailArchive:
        agent_id = getattr(self.orchestrator, "agent_id", None) if self.orchestrator else None
        if self._archive is None:
            self._archive = EmailArchive(agent_id=agent_id)
        elif not getattr(self._archive, "_custom_db", False) and getattr(self._archive, "agent_id", None) != agent_id:
            self._archive = EmailArchive(agent_id=agent_id)
        return self._archive

    def _get_settings(self) -> Dict[str, Any]:
        """Loads live email configuration from SettingsManager and environment."""
        sm = self.orchestrator.settings_manager if (self.orchestrator and hasattr(self.orchestrator, 'settings_manager')) else None

        def get_val(env_key: str, default: str = "") -> str:
            if sm and hasattr(sm, 'get_env'):
                return sm.get_env(env_key, default)
            return os.getenv(env_key, default)

        auth_type = get_val("EMAIL_AUTH_TYPE", "password").lower()
        email_address = get_val("EMAIL_ADDRESS", "")
        password = get_val("EMAIL_PASSWORD", "")
        oauth_client_id = get_val("EMAIL_OAUTH_CLIENT_ID", "")
        oauth_client_secret = get_val("EMAIL_OAUTH_CLIENT_SECRET", "")
        oauth_refresh_token = get_val("EMAIL_OAUTH_REFRESH_TOKEN", "")

        imap_host = get_val("EMAIL_IMAP_HOST", "")
        imap_port = int(get_val("EMAIL_IMAP_PORT", "993") or 993)
        imap_security = get_val("EMAIL_IMAP_SECURITY", "SSL/TLS").upper()

        smtp_host = get_val("EMAIL_SMTP_HOST", "")
        smtp_port = int(get_val("EMAIL_SMTP_PORT", "465") or 465)
        smtp_security = get_val("EMAIL_SMTP_SECURITY", "SSL/TLS").upper()

        archive_local = True
        if sm and hasattr(sm, 'get'):
            archive_local = sm.get("core.tools.email_archive_local", True)
        env_archive = get_val("EMAIL_ARCHIVE_LOCAL", "")
        if env_archive != "":
            archive_local = env_archive.lower() in ("true", "1", "yes", "on")

        # Determine if remote server should be purged after archiving:
        # Standard IMAP servers default to True (delete/purge from server so quota does not fill up).
        # Google and similar large cloud services can keep a copy on their servers (default False).
        is_cloud = self._is_large_cloud_provider(imap_host, email_address)
        default_delete = not is_cloud

        delete_from_server = default_delete
        if sm and hasattr(sm, 'get'):
            val = sm.get("core.tools.email_delete_from_server", None)
            if val is not None:
                delete_from_server = bool(val)
        env_delete = get_val("EMAIL_DELETE_FROM_SERVER", "")
        if env_delete != "":
            delete_from_server = env_delete.lower() in ("true", "1", "yes", "on")

        agent_name = "Agent"
        if sm and hasattr(sm, 'get'):
            agent_name = sm.get("core.agent.name", "Agent")

        display_name = get_val("EMAIL_DISPLAY_NAME", "") or agent_name
        username = get_val("EMAIL_USERNAME", "") or email_address

        return {
            "auth_type": auth_type,
            "email_address": email_address,
            "password": password,
            "oauth_client_id": oauth_client_id,
            "oauth_client_secret": oauth_client_secret,
            "oauth_refresh_token": oauth_refresh_token,
            "imap_host": imap_host,
            "imap_port": imap_port,
            "imap_security": imap_security,
            "smtp_host": smtp_host,
            "smtp_port": smtp_port,
            "smtp_security": smtp_security,
            "display_name": display_name,
            "username": username,
            "agent_name": agent_name,
            "archive_local": archive_local,
            "delete_from_server": delete_from_server
        }

    @staticmethod
    def _is_large_cloud_provider(imap_host: str = "", email_address: str = "") -> bool:
        """
        Detects if the account is Google / Gmail or similar large cloud provider
        capable of keeping a persistent server copy without standard IMAP mailbox quota exhaustion.
        """
        host = str(imap_host).strip().lower()
        email_str = str(email_address).strip().lower()
        if any(h in host for h in ["gmail.com", "googlemail.com", "google.com"]):
            return True
        if any(h in host for h in ["outlook.office365.com", "office365.com", "outlook.com"]):
            return True
        if any(d in email_str for d in ["@gmail.com", "@googlemail.com", "@outlook.", "@hotmail.", "@live.", "@msn."]):
            return True
        return False

    @staticmethod
    def _safe_close_imap(imap: Any) -> None:
        """Safely terminates an IMAP client socket."""
        if not imap:
            return
        try:
            if hasattr(imap, "shutdown"):
                imap.shutdown()
            elif hasattr(imap, "sock") and imap.sock:
                imap.sock.close()
        except Exception:
            pass

    def _get_imap_connection(self, quiet: bool = False) -> Tuple[bool, Any]:
        """Establishes an authenticated IMAP client session with transient retry logic.

        When `quiet=True` (used by background `EmailMonitor` polls), transient network/SSL
        failures are logged at DEBUG so `EmailMonitor` owns rate-limited WARNING/backoff reporting
        without dumping repetitive stack traces to the console.
        """
        cfg = self._get_settings()
        if not cfg["imap_host"]:
            logger.error("IMAP connection aborted: EMAIL_IMAP_HOST is not configured.")
            return False, "IMAP server host is not configured. Please set EMAIL_IMAP_HOST in settings."
        if not cfg["email_address"]:
            logger.error("IMAP connection aborted: EMAIL_ADDRESS is not configured.")
            return False, "Email address is not configured. Please set EMAIL_ADDRESS in settings."

        max_attempts = 2
        timeout = 30
        last_error = ""

        for attempt in range(1, max_attempts + 1):
            imap = None
            try:
                logger.debug(f"Connecting to IMAP server {cfg['imap_host']}:{cfg['imap_port']} (Attempt {attempt}/{max_attempts}, Security: {cfg['imap_security']}, Auth: {cfg['auth_type']})")
                if "SSL" in cfg["imap_security"] or cfg["imap_port"] == 993:
                    context = ssl.create_default_context()
                    imap = imaplib.IMAP4_SSL(cfg["imap_host"], cfg["imap_port"], ssl_context=context, timeout=timeout)
                else:
                    imap = imaplib.IMAP4(cfg["imap_host"], cfg["imap_port"], timeout=timeout)
                    if "STARTTLS" in cfg["imap_security"]:
                        imap.starttls(ssl_context=ssl.create_default_context())

                # Authentication
                if cfg["auth_type"] == "oauth2":
                    logger.debug(f"Retrieving OAuth2 access token for IMAP user: {cfg['email_address']}...")
                    success, token_or_err = self._token_manager.get_access_token(
                        cfg["oauth_client_id"],
                        cfg["oauth_client_secret"],
                        cfg["oauth_refresh_token"]
                    )
                    if not success:
                        try:
                            imap.logout()
                        except Exception:
                            self._safe_close_imap(imap)
                        logger.error(f"IMAP OAuth2 token refresh failed: {token_or_err}")
                        return False, f"IMAP OAuth2 Authentication error: {token_or_err}"

                    auth_str = build_xoauth2_string(cfg["email_address"], token_or_err, as_base64=False)
                    logger.debug(f"Authenticating IMAP via XOAUTH2...")
                    res, data = imap.authenticate("XOAUTH2", lambda x: auth_str)
                    logger.debug(f"IMAP XOAUTH2 response: res={res}, data={data}")
                    if res != "OK":
                        try:
                            imap.logout()
                        except Exception:
                            self._safe_close_imap(imap)
                        logger.error(f"IMAP XOAUTH2 authentication rejected: {data}")
                        return False, f"IMAP XOAUTH2 authentication rejected: {data}"
                    logger.info(f"IMAP authenticated successfully via XOAUTH2 for {cfg['email_address']}")
                else:
                    if not cfg["password"]:
                        try:
                            imap.logout()
                        except Exception:
                            self._safe_close_imap(imap)
                        logger.error("IMAP connection aborted: EMAIL_PASSWORD is not configured.")
                        return False, "Email password is not configured. Please set EMAIL_PASSWORD in settings."
                    logger.debug(f"Authenticating IMAP via password for user: {cfg['username']}...")
                    imap.login(cfg["username"], cfg["password"])
                    logger.info(f"IMAP authenticated successfully via password for {cfg['username']}")

                return True, imap

            except (imaplib.IMAP4.abort, ConnectionResetError, ssl.SSLEOFError, socket.timeout, TimeoutError, OSError) as e:
                last_error = f"{type(e).__name__}: {str(e)}"
                self._safe_close_imap(imap)
                if attempt < max_attempts:
                    log_fn = logger.debug if quiet else logger.warning
                    log_fn(f"Transient IMAP connection failure on attempt {attempt}/{max_attempts} ({last_error}). Retrying in 1s...")
                    time.sleep(1.0)
                    continue
                if quiet:
                    logger.debug(f"Background IMAP connection failed after {max_attempts} attempts: {last_error}")
                else:
                    logger.error(f"IMAP connection failed after {max_attempts} attempts: {last_error}")
                return False, f"IMAP connection or authentication error: {last_error}"
            except Exception as e:
                self._safe_close_imap(imap)
                logger.error(f"IMAP connection failed: {type(e).__name__}: {str(e)}", exc_info=True)
                return False, f"IMAP connection or authentication error: {type(e).__name__}: {str(e)}"

        return False, f"IMAP connection failed: {last_error}"

    def _get_smtp_connection(self) -> Tuple[bool, Any]:
        """Establishes an authenticated SMTP client session with proper EHLO sequencing."""
        cfg = self._get_settings()
        if not cfg["smtp_host"]:
            logger.error("SMTP connection aborted: EMAIL_SMTP_HOST is not configured.")
            return False, "SMTP server host is not configured. Please set EMAIL_SMTP_HOST in settings."
        if not cfg["email_address"]:
            logger.error("SMTP connection aborted: EMAIL_ADDRESS is not configured.")
            return False, "Email address is not configured. Please set EMAIL_ADDRESS in settings."

        logger.debug(f"Connecting to SMTP server {cfg['smtp_host']}:{cfg['smtp_port']} (Security: {cfg['smtp_security']}, Auth: {cfg['auth_type']})")
        try:
            if "SSL" in cfg["smtp_security"] or cfg["smtp_port"] == 465:
                context = ssl.create_default_context()
                smtp = smtplib.SMTP_SSL(cfg["smtp_host"], cfg["smtp_port"], context=context, timeout=20)
                # CRITICAL: Always issue EHLO after establishing SSL connection
                code, resp = smtp.ehlo()
                logger.debug(f"SMTP_SSL initial EHLO response: {code} {resp}")
            else:
                smtp = smtplib.SMTP(cfg["smtp_host"], cfg["smtp_port"], timeout=20)
                code, resp = smtp.ehlo()
                logger.debug(f"SMTP initial EHLO response: {code} {resp}")
                if "STARTTLS" in cfg["smtp_security"] or smtp.has_extn("STARTTLS"):
                    logger.debug("Upgrading SMTP connection via STARTTLS...")
                    smtp.starttls(context=ssl.create_default_context())
                    code, resp = smtp.ehlo()
                    logger.debug(f"SMTP post-STARTTLS EHLO response: {code} {resp}")

            # Ensure EHLO is completed and server extensions are populated
            smtp.ehlo_or_helo_if_needed()

            # Authentication
            if cfg["auth_type"] == "oauth2":
                logger.debug(f"Retrieving OAuth2 access token for SMTP user: {cfg['email_address']}...")
                success, token_or_err = self._token_manager.get_access_token(
                    cfg["oauth_client_id"],
                    cfg["oauth_client_secret"],
                    cfg["oauth_refresh_token"]
                )
                if not success:
                    smtp.quit()
                    logger.error(f"SMTP OAuth2 token refresh failed: {token_or_err}")
                    return False, f"SMTP OAuth2 Authentication error: {token_or_err}"

                auth_b64 = build_xoauth2_string(cfg["email_address"], token_or_err, as_base64=True)
                logger.debug(f"Sending SMTP AUTH XOAUTH2 command for {cfg['email_address']}...")
                code, resp = smtp.docmd("AUTH", f"XOAUTH2 {auth_b64}")
                logger.debug(f"SMTP AUTH response: code={code}, resp={resp}")

                if code == 334:
                    # Server sent challenge containing error details in base64
                    try:
                        err_json = base64.b64decode(resp).decode("utf-8", errors="replace")
                        logger.error(f"SMTP XOAUTH2 challenge error details: {err_json}")
                    except Exception:
                        pass
                    # Complete failure handshake with empty response
                    code, resp = smtp.docmd("")
                    logger.debug(f"SMTP AUTH challenge acknowledgement: code={code}, resp={resp}")

                if code != 235:
                    smtp.quit()
                    resp_text = resp.decode('utf-8', errors='replace') if isinstance(resp, bytes) else str(resp)
                    logger.error(f"SMTP XOAUTH2 authentication rejected ({code}): {resp_text}")
                    return False, f"SMTP XOAUTH2 authentication rejected ({code}): {resp_text}"

                logger.info(f"SMTP authenticated successfully via XOAUTH2 for {cfg['email_address']}")
            else:
                if not cfg["password"]:
                    smtp.quit()
                    logger.error("SMTP connection aborted: EMAIL_PASSWORD is not configured.")
                    return False, "Email password is not configured. Please set EMAIL_PASSWORD in settings."
                logger.debug(f"Authenticating SMTP via password for user: {cfg['username']}...")
                smtp.login(cfg["username"], cfg["password"])
                logger.info(f"SMTP authenticated successfully via password for {cfg['username']}")

            return True, smtp

        except Exception as e:
            logger.error(f"SMTP connection failed: {type(e).__name__}: {str(e)}", exc_info=True)
            return False, f"SMTP connection or authentication error: {type(e).__name__}: {str(e)}"

    def _get_agent_download_dir(self) -> str:
        """Determines the standard downloads path for the agent."""
        cfg = self._get_settings()
        agent_name = cfg.get("agent_name", "Agent")
        download_dir = os.path.expanduser(f"~/Downloads/{agent_name}")
        os.makedirs(download_dir, exist_ok=True)
        return download_dir

    def _resolve_save_directory(self, save_directory: str, default_dir: str, cfg: Dict[str, Any]) -> Optional[str]:
        """Confines a caller-supplied attachment save directory to the agent's approved
        download roots. Returns the directory path, or None if it is not allowed."""
        raw = str(save_directory).strip()
        if not raw or "\x00" in raw:
            return None
        if ".." in raw.replace("\\", "/").split("/"):
            return None
        name = _safe_agent_dirname(cfg.get("agent_name", "Agent"))
        roots = [
            os.path.realpath(os.path.expanduser(f"~/Downloads/{name}")),
            os.path.realpath(os.path.expanduser(f"~/Documents/{name}")),
            os.path.realpath(default_dir),
        ]
        expanded = os.path.expanduser(raw)
        if not os.path.isabs(expanded):
            expanded = os.path.join(default_dir, expanded)
        expanded = os.path.abspath(expanded)
        real = os.path.realpath(expanded)
        for root in roots:
            if not _realpath_within(real, root):
                continue
            # No symlinked directory components below the approved root
            probe = expanded
            while _realpath_within(os.path.realpath(probe), root) and os.path.abspath(probe) != os.path.abspath(root):
                if os.path.islink(probe):
                    return None
                parent = os.path.dirname(probe)
                if parent == probe:
                    break
                probe = parent
            if _is_sensitive_relpath(os.path.relpath(real, root)):
                return None
            if os.path.exists(real) and not os.path.isdir(real):
                return None
            return real
        return None

    def _sync_imap_to_archive(self, folder: str = "INBOX") -> Tuple[bool, int, str]:
        """
        Connects to the IMAP server, downloads emails in the specified folder,
        persists them to the local archive database, and (if delete_from_server is enabled)
        deletes/expunges them from the server so that the server mailbox never exceeds quota.
        Google and similar large cloud providers keep copies on their servers.
        """
        cfg = self._get_settings()
        delete_from_server = cfg.get("delete_from_server", True)

        success, imap_or_err = self._get_imap_connection()
        if not success:
            logger.debug(f"IMAP sync skipped: connection not established ({imap_or_err})")
            return False, 0, str(imap_or_err)

        imap = imap_or_err
        try:
            status, _ = imap.select(_quote_imap_string(folder), readonly=not delete_from_server)
            if status != "OK":
                imap.logout()
                return False, 0, f"Error: Mailbox folder '{folder}' could not be selected."

            status, data = imap.uid("search", None, "ALL")
            if status != "OK" or not data or not data[0]:
                imap.logout()
                return True, 0, f"No emails on server in folder '{folder}'."

            uids = data[0].split()
            moved_count = 0
            for uid_bytes in uids:
                uid_str = uid_bytes.decode("ascii", errors="replace")
                # CRITICAL: Use BODY.PEEK[] (never RFC822/BODY[]) so syncing on a
                # read-write selected mailbox does NOT implicitly set \Seen on the server.
                res, msg_data = imap.uid("fetch", uid_bytes, "(BODY.PEEK[] FLAGS)")
                if res != "OK" or not msg_data:
                    continue

                raw_bytes, is_read = _parse_imap_fetch_data(msg_data)

                if raw_bytes:
                    try:
                        self.archive.save_email(
                            folder=folder,
                            raw_bytes=raw_bytes,
                            server_uid=uid_str,
                            is_read=is_read,
                            preserve_existing_read_status=True,
                        )
                        if delete_from_server:
                            del_res, _ = imap.uid("store", uid_bytes, "+FLAGS", "\\Deleted")
                            if del_res == "OK":
                                moved_count += 1
                        else:
                            moved_count += 1
                    except Exception as e:
                        logger.error(f"Error archiving email UID {uid_str}: {e}", exc_info=True)

            if delete_from_server and moved_count > 0:
                imap.expunge()
                logger.info(f"Moved {moved_count} email(s) from IMAP folder '{folder}' to local archive and expunged from server.")
            elif moved_count > 0:
                logger.info(f"Archived {moved_count} email(s) from IMAP folder '{folder}' to local archive (copy kept on server).")

            imap.logout()
            action_desc = "moved" if delete_from_server else "archived"
            return True, moved_count, f"Successfully {action_desc} {moved_count} email(s) to local archive."

        except Exception as e:
            logger.error(f"Error during IMAP sync to local archive: {type(e).__name__}: {str(e)}", exc_info=True)
            try:
                imap.logout()
            except Exception:
                self._safe_close_imap(imap)
            return False, 0, f"Error syncing IMAP to local archive: {type(e).__name__}: {str(e)}"

    def execute(self, command: str, *args, **kwargs) -> str:
        logger.debug(f"Executing EmailTool command '{command}' with args: {kwargs}")
        if kwargs.get("folder") is not None:
            try:
                _quote_imap_string(kwargs.get("folder"))
            except ValueError as e:
                logger.warning(f"Rejected invalid folder name for '{command}': {e}")
                return f"Error: Invalid folder name: {e}."
        if command == "send_email":
            return self._execute_send_email(kwargs)
        elif command == "fetch_emails":
            return self._execute_fetch_emails(kwargs)
        elif command == "read_email":
            return self._execute_read_email(kwargs)
        elif command == "search_emails":
            return self._execute_search_emails(kwargs)
        elif command == "download_attachment":
            return self._execute_download_attachment(kwargs)
        elif command == "mark_as_read":
            return self._execute_mark_as_read(kwargs)
        elif command == "delete_email":
            return self._execute_delete_email(kwargs)
        elif command == "list_folders":
            return self._execute_list_folders(kwargs)
        elif command == "sync_emails":
            return self._execute_sync_emails(kwargs)
        else:
            err = f"Error: Unknown command '{command}' for EmailTool."
            logger.error(err)
            return err

    def _execute_sync_emails(self, params: dict) -> str:
        folder = params.get("folder", "INBOX")
        cfg = self._get_settings()
        if not cfg.get("archive_local", True):
            return "Local archive is currently disabled in settings."
        ok, count, msg = self._sync_imap_to_archive(folder=folder)
        if not ok:
            return f"Error syncing emails from IMAP: {msg}"
        return f"IMAP sync complete: {msg}"

    def _execute_send_email(self, params: dict) -> str:
        to_addr = params.get("to")
        subject = params.get("subject", "(No Subject)")
        body = params.get("body", "")
        html_body = params.get("html_body")
        cc = params.get("cc")
        bcc = params.get("bcc")
        reply_to = params.get("reply_to")
        in_reply_to_id = params.get("in_reply_to_message_id")
        attachments = params.get("attachments", [])

        if not to_addr:
            logger.error("send_email failed: 'to' recipient address is missing.")
            return "Error: 'to' recipient address is required to send an email."

        cfg = self._get_settings()
        from_header = f"{cfg['display_name']} <{cfg['email_address']}>" if cfg['display_name'] else cfg['email_address']

        msg = EmailMessage()
        msg["From"] = from_header
        import email.utils
        if "Date" not in msg:
            msg["Date"] = email.utils.formatdate(localtime=True)
        if "Message-ID" not in msg:
            domain = cfg['email_address'].split('@')[-1]
            msg["Message-ID"] = email.utils.make_msgid(domain=domain)
        
        # Handle multiple recipients
        if isinstance(to_addr, list):
            msg["To"] = ", ".join(to_addr)
            recipients = list(to_addr)
        else:
            msg["To"] = str(to_addr)
            recipients = [addr.strip() for addr in str(to_addr).split(",") if addr.strip()]

        if cc:
            if isinstance(cc, list):
                msg["Cc"] = ", ".join(cc)
                recipients.extend(cc)
            else:
                msg["Cc"] = str(cc)
                recipients.extend([addr.strip() for addr in str(cc).split(",") if addr.strip()])

        if bcc:
            if isinstance(bcc, list):
                recipients.extend(bcc)
            else:
                recipients.extend([addr.strip() for addr in str(bcc).split(",") if addr.strip()])

        msg["Subject"] = subject
        if reply_to:
            msg["Reply-To"] = reply_to
        if in_reply_to_id:
            msg["In-Reply-To"] = in_reply_to_id
            msg["References"] = in_reply_to_id

        # Set content
        msg.set_content(body)
        if html_body:
            msg.add_alternative(html_body, subtype="html")

        # Process attachments
        if attachments:
            if isinstance(attachments, str):
                attachments = [attachments]

            total_attachments_size = 0
            resolved_attachments = []

            # Pre-validate existence and size limits
            for raw_path in attachments:
                resolved_path = _resolve_attachment_path(
                    raw_path,
                    cfg.get("agent_name", "Agent"),
                    agent_id=getattr(self.orchestrator, "agent_id", None) if self.orchestrator else None,
                )
                if not resolved_path:
                    logger.error(f"send_email failed: attachment file not found for '{raw_path}'")
                    return f"Error: Attachment file '{raw_path}' not found or not allowed. Attachments must be regular files inside your agent directories (~/Documents/{cfg.get('agent_name', 'Agent')}/, ~/Pictures/{cfg.get('agent_name', 'Agent')}/ or ~/Downloads/{cfg.get('agent_name', 'Agent')}/)."

                file_size = os.path.getsize(resolved_path)
                if file_size > MAX_ATTACHMENT_SIZE_BYTES:
                    err = f"Error: Attachment '{os.path.basename(resolved_path)}' ({file_size / (1024*1024):.2f} MB) exceeds the maximum allowed limit of 25 MB."
                    logger.error(f"send_email failed: {err}")
                    return err

                total_attachments_size += file_size
                if total_attachments_size > MAX_ATTACHMENT_SIZE_BYTES:
                    err = f"Error: Total attachments size ({total_attachments_size / (1024*1024):.2f} MB) exceeds the maximum allowed limit of 25 MB."
                    logger.error(f"send_email failed: {err}")
                    return err

                resolved_attachments.append((resolved_path, file_size))

            # Attach files to message
            for file_path, file_size in resolved_attachments:
                ctype, encoding = mimetypes.guess_type(file_path)
                if ctype is None or encoding is not None:
                    ctype = "application/octet-stream"
                maintype, subtype = ctype.split("/", 1)

                try:
                    with open(file_path, "rb") as f:
                        file_data = f.read()
                    filename = os.path.basename(file_path)
                    msg.add_attachment(file_data, maintype=maintype, subtype=subtype, filename=filename)
                    logger.debug(f"Attached file '{filename}' ({file_size} bytes, {ctype})")
                except Exception as e:
                    logger.error(f"Error attaching file '{file_path}': {e}", exc_info=True)
                    return f"Error attaching file '{file_path}': {str(e)}"

        logger.info(f"Sending email from '{from_header}' to '{msg['To']}', Subject: '{subject}', Attachments: {len(attachments)}")

        # Connect and send
        success, smtp_or_err = self._get_smtp_connection()
        if not success:
            logger.error(f"send_email SMTP connection failed: {smtp_or_err}")
            return f"Failed to connect to SMTP server: {smtp_or_err}"

        smtp = smtp_or_err
        try:
            smtp.send_message(msg, from_addr=cfg["email_address"], to_addrs=recipients)
            smtp.quit()
            att_info = f" with {len(attachments)} attachment(s)" if attachments else ""
            success_msg = f"Email successfully sent to '{msg['To']}' with subject '{subject}'{att_info}."
            logger.info(success_msg)

            if cfg.get("archive_local", True):
                try:
                    self.archive.save_email(folder="Sent", raw_bytes=msg.as_bytes(), is_read=True)
                except Exception as ex:
                    logger.warning(f"Could not archive sent email locally: {ex}")

            return success_msg
        except Exception as e:
            logger.error(f"Error sending email via SMTP: {type(e).__name__}: {str(e)}", exc_info=True)
            try:
                smtp.quit()
            except Exception:
                pass
            return f"Error sending email: {type(e).__name__}: {str(e)}"

    def _execute_fetch_emails(self, params: dict) -> str:
        folder = params.get("folder", "INBOX")
        limit = min(int(params.get("limit", 10)), 50)
        unread_only = _parse_bool_param(params.get("unread_only"), default=False)
        cfg = self._get_settings()

        logger.debug(f"Fetching emails from folder '{folder}' (limit={limit}, unread_only={unread_only}, archive_local={cfg.get('archive_local', True)})")

        if cfg.get("archive_local", True):
            # Sync newly arrived emails from IMAP to local archive and purge from server
            sync_ok, count, sync_msg = self._sync_imap_to_archive(folder=folder)
            archived = self.archive.get_emails(folder=folder, limit=limit, unread_only=unread_only)

            if archived:
                results = []
                for em in archived:
                    eid = em["id"]
                    is_read = bool(em.get("is_read"))
                    sndr = em.get("from_sender") or "Unknown Sender"
                    subj = em.get("subject") or "(No Subject)"
                    dt = em.get("date_str") or "Unknown Date"
                    results.append(
                        f"- [ID: {eid}] {'[READ]' if is_read else '[UNREAD]'} "
                        f"From: {sndr} | Subject: '{subj}' | Date: {dt}"
                    )
                logger.info(f"Fetched {len(results)} email(s) from '{folder}' (local archive)")
                header_text = f"Found {len(results)} {'unread ' if unread_only else ''}email(s) in '{folder}':"
                res_body = header_text + "\n" + "\n".join(results)
                if not sync_ok:
                    res_body = f"[Notice: IMAP server sync failed ({sync_msg}). Showing cached emails from local archive.]\n" + res_body
                return res_body

            # No emails in local archive for criteria
            if not sync_ok:
                logger.error(f"fetch_emails failed: {sync_msg}")
                return f"Failed to connect to IMAP server: {sync_msg}"

            logger.info(f"No {'unread ' if unread_only else ''}emails found in '{folder}'.")
            return f"No {'unread ' if unread_only else ''}emails found in '{folder}'."

        # Fallback to direct IMAP if archive_local is disabled
        success, imap_or_err = self._get_imap_connection()
        if not success:
            logger.error(f"fetch_emails IMAP connection failed: {imap_or_err}")
            return f"Failed to connect to IMAP server: {imap_or_err}"

        imap = imap_or_err
        try:
            status, _ = imap.select(_quote_imap_string(folder), readonly=True)
            if status != "OK":
                imap.logout()
                logger.error(f"fetch_emails failed: Folder '{folder}' could not be selected.")
                return f"Error: Mailbox folder '{folder}' could not be selected."

            search_criteria = "UNSEEN" if unread_only else "ALL"
            status, data = imap.uid("search", None, search_criteria)
            if status != "OK" or not data or not data[0]:
                imap.logout()
                logger.info(f"No {'unread ' if unread_only else ''}emails found in '{folder}'.")
                return f"No {'unread ' if unread_only else ''}emails found in '{folder}'."

            uids = data[0].split()
            selected_uids = uids[-limit:]
            selected_uids.reverse()

            results = []
            for uid_bytes in selected_uids:
                uid_str = uid_bytes.decode("ascii")
                res, msg_data = imap.uid("fetch", uid_bytes, "(BODY.PEEK[HEADER.FIELDS (SUBJECT FROM TO DATE MESSAGE-ID)] FLAGS)")
                if res != "OK" or not msg_data:
                    continue

                headers_raw, is_read = _parse_imap_fetch_data(msg_data)
                headers_raw = headers_raw or b""

                parsed_msg = email.message_from_bytes(headers_raw, policy=policy.default)
                subject = _decode_mime_header(parsed_msg.get("Subject", "(No Subject)"))
                from_sender = _decode_mime_header(parsed_msg.get("From", "Unknown Sender"))
                date_str = parsed_msg.get("Date", "Unknown Date")

                results.append(
                    f"- [ID: {uid_str}] {'[READ]' if is_read else '[UNREAD]'} "
                    f"From: {from_sender} | Subject: '{subject}' | Date: {date_str}"
                )

            imap.logout()
            logger.info(f"Fetched {len(results)} email(s) from '{folder}'")
            header_text = f"Found {len(results)} {'unread ' if unread_only else ''}email(s) in '{folder}':"
            return header_text + "\n" + "\n".join(results)

        except Exception as e:
            logger.error(f"Error fetching emails: {type(e).__name__}: {str(e)}", exc_info=True)
            try:
                imap.logout()
            except Exception:
                self._safe_close_imap(imap)
            return f"Error fetching emails: {type(e).__name__}: {str(e)}"

    def _execute_read_email(self, params: dict) -> str:
        email_id = str(params.get("email_id", "")).strip()
        folder = params.get("folder", "INBOX")
        cfg = self._get_settings()

        if not email_id:
            logger.error("read_email failed: 'email_id' is missing.")
            return "Error: 'email_id' is required to read an email."

        logger.debug(f"Reading email UID '{email_id}' from folder '{folder}' (read-only, archive_local={cfg.get('archive_local', True)})")

        if cfg.get("archive_local", True):
            em = self.archive.get_email(email_id, folder=folder)
            sync_ok = True
            sync_msg = ""
            if not em:
                # Sync in case it's on server but not yet retrieved
                sync_ok, _, sync_msg = self._sync_imap_to_archive(folder=folder)
                em = self.archive.get_email(email_id, folder=folder)

            if em:
                # Intentionally NEVER auto-mark as read on open; the agent must call
                # Email_mark_as_read explicitly once it has read and handled the email.
                is_read = bool(em.get("is_read"))
                status_line = (
                    "READ"
                    if is_read
                    else "UNREAD (remains unread until you explicitly call Email_mark_as_read)"
                )

                subject = em.get("subject") or "(No Subject)"
                from_sender = em.get("from_sender") or "Unknown"
                to_recipient = em.get("to_recipient") or "Unknown"
                date_str = em.get("date_str") or "Unknown"
                message_id = em.get("message_id") or ""
                body_text = em.get("body_plain") or "(Email body is empty or in unsupported format)"

                try:
                    att_names = json.loads(em.get("attachment_names") or "[]")
                except Exception:
                    att_names = []
                att_section = "\nAttachments:\n" + "\n".join(f"- {a}" for a in att_names) if att_names else "\nAttachments: None"

                logger.info(f"Successfully read email ID '{email_id}': '{subject}' from '{from_sender}' (local archive, is_read={is_read})")
                return (
                    f"=== Email Details (ID: {email_id}) ===\n"
                    f"Status: {status_line}\n"
                    f"Subject: {subject}\n"
                    f"From: {from_sender}\n"
                    f"To: {to_recipient}\n"
                    f"Date: {date_str}\n"
                    f"Message-ID: {message_id}\n"
                    f"{att_section}\n\n"
                    f"--- Body ---\n"
                    f"{body_text}"
                )

            if not sync_ok:
                logger.error(f"read_email failed: ID '{email_id}' not found locally and IMAP sync failed: {sync_msg}")
                return f"Error: Email with UID '{email_id}' was not found in local archive, and IMAP server sync failed ({sync_msg})."

            logger.error(f"read_email failed: ID '{email_id}' not found in local archive or on server in folder '{folder}'.")
            return f"Error: Email with UID '{email_id}' not found in folder '{folder}'."

        # Fallback to direct IMAP (strictly read-only; never mutates \Seen)
        success, imap_or_err = self._get_imap_connection()
        if not success:
            logger.error(f"read_email IMAP connection failed: {imap_or_err}")
            return f"Failed to connect to IMAP server: {imap_or_err}"

        imap = imap_or_err
        try:
            status, _ = imap.select(_quote_imap_string(folder), readonly=True)
            if status != "OK":
                imap.logout()
                logger.error(f"read_email failed: Folder '{folder}' could not be selected.")
                return f"Error: Mailbox folder '{folder}' could not be selected."

            status, data = imap.uid("fetch", email_id.encode("ascii"), "(BODY.PEEK[] FLAGS)")
            raw_bytes, is_read = _parse_imap_fetch_data(data) if status == "OK" else (None, False)
            if status != "OK" or raw_bytes is None:
                imap.logout()
                logger.error(f"read_email failed: UID '{email_id}' not found in folder '{folder}'.")
                return f"Error: Email with UID '{email_id}' not found in folder '{folder}'."

            msg = email.message_from_bytes(raw_bytes, policy=policy.default)

            subject = _decode_mime_header(msg.get("Subject", "(No Subject)"))
            from_sender = _decode_mime_header(msg.get("From", "Unknown"))
            to_recipient = _decode_mime_header(msg.get("To", "Unknown"))
            date_str = msg.get("Date", "Unknown")
            message_id = msg.get("Message-ID", "")

            plain_body = ""
            html_body = ""
            attachments = []

            if msg.is_multipart():
                for part in msg.walk():
                    content_type = part.get_content_type()
                    content_disposition = str(part.get("Content-Disposition", ""))
                    filename = part.get_filename()

                    if filename or "attachment" in content_disposition:
                        fn = _decode_mime_header(filename or "unnamed_attachment")
                        payload_len = len(part.get_payload(decode=True) or b"")
                        attachments.append(f"{fn} ({content_type}, {payload_len} bytes)")
                    elif content_type == "text/plain" and not plain_body:
                        payload = part.get_payload(decode=True)
                        charset = part.get_content_charset() or "utf-8"
                        plain_body = payload.decode(charset, errors="replace") if payload else ""
                    elif content_type == "text/html" and not html_body:
                        payload = part.get_payload(decode=True)
                        charset = part.get_content_charset() or "utf-8"
                        html_body = payload.decode(charset, errors="replace") if payload else ""
            else:
                content_type = msg.get_content_type()
                payload = msg.get_payload(decode=True)
                charset = msg.get_content_charset() or "utf-8"
                if content_type == "text/plain":
                    plain_body = payload.decode(charset, errors="replace") if payload else ""
                elif content_type == "text/html":
                    html_body = payload.decode(charset, errors="replace") if payload else ""

            body_text = plain_body if plain_body.strip() else _html_to_plain_text(html_body)
            if not body_text.strip():
                body_text = "(Email body is empty or in unsupported format)"

            imap.logout()
            logger.info(f"Successfully read email UID '{email_id}': '{subject}' from '{from_sender}' with {len(attachments)} attachment(s) (is_read={is_read})")

            att_section = "\nAttachments:\n" + "\n".join(f"- {a}" for a in attachments) if attachments else "\nAttachments: None"
            status_line = (
                "READ"
                if is_read
                else "UNREAD (remains unread until you explicitly call Email_mark_as_read)"
            )

            return (
                f"=== Email Details (ID: {email_id}) ===\n"
                f"Status: {status_line}\n"
                f"Subject: {subject}\n"
                f"From: {from_sender}\n"
                f"To: {to_recipient}\n"
                f"Date: {date_str}\n"
                f"Message-ID: {message_id}\n"
                f"{att_section}\n\n"
                f"--- Body ---\n"
                f"{body_text}"
            )

        except Exception as e:
            logger.error(f"Error reading email '{email_id}': {type(e).__name__}: {str(e)}", exc_info=True)
            try:
                imap.logout()
            except Exception:
                self._safe_close_imap(imap)
            return f"Error reading email '{email_id}': {type(e).__name__}: {str(e)}"

    def _execute_search_emails(self, params: dict) -> str:
        folder = params.get("folder", "INBOX")
        query = params.get("query")
        sender = params.get("sender")
        recipient = params.get("recipient")
        subject = params.get("subject")
        since_date = params.get("since_date")
        limit = min(int(params.get("limit", 10)), 50)
        cfg = self._get_settings()

        use_archive = cfg.get("archive_local", True)
        criteria_parts = []
        try:
            if query:
                criteria_parts.append(f'TEXT {_quote_imap_string(query)}')
            if sender:
                criteria_parts.append(f'FROM {_quote_imap_string(sender)}')
            if recipient:
                criteria_parts.append(f'TO {_quote_imap_string(recipient)}')
            if subject:
                criteria_parts.append(f'SUBJECT {_quote_imap_string(subject)}')
            if since_date:
                if use_archive:
                    criteria_parts.append(f'SINCE {_quote_imap_string(since_date)}')
                else:
                    criteria_parts.append(f'SINCE {_quote_imap_string(_validate_imap_search_date(since_date))}')
        except ValueError as e:
            logger.warning(f"search_emails rejected invalid search parameter: {e}")
            return f"Error: Invalid search parameter: {e}."

        search_criteria = " ".join(criteria_parts) if criteria_parts else "ALL"
        logger.debug(f"Searching emails in '{folder}' with criteria: {search_criteria} (archive_local={cfg.get('archive_local', True)})")

        if cfg.get("archive_local", True):
            # Sync any new incoming emails first
            sync_ok, _, sync_msg = self._sync_imap_to_archive(folder=folder)

            matches = self.archive.search_emails(
                folder=folder,
                query=query,
                sender=sender,
                recipient=recipient,
                subject=subject,
                since_date=since_date,
                limit=limit
            )

            if not matches:
                if not sync_ok:
                    logger.warning(f"search_emails IMAP sync failed: {sync_msg}")
                    return f"[Notice: IMAP server sync failed ({sync_msg}).]\nNo emails matched criteria '{search_criteria}' in '{folder}' (local archive)."
                logger.info(f"No emails matched criteria '{search_criteria}' in '{folder}' (local archive).")
                return f"No emails matched criteria '{search_criteria}' in '{folder}'."

            results = []
            for em in matches:
                eid = em["id"]
                sndr = em.get("from_sender") or "Unknown"
                subj = em.get("subject") or "(No Subject)"
                dt = em.get("date_str") or "Unknown"
                results.append(f"- [ID: {eid}] From: {sndr} | Subject: '{subj}' | Date: {dt}")

            logger.info(f"Search matched {len(results)} email(s) in '{folder}' (local archive)")
            prefix = f"[Notice: IMAP server sync failed ({sync_msg}). Showing results from local archive.]\n" if not sync_ok else ""
            return prefix + f"Found {len(results)} match(es) for criteria '{search_criteria}':\n" + "\n".join(results)

        # Fallback to direct IMAP search
        success, imap_or_err = self._get_imap_connection()
        if not success:
            logger.error(f"search_emails IMAP connection failed: {imap_or_err}")
            return f"Failed to connect to IMAP server: {imap_or_err}"

        imap = imap_or_err
        try:
            status, _ = imap.select(_quote_imap_string(folder), readonly=True)
            if status != "OK":
                imap.logout()
                logger.error(f"search_emails failed: Folder '{folder}' could not be selected.")
                return f"Error: Mailbox folder '{folder}' could not be selected."

            status, data = imap.uid("search", None, search_criteria)
            if status != "OK" or not data or not data[0]:
                imap.logout()
                logger.info(f"No emails matched criteria '{search_criteria}' in '{folder}'.")
                return f"No emails matched criteria '{search_criteria}' in '{folder}'."

            uids = data[0].split()
            selected_uids = uids[-limit:]
            selected_uids.reverse()

            results = []
            for uid_bytes in selected_uids:
                uid_str = uid_bytes.decode("ascii")
                res, msg_data = imap.uid("fetch", uid_bytes, "(BODY.PEEK[HEADER.FIELDS (SUBJECT FROM DATE)])")
                if res != "OK" or not msg_data:
                    continue

                headers_raw = b""
                for part in msg_data:
                    if isinstance(part, tuple):
                        headers_raw = part[1]

                parsed_msg = email.message_from_bytes(headers_raw, policy=policy.default)
                subj = _decode_mime_header(parsed_msg.get("Subject", "(No Subject)"))
                sndr = _decode_mime_header(parsed_msg.get("From", "Unknown"))
                date_str = parsed_msg.get("Date", "Unknown")

                results.append(f"- [ID: {uid_str}] From: {sndr} | Subject: '{subj}' | Date: {date_str}")

            imap.logout()
            logger.info(f"Search matched {len(results)} email(s) in '{folder}'")
            return f"Found {len(results)} match(es) for criteria '{search_criteria}':\n" + "\n".join(results)

        except Exception as e:
            logger.error(f"Error searching emails: {type(e).__name__}: {str(e)}", exc_info=True)
            try:
                imap.logout()
            except Exception:
                self._safe_close_imap(imap)
            return f"Error searching emails: {type(e).__name__}: {str(e)}"

    def _execute_download_attachment(self, params: dict) -> str:
        email_id = str(params.get("email_id", "")).strip()
        attachment_filename = str(params.get("attachment_filename", "")).strip()
        save_directory = params.get("save_directory")
        folder = params.get("folder", "INBOX")
        cfg = self._get_settings()

        if not email_id:
            logger.error("download_attachment failed: 'email_id' is missing.")
            return "Error: 'email_id' is required to download attachments."

        default_dir = self._get_agent_download_dir()
        if save_directory:
            target_dir = self._resolve_save_directory(str(save_directory), default_dir, cfg)
            if target_dir is None:
                logger.warning(f"download_attachment rejected save_directory '{save_directory}'")
                agent_dirname = _safe_agent_dirname(cfg.get("agent_name", "Agent"))
                return (
                    f"Error: save_directory '{save_directory}' is not allowed. Attachments may only be saved inside "
                    f"~/Downloads/{agent_dirname}/ or ~/Documents/{agent_dirname}/ (symlinks are not permitted)."
                )
        else:
            target_dir = default_dir
        os.makedirs(target_dir, exist_ok=True)
        logger.debug(f"Downloading attachment(s) '{attachment_filename or 'ALL'}' from email UID '{email_id}' in '{folder}' to '{target_dir}' (archive_local={cfg.get('archive_local', True)})")

        if cfg.get("archive_local", True):
            em = self.archive.get_email(email_id, folder=folder)
            sync_ok = True
            sync_msg = ""
            if not em:
                sync_ok, _, sync_msg = self._sync_imap_to_archive(folder=folder)
                em = self.archive.get_email(email_id, folder=folder)

            if not em:
                if not sync_ok:
                    logger.error(f"download_attachment failed: Email ID '{email_id}' not found locally and IMAP sync failed: {sync_msg}")
                    return f"Error: Email with UID '{email_id}' was not found in local archive, and IMAP server sync failed ({sync_msg})."
                logger.error(f"download_attachment failed: Email ID '{email_id}' not found.")
                return f"Error: Email with UID '{email_id}' not found in folder '{folder}'."

            raw_bytes = em.get("raw_msg")
            if not raw_bytes:
                return f"Error: Email with ID '{email_id}' does not have raw content stored."

            msg = email.message_from_bytes(raw_bytes, policy=policy.default)
            found_attachments = []
            part_idx = 1
            for part in msg.walk():
                if part.get_content_maintype() == 'multipart':
                    continue

                fn = part.get_filename()
                content_disposition = str(part.get("Content-Disposition", ""))
                content_type = part.get_content_type()

                if fn or "attachment" in content_disposition or (content_disposition and content_type != "text/plain" and content_type != "text/html"):
                    payload = part.get_payload(decode=True)
                    if payload is not None:
                        if fn:
                            decoded_fn = _decode_mime_header(fn)
                        else:
                            ext = mimetypes.guess_extension(content_type) or ".bin"
                            decoded_fn = f"attachment_{part_idx}{ext}"
                        found_attachments.append((decoded_fn, payload, content_type))
                        part_idx += 1

            if not found_attachments:
                logger.info(f"No attachments found in email '{email_id}'.")
                return f"No attachments found in email '{email_id}'."

            save_all = not attachment_filename or attachment_filename.lower() in ["all", "*"]
            to_save = []

            if save_all:
                to_save = found_attachments
            else:
                for fn, payload, ctype in found_attachments:
                    if fn.lower() == attachment_filename.lower() or attachment_filename.lower() in fn.lower():
                        to_save.append((fn, payload, ctype))

            if not to_save:
                avail = ", ".join(f"'{a[0]}'" for a in found_attachments)
                logger.error(f"download_attachment failed: Attachment '{attachment_filename}' not found in email '{email_id}'. Available: {avail}")
                return f"Error: Attachment '{attachment_filename}' not found in email '{email_id}'. Available attachments: {avail}"

            saved_results = []
            for idx, (fn, payload, ctype) in enumerate(to_save, start=1):
                clean_filename = _sanitize_attachment_filename(fn, f"attachment_{idx}.bin")
                save_path = _write_attachment_no_overwrite(target_dir, clean_filename, payload)
                size_kb = len(payload) / 1024
                logger.info(f"Saved attachment '{fn}' ({len(payload)} bytes) to '{save_path}'")
                saved_results.append(f"- {fn} ({size_kb:.1f} KB, {ctype}) -> {save_path}")

            if len(saved_results) == 1:
                return f"Attachment successfully downloaded and saved:\n{saved_results[0]}"
            else:
                return f"Successfully downloaded {len(saved_results)} attachment(s) to '{target_dir}':\n" + "\n".join(saved_results)

        # Fallback to direct IMAP download
        try:
            email_id = _validate_imap_uid(email_id)
        except ValueError as e:
            return f"Error: {e}."
        success, imap_or_err = self._get_imap_connection()
        if not success:
            logger.error(f"download_attachment IMAP connection failed: {imap_or_err}")
            return f"Failed to connect to IMAP server: {imap_or_err}"

        imap = imap_or_err
        try:
            status, _ = imap.select(_quote_imap_string(folder), readonly=True)
            if status != "OK":
                imap.logout()
                logger.error(f"download_attachment failed: Folder '{folder}' could not be selected.")
                return f"Error: Mailbox folder '{folder}' could not be selected."

            status, data = imap.uid("fetch", email_id.encode("ascii"), "(BODY.PEEK[])")
            raw_bytes, _ = _parse_imap_fetch_data(data) if status == "OK" else (None, False)
            if status != "OK" or raw_bytes is None:
                imap.logout()
                logger.error(f"download_attachment failed: Email UID '{email_id}' not found.")
                return f"Error: Email with UID '{email_id}' not found."

            msg = email.message_from_bytes(raw_bytes, policy=policy.default)
            imap.logout()

            found_attachments = []
            part_idx = 1
            for part in msg.walk():
                if part.get_content_maintype() == 'multipart':
                    continue

                fn = part.get_filename()
                content_disposition = str(part.get("Content-Disposition", ""))
                content_type = part.get_content_type()

                if fn or "attachment" in content_disposition or (content_disposition and content_type != "text/plain" and content_type != "text/html"):
                    payload = part.get_payload(decode=True)
                    if payload is not None:
                        if fn:
                            decoded_fn = _decode_mime_header(fn)
                        else:
                            ext = mimetypes.guess_extension(content_type) or ".bin"
                            decoded_fn = f"attachment_{part_idx}{ext}"
                        found_attachments.append((decoded_fn, payload, content_type))
                        part_idx += 1

            if not found_attachments:
                logger.info(f"No attachments found in email '{email_id}'.")
                return f"No attachments found in email '{email_id}'."

            # Determine which attachments to save
            save_all = not attachment_filename or attachment_filename.lower() in ["all", "*"]
            to_save = []

            if save_all:
                to_save = found_attachments
            else:
                for fn, payload, ctype in found_attachments:
                    if fn.lower() == attachment_filename.lower() or attachment_filename.lower() in fn.lower():
                        to_save.append((fn, payload, ctype))

            if not to_save:
                avail = ", ".join(f"'{a[0]}'" for a in found_attachments)
                logger.error(f"download_attachment failed: Attachment '{attachment_filename}' not found in email '{email_id}'. Available: {avail}")
                return f"Error: Attachment '{attachment_filename}' not found in email '{email_id}'. Available attachments: {avail}"

            saved_results = []
            for idx, (fn, payload, ctype) in enumerate(to_save, start=1):
                clean_filename = _sanitize_attachment_filename(fn, f"attachment_{idx}.bin")
                save_path = _write_attachment_no_overwrite(target_dir, clean_filename, payload)
                size_kb = len(payload) / 1024
                logger.info(f"Saved attachment '{fn}' ({len(payload)} bytes) to '{save_path}'")
                saved_results.append(f"- {fn} ({size_kb:.1f} KB, {ctype}) -> {save_path}")

            if len(saved_results) == 1:
                return f"Attachment successfully downloaded and saved:\n{saved_results[0]}"
            else:
                return f"Successfully downloaded {len(saved_results)} attachment(s) to '{target_dir}':\n" + "\n".join(saved_results)

        except Exception as e:
            logger.error(f"Error downloading attachment: {type(e).__name__}: {str(e)}", exc_info=True)
            try:
                imap.logout()
            except Exception:
                self._safe_close_imap(imap)
            return f"Error downloading attachment: {type(e).__name__}: {str(e)}"

    def _sync_imap_seen_flag_best_effort(self, server_uid: str, read: bool, folder: str = "INBOX") -> None:
        """
        Best-effort sync of \\Seen flag back to the IMAP server when server copies
        are retained (delete_from_server=False, e.g. Gmail/Outlook). Never fails
        local mark_as_read if the server is offline or the UID is no longer present.
        """
        if not server_uid:
            return
        imap = None
        try:
            success, imap_or_err = self._get_imap_connection()
            if not success:
                logger.debug(f"Skipping IMAP \\Seen sync for UID '{server_uid}': {imap_or_err}")
                return
            imap = imap_or_err
            status, _ = imap.select(_quote_imap_string(folder), readonly=False)
            if status == "OK":
                flag_cmd = "+FLAGS" if read else "-FLAGS"
                imap.uid("store", str(server_uid).encode("ascii"), flag_cmd, "\\Seen")
            imap.logout()
        except Exception as e:
            logger.debug(f"Best-effort IMAP \\Seen sync failed for UID '{server_uid}': {e}")
            self._safe_close_imap(imap)

    def _execute_mark_as_read(self, params: dict) -> str:
        email_id = str(params.get("email_id", "")).strip()
        read = _parse_bool_param(params.get("read"), default=True)
        explicit_folder = "folder" in params and bool(str(params.get("folder") or "").strip())
        folder = str(params.get("folder") or "INBOX").strip() or "INBOX"
        cfg = self._get_settings()

        if not email_id:
            return "Error: 'email_id' is required."

        logger.debug(f"Marking email UID '{email_id}' as {'read' if read else 'unread'} in '{folder}' (archive_local={cfg.get('archive_local', True)})")

        if cfg.get("archive_local", True):
            em = self.archive.get_email(email_id, folder=folder)
            if not em and not explicit_folder:
                em = self.archive.get_email(email_id, folder=None)
            if not em:
                logger.warning(f"mark_as_read failed: Email '{email_id}' not found in local archive (folder='{folder}').")
                return f"Error: Email '{email_id}' not found in folder '{folder}'."

            target_folder = em.get("folder") or folder
            updated = self.archive.mark_as_read(str(em["id"]), is_read=read, folder=target_folder)
            if not updated:
                logger.error(f"mark_as_read failed: Could not update local archive row for email '{email_id}'.")
                return f"Failed to update read status for email '{email_id}'."

            # When server copies are kept (e.g. Gmail/Outlook), mirror explicit read status to IMAP
            if not cfg.get("delete_from_server", True) and em.get("server_uid"):
                self._sync_imap_seen_flag_best_effort(
                    server_uid=str(em["server_uid"]),
                    read=read,
                    folder=target_folder,
                )

            logger.info(f"Updated read flag for email '{email_id}' to {read} in local archive")
            return f"Email '{email_id}' marked as {'read' if read else 'unread'}."

        # Fallback to direct IMAP (email_id is the server UID)
        try:
            email_id = _validate_imap_uid(email_id)
        except ValueError as e:
            return f"Error: {e}."
        success, imap_or_err = self._get_imap_connection()
        if not success:
            logger.error(f"mark_as_read IMAP connection failed: {imap_or_err}")
            return f"Failed to connect to IMAP server: {imap_or_err}"

        imap = imap_or_err
        try:
            sel_status, _ = imap.select(_quote_imap_string(folder), readonly=False)
            if sel_status != "OK":
                imap.logout()
                logger.error(f"mark_as_read failed: Folder '{folder}' could not be selected.")
                return f"Error: Mailbox folder '{folder}' could not be selected."
            flag_cmd = "+FLAGS" if read else "-FLAGS"
            status, _ = imap.uid("store", email_id.encode("ascii"), flag_cmd, "\\Seen")
            imap.logout()
            if status == "OK":
                logger.info(f"Updated read flag for email UID '{email_id}' to {read}")
                return f"Email '{email_id}' marked as {'read' if read else 'unread'}."
            logger.error(f"Failed to update flags for email UID '{email_id}'")
            return f"Failed to update flags for email '{email_id}'."
        except Exception as e:
            logger.error(f"Error updating email flags: {type(e).__name__}: {str(e)}", exc_info=True)
            try:
                imap.logout()
            except Exception:
                self._safe_close_imap(imap)
            return f"Error: {type(e).__name__}: {str(e)}"

    def _execute_delete_email(self, params: dict) -> str:
        email_id = str(params.get("email_id", "")).strip()
        folder = params.get("folder", "INBOX")
        expunge = bool(params.get("expunge", True))
        cfg = self._get_settings()

        if not email_id:
            return "Error: 'email_id' is required."

        logger.debug(f"Deleting email UID '{email_id}' in '{folder}' (expunge={expunge}, archive_local={cfg.get('archive_local', True)})")

        if cfg.get("archive_local", True):
            # CRITICAL: the ID shown to the agent is the local archive row id, NOT the
            # IMAP UID. Resolve the stored server_uid/folder BEFORE deleting the row and
            # never hand the local id to the IMAP server.
            em = self.archive.get_email(email_id, folder=folder)
            if not em:
                logger.warning(f"delete_email: Email '{email_id}' not found in local archive (folder='{folder}').")
                return f"Error: Email '{email_id}' not found in folder '{folder}'."

            server_uid = str(em.get("server_uid") or "").strip()
            target_folder = str(em.get("folder") or folder)
            self.archive.delete_email(str(em["id"]), folder=target_folder)

            server_deleted = False
            if _IMAP_UID_RE.match(server_uid):
                imap = None
                try:
                    success, imap_or_err = self._get_imap_connection()
                    if success:
                        imap = imap_or_err
                        sel_status, _ = imap.select(_quote_imap_string(target_folder), readonly=False)
                        if sel_status == "OK":
                            store_status, _ = imap.uid("store", server_uid.encode("ascii"), "+FLAGS", "\\Deleted")
                            if store_status == "OK":
                                server_deleted = True
                                if expunge:
                                    imap.expunge()
                        imap.logout()
                except Exception as e:
                    logger.warning(f"delete_email: server-side deletion of UID '{server_uid}' failed: {e}")
                    self._safe_close_imap(imap)

            logger.info(f"Deleted email '{email_id}' from '{folder}' (server_uid='{server_uid or 'n/a'}', server_deleted={server_deleted})")
            msg = f"Email '{email_id}' deleted successfully from folder '{folder}'."
            if not server_uid:
                msg += " Only the local archive copy was deleted (no server UID on record)."
            elif not server_deleted:
                msg += " The local archive copy was deleted; the server copy could not be removed."
            return msg

        # Fallback to direct IMAP (email_id is the server UID)
        try:
            email_id = _validate_imap_uid(email_id)
        except ValueError as e:
            return f"Error: {e}."
        success, imap_or_err = self._get_imap_connection()
        if not success:
            logger.error(f"delete_email IMAP connection failed: {imap_or_err}")
            return f"Failed to connect to IMAP server: {imap_or_err}"

        imap = imap_or_err
        try:
            imap.select(_quote_imap_string(folder), readonly=False)
            status, _ = imap.uid("store", email_id.encode("ascii"), "+FLAGS", "\\Deleted")
            if expunge and status == "OK":
                imap.expunge()
            imap.logout()
            logger.info(f"Deleted email UID '{email_id}' from '{folder}'")
            return f"Email '{email_id}' deleted successfully from folder '{folder}'."
        except Exception as e:
            logger.error(f"Error deleting email: {type(e).__name__}: {str(e)}", exc_info=True)
            try:
                imap.logout()
            except Exception:
                self._safe_close_imap(imap)
            return f"Error: {type(e).__name__}: {str(e)}"

    def _execute_list_folders(self, params: dict) -> str:
        logger.debug("Listing mailbox folders...")
        cfg = self._get_settings()
        local_folders = set(self.archive.list_folders()) if cfg.get("archive_local", True) else set()

        server_folders = []
        success, imap_or_err = self._get_imap_connection()
        if success:
            imap = imap_or_err
            try:
                status, folders = imap.list()
                imap.logout()
                if status == "OK" and folders:
                    for f in folders:
                        if isinstance(f, bytes):
                            server_folders.append(f.decode("utf-8", errors="replace"))
            except Exception as e:
                logger.warning(f"Error querying IMAP folders: {e}")
                try:
                    imap.logout()
                except Exception:
                    self._safe_close_imap(imap)
        elif not cfg.get("archive_local", True):
            logger.error(f"list_folders IMAP connection failed: {imap_or_err}")
            return f"Failed to connect to IMAP server: {imap_or_err}"

        folder_lines = []
        if server_folders:
            for f_str in server_folders:
                folder_lines.append(f"- {f_str}")
        else:
            for lf in sorted(local_folders):
                folder_lines.append(f"- {lf}")

        if not folder_lines:
            folder_lines = ["- INBOX"]

        logger.info(f"Discovered {len(folder_lines)} mailbox folder(s)")
        return "Mailbox Folders:\n" + "\n".join(folder_lines)

    def get_tool_declarations(self) -> List[Dict[str, Any]]:
        return [
            {
                "name": "Email_send_email",
                "description": "Send email.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "to": {
                            "type": "STRING",
                            "description": "Recipient(s)."
                        },
                        "subject": {
                            "type": "STRING",
                            "description": "Subject."
                        },
                        "body": {
                            "type": "STRING",
                            "description": "Plain text."
                        },
                        "html_body": {
                            "type": "STRING",
                            "description": "HTML body."
                        },
                        "cc": {
                            "type": "STRING",
                            "description": "CC."
                        },
                        "bcc": {
                            "type": "STRING",
                            "description": "BCC."
                        },
                        "reply_to": {
                            "type": "STRING",
                            "description": "Reply-To."
                        },
                        "in_reply_to_message_id": {
                            "type": "STRING",
                            "description": "Parent Message-ID."
                        },
                        "attachments": {
                            "type": "ARRAY",
                            "items": {"type": "STRING"},
                            "description": "File paths (max 25MB)."
                        }
                    },
                    "required": ["to", "subject", "body"]
                }
            },
            {
                "name": "Email_fetch_emails",
                "description": "Fetch emails without setting \\Seen (stays unread until Email_mark_as_read).",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "folder": {
                            "type": "STRING",
                            "description": "Folder (default 'INBOX')."
                        },
                        "limit": {
                            "type": "INTEGER",
                            "description": "Limit (default 10, max 50)."
                        },
                        "unread_only": {
                            "type": "BOOLEAN",
                            "description": "Unread only (default false)."
                        }
                    }
                }
            },
            {
                "name": "Email_read_email",
                "description": "Read email headers, body, and attachments (read-only; call Email_mark_as_read afterward).",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "email_id": {
                            "type": "STRING",
                            "description": "Email ID."
                        },
                        "folder": {
                            "type": "STRING",
                            "description": "Folder (default 'INBOX')."
                        }
                    },
                    "required": ["email_id"]
                }
            },
            {
                "name": "Email_search_emails",
                "description": "Search mailbox emails.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "query": {
                            "type": "STRING",
                            "description": "Keyword."
                        },
                        "sender": {
                            "type": "STRING",
                            "description": "Sender."
                        },
                        "recipient": {
                            "type": "STRING",
                            "description": "Recipient."
                        },
                        "subject": {
                            "type": "STRING",
                            "description": "Subject."
                        },
                        "since_date": {
                            "type": "STRING",
                            "description": "Since DD-Mon-YYYY (e.g. '01-Jan-2026')."
                        },
                        "folder": {
                            "type": "STRING",
                            "description": "Folder (default 'INBOX')."
                        },
                        "limit": {
                            "type": "INTEGER",
                            "description": "Limit (default 10)."
                        }
                    }
                }
            },
            {
                "name": "Email_download_attachment",
                "description": "Download email attachment(s).",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "email_id": {
                            "type": "STRING",
                            "description": "Email ID."
                        },
                        "attachment_filename": {
                            "type": "STRING",
                            "description": "Filename or omit/'all'."
                        },
                        "save_directory": {
                            "type": "STRING",
                            "description": "Dest dir (default ~/Downloads/<AgentName>/)."
                        },
                        "folder": {
                            "type": "STRING",
                            "description": "Folder (default 'INBOX')."
                        }
                    },
                    "required": ["email_id"]
                }
            },
            {
                "name": "Email_mark_as_read",
                "description": "Mark email read or unread.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "email_id": {
                            "type": "STRING",
                            "description": "Email ID."
                        },
                        "read": {
                            "type": "BOOLEAN",
                            "description": "True=read (default), False=unread."
                        },
                        "folder": {
                            "type": "STRING",
                            "description": "Folder (default 'INBOX')."
                        }
                    },
                    "required": ["email_id"]
                }
            },
            {
                "name": "Email_delete_email",
                "description": "Delete email from mailbox.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "email_id": {
                            "type": "STRING",
                            "description": "Email ID."
                        },
                        "folder": {
                            "type": "STRING",
                            "description": "Folder (default 'INBOX')."
                        },
                        "expunge": {
                            "type": "BOOLEAN",
                            "description": "Expunge now (default true)."
                        }
                    },
                    "required": ["email_id"]
                }
            },
            {
                "name": "Email_list_folders",
                "description": "List IMAP and local archive folders.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {}
                }
            },
            {
                "name": "Email_sync_emails",
                "description": "Sync IMAP mail to local archive (preserving unread status) and purge from server.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "folder": {
                            "type": "STRING",
                            "description": "Folder (default 'INBOX')."
                        }
                    }
                }
            }
        ]
