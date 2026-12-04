"""Content-based media and MIME type detection utilities.

Inspects file magic bytes and container metadata (such as ISO BMFF ``moov/trak``
handler boxes and Ogg codec headers) rather than relying solely on filename
extensions or caller assumptions.
"""

import json
import logging
import mimetypes
import os
import shutil
import struct
import subprocess
from typing import Optional, Tuple

logger = logging.getLogger(__name__)

_HEADER_READ_BYTES = 4096
_MAX_ISOBMFF_BOXES = 256
_MAX_MOOV_BYTES = 16 * 1024 * 1024

_AUDIO_ONLY_ISOBMFF_BRANDS = frozenset({b"M4A ", b"M4B ", b"M4P ", b"F4A ", b"F4B "})
_AVIF_BRANDS = frozenset({b"avif", b"avis"})
_HEIC_BRANDS = frozenset({b"heic", b"heix", b"hevc", b"hevx", b"mif1", b"msf1"})
_BMP_DIB_SIZES = frozenset({12, 40, 52, 56, 108, 124})

_MIME_ALIASES = {
    "audio/x-m4a": "audio/mp4",
    "audio/m4a": "audio/mp4",
    "audio/mp3": "audio/mpeg",
    "audio/x-wav": "audio/wav",
    "audio/wave": "audio/wav",
    "audio/x-flac": "audio/flac",
    "audio/x-aac": "audio/aac",
    "image/x-ms-bmp": "image/bmp",
}

_MIME_TO_EXTENSION = {
    "audio/mp4": ".m4a",
    "audio/mpeg": ".mp3",
    "audio/ogg": ".ogg",
    "audio/opus": ".opus",
    "audio/wav": ".wav",
    "audio/flac": ".flac",
    "audio/aac": ".aac",
    "audio/amr": ".amr",
    "audio/amr-wb": ".amr",
    "audio/aiff": ".aiff",
    "audio/webm": ".webm",
    "audio/x-matroska": ".mka",
    "video/mp4": ".mp4",
    "video/quicktime": ".mov",
    "video/3gpp": ".3gp",
    "video/webm": ".webm",
    "video/ogg": ".ogv",
    "video/x-msvideo": ".avi",
    "video/x-matroska": ".mkv",
    "image/jpeg": ".jpg",
    "image/png": ".png",
    "image/gif": ".gif",
    "image/webp": ".webp",
    "image/bmp": ".bmp",
    "image/tiff": ".tiff",
    "image/avif": ".avif",
    "image/heic": ".heic",
    "application/pdf": ".pdf",
}

_MIME_TO_AUDIO_FORMAT = {
    "audio/mp4": "m4a",
    "audio/x-m4a": "m4a",
    "audio/m4a": "m4a",
    "audio/mpeg": "mp3",
    "audio/mp3": "mp3",
    "audio/ogg": "ogg",
    "audio/opus": "ogg",
    "audio/wav": "wav",
    "audio/x-wav": "wav",
    "audio/wave": "wav",
    "audio/flac": "flac",
    "audio/x-flac": "flac",
    "audio/aac": "aac",
    "audio/x-aac": "aac",
    "audio/webm": "webm",
    "audio/amr": "amr",
}


def _normalize_mime(mime_type: Optional[str]) -> Optional[str]:
    if not mime_type or not isinstance(mime_type, str):
        return None
    cleaned = mime_type.split(";", 1)[0].strip().lower()
    if not cleaned:
        return None
    return _MIME_ALIASES.get(cleaned, cleaned)


def extension_for_mime(mime_type: Optional[str]) -> Optional[str]:
    """Returns canonical dot-prefixed file extension for a MIME type, or None."""
    norm = _normalize_mime(mime_type)
    if not norm:
        return None
    if norm in _MIME_TO_EXTENSION:
        return _MIME_TO_EXTENSION[norm]
    return mimetypes.guess_extension(norm)


def audio_format_for_mime(mime_type: Optional[str], ext: str = "") -> str:
    """Returns short audio format token (e.g. 'm4a', 'ogg', 'wav') for MIME/ext."""
    norm = _normalize_mime(mime_type)
    if norm and norm in _MIME_TO_AUDIO_FORMAT:
        return _MIME_TO_AUDIO_FORMAT[norm]
    fmt = (ext or "").lstrip(".").strip().lower()
    if fmt == "opus":
        return "ogg"
    if fmt in {"wav", "mp3", "ogg", "flac", "aac", "m4a", "pcm16", "webm", "amr"}:
        return fmt
    return "wav"


def _read_isobmff_box_header(f, file_size: int) -> Optional[Tuple[int, bytes, int, int]]:
    """Reads an ISO BMFF box header at current file position.

    Returns ``(box_start, box_type, header_size, box_size)`` or ``None`` at EOF/invalid.
    """
    box_start = f.tell()
    if box_start >= file_size:
        return None
    raw = f.read(8)
    if len(raw) < 8:
        return None
    size32, box_type = struct.unpack(">I4s", raw)
    header_size = 8
    if size32 == 1:
        ext_raw = f.read(8)
        if len(ext_raw) < 8:
            return None
        box_size = struct.unpack(">Q", ext_raw)[0]
        header_size = 16
    elif size32 == 0:
        box_size = file_size - box_start
    else:
        box_size = size32

    if box_size < header_size or box_start + box_size > file_size:
        return None
    return box_start, box_type, header_size, box_size


def _scan_moov_for_handlers(buf: bytes, start: int, end: int, depth: int = 0) -> Tuple[bool, bool]:
    """Recursively scans a ``moov`` payload buffer for ``hdlr`` track types."""
    if depth > 6:
        return False, False
    has_video = False
    has_audio = False
    pos = start
    boxes_seen = 0

    while pos + 8 <= end and boxes_seen < _MAX_ISOBMFF_BOXES:
        boxes_seen += 1
        size32 = struct.unpack_from(">I", buf, pos)[0]
        box_type = buf[pos + 4:pos + 8]
        header_size = 8
        if size32 == 1:
            if pos + 16 > end:
                break
            box_size = struct.unpack_from(">Q", buf, pos + 8)[0]
            header_size = 16
        elif size32 == 0:
            box_size = end - pos
        else:
            box_size = size32

        if box_size < header_size or pos + box_size > end:
            break

        payload_start = pos + header_size
        box_end = pos + box_size

        if box_type == b"hdlr":
            # FullBox: 4B version/flags + 4B pre_defined + 4B handler_type
            if payload_start + 12 <= box_end:
                handler_type = buf[payload_start + 8:payload_start + 12]
                if handler_type == b"vide":
                    has_video = True
                elif handler_type == b"soun":
                    has_audio = True
        elif box_type in (b"trak", b"mdia"):
            v, a = _scan_moov_for_handlers(buf, payload_start, box_end, depth + 1)
            has_video = has_video or v
            has_audio = has_audio or a

        pos = box_end

    return has_video, has_audio


def _inspect_isobmff_tracks(file_path: str) -> Tuple[bool, bool]:
    """Walks top-level ISO BMFF boxes to detect video/audio track handlers."""
    try:
        file_size = os.path.getsize(file_path)
        with open(file_path, "rb") as f:
            boxes_seen = 0
            while boxes_seen < _MAX_ISOBMFF_BOXES:
                boxes_seen += 1
                hdr = _read_isobmff_box_header(f, file_size)
                if hdr is None:
                    break
                box_start, box_type, header_size, box_size = hdr
                if box_type == b"moov":
                    payload_size = box_size - header_size
                    if payload_size <= 0 or payload_size > _MAX_MOOV_BYTES:
                        return False, False
                    moov_bytes = f.read(payload_size)
                    return _scan_moov_for_handlers(moov_bytes, 0, len(moov_bytes))
                f.seek(box_start + box_size)
    except OSError:
        return False, False
    return False, False


def _probe_media_streams_ffprobe(file_path: str) -> Optional[Tuple[bool, bool]]:
    """Uses ffprobe (if installed) to determine ``(has_video, has_audio)``."""
    ffprobe_bin = shutil.which("ffprobe")
    if not ffprobe_bin:
        return None
    try:
        proc = subprocess.run(
            [
                ffprobe_bin,
                "-v",
                "error",
                "-show_entries",
                "stream=codec_type:stream_disposition=attached_pic",
                "-of",
                "json",
                file_path,
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return None
        payload = json.loads(proc.stdout)
        streams = payload.get("streams")
        if not isinstance(streams, list) or not streams:
            return None
        has_video = False
        has_audio = False
        for stream in streams:
            if not isinstance(stream, dict):
                continue
            ctype = stream.get("codec_type")
            disp = stream.get("disposition") or {}
            if ctype == "video" and not disp.get("attached_pic"):
                has_video = True
            elif ctype == "audio":
                has_audio = True
        return has_video, has_audio
    except Exception:
        return None


def _looks_like_adts_aac(header: bytes) -> bool:
    if len(header) < 7:
        return False
    b0, b1, b2, b3, b4, b5 = header[:6]
    if b0 != 0xFF or (b1 & 0xF6) != 0xF0:
        return False
    freq_idx = (b2 >> 2) & 0x0F
    if freq_idx >= 13:
        return False
    frame_len = ((b3 & 0x03) << 11) | (b4 << 3) | ((b5 >> 5) & 0x07)
    if frame_len < 7:
        return False
    if len(header) >= frame_len + 2:
        nb0, nb1 = header[frame_len], header[frame_len + 1]
        if nb0 != 0xFF or (nb1 & 0xF6) != 0xF0:
            return False
    return True


def _looks_like_mpeg_audio(header: bytes) -> bool:
    if len(header) < 4:
        return False
    b0, b1, b2, b3 = header[:4]
    if b0 != 0xFF or (b1 & 0xE0) != 0xE0:
        return False
    # Guard against UTF-16LE BOM (FF FE) followed by NUL-padded ASCII code units
    if b0 == 0xFF and b1 == 0xFE and b3 == 0x00:
        return False
    version = (b1 >> 3) & 0x03
    layer = (b1 >> 1) & 0x03
    bitrate_idx = (b2 >> 4) & 0x0F
    srate_idx = (b2 >> 2) & 0x03
    if version == 1 or layer == 0 or bitrate_idx in (0, 15) or srate_idx == 3:
        return False
    # Reject Layer I frames lacking a corroborating second frame unless standard MP2/MP3
    if layer == 3:
        return False
    return True


def _detect_from_header(exp_path: str, header: bytes, file_size: int, fallback_mime: Optional[str]) -> Optional[str]:
    if header.startswith(b"%PDF-"):
        return "application/pdf"
    if header.startswith(b"\xFF\xD8\xFF"):
        return "image/jpeg"
    if header.startswith(b"\x89PNG\r\n\x1A\n"):
        return "image/png"
    if header.startswith(b"GIF87a") or header.startswith(b"GIF89a"):
        return "image/gif"

    if len(header) >= 12 and header[:4] == b"RIFF":
        riff_type = header[8:12]
        if riff_type == b"WEBP":
            return "image/webp"
        if riff_type == b"WAVE":
            return "audio/wav"
        if riff_type == b"AVI ":
            return "video/x-msvideo"

    if header.startswith(b"II*\x00") or header.startswith(b"MM\x00*"):
        return "image/tiff"

    if header[:2] == b"BM" and len(header) >= 18 and header[6:10] == b"\x00\x00\x00\x00":
        pixel_offset = int.from_bytes(header[10:14], "little")
        dib_size = int.from_bytes(header[14:18], "little")
        if 14 <= pixel_offset <= file_size and dib_size in _BMP_DIB_SIZES:
            return "image/bmp"

    if header.startswith(b"fLaC"):
        return "audio/flac"

    if len(header) >= 12 and header[:4] == b"FORM" and header[8:12] in (b"AIFF", b"AIFC"):
        return "audio/aiff"

    if header.startswith(b"#!AMR-WB\n"):
        return "audio/amr-wb"
    if header.startswith(b"#!AMR\n"):
        return "audio/amr"

    if header.startswith(b"OggS"):
        if b"\x80theora" in header:
            return "video/ogg"
        if any(sig in header for sig in (b"OpusHead", b"\x01vorbis", b"Speex   ", b"\x7fFLAC")):
            return "audio/ogg"
        return "audio/ogg"

    if len(header) >= 12 and header[4:8] == b"ftyp":
        major_brand = header[8:12]
        if major_brand in _AVIF_BRANDS:
            return "image/avif"
        if major_brand in _HEIC_BRANDS:
            return "image/heic"
        if major_brand in _AUDIO_ONLY_ISOBMFF_BRANDS:
            return "audio/mp4"

        has_video, has_audio = _inspect_isobmff_tracks(exp_path)
        if not has_video and not has_audio:
            probed = _probe_media_streams_ffprobe(exp_path)
            if probed is not None:
                has_video, has_audio = probed

        if has_video:
            if major_brand == b"qt  ":
                return "video/quicktime"
            if major_brand.startswith((b"3gp", b"3g2")):
                return "video/3gpp"
            return "video/mp4"
        if has_audio:
            if major_brand.startswith((b"3gp", b"3g2")):
                return "audio/3gpp"
            return "audio/mp4"

        if major_brand == b"qt  ":
            return "video/quicktime"
        if major_brand.startswith((b"3gp", b"3g2")):
            return "video/3gpp"
        guessed, _ = mimetypes.guess_type(exp_path)
        return _normalize_mime(fallback_mime) or _normalize_mime(guessed) or "video/mp4"

    if header.startswith(b"\x1A\x45\xDF\xA3"):
        is_webm = b"webm" in header[:64].lower()
        probed = _probe_media_streams_ffprobe(exp_path)
        if probed is not None:
            has_video, has_audio = probed
            if has_audio and not has_video:
                return "audio/webm" if is_webm else "audio/x-matroska"
            if has_video:
                return "video/webm" if is_webm else "video/x-matroska"
        guessed, _ = mimetypes.guess_type(exp_path)
        norm_fb = _normalize_mime(fallback_mime) or _normalize_mime(guessed)
        if norm_fb in ("audio/webm", "video/webm", "audio/x-matroska", "video/x-matroska"):
            return norm_fb
        return "video/webm" if is_webm else "video/x-matroska"

    if header.startswith(b"ID3"):
        return "audio/mpeg"
    if _looks_like_adts_aac(header):
        return "audio/aac"
    if _looks_like_mpeg_audio(header):
        return "audio/mpeg"

    return None


def detect_mime_type(file_path: str, fallback_mime: Optional[str] = None) -> Optional[str]:
    """Detects a file's MIME type from its binary content, falling back to extension/hint."""
    if not file_path:
        return _normalize_mime(fallback_mime)

    exp_path = os.path.expanduser(file_path)
    guessed, _ = mimetypes.guess_type(exp_path)
    norm_guessed = _normalize_mime(guessed)
    norm_fallback = _normalize_mime(fallback_mime)

    if not os.path.isfile(exp_path):
        return norm_fallback or norm_guessed

    try:
        file_size = os.path.getsize(exp_path)
        if file_size == 0:
            return norm_guessed or norm_fallback
        with open(exp_path, "rb") as f:
            header = f.read(_HEADER_READ_BYTES)
    except OSError:
        return norm_guessed or norm_fallback

    detected = _detect_from_header(exp_path, header, file_size, fallback_mime)
    if detected:
        return _normalize_mime(detected)

    return norm_guessed or norm_fallback
