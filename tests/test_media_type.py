import json
import os
import shutil
import struct
import subprocess
import sys
from unittest.mock import MagicMock, patch

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from core.media_type import audio_format_for_mime, detect_mime_type, extension_for_mime


def _box(box_type: bytes, payload: bytes) -> bytes:
    return struct.pack(">I4s", 8 + len(payload), box_type) + payload


def _build_isobmff(major_brand: bytes, handler_types: list) -> bytes:
    ftyp = _box(b"ftyp", major_brand + b"\x00\x00\x00\x00isommp42")
    traks = b""
    for htype in handler_types:
        # FullBox (4B version/flags + 4B pre_defined + 4B handler_type + name)
        hdlr = _box(b"hdlr", b"\x00" * 8 + htype + b"\x00" * 12)
        mdia = _box(b"mdia", hdlr)
        traks += _box(b"trak", mdia)
    moov = _box(b"moov", traks)
    mdat = _box(b"mdat", b"\x00" * 16)
    return ftyp + mdat + moov


def test_detect_m4a_saved_with_mp4_extension(tmp_path):
    p = tmp_path / "voice_note.mp4"
    p.write_bytes(_build_isobmff(b"M4A ", [b"soun"]))
    assert detect_mime_type(str(p)) == "audio/mp4"
    assert audio_format_for_mime("audio/mp4", ".mp4") == "m4a"
    assert extension_for_mime("audio/mp4") == ".m4a"


def test_detect_isobmff_isom_audio_only_vs_video(tmp_path):
    audio_mp4 = tmp_path / "audio_only.mp4"
    audio_mp4.write_bytes(_build_isobmff(b"isom", [b"soun"]))
    assert detect_mime_type(str(audio_mp4)) == "audio/mp4"

    video_mp4 = tmp_path / "with_video.mp4"
    video_mp4.write_bytes(_build_isobmff(b"isom", [b"vide", b"soun"]))
    assert detect_mime_type(str(video_mp4)) == "video/mp4"

    mov_file = tmp_path / "clip.dat"
    mov_file.write_bytes(_build_isobmff(b"qt  ", [b"vide"]))
    assert detect_mime_type(str(mov_file)) == "video/quicktime"


def test_detect_ogg_variants_with_mismatched_extension(tmp_path):
    opus = tmp_path / "note.bin"
    opus.write_bytes(b"OggS" + b"\x00" * 24 + b"OpusHead" + b"\x00" * 16)
    assert detect_mime_type(str(opus)) == "audio/ogg"

    theora = tmp_path / "clip.ogg"
    theora.write_bytes(b"OggS" + b"\x00" * 24 + b"\x80theora" + b"\x00" * 16)
    assert detect_mime_type(str(theora)) == "video/ogg"


def test_detect_common_audio_image_and_pdf_signatures(tmp_path):
    samples = [
        ("a.bin", b"RIFF\x24\x00\x00\x00WAVEfmt ", "audio/wav"),
        ("b.bin", b"fLaC\x00\x00\x00\x22", "audio/flac"),
        ("c.bin", b"ID3\x04\x00\x00\x00\x00\x00\x00", "audio/mpeg"),
        ("d.bin", b"\xff\xfb\x90\x00" + b"\x00" * 20, "audio/mpeg"),
        ("e.bin", b"\xff\xf1\x50\x80\x00\xff\xfc\xff\xf1\x50\x80\x00\xff\xfc", "audio/aac"),
        ("f.bin", b"#!AMR\n" + b"\x00" * 10, "audio/amr"),
        ("g.bin", b"\xff\xd8\xff\xe0" + b"\x00" * 16, "image/jpeg"),
        ("h.bin", b"\x89PNG\r\n\x1a\n" + b"\x00" * 16, "image/png"),
        ("i.bin", b"GIF89a" + b"\x00" * 16, "image/gif"),
        ("j.bin", b"RIFF\x10\x00\x00\x00WEBPVP8 ", "image/webp"),
        ("k.bin", b"%PDF-1.7\n", "application/pdf"),
    ]
    for fname, payload, expected in samples:
        p = tmp_path / fname
        p.write_bytes(payload)
        assert detect_mime_type(str(p)) == expected, f"Failed for {fname}"

    # Validated BMP header (total size 26 bytes, pixel offset 26, DIB size 12)
    bmp_hdr = b"BM" + struct.pack("<IHHI", 26, 0, 0, 26) + struct.pack("<I", 12) + b"\x00" * 8
    bmp = tmp_path / "img.bin"
    bmp.write_bytes(bmp_hdr)
    assert detect_mime_type(str(bmp)) == "image/bmp"


def test_no_false_positives_on_text_starting_with_bm_or_utf16le_bom(tmp_path):
    txt_bm = tmp_path / "notes.txt"
    txt_bm.write_bytes(b"BM is a standard abbreviation in this text file.")
    assert detect_mime_type(str(txt_bm)) == "text/plain"

    utf16 = tmp_path / "utf16.txt"
    utf16.write_bytes(b"\xff\xfea\x00b\x00c\x00")
    assert detect_mime_type(str(utf16)) == "text/plain"


def test_webm_uses_ffprobe_to_distinguish_audio_and_video(tmp_path):
    ebml_webm = b"\x1a\x45\xdf\xa3" + b"\x42\x82\x84webm" + b"\x00" * 32
    f = tmp_path / "recording.webm"
    f.write_bytes(ebml_webm)

    audio_proc = MagicMock(returncode=0, stdout=json.dumps({"streams": [{"codec_type": "audio"}]}))
    with patch("core.media_type.shutil.which", return_value="/usr/bin/ffprobe"), \
         patch("core.media_type.subprocess.run", return_value=audio_proc):
        assert detect_mime_type(str(f)) == "audio/webm"

    video_proc = MagicMock(
        returncode=0,
        stdout=json.dumps({"streams": [{"codec_type": "video"}, {"codec_type": "audio"}]}),
    )
    with patch("core.media_type.shutil.which", return_value="/usr/bin/ffprobe"), \
         patch("core.media_type.subprocess.run", return_value=video_proc):
        assert detect_mime_type(str(f)) == "video/webm"


def test_stub_file_falls_back_to_extension_mime(tmp_path):
    stub_wav = tmp_path / "stub.wav"
    stub_wav.write_bytes(b"RIFF" + b"\x00" * 30)
    assert detect_mime_type(str(stub_wav)) == "audio/x-wav" or detect_mime_type(str(stub_wav)) == "audio/wav"

    stub_ogg = tmp_path / "stub.ogg"
    stub_ogg.write_bytes(b"OggS" + b"\x00" * 40)
    assert detect_mime_type(str(stub_ogg)) == "audio/ogg"


def test_node_media_detect_js_behavior():
    node_bin = shutil.which("node")
    if not node_bin:
        pytest.skip("node binary not available")

    media_detect_js = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "src", "tools", "whatsapp_node", "media_detect.js")
    )
    m4a_b64 = __import__("base64").b64encode(_build_isobmff(b"M4A ", [b"soun"])).decode("ascii")
    isom_audio_b64 = __import__("base64").b64encode(_build_isobmff(b"isom", [b"soun"])).decode("ascii")
    isom_video_b64 = __import__("base64").b64encode(_build_isobmff(b"isom", [b"vide", b"soun"])).decode("ascii")
    ogg_opus_b64 = __import__("base64").b64encode(b"OggS" + b"\x00" * 24 + b"OpusHead").decode("ascii")
    jpeg_b64 = __import__("base64").b64encode(b"\xff\xd8\xff\xe0" + b"\x00" * 16).decode("ascii")
    png_b64 = __import__("base64").b64encode(b"\x89PNG\r\n\x1a\n" + b"\x00" * 16).decode("ascii")
    pdf_b64 = __import__("base64").b64encode(b"%PDF-1.7\n").decode("ascii")
    unknown_b64 = __import__("base64").b64encode(b"\x01\x02\x03\x04").decode("ascii")

    script = f"""
const {{ detectMediaFromBuffer }} = require({json.dumps(media_detect_js)});
const out = {{
  m4a_as_audio: detectMediaFromBuffer(Buffer.from({json.dumps(m4a_b64)}, 'base64'), 'audio/mp4', 'audio'),
  m4a_as_ptt: detectMediaFromBuffer(Buffer.from({json.dumps(m4a_b64)}, 'base64'), 'audio/mp4', 'ptt'),
  isom_audio: detectMediaFromBuffer(Buffer.from({json.dumps(isom_audio_b64)}, 'base64'), 'video/mp4', 'audio'),
  isom_video: detectMediaFromBuffer(Buffer.from({json.dumps(isom_video_b64)}, 'base64'), 'video/mp4', 'video'),
  ogg_opus: detectMediaFromBuffer(Buffer.from({json.dumps(ogg_opus_b64)}, 'base64'), 'application/octet-stream', 'ptt'),
  jpeg: detectMediaFromBuffer(Buffer.from({json.dumps(jpeg_b64)}, 'base64'), 'application/octet-stream', 'image'),
  png: detectMediaFromBuffer(Buffer.from({json.dumps(png_b64)}, 'base64'), 'image/jpeg', 'image'),
  pdf: detectMediaFromBuffer(Buffer.from({json.dumps(pdf_b64)}, 'base64'), 'application/octet-stream', 'document'),
  unknown_ptt: detectMediaFromBuffer(Buffer.from({json.dumps(unknown_b64)}, 'base64'), 'application/octet-stream', 'ptt')
}};
console.log(JSON.stringify(out));
"""
    res = subprocess.run([node_bin, "-e", script], capture_output=True, text=True, check=True)
    data = json.loads(res.stdout)
    assert data["m4a_as_audio"] == {"mimeType": "audio/mp4", "extension": "m4a"}
    assert data["m4a_as_ptt"] == {"mimeType": "audio/mp4", "extension": "m4a"}
    assert data["isom_audio"] == {"mimeType": "audio/mp4", "extension": "m4a"}
    assert data["isom_video"] == {"mimeType": "video/mp4", "extension": "mp4"}
    assert data["ogg_opus"] == {"mimeType": "audio/ogg", "extension": "ogg"}
    assert data["jpeg"] == {"mimeType": "image/jpeg", "extension": "jpg"}
    assert data["png"] == {"mimeType": "image/png", "extension": "png"}
    assert data["pdf"] == {"mimeType": "application/pdf", "extension": "pdf"}
    assert data["unknown_ptt"] == {"mimeType": "audio/ogg", "extension": "ogg"}
