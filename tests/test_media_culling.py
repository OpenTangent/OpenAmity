"""Unit and worker-integration tests for Phase 3: Unified Prompt-Cache-Aware Media Culling.

Strictly headless (zero PySide6 imports) and zero external network calls.
"""

from __future__ import annotations

import base64
import copy
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from core.media_culling import (
    EPHEMERAL_OBSERVATION,
    REFERENCE_MEDIA,
    MediaCuller,
    MediaCullingConfig,
    MediaMetadata,
    classify_media_attachment,
    format_cull_placeholder,
)
from core.session_cache import (
    normalize_session_messages,
    reconstruct_structured_session_turns,
)
from core.settings_manager import SettingsManager


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_openai_img_block(tag: str, raw_size: int = 128) -> dict:
    payload = base64.b64encode((tag.encode("utf-8") * ((raw_size // max(1, len(tag))) + 1))[:raw_size]).decode("ascii")
    return {
        "type": "image_url",
        "image_url": {"url": f"data:image/png;base64,{payload}"},
    }


def _make_openai_pdf_block(filename: str, raw_size: int = 256) -> dict:
    payload = base64.b64encode((b"%PDF-" + b"X" * max(0, raw_size - 5))).decode("ascii")
    return {
        "type": "file",
        "file": {
            "filename": filename,
            "file_data": f"data:application/pdf;base64,{payload}",
        },
    }


def _make_openai_audio_block(raw_size: int = 256) -> dict:
    payload = base64.b64encode(b"RIFF" + b"\x00" * max(0, raw_size - 4)).decode("ascii")
    return {
        "type": "input_audio",
        "input_audio": {"data": payload, "format": "wav"},
    }


def _make_anthropic_img_block(tag: str, raw_size: int = 128) -> dict:
    payload = base64.b64encode((tag.encode("utf-8") * ((raw_size // max(1, len(tag))) + 1))[:raw_size]).decode("ascii")
    return {
        "type": "image",
        "source": {"type": "base64", "media_type": "image/png", "data": payload},
    }


def _make_anthropic_pdf_block(tag: str, raw_size: int = 256) -> dict:
    payload = base64.b64encode((tag.encode("utf-8") * ((raw_size // max(1, len(tag))) + 1))[:raw_size]).decode("ascii")
    return {
        "type": "document",
        "source": {"type": "base64", "media_type": "application/pdf", "data": payload},
    }


def _make_tool_media_msg(block: dict, text: str = "[Attached media from tool execution]") -> dict:
    return {
        "role": "user",
        "content": [
            {"type": "text", "text": text},
            block,
        ],
    }


def _make_tiny_png(path: Path, width: int = 32, height: int = 24) -> Path:
    from PIL import Image

    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", (width, height), color=(10, 20, 30))
    img.save(path, format="PNG")
    return path


# ---------------------------------------------------------------------------
# 1. Settings defaults & MediaCullingConfig
# ---------------------------------------------------------------------------


def test_settings_default_json_contains_exact_media_culling_defaults():
    repo_root = Path(__file__).resolve().parent.parent
    defaults_path = repo_root / "src" / "config" / "settings.default.json"
    data = json.loads(defaults_path.read_text(encoding="utf-8"))

    mc = data["core"]["media_culling"]
    assert mc == {
        "enabled": True,
        "ephemeral_high_water": 4,
        "ephemeral_keep_latest": 1,
        "preserve_zoom_pair": True,
        "reference_keep_user_turns": 3,
        "reference_hard_max_user_turns": 6,
        "max_live_media_bytes": 2000000,
        "hard_max_media_bytes": 6000000,
        "cache_ttl_seconds": 300,
    }


def test_config_from_settings_defaults_overrides_and_clamping():
    default_cfg = MediaCullingConfig.from_settings(None)
    assert default_cfg.enabled is True
    assert default_cfg.ephemeral_high_water == 4
    assert default_cfg.ephemeral_keep_latest == 1
    assert default_cfg.preserve_zoom_pair is True
    assert default_cfg.reference_keep_user_turns == 3
    assert default_cfg.reference_hard_max_user_turns == 6
    assert default_cfg.max_live_media_bytes == 2_000_000
    assert default_cfg.hard_max_media_bytes == 6_000_000
    assert default_cfg.cache_ttl_seconds == 300

    class _FakeSettings:
        def __init__(self, mapping):
            self._m = mapping

        def get(self, key, default=None):
            return self._m.get(key, default)

    # Custom overrides
    custom = MediaCullingConfig.from_settings(
        _FakeSettings(
            {
                "core.media_culling.enabled": False,
                "core.media_culling.ephemeral_high_water": 6,
                "core.media_culling.ephemeral_keep_latest": 2,
                "core.media_culling.preserve_zoom_pair": False,
                "core.media_culling.reference_keep_user_turns": 4,
                "core.media_culling.reference_hard_max_user_turns": 10,
                "core.media_culling.max_live_media_bytes": 500_000,
                "core.media_culling.hard_max_media_bytes": 1_500_000,
                "core.media_culling.cache_ttl_seconds": 120,
            }
        )
    )
    assert custom.enabled is False
    assert custom.ephemeral_high_water == 6
    assert custom.ephemeral_keep_latest == 2
    assert custom.preserve_zoom_pair is False
    assert custom.reference_keep_user_turns == 4
    assert custom.reference_hard_max_user_turns == 10
    assert custom.max_live_media_bytes == 500_000
    assert custom.hard_max_media_bytes == 1_500_000
    assert custom.cache_ttl_seconds == 120

    # Unsafe/inverted values are safely clamped
    clamped = MediaCullingConfig.from_settings(
        _FakeSettings(
            {
                "core.media_culling.ephemeral_high_water": 2,
                "core.media_culling.ephemeral_keep_latest": 99,
                "core.media_culling.reference_keep_user_turns": 5,
                "core.media_culling.reference_hard_max_user_turns": 2,
                "core.media_culling.max_live_media_bytes": 5_000_000,
                "core.media_culling.hard_max_media_bytes": 100_000,
                "core.media_culling.cache_ttl_seconds": -10,
            }
        )
    )
    assert clamped.ephemeral_keep_latest == 2
    assert clamped.reference_hard_max_user_turns == 5
    assert clamped.hard_max_media_bytes == 5_000_000
    assert clamped.cache_ttl_seconds == 0


def test_culler_disabled_is_noop():
    cfg = MediaCullingConfig(enabled=False)
    culler = MediaCuller(config=cfg)
    history = []
    for i in range(6):
        blk = _make_openai_img_block(f"frame_{i}")
        culler.register_attachment(blk, path=f"/tmp/desktop_cache/desktop_screenshot_{i}.png", source_tool="Desktop_look", user_turn=1)
        history.append(_make_tool_media_msg(blk))

    snapshot = copy.deepcopy(history)
    res = culler.maybe_sweep(history, history_format="openai", current_user_turn=10, last_api_call_monotonic=None)
    assert res.swept is False
    assert res.reason == "disabled"
    assert res.culled_count == 0
    assert history == snapshot


# ---------------------------------------------------------------------------
# 2. Classification (explicit metadata + source_tool + path fallback)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "path,source_tool,explicit_class,expected_class,expected_label",
    [
        ("/cache/desktop_cache/frame_1.png", "Desktop_look", None, EPHEMERAL_OBSERVATION, "desktop_screenshot"),
        ("/cache/desktop_cache/desktop_zoom_2.png", "Desktop_zoom", None, EPHEMERAL_OBSERVATION, "desktop_zoom"),
        ("/cache/desktop_cache/frame_3.png", "Desktop_act", None, EPHEMERAL_OBSERVATION, "desktop_screenshot"),
        ("/cache/browser_cache/page_1.png", "Browser_screenshot", None, EPHEMERAL_OBSERVATION, "browser_screenshot"),
        ("/home/user/desktop_cache/snap.webp", None, None, EPHEMERAL_OBSERVATION, "desktop_screenshot"),
        ("/home/user/browser_cache/view.png", None, None, EPHEMERAL_OBSERVATION, "browser_screenshot"),
        ("/tmp/desktop_screenshot_123.png", None, None, EPHEMERAL_OBSERVATION, "desktop_screenshot"),
        ("/tmp/desktop_zoom_99.png", None, None, EPHEMERAL_OBSERVATION, "desktop_zoom"),
        ("/tmp/screenshot_001.png", None, None, EPHEMERAL_OBSERVATION, "screenshot"),
        ("/home/user/Pictures/vacation.jpg", "user", None, REFERENCE_MEDIA, "vacation.jpg"),
        ("/home/user/Docs/spec.pdf", "Media_read", None, REFERENCE_MEDIA, "spec.pdf"),
        ("/home/user/Voice/note.wav", None, None, REFERENCE_MEDIA, "note.wav"),
        ("/tmp/desktop_screenshot_override.png", "Desktop_look", REFERENCE_MEDIA, REFERENCE_MEDIA, "desktop_screenshot"),
        ("/home/user/photo.png", "user", EPHEMERAL_OBSERVATION, EPHEMERAL_OBSERVATION, "photo.png"),
    ],
)
def test_classify_media_attachment(path, source_tool, explicit_class, expected_class, expected_label):
    mclass, label = classify_media_attachment(
        path=path,
        source_tool=source_tool,
        explicit_class=explicit_class,
    )
    assert mclass == expected_class
    assert label == expected_label


# ---------------------------------------------------------------------------
# 3. Prefix-cache stability & single batch sweep hysteresis
# ---------------------------------------------------------------------------


def test_prefix_cache_hysteresis_zero_mutations_turns_1_to_4_single_batch_sweep_turn_5():
    cfg = MediaCullingConfig(
        ephemeral_high_water=4,
        ephemeral_keep_latest=1,
        preserve_zoom_pair=True,
        cache_ttl_seconds=300,
    )
    culler = MediaCuller(config=cfg)
    history = [{"role": "user", "content": "Open calculator and click 5"}]

    now = 1000.0
    last_api_ts = 995.0  # Hot cache (5s < 300s)

    # Turns 1..4 of desktop loop: ZERO mutations to prior history!
    for step in range(1, 5):
        blk = _make_openai_img_block(f"desktop_step_{step}", raw_size=50_000)
        culler.register_attachment(
            blk,
            path=f"/tmp/desktop_cache/desktop_screenshot_{step}.png",
            source_tool="Desktop_look",
            user_turn=1,
            raw_bytes=50_000,
        )
        history.append({"role": "assistant", "content": f"Step {step} action"})
        history.append(_make_tool_media_msg(blk))

        prior_snapshot = copy.deepcopy(history)
        res = culler.maybe_sweep(
            history,
            history_format="openai",
            current_user_turn=1,
            last_api_call_monotonic=last_api_ts,
            now_monotonic=now + step,
        )
        assert res.swept is False
        assert res.culled_count == 0
        assert history == prior_snapshot
        if step == 1:
            assert res.cache_bust_avoided is False
        else:
            assert res.cache_bust_avoided is True

    assert culler.cull_sweeps == 0
    assert culler.cache_busts_avoided == 3  # steps 2, 3, 4

    # Step 5: live_ephemeral_count == 5 > high_water (4) -> ONE batch sweep!
    blk5 = _make_openai_img_block("desktop_step_5", raw_size=50_000)
    culler.register_attachment(
        blk5,
        path="/tmp/desktop_cache/desktop_screenshot_5.png",
        source_tool="Desktop_look",
        user_turn=1,
        raw_bytes=50_000,
    )
    history.append({"role": "assistant", "content": "Step 5 action"})
    history.append(_make_tool_media_msg(blk5))

    res5 = culler.maybe_sweep(
        history,
        history_format="openai",
        current_user_turn=1,
        last_api_call_monotonic=last_api_ts,
        now_monotonic=now + 5,
    )
    assert res5.swept is True
    assert res5.reason == "ephemeral_high_water"
    assert res5.culled_count == 4
    assert culler.cull_sweeps == 1

    # Steps 1..4 are culled to informative placeholders; step 5 remains live!
    live_images = [
        m for m in history
        if isinstance(m.get("content"), list)
        and any(b.get("type") == "image_url" for b in m["content"] if isinstance(b, dict))
    ]
    assert len(live_images) == 1
    assert live_images[0] is history[-1]

    # Steps 6..8 remain stable with ZERO mutations again!
    for step in range(6, 9):
        blk = _make_openai_img_block(f"desktop_step_{step}", raw_size=50_000)
        culler.register_attachment(
            blk,
            path=f"/tmp/desktop_cache/desktop_screenshot_{step}.png",
            source_tool="Desktop_look",
            user_turn=1,
            raw_bytes=50_000,
        )
        history.append({"role": "assistant", "content": f"Step {step} action"})
        history.append(_make_tool_media_msg(blk))

        prior_snapshot = copy.deepcopy(history)
        res = culler.maybe_sweep(
            history,
            history_format="openai",
            current_user_turn=1,
            last_api_call_monotonic=last_api_ts,
            now_monotonic=now + step,
        )
        assert res.swept is False
        assert res.cache_bust_avoided is True
        assert history == prior_snapshot

    assert culler.cull_sweeps == 1
    assert culler.cache_busts_avoided == 6


# ---------------------------------------------------------------------------
# 4. Zoom-pair preservation
# ---------------------------------------------------------------------------


def test_zoom_pair_preservation_keeps_overview_and_zoom_on_sweep():
    culler = MediaCuller(
        config=MediaCullingConfig(
            ephemeral_high_water=4,
            ephemeral_keep_latest=1,
            preserve_zoom_pair=True,
        )
    )
    history = []
    specs = [
        ("Desktop_look", "/tmp/desktop_cache/desktop_screenshot_1.png"),
        ("Desktop_look", "/tmp/desktop_cache/desktop_screenshot_2.png"),
        ("Desktop_look", "/tmp/desktop_cache/desktop_screenshot_3.png"),
        ("Desktop_look", "/tmp/desktop_cache/desktop_screenshot_4.png"),  # overview before zoom
        ("Desktop_zoom", "/tmp/desktop_cache/desktop_zoom_5.png"),        # latest zoom
    ]
    for idx, (tool, path) in enumerate(specs, start=1):
        blk = _make_openai_img_block(f"z_{idx}", raw_size=10_000)
        culler.register_attachment(blk, path=path, source_tool=tool, user_turn=1, raw_bytes=10_000)
        history.append(_make_tool_media_msg(blk))

    res = culler.maybe_sweep(
        history,
        history_format="openai",
        current_user_turn=1,
        last_api_call_monotonic=990.0,
        now_monotonic=1000.0,
    )
    assert res.swept is True
    assert res.culled_count == 3  # frames 1, 2, 3 evicted; frames 4 (overview) + 5 (zoom) kept!

    for idx in (0, 1, 2):
        assert history[idx]["content"][1]["type"] == "text"
        assert "desktop_screenshot" in history[idx]["content"][1]["text"]
    assert history[3]["content"][1]["type"] == "image_url"
    assert history[4]["content"][1]["type"] == "image_url"


def test_zoom_pair_disabled_keeps_only_ephemeral_keep_latest():
    culler = MediaCuller(
        config=MediaCullingConfig(
            ephemeral_high_water=4,
            ephemeral_keep_latest=1,
            preserve_zoom_pair=False,
        )
    )
    history = []
    for idx in range(1, 5):
        blk = _make_openai_img_block(f"nz_{idx}", raw_size=10_000)
        culler.register_attachment(
            blk,
            path=f"/tmp/desktop_cache/desktop_screenshot_{idx}.png",
            source_tool="Desktop_look",
            user_turn=1,
        )
        history.append(_make_tool_media_msg(blk))

    zoom_blk = _make_openai_img_block("nz_5", raw_size=10_000)
    culler.register_attachment(
        zoom_blk,
        path="/tmp/desktop_cache/desktop_zoom_5.png",
        source_tool="Desktop_zoom",
        user_turn=1,
    )
    history.append(_make_tool_media_msg(zoom_blk))

    res = culler.maybe_sweep(
        history,
        history_format="openai",
        current_user_turn=1,
        last_api_call_monotonic=990.0,
        now_monotonic=1000.0,
    )
    assert res.swept is True
    assert res.culled_count == 4
    assert history[3]["content"][1]["type"] == "text"
    assert history[4]["content"][1]["type"] == "image_url"


# ---------------------------------------------------------------------------
# 5. Reference media survival, piggyback eviction, and hard max age
# ---------------------------------------------------------------------------


def test_reference_media_survives_3_user_turns_across_many_tool_calls_then_piggybacks_and_hard_caps():
    culler = MediaCuller(
        config=MediaCullingConfig(
            ephemeral_high_water=4,
            ephemeral_keep_latest=1,
            reference_keep_user_turns=3,
            reference_hard_max_user_turns=6,
            cache_ttl_seconds=300,
        )
    )

    ref_blk = _make_openai_pdf_block("architecture.pdf", raw_size=50_000)
    culler.register_attachment(
        ref_blk,
        path="/home/user/docs/architecture.pdf",
        source_tool="user",
        user_turn=1,
        raw_bytes=50_000,
    )
    history = [
        {"role": "user", "content": [{"type": "text", "text": "Review this PDF"}, ref_blk]},
        {"role": "assistant", "content": "Checking your desktop too."},
    ]

    # Trigger an ephemeral sweep during user_turn=2 (ref age = 1 < 3) across 5 tool calls
    for step in range(1, 6):
        sblk = _make_openai_img_block(f"ep_{step}", raw_size=10_000)
        culler.register_attachment(
            sblk,
            path=f"/tmp/desktop_cache/desktop_screenshot_{step}.png",
            source_tool="Desktop_look",
            user_turn=2,
            raw_bytes=10_000,
        )
        history.append(_make_tool_media_msg(sblk))

    res_turn2 = culler.maybe_sweep(
        history,
        history_format="openai",
        current_user_turn=2,
        last_api_call_monotonic=990.0,
        now_monotonic=1000.0,
    )
    assert res_turn2.swept is True
    assert res_turn2.culled_count == 4  # 4 old ephemeral screenshots evicted
    assert history[0]["content"][1]["type"] == "file"  # Reference PDF SURVIVED!

    # Advance to user_turn=4 (ref age = 3 >= reference_keep_user_turns) on hot cache with no high-water yet:
    # Should NOT bust hot prefix cache before hard max!
    res_turn4_hot = culler.maybe_sweep(
        history,
        history_format="openai",
        current_user_turn=4,
        last_api_call_monotonic=995.0,
        now_monotonic=1005.0,
    )
    assert res_turn4_hot.swept is False
    assert history[0]["content"][1]["type"] == "file"

    # Now add 4 more ephemeral frames so live ephemeral == 5 > high_water (4) at user_turn=4:
    # Sweep fires AND piggybacks eviction of the aged reference PDF!
    for step in range(6, 10):
        sblk = _make_openai_img_block(f"ep_{step}", raw_size=10_000)
        culler.register_attachment(
            sblk,
            path=f"/tmp/desktop_cache/desktop_screenshot_{step}.png",
            source_tool="Desktop_look",
            user_turn=4,
            raw_bytes=10_000,
        )
        history.append(_make_tool_media_msg(sblk))

    res_piggy = culler.maybe_sweep(
        history,
        history_format="openai",
        current_user_turn=4,
        last_api_call_monotonic=995.0,
        now_monotonic=1010.0,
    )
    assert res_piggy.swept is True
    assert res_piggy.culled_count == 5  # 4 old screenshots + 1 piggybacked reference PDF
    assert history[0]["content"][1]["type"] == "text"
    assert "architecture.pdf" in history[0]["content"][1]["text"]
    assert "Media_read" in history[0]["content"][1]["text"]


def test_reference_hard_max_user_turns_forces_sweep_even_on_hot_cache():
    culler = MediaCuller(
        config=MediaCullingConfig(
            reference_keep_user_turns=3,
            reference_hard_max_user_turns=6,
            cache_ttl_seconds=300,
        )
    )
    ref_blk = _make_openai_img_block("user_photo", raw_size=40_000)
    culler.register_attachment(
        ref_blk,
        path="/home/user/photo.png",
        source_tool="user",
        user_turn=1,
        raw_bytes=40_000,
    )
    history = [{"role": "user", "content": [{"type": "text", "text": "Here is a photo"}, ref_blk]}]

    # At user turn 6 (age = 5 < 6) on hot cache -> still deferred
    res5 = culler.maybe_sweep(
        history,
        history_format="openai",
        current_user_turn=6,
        last_api_call_monotonic=995.0,
        now_monotonic=1000.0,
    )
    assert res5.swept is False
    assert history[0]["content"][1]["type"] == "image_url"

    # At user turn 7 (age = 6 >= 6) -> forced hard-max sweep!
    res6 = culler.maybe_sweep(
        history,
        history_format="openai",
        current_user_turn=7,
        last_api_call_monotonic=995.0,
        now_monotonic=1005.0,
    )
    assert res6.swept is True
    assert res6.reason == "reference_hard_max_turns"
    assert res6.culled_count == 1
    assert history[0]["content"][1]["type"] == "text"
    assert "photo.png" in history[0]["content"][1]["text"]


# ---------------------------------------------------------------------------
# 6. Cold-cache TTL opportunistic sweep
# ---------------------------------------------------------------------------


def test_cold_cache_ttl_sweep_evicts_stale_ephemeral_and_stale_reference_opportunistically():
    culler = MediaCuller(
        config=MediaCullingConfig(
            ephemeral_high_water=4,
            ephemeral_keep_latest=1,
            reference_keep_user_turns=3,
            cache_ttl_seconds=300,
        )
    )
    ref_blk = _make_openai_img_block("old_ref", raw_size=10_000)
    culler.register_attachment(ref_blk, path="/home/user/diagram.png", source_tool="user", user_turn=1, raw_bytes=10_000)
    ep1 = _make_openai_img_block("ep1", raw_size=10_000)
    ep2 = _make_openai_img_block("ep2", raw_size=10_000)
    culler.register_attachment(ep1, path="/tmp/desktop_cache/desktop_screenshot_1.png", source_tool="Desktop_look", user_turn=4, raw_bytes=10_000)
    culler.register_attachment(ep2, path="/tmp/desktop_cache/desktop_screenshot_2.png", source_tool="Desktop_look", user_turn=4, raw_bytes=10_000)

    history = [
        {"role": "user", "content": [{"type": "text", "text": "Diagram"}, ref_blk]},
        _make_tool_media_msg(ep1),
        _make_tool_media_msg(ep2),
    ]

    # Before TTL (299s elapsed) -> NO sweep (hot prefix preserved!)
    res_hot = culler.maybe_sweep(
        history,
        history_format="openai",
        current_user_turn=4,
        last_api_call_monotonic=1000.0,
        now_monotonic=1299.0,
    )
    assert res_hot.swept is False
    assert res_hot.cache_bust_avoided is True

    # At TTL (300s elapsed) -> cold_cache_ttl sweep evicts ep1 + stale ref_blk, keeping ep2!
    res_cold = culler.maybe_sweep(
        history,
        history_format="openai",
        current_user_turn=4,
        last_api_call_monotonic=1000.0,
        now_monotonic=1300.0,
    )
    assert res_cold.swept is True
    assert res_cold.reason == "cold_cache_ttl"
    assert res_cold.culled_count == 2
    assert history[0]["content"][1]["type"] == "text"
    assert history[1]["content"][1]["type"] == "text"
    assert history[2]["content"][1]["type"] == "image_url"


# ---------------------------------------------------------------------------
# 7. Byte-cap safety valves (max_live_media_bytes & hard_max_media_bytes)
# ---------------------------------------------------------------------------


def test_byte_cap_soft_and_hard_safety_valves():
    culler = MediaCuller(
        config=MediaCullingConfig(
            ephemeral_high_water=10,
            ephemeral_keep_latest=1,
            reference_keep_user_turns=3,
            max_live_media_bytes=2_000_000,
            hard_max_media_bytes=6_000_000,
            cache_ttl_seconds=300,
        )
    )

    # Soft byte cap: 2 ephemeral screenshots totaling 2.4 MB (> 2 MB) + 1 fresh reference photo (500 KB)
    ref_fresh = _make_openai_img_block("fresh_ref", raw_size=256)
    culler.register_attachment(ref_fresh, path="/home/user/fresh.png", source_tool="user", user_turn=1, raw_bytes=500_000)
    ep1 = _make_openai_img_block("big_ep1", raw_size=256)
    ep2 = _make_openai_img_block("big_ep2", raw_size=256)
    culler.register_attachment(ep1, path="/tmp/desktop_cache/desktop_screenshot_1.png", source_tool="Desktop_look", user_turn=1, raw_bytes=1_200_000)
    culler.register_attachment(ep2, path="/tmp/desktop_cache/desktop_screenshot_2.png", source_tool="Desktop_look", user_turn=1, raw_bytes=1_200_000)

    history = [
        {"role": "user", "content": [{"type": "text", "text": "Fresh"}, ref_fresh]},
        _make_tool_media_msg(ep1),
        _make_tool_media_msg(ep2),
    ]

    res_soft = culler.maybe_sweep(
        history,
        history_format="openai",
        current_user_turn=1,
        last_api_call_monotonic=990.0,
        now_monotonic=1000.0,
    )
    assert res_soft.swept is True
    assert res_soft.reason == "byte_cap"
    assert res_soft.culled_count == 1  # ep1 evicted; ep2 and fresh_ref survive!
    assert history[0]["content"][1]["type"] == "image_url"
    assert history[1]["content"][1]["type"] == "text"
    assert history[2]["content"][1]["type"] == "image_url"

    # Hard byte cap: 3 fresh reference PDFs of 3 MB each (9 MB > 6 MB hard cap)
    culler2 = MediaCuller(
        config=MediaCullingConfig(
            max_live_media_bytes=2_000_000,
            hard_max_media_bytes=6_000_000,
        )
    )
    hist_hard = []
    for idx in range(1, 4):
        pdf = _make_openai_pdf_block(f"big_{idx}.pdf", raw_size=256)
        culler2.register_attachment(
            pdf,
            path=f"/home/user/big_{idx}.pdf",
            source_tool="user",
            user_turn=1,
            raw_bytes=3_000_000,
        )
        hist_hard.append({"role": "user", "content": [{"type": "text", "text": f"PDF {idx}"}, pdf]})

    res_hard = culler2.maybe_sweep(
        hist_hard,
        history_format="openai",
        current_user_turn=1,
        last_api_call_monotonic=990.0,
        now_monotonic=1000.0,
    )
    assert res_hard.swept is True
    assert "hard_byte_cap" in res_hard.reasons
    # Oldest 1 PDF evicted brings total to 6 MB (<= hard_max_media_bytes), keeping newest 2 (or 1 if still > cap)
    assert res_hard.culled_count >= 1
    assert hist_hard[0]["content"][1]["type"] == "text"
    assert hist_hard[-1]["content"][1]["type"] == "file"  # At least 1 latest item always kept!


# ---------------------------------------------------------------------------
# 8. Informative placeholders & clean degradation
# ---------------------------------------------------------------------------


def test_informative_cull_placeholders_and_clean_fallback(tmp_path):
    # Desktop screenshot with dimensions probed from actual PNG header
    png_path = _make_tiny_png(tmp_path / "desktop_cache" / "desktop_screenshot_1.png", width=1280, height=720)
    culler = MediaCuller()
    blk = _make_openai_img_block("dims", raw_size=64)
    meta = culler.register_attachment(blk, path=str(png_path), source_tool="Desktop_look", user_turn=2)
    assert meta.width == 1280 and meta.height == 720
    ph_ds = format_cull_placeholder(meta)
    assert ph_ds == "[Culled desktop_screenshot (1280x720) from turn #2 — superseded; call Desktop_look if current screen needed]"

    # Desktop zoom
    ph_zoom = format_cull_placeholder(
        MediaMetadata(
            media_class=EPHEMERAL_OBSERVATION,
            media_kind="image",
            source_tool="Desktop_zoom",
            source_label="desktop_zoom",
            user_turn=3,
            width=400,
            height=300,
        )
    )
    assert "desktop_zoom (400x300)" in ph_zoom
    assert "Desktop_zoom" in ph_zoom

    # Browser screenshot
    ph_br = format_cull_placeholder(
        MediaMetadata(
            media_class=EPHEMERAL_OBSERVATION,
            media_kind="image",
            source_tool="Browser_screenshot",
            source_label="browser_screenshot",
            user_turn=4,
        )
    )
    assert "browser_screenshot" in ph_br
    assert "Browser_screenshot" in ph_br

    # Reference photo
    ph_ref_img = format_cull_placeholder(
        MediaMetadata(
            media_class=REFERENCE_MEDIA,
            media_kind="image",
            source_tool="user",
            source_label="cat.jpg",
            path="/home/user/cat.jpg",
            filename="cat.jpg",
            user_turn=1,
        )
    )
    assert "cat.jpg" in ph_ref_img
    assert "turn #1" in ph_ref_img
    assert "/home/user/cat.jpg" in ph_ref_img
    assert "Media_read" in ph_ref_img

    # Reference PDF
    ph_ref_pdf = format_cull_placeholder(
        MediaMetadata(
            media_class=REFERENCE_MEDIA,
            media_kind="pdf",
            source_tool="Media_read",
            source_label="invoice.pdf",
            path="/home/user/invoice.pdf",
            filename="invoice.pdf",
            user_turn=2,
        )
    )
    assert "pdf" in ph_ref_pdf
    assert "invoice.pdf" in ph_ref_pdf
    assert "Media_read" in ph_ref_pdf

    # Missing metadata fallback (e.g. restored session)
    ph_fallback = format_cull_placeholder(None, fallback_kind="image", fallback_filename="")
    assert "[Culled image from earlier turn" in ph_fallback
    assert "Media_read" in ph_fallback


# ---------------------------------------------------------------------------
# 9. Wire-cleanliness & session_cache compatibility
# ---------------------------------------------------------------------------


def test_wire_dicts_never_mutated_with_nonstandard_keys_and_session_cache_round_trip():
    culler = MediaCuller(config=MediaCullingConfig(ephemeral_high_water=2, ephemeral_keep_latest=1))
    history = []
    for i in range(1, 4):
        blk = _make_openai_img_block(f"wire_{i}", raw_size=128)
        culler.register_attachment(
            blk,
            path=f"/tmp/desktop_cache/desktop_screenshot_{i}.png",
            source_tool="Desktop_look",
            user_turn=1,
            raw_bytes=128,
        )
        history.append(_make_tool_media_msg(blk))

    # Before sweep: verify zero extra keys on any dict
    allowed_msg_keys = {"role", "content"}
    allowed_blk_keys = {"type", "text", "image_url"}
    for msg in history:
        assert set(msg.keys()) <= allowed_msg_keys
        for blk in msg["content"]:
            assert set(blk.keys()) <= allowed_blk_keys

    res = culler.maybe_sweep(history, history_format="openai", current_user_turn=1, last_api_call_monotonic=None)
    assert res.swept is True
    assert res.culled_count == 2

    # After sweep: still strictly standard wire keys & cleanly JSON-serializable
    for msg in history:
        assert set(msg.keys()) <= allowed_msg_keys
        for blk in msg["content"]:
            assert set(blk.keys()) <= allowed_blk_keys
    serialized = json.dumps(history)
    assert isinstance(serialized, str)

    # session_cache round-trip preserves informative cull placeholders cleanly
    norm = normalize_session_messages(history)
    assert len(norm) >= 1
    assert "[Culled desktop_screenshot" in norm[0]["content"]
    structured = reconstruct_structured_session_turns(history, close_trailing_user=True)
    assert len(structured) >= 1


# ---------------------------------------------------------------------------
# 10. All 5 Cognitive Workers Integration
# ---------------------------------------------------------------------------


def test_openrouter_worker_hysteresis_telemetry_and_collapse_text_only(monkeypatch, tmp_path):
    from engrams.workers.openrouter_worker.engram.worker import OpenRouterWorker

    monkeypatch.setattr("config.paths.get_base_dir_for", lambda aid: str(tmp_path))
    sm = SettingsManager(agent_id="or_cull_test")
    sm.set("core.media_culling.ephemeral_high_water", 3)
    sm.set("core.media_culling.ephemeral_keep_latest", 1)
    sm.save()

    worker = OpenRouterWorker.__new__(OpenRouterWorker)
    worker._init_base_cognitive_state()
    worker.agent_id = "or_cull_test"
    worker.settings = sm
    worker.history = [{"role": "user", "content": "Inspect screen"}]
    worker._advance_user_turn()
    worker._mark_api_call_completed()

    # Add 3 ephemeral screenshots (<= high_water=3) -> 0 sweeps, cache_busts_avoided == 2
    for i in range(1, 4):
        blk = _make_openai_img_block(f"or_{i}", raw_size=128)
        worker._register_media_attachment(
            blk,
            path=f"/tmp/desktop_cache/desktop_screenshot_{i}.png",
            source_tool="Desktop_look",
            raw_bytes=128,
        )
        worker.history.append(_make_tool_media_msg(blk))
        assert worker._cull_old_media() == 0

    tel = worker.get_media_culling_telemetry()
    assert tel["cull_sweeps"] == 0
    assert tel["cache_busts_avoided"] == 2

    # 4th screenshot crosses high_water -> batch sweep evicts 3 older frames, collapses text-only!
    blk4 = _make_openai_img_block("or_4", raw_size=128)
    worker._register_media_attachment(
        blk4,
        path="/tmp/desktop_cache/desktop_screenshot_4.png",
        source_tool="Desktop_look",
        raw_bytes=128,
    )
    worker.history.append(_make_tool_media_msg(blk4))
    culled = worker._cull_old_media()
    assert culled == 3

    # OpenRouter collapse_text_only=True collapses evicted content list to string
    assert isinstance(worker.history[1]["content"], str)
    assert "[Culled desktop_screenshot" in worker.history[1]["content"]
    # Latest screenshot kept intact
    assert isinstance(worker.history[-1]["content"], list)
    assert worker.history[-1]["content"][1]["type"] == "image_url"

    tel2 = worker.get_media_culling_telemetry()
    assert tel2["cull_sweeps"] == 1
    assert tel2["cache_busts_avoided"] == 2

    cull_info = worker.consume_media_culling()
    assert cull_info["count"] == 3
    assert cull_info["types"] == ["image"]
    assert cull_info["dropped_bytes"] > 0


def test_claude_worker_hysteresis_and_tool_followup_does_not_increment_user_turn(monkeypatch, tmp_path):
    from engrams.workers.claude_worker.engram.worker import ClaudeWorker

    monkeypatch.setattr("config.paths.get_base_dir_for", lambda aid: str(tmp_path))
    sm = SettingsManager(agent_id="cl_cull_test")
    sm.set("core.media_culling.ephemeral_high_water", 2)
    sm.set("core.media_culling.ephemeral_keep_latest", 1)
    sm.save()

    worker = ClaudeWorker.__new__(ClaudeWorker)
    worker._init_base_cognitive_state()
    worker.agent_id = "cl_cull_test"
    worker.settings = sm
    worker.history = []
    worker._advance_user_turn()
    worker._mark_api_call_completed()

    # Add 2 screenshots + 1 reference PDF
    pdf = _make_anthropic_pdf_block("spec", raw_size=256)
    worker._register_media_attachment(pdf, path="/home/user/spec.pdf", source_tool="user", user_turn=1, raw_bytes=256)
    worker.history.append({"role": "user", "content": [{"type": "text", "text": "Read PDF"}, pdf]})

    for i in range(1, 3):
        img = _make_anthropic_img_block(f"cl_{i}", raw_size=128)
        worker._register_media_attachment(
            img,
            path=f"/tmp/desktop_cache/desktop_screenshot_{i}.png",
            source_tool="Desktop_look",
            user_turn=1,
            raw_bytes=128,
        )
        worker.history.append({"role": "user", "content": [{"type": "text", "text": "[Attached media from tool execution]"}, img]})

    assert worker._cull_old_media() == 0
    assert worker.get_media_culling_telemetry()["cache_busts_avoided"] == 1

    # 3rd screenshot crosses high_water=2 -> evicts first 2 screenshots, preserves reference PDF!
    img3 = _make_anthropic_img_block("cl_3", raw_size=128)
    worker._register_media_attachment(
        img3,
        path="/tmp/desktop_cache/desktop_screenshot_3.png",
        source_tool="Desktop_look",
        user_turn=1,
        raw_bytes=128,
    )
    worker.history.append({"role": "user", "content": [{"type": "text", "text": "[Attached media from tool execution]"}, img3]})

    assert worker._cull_old_media() == 2
    assert worker.history[0]["content"][1]["type"] == "document"  # Ref PDF preserved!
    assert worker.history[1]["content"][1]["type"] == "text"
    assert "[Culled desktop_screenshot" in worker.history[1]["content"][1]["text"]
    assert worker.history[3]["content"][1]["type"] == "image"
    assert worker.get_media_culling_telemetry()["cull_sweeps"] == 1


def test_chatgpt_and_deepseek_workers_hysteresis_and_audio_handling(monkeypatch, tmp_path):
    from engrams.workers.chatgpt_worker.engram.worker import ChatGptWorker
    from engrams.workers.deepseek_worker.engram.worker import DeepSeekWorker

    monkeypatch.setattr("config.paths.get_base_dir_for", lambda aid: str(tmp_path))
    sm = SettingsManager(agent_id="cg_ds_cull_test")
    sm.set("core.media_culling.ephemeral_high_water", 2)
    sm.set("core.media_culling.ephemeral_keep_latest", 1)
    sm.save()

    # ChatGptWorker: audio reference + ephemeral screenshots
    cg = ChatGptWorker.__new__(ChatGptWorker)
    cg._init_base_cognitive_state()
    cg.agent_id = "cg_ds_cull_test"
    cg.settings = sm
    cg.history = []
    cg._advance_user_turn()
    cg._mark_api_call_completed()

    aud = _make_openai_audio_block(raw_size=256)
    cg._register_media_attachment(aud, path="/home/user/voice.wav", media_kind="audio", source_tool="user", user_turn=1, raw_bytes=256)
    cg.history.append({"role": "user", "content": [{"type": "text", "text": "Voice"}, aud]})
    for i in range(1, 4):
        img = _make_openai_img_block(f"cg_{i}", raw_size=128)
        cg._register_media_attachment(img, path=f"/tmp/browser_cache/browser_screenshot_{i}.png", source_tool="Browser_screenshot", user_turn=1, raw_bytes=128)
        cg.history.append(_make_tool_media_msg(img))

    assert cg._cull_old_media() == 2
    assert cg.history[0]["content"][1]["type"] == "input_audio"  # Fresh audio preserved
    assert "Browser_screenshot" in cg.history[1]["content"][1]["text"]
    assert cg.history[3]["content"][1]["type"] == "image_url"

    # DeepSeekWorker: zoom-pair preservation under lock
    ds = DeepSeekWorker.__new__(DeepSeekWorker)
    ds._init_base_cognitive_state()
    ds.agent_id = "cg_ds_cull_test"
    ds.settings = sm
    ds.history = []
    ds._advance_user_turn()
    ds._mark_api_call_completed()

    for idx, (tool, path) in enumerate(
        [
            ("Desktop_look", "/tmp/desktop_cache/desktop_screenshot_1.png"),
            ("Desktop_look", "/tmp/desktop_cache/desktop_screenshot_2.png"),
            ("Desktop_zoom", "/tmp/desktop_cache/desktop_zoom_3.png"),
        ],
        start=1,
    ):
        img = _make_openai_img_block(f"ds_{idx}", raw_size=128)
        ds._register_media_attachment(img, path=path, source_tool=tool, user_turn=1, raw_bytes=128)
        ds.history.append(_make_tool_media_msg(img))

    # High water = 2, live = 3, latest pair is (screenshot_2, zoom_3) -> only screenshot_1 evicted!
    assert ds._cull_old_media() == 1
    assert ds.history[0]["content"][1]["type"] == "text"
    assert ds.history[1]["content"][1]["type"] == "image_url"
    assert ds.history[2]["content"][1]["type"] == "image_url"


def test_gemini_worker_culls_file_data_with_files_delete_inline_data_and_pending_parts(monkeypatch, tmp_path):
    from google.genai import types
    from engrams.workers.gemini_worker.engram.worker import GeminiWorker

    monkeypatch.setattr("config.paths.get_base_dir_for", lambda aid: str(tmp_path / (aid or "default")))
    with patch.object(SettingsManager, "get_env", return_value="test_gemini_key"):
        with patch("google.genai.Client") as mock_client_cls:
            mock_client = MagicMock()
            mock_client_cls.return_value = mock_client

            worker = GeminiWorker(agent_id="gemini_cull_phase3")
            worker.settings.set("core.media_culling.ephemeral_high_water", 2)
            worker.settings.set("core.media_culling.ephemeral_keep_latest", 1)
            worker.settings.save()
            worker.start_session("System instructions", tools=[])
            worker._advance_user_turn()
            worker._mark_api_call_completed()

            # Build history containing:
            # 1) Older Gemini Files API upload (ephemeral desktop screenshot) -> MUST call client.files.delete()
            # 2) Older inline_data screenshot -> MUST NOT call client.files.delete()
            file_part = types.Part(
                file_data=types.FileData(
                    file_uri="https://generativelanguage.googleapis.com/v1beta/files/oldframe99",
                    mime_type="image/png",
                )
            )
            worker._register_media_attachment(
                file_part,
                path="/tmp/desktop_cache/desktop_screenshot_1.png",
                source_tool="Desktop_look",
                user_turn=1,
                raw_bytes=4096,
                mime_type="image/png",
            )

            raw_inline = b"\x89PNG\r\n\x1a\n" + b"\x01" * 100
            inline_part = types.Part.from_bytes(data=raw_inline, mime_type="image/png")
            worker._register_media_attachment(
                inline_part,
                path="/tmp/desktop_cache/desktop_screenshot_2.png",
                source_tool="Desktop_look",
                user_turn=1,
                raw_bytes=len(raw_inline),
                mime_type="image/png",
            )

            # Incoming pending part (3rd screenshot) crosses high_water=2 without being evicted itself!
            pending_inline = types.Part.from_bytes(data=b"\x89PNG\r\n\x1a\n" + b"\x02" * 100, mime_type="image/png")
            worker._register_media_attachment(
                pending_inline,
                path="/tmp/desktop_cache/desktop_screenshot_3.png",
                source_tool="Desktop_look",
                user_turn=1,
                raw_bytes=108,
                mime_type="image/png",
            )

            turn1 = types.Content(role="user", parts=[types.Part.from_text(text="Frame 1"), file_part])
            turn2 = types.Content(role="user", parts=[types.Part.from_text(text="Frame 2"), inline_part])

            mock_chat = MagicMock()
            mock_chat._curated_history = [turn1, turn2]
            worker.thinker_chat = mock_chat

            # Without pending_parts: live == 2 <= high_water (2) -> NO sweep, hot cache preserved!
            cnt0, types0 = worker._cull_old_media()
            assert cnt0 == 0
            assert types0 == []
            assert mock_client.files.delete.call_count == 0
            assert worker.get_media_culling_telemetry()["cache_busts_avoided"] == 1

            # With pending_parts=[pending_inline]: live == 3 > high_water (2) -> sweeps BOTH old frames!
            cnt, types_list = worker._cull_old_media(pending_parts=[pending_inline])
            assert cnt == 2
            assert types_list == ["image", "image"]
            # Files API delete called EXACTLY once (for oldframe99, NOT for inline_data)
            mock_client.files.delete.assert_called_once_with(name="files/oldframe99")
            assert turn1.parts[1].file_data is None
            assert "[Culled desktop_screenshot" in turn1.parts[1].text
            assert turn2.parts[1].inline_data is None
            assert "[Culled desktop_screenshot" in turn2.parts[1].text
            # Pending incoming part was NEVER mutated
            assert pending_inline.inline_data is not None
            assert worker._last_culled_bytes == 4096 + len(raw_inline)
            assert worker.get_media_culling_telemetry()["cull_sweeps"] == 1

            # Verify stop_session resets culling state
            worker.stop_session()
            assert worker._last_api_call_monotonic is None
            assert worker._user_turn_count == 0


def test_gemini_worker_user_turn_counter_and_api_timestamp_lifecycle(monkeypatch, tmp_path):
    from google.genai import types
    from engrams.workers.gemini_worker.engram.worker import GeminiWorker

    monkeypatch.setattr("config.paths.get_base_dir_for", lambda aid: str(tmp_path / (aid or "default")))
    with patch.object(SettingsManager, "get_env", return_value="test_gemini_key"):
        with patch("google.genai.Client") as mock_client_cls:
            mock_client = MagicMock()
            mock_client_cls.return_value = mock_client

            worker = GeminiWorker(agent_id="gemini_turns_phase3")
            worker.start_session("System instructions", tools=[])

            chunk = SimpleNamespace(
                parts=[SimpleNamespace(thought=False, text="Done.")],
                function_calls=[],
                usage_metadata=None,
            )
            mock_chat = MagicMock()
            mock_chat._curated_history = []
            mock_chat.send_message_stream.return_value = iter([chunk])
            worker.thinker_chat = mock_chat

            assert worker._user_turn_count == 0
            assert worker._last_api_call_monotonic is None

            # 1) Actual user prompt increments _user_turn_count and stamps _last_api_call_monotonic
            worker._process_thought("Open settings", None, False, None)
            assert worker._user_turn_count == 1
            first_ts = worker._last_api_call_monotonic
            assert first_ts is not None

            # 2) Function response follow-up does NOT increment _user_turn_count
            fr = types.Part.from_function_response(name="Desktop_look", response={"result": "ok"})
            mock_chat.send_message_stream.return_value = iter([chunk])
            worker._process_thought([fr], None, False, None)
            assert worker._user_turn_count == 1
            assert worker._last_api_call_monotonic >= first_ts

            # 3) Second actual user prompt increments _user_turn_count to 2
            mock_chat.send_message_stream.return_value = iter([chunk])
            worker._process_thought("Thanks!", None, False, None)
            assert worker._user_turn_count == 2
