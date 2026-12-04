"""Step 07 — Dialectical Morphological Memory (`morpho_graph.db` v3 on Convergent PPR alpha=0.55).

Verifies all Section 6 acceptance criteria and 2026-12-02 Section 7.1 refinements:
1. `migrate_v3()` safety matrix: dry_run, pre_snapshot, v2->v3 weight preservation,
   deterministic wing/room salience table, idempotency, corrupt setpoint JSON abort,
   and mid-migration fail-closed atomic rollback.
2. Sanctuary differential decay asymmetry + `open` contradicts 2.0x persistence floor
   + preserved genealogy on resolved contradictions + exact `DecayDeltaSummary`.
3. Composite PK `(source_id, target_id, edge_type)` coexistence, `open -> reframed`
   lifecycle silencing while preserving history, and Convergent PPR (alpha=0.55) relaxation.
4. Bounded supersession damping (`0.25x`) while `MemPalace_get_memory` retrieves full history.
5. Benchmark-gated extensions (`baseline_potential_enabled=false`, `surprise_plasticity_enabled=false`
   by default in `settings.default.json`), non-flooding post-relaxation prior & homeostatic
   salience cap (<= 20 elevated > 0.05, total mass <= 2.5, unretrieved >30d gentle decay)
   when enabled, and gated surprise-modulated `eta` clamped to `max_surprise_factor=2.5`.
6. Wake-up `S1/S2 >= 0.70` gating (0 lines otherwise, max 1 line inside `MEMORY_BEGIN..END`),
   Tier 0 `DialecticalMemoryLens`, `Trajectory_get_bearings`, Step 5 Interoception count,
   Step 6 `PerceptionTraceBuffer` integration, and `reconcile_graph()` v3 preservation.
"""

from __future__ import annotations

import datetime
import json
import os
import sqlite3
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from config import paths
from core.cognitive_organ import CognitiveOrganHost, OrganContext
from core.engram_manager import EngramManager
from core.mempalace_manager import MemPalaceManager
from core.morphological_layer import (
    HOMEOSTATIC_ELEVATED_THRESHOLD,
    HOMEOSTATIC_MAX_ELEVATED_DRAWERS,
    HOMEOSTATIC_TOTAL_MASS_CAP,
    MorphologicalMemoryLayer,
    resolve_wing_room_salience,
)
from core.perception import PerceptionTraceBuffer
from core.prompt_context import MEMORY_BEGIN, MEMORY_END, split_system_prompt_for_caching
from core.settings_manager import SettingsManager
from core.telemetry_store import TelemetryStore
from tools.mempalace_tool import MemPalaceTool
from tools.trajectory_tool import TrajectoryTool


@pytest.fixture
def isolated_env(tmp_path, monkeypatch):
    """Isolates all XDG paths and SettingsManager singletons per test."""
    data_root = str(tmp_path / "openamity_data")
    os.makedirs(data_root, exist_ok=True)
    monkeypatch.setattr(paths, "get_app_data_dir", lambda: data_root)
    monkeypatch.setattr(paths, "get_config_file", lambda: os.path.join(data_root, "config.json"))
    monkeypatch.setattr(
        paths,
        "get_agent_data_dir",
        lambda aid="default": os.path.join(data_root, "agents", aid or "default"),
    )
    monkeypatch.setattr(
        paths,
        "get_base_dir_for",
        lambda aid=None: os.path.join(data_root, "agents", aid) if aid else data_root,
    )
    monkeypatch.setattr(
        paths,
        "get_mempalace_dir",
        lambda aid=None: os.path.join(data_root, "agents", aid or "default", "mempalace"),
    )
    monkeypatch.setattr(paths, "get_packages_dir", lambda: os.path.join(data_root, "packages"))
    monkeypatch.setattr(
        paths,
        "get_agent_engrams_dir",
        lambda aid="default": os.path.join(data_root, "agents", aid or "default", "engrams"),
    )
    SettingsManager._instances.clear()
    yield tmp_path
    SettingsManager._instances.clear()


def _create_legacy_v2_db(db_path: str, *, corrupt_setpoint: bool = False) -> None:
    """Seeds an authentic v0.3.x `morpho_graph.db` Schema v2 database on disk."""
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    now = "2026-11-01T12:00:00+00:00"
    conn = sqlite3.connect(db_path)
    conn.executescript("""
    CREATE TABLE morpho_nodes (
        drawer_id TEXT PRIMARY KEY,
        wing TEXT NOT NULL DEFAULT 'default',
        room TEXT NOT NULL DEFAULT 'general',
        baseline_potential REAL DEFAULT 0.0,
        created_at TEXT NOT NULL,
        last_activated TEXT NOT NULL
    );
    CREATE TABLE morpho_edges (
        source_id TEXT NOT NULL,
        target_id TEXT NOT NULL,
        weight REAL NOT NULL DEFAULT 1.0,
        created_at TEXT NOT NULL,
        last_reinforced TEXT NOT NULL,
        PRIMARY KEY (source_id, target_id),
        FOREIGN KEY (source_id) REFERENCES morpho_nodes(drawer_id) ON DELETE CASCADE,
        FOREIGN KEY (target_id) REFERENCES morpho_nodes(drawer_id) ON DELETE CASCADE
    );
    CREATE TABLE morpho_setpoints (
        goal_key TEXT PRIMARY KEY,
        text_hash TEXT,
        target_drawers_json TEXT NOT NULL,
        explicit_drawers_json TEXT DEFAULT '[]',
        corpus_revision INTEGER DEFAULT 0,
        status TEXT DEFAULT 'ok',
        updated_at TEXT NOT NULL
    );
    CREATE TABLE morpho_meta (
        key TEXT PRIMARY KEY,
        value TEXT
    );
    """)
    nodes = [
        ("d_char", "sanctuary", "character_memories", 0.0, now, now),
        ("d_ethic", "sanctuary", "ethical_casebook", 0.0, now, now),
        ("d_synth", "sanctuary", "synthesis", 0.0, now, now),
        ("d_people", "sanctuary", "people", 0.0, now, now),
        ("d_gen", "default", "general", 0.0, now, now),
    ]
    conn.executemany("INSERT INTO morpho_nodes VALUES (?, ?, ?, ?, ?, ?)", nodes)
    edges = [
        ("d_char", "d_ethic", 4.25, now, now),
        ("d_ethic", "d_char", 4.25, now, now),
        ("d_gen", "d_people", 1.75, now, now),
        ("d_people", "d_gen", 1.75, now, now),
    ]
    conn.executemany("INSERT INTO morpho_edges VALUES (?, ?, ?, ?, ?)", edges)
    sp_json = "{NOT VALID JSON" if corrupt_setpoint else json.dumps(["d_char"])
    conn.execute(
        "INSERT INTO morpho_setpoints VALUES ('goal_1', 'h1', ?, '[]', 1, 'ok', ?)",
        (sp_json, now),
    )
    conn.execute("INSERT INTO morpho_meta VALUES ('schema_version', '2')")
    conn.commit()
    conn.close()


# ---------------------------------------------------------------------------
# 1. Settings Defaults (2026-12-02 Section 7.1 #6 Refinements)
# ---------------------------------------------------------------------------
def test_settings_defaults_honor_lean_dialectical_core_and_gated_knobs():
    cfg_path = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "src", "config", "settings.default.json")
    )
    with open(cfg_path, "r", encoding="utf-8") as fh:
        data = json.load(fh)

    mc = data["core"]["morphological_memory"]
    # Published Convergent PPR alpha=0.55 anchor preserved
    assert mc["gamma"] == pytest.approx(0.6)
    assert mc["dissipation"] == pytest.approx(0.05)
    assert mc["leak"] == pytest.approx(0.3575)
    assert mc["leak"] / (mc["gamma"] + mc["dissipation"]) == pytest.approx(0.55)

    # Lean Dialectical Core ON by default in v0.4.0
    assert mc["dialectical_surfacing_enabled"] is True
    assert mc["dialectical_min_weight"] == pytest.approx(0.40)
    assert mc["superseded_damping_factor"] == pytest.approx(0.25)
    assert mc["contradicts_decay_floor_mult"] == pytest.approx(2.0)
    assert mc["max_surprise_factor"] == pytest.approx(2.5)

    # Benchmark-gated extensions DISABLED by default pending offline replay
    assert mc["baseline_potential_enabled"] is False
    assert mc["surprise_plasticity_enabled"] is False


# ---------------------------------------------------------------------------
# 2. migrate_v3() Safety Matrix
# ---------------------------------------------------------------------------
def test_migrate_v3_dry_run_snapshot_weight_preservation_and_idempotency(isolated_env, tmp_path):
    palace_dir = str(tmp_path / "palace_mig")
    db_path = os.path.join(palace_dir, "morpho_graph.db")
    _create_legacy_v2_db(db_path)

    layer = MorphologicalMemoryLayer(palace_path=palace_dir)
    assert layer.get_schema_version() == 2

    # 1) dry_run=True performs ZERO mutations and creates ZERO snapshots
    dry = layer.migrate_v3(dry_run=True, pre_snapshot=True)
    assert dry["status"] == "dry_run"
    assert dry["current_schema_version"] == 2
    assert dry["nodes_count"] == 5
    assert dry["edges_count"] == 4
    assert dry["sanctuary_nodes_to_enrich"] == 4
    assert layer.get_schema_version() == 2
    assert not any(f.endswith(".bak") for f in os.listdir(palace_dir))

    # 2) Full migration with pre_snapshot=True
    rep = layer.migrate_v3(dry_run=False, pre_snapshot=True)
    assert rep["status"] == "migrated"
    assert rep["schema_version"] == 3
    assert rep["edges_migrated"] == 4
    assert rep["backup_path"] is not None
    assert ".pre_v3." in os.path.basename(rep["backup_path"])
    assert os.path.isfile(rep["backup_path"])

    # Verify backup snapshot is a valid standalone v2 SQLite DB
    b_conn = sqlite3.connect(rep["backup_path"])
    b_ver = b_conn.execute("SELECT value FROM morpho_meta WHERE key='schema_version'").fetchone()[0]
    b_edges = b_conn.execute("SELECT COUNT(*) FROM morpho_edges").fetchone()[0]
    b_conn.close()
    assert b_ver == "2"
    assert b_edges == 4

    # Verify wing/room deterministic salience table & exact weight preservation
    with layer._get_conn() as conn:
        ver = conn.execute("SELECT value FROM morpho_meta WHERE key='schema_version'").fetchone()["value"]
        assert ver == "3"

        expected_table = {
            "d_char": (0.12, 0.70, 3.0),
            "d_ethic": (0.12, 0.70, 3.0),
            "d_synth": (0.06, 0.50, 2.0),
            "d_people": (0.04, 0.35, 1.5),
            "d_gen": (0.00, 0.00, 1.0),
        }
        for did, (eb, es, eh) in expected_table.items():
            row = conn.execute(
                "SELECT baseline_potential, salience, half_life_multiplier, superseded_by FROM morpho_nodes WHERE drawer_id=?",
                (did,),
            ).fetchone()
            assert row["baseline_potential"] == pytest.approx(eb)
            assert row["salience"] == pytest.approx(es)
            assert row["half_life_multiplier"] == pytest.approx(eh)
            assert row["superseded_by"] is None

        edges = {
            (r["source_id"], r["target_id"], r["edge_type"]): (r["weight"], r["polarity"], r["status"], r["provenance"])
            for r in conn.execute("SELECT * FROM morpho_edges").fetchall()
        }
        assert len(edges) == 4
        assert edges[("d_char", "d_ethic", "associative")] == (pytest.approx(4.25), 1, "open", "hebbian")
        assert edges[("d_gen", "d_people", "associative")] == (pytest.approx(1.75), 1, "open", "hebbian")

    # 3) Second run is strictly idempotent
    rep2 = layer.migrate_v3(dry_run=False, pre_snapshot=True)
    assert rep2["status"] == "already_migrated"
    assert rep2["schema_version"] == 3


def test_migrate_v3_fail_closed_on_corrupt_setpoint_and_mid_migration_error(isolated_env, tmp_path, monkeypatch):
    # Case A: Corrupt setpoint JSON aborts cleanly before mutation
    palace_corrupt = str(tmp_path / "palace_corrupt")
    db_corrupt = os.path.join(palace_corrupt, "morpho_graph.db")
    _create_legacy_v2_db(db_corrupt, corrupt_setpoint=True)

    layer_c = MorphologicalMemoryLayer(palace_path=palace_corrupt)
    with pytest.raises(ValueError, match="Malformed target_drawers_json"):
        layer_c.migrate_v3(dry_run=False, pre_snapshot=True)
    assert layer_c.get_schema_version() == 2
    with layer_c._get_conn() as conn:
        cols = {r["name"] for r in conn.execute("PRAGMA table_info(morpho_edges)").fetchall()}
        assert "edge_type" not in cols

    # Case B: Simulated mid-migration exception rolls back atomically before flipping schema_version
    palace_fail = str(tmp_path / "palace_fail")
    db_fail = os.path.join(palace_fail, "morpho_graph.db")
    _create_legacy_v2_db(db_fail, corrupt_setpoint=False)

    layer_f = MorphologicalMemoryLayer(palace_path=palace_fail)

    def _boom(conn):
        raise RuntimeError("Simulated mid-migration I/O fault")

    monkeypatch.setattr(layer_f, "_migrate_v3_post_rebuild_hook", _boom)
    with pytest.raises(RuntimeError, match="Simulated mid-migration I/O fault"):
        layer_f.migrate_v3(dry_run=False, pre_snapshot=True)

    # DB rolled back cleanly: still v2, original 4 edges & 5-column schema untouched, pre_v3 backup intact
    assert layer_f.get_schema_version() == 2
    baks = [f for f in os.listdir(palace_fail) if ".pre_v3." in f and f.endswith(".bak")]
    assert len(baks) == 1
    with layer_f._get_conn() as conn:
        edge_cols = {r["name"] for r in conn.execute("PRAGMA table_info(morpho_edges)").fetchall()}
        assert "edge_type" not in edge_cols
        cnt = conn.execute("SELECT COUNT(*) FROM morpho_edges").fetchone()[0]
        assert cnt == 4


# ---------------------------------------------------------------------------
# 3. Sanctuary Differential Decay Asymmetry & Contradicts Decay Floor
# ---------------------------------------------------------------------------
def test_sanctuary_differential_decay_asymmetry_and_contradicts_floor(isolated_env, tmp_path):
    palace_dir = str(tmp_path / "palace_decay")
    layer = MorphologicalMemoryLayer(palace_path=palace_dir, decay_rate=0.002)

    layer.register_drawer("char_1", wing="sanctuary", room="character_memories")
    layer.register_drawer("char_2", wing="sanctuary", room="character_memories")
    layer.register_drawer("gen_1", wing="default", room="general")
    layer.register_drawer("gen_2", wing="default", room="general")
    layer.register_drawer("con_1", wing="default", room="general")
    layer.register_drawer("con_2", wing="default", room="general")

    layer.record_coactivation(["char_1", "char_2"], eta=1.0)  # weight=1.0, hlm=3.0
    layer.record_coactivation(["gen_1", "gen_2"], eta=1.0)    # weight=1.0, hlm=1.0
    layer.link_dialectic("con_1", "con_2", relation="contradicts", weight=1.0, rationale="Direct conflict")
    # Also add a reframed contradiction to ensure genealogy is preserved across decay
    layer.register_drawer("res_1", wing="default", room="general")
    layer.register_drawer("res_2", wing="default", room="general")
    layer.link_dialectic("res_1", "res_2", relation="contradicts", weight=0.10, rationale="Old conflict")
    layer.resolve_contradiction("res_1", "res_2", new_status="reframed", resolved_by="char_1")

    summary = layer.apply_decay(elapsed_minutes=1440.0)
    assert summary.elapsed_minutes == pytest.approx(1440.0)
    assert summary.weakened_edges >= 5

    with layer._get_conn() as conn:
        w_char = conn.execute(
            "SELECT weight FROM morpho_edges WHERE source_id='char_1' AND target_id='char_2' AND edge_type='associative'"
        ).fetchone()["weight"]
        w_gen = conn.execute(
            "SELECT weight FROM morpho_edges WHERE source_id='gen_1' AND target_id='gen_2' AND edge_type='associative'"
        ).fetchone()["weight"]
        w_con = conn.execute(
            "SELECT weight FROM morpho_edges WHERE source_id='con_1' AND target_id='con_2' AND edge_type='contradicts'"
        ).fetchone()["weight"]
        res_row = conn.execute(
            "SELECT weight, status FROM morpho_edges WHERE source_id='res_1' AND target_id='res_2' AND edge_type='contradicts'"
        ).fetchone()

    # Exact differential decay math verification
    assert w_char == pytest.approx((1.0 - 0.002 / 3.0) ** 1440.0, rel=1e-4)
    assert w_gen == pytest.approx((1.0 - 0.002) ** 1440.0, rel=1e-4)
    assert w_con == pytest.approx((1.0 - 0.002 / 2.0) ** 1440.0, rel=1e-4)
    assert w_char > w_con > w_gen
    # Resolved contradiction genealogy is preserved untouched
    assert res_row is not None and res_row["status"] == "reframed"

    # Further decay prunes default/general while sanctuary/character_memories survives
    summary2 = layer.apply_decay(elapsed_minutes=1440.0)
    assert summary2.pruned_edges == 2  # gen_1 <-> gen_2 pruned (< 0.05)
    with layer._get_conn() as conn:
        assert conn.execute(
            "SELECT 1 FROM morpho_edges WHERE source_id='gen_1' AND target_id='gen_2'"
        ).fetchone() is None
        assert conn.execute(
            "SELECT weight FROM morpho_edges WHERE source_id='char_1' AND target_id='char_2'"
        ).fetchone()["weight"] > 0.10


# ---------------------------------------------------------------------------
# 4. Composite PK Coexistence & Contradiction Lifecycle (`open -> reframed`)
# ---------------------------------------------------------------------------
def test_composite_pk_coexistence_and_contradiction_lifecycle(isolated_env, tmp_path):
    palace_dir = str(tmp_path / "palace_dial")
    layer = MorphologicalMemoryLayer(palace_path=palace_dir)

    layer.register_drawer("D1")
    layer.register_drawer("D2")
    layer.register_drawer("D3")

    # Hebbian associative edge between D1 and D2
    layer.record_coactivation(["D1", "D2"], eta=2.0)
    layer.record_coactivation(["D1", "D2"], eta=2.0)  # weight=3.0

    # Add open contradicts edge between SAME pair (D1, D2)
    link_res = layer.link_dialectic("D1", "D2", relation="contradicts", weight=0.90, rationale="Empirical tension")
    assert link_res["success"] is True
    assert layer.count_open_contradictions() == 1

    # Verify BOTH edges coexist without overwriting!
    with layer._get_conn() as conn:
        rows = conn.execute(
            "SELECT edge_type, polarity, weight, status FROM morpho_edges WHERE source_id='D1' AND target_id='D2' ORDER BY edge_type"
        ).fetchall()
    types_map = {r["edge_type"]: (r["polarity"], r["weight"], r["status"]) for r in rows}
    assert set(types_map.keys()) == {"associative", "contradicts"}
    assert types_map["associative"] == (1, pytest.approx(3.0), "open")
    assert types_map["contradicts"] == (-1, pytest.approx(0.90), "open")

    # Backward-compatible relax_setpoint([D1]) returns list of (drawer_id, potential)
    legacy_res = layer.relax_setpoint(["D1"])
    assert isinstance(legacy_res, list)
    assert any(did == "D2" for did, _ in legacy_res)

    # Tension-aware relax_setpoint([D1], include_tensions=True) surfaces D2
    dial_res = layer.relax_setpoint(["D1"], include_tensions=True)
    assert isinstance(dial_res, dict)
    assert any(t["counter_drawer_id"] == "D2" for t in dial_res["tensions"])

    # Mark contradiction reframed via link_dialectic(relation='reframes', resolve_contradiction_id=...)
    ref_res = layer.link_dialectic(
        "D3",
        "D1",
        relation="reframes",
        rationale="Synthesizes D1 and D2 cleanly",
        resolve_contradiction_id="D1->D2",
    )
    assert ref_res["success"] is True
    assert ref_res["resolved_contradictions"] == 1
    assert layer.count_open_contradictions() == 0

    # Active counter-memory stops firing immediately while historical edge stays preserved!
    dial_after = layer.relax_setpoint(["D1"], include_tensions=True)
    assert dial_after["tensions"] == []
    with layer._get_conn() as conn:
        hist = conn.execute(
            "SELECT status, resolved_by, rationale FROM morpho_edges WHERE source_id='D1' AND target_id='D2' AND edge_type='contradicts'"
        ).fetchone()
    assert hist is not None
    assert hist["status"] == "reframed"
    assert hist["resolved_by"] == "D3"
    assert hist["rationale"] == "Empirical tension"

    # Unknown drawer IDs are rejected
    with pytest.raises(ValueError, match="unregistered drawer"):
        layer.link_dialectic("D1", "nonexistent_drawer", relation="contradicts")


# ---------------------------------------------------------------------------
# 5. Bounded Supersession Damping (0.25x) While Preserving Full History
# ---------------------------------------------------------------------------
def test_supersession_damping_attenuates_old_while_preserving_get_memory(isolated_env):
    agent_id = "agent_super"
    mgr = MemPalaceManager(agent_id=agent_id)
    tool = MemPalaceTool(orchestrator=SimpleNamespace(agent_id=agent_id, mempalace_manager=mgr), agent_id=agent_id)
    assert tool.sleep_exempt is True

    d_goal = mgr.add_memory("Primary goal anchor for renewable microgrid scheduling.", wing="default", room="energy")["drawer_id"]
    d_old = mgr.add_memory("Old fact: microgrid inverter firmware is v1.0 (historical record).", wing="default", room="energy")["drawer_id"]
    d_new = mgr.add_memory("Updated fact: microgrid inverter firmware upgraded to v2.4.", wing="default", room="energy")["drawer_id"]
    mgr.flush_turn_coactivation(is_sleep_cycle=True)

    # Equally couple both D_old and D_new to D_goal
    mgr.morpho_layer.record_coactivation([d_goal, d_old], eta=3.0)
    mgr.morpho_layer.record_coactivation([d_goal, d_new], eta=3.0)

    # Link D_new supersedes D_old via MemPalaceTool
    raw_link = tool.execute(
        "link_dialectic",
        source_drawer=d_new,
        target_drawer=d_old,
        relation="supersedes",
        rationale="Firmware upgraded to v2.4",
    )
    parsed_link = json.loads(raw_link)
    assert parsed_link["success"] is True
    assert parsed_link["superseded_node"] == d_old

    # Check superseded_by on D_old
    with mgr.morpho_layer._get_conn() as conn:
        sup_by = conn.execute("SELECT superseded_by FROM morpho_nodes WHERE drawer_id=?", (d_old,)).fetchone()["superseded_by"]
    assert sup_by == d_new

    # Relaxation attenuates D_old to ~0.25x of D_new
    rel = mgr.morpho_layer.relax_setpoint([d_goal], min_potential=0.0, include_tensions=True)
    pots = dict(rel["attractors"])
    assert d_new in pots and d_old in pots
    assert pots[d_old] == pytest.approx(pots[d_new] * 0.25, rel=1e-2)
    assert pots[d_old] < pots[d_new]
    assert any(x["drawer_id"] == d_old and x["superseded_by"] == d_new for x in rel["superseded_damped"])

    # Historical retrieval via MemPalace_get_memory remains 100% intact!
    hist_text = tool.execute("get_memory", drawer_id=d_old)
    assert "firmware is v1.0 (historical record)" in hist_text


# ---------------------------------------------------------------------------
# 6. Benchmark-Gated Knobs: baseline_potential & surprise-eta (OFF by Default)
# ---------------------------------------------------------------------------
def test_baseline_potential_disabled_by_default_and_non_flooding_with_homeostatic_cap(isolated_env, tmp_path):
    palace_dir = str(tmp_path / "palace_bp")
    layer = MorphologicalMemoryLayer(palace_path=palace_dir)
    assert layer.baseline_potential_enabled is False
    assert layer.surprise_plasticity_enabled is False

    # Seed goal neighborhood G <-> G_neighbor
    layer.register_drawer("G", wing="default", room="work")
    layer.register_drawer("G_neighbor", wing="default", room="work")
    layer.record_coactivation(["G", "G_neighbor"], eta=3.0)

    # Seed 30 sanctuary/character_memories drawers (uncoupled to G)
    for i in range(30):
        layer.register_drawer(f"sanc_{i:02d}", wing="sanctuary", room="character_memories")

    # Homeostatic cap must ALREADY enforce <= 20 elevated drawers > 0.05 and mass <= 2.5
    with layer._get_conn() as conn:
        bp_vals = [float(r["baseline_potential"]) for r in conn.execute("SELECT baseline_potential FROM morpho_nodes").fetchall()]
    elevated = [v for v in bp_vals if v > HOMEOSTATIC_ELEVATED_THRESHOLD + 1e-9]
    assert len(elevated) <= HOMEOSTATIC_MAX_ELEVATED_DRAWERS
    assert sum(bp_vals) <= HOMEOSTATIC_TOTAL_MASS_CAP + 1e-6

    # Try inflating 25 drawers via set_drawer_salience -> cap renormalizes cleanly
    last_res = None
    for i in range(25):
        last_res = layer.set_drawer_salience(f"sanc_{i:02d}", salience=0.95, baseline_potential=0.50)
    assert last_res is not None
    assert last_res["homeostatic_clamped"] is True
    assert last_res["elevated_count"] <= HOMEOSTATIC_MAX_ELEVATED_DRAWERS
    assert last_res["total_baseline_mass"] <= HOMEOSTATIC_TOTAL_MASS_CAP + 1e-6

    # With baseline_potential_enabled=False (default): G_neighbor only, zero Sanctuary flood
    res_off = layer.relax_setpoint(["G"], min_potential=0.05)
    ids_off = [did for did, _ in res_off]
    assert ids_off[0] == "G_neighbor"
    assert not any(did.startswith("sanc_") for did in ids_off)

    # Enable baseline_potential_enabled=True: strictly post-relaxation tie-breaker, NEVER floods goal!
    layer.update_parameters(baseline_potential_enabled=True)
    res_on = layer.relax_setpoint(["G"], min_potential=0.10)
    ids_on = [did for did, _ in res_on]
    assert ids_on[0] == "G_neighbor"
    assert not any(did.startswith("sanc_") for did in ids_on)

    # Verify gentle decay on unretrieved (>30 days) baseline_potential when enabled
    old_iso = (datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(days=45)).isoformat()
    with layer._get_conn() as conn:
        conn.execute("UPDATE morpho_nodes SET last_activated = ?, baseline_potential = 0.20 WHERE drawer_id = 'sanc_00'", (old_iso,))
    layer.apply_decay(elapsed_minutes=1440.0 * 7)  # 7 days
    with layer._get_conn() as conn:
        decayed_bp = conn.execute("SELECT baseline_potential FROM morpho_nodes WHERE drawer_id='sanc_00'").fetchone()["baseline_potential"]
    assert 0.0 < decayed_bp < 0.20


def test_surprise_plasticity_disabled_by_default_and_clamped_when_enabled(isolated_env):
    agent_id = "agent_surprise"
    mgr = MemPalaceManager(agent_id=agent_id)
    assert mgr._morpho_settings.get("surprise_plasticity_enabled") is False

    mgr.morpho_layer.register_drawer("s_a")
    mgr.morpho_layer.register_drawer("s_b")

    # Initial seed coactivation -> weight 1.0
    mgr.touch_drawers(["s_a", "s_b"])
    mgr.flush_turn_coactivation(is_sleep_cycle=False, surprise_factor=2.5)
    # Second flush with surprise_factor=2.5 while disabled -> increments by base eta (1.0), NOT 2.5!
    mgr.touch_drawers(["s_a", "s_b"])
    mgr.flush_turn_coactivation(is_sleep_cycle=False, surprise_factor=2.5)
    with mgr.morpho_layer._get_conn() as conn:
        w_off = conn.execute(
            "SELECT weight FROM morpho_edges WHERE source_id='s_a' AND target_id='s_b' AND edge_type='associative'"
        ).fetchone()["weight"]
    assert w_off == pytest.approx(2.0)

    # Explicitly enable surprise_plasticity_enabled=True -> clamped to max_surprise_factor (2.5)
    sm = SettingsManager(agent_id=agent_id)
    sm.set("core.morphological_memory.surprise_plasticity_enabled", True)
    sm.set("core.morphological_memory.max_surprise_factor", 2.5)
    sm.save()
    mgr.reload_settings()

    mgr.touch_drawers(["s_a", "s_b"])
    mgr.flush_turn_coactivation(is_sleep_cycle=False, surprise_factor=9.0)  # clamped to 2.5
    with mgr.morpho_layer._get_conn() as conn:
        w_on = conn.execute(
            "SELECT weight FROM morpho_edges WHERE source_id='s_a' AND target_id='s_b' AND edge_type='associative'"
        ).fetchone()["weight"]
    assert w_on == pytest.approx(4.5)


# ---------------------------------------------------------------------------
# 7. Wake-Up S1/S2 >= 0.70 Gating, DialecticalMemoryLens, Bearings, Interoception, TraceBuffer
# ---------------------------------------------------------------------------
def test_wake_up_gating_dialectical_lens_bearings_interoception_and_trace_buffer(isolated_env):
    agent_id = "agent_lens"
    mgr = MemPalaceManager(agent_id=agent_id)

    # Create S1, S3 anchor drawers and contradicting counter-memories
    d_s1 = mgr.add_memory("Core S1 commitment: always verify external quotes before citing.", wing="sanctuary", room="character_memories")["drawer_id"]
    d_s1_low = mgr.add_memory("Minor counter-note on casual paraphrasing.", wing="default", room="general")["drawer_id"]
    d_s1_high = mgr.add_memory("Observed exception: urgent summaries require concise paraphrase with explicit disclaimer.", wing="sanctuary", room="ethical_casebook")["drawer_id"]
    d_s3 = mgr.add_memory("Household S3 note about thermostat schedule.", wing="default", room="home")["drawer_id"]
    d_s3_contra = mgr.add_memory("Conflicting thermostat schedule from winter log.", wing="default", room="home")["drawer_id"]
    d_old = mgr.add_memory("Superseded deployment path note.", wing="default", room="ops")["drawer_id"]
    d_new = mgr.add_memory("Current deployment path note.", wing="default", room="ops")["drawer_id"]
    mgr.flush_turn_coactivation(is_sleep_cycle=True)

    # Seed Trajectory goals (S1 and S3) and link explicit setpoints
    traj_tool = TrajectoryTool(orchestrator=SimpleNamespace(agent_id=agent_id, mempalace_manager=mgr), agent_id=agent_id)
    traj_data = {
        "last_reflection": {"timestamp": datetime.datetime.now().isoformat(), "summary": "Reflective", "perceived_state": "Clear"},
        "aspirations": {
            "short_term": [
                {"id": "goal_s1", "description": "Uphold epistemic honesty in citations", "status": "active", "priority": 1, "sphere_level": 1},
                {"id": "goal_s3", "description": "Manage household thermostat schedule", "status": "active", "priority": 2, "sphere_level": 3},
            ],
            "medium_term": [],
            "long_term": [],
        },
        "tasks": [],
    }
    traj_tool._save_data(traj_data)
    mgr.link_setpoint("goal_s1", [d_s1])
    mgr.link_setpoint("goal_s3", [d_s3])

    # Couple d_old/d_new to d_s1 so supersession damping fires during relaxation
    mgr.morpho_layer.record_coactivation([d_s1, d_old], eta=3.0)
    mgr.morpho_layer.record_coactivation([d_s1, d_new], eta=3.0)
    mgr.link_dialectic(d_new, d_old, relation="supersedes", rationale="Updated ops path")

    # 1) S3 high-weight (0.95) + S1 sub-threshold (0.65) -> ZERO [Dialectical Counter-Memory] lines in wake_up!
    mgr.link_dialectic(d_s3, d_s3_contra, relation="contradicts", weight=0.95, rationale="Winter vs summer schedule")
    mgr.link_dialectic(d_s1, d_s1_low, relation="contradicts", weight=0.65, rationale="Sub-threshold nuance")

    wake_silent = mgr.wake_up()
    assert "[Dialectical Counter-Memory" not in wake_silent

    # 2) Add open high-weight (>= 0.70) S1 contradiction -> EXACTLY 1 line strictly inside MEMORY_BEGIN..END!
    mgr.link_dialectic(d_s1, d_s1_high, relation="contradicts", weight=0.85, rationale="Urgent summary exception")
    wake_active = mgr.wake_up()
    static_part, dynamic_part = split_system_prompt_for_caching(wake_active)
    assert "[Dialectical Counter-Memory" not in static_part
    counter_lines = [ln for ln in dynamic_part.splitlines() if ln.startswith("[Dialectical Counter-Memory")]
    assert len(counter_lines) == 1
    assert d_s1_high in counter_lines[0]
    assert "Urgent summary exception" in counter_lines[0]

    # 3) Trajectory_get_bearings surfaces fuller tensions AND feeds open count into Step 5 Interoception
    bearings = traj_tool.execute("get_bearings")
    assert "--- Open Dialectical Tensions ---" in bearings
    assert d_s1_high in bearings
    assert d_s3_contra in bearings
    assert "--- Digital Interoception ---" in bearings
    assert "graph_contradicts:3 open edge(s)" in bearings or "2. Epistemic Tension:" in bearings

    # 4) Mount Tier 0 DialecticalMemoryLens via CognitiveOrganHost and verify PerceptionTraceBuffer integration
    sm = SettingsManager(agent_id=agent_id)
    ts = TelemetryStore(agent_id=agent_id)
    trace_buf = PerceptionTraceBuffer(agent_id=agent_id, maxlen=5)
    trace_buf.record({"turn_id": "turn_test_0001", "turn_kind": "user", "priming_gate": {"fired": False}})

    orch_stub = SimpleNamespace(
        agent_id=agent_id,
        mempalace_manager=mgr,
        settings_manager=sm,
        telemetry_store=ts,
        get_perception_buffer=lambda: trace_buf,
        build_turn_perception_snapshot=lambda **kw: {"turn_kind": kw.get("turn_kind", "user")},
    )

    em = EngramManager(auto_reap=False)
    host = CognitiveOrganHost(
        agent_id=agent_id,
        engram_manager=em,
        settings_manager=sm,
        orchestrator=orch_stub,
        telemetry_store=ts,
    )
    mounted = host.mount_all()
    dial_mounted = [m for m in mounted if m.engram_id == "dialectical_memory_lens"]
    assert len(dial_mounted) == 1
    assert dial_mounted[0].resolved.system_protected is False
    assert dial_mounted[0].granted_capabilities == frozenset({"memory_read"})
    assert dial_mounted[0].organ.low_token_behavior == "compact"

    # Snapshot edge weights to confirm ZERO touch_drawers / weight mutations during lens hooks
    with mgr.morpho_layer._get_conn() as conn:
        edges_before = conn.execute(
            "SELECT source_id, target_id, edge_type, weight FROM morpho_edges ORDER BY source_id, target_id, edge_type"
        ).fetchall()

    # Ordinary user turn -> 0 extra priming clutter, updates PerceptionTraceBuffer
    user_ctx = OrganContext(agent_id=agent_id, turn_kind="user", fatigue_ratio=0.1, low_token_mode=False)
    out_user = host.run_pre_turn_prime(user_ctx, "Tell me about our deployment")
    assert "[Dialectical Counter-Memory" not in out_user.turn_priming_fragment

    latest_trace = trace_buf.get(0)
    assert latest_trace is not None
    dm = latest_trace.get("dialectical_memory", {})
    assert dm.get("open_contradictions_count") == 3
    assert any(x["drawer_id"] == d_old for x in dm.get("superseded_damped", []))
    assert any(x["counter_drawer_id"] == d_s1_high for x in dm.get("contradicts_surfaced", []))

    # Contemplative turn -> surfaces fuller open tensions cleanly
    contemp_ctx = OrganContext(agent_id=agent_id, turn_kind="contemplate", fatigue_ratio=0.1, low_token_mode=False)
    out_contemp = host.run_pre_turn_prime(contemp_ctx, "Reflect deeply on our unresolved contradictions")
    assert "[Dialectical Counter-Memory" in out_contemp.turn_priming_fragment
    assert d_s3_contra in out_contemp.turn_priming_fragment or d_s1_high in out_contemp.turn_priming_fragment

    # MemPalace_graph_tensions & MemPalace_set_drawer_salience tool commands
    mp_tool = MemPalaceTool(orchestrator=orch_stub, agent_id=agent_id)
    tensions_json = json.loads(mp_tool.execute("graph_tensions", limit=5))
    assert tensions_json["open_contradictions_count"] == 3
    assert tensions_json["superseded_nodes_count"] == 1
    sal_json = json.loads(mp_tool.execute("set_drawer_salience", drawer_id=d_s1, salience=0.85, baseline_potential=0.15))
    assert sal_json["success"] is True
    assert sal_json["salience"] == pytest.approx(0.85)

    # Confirm zero Hebbian coactivation weight mutations from lens inspection
    with mgr.morpho_layer._get_conn() as conn:
        edges_after = conn.execute(
            "SELECT source_id, target_id, edge_type, weight FROM morpho_edges ORDER BY source_id, target_id, edge_type"
        ).fetchall()
    assert [tuple(r) for r in edges_before] == [tuple(r) for r in edges_after]


# ---------------------------------------------------------------------------
# 8. reconcile_graph() Preserves v3 Salience, Supersession & Valid Dialectical Edges
# ---------------------------------------------------------------------------
def test_reconcile_graph_preserves_v3_salience_supersession_and_dialectical_edges(isolated_env):
    agent_id = "agent_reconcile_v3"
    mgr = MemPalaceManager(agent_id=agent_id)

    d_a = mgr.add_memory("Authoritative memory A.", wing="sanctuary", room="character_memories")["drawer_id"]
    d_b = mgr.add_memory("Authoritative memory B.", wing="sanctuary", room="ethical_casebook")["drawer_id"]
    d_c = mgr.add_memory("Authoritative memory C.", wing="default", room="general")["drawer_id"]
    mgr.flush_turn_coactivation(is_sleep_cycle=True)

    mgr.set_drawer_salience(d_a, salience=0.92, baseline_potential=0.18)
    mgr.link_dialectic(d_a, d_b, relation="contradicts", weight=0.88, rationale="Preserve across reconcile")
    mgr.link_dialectic(d_c, d_b, relation="supersedes", rationale="C updates B")

    # Inject a dangling ghost node directly into morpho_nodes
    mgr.morpho_layer.register_drawer("ghost_dangling_node", wing="default", room="general")
    mgr.link_dialectic("ghost_dangling_node", d_c, relation="supersedes", rationale="Ghost pointer")

    rep = mgr.reconcile_graph()
    assert rep["status"] == "reconciled"
    assert rep["pruned_dangling_nodes"] >= 1

    with mgr.morpho_layer._get_conn() as conn:
        # Ghost pruned and dangling superseded_by pointer on d_c cleared cleanly
        assert conn.execute("SELECT 1 FROM morpho_nodes WHERE drawer_id='ghost_dangling_node'").fetchone() is None
        row_c = conn.execute("SELECT superseded_by FROM morpho_nodes WHERE drawer_id=?", (d_c,)).fetchone()
        assert row_c["superseded_by"] is None

        # Valid node custom salience, baseline_potential, half_life_multiplier preserved
        row_a = conn.execute(
            "SELECT salience, baseline_potential, half_life_multiplier FROM morpho_nodes WHERE drawer_id=?", (d_a,)
        ).fetchone()
        assert row_a["salience"] == pytest.approx(0.92)
        assert row_a["baseline_potential"] == pytest.approx(0.18)
        assert row_a["half_life_multiplier"] > 3.0

        # Valid superseded_by on d_b and explicit dialectical edges preserved
        row_b = conn.execute("SELECT superseded_by FROM morpho_nodes WHERE drawer_id=?", (d_b,)).fetchone()
        assert row_b["superseded_by"] == d_c
        contra = conn.execute(
            "SELECT weight, rationale FROM morpho_edges WHERE source_id=? AND target_id=? AND edge_type='contradicts'",
            (d_a, d_b),
        ).fetchone()
        assert contra is not None
        assert contra["weight"] == pytest.approx(0.88)
        assert contra["rationale"] == "Preserve across reconcile"
