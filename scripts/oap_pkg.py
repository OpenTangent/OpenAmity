#!/usr/bin/env python3
"""Local developer & operator CLI for Open Amity Package (.oap) Engrams.

Subcommands:
    init           Scaffold a new pure-Python Engram project directory
    validate       Validate an unpacked Engram directory or packed .oap archive
    pack           Pack an Engram directory into a deterministic .oap archive
    inspect        Inspect manifest, capabilities, and verification status of an .oap
    install        Atomically install an .oap into Tier 1 (host_shared) or Tier 2 (agent_private)
    fork-to-agent  Copy-on-write fork a Tier 0/1 Engram into an agent's Tier 2 workspace
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import List, Optional

# Ensure src/ is importable when executed directly as a script
_SRC_DIR = str(Path(__file__).resolve().parent.parent / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from core.engram_manager import EngramManager, _smoke_validate_engram_dir
from core.oap_archive import (
    VALID_PILLARS,
    VALID_TRUST_TIERS,
    _collect_packable_files,
    build_default_manifest,
    inspect_oap_archive,
    is_valid_engram_id,
    pack_oap_archive,
    validate_manifest_dict,
    verify_oap_archive,
)
from core.runtime_governance import DEFAULT_ON_CAPABILITIES, EngramTier


def _parse_tier_arg(value: str) -> EngramTier:
    low = value.strip().lower()
    if low in ("0", "system", "tier0"):
        return EngramTier.SYSTEM
    if low in ("1", "host_shared", "host-shared", "shared", "tier1"):
        return EngramTier.HOST_SHARED
    if low in ("2", "agent_private", "agent-private", "private", "tier2"):
        return EngramTier.AGENT_PRIVATE
    raise argparse.ArgumentTypeError(
        f"Invalid tier {value!r}; expected 0/system, 1/host_shared, or 2/agent_private."
    )


def _camel_case(slug: str) -> str:
    parts = [p for p in slug.replace("-", "_").split("_") if p]
    return "".join(p.capitalize() for p in parts) or "EngramComponent"


def _cmd_init(args: argparse.Namespace) -> int:
    engram_id = args.engram_id
    if not is_valid_engram_id(engram_id):
        print(f"Error: invalid engram_id '{engram_id}' (must match ^[a-z][a-z0-9_-]{{0,63}}$).", file=sys.stderr)
        return 1

    base_dest = os.path.abspath(args.dest)
    target_dir = os.path.join(base_dest, engram_id)
    if os.path.exists(target_dir) and os.listdir(target_dir):
        print(f"Error: target directory already exists and is non-empty: {target_dir}", file=sys.stderr)
        return 1

    pillar = args.pillar
    class_name = _camel_case(engram_id)
    entrypoint = f"engram.main:{class_name}"
    caps = list(args.capability) if args.capability else ["memory_read"]

    manifest = build_default_manifest(
        engram_id=engram_id,
        version=args.version,
        min_core_version=args.min_core_version,
        trust_tier=args.trust_tier,
        system_protected=False,
        author_uid=args.author_uid,
        required_capabilities=caps,
        pillars={pillar: [entrypoint]},
    )

    ok, errs = validate_manifest_dict(manifest)
    if not ok:
        print(f"Error: generated manifest invalid: {'; '.join(errs)}", file=sys.stderr)
        return 1

    os.makedirs(os.path.join(target_dir, "engram"), exist_ok=True)
    os.makedirs(os.path.join(target_dir, "tests"), exist_ok=True)

    with open(os.path.join(target_dir, "manifest.json"), "w", encoding="utf-8") as mf:
        json.dump(manifest, mf, indent=2)
        mf.write("\n")

    with open(os.path.join(target_dir, "engram", "__init__.py"), "w", encoding="utf-8") as f:
        f.write(f'"""Engram package: {engram_id}."""\n')

    with open(os.path.join(target_dir, "engram", "main.py"), "w", encoding="utf-8") as f:
        f.write(
            f'"""Primary module for Engram \'{engram_id}\'."""\n\n\n'
            f"class {class_name}:\n"
            f'    """Scaffolded Open Amity Engram entrypoint."""\n\n'
            f'    engram_id = "{engram_id}"\n\n'
            f"    def describe(self) -> str:\n"
            f'        return "{engram_id} ({args.version})"\n'
        )

    with open(os.path.join(target_dir, "tests", f"test_{engram_id.replace('-', '_')}.py"), "w", encoding="utf-8") as f:
        f.write(
            f"from engram.main import {class_name}\n\n\n"
            f"def test_smoke_describe():\n"
            f"    instance = {class_name}()\n"
            f'    assert "{engram_id}" in instance.describe()\n'
        )

    with open(os.path.join(target_dir, "RATIONALE.md"), "w", encoding="utf-8") as f:
        f.write(
            f"# {engram_id}\n\n"
            f"## Purpose\n"
            f"Describe the operational or cognitive purpose of `{engram_id}`.\n\n"
            f"## Capabilities\n"
            f"Declared capabilities: {', '.join(caps) or 'none'}.\n"
        )

    print(f"Initialized Engram '{engram_id}' at {target_dir}")
    return 0


def _cmd_validate(args: argparse.Namespace) -> int:
    target = os.path.abspath(args.path)
    if os.path.isfile(target):
        res = verify_oap_archive(
            target,
            require_rationale=args.require_rationale,
            check_core_version=not args.skip_core_version_check,
        )
        if not res.valid:
            print(f"INVALID .oap archive: {res.error}", file=sys.stderr)
            return 1
        print(
            f"VALID .oap archive: {res.manifest['engram_id']} v{res.manifest['version']} "
            f"({res.file_count} files, SHA-256 verified)"
        )
        return 0

    if os.path.isdir(target):
        manifest_path = os.path.join(target, "manifest.json")
        if not os.path.isfile(manifest_path):
            print(f"INVALID directory: missing manifest.json in {target}", file=sys.stderr)
            return 1
        try:
            with open(manifest_path, "r", encoding="utf-8") as mf:
                manifest = json.load(mf)
            ok, errs = validate_manifest_dict(manifest)
            if not ok:
                print(f"INVALID manifest.json: {'; '.join(errs)}", file=sys.stderr)
                return 1
            files = _collect_packable_files(target)
            rel_set = {rel for _, rel in files}
            if not any(rel.startswith("engram/") for rel in rel_set):
                print("INVALID directory: missing engram/ module directory", file=sys.stderr)
                return 1
            if args.require_rationale:
                rat = os.path.join(target, "RATIONALE.md")
                if "RATIONALE.md" not in rel_set or os.path.getsize(rat) == 0:
                    print("INVALID directory: missing or empty RATIONALE.md", file=sys.stderr)
                    return 1
            _smoke_validate_engram_dir(target, manifest)
        except Exception as exc:
            print(f"INVALID Engram directory: {exc}", file=sys.stderr)
            return 1

        print(
            f"VALID Engram directory: {manifest['engram_id']} v{manifest['version']} "
            f"(manifest + entrypoints verified)"
        )
        return 0

    print(f"Error: path does not exist: {target}", file=sys.stderr)
    return 1


def _cmd_pack(args: argparse.Namespace) -> int:
    source_dir = os.path.abspath(args.source_dir)
    output_path = args.output
    if not output_path:
        manifest_path = os.path.join(source_dir, "manifest.json")
        if os.path.isfile(manifest_path):
            try:
                with open(manifest_path, "r", encoding="utf-8") as mf:
                    m = json.load(mf)
                default_name = f"{m.get('engram_id', 'engram')}-{m.get('version', '0.0.0')}.oap"
            except Exception:
                default_name = f"{os.path.basename(source_dir)}.oap"
        else:
            default_name = f"{os.path.basename(source_dir)}.oap"
        output_path = os.path.join(os.path.dirname(source_dir), default_name)

    try:
        info = pack_oap_archive(
            source_dir,
            output_path,
            require_rationale=args.require_rationale,
        )
    except Exception as exc:
        print(f"Error packing .oap: {exc}", file=sys.stderr)
        return 1

    print(
        f"Packed {info['manifest']['engram_id']} v{info['manifest']['version']} -> "
        f"{info['archive_path']} ({info['archive_size']} bytes, {info['file_count']} files)"
    )
    return 0


def _cmd_inspect(args: argparse.Namespace) -> int:
    info = inspect_oap_archive(args.archive)
    if args.json:
        print(json.dumps(info, indent=2))
        return 0 if info.get("valid") else 1

    if not info.get("valid"):
        print(f"INVALID archive: {info.get('error')}", file=sys.stderr)
        return 1

    active_pillars = {k: v for k, v in info.get("pillars", {}).items() if v}
    print(f"Engram ID:     {info['engram_id']}")
    print(f"Version:       {info['version']} (min core >= {info['min_core_version']})")
    print(f"Trust Tier:    {info['trust_tier']} (system_protected={info['system_protected']})")
    print(f"Capabilities:  {', '.join(info['required_capabilities']) or 'none'}")
    print(f"Pillars:       {json.dumps(active_pillars)}")
    print(
        f"Archive:       {info['file_count']} files, {info['archive_size']} bytes "
        f"(tests={info['has_tests']}, rationale={info['has_rationale']})"
    )
    return 0


def _cmd_install(args: argparse.Namespace) -> int:
    tier = args.tier
    agent_id = args.agent_id
    if tier == EngramTier.AGENT_PRIVATE and not agent_id:
        print("Error: --agent-id is required when installing to Tier 2 (agent_private).", file=sys.stderr)
        return 1

    mgr = EngramManager(builtin_dir=args.builtin_dir, auto_reap=True)
    try:
        resolved = mgr.install_oap(
            args.archive,
            tier=tier,
            agent_id=agent_id,
            actor="human",
            enable_for_agent=bool(agent_id),
        )
        if tier == EngramTier.HOST_SHARED and args.enable_for:
            for target_aid in args.enable_for:
                mgr.enable_engram(target_aid, resolved.engram_id)
    except Exception as exc:
        print(f"Error installing .oap: {exc}", file=sys.stderr)
        return 1

    print(
        f"Installed '{resolved.engram_id}' v{resolved.version} into Tier {int(resolved.tier)} "
        f"at {resolved.path}"
    )
    return 0


def _cmd_fork_to_agent(args: argparse.Namespace) -> int:
    mgr = EngramManager(builtin_dir=args.builtin_dir, auto_reap=True)
    try:
        resolved = mgr.fork_to_agent(
            args.engram_id,
            args.agent_id,
            source_tier=args.source_tier,
            actor="human",
        )
    except Exception as exc:
        print(f"Error forking '{args.engram_id}' to agent '{args.agent_id}': {exc}", file=sys.stderr)
        return 1

    print(
        f"Forked '{resolved.engram_id}' (from {resolved.forked_from_tier} "
        f"v{resolved.forked_from_version}) -> {resolved.path}"
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="oap_pkg",
        description="Open Amity local .oap Engram packaging & management CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # init
    p_init = sub.add_parser("init", help="Scaffold a new Engram directory")
    p_init.add_argument("engram_id", help="Engram slug (lowercase letters, digits, _, -)")
    p_init.add_argument("--dest", default=".", help="Parent directory for scaffolded Engram")
    p_init.add_argument("--pillar", choices=list(VALID_PILLARS), default="cognitive_organs")
    p_init.add_argument("--version", default="0.1.0")
    p_init.add_argument("--min-core-version", default="0.4.0")
    p_init.add_argument("--trust-tier", choices=sorted(VALID_TRUST_TIERS), default="local_user")
    p_init.add_argument("--author-uid", default="")
    p_init.add_argument(
        "--capability",
        action="append",
        help=f"Declare capability (repeatable; default-on: {sorted(DEFAULT_ON_CAPABILITIES)})",
    )
    p_init.set_defaults(func=_cmd_init)

    # validate
    p_val = sub.add_parser("validate", help="Validate an Engram directory or .oap archive")
    p_val.add_argument("path", help="Path to Engram directory or .oap file")
    p_val.add_argument("--require-rationale", action="store_true")
    p_val.add_argument("--skip-core-version-check", action="store_true")
    p_val.set_defaults(func=_cmd_validate)

    # pack
    p_pack = sub.add_parser("pack", help="Pack an Engram directory into a deterministic .oap")
    p_pack.add_argument("source_dir", help="Engram source directory containing manifest.json")
    p_pack.add_argument("-o", "--output", default="", help="Destination .oap file path")
    p_pack.add_argument("--require-rationale", action="store_true")
    p_pack.set_defaults(func=_cmd_pack)

    # inspect
    p_ins = sub.add_parser("inspect", help="Inspect an .oap archive without unpacking")
    p_ins.add_argument("archive", help="Path to .oap archive")
    p_ins.add_argument("--json", action="store_true", help="Emit JSON metadata")
    p_ins.set_defaults(func=_cmd_inspect)

    # install
    p_inst = sub.add_parser("install", help="Atomically install an .oap into Tier 1 or Tier 2")
    p_inst.add_argument("archive", help="Path to .oap archive")
    p_inst.add_argument(
        "--tier",
        type=_parse_tier_arg,
        default=EngramTier.HOST_SHARED,
        help="Target tier: 1/host_shared (default) or 2/agent_private",
    )
    p_inst.add_argument("--agent-id", default=None, help="Target agent ID (required for Tier 2)")
    p_inst.add_argument(
        "--enable-for",
        action="append",
        default=[],
        help="Opt-in agent ID(s) when installing to Tier 1 (repeatable)",
    )
    p_inst.add_argument("--builtin-dir", default=None, help="Optional override for Tier 0 dir")
    p_inst.set_defaults(func=_cmd_install)

    # fork-to-agent
    p_fork = sub.add_parser(
        "fork-to-agent",
        help="Copy-on-write fork a Tier 0/1 Engram into an agent's Tier 2 workspace",
    )
    p_fork.add_argument("engram_id", help="Engram ID to fork")
    p_fork.add_argument("--agent-id", required=True, help="Target agent ID")
    p_fork.add_argument(
        "--source-tier",
        type=_parse_tier_arg,
        default=None,
        help="Optional explicit source tier (0/system or 1/host_shared)",
    )
    p_fork.add_argument("--builtin-dir", default=None, help="Optional override for Tier 0 dir")
    p_fork.set_defaults(func=_cmd_fork_to_agent)

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
