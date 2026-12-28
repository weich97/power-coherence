#!/usr/bin/env python
"""Freeze the anchor-weight sweep candidate before any development result exists."""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PACKAGE_ROOT = ROOT.parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import run_projective_anchor_weight_sweep as runner  # noqa: E402


def build_frozen_protocol(candidate: dict, *, candidate_sha256: str, candidate_bytes: int) -> dict:
    runner.validate_protocol(candidate, allow_draft=True)
    if candidate["status"] != "draft_unexecuted":
        raise ValueError("the source must be the non-executing candidate")
    frozen = copy.deepcopy(candidate)
    frozen["status"] = "frozen_before_development"
    frozen["formal_execution_authorized"] = True
    frozen["reviewed_candidate"] = {
        "path": runner.CANDIDATE_PROTOCOL_PATH,
        "sha256": candidate_sha256,
        "bytes": int(candidate_bytes),
        "allowed_changed_fields": [
            "status",
            "formal_execution_authorized",
            "reviewed_candidate",
            "implementation_files",
            "results_absent_at_freeze",
        ],
    }
    frozen["implementation_files"] = runner.implementation_manifest()
    paths = runner.canonical_paths(frozen)
    frozen["results_absent_at_freeze"] = {
        "checked_path": str(frozen["output_contract"]["root"]),
        "path_existed": paths["root"].exists(),
        "development_lock_existed": paths["development_lock"].exists(),
        "strict_compact_existed": paths["strict_compact"].exists(),
    }
    if any(
        frozen["results_absent_at_freeze"][key]
        for key in ("path_existed", "development_lock_existed", "strict_compact_existed")
    ):
        raise FileExistsError("results, lock, or compact already exist; refusing to freeze")
    runner.validate_protocol(frozen, allow_draft=False)
    return frozen


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, default=PACKAGE_ROOT / runner.CANDIDATE_PROTOCOL_PATH)
    parser.add_argument("--out", type=Path, default=PACKAGE_ROOT / runner.FROZEN_PROTOCOL_PATH)
    cli = parser.parse_args(argv)
    if cli.out.exists():
        raise FileExistsError(f"refusing to overwrite frozen protocol: {cli.out}")
    candidate, candidate_sha = runner.load_json_snapshot(cli.candidate)
    frozen = build_frozen_protocol(
        candidate, candidate_sha256=candidate_sha, candidate_bytes=cli.candidate.stat().st_size
    )
    if runner.sha256_file(cli.candidate) != candidate_sha:
        raise RuntimeError("candidate changed during freeze")
    cli.out.write_text(json.dumps(frozen, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    stored, stored_sha = runner.load_json_snapshot(cli.out)
    runner.validate_protocol(stored, allow_draft=False)
    if stored != frozen:
        raise RuntimeError("stored frozen protocol differs from the reviewed transition")
    print(cli.out)
    print(stored_sha)
    return stored


if __name__ == "__main__":
    main()
