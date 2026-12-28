#!/usr/bin/env python
"""Select and freeze one Adam step size per anchor weight and coordinate representation.

The lock is computed only from the three development results, refuses grid-boundary
selections, certifies that no confirmatory result exists, and records the lineage
of every input.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
PACKAGE_ROOT = ROOT.parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import run_projective_anchor_weight_sweep as runner  # noqa: E402


LOCK_FIELDS = {
    "schema_version",
    "experiment",
    "status",
    "paper_evidence_eligible",
    "protocol_sha256",
    "anchor_weight_keys",
    "development_seeds",
    "selection_update",
    "step_size_candidates",
    "selection_rule",
    "selected_step_size",
    "selection_summary",
    "input_results",
    "observation_identity_sha256_by_seed_family",
    "confirmatory_results_absent_when_locked",
    "runtime_versions",
    "projective_equivalence",
}


def collect_objectives(
    result: dict[str, Any], protocol: dict[str, Any]
) -> dict[str, dict[str, dict[float, list[float]]]]:
    candidates = [float(value) for value in protocol["development"]["step_size_candidates"]]
    collected = {
        key: {representation: {candidate: [] for candidate in candidates} for representation in runner.REPRESENTATIONS}
        for key in protocol["anchor_weight_keys"]
    }
    budget = int(protocol["development"]["selection_update"])
    for stream in result["streams"].values():
        for row in stream["rows"]:
            terminal = row["trajectory"][-1]
            if int(terminal["updates"]) != budget:
                raise ValueError("development trajectory does not end at the selection update")
            collected[row["anchor_weight_key"]][row["representation"]][float(row["step_size"])].append(
                float(terminal["objective"])
            )
    return collected


def compute_selection(
    protocol: dict[str, Any], protocol_sha256: str, development_root: Path
) -> tuple[dict[str, dict[str, float]], dict[str, Any], list[dict[str, Any]], dict[str, str], dict[str, str]]:
    candidates = [float(value) for value in protocol["development"]["step_size_candidates"]]
    seeds = [int(value) for value in protocol["development"]["seeds"]]
    values = {
        key: {representation: {candidate: [] for candidate in candidates} for representation in runner.REPRESENTATIONS}
        for key in protocol["anchor_weight_keys"]
    }
    inputs: list[dict[str, Any]] = []
    identity: dict[str, str] = {}
    versions: dict[str, str] | None = None
    observed_files = sorted(str(path.resolve()) for path in development_root.rglob("*") if path.is_file())
    expected_files = sorted(
        str(runner.result_path(protocol, phase="develop", seed=seed).resolve()) for seed in seeds
    )
    if observed_files != expected_files:
        raise ValueError(
            f"development result file set mismatch; observed={observed_files}, expected={expected_files}"
        )
    for seed in seeds:
        path = runner.result_path(protocol, phase="develop", seed=seed)
        result, result_sha = runner.load_json_snapshot(path)
        runner.validate_result(result, protocol, protocol_sha256, phase="develop", seed=seed)
        row_versions = {key: str(value) for key, value in result["runtime_versions"].items()}
        if versions is None:
            versions = row_versions
        elif versions != row_versions:
            raise ValueError("development jobs used different runtime versions")
        collected = collect_objectives(result, protocol)
        for key in protocol["anchor_weight_keys"]:
            for representation in runner.REPRESENTATIONS:
                for candidate in candidates:
                    values[key][representation][candidate].extend(collected[key][representation][candidate])
        stream_name = str(protocol["development"]["stream"]["name"])
        digests = dict(result["streams"][stream_name]["observation_sha256_by_family"])
        for family, digest in digests.items():
            identity[f"seed_{seed}/{family}"] = str(digest)
        inputs.append(
            {
                "seed": seed,
                "relative_path": f"development/seed_{seed}/result.json",
                "sha256": result_sha,
                "bytes": int(path.stat().st_size),
                "trained_state_sha256_by_origin": {
                    origin: str(result["training"][origin]["trained_state_sha256"])
                    for origin in runner.ORIGINS
                },
                "observation_sha256_by_family": digests,
            }
        )
    if versions is None:
        raise ValueError("no development result was loaded")
    expected_count = len(seeds) * len(runner.ORIGINS) * len(protocol["source_families"])
    selected: dict[str, dict[str, float]] = {}
    summaries: dict[str, Any] = {}
    for key in protocol["anchor_weight_keys"]:
        selected[key] = {}
        summaries[key] = {}
        for representation in runner.REPRESENTATIONS:
            means: dict[str, float] = {}
            for candidate in candidates:
                rows = values[key][representation][candidate]
                if len(rows) != expected_count:
                    raise ValueError(
                        f"lambda {key}/{representation}/{candidate:g}: expected {expected_count} objectives, got {len(rows)}"
                    )
                if any(not math.isfinite(value) for value in rows):
                    raise ValueError(f"lambda {key}/{representation}/{candidate:g}: non-finite objective")
                means[f"{candidate:g}"] = float(np.mean(rows))
            winner = min(candidates, key=lambda value: (means[f"{value:g}"], value))
            if winner in (min(candidates), max(candidates)):
                raise ValueError(
                    f"lambda {key}/{representation}: selected {winner:g} is on the candidate-grid boundary; "
                    "confirmation is forbidden until a new protocol is frozen"
                )
            selected[key][representation] = float(winner)
            summaries[key][representation] = {
                "candidate_terminal_objective_mean": means,
                "selected": float(winner),
                "observation_count_per_candidate": expected_count,
            }
    return selected, summaries, inputs, versions, identity


def validate_lock(lock: dict[str, Any], protocol: dict[str, Any], protocol_sha256: str) -> None:
    if set(lock) != LOCK_FIELDS:
        raise ValueError("development lock fields changed")
    if lock.get("experiment") != runner.EXPERIMENT:
        raise ValueError("development lock experiment mismatch")
    if lock.get("status") != "locked_before_confirmatory_results":
        raise ValueError("development lock status mismatch")
    if lock.get("paper_evidence_eligible") is not False:
        raise ValueError("development lock must remain ineligible")
    if str(lock.get("protocol_sha256")) != protocol_sha256:
        raise ValueError("development lock protocol hash mismatch")
    if list(lock.get("anchor_weight_keys", [])) != list(protocol["anchor_weight_keys"]):
        raise ValueError("development lock anchor-weight keys mismatch")
    if [int(v) for v in lock.get("development_seeds", [])] != [int(v) for v in protocol["development"]["seeds"]]:
        raise ValueError("development lock seed grid mismatch")
    candidates = [float(value) for value in protocol["development"]["step_size_candidates"]]
    if [float(v) for v in lock.get("step_size_candidates", [])] != candidates:
        raise ValueError("development lock candidate grid mismatch")
    if int(lock.get("selection_update", -1)) != int(protocol["development"]["selection_update"]):
        raise ValueError("development lock selection update mismatch")
    if lock.get("confirmatory_results_absent_when_locked") is not True:
        raise ValueError("development lock did not certify absent confirmatory results")
    if lock.get("projective_equivalence") != runner.projective_equivalence_metadata():
        raise ValueError("development lock projective-equivalence metadata mismatch")
    for key in protocol["anchor_weight_keys"]:
        chosen = lock["selected_step_size"].get(key)
        if not isinstance(chosen, dict) or set(chosen) != set(runner.REPRESENTATIONS):
            raise ValueError(f"lambda {key}: selected step-size structure mismatch")
        for representation in runner.REPRESENTATIONS:
            value = float(chosen[representation])
            if value not in candidates or value in (min(candidates), max(candidates)):
                raise ValueError(f"lambda {key}/{representation}: invalid locked step size")
    if len(lock["input_results"]) != len(protocol["development"]["seeds"]):
        raise ValueError("development lock input manifest count mismatch")


def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=PACKAGE_ROOT / runner.FROZEN_PROTOCOL_PATH)
    parser.add_argument("--preflight", action="store_true")
    cli = parser.parse_args(argv)
    protocol, protocol_sha = runner.load_json_snapshot(cli.protocol)
    runner.validate_protocol(protocol, allow_draft=bool(cli.preflight))
    paths = runner.canonical_paths(protocol)
    if cli.preflight:
        result = {"preflight": "passed", "protocol_sha256": protocol_sha, "lock": str(paths["development_lock"])}
        print(json.dumps(result, sort_keys=True))
        return result
    if protocol["status"] != "frozen_before_development":
        raise ValueError("locking requires the frozen protocol")
    if paths["development_lock"].exists():
        raise FileExistsError(f"refusing to overwrite development lock: {paths['development_lock']}")
    if paths["confirmatory_root"].exists():
        raise ValueError("confirmatory root already exists; refusing to create a lock")
    if paths["strict_compact"].exists():
        raise ValueError("strict compact already exists; refusing to create a lock")
    selected, summaries, inputs, versions, identity = compute_selection(
        protocol, protocol_sha, paths["development_root"]
    )
    lock = {
        "schema_version": 1,
        "experiment": runner.EXPERIMENT,
        "status": "locked_before_confirmatory_results",
        "paper_evidence_eligible": False,
        "protocol_sha256": protocol_sha,
        "anchor_weight_keys": list(protocol["anchor_weight_keys"]),
        "development_seeds": [int(value) for value in protocol["development"]["seeds"]],
        "selection_update": int(protocol["development"]["selection_update"]),
        "step_size_candidates": [float(value) for value in protocol["development"]["step_size_candidates"]],
        "selection_rule": str(protocol["development"]["selection_rule"]),
        "selected_step_size": selected,
        "selection_summary": summaries,
        "input_results": inputs,
        "observation_identity_sha256_by_seed_family": identity,
        "confirmatory_results_absent_when_locked": True,
        "runtime_versions": versions,
        "projective_equivalence": runner.projective_equivalence_metadata(),
    }
    validate_lock(lock, protocol, protocol_sha)
    if runner.sha256_file(cli.protocol) != protocol_sha:
        raise RuntimeError("protocol changed while the development lock was created")
    for item in inputs:
        path = paths["root"] / item["relative_path"]
        if runner.sha256_file(path) != str(item["sha256"]):
            raise RuntimeError(f"development result changed while locking: {path}")
    if paths["confirmatory_root"].exists():
        raise RuntimeError("confirmatory root appeared while the lock was created")
    paths["development_lock"].parent.mkdir(parents=True, exist_ok=True)
    paths["development_lock"].write_text(
        json.dumps(lock, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n"
    )
    print(paths["development_lock"])
    return lock


if __name__ == "__main__":
    main()
