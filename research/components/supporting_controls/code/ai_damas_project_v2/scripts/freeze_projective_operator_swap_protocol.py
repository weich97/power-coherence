#!/usr/bin/env python
"""Author the operator-swap control candidate protocol and freeze it before development.

``--write-candidate`` writes the non-executing candidate (status draft_unexecuted)
with every design choice stated: operators, origin, anchor weights, step-size
grid, fresh stream shifts, seeds, endpoints, and prohibitions.  ``--freeze``
transitions the reviewed candidate to ``frozen_before_development`` with the
implementation hash manifest, refusing when any result, lock, or compact exists.
"""
from __future__ import annotations

import argparse
import copy
import datetime as dt
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE_ROOT = ROOT.parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import run_projective_operator_swap_control as runner  # noqa: E402

STEP_SIZE_GRID = [0.0001, 0.0002, 0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0]
ANCHOR_WEIGHTS = [0.0, 0.05]
DEVELOPMENT_SHIFTS = {"gaussian": 5100000, "fourier": 5110000}
CONFIRMATORY_SHIFTS = {"gaussian": 5200000, "fourier": 5210000}


def build_candidate() -> dict:
    anchor_protocol = json.loads((PACKAGE_ROOT / "evidence" / "projective_anchor_weight_sweep_protocol.json").read_text(encoding="utf-8"))
    geometry = {
        key: anchor_protocol["training_config"][key]
        for key in ("grid_nx", "grid_ny", "scan_width", "scan_height", "scan_distance", "n_mics", "array_radius", "speed_of_sound", "noise_min", "noise_max")
    }
    created = dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")
    return {
        "schema_version": 1,
        "experiment": runner.EXPERIMENT,
        "status": "draft_unexecuted",
        "paper_evidence_eligible": False,
        "created_at": created,
        "objective": (
            "Determine whether the finite-budget advantage of power--coherence coordinates over conventional "
            "diagonal-plus-low-rank coordinates depends on the acoustic steering structure, by repeating the same-S0, "
            "rank-six, 80-update Adam comparison on the same scan grid and source families under two non-acoustic "
            "linear operators from a deterministic, label-free origin."
        ),
        "scientific_scope": (
            "The control tests operator dependence of the finite-step trajectory effect only. It uses no learned "
            "initializer, so it is not a replication of the learned-origin comparison; a favorable result shows that "
            "the coordinate effect is not specific to acoustic steering or to learned origins, and an unfavorable "
            "result bounds the claim to the acoustic setting. Rank six, Adam, and 80 updates delimit the claim."
        ),
        "source_family_oracle_used": False,
        "learned_initializer_used": False,
        "source_families": list(runner.base.engine.benchmark.CASES),
        "geometry_config": geometry,
        "operators": [
            {
                "name": "gaussian",
                "rows": int(geometry["n_mics"]),
                "description": "i.i.d. circular complex Gaussian entries with variance 1/rows; a generic compressed-sensing operator on the grid",
            },
            {
                "name": "fourier",
                "rows": int(geometry["n_mics"]),
                "description": "random Fourier sampling: rows exp(-2*pi*i*u_m.x_n)/sqrt(rows) with baselines u_m drawn uniformly in the disk of radius 1/(2*pitch); an aperture-synthesis operator",
            },
        ],
        "operator_seed_rule": "one operator per stream and seed from numpy PCG64(seed + eval_seed_shift + 7919 * operator_index)",
        "observation_rule": (
            "sources drawn by the benchmark family sampler with PCG64(seed + eval_seed_shift + 1009 * family_index); "
            "noise power log-uniform in [noise_min, noise_max]; C = H S H* + noise I; no microphone stress"
        ),
        "origin": {
            "name": runner.ORIGIN_NAME,
            "rank": 6,
            "coherent_share": 0.3,
            "relative_power_floor": 1e-4,
            "definition": (
                "B = H* C H per observation; q = normalized max(diag(B).real, floor * max); L = top-six eigenvectors of B "
                "scaled by their eigenvalues so that the coherent block carries coherent_share of the unit-trace covariance; "
                "the conventional chart (q, L) is mapped exactly into power--coherence coordinates; the anchor target is diag(S0)/trace(S0)"
            ),
        },
        "anchor_weights": ANCHOR_WEIGHTS,
        "anchor_weight_keys": [runner.anchor_key(v) for v in ANCHOR_WEIGHTS],
        "comparison_contract": {
            "representations": list(runner.REPRESENTATIONS),
            "optimizer": "adam",
            "updates": 80,
            "rank": 6,
            "adam_beta1": 0.9,
            "adam_beta2": 0.999,
            "adam_epsilon": 1e-8,
            "invariant_anchor_weight": 0.05,
            "projective_gauge": "trace(S)=1",
            "anchor_target": "diag(S0)/trace(S0)",
            "objective": "best_scaled_relative_CSM_error(C,HSH*) + lambda*D(diag(S)/trace(S),diag(S0)/trace(S0))",
            "same_s0_rule": "Within every operator, source-family, observation, and anchor-weight cell, map one trace-normalized S0 exactly into both coordinate systems; the anchor target is computed once per observation and shared by both anchor weights.",
        },
        "development": {
            "seeds": [7, 11, 13],
            "streams": [
                {"name": f"operator_swap_development_{name}", "operator": name, "eval_seed_shift": shift, "eval_per_case": 4}
                for name, shift in DEVELOPMENT_SHIFTS.items()
            ],
            "step_size_candidates": STEP_SIZE_GRID,
            "selection_update": 80,
            "selection_rule": (
                "For each operator, anchor weight, and representation, select the candidate with the lowest mean "
                "80-update objective averaged equally over the three development seeds and all six source families; "
                "break an exact tie toward the smaller step size."
            ),
            "boundary_rule": (
                "A selection on either end of the grid invalidates the lock; the grid is then extended once in that "
                "direction, all development jobs are rerun, and no confirmatory result may be read before a lock exists."
            ),
        },
        "confirmatory_seeds": [17, 23, 41, 59, 83, 101, 131, 167],
        "confirmatory_streams": [
            {"name": f"operator_swap_confirmatory_{name}", "operator": name, "eval_seed_shift": shift, "eval_per_case": 8}
            for name, shift in CONFIRMATORY_SHIFTS.items()
        ],
        "freshness_contract": {
            "registry_scan": runner.FRESHNESS_REGISTRY_SCAN,
            "rule": "All four stream shifts are new; no previously exposed acoustic stream is reused, and the operators are drawn fresh per seed.",
        },
        "same_s0_tolerances": {"covariance": 5e-06, "anchor": 5e-06, "csm": 5e-06, "objective": 5e-06},
        "reporting_contract": {
            "primary_endpoint": "terminal_common_objective_at_lambda_0.05_per_operator",
            "primary_estimand": (
                "For each operator, anchor weight, and confirmatory seed, average the terminal objective equally over the six "
                "source families, then compute (legacy-power_coherence)/legacy; report the eight seed-wise values, their mean, "
                "a two-sided 95% Student-t interval, wins, and the exact two-sided sign-flip p value."
            ),
            "secondary_endpoints": ["terminal CSM term", "terminal shape-L1", "terminal FP-pix at -20 dB", "the lambda = 0 cell"],
            "comparison_with_acoustic_results": "descriptive only; origins, operators, and streams differ from the published acoustic comparison",
        },
        "prohibited_actions": [
            "using source-family labels as model inputs or in the origin",
            "starting paired coordinate arms from different physical covariances or anchor targets",
            "changing rank, update count, optimizer, observations, operators, or origins between anchor weights",
            "selecting step sizes with confirmatory seeds or after reading any confirmatory result",
            "dropping non-finite runs, seeds, families, operators, or anchor weights",
            "pooling with the acoustic results",
        ],
        "torch_num_threads": 1,
        "output_contract": {
            "root": "code/ai_damas_project_v2/outputs/projective_operator_swap_control_v1",
            "development_lock": "evidence/projective_operator_swap_development_lock.json",
            "strict_compact": "evidence/projective_operator_swap_control_compact.json",
            "rendered_tables": [
                "paper/tables/projective_operator_swap_control.tex",
                "arxiv_report/tables/projective_operator_swap_control.tex",
            ],
        },
        "estimated_resources": {
            "development": "three one-thread CPU processes; each evaluates two operators x two anchor weights x thirteen step sizes x two coordinates on four-observation streams",
            "confirmation": "eight one-thread CPU processes; each evaluates two operators x two anchor weights x two coordinates on eight-observation streams with per-update records",
            "concurrency_rule": "no more than four concurrent processes of this study; verify memory headroom before adding more",
        },
        "implementation_files": [],
        "formal_execution_authorized": False,
        "reviewed_candidate": None,
        "results_absent_at_freeze": None,
    }


def freeze(candidate_path: Path, out: Path) -> dict:
    if out.exists():
        raise FileExistsError(f"refusing to overwrite frozen protocol: {out}")
    candidate, candidate_sha = runner.load_json_snapshot(candidate_path)
    runner.validate_protocol(candidate, allow_draft=True)
    if candidate["status"] != "draft_unexecuted":
        raise ValueError("the source must be the non-executing candidate")
    frozen = copy.deepcopy(candidate)
    frozen["status"] = "frozen_before_development"
    frozen["formal_execution_authorized"] = True
    frozen["reviewed_candidate"] = {
        "path": runner.CANDIDATE_PROTOCOL_PATH,
        "sha256": candidate_sha,
        "bytes": int(candidate_path.stat().st_size),
        "allowed_changed_fields": ["status", "formal_execution_authorized", "reviewed_candidate", "implementation_files", "results_absent_at_freeze"],
    }
    frozen["implementation_files"] = runner.implementation_manifest()
    paths = runner.canonical_paths(frozen)
    frozen["results_absent_at_freeze"] = {
        "checked_path": str(frozen["output_contract"]["root"]),
        "path_existed": paths["root"].exists(),
        "development_lock_existed": paths["development_lock"].exists(),
        "strict_compact_existed": paths["strict_compact"].exists(),
    }
    if any(frozen["results_absent_at_freeze"][key] for key in ("path_existed", "development_lock_existed", "strict_compact_existed")):
        raise FileExistsError("results, lock, or compact already exist; refusing to freeze")
    runner.validate_protocol(frozen, allow_draft=False)
    if runner.sha256_file(candidate_path) != candidate_sha:
        raise RuntimeError("candidate changed during freeze")
    out.write_text(json.dumps(frozen, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    stored, stored_sha = runner.load_json_snapshot(out)
    runner.validate_protocol(stored, allow_draft=False)
    if stored != frozen:
        raise RuntimeError("stored frozen protocol differs from the reviewed transition")
    print(out)
    print(stored_sha)
    return stored


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write-candidate", action="store_true")
    parser.add_argument("--freeze", action="store_true")
    parser.add_argument("--candidate", type=Path, default=PACKAGE_ROOT / runner.CANDIDATE_PROTOCOL_PATH)
    parser.add_argument("--out", type=Path, default=PACKAGE_ROOT / runner.FROZEN_PROTOCOL_PATH)
    cli = parser.parse_args(argv)
    if cli.write_candidate:
        if cli.candidate.exists():
            raise FileExistsError(f"candidate already exists: {cli.candidate}")
        candidate = build_candidate()
        runner.validate_protocol(candidate, allow_draft=True)
        cli.candidate.write_text(json.dumps(candidate, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
        print(cli.candidate)
        print(runner.sha256_file(cli.candidate))
    if cli.freeze:
        freeze(cli.candidate, cli.out)
    if not cli.write_candidate and not cli.freeze:
        parser.error("choose --write-candidate and/or --freeze")


if __name__ == "__main__":
    main()
