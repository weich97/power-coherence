#!/usr/bin/env python
"""Lock SGD tuning or aggregate the projective optimizer-budget control."""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
PACKAGE_ROOT = ROOT.parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import run_projective_optimizer_budget_control as runner  # noqa: E402


REPRESENTATIONS = runner.REPRESENTATIONS
OPTIMIZERS = runner.OPTIMIZERS
T_CRITICAL_95 = {
    7: 2.3646242510102993,
}


def load_json(path: Path) -> tuple[dict[str, Any], str]:
    return runner.load_json_snapshot(path)


def mean_ci(values: Iterable[float]) -> dict[str, Any]:
    array = np.asarray(list(values), dtype=np.float64)
    if array.ndim != 1 or array.size != 8 or not np.all(np.isfinite(array)):
        raise ValueError("confirmatory inference requires eight finite seed values")
    mean = float(np.mean(array))
    standard_error = float(np.std(array, ddof=1) / math.sqrt(array.size))
    half = T_CRITICAL_95[array.size - 1] * standard_error
    return {
        "values": [float(value) for value in array],
        "mean": mean,
        "ci95": [mean - half, mean + half],
        "wins": int(np.sum(array > 0.0)),
        "ties": int(np.sum(array == 0.0)),
        "exact_two_sided_sign_flip_p": exact_sign_flip_p(array),
    }


def exact_sign_flip_p(values: np.ndarray) -> float:
    observed = abs(float(np.mean(values)))
    exceed = 0
    total = 2 ** int(values.size)
    for signs in itertools.product((-1.0, 1.0), repeat=int(values.size)):
        statistic = abs(float(np.mean(values * np.asarray(signs))))
        if statistic >= observed - 1e-15:
            exceed += 1
    return float(exceed / total)


def _validate_result(
    result: dict[str, Any], *, phase: str, seed: int, protocol_sha: str, lock_sha: str | None
) -> None:
    if result.get("experiment") != "projective_optimizer_budget_control":
        raise ValueError("unexpected experiment")
    if result.get("phase") != phase or int(result.get("seed", -1)) != int(seed):
        raise ValueError("phase/seed mismatch")
    if result.get("protocol_sha256") != protocol_sha:
        raise ValueError("protocol hash mismatch")
    if result.get("source_family_oracle_used") is not False:
        raise ValueError("source-family oracle flag changed")
    if phase == "confirm" and result.get("development_lock_sha256") != lock_sha:
        raise ValueError("development lock hash mismatch")
    if int(result.get("shared_parameter_count", -1)) != 43397:
        raise ValueError("parameter count mismatch")
    if not runner.recursive_finite(result):
        raise FloatingPointError("result contains NaN or infinity")


def lock_development(
    protocol: dict[str, Any], protocol_sha: str, result_paths: list[Path]
) -> dict[str, Any]:
    expected_seeds = [int(value) for value in protocol["development"]["seeds"]]
    if len(result_paths) != len(expected_seeds):
        raise ValueError("development result count mismatch")
    by_seed: dict[int, tuple[dict[str, Any], str, Path]] = {}
    for path in result_paths:
        result, digest = load_json(path)
        seed = int(result.get("seed", -1))
        if seed in by_seed:
            raise ValueError(f"duplicate development seed: {seed}")
        _validate_result(result, phase="develop", seed=seed, protocol_sha=protocol_sha, lock_sha=None)
        by_seed[seed] = (result, digest, path)
    if sorted(by_seed) != sorted(expected_seeds):
        raise ValueError("development seed set mismatch")
    candidates = [
        float(value) for value in protocol["development"]["sgd_step_size_candidates"]
    ]
    selection_update = int(protocol["development"]["selection_update"])
    values: dict[str, dict[float, list[float]]] = {
        representation: {candidate: [] for candidate in candidates}
        for representation in REPRESENTATIONS
    }
    for seed in expected_seeds:
        result = by_seed[seed][0]
        if len(result["streams"]) != 1:
            raise ValueError("development run must contain exactly one stream")
        stream = next(iter(result["streams"].values()))
        for row in stream["rows"]:
            if row["optimizer"] != "sgd":
                raise ValueError("development results must contain SGD only")
            representation = str(row["representation"])
            step_size = float(row["step_size"])
            trajectory = row["trajectory"]
            if [int(endpoint["updates"]) for endpoint in trajectory] != [0, selection_update]:
                raise ValueError("development trajectory endpoints changed")
            terminal = trajectory[-1]
            if int(terminal["gradient_evaluations"]) != selection_update:
                raise ValueError("development gradient accounting mismatch")
            values[representation][step_size].append(float(terminal["objective"]))
    expected_per_candidate = len(expected_seeds) * len(base_origins(protocol)) * len(
        protocol["source_families"]
    )
    summaries: dict[str, Any] = {}
    selected: dict[str, float] = {}
    for representation in REPRESENTATIONS:
        candidate_means = {}
        for candidate in candidates:
            rows = values[representation][candidate]
            if len(rows) != expected_per_candidate:
                raise ValueError(
                    f"{representation}/{candidate:g}: expected {expected_per_candidate} rows, "
                    f"found {len(rows)}"
                )
            candidate_means[f"{candidate:g}"] = float(np.mean(rows))
        winner = min(candidates, key=lambda value: (candidate_means[f"{value:g}"], value))
        if winner in (candidates[0], candidates[-1]):
            raise RuntimeError(
                f"{representation} selected the SGD grid boundary {winner:g}; "
                "freeze a wider development protocol before confirmation"
            )
        selected[representation] = float(winner)
        summaries[representation] = {
            "candidate_terminal_objective_mean": candidate_means,
            "selected": float(winner),
            "observation_count_per_candidate": expected_per_candidate,
        }
    return {
        "schema_version": 1,
        "status": "locked_before_confirmatory_results",
        "paper_evidence_eligible": False,
        "protocol_sha256": protocol_sha,
        "selection_rule": protocol["development"]["selection_rule"],
        "selection_update": selection_update,
        "tuning_seeds": expected_seeds,
        "sgd_step_size_candidates": candidates,
        "selected_sgd_step_size": selected,
        "selection_summary": summaries,
        "input_results": [
            {
                "seed": seed,
                "sha256": by_seed[seed][1],
                "bytes": by_seed[seed][2].stat().st_size,
            }
            for seed in expected_seeds
        ],
        "confirmatory_results_absent_when_locked": True,
    }


def base_origins(protocol: dict[str, Any]) -> list[str]:
    return [str(value) for value in protocol["comparison_contract"]["origins"]]


def _trajectory_index(row: dict[str, Any]) -> dict[int, dict[str, Any]]:
    indexed = {int(endpoint["updates"]): endpoint for endpoint in row["trajectory"]}
    if len(indexed) != len(row["trajectory"]):
        raise ValueError("trajectory contains duplicate updates")
    if sorted(indexed) != list(range(max(indexed) + 1)):
        raise ValueError("confirmatory trajectory is not contiguous")
    for update, endpoint in indexed.items():
        if int(endpoint["gradient_evaluations"]) != update:
            raise ValueError("gradient-evaluation accounting mismatch")
        if update and float(endpoint["elapsed_seconds"]) <= float(indexed[update - 1]["elapsed_seconds"]):
            raise ValueError("trajectory clock is not strictly increasing")
    return indexed


def _closest_endpoint(indexed: dict[int, dict[str, Any]], target: float) -> dict[str, Any]:
    if not float(indexed[0]["elapsed_seconds"]) <= target <= float(
        indexed[max(indexed)]["elapsed_seconds"]
    ):
        raise ValueError("trajectory does not bracket the equal-time target")
    return min(
        indexed.values(),
        key=lambda endpoint: (abs(float(endpoint["elapsed_seconds"]) - target), int(endpoint["updates"])),
    )


def _paired_rows(result: dict[str, Any]) -> dict[tuple[str, str, str, str, str], dict[str, Any]]:
    paired = {}
    for stream_name, stream in result["streams"].items():
        for row in stream["rows"]:
            key = (
                str(stream_name),
                str(row["origin"]),
                str(row["case"]),
                str(row["optimizer"]),
                str(row["representation"]),
            )
            if key in paired:
                raise ValueError(f"duplicate confirmatory row: {key}")
            paired[key] = row
    return paired


def aggregate_confirmatory(
    protocol: dict[str, Any],
    protocol_sha: str,
    lock: dict[str, Any],
    lock_sha: str,
    result_paths: list[Path],
    timing_result_paths: list[Path],
) -> dict[str, Any]:
    expected_seeds = [int(value) for value in protocol["confirmatory_seeds"]]
    if len(result_paths) != len(expected_seeds):
        raise ValueError("confirmatory result count mismatch")
    by_seed: dict[int, tuple[dict[str, Any], str, Path]] = {}
    for path in result_paths:
        result, digest = load_json(path)
        seed = int(result.get("seed", -1))
        if seed in by_seed:
            raise ValueError(f"duplicate confirmatory seed: {seed}")
        _validate_result(
            result, phase="confirm", seed=seed, protocol_sha=protocol_sha, lock_sha=lock_sha
        )
        by_seed[seed] = (result, digest, path)
    if sorted(by_seed) != sorted(expected_seeds):
        raise ValueError("confirmatory seed set mismatch")
    if len(timing_result_paths) != len(expected_seeds):
        raise ValueError("timing-replay result count mismatch")
    timing_by_seed: dict[int, tuple[dict[str, Any], str, Path]] = {}
    for path in timing_result_paths:
        result, digest = load_json(path)
        seed = int(result.get("seed", -1))
        if seed in timing_by_seed:
            raise ValueError(f"duplicate timing-replay seed: {seed}")
        _validate_result(
            result, phase="timing", seed=seed, protocol_sha=protocol_sha, lock_sha=lock_sha
        )
        if result.get("trained_state_cache_sha256") != by_seed[seed][0].get(
            "trained_state_cache_sha256"
        ):
            raise ValueError("timing replay did not use the confirmatory trained state")
        timing_by_seed[seed] = (result, digest, path)
    if sorted(timing_by_seed) != sorted(expected_seeds):
        raise ValueError("timing-replay seed set mismatch")
    budgets = [int(value) for value in protocol["comparison_contract"]["update_budgets"]]
    expected_pairs_per_seed = (
        len(protocol["confirmatory_streams"])
        * len(base_origins(protocol))
        * len(protocol["source_families"])
    )
    fixed_rows: list[dict[str, Any]] = []
    equal_time_rows: list[dict[str, Any]] = []
    maximum_initial_errors = defaultdict(float)
    for seed in expected_seeds:
        result = by_seed[seed][0]
        paired = _paired_rows(result)
        timing_paired = _paired_rows(timing_by_seed[seed][0])
        for stream in result["streams"].values():
            for key, value in stream["maximum_initial_errors"].items():
                maximum_initial_errors[key] = max(maximum_initial_errors[key], float(value))
        for optimizer in OPTIMIZERS:
            for budget in budgets:
                objectives = {representation: [] for representation in REPRESENTATIONS}
                shapes = {representation: [] for representation in REPRESENTATIONS}
                fps = {representation: [] for representation in REPRESENTATIONS}
                for stream in [str(item["name"]) for item in protocol["confirmatory_streams"]]:
                    for origin in base_origins(protocol):
                        for case in protocol["source_families"]:
                            for representation in REPRESENTATIONS:
                                row = paired[(stream, origin, case, optimizer, representation)]
                                endpoint = _trajectory_index(row)[budget]
                                objectives[representation].append(float(endpoint["objective"]))
                                shapes[representation].append(float(endpoint["shape_l1"]))
                                fps[representation].append(float(endpoint["fp_m20"]))
                if any(len(values) != expected_pairs_per_seed for values in objectives.values()):
                    raise ValueError("fixed-budget pair count mismatch")
                fixed_rows.append(
                    {
                        "seed": seed,
                        "optimizer": optimizer,
                        "updates": budget,
                        "gradient_evaluations": budget,
                        "legacy_objective": float(np.mean(objectives["legacy"])),
                        "power_coherence_objective": float(np.mean(objectives["power_coherence"])),
                        "legacy_shape_l1": float(np.mean(shapes["legacy"])),
                        "power_coherence_shape_l1": float(np.mean(shapes["power_coherence"])),
                        "legacy_fp_m20": float(np.mean(fps["legacy"])),
                        "power_coherence_fp_m20": float(np.mean(fps["power_coherence"])),
                    }
                )
        # The formal equal-wall-clock endpoint is predeclared for Adam only.
        equal_objectives = {representation: [] for representation in REPRESENTATIONS}
        selected_updates = {representation: [] for representation in REPRESENTATIONS}
        elapsed = {representation: [] for representation in REPRESENTATIONS}
        targets = []
        slacks = []
        for stream in [str(item["name"]) for item in protocol["confirmatory_streams"]]:
            for origin in base_origins(protocol):
                for case in protocol["source_families"]:
                    indexed = {
                        representation: _trajectory_index(
                            timing_paired[(stream, origin, case, "adam", representation)]
                        )
                        for representation in REPRESENTATIONS
                    }
                    time80 = {
                        representation: float(indexed[representation][80]["elapsed_seconds"])
                        for representation in REPRESENTATIONS
                    }
                    target = math.sqrt(time80["legacy"] * time80["power_coherence"])
                    targets.append(target)
                    for representation in REPRESENTATIONS:
                        endpoint = _closest_endpoint(indexed[representation], target)
                        equal_objectives[representation].append(float(endpoint["objective"]))
                        selected_updates[representation].append(int(endpoint["updates"]))
                        elapsed[representation].append(float(endpoint["elapsed_seconds"]))
                        slacks.append(abs(float(endpoint["elapsed_seconds"]) - target) / target)
        if any(len(values) != expected_pairs_per_seed for values in equal_objectives.values()):
            raise ValueError("equal-time pair count mismatch")
        equal_time_rows.append(
            {
                "seed": seed,
                "optimizer": "adam",
                "target_seconds_mean": float(np.mean(targets)),
                "legacy_elapsed_seconds_mean": float(np.mean(elapsed["legacy"])),
                "power_coherence_elapsed_seconds_mean": float(np.mean(elapsed["power_coherence"])),
                "legacy_gradient_evaluations_mean": float(np.mean(selected_updates["legacy"])),
                "power_coherence_gradient_evaluations_mean": float(
                    np.mean(selected_updates["power_coherence"])
                ),
                "legacy_objective": float(np.mean(equal_objectives["legacy"])),
                "power_coherence_objective": float(np.mean(equal_objectives["power_coherence"])),
                "maximum_relative_timing_slack": float(max(slacks)),
            }
        )
        if equal_time_rows[-1]["maximum_relative_timing_slack"] > float(
            protocol["timing_replay"]["maximum_relative_endpoint_slack"]
        ):
            raise RuntimeError("equal-time endpoint slack exceeded the frozen tolerance")
    fixed_summary = []
    for optimizer in OPTIMIZERS:
        for budget in budgets:
            rows = [
                row
                for row in fixed_rows
                if row["optimizer"] == optimizer and int(row["updates"]) == budget
            ]
            if len(rows) != 8:
                raise ValueError("fixed-budget seed count mismatch")
            relative = [
                (row["legacy_objective"] - row["power_coherence_objective"])
                / row["legacy_objective"]
                for row in rows
            ]
            fixed_summary.append(
                {
                    "optimizer": optimizer,
                    "updates": budget,
                    "gradient_evaluations": budget,
                    "legacy_objective_mean": float(
                        np.mean([row["legacy_objective"] for row in rows])
                    ),
                    "power_coherence_objective_mean": float(
                        np.mean([row["power_coherence_objective"] for row in rows])
                    ),
                    "relative_objective_reduction": mean_ci(relative),
                    "legacy_shape_l1_mean": float(
                        np.mean([row["legacy_shape_l1"] for row in rows])
                    ),
                    "power_coherence_shape_l1_mean": float(
                        np.mean([row["power_coherence_shape_l1"] for row in rows])
                    ),
                    "legacy_fp_m20_mean": float(
                        np.mean([row["legacy_fp_m20"] for row in rows])
                    ),
                    "power_coherence_fp_m20_mean": float(
                        np.mean([row["power_coherence_fp_m20"] for row in rows])
                    ),
                }
            )
    equal_relative = [
        (row["legacy_objective"] - row["power_coherence_objective"])
        / row["legacy_objective"]
        for row in equal_time_rows
    ]
    equal_summary = {
        "optimizer": "adam",
        "selection_rule": protocol["comparison_contract"]["equal_wall_clock_rule"],
        "timing_scope": protocol["comparison_contract"]["timing_scope"],
        "legacy_objective_mean": float(
            np.mean([row["legacy_objective"] for row in equal_time_rows])
        ),
        "power_coherence_objective_mean": float(
            np.mean([row["power_coherence_objective"] for row in equal_time_rows])
        ),
        "relative_objective_reduction": mean_ci(equal_relative),
        "target_seconds_mean": float(
            np.mean([row["target_seconds_mean"] for row in equal_time_rows])
        ),
        "legacy_gradient_evaluations_mean": float(
            np.mean([row["legacy_gradient_evaluations_mean"] for row in equal_time_rows])
        ),
        "power_coherence_gradient_evaluations_mean": float(
            np.mean(
                [row["power_coherence_gradient_evaluations_mean"] for row in equal_time_rows]
            )
        ),
        "maximum_relative_timing_slack": float(
            max(row["maximum_relative_timing_slack"] for row in equal_time_rows)
        ),
    }
    return {
        "schema_version": 1,
        "experiment": "projective_optimizer_budget_control_aggregate",
        "paper_evidence_eligible": True,
        "protocol_sha256": protocol_sha,
        "development_lock_sha256": lock_sha,
        "source_family_oracle_used": False,
        "projective_equivalence": runner.projective_equivalence_metadata(),
        "same_s0_and_anchor_tolerances_enforced": True,
        "maximum_initial_errors": dict(maximum_initial_errors),
        "confirmatory_seeds": expected_seeds,
        "source_families": protocol["source_families"],
        "optimizer_step_sizes": {
            "adam": protocol["adam_lock"]["selected_step_size"],
            "sgd": lock["selected_sgd_step_size"],
        },
        "fixed_update_summary": fixed_summary,
        "equal_wall_clock_summary": equal_summary,
        "fixed_update_per_seed": fixed_rows,
        "equal_wall_clock_per_seed": equal_time_rows,
        "input_results": [
            {"seed": seed, "sha256": by_seed[seed][1], "bytes": by_seed[seed][2].stat().st_size}
            for seed in expected_seeds
        ],
        "timing_replay_results": [
            {
                "seed": seed,
                "sha256": timing_by_seed[seed][1],
                "bytes": timing_by_seed[seed][2].stat().st_size,
                "trained_state_cache_sha256": timing_by_seed[seed][0][
                    "trained_state_cache_sha256"
                ],
            }
            for seed in expected_seeds
        ],
    }


def render_table(aggregate: dict[str, Any]) -> str:
    lines = [
        r"\begin{tabular}{llrrrr}",
        r"\toprule",
        r"Optimizer & Updates & Conventional & Power--coherence & Rel. $\Delta$ (\%) & 95\% CI (\%) \\",
        r"\midrule",
    ]
    for row in aggregate["fixed_update_summary"]:
        inference = row["relative_objective_reduction"]
        lines.append(
            f"{str(row['optimizer']).upper()} & {int(row['updates'])} & "
            f"{float(row['legacy_objective_mean']):.4f} & "
            f"{float(row['power_coherence_objective_mean']):.4f} & "
            f"{100.0 * float(inference['mean']):+.1f} & "
            f"[{100.0 * float(inference['ci95'][0]):+.1f}, "
            f"{100.0 * float(inference['ci95'][1]):+.1f}] \\\\"
        )
    equal = aggregate["equal_wall_clock_summary"]
    inference = equal["relative_objective_reduction"]
    lines.extend(
        [
            r"\midrule",
            "Adam & equal time & "
            f"{float(equal['legacy_objective_mean']):.4f} & "
            f"{float(equal['power_coherence_objective_mean']):.4f} & "
            f"{100.0 * float(inference['mean']):+.1f} & "
            f"[{100.0 * float(inference['ci95'][0]):+.1f}, "
            f"{100.0 * float(inference['ci95'][1]):+.1f}] \\\\",
            r"\bottomrule",
            r"\end{tabular}",
            "",
        ]
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=["develop", "confirm"], required=True)
    parser.add_argument(
        "--protocol",
        type=Path,
        default=PACKAGE_ROOT / "evidence" / "projective_optimizer_budget_protocol.json",
    )
    parser.add_argument("--development-lock", type=Path)
    parser.add_argument("--timing-results", nargs="+", type=Path)
    parser.add_argument("--results", nargs="+", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--table-out", type=Path)
    cli = parser.parse_args(argv)

    protocol, protocol_sha = load_json(cli.protocol)
    runner.validate_protocol(protocol, allow_draft=False)
    if cli.out.exists():
        raise FileExistsError(f"refusing to overwrite {cli.out}")
    if cli.phase == "develop":
        if (
            cli.development_lock is not None
            or cli.table_out is not None
            or cli.timing_results is not None
        ):
            raise ValueError("development aggregation does not accept lock/table arguments")
        payload = lock_development(protocol, protocol_sha, cli.results)
    else:
        if cli.development_lock is None:
            raise ValueError("confirm aggregation requires --development-lock")
        if cli.timing_results is None:
            raise ValueError("confirm aggregation requires --timing-results")
        lock, lock_sha = load_json(cli.development_lock)
        if lock.get("protocol_sha256") != protocol_sha:
            raise ValueError("development lock belongs to another protocol")
        payload = aggregate_confirmatory(
            protocol, protocol_sha, lock, lock_sha, cli.results, cli.timing_results
        )
    if not runner.recursive_finite(payload):
        raise FloatingPointError("aggregate contains NaN or infinity")
    cli.out.parent.mkdir(parents=True, exist_ok=True)
    cli.out.write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    if cli.table_out is not None:
        cli.table_out.parent.mkdir(parents=True, exist_ok=True)
        cli.table_out.write_text(render_table(payload), encoding="utf-8", newline="\n")
    print(cli.out)
    return payload


if __name__ == "__main__":
    main()
