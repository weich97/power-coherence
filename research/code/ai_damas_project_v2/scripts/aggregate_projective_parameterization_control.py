#!/usr/bin/env python
"""Strictly aggregate the locked same-S0 coordinate comparison."""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
SCRIPTS = ROOT / "scripts"
for search_path in (SRC, SCRIPTS):
    if str(search_path) not in sys.path:
        sys.path.insert(0, str(search_path))

import lock_projective_parameterization_tuning as tuning  # noqa: E402
from aero_loc_ml.projective_covariance_control import projective_equivalence_metadata  # noqa: E402


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def exact_sign_flip_paired(differences: list[float]) -> float:
    values = np.asarray(differences, dtype=np.float64)
    observed = abs(float(np.mean(values)))
    absolute = np.abs(values)
    randomized = [
        abs(float(np.mean(absolute * np.asarray(signs, dtype=np.float64))))
        for signs in itertools.product((-1.0, 1.0), repeat=len(values))
    ]
    return float(np.mean(np.asarray(randomized) >= observed - 1e-15))


def paired_summary(legacy: list[float], separated: list[float]) -> dict[str, Any]:
    if len(legacy) != len(separated) or len(legacy) != 8:
        raise ValueError("paired summary requires exactly eight matched seeds")
    differences = np.asarray(legacy, dtype=np.float64) - np.asarray(separated, dtype=np.float64)
    mean = float(np.mean(differences))
    t_critical = 2.364624251
    half_width = t_critical * float(np.std(differences, ddof=1)) / math.sqrt(8.0)
    return {
        "legacy_mean": float(np.mean(legacy)),
        "power_coherence_mean": float(np.mean(separated)),
        "mean_difference_legacy_minus_power_coherence": mean,
        "relative_improvement": float(mean / max(float(np.mean(legacy)), 1e-12)),
        "paired_t_ci95": [float(mean - half_width), float(mean + half_width)],
        "power_coherence_wins": int(np.sum(differences > 0.0)),
        "seed_count": 8,
        "exact_two_sided_sign_flip_p": exact_sign_flip_paired(differences.tolist()),
        "per_seed_differences": differences.tolist(),
    }


def primary_relative_summary(
    legacy: list[float], separated: list[float], *, equivalence_margin: float
) -> dict[str, Any]:
    if len(legacy) != 8 or len(separated) != 8:
        raise ValueError("primary summary requires exactly eight matched seeds")
    legacy_values = np.asarray(legacy, dtype=np.float64)
    separated_values = np.asarray(separated, dtype=np.float64)
    if np.any(~np.isfinite(legacy_values)) or np.any(~np.isfinite(separated_values)):
        raise ValueError("primary summary contains non-finite values")
    if np.any(legacy_values <= 0.0):
        raise ValueError("primary legacy objective must be positive")
    relative = (legacy_values - separated_values) / legacy_values
    mean = float(np.mean(relative))
    t_critical = 2.364624251
    half_width = t_critical * float(np.std(relative, ddof=1)) / math.sqrt(8.0)
    interval = [float(mean - half_width), float(mean + half_width)]
    margin = float(equivalence_margin)
    if not math.isfinite(margin) or not 0.0 < margin < 1.0:
        raise ValueError("invalid practical-equivalence margin")
    if interval[0] > margin:
        decision = "power_coherence_advantage_exceeds_margin"
    elif interval[1] < -margin:
        decision = "legacy_advantage_exceeds_margin"
    elif interval[0] >= -margin and interval[1] <= margin:
        decision = "practical_equivalence"
    else:
        decision = "inconclusive_relative_to_margin"
    detectable_direction = (
        "power_coherence_lower"
        if interval[0] > 0.0
        else "legacy_lower"
        if interval[1] < 0.0
        else "not_detected"
    )
    return {
        "endpoint": "terminal_common_objective",
        "estimand": "seed-wise (legacy-power_coherence)/legacy after equal averaging over 2 origins x 2 geometries",
        "legacy_seed_mean_objective": legacy_values.tolist(),
        "power_coherence_seed_mean_objective": separated_values.tolist(),
        "per_seed_relative_difference": relative.tolist(),
        "mean_relative_difference": mean,
        "paired_t_ci95": interval,
        "exact_two_sided_sign_flip_p": exact_sign_flip_paired(relative.tolist()),
        "practical_equivalence_margin": margin,
        "decision": decision,
        "detectable_direction_relative_to_zero": detectable_direction,
    }


def validate_curvature(
    rows: list[dict[str, Any]],
    families: list[str],
    contract: dict[str, Any],
    label: str,
) -> None:
    tuning.validate_curvature_rows(rows, families, contract, label)


def validate_confirmatory_result(
    result: dict[str, Any],
    protocol: dict[str, Any],
    protocol_sha: str,
    lock: dict[str, Any],
    lock_sha: str,
    seed: int,
) -> None:
    if result.get("phase") != "confirm" or int(result.get("seed", -1)) != int(seed):
        raise ValueError(f"seed {seed}: phase/seed mismatch")
    if result.get("paper_evidence_eligible") is not False:
        raise ValueError(f"seed {seed}: individual results must remain ineligible")
    if result.get("source_family_oracle_used") is not False:
        raise ValueError(f"seed {seed}: source-family oracle is forbidden")
    if str(result.get("protocol_sha256")) != protocol_sha:
        raise ValueError(f"seed {seed}: protocol hash mismatch")
    if str(result.get("tuning_lock_sha256")) != lock_sha:
        raise ValueError(f"seed {seed}: tuning-lock hash mismatch")
    if result.get("projective_equivalence") != projective_equivalence_metadata():
        raise ValueError(f"seed {seed}: projective-equivalence metadata mismatch")
    if tuning.validate_runtime_versions(result, f"seed {seed}") != lock.get("runtime_versions"):
        raise ValueError(f"seed {seed}: runtime versions differ from the tuning lock")
    contract = protocol["comparison_contract"]
    origins = [str(value) for value in contract["origins"]]
    representations = [str(value) for value in contract["representations"]]
    families = [str(value) for value in protocol["source_families"]]
    for representation in representations:
        expected = [float(lock["selected_step_size"][representation])]
        actual = [float(value) for value in result["step_sizes"][representation]]
        if actual != expected:
            raise ValueError(f"seed {seed}/{representation}: locked step size mismatch")
    if set(result["training"]) != set(origins):
        raise ValueError(f"seed {seed}: training origin set mismatch")
    if len({row["initial_state_sha256"] for row in result["training"].values()}) != 1:
        raise ValueError(f"seed {seed}: origin networks did not share initial weights")
    if len({int(row["parameter_count"]) for row in result["training"].values()}) != 1:
        raise ValueError(f"seed {seed}: unequal parameter count")

    expected_streams = {
        str(stream["name"]): stream for stream in protocol["confirmatory_streams"]
    }
    if set(result["streams"]) != set(expected_streams):
        raise ValueError(f"seed {seed}: confirmatory stream set mismatch")
    for stream_name, stream_contract in expected_streams.items():
        stream = result["streams"][stream_name]
        if str(stream["geometry"]) != str(stream_contract["geometry"]):
            raise ValueError(f"seed {seed}/{stream_name}: geometry mismatch")
        if int(stream["eval_seed_shift"]) != int(stream_contract["eval_seed_shift"]):
            raise ValueError(f"seed {seed}/{stream_name}: shift mismatch")
        if int(stream["eval_per_case"]) != int(stream_contract["eval_per_case"]):
            raise ValueError(f"seed {seed}/{stream_name}: sample-count mismatch")
        tuning.bounded_error(
            stream["maximum_initial_covariance_error"],
            contract["maximum_initial_covariance_error"],
            f"seed {seed}/{stream_name}/same-S0",
        )
        tuning.bounded_error(
            stream["maximum_initial_anchor_error"],
            contract["maximum_initial_anchor_error"],
            f"seed {seed}/{stream_name}/same-anchor",
        )
        tuning.bounded_error(
            stream["maximum_initial_csm_error"],
            contract["maximum_initial_csm_error"],
            f"seed {seed}/{stream_name}/same-initial-CSM",
        )
        tuning.bounded_error(
            stream["maximum_initial_objective_error"],
            contract["maximum_initial_objective_error"],
            f"seed {seed}/{stream_name}/same-initial-objective",
        )
        if set(stream["arms"]) != set(origins):
            raise ValueError(f"seed {seed}/{stream_name}: origin set mismatch")
        if set(stream["empirical_directional_curvature"]) != set(origins):
            raise ValueError(f"seed {seed}/{stream_name}: curvature origin set mismatch")
        for origin in origins:
            if set(stream["arms"][origin]) != set(representations):
                raise ValueError(f"seed {seed}/{stream_name}/{origin}: representation set mismatch")
            if set(stream["empirical_directional_curvature"][origin]) != set(representations):
                raise ValueError(f"seed {seed}/{stream_name}/{origin}: curvature arm mismatch")
            for representation in representations:
                key = f"{float(lock['selected_step_size'][representation]):g}"
                candidate_rows = stream["arms"][origin][representation]
                if set(candidate_rows) != {key}:
                    raise ValueError(
                        f"seed {seed}/{stream_name}/{origin}/{representation}: unexpected step-size rows"
                    )
                rows = candidate_rows[key]
                if sorted(str(row["case"]) for row in rows) != sorted(families):
                    raise ValueError(
                        f"seed {seed}/{stream_name}/{origin}/{representation}: family set mismatch"
                    )
                for row in rows:
                    label = f"{seed}/{stream_name}/{origin}/{representation}/{row['case']}"
                    tuning.validate_trajectory(row["trajectory"], int(contract["steps"]), label)
                    for metric in ("shape_l1", "fp_m20", "csm_error", "runtime_seconds"):
                        tuning.finite(row[metric], f"{label}/{metric}")
                validate_curvature(
                    stream["empirical_directional_curvature"][origin][representation],
                    families,
                    contract,
                    f"{seed}/{stream_name}/{origin}/{representation}",
                )


def mean_rows(rows: list[dict[str, Any]]) -> dict[str, float]:
    return {
        "terminal_shape_l1": float(np.mean([float(row["shape_l1"]) for row in rows])),
        "terminal_fp_m20": float(np.mean([float(row["fp_m20"]) for row in rows])),
        "terminal_best_scaled_csm_error": float(
            np.mean([float(row["csm_error"]) for row in rows])
        ),
        "terminal_common_objective": float(
            np.mean([float(row["trajectory"][-1]["objective"]) for row in rows])
        ),
        "runtime_seconds": float(np.mean([float(row["runtime_seconds"]) for row in rows])),
    }


def validate_lock_against_tuning_results(
    protocol: dict[str, Any],
    protocol_sha: str,
    lock: dict[str, Any],
    tuning_results_root: Path,
) -> None:
    seeds = [int(value) for value in protocol["tuning"]["seeds"]]
    candidates = [float(value) for value in protocol["tuning"]["step_size_candidates"]]
    representations = [str(value) for value in protocol["comparison_contract"]["representations"]]
    locked_inputs = {int(row["seed"]): row for row in lock.get("input_results", [])}
    if set(locked_inputs) != set(seeds):
        raise ValueError("tuning lock input seed set mismatch")
    values = {
        representation: {candidate: [] for candidate in candidates}
        for representation in representations
    }
    for seed in seeds:
        path = tuning_results_root / f"seed_{seed}" / "result.json"
        if not path.is_file():
            raise FileNotFoundError(path)
        result, result_sha = tuning.load_json_snapshot(path)
        if result_sha != str(locked_inputs[seed]["sha256"]):
            raise ValueError(f"seed {seed}: tuning input hash differs from lock")
        collected = tuning.validate_tuning_result(
            result, protocol, protocol_sha, seed
        )
        for representation, rows in collected.items():
            for candidate, objective in rows:
                values[representation][candidate].append(objective)
    expected_count = (
        len(seeds)
        * len(protocol["tuning"]["streams"])
        * len(protocol["comparison_contract"]["origins"])
        * len(protocol["source_families"])
    )
    for representation in representations:
        means = {}
        for candidate in candidates:
            rows = values[representation][candidate]
            if len(rows) != expected_count:
                raise ValueError(
                    f"{representation}/{candidate:g}: tuning objective count mismatch"
                )
            means[f"{candidate:g}"] = float(np.mean(rows))
        winner = min(candidates, key=lambda value: (means[f"{value:g}"], value))
        if float(lock["selected_step_size"][representation]) != float(winner):
            raise ValueError(f"{representation}: tuning lock is not the frozen argmin")
        summary = lock.get("selection_summary", {}).get(representation, {})
        if int(summary.get("observation_count_per_candidate", -1)) != expected_count:
            raise ValueError(f"{representation}: tuning lock count summary mismatch")
        if float(summary.get("selected", float("nan"))) != float(winner):
            raise ValueError(f"{representation}: tuning lock selected summary mismatch")
        locked_means = summary.get("candidate_terminal_objective_mean", {})
        if set(locked_means) != set(means):
            raise ValueError(f"{representation}: tuning lock mean grid mismatch")
        for key, expected in means.items():
            actual = tuning.finite(locked_means[key], f"lock/{representation}/{key}/mean")
            if not math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-15):
                raise ValueError(f"{representation}/{key}: tuning lock mean mismatch")


def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--tuning-lock", type=Path, required=True)
    parser.add_argument("--tuning-results-root", type=Path, required=True)
    parser.add_argument("--results-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.out.exists():
        raise FileExistsError(f"refusing to overwrite aggregate: {args.out}")
    protocol, protocol_sha = tuning.load_json_snapshot(args.protocol)
    tuning.validate_protocol_contract(protocol)
    lock, lock_sha = tuning.load_json_snapshot(args.tuning_lock)
    if lock.get("status") != "locked_before_confirmatory_results":
        raise ValueError("tuning lock is invalid")
    if str(lock.get("protocol_sha256")) != protocol_sha:
        raise ValueError("tuning lock protocol hash mismatch")
    if lock.get("confirmatory_results_absent_when_locked") is not True:
        raise ValueError("tuning lock does not certify pre-confirmatory selection")
    if lock.get("projective_equivalence") != projective_equivalence_metadata():
        raise ValueError("tuning lock equivalence metadata mismatch")
    expected_tuning_seeds = [int(value) for value in protocol["tuning"]["seeds"]]
    expected_candidates = [float(value) for value in protocol["tuning"]["step_size_candidates"]]
    if [int(value) for value in lock.get("tuning_seeds", [])] != expected_tuning_seeds:
        raise ValueError("tuning lock seed set mismatch")
    if [float(value) for value in lock.get("step_size_candidates", [])] != expected_candidates:
        raise ValueError("tuning lock candidate grid mismatch")
    if str(lock.get("selection_rule")) != str(protocol["tuning"]["selection_rule"]):
        raise ValueError("tuning lock selection rule mismatch")
    representations = [str(value) for value in protocol["comparison_contract"]["representations"]]
    if set(lock.get("selected_step_size", {})) != set(representations):
        raise ValueError("tuning lock representation set mismatch")
    for representation in representations:
        selected = tuning.finite(
            lock["selected_step_size"][representation], f"lock/{representation}/step-size"
        )
        if selected not in expected_candidates:
            raise ValueError(f"tuning lock selected value is outside the grid: {representation}")
        if selected in (min(expected_candidates), max(expected_candidates)):
            raise ValueError(f"tuning lock selected a forbidden boundary value: {representation}")
    validate_lock_against_tuning_results(
        protocol, protocol_sha, lock, args.tuning_results_root
    )
    representations = [str(value) for value in protocol["comparison_contract"]["representations"]]
    if set(lock.get("selected_step_size", {})) != set(representations):
        raise ValueError("tuning lock representation set mismatch")

    seeds = [int(value) for value in protocol["seeds"]]
    discovered = {
        int(path.parent.name.removeprefix("seed_"))
        for path in args.results_root.glob("seed_*/result.json")
        if path.parent.name.removeprefix("seed_").isdigit()
    }
    if discovered != set(seeds):
        raise ValueError(f"confirmatory seed set mismatch: {sorted(discovered)}")
    results = []
    inputs = []
    for seed in seeds:
        path = args.results_root / f"seed_{seed}" / "result.json"
        result, result_sha = tuning.load_json_snapshot(path)
        validate_confirmatory_result(result, protocol, protocol_sha, lock, lock_sha, seed)
        results.append(result)
        inputs.append({"seed": seed, "path": str(path), "sha256": result_sha})

    origins = [str(value) for value in protocol["comparison_contract"]["origins"]]
    metrics = (
        "terminal_shape_l1",
        "terminal_fp_m20",
        "terminal_best_scaled_csm_error",
        "terminal_common_objective",
        "runtime_seconds",
    )
    stream_summaries: dict[str, Any] = {}
    for stream_contract in protocol["confirmatory_streams"]:
        stream_name = str(stream_contract["name"])
        origin_summaries = {}
        for origin in origins:
            per_seed: dict[str, dict[str, dict[str, float]]] = {}
            for result in results:
                seed_key = str(int(result["seed"]))
                per_seed[seed_key] = {}
                for representation in ("legacy", "power_coherence"):
                    key = f"{float(lock['selected_step_size'][representation]):g}"
                    rows = result["streams"][stream_name]["arms"][origin][representation][key]
                    per_seed[seed_key][representation] = mean_rows(rows)
            paired = {
                metric: paired_summary(
                    [per_seed[str(seed)]["legacy"][metric] for seed in seeds],
                    [per_seed[str(seed)]["power_coherence"][metric] for seed in seeds],
                )
                for metric in metrics
            }
            trajectory = {}
            curvature = {}
            for representation in ("legacy", "power_coherence"):
                key = f"{float(lock['selected_step_size'][representation]):g}"
                step_rows = []
                curvature_rows = []
                for result in results:
                    arm_rows = result["streams"][stream_name]["arms"][origin][representation][key]
                    step_rows.extend(row["trajectory"] for row in arm_rows)
                    curvature_rows.extend(
                        result["streams"][stream_name]["empirical_directional_curvature"][origin][representation]
                    )
                steps = int(protocol["comparison_contract"]["steps"])
                trajectory[representation] = [
                    {
                        "step": step,
                        "objective_mean": float(np.mean([rows[step]["objective"] for rows in step_rows])),
                        "power_gradient_norm_mean": float(
                            np.mean([rows[step]["power_gradient_norm"] for rows in step_rows])
                        ),
                        "factor_gradient_norm_mean": float(
                            np.mean([rows[step]["factor_gradient_norm"] for rows in step_rows])
                        ),
                    }
                    for step in range(steps + 1)
                ]
                curvature[representation] = {
                    "label": "aggregate radius-dependent curvature of the squared-CSM-plus-KL surrogate; not a Hessian condition number",
                    "case_seed_count": len(curvature_rows),
                    "radii": curvature_rows[0]["radii"],
                    "absolute_p10_mean": float(
                        np.mean([row["absolute_p10"] for row in curvature_rows])
                    ),
                    "absolute_median_mean": float(
                        np.mean([row["absolute_median"] for row in curvature_rows])
                    ),
                    "absolute_p90_mean": float(
                        np.mean([row["absolute_p90"] for row in curvature_rows])
                    ),
                    "absolute_p90_over_p10_median": float(
                        np.median([row["absolute_p90_over_p10"] for row in curvature_rows])
                    ),
                    "negative_fraction_mean": float(
                        np.mean([row["negative_fraction"] for row in curvature_rows])
                    ),
                    "median_relative_range_across_radii_median": float(
                        np.median(
                            [row["median_relative_range_across_radii"] for row in curvature_rows]
                        )
                    ),
                    "radius_summaries": [
                        {
                            "radius": float(curvature_rows[0]["radii"][radius_index]),
                            "absolute_median_mean": float(
                                np.mean(
                                    [
                                        row["radius_summaries"][radius_index]["absolute_median"]
                                        for row in curvature_rows
                                    ]
                                )
                            ),
                            "absolute_p90_mean": float(
                                np.mean(
                                    [
                                        row["radius_summaries"][radius_index]["absolute_p90"]
                                        for row in curvature_rows
                                    ]
                                )
                            ),
                        }
                        for radius_index in range(3)
                    ],
                }
            origin_summaries[origin] = {
                "per_seed": per_seed,
                "paired_statistics": paired,
                "trajectory": trajectory,
                "empirical_directional_curvature": curvature,
            }
        stream_summaries[stream_name] = {
            "geometry": str(stream_contract["geometry"]),
            "origins": origin_summaries,
        }

    primary_legacy = []
    primary_separated = []
    for seed in seeds:
        legacy_cells = []
        separated_cells = []
        for stream_contract in protocol["confirmatory_streams"]:
            stream_name = str(stream_contract["name"])
            for origin in origins:
                seed_row = stream_summaries[stream_name]["origins"][origin]["per_seed"][str(seed)]
                legacy_cells.append(seed_row["legacy"]["terminal_common_objective"])
                separated_cells.append(
                    seed_row["power_coherence"]["terminal_common_objective"]
                )
        if len(legacy_cells) != 4 or len(separated_cells) != 4:
            raise ValueError(f"seed {seed}: primary cell count mismatch")
        primary_legacy.append(float(np.mean(legacy_cells)))
        primary_separated.append(float(np.mean(separated_cells)))
    primary = primary_relative_summary(
        primary_legacy,
        primary_separated,
        equivalence_margin=float(
            protocol["reporting_contract"]["practical_equivalence_margin"]
        ),
    )

    aggregate = {
        "schema_version": 1,
        "experiment": "same_s0_projective_parameterization_control_aggregate",
        "paper_evidence_eligible": True,
        "strict_validation_passed": True,
        "protocol_sha256": protocol_sha,
        "tuning_lock_sha256": lock_sha,
        "selected_step_size": lock["selected_step_size"],
        "seeds": seeds,
        "source_family_oracle_used": False,
        "runtime_versions": lock["runtime_versions"],
        "same_s0_and_anchor_tolerances_enforced": True,
        "projective_equivalence": projective_equivalence_metadata(),
        "primary": primary,
        "input_results": inputs,
        "streams": stream_summaries,
    }
    if sha256_file(args.protocol) != protocol_sha or sha256_file(args.tuning_lock) != lock_sha:
        raise RuntimeError("protocol or tuning lock changed during aggregation")
    for item in inputs:
        if sha256_file(Path(item["path"])) != str(item["sha256"]):
            raise RuntimeError(f"confirmatory result changed during aggregation: {item['path']}")
    validate_lock_against_tuning_results(
        protocol, protocol_sha, lock, args.tuning_results_root
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(aggregate, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(args.out)
    return aggregate


if __name__ == "__main__":
    main()
