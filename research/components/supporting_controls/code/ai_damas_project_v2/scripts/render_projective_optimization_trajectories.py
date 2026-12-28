#!/usr/bin/env python
"""Package and render same-S0 optimization trajectories.

The released compact artifact retains the eight seed-wise trajectories after
equal averaging over six source classes and two initializer origins.  Plotting
statistics are recomputed from those seed-wise records, so the shaded intervals
remain independently reproducible without the large per-case result files.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import re
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import NullFormatter
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT.parent.parent
DEFAULT_PROTOCOL = PACKAGE / "evidence" / "projective_parameterization_control_protocol.json"
DEFAULT_SOURCE_AGGREGATE = (
    PACKAGE / "evidence" / "projective_parameterization_same_s0_compact.json"
)
DEFAULT_RESULTS_ROOT = ROOT / "outputs" / "projective_parameterization_control" / "confirmatory"
DEFAULT_COMPACT = PACKAGE / "evidence" / "projective_parameterization_trajectory_compact.json"
DEFAULT_OUT_BASE = (
    PACKAGE / "paper" / "figures" / "projective_parameterization_optimization_trajectories"
)

SEEDS = (17, 23, 41, 59, 83, 101, 131, 167)
ORIGINS = ("legacy_trained", "power_coherence_trained")
REPRESENTATIONS = ("legacy", "power_coherence")
GEOMETRY_STREAMS = {
    "circular": "fresh_same_s0_circular",
    "spiral": "fresh_same_s0_spiral",
}
GEOMETRY_TITLES = {"circular": "Circular array", "spiral": "Spiral array"}
TRAJECTORY_FIELDS = (
    "step",
    "objective",
    "csm",
    "anchor",
    "power_gradient_norm",
    "factor_gradient_norm",
)
CURVE_FIELDS = ("objective", "coordinate_gradient_norm")
T_CRITICAL_95_DF7 = 2.364624251
OBJECTIVE_DECOMPOSITION_TOLERANCE = 1.0e-6
NUMERIC_MATCH_TOLERANCE = 1.0e-12

COLORS = {"legacy": "#1F2937", "power_coherence": "#D95F02"}
LABELS = {"legacy": "Conventional", "power_coherence": "Power-coherence"}
LINESTYLES = {"legacy": (0, (4.0, 2.0)), "power_coherence": "-"}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _reject_constant(value: str) -> None:
    raise ValueError(f"non-finite JSON token: {value}")


def load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"), parse_constant=_reject_constant)
    if not isinstance(payload, dict):
        raise ValueError(f"{path}: expected a JSON object")
    return payload


def _exact_keys(value: Any, expected: set[str], label: str) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != expected:
        actual = sorted(value) if isinstance(value, dict) else type(value).__name__
        raise ValueError(f"{label}: exact key mismatch: {actual}")
    return value


def _finite_float(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label}: expected a finite number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{label}: non-finite value")
    return number


def _sha256(value: Any, label: str) -> str:
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise ValueError(f"{label}: expected a lowercase SHA-256 digest")
    return value


def _mean_curve(rows: list[dict[str, Any]], field: str) -> np.ndarray:
    if field == "coordinate_gradient_norm":
        values = [
            [
                math.hypot(
                    float(point["power_gradient_norm"]),
                    float(point["factor_gradient_norm"]),
                )
                for point in row["trajectory"]
            ]
            for row in rows
        ]
    else:
        values = [[float(point[field]) for point in row["trajectory"]] for row in rows]
    return np.mean(np.asarray(values, dtype=np.float64), axis=0)


def _validate_trajectory(
    row: dict[str, Any], *, steps: int, anchor_weight: float, label: str
) -> tuple[float, float, float]:
    _exact_keys(
        row,
        {"case", "shape_l1", "fp_m20", "csm_error", "runtime_seconds", "trajectory"},
        label,
    )
    for metric in ("shape_l1", "fp_m20", "csm_error", "runtime_seconds"):
        _finite_float(row[metric], f"{label}/{metric}")
    trajectory = row["trajectory"]
    if not isinstance(trajectory, list) or len(trajectory) != steps + 1:
        raise ValueError(f"{label}: expected {steps + 1} trajectory points")
    max_decomposition_error = 0.0
    for step, point in enumerate(trajectory):
        _exact_keys(point, set(TRAJECTORY_FIELDS), f"{label}/step_{step}")
        if _finite_float(point["step"], f"{label}/step_{step}/step") != float(step):
            raise ValueError(f"{label}: nonconsecutive trajectory steps")
        objective = _finite_float(point["objective"], f"{label}/step_{step}/objective")
        csm = _finite_float(point["csm"], f"{label}/step_{step}/csm")
        anchor = _finite_float(point["anchor"], f"{label}/step_{step}/anchor")
        power_norm = _finite_float(
            point["power_gradient_norm"], f"{label}/step_{step}/power_gradient_norm"
        )
        factor_norm = _finite_float(
            point["factor_gradient_norm"], f"{label}/step_{step}/factor_gradient_norm"
        )
        if min(objective, csm, anchor, power_norm, factor_norm) < 0.0:
            raise ValueError(f"{label}/step_{step}: negative trajectory quantity")
        max_decomposition_error = max(
            max_decomposition_error, abs(objective - (csm + anchor_weight * anchor))
        )
    if max_decomposition_error > OBJECTIVE_DECOMPOSITION_TOLERANCE:
        raise ValueError(f"{label}: objective decomposition mismatch")
    terminal_csm_error = abs(float(trajectory[-1]["csm"]) - float(row["csm_error"]))
    if terminal_csm_error > NUMERIC_MATCH_TOLERANCE:
        raise ValueError(f"{label}: terminal CSM mismatch")
    first = trajectory[0]
    return (
        float(first["objective"]),
        float(first["csm"]),
        float(first["anchor"]),
    )


def build_compact(
    protocol_path: Path,
    source_aggregate_path: Path,
    results_root: Path,
) -> dict[str, Any]:
    protocol = load_json(protocol_path)
    source = load_json(source_aggregate_path)
    protocol_sha = sha256_file(protocol_path)
    source_sha = sha256_file(source_aggregate_path)

    if source.get("paper_evidence_eligible") is not True:
        raise ValueError("source aggregate is not eligible for paper evidence")
    if source.get("strict_validation_passed") is not True:
        raise ValueError("source aggregate did not pass strict validation")
    if source.get("source_family_oracle_used") is not False:
        raise ValueError("source-family oracle must be disabled")
    if source.get("same_s0_and_anchor_tolerances_enforced") is not True:
        raise ValueError("source aggregate did not enforce the same-S0 tolerances")
    if source.get("protocol_sha256") != protocol_sha:
        raise ValueError("source aggregate protocol hash mismatch")
    if tuple(source.get("seeds", ())) != SEEDS or tuple(protocol.get("seeds", ())) != SEEDS:
        raise ValueError("unexpected confirmatory seed set")
    if tuple(protocol["comparison_contract"]["origins"]) != ORIGINS:
        raise ValueError("unexpected initializer-origin set")
    if tuple(protocol["comparison_contract"]["representations"]) != REPRESENTATIONS:
        raise ValueError("unexpected coordinate representation set")
    source_families = tuple(protocol["source_families"])
    if len(source_families) != 6 or len(set(source_families)) != 6:
        raise ValueError("expected six unique source families")
    steps = int(protocol["comparison_contract"]["steps"])
    if steps != 80:
        raise ValueError("expected 80 Adam steps")
    if protocol["comparison_contract"]["optimizer"] != "Adam":
        raise ValueError("unexpected optimizer")
    anchor_weight = float(protocol["comparison_contract"]["anchor_weight"])
    initial_tolerances = {
        "covariance": float(
            protocol["comparison_contract"]["maximum_initial_covariance_error"]
        ),
        "anchor": float(protocol["comparison_contract"]["maximum_initial_anchor_error"]),
        "csm": float(protocol["comparison_contract"]["maximum_initial_csm_error"]),
        "objective": float(
            protocol["comparison_contract"]["maximum_initial_objective_error"]
        ),
    }
    selected_step_size = {
        representation: float(source["selected_step_size"][representation])
        for representation in REPRESENTATIONS
    }

    input_records = source.get("input_results")
    if not isinstance(input_records, list) or len(input_records) != len(SEEDS):
        raise ValueError("source aggregate input-result manifest mismatch")
    expected_result_hashes = {}
    for record in input_records:
        if not isinstance(record, dict) or set(record) != {"seed", "path", "sha256"}:
            raise ValueError("source aggregate input-result record mismatch")
        seed = int(record["seed"])
        if seed in expected_result_hashes or seed not in SEEDS:
            raise ValueError("source aggregate contains an unexpected input seed")
        expected_result_hashes[seed] = _sha256(record["sha256"], f"seed {seed}/sha256")
    if set(expected_result_hashes) != set(SEEDS):
        raise ValueError("source aggregate input seeds are incomplete")

    raw_results: dict[int, dict[str, Any]] = {}
    for seed in SEEDS:
        path = Path(results_root) / f"seed_{seed}" / "result.json"
        if not path.is_file() or sha256_file(path) != expected_result_hashes[seed]:
            raise ValueError(f"seed {seed}: result hash mismatch")
        result = load_json(path)
        if result.get("seed") != seed or result.get("phase") != "confirm":
            raise ValueError(f"seed {seed}: result identity mismatch")
        if result.get("protocol_sha256") != protocol_sha:
            raise ValueError(f"seed {seed}: protocol hash mismatch")
        if result.get("tuning_lock_sha256") != source.get("tuning_lock_sha256"):
            raise ValueError(f"seed {seed}: tuning-lock hash mismatch")
        if result.get("source_family_oracle_used") is not False:
            raise ValueError(f"seed {seed}: source-family oracle must be disabled")
        raw_results[seed] = result

    maximum_raw_step0_gap = 0.0
    maximum_csm_step0_gap = 0.0
    maximum_anchor_step0_gap = 0.0
    maximum_reported_initial_errors = {
        "covariance": 0.0,
        "anchor": 0.0,
        "csm": 0.0,
        "objective": 0.0,
    }
    maximum_seedwise_step0_gap = 0.0
    maximum_terminal_error = 0.0
    maximum_primary_error = 0.0
    geometry_records: dict[str, Any] = {}

    for geometry, stream_name in GEOMETRY_STREAMS.items():
        source_stream = source["streams"][stream_name]
        if source_stream.get("geometry") != geometry:
            raise ValueError(f"{geometry}: source aggregate geometry mismatch")
        seedwise_trajectories: dict[str, Any] = {}
        raw_terminal_by_origin: dict[tuple[str, int, str], float] = {}
        for seed in SEEDS:
            stream = raw_results[seed]["streams"][stream_name]
            if stream.get("geometry") != geometry:
                raise ValueError(f"seed {seed}/{geometry}: geometry mismatch")
            for metric in maximum_reported_initial_errors:
                value = _finite_float(
                    stream[f"maximum_initial_{metric}_error"],
                    f"seed {seed}/{geometry}/maximum_initial_{metric}_error",
                )
                maximum_reported_initial_errors[metric] = max(
                    maximum_reported_initial_errors[metric], value
                )
                if value > initial_tolerances[metric]:
                    raise ValueError(
                        f"seed {seed}/{geometry}: initial-{metric} gate failed"
                    )
            if set(stream["arms"]) != set(ORIGINS):
                raise ValueError(f"seed {seed}/{geometry}: initializer-origin mismatch")
            per_arm_origin_objective = {representation: [] for representation in REPRESENTATIONS}
            per_arm_origin_gradient = {representation: [] for representation in REPRESENTATIONS}

            for origin in ORIGINS:
                origin_rows: dict[str, dict[str, dict[str, Any]]] = {}
                for representation in REPRESENTATIONS:
                    arm = stream["arms"][origin][representation]
                    key = f"{selected_step_size[representation]:g}"
                    if set(arm) != {key}:
                        raise ValueError(
                            f"seed {seed}/{geometry}/{origin}/{representation}: step-size mismatch"
                        )
                    rows = arm[key]
                    if not isinstance(rows, list) or len(rows) != len(source_families):
                        raise ValueError(
                            f"seed {seed}/{geometry}/{origin}/{representation}: family count mismatch"
                        )
                    by_family = {}
                    for row in rows:
                        family = row.get("case")
                        if family in by_family or family not in source_families:
                            raise ValueError(
                                f"seed {seed}/{geometry}/{origin}/{representation}: family mismatch"
                            )
                        _validate_trajectory(
                            row,
                            steps=steps,
                            anchor_weight=anchor_weight,
                            label=f"seed {seed}/{geometry}/{origin}/{representation}/{family}",
                        )
                        by_family[family] = row
                    if set(by_family) != set(source_families):
                        raise ValueError(
                            f"seed {seed}/{geometry}/{origin}/{representation}: family set mismatch"
                        )
                    origin_rows[representation] = by_family
                    objective_curve = _mean_curve(rows, "objective")
                    gradient_curve = _mean_curve(rows, "coordinate_gradient_norm")
                    per_arm_origin_objective[representation].append(objective_curve)
                    per_arm_origin_gradient[representation].append(gradient_curve)
                    raw_terminal_by_origin[(origin, seed, representation)] = float(
                        objective_curve[-1]
                    )

                for family in source_families:
                    legacy_first = _validate_trajectory(
                        origin_rows["legacy"][family],
                        steps=steps,
                        anchor_weight=anchor_weight,
                        label=f"seed {seed}/{geometry}/{origin}/legacy/{family}",
                    )
                    proposed_first = _validate_trajectory(
                        origin_rows["power_coherence"][family],
                        steps=steps,
                        anchor_weight=anchor_weight,
                        label=f"seed {seed}/{geometry}/{origin}/power_coherence/{family}",
                    )
                    maximum_raw_step0_gap = max(
                        maximum_raw_step0_gap, abs(legacy_first[0] - proposed_first[0])
                    )
                    maximum_csm_step0_gap = max(
                        maximum_csm_step0_gap, abs(legacy_first[1] - proposed_first[1])
                    )
                    maximum_anchor_step0_gap = max(
                        maximum_anchor_step0_gap, abs(legacy_first[2] - proposed_first[2])
                    )

            seed_record = {}
            for representation in REPRESENTATIONS:
                objective_curve = np.mean(
                    np.asarray(per_arm_origin_objective[representation], dtype=np.float64), axis=0
                )
                gradient_curve = np.mean(
                    np.asarray(per_arm_origin_gradient[representation], dtype=np.float64), axis=0
                )
                seed_record[representation] = {
                    "objective": objective_curve.tolist(),
                    "coordinate_gradient_norm": gradient_curve.tolist(),
                }
            maximum_seedwise_step0_gap = max(
                maximum_seedwise_step0_gap,
                abs(seed_record["legacy"]["objective"][0] - seed_record["power_coherence"]["objective"][0]),
            )
            seedwise_trajectories[str(seed)] = seed_record

        terminal_source_mean = {}
        for representation in REPRESENTATIONS:
            origin_source_means = []
            for origin in ORIGINS:
                source_origin = source_stream["origins"][origin]
                raw_per_seed = [
                    raw_terminal_by_origin[(origin, seed, representation)] for seed in SEEDS
                ]
                for seed, raw_value in zip(SEEDS, raw_per_seed):
                    source_value = float(
                        source_origin["per_seed"][str(seed)][representation][
                            "terminal_common_objective"
                        ]
                    )
                    maximum_terminal_error = max(
                        maximum_terminal_error, abs(raw_value - source_value)
                    )
                raw_mean = float(np.mean(raw_per_seed))
                source_trajectory_end = float(
                    source_origin["trajectory"][representation][-1]["objective_mean"]
                )
                paired_key = (
                    "legacy_mean" if representation == "legacy" else "power_coherence_mean"
                )
                source_paired_mean = float(
                    source_origin["paired_statistics"]["terminal_common_objective"][paired_key]
                )
                maximum_terminal_error = max(
                    maximum_terminal_error,
                    abs(raw_mean - source_trajectory_end),
                    abs(raw_mean - source_paired_mean),
                )
                origin_source_means.append(source_paired_mean)
            source_mean = float(np.mean(origin_source_means))
            compact_mean = float(
                np.mean(
                    [
                        seedwise_trajectories[str(seed)][representation]["objective"][-1]
                        for seed in SEEDS
                    ]
                )
            )
            maximum_terminal_error = max(maximum_terminal_error, abs(source_mean - compact_mean))
            terminal_source_mean[representation] = source_mean

        geometry_records[geometry] = {
            "title": GEOMETRY_TITLES[geometry],
            "terminal_source_mean": terminal_source_mean,
            "seedwise_trajectories": seedwise_trajectories,
        }

    primary = source["primary"]
    for index, seed in enumerate(SEEDS):
        for representation, source_key in (
            ("legacy", "legacy_seed_mean_objective"),
            ("power_coherence", "power_coherence_seed_mean_objective"),
        ):
            compact_value = float(
                np.mean(
                    [
                        geometry_records[geometry]["seedwise_trajectories"][str(seed)][
                            representation
                        ]["objective"][-1]
                        for geometry in GEOMETRY_STREAMS
                    ]
                )
            )
            maximum_primary_error = max(
                maximum_primary_error,
                abs(compact_value - float(primary[source_key][index])),
            )
    legacy_primary = np.asarray(primary["legacy_seed_mean_objective"], dtype=np.float64)
    proposed_primary = np.asarray(
        primary["power_coherence_seed_mean_objective"], dtype=np.float64
    )
    relative_primary = (legacy_primary - proposed_primary) / legacy_primary
    maximum_primary_error = max(
        maximum_primary_error,
        float(
            np.max(
                np.abs(relative_primary - np.asarray(primary["per_seed_relative_difference"]))
            )
        ),
        abs(float(np.mean(relative_primary)) - float(primary["mean_relative_difference"])),
    )

    same_start_passed = (
        all(
            maximum_reported_initial_errors[metric] <= initial_tolerances[metric]
            for metric in maximum_reported_initial_errors
        )
        and maximum_raw_step0_gap <= initial_tolerances["objective"]
        and maximum_csm_step0_gap <= initial_tolerances["csm"]
        and maximum_anchor_step0_gap <= initial_tolerances["anchor"]
    )
    terminal_match_passed = maximum_terminal_error <= NUMERIC_MATCH_TOLERANCE
    primary_match_passed = maximum_primary_error <= NUMERIC_MATCH_TOLERANCE
    if not (same_start_passed and terminal_match_passed and primary_match_passed):
        raise ValueError("trajectory invariants did not close")

    return {
        "schema_version": 1,
        "experiment": "projective_parameterization_optimization_trajectories",
        "paper_evidence_eligible": True,
        "strict_validation_passed": True,
        "source_family_oracle_used": False,
        "source_aggregate_sha256": source_sha,
        "protocol_sha256": protocol_sha,
        "tuning_lock_sha256": source["tuning_lock_sha256"],
        "raw_result_sha256": {
            str(seed): expected_result_hashes[seed] for seed in SEEDS
        },
        "seeds": list(SEEDS),
        "source_families": list(source_families),
        "origins": list(ORIGINS),
        "representations": list(REPRESENTATIONS),
        "adam_steps": list(range(steps + 1)),
        "optimizer": "Adam",
        "selected_step_size": selected_step_size,
        "confidence_interval": {
            "method": "two_sided_student_t",
            "level": 0.95,
            "independent_unit": "seed",
            "sample_count": len(SEEDS),
            "degrees_of_freedom": len(SEEDS) - 1,
            "critical_value": T_CRITICAL_95_DF7,
        },
        "aggregation": {
            "within_seed": "equal mean over six source families and two S0 origins",
            "line": "arithmetic mean of eight seed-wise trajectories",
            "band": "mean plus or minus the Student-t critical value times the seed-wise standard error",
            "gradient_norm": "sqrt(power_gradient_norm^2 + factor_gradient_norm^2) before averaging",
            "gradient_note": "Coordinate-gradient norms depend on the selected coordinates and are descriptive only.",
        },
        "invariants": {
            "initial_tolerances": initial_tolerances,
            "maximum_reported_initial_errors": maximum_reported_initial_errors,
            "maximum_raw_paired_step0_gaps": {
                "objective": maximum_raw_step0_gap,
                "csm": maximum_csm_step0_gap,
                "anchor": maximum_anchor_step0_gap,
            },
            "maximum_seedwise_averaged_step0_objective_gap": maximum_seedwise_step0_gap,
            "same_start_passed": same_start_passed,
            "maximum_terminal_abs_error_vs_source_aggregate": maximum_terminal_error,
            "terminal_match_passed": terminal_match_passed,
            "maximum_primary_abs_error_vs_source_aggregate": maximum_primary_error,
            "primary_match_passed": primary_match_passed,
        },
        "primary_terminal_common_objective": primary,
        "geometries": geometry_records,
    }


TOP_LEVEL_KEYS = {
    "schema_version",
    "experiment",
    "paper_evidence_eligible",
    "strict_validation_passed",
    "source_family_oracle_used",
    "source_aggregate_sha256",
    "protocol_sha256",
    "tuning_lock_sha256",
    "raw_result_sha256",
    "seeds",
    "source_families",
    "origins",
    "representations",
    "adam_steps",
    "optimizer",
    "selected_step_size",
    "confidence_interval",
    "aggregation",
    "invariants",
    "primary_terminal_common_objective",
    "geometries",
}
PRIMARY_KEYS = {
    "endpoint",
    "estimand",
    "legacy_seed_mean_objective",
    "power_coherence_seed_mean_objective",
    "per_seed_relative_difference",
    "mean_relative_difference",
    "paired_t_ci95",
    "exact_two_sided_sign_flip_p",
    "practical_equivalence_margin",
    "decision",
    "detectable_direction_relative_to_zero",
}


def _curve_matrix(compact: dict[str, Any], geometry: str, representation: str, field: str) -> np.ndarray:
    return np.asarray(
        [
            compact["geometries"][geometry]["seedwise_trajectories"][str(seed)][
                representation
            ][field]
            for seed in SEEDS
        ],
        dtype=np.float64,
    )


def trajectory_statistics(
    compact: dict[str, Any], geometry: str, representation: str, field: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    matrix = _curve_matrix(compact, geometry, representation, field)
    mean = np.mean(matrix, axis=0)
    half_width = T_CRITICAL_95_DF7 * np.std(matrix, axis=0, ddof=1) / math.sqrt(len(SEEDS))
    return mean, mean - half_width, mean + half_width


def validate_compact(compact: dict[str, Any]) -> None:
    _exact_keys(compact, TOP_LEVEL_KEYS, "compact")
    if compact["schema_version"] != 1:
        raise ValueError("unsupported compact schema")
    if compact["experiment"] != "projective_parameterization_optimization_trajectories":
        raise ValueError("unexpected compact experiment")
    for key in (
        "paper_evidence_eligible",
        "strict_validation_passed",
    ):
        if compact[key] is not True:
            raise ValueError(f"{key} must be true")
    if compact["source_family_oracle_used"] is not False:
        raise ValueError("source-family oracle must be disabled")
    for key in ("source_aggregate_sha256", "protocol_sha256", "tuning_lock_sha256"):
        _sha256(compact[key], key)
    if compact["seeds"] != list(SEEDS):
        raise ValueError("unexpected compact seed set")
    if compact["origins"] != list(ORIGINS) or compact["representations"] != list(
        REPRESENTATIONS
    ):
        raise ValueError("unexpected compact origin or representation set")
    if not isinstance(compact["source_families"], list) or len(compact["source_families"]) != 6:
        raise ValueError("compact must contain six source families")
    if len(set(compact["source_families"])) != 6 or not all(
        isinstance(value, str) and value for value in compact["source_families"]
    ):
        raise ValueError("compact source-family labels are invalid")
    if compact["adam_steps"] != list(range(81)) or compact["optimizer"] != "Adam":
        raise ValueError("unexpected compact optimizer schedule")
    _exact_keys(compact["selected_step_size"], set(REPRESENTATIONS), "selected_step_size")
    for representation in REPRESENTATIONS:
        if _finite_float(
            compact["selected_step_size"][representation],
            f"selected_step_size/{representation}",
        ) <= 0.0:
            raise ValueError("step sizes must be positive")

    confidence = _exact_keys(
        compact["confidence_interval"],
        {
            "method",
            "level",
            "independent_unit",
            "sample_count",
            "degrees_of_freedom",
            "critical_value",
        },
        "confidence_interval",
    )
    if confidence != {
        "method": "two_sided_student_t",
        "level": 0.95,
        "independent_unit": "seed",
        "sample_count": 8,
        "degrees_of_freedom": 7,
        "critical_value": T_CRITICAL_95_DF7,
    }:
        raise ValueError("unexpected confidence-interval contract")
    _exact_keys(
        compact["aggregation"],
        {"within_seed", "line", "band", "gradient_norm", "gradient_note"},
        "aggregation",
    )
    invariants = _exact_keys(
        compact["invariants"],
        {
            "initial_tolerances",
            "maximum_reported_initial_errors",
            "maximum_raw_paired_step0_gaps",
            "maximum_seedwise_averaged_step0_objective_gap",
            "same_start_passed",
            "maximum_terminal_abs_error_vs_source_aggregate",
            "terminal_match_passed",
            "maximum_primary_abs_error_vs_source_aggregate",
            "primary_match_passed",
        },
        "invariants",
    )
    tolerances = _exact_keys(
        invariants["initial_tolerances"],
        {"covariance", "anchor", "csm", "objective"},
        "initial_tolerances",
    )
    reported_errors = _exact_keys(
        invariants["maximum_reported_initial_errors"],
        {"covariance", "anchor", "csm", "objective"},
        "maximum_reported_initial_errors",
    )
    raw_gaps = _exact_keys(
        invariants["maximum_raw_paired_step0_gaps"],
        {"objective", "csm", "anchor"},
        "maximum_raw_paired_step0_gaps",
    )
    for metric in tolerances:
        tolerance = _finite_float(tolerances[metric], f"initial_tolerances/{metric}")
        error = _finite_float(
            reported_errors[metric], f"maximum_reported_initial_errors/{metric}"
        )
        if tolerance != 5.0e-6 or error > tolerance:
            raise ValueError(f"initial {metric} tolerance mismatch")
    if invariants["same_start_passed"] is not True:
        raise ValueError("same-start invariant failed")
    if invariants["terminal_match_passed"] is not True:
        raise ValueError("terminal aggregate match failed")
    if invariants["primary_match_passed"] is not True:
        raise ValueError("primary aggregate match failed")
    for metric, tolerance_key in (
        ("objective", "objective"),
        ("csm", "csm"),
        ("anchor", "anchor"),
    ):
        if _finite_float(raw_gaps[metric], f"raw step-zero {metric} gap") > float(
            tolerances[tolerance_key]
        ):
            raise ValueError(f"raw step-zero {metric} mismatch")
    if _finite_float(
        invariants["maximum_seedwise_averaged_step0_objective_gap"],
        "seed-wise step-zero gap",
    ) > float(tolerances["objective"]):
        raise ValueError("seed-wise step-zero objective mismatch")
    for key in (
        "maximum_terminal_abs_error_vs_source_aggregate",
        "maximum_primary_abs_error_vs_source_aggregate",
    ):
        if _finite_float(invariants[key], key) > NUMERIC_MATCH_TOLERANCE:
            raise ValueError(f"{key} exceeds tolerance")

    hashes = _exact_keys(
        compact["raw_result_sha256"], {str(seed) for seed in SEEDS}, "raw_result_sha256"
    )
    for seed, digest in hashes.items():
        _sha256(digest, f"raw_result_sha256/{seed}")

    primary = _exact_keys(
        compact["primary_terminal_common_objective"],
        PRIMARY_KEYS,
        "primary_terminal_common_objective",
    )
    for key in (
        "legacy_seed_mean_objective",
        "power_coherence_seed_mean_objective",
        "per_seed_relative_difference",
    ):
        if not isinstance(primary[key], list) or len(primary[key]) != len(SEEDS):
            raise ValueError(f"primary/{key}: expected eight values")
        for index, value in enumerate(primary[key]):
            _finite_float(value, f"primary/{key}/{index}")
    if not isinstance(primary["paired_t_ci95"], list) or len(primary["paired_t_ci95"]) != 2:
        raise ValueError("primary paired interval mismatch")
    for key in (
        "mean_relative_difference",
        "exact_two_sided_sign_flip_p",
        "practical_equivalence_margin",
    ):
        _finite_float(primary[key], f"primary/{key}")

    geometries = _exact_keys(compact["geometries"], set(GEOMETRY_STREAMS), "geometries")
    primary_from_curves = {representation: [] for representation in REPRESENTATIONS}
    for geometry in GEOMETRY_STREAMS:
        record = _exact_keys(
            geometries[geometry],
            {"title", "terminal_source_mean", "seedwise_trajectories"},
            f"geometries/{geometry}",
        )
        if record["title"] != GEOMETRY_TITLES[geometry]:
            raise ValueError(f"{geometry}: title mismatch")
        terminals = _exact_keys(
            record["terminal_source_mean"], set(REPRESENTATIONS), f"{geometry}/terminals"
        )
        seedwise = _exact_keys(
            record["seedwise_trajectories"],
            {str(seed) for seed in SEEDS},
            f"{geometry}/seedwise",
        )
        for seed in SEEDS:
            arms = _exact_keys(
                seedwise[str(seed)], set(REPRESENTATIONS), f"{geometry}/seed_{seed}"
            )
            for representation in REPRESENTATIONS:
                curves = _exact_keys(
                    arms[representation], set(CURVE_FIELDS), f"{geometry}/seed_{seed}/{representation}"
                )
                for field in CURVE_FIELDS:
                    values = curves[field]
                    if not isinstance(values, list) or len(values) != 81:
                        raise ValueError(
                            f"{geometry}/seed_{seed}/{representation}/{field}: expected 81 values"
                        )
                    for step, value in enumerate(values):
                        number = _finite_float(
                            value, f"{geometry}/seed_{seed}/{representation}/{field}/{step}"
                        )
                        if number <= 0.0:
                            raise ValueError("trajectory values must be positive")
            initial_gap = abs(
                float(arms["legacy"]["objective"][0])
                - float(arms["power_coherence"]["objective"][0])
            )
            if initial_gap > float(tolerances["objective"]):
                raise ValueError(f"{geometry}/seed_{seed}: step-zero mismatch")
        for representation in REPRESENTATIONS:
            objective = _curve_matrix(compact, geometry, representation, "objective")
            gradient = _curve_matrix(
                compact, geometry, representation, "coordinate_gradient_norm"
            )
            if objective.shape != (8, 81) or gradient.shape != (8, 81):
                raise ValueError("trajectory matrix shape mismatch")
            terminal = _finite_float(terminals[representation], f"{geometry}/{representation}/terminal")
            if not math.isclose(
                float(np.mean(objective[:, -1])), terminal, rel_tol=0.0, abs_tol=NUMERIC_MATCH_TOLERANCE
            ):
                raise ValueError(f"{geometry}/{representation}: terminal mean mismatch")
            primary_from_curves[representation].append(objective[:, -1])

    for representation, primary_key in (
        ("legacy", "legacy_seed_mean_objective"),
        ("power_coherence", "power_coherence_seed_mean_objective"),
    ):
        values = np.mean(np.stack(primary_from_curves[representation], axis=0), axis=0)
        if not np.allclose(
            values,
            np.asarray(primary[primary_key], dtype=np.float64),
            rtol=0.0,
            atol=NUMERIC_MATCH_TOLERANCE,
        ):
            raise ValueError(f"primary/{representation}: seed-wise endpoint mismatch")
    legacy = np.asarray(primary["legacy_seed_mean_objective"], dtype=np.float64)
    proposed = np.asarray(primary["power_coherence_seed_mean_objective"], dtype=np.float64)
    relative = (legacy - proposed) / legacy
    if not np.allclose(
        relative,
        np.asarray(primary["per_seed_relative_difference"], dtype=np.float64),
        rtol=0.0,
        atol=NUMERIC_MATCH_TOLERANCE,
    ):
        raise ValueError("primary relative endpoint mismatch")
    if not math.isclose(
        float(np.mean(relative)),
        float(primary["mean_relative_difference"]),
        rel_tol=0.0,
        abs_tol=NUMERIC_MATCH_TOLERANCE,
    ):
        raise ValueError("primary relative mean mismatch")


def render_figure(compact: dict[str, Any], out_base: Path) -> tuple[Path, Path]:
    validate_compact(compact)
    matplotlib.rcdefaults()
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 7.5,
            "axes.labelsize": 8.0,
            "axes.titlesize": 9.0,
            "xtick.labelsize": 7.0,
            "ytick.labelsize": 7.0,
            "legend.fontsize": 7.5,
            "axes.linewidth": 0.75,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 4.45), sharex=True, sharey="row")
    steps = np.asarray(compact["adam_steps"], dtype=np.float64)
    panel_labels = (("(a)", "(b)"), ("(c)", "(d)"))
    field_rows = (
        ("objective", "Common objective"),
        ("coordinate_gradient_norm", "Coordinate-gradient norm"),
    )
    for column, geometry in enumerate(GEOMETRY_STREAMS):
        axes[0, column].set_title(GEOMETRY_TITLES[geometry], pad=5.0, fontweight="bold")
        for row_index, (field, ylabel) in enumerate(field_rows):
            axis = axes[row_index, column]
            for representation in REPRESENTATIONS:
                mean, lower, upper = trajectory_statistics(
                    compact, geometry, representation, field
                )
                axis.fill_between(
                    steps,
                    lower,
                    upper,
                    color=COLORS[representation],
                    alpha=0.13,
                    linewidth=0.0,
                    zorder=1,
                )
                axis.plot(
                    steps,
                    mean,
                    color=COLORS[representation],
                    linestyle=LINESTYLES[representation],
                    linewidth=1.55,
                    label=LABELS[representation],
                    zorder=3,
                )
                axis.scatter(
                    [steps[-1]],
                    [mean[-1]],
                    s=14,
                    marker="o" if representation == "legacy" else "s",
                    facecolor=COLORS[representation],
                    edgecolor="white",
                    linewidth=0.45,
                    zorder=4,
                )
                if field == "objective":
                    offset = (
                        6
                        if representation == "legacy" or geometry == "circular"
                        else -8
                    )
                    axis.annotate(
                        f"{mean[-1]:.3f}",
                        xy=(steps[-1], mean[-1]),
                        xytext=(-4, offset),
                        textcoords="offset points",
                        ha="right",
                        va="center",
                        color=COLORS[representation],
                        fontsize=6.5,
                        fontweight="bold",
                    )
            axis.set_yscale("log")
            axis.yaxis.set_minor_formatter(NullFormatter())
            axis.set_xlim(0.0, 80.0)
            axis.set_xticks([0, 20, 40, 60, 80])
            axis.grid(which="major", color="#D7DCE2", linewidth=0.55, alpha=0.9)
            axis.grid(which="minor", color="#EEF0F3", linewidth=0.35, alpha=0.7)
            axis.spines["top"].set_visible(False)
            axis.spines["right"].set_visible(False)
            axis.spines["left"].set_color("#111111")
            axis.spines["bottom"].set_color("#111111")
            axis.tick_params(colors="#111111", width=0.65, length=3.0)
            axis.text(
                0.985,
                0.96,
                panel_labels[row_index][column],
                transform=axis.transAxes,
                ha="right",
                va="top",
                fontsize=8.0,
                fontweight="bold",
                color="#111111",
            )
            if column == 0:
                axis.set_ylabel(ylabel)
        axes[1, column].set_xlabel("Adam step")

    objective_ticks = [0.02, 0.05, 0.1, 0.2, 0.5]
    gradient_ticks = [0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0]
    axes[0, 0].set_ylim(0.012, 0.56)
    axes[1, 0].set_ylim(0.02, 2.0)
    for axis in axes[0, :]:
        axis.set_yticks(objective_ticks, labels=[f"{value:g}" for value in objective_ticks])
    for axis in axes[1, :]:
        axis.set_yticks(gradient_ticks, labels=[f"{value:g}" for value in gradient_ticks])

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.995),
        ncol=2,
        frameon=False,
        handlelength=2.7,
        columnspacing=1.8,
    )
    fig.text(
        0.5,
        0.055,
        "Mean over 8 seeds after equal averaging over six source classes and two $S_0$ origins; "
        "shading: 95% Student-$t$ CI (seed as unit).",
        ha="center",
        va="center",
        fontsize=6.7,
        color="#111111",
    )
    fig.text(
        0.5,
        0.022,
        "Gradient norms are coordinate-dependent and shown as optimization diagnostics.",
        ha="center",
        va="center",
        fontsize=6.5,
        color="#333333",
    )
    fig.subplots_adjust(left=0.095, right=0.985, bottom=0.17, top=0.90, wspace=0.12, hspace=0.15)

    out_base = Path(out_base)
    out_base.parent.mkdir(parents=True, exist_ok=True)
    pdf_path = out_base.with_suffix(".pdf")
    png_path = out_base.with_suffix(".png")
    clean_pdf_metadata = {
        "Title": None,
        "Author": None,
        "Subject": None,
        "Keywords": None,
        "Creator": None,
        "Producer": None,
        "CreationDate": None,
        "ModDate": None,
    }
    fig.savefig(
        pdf_path,
        format="pdf",
        bbox_inches="tight",
        pad_inches=0.02,
        metadata=clean_pdf_metadata,
    )
    buffer = io.BytesIO()
    fig.savefig(
        buffer,
        format="png",
        dpi=260,
        bbox_inches="tight",
        pad_inches=0.02,
        metadata={"Software": None},
    )
    buffer.seek(0)
    with Image.open(buffer) as rendered:
        rendered.convert("RGBA").save(png_path, format="PNG", optimize=True)
    plt.close(fig)
    return pdf_path, png_path


def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--source-aggregate", type=Path, default=DEFAULT_SOURCE_AGGREGATE)
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS_ROOT)
    parser.add_argument("--compact", type=Path, default=DEFAULT_COMPACT)
    parser.add_argument("--out-base", type=Path, default=DEFAULT_OUT_BASE)
    parser.add_argument(
        "--compact-only",
        action="store_true",
        help="render from the released compact artifact without per-case result files",
    )
    args = parser.parse_args(argv)
    if args.compact_only:
        compact = load_json(args.compact)
    else:
        compact = build_compact(args.protocol, args.source_aggregate, args.results_root)
        validate_compact(compact)
        args.compact.parent.mkdir(parents=True, exist_ok=True)
        args.compact.write_text(
            json.dumps(compact, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
            newline="\n",
        )
    validate_compact(compact)
    pdf_path, png_path = render_figure(compact, args.out_base)
    print(args.compact)
    print(pdf_path)
    print(png_path)
    return compact


if __name__ == "__main__":
    main()
