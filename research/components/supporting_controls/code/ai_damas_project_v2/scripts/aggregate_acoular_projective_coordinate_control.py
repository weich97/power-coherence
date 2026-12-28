#!/usr/bin/env python
"""Strictly validate and aggregate the Acoular same-S0 coordinate control."""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import statistics
from pathlib import Path
from typing import Any


PACKAGE_ROOT = Path(__file__).resolve().parents[3]
ORIGINS = ("legacy_trained", "power_coherence_trained")
REPRESENTATIONS = ("legacy", "power_coherence")
CASES = ("points3", "coherent_pair")
METRICS = (
    "terminal_objective",
    "terminal_csm_error",
    "terminal_shape_l1",
    "terminal_fp_m20",
)
T_CRITICAL_95_DF7 = 2.3646242510102993


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _reject_constant(value: str) -> None:
    raise ValueError(f"non-finite JSON token: {value}")


def _assert_finite(value: Any, path: str = "root") -> None:
    if isinstance(value, dict):
        for key, child in value.items():
            _assert_finite(child, f"{path}.{key}")
    elif isinstance(value, list):
        for index, child in enumerate(value):
            _assert_finite(child, f"{path}[{index}]")
    elif isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{path}: non-finite value")


def load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject_constant)
    if not isinstance(payload, dict):
        raise ValueError(f"{path}: expected a JSON object")
    _assert_finite(payload, str(path))
    return payload


def mean_ci95(values: list[float]) -> dict[str, float]:
    if len(values) != 8:
        raise ValueError("the frozen analysis requires eight seed values")
    mean = statistics.fmean(values)
    half_width = T_CRITICAL_95_DF7 * statistics.stdev(values) / math.sqrt(8.0)
    return {"mean": mean, "lower": mean - half_width, "upper": mean + half_width}


def exact_sign_flip(values: list[float]) -> float:
    if len(values) != 8:
        raise ValueError("the exact paired test requires eight values")
    observed = abs(statistics.fmean(values))
    count = 0
    total = 0
    for signs in itertools.product((-1.0, 1.0), repeat=8):
        permuted = abs(statistics.fmean(sign * value for sign, value in zip(signs, values)))
        count += int(permuted + 1e-15 >= observed)
        total += 1
    return count / total


def validate_result(
    result: dict[str, Any],
    protocol: dict[str, Any],
    protocol_sha: str,
    seed: int,
) -> None:
    if result.get("completed") is not True:
        raise ValueError(f"seed {seed}: incomplete result")
    if str(result.get("protocol_sha256")) != protocol_sha:
        raise ValueError(f"seed {seed}: protocol hash mismatch")
    if int(result.get("seed", -1)) != int(seed):
        raise ValueError(f"seed {seed}: result seed mismatch")
    if result.get("source_family_oracle_used") is not False:
        raise ValueError(f"seed {seed}: source-family oracle was used")
    if result.get("conditioning_contract") != "observable_only_v1":
        raise ValueError(f"seed {seed}: conditioning contract mismatch")
    if str(result.get("acoular_version")) != str(protocol["acoular_stream"]["version"]):
        raise ValueError(f"seed {seed}: Acoular version mismatch")
    if result.get("stream") != protocol["acoular_stream"]:
        raise ValueError(f"seed {seed}: Acoular stream mismatch")
    if result.get("step_sizes") != protocol["imported_tuning"]["selected_step_size"]:
        raise ValueError(f"seed {seed}: step-size lock mismatch")
    rows = result.get("rows")
    expected_keys = {
        (origin, case, representation)
        for origin in ORIGINS
        for case in CASES
        for representation in REPRESENTATIONS
    }
    if not isinstance(rows, list) or len(rows) != len(expected_keys):
        raise ValueError(f"seed {seed}: incomplete metric rows")
    actual_keys = {
        (str(row["origin"]), str(row["case"]), str(row["representation"]))
        for row in rows
    }
    if actual_keys != expected_keys:
        raise ValueError(f"seed {seed}: duplicate or unexpected metric rows")
    for row in rows:
        if int(row["sample_count"]) != int(protocol["acoular_stream"]["eval_per_case"]):
            raise ValueError(f"seed {seed}: sample count mismatch")
        if len(row["objective_by_step"]) != int(protocol["comparison_contract"]["steps"]) + 1:
            raise ValueError(f"seed {seed}: trajectory length mismatch")
        expected_lr = float(
            protocol["imported_tuning"]["selected_step_size"][row["representation"]]
        )
        if float(row["step_size"]) != expected_lr:
            raise ValueError(f"seed {seed}: row step-size mismatch")
    maxima = result["maximum_same_s0_error"]
    tolerances = protocol["comparison_contract"]["same_s0_tolerances"]
    if set(maxima) != set(tolerances):
        raise ValueError(f"seed {seed}: same-S0 invariant set mismatch")
    for name, value in maxima.items():
        if float(value) > float(tolerances[name]):
            raise ValueError(f"seed {seed}: same-S0 invariant {name} failed")


def pool_rows(
    rows: list[dict[str, Any]],
    *,
    origin: str | None = None,
    case: str | None = None,
) -> dict[str, dict[str, float]]:
    selected = [
        row
        for row in rows
        if (origin is None or row["origin"] == origin)
        and (case is None or row["case"] == case)
    ]
    expected = (len(ORIGINS) if origin is None else 1) * (len(CASES) if case is None else 1)
    if len(selected) != expected * len(REPRESENTATIONS):
        raise ValueError("pooling cell is incomplete")
    return {
        representation: {
            metric: statistics.fmean(
                float(row[metric])
                for row in selected
                if row["representation"] == representation
            )
            for metric in METRICS
        }
        for representation in REPRESENTATIONS
    }


def paired_summary(per_seed: list[dict[str, dict[str, float]]], metric: str) -> dict[str, Any]:
    legacy = [float(seed["legacy"][metric]) for seed in per_seed]
    proposed = [float(seed["power_coherence"][metric]) for seed in per_seed]
    differences = [left - right for left, right in zip(legacy, proposed)]
    relative = [
        (left - right) / max(abs(left), 1e-12)
        for left, right in zip(legacy, proposed)
    ]
    diff_ci = mean_ci95(differences)
    relative_ci = mean_ci95(relative)
    return {
        "contrast": "conventional minus power--coherence; positive favors power--coherence",
        "conventional_mean": statistics.fmean(legacy),
        "power_coherence_mean": statistics.fmean(proposed),
        "per_seed_difference": differences,
        "mean_difference": diff_ci["mean"],
        "difference_ci95_student_t": [diff_ci["lower"], diff_ci["upper"]],
        "per_seed_relative_reduction": relative,
        "mean_relative_reduction": relative_ci["mean"],
        "relative_reduction_ci95_student_t": [relative_ci["lower"], relative_ci["upper"]],
        "power_coherence_seed_wins": sum(value > 0.0 for value in differences),
        "exact_two_sided_sign_flip_p": exact_sign_flip(differences),
    }


def aggregate(
    protocol: dict[str, Any],
    results: list[dict[str, Any]],
    *,
    protocol_sha: str,
) -> dict[str, Any]:
    seeds = [int(seed) for seed in protocol["seeds"]]
    if [int(result["seed"]) for result in results] != seeds:
        raise ValueError("results must follow the frozen seed order")
    pooled_per_seed = [pool_rows(result["rows"]) for result in results]
    pooled = {
        "per_seed": [
            {"seed": seed, "metrics": metrics}
            for seed, metrics in zip(seeds, pooled_per_seed)
        ],
        "paired": {
            metric: paired_summary(pooled_per_seed, metric) for metric in METRICS
        },
    }
    by_origin = {}
    for origin in ORIGINS:
        cells = [pool_rows(result["rows"], origin=origin) for result in results]
        by_origin[origin] = {
            metric: paired_summary(cells, metric) for metric in METRICS
        }
    by_case = {}
    for case in CASES:
        cells = [pool_rows(result["rows"], case=case) for result in results]
        by_case[case] = {
            metric: paired_summary(cells, metric) for metric in METRICS
        }
    objective = pooled["paired"]["terminal_objective"]
    margin = float(protocol["reporting_contract"]["practical_margin"])
    interval = objective["relative_reduction_ci95_student_t"]
    if float(interval[0]) > margin:
        decision = "power_coherence_advantage_exceeds_margin"
    elif float(interval[1]) < -margin:
        decision = "conventional_advantage_exceeds_margin"
    elif float(interval[0]) >= -margin and float(interval[1]) <= margin:
        decision = "practical_equivalence_within_margin"
    else:
        decision = "inconclusive_relative_to_margin"
    return {
        "schema_version": 1,
        "experiment": "acoular_same_s0_projective_coordinate_control_compact",
        "paper_evidence_eligible": True,
        "source_family_oracle_used": False,
        "conditioning_contract": "observable_only_v1",
        "protocol_sha256": str(protocol_sha),
        "acoular": protocol["acoular_stream"],
        "contract": {
            "seeds": seeds,
            "origins": list(ORIGINS),
            "representations": list(REPRESENTATIONS),
            "rank": int(protocol["comparison_contract"]["rank"]),
            "steps": int(protocol["comparison_contract"]["steps"]),
            "anchor_weight": float(protocol["comparison_contract"]["anchor_weight"]),
            "step_sizes": protocol["imported_tuning"]["selected_step_size"],
            "same_trace_normalized_s0": True,
            "same_physical_objective": True,
        },
        "pooled": pooled,
        "by_origin": by_origin,
        "by_case": by_case,
        "primary_decision": decision,
        "input_results": [
            {"seed": int(result["seed"]), "sha256": str(result["_file_sha256"])}
            for result in results
        ],
        "maximum_same_s0_error": {
            name: max(float(result["maximum_same_s0_error"][name]) for result in results)
            for name in protocol["comparison_contract"]["same_s0_tolerances"]
        },
    }


def tex_number(value: float, digits: int = 4) -> str:
    return f"{float(value):.{digits}f}"


def render_table(compact: dict[str, Any]) -> str:
    labels = {
        "terminal_objective": "Common objective",
        "terminal_csm_error": "CSM error",
        "terminal_shape_l1": "Shape-L1",
    }
    scopes = [
        ("Overall", compact["pooled"]["paired"]),
        ("points3", compact["by_case"]["points3"]),
        ("coherent pair", compact["by_case"]["coherent_pair"]),
    ]
    lines = [
        r"\begin{tabular}{llrrrr}",
        r"\toprule",
        r"Scope & Endpoint & Conventional & Power--coherence & Rel. reduction & 95\% CI \\",
        r"\midrule",
    ]
    for scope_index, (scope, paired) in enumerate(scopes):
        if scope_index:
            lines.append(r"\addlinespace")
        for metric in ("terminal_objective", "terminal_shape_l1", "terminal_csm_error"):
            row = paired[metric]
            interval = row["relative_reduction_ci95_student_t"]
            lines.append(
                f"{scope} & {labels[metric]} & {tex_number(row['conventional_mean'])} & "
                f"{tex_number(row['power_coherence_mean'])} & "
                f"{100.0 * float(row['mean_relative_reduction']):.1f}\\% & "
                f"[{100.0 * float(interval[0]):.1f}, {100.0 * float(interval[1]):.1f}]\\% \\\\" 
            )
    lines.extend([r"\bottomrule", r"\end{tabular}", ""])
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--protocol",
        type=Path,
        default=PACKAGE_ROOT / "evidence" / "acoular_projective_coordinate_control_protocol.json",
    )
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--result-root", type=Path)
    inputs.add_argument(
        "--compact",
        type=Path,
        help="Rebuild the TeX table from an already released compact JSON.",
    )
    parser.add_argument("--out", type=Path)
    parser.add_argument("--table-out", type=Path)
    cli = parser.parse_args(argv)

    protocol = load_json(cli.protocol)
    protocol_sha = sha256_file(cli.protocol)
    if cli.compact is not None:
        compact = load_json(cli.compact)
        if str(compact.get("anonymous_execution_protocol_sha256", compact.get("protocol_sha256"))) != protocol_sha:
            raise ValueError("compact belongs to another execution protocol")
        if cli.out is not None:
            raise ValueError("--out is only valid when aggregating raw results")
    else:
        if cli.out is None:
            raise ValueError("--out is required with --result-root")
        results = []
        for seed in [int(value) for value in protocol["seeds"]]:
            path = cli.result_root / f"seed_{seed}" / "result.json"
            result = load_json(path)
            validate_result(result, protocol, protocol_sha, seed)
            result["_file_sha256"] = sha256_file(path)
            results.append(result)
        compact = aggregate(protocol, results, protocol_sha=protocol_sha)
        _assert_finite(compact)
        cli.out.parent.mkdir(parents=True, exist_ok=True)
        cli.out.write_text(
            json.dumps(compact, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
            newline="\n",
        )
    if cli.table_out is not None:
        cli.table_out.parent.mkdir(parents=True, exist_ok=True)
        cli.table_out.write_text(render_table(compact), encoding="utf-8", newline="\n")
    print(cli.out if cli.out is not None else cli.compact)
    return compact


if __name__ == "__main__":
    main()
