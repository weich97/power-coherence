#!/usr/bin/env python
"""Select and lock step sizes for the same-S0 coordinate comparison."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
PACKAGE_ROOT = ROOT.parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from aero_loc_ml.projective_covariance_control import projective_equivalence_metadata  # noqa: E402


def sha256_file(path: Path, hash_mode: str = "raw_v1") -> str:
    raw = path.read_bytes()
    if hash_mode == "text_lf_v1":
        raw = raw.replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    elif hash_mode != "raw_v1":
        raise ValueError(f"unsupported hash mode: {hash_mode}")
    return hashlib.sha256(raw).hexdigest()


def load_json_snapshot(path: Path) -> tuple[dict[str, Any], str]:
    def reject_constant(value: str) -> None:
        raise ValueError(f"non-finite JSON token: {value}")

    raw = path.read_bytes()
    payload = json.loads(raw.decode("utf-8"), parse_constant=reject_constant)
    if not isinstance(payload, dict):
        raise ValueError(f"{path}: expected a JSON object")
    return payload, hashlib.sha256(raw).hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    return load_json_snapshot(path)[0]


def finite(value: Any, label: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{label}: non-finite value")
    return number


def bounded_error(value: Any, tolerance: Any, label: str) -> float:
    number = finite(value, label)
    limit = finite(tolerance, f"{label}/tolerance")
    if limit <= 0.0 or number < 0.0 or number > limit:
        raise ValueError(f"{label}: value {number} is outside [0,{limit}]")
    return number


def validate_runtime_versions(result: dict[str, Any], label: str) -> dict[str, str]:
    versions = result.get("runtime_versions")
    if not isinstance(versions, dict) or set(versions) != {"python", "numpy", "torch"}:
        raise ValueError(f"{label}: runtime version fields mismatch")
    normalized = {key: str(value) for key, value in versions.items()}
    if any(not value.strip() for value in normalized.values()):
        raise ValueError(f"{label}: empty runtime version")
    return normalized


def validate_implementation_manifest(protocol: dict[str, Any]) -> None:
    items = protocol.get("implementation_files")
    if not isinstance(items, list) or not items:
        raise ValueError("protocol implementation manifest is missing")
    seen = set()
    for item in items:
        relative = str(item["path"])
        if relative in seen:
            raise ValueError(f"duplicate implementation manifest entry: {relative}")
        seen.add(relative)
        path = PACKAGE_ROOT / relative
        if not path.is_file():
            raise FileNotFoundError(path)
        if sha256_file(path, str(item.get("hash_mode", "raw_v1"))) != str(item["sha256"]):
            raise ValueError(f"implementation hash mismatch: {path}")


def validate_protocol_contract(protocol: dict[str, Any]) -> None:
    if protocol.get("status") != "frozen_before_results":
        raise ValueError("protocol must be frozen before results are used")
    validate_implementation_manifest(protocol)
    contract = protocol["comparison_contract"]
    confirm_seeds = [int(value) for value in protocol["seeds"]]
    tuning_seeds = [int(value) for value in protocol["tuning"]["seeds"]]
    if len(confirm_seeds) != 8 or len(set(confirm_seeds)) != 8:
        raise ValueError("confirmatory protocol requires eight unique seeds")
    if not tuning_seeds or len(tuning_seeds) != len(set(tuning_seeds)):
        raise ValueError("tuning seeds must be nonempty and unique")
    if set(confirm_seeds).intersection(tuning_seeds):
        raise ValueError("tuning and confirmatory seeds must be disjoint")
    candidates = [float(value) for value in protocol["tuning"]["step_size_candidates"]]
    if (
        len(candidates) < 3
        or candidates != sorted(candidates)
        or len(candidates) != len(set(candidates))
        or any(not math.isfinite(value) or value <= 0.0 for value in candidates)
    ):
        raise ValueError("step-size grid must be finite, positive, unique, and sorted")
    shifts = [
        int(stream["eval_seed_shift"])
        for stream in protocol["tuning"]["streams"] + protocol["confirmatory_streams"]
    ]
    if len(shifts) != len(set(shifts)):
        raise ValueError("development and confirmatory evaluation shifts must be distinct")
    for name in (
        "maximum_initial_covariance_error",
        "maximum_initial_anchor_error",
        "maximum_initial_csm_error",
        "maximum_initial_objective_error",
    ):
        value = finite(contract[name], name)
        if value <= 0.0:
            raise ValueError(f"{name} must be positive")
    families = [str(value) for value in protocol.get("source_families", [])]
    if not families or len(families) != len(set(families)):
        raise ValueError("source families must be nonempty and unique")


def validate_trajectory(rows: list[dict[str, Any]], steps: int, label: str) -> None:
    if len(rows) != int(steps) + 1:
        raise ValueError(f"{label}: trajectory length mismatch")
    expected_steps = [float(value) for value in range(int(steps) + 1)]
    if [finite(row["step"], f"{label}/step") for row in rows] != expected_steps:
        raise ValueError(f"{label}: trajectory step mismatch")
    for row in rows:
        for metric in (
            "objective",
            "csm",
            "anchor",
            "power_gradient_norm",
            "factor_gradient_norm",
        ):
            finite(row[metric], f"{label}/{metric}")


def validate_curvature_rows(
    rows: list[dict[str, Any]], families: list[str], contract: dict[str, Any], label: str
) -> None:
    if sorted(str(row["case"]) for row in rows) != sorted(families):
        raise ValueError(f"{label}: curvature family set mismatch")
    center = float(contract["curvature_radius"])
    expected_radii = [0.5 * center, center, 2.0 * center]
    for row in rows:
        if "not a Hessian condition number" not in str(row.get("label")):
            raise ValueError(f"{label}: curvature diagnostic is mislabeled")
        if int(row["directions"]) != int(contract["curvature_directions"]):
            raise ValueError(f"{label}: curvature direction count mismatch")
        if float(row["radius"]) != center:
            raise ValueError(f"{label}: curvature radius mismatch")
        if [float(value) for value in row.get("radii", [])] != expected_radii:
            raise ValueError(f"{label}: curvature radius grid mismatch")
        for metric in (
            "signed_min",
            "signed_max",
            "negative_fraction",
            "absolute_p10",
            "absolute_median",
            "absolute_p90",
            "absolute_p90_over_p10",
            "median_relative_range_across_radii",
        ):
            finite(row[metric], f"{label}/{metric}")
        summaries = row.get("radius_summaries", [])
        if len(summaries) != 3:
            raise ValueError(f"{label}: curvature radius summary count mismatch")
        for expected_radius, summary in zip(expected_radii, summaries):
            if float(summary["radius"]) != expected_radius:
                raise ValueError(f"{label}: curvature radius summary order mismatch")
            for metric in (
                "signed_min",
                "signed_max",
                "negative_fraction",
                "absolute_p10",
                "absolute_median",
                "absolute_p90",
                "absolute_p90_over_p10",
            ):
                finite(summary[metric], f"{label}/{expected_radius:g}/{metric}")
            negative_fraction = float(summary["negative_fraction"])
            p10 = float(summary["absolute_p10"])
            median = float(summary["absolute_median"])
            p90 = float(summary["absolute_p90"])
            ratio = float(summary["absolute_p90_over_p10"])
            if not 0.0 <= negative_fraction <= 1.0:
                raise ValueError(f"{label}: curvature negative fraction is outside [0,1]")
            if not 0.0 <= p10 <= median <= p90:
                raise ValueError(f"{label}: curvature absolute quantiles are unordered")
            if ratio < 1.0 and p90 > 0.0:
                raise ValueError(f"{label}: curvature p90/p10 ratio is invalid")
        central = summaries[1]
        for metric in (
            "signed_min",
            "signed_max",
            "negative_fraction",
            "absolute_p10",
            "absolute_median",
            "absolute_p90",
            "absolute_p90_over_p10",
        ):
            if not math.isclose(
                float(row[metric]), float(central[metric]), rel_tol=1e-12, abs_tol=1e-15
            ):
                raise ValueError(f"{label}: central-radius curvature summary mismatch")
        if float(row["median_relative_range_across_radii"]) < 0.0:
            raise ValueError(f"{label}: negative curvature radius-instability metric")


def validate_tuning_result(
    result: dict[str, Any],
    protocol: dict[str, Any],
    protocol_sha: str,
    seed: int,
) -> dict[str, list[float]]:
    if result.get("phase") != "tune" or int(result.get("seed", -1)) != int(seed):
        raise ValueError(f"seed {seed}: phase/seed mismatch")
    if result.get("paper_evidence_eligible") is not False:
        raise ValueError(f"seed {seed}: tuning result cannot be paper evidence")
    if result.get("source_family_oracle_used") is not False:
        raise ValueError(f"seed {seed}: source-family oracle is forbidden")
    if result.get("tuning_lock_sha256") is not None:
        raise ValueError(f"seed {seed}: tuning result must not bind a confirmatory lock")
    if str(result.get("protocol_sha256")) != protocol_sha:
        raise ValueError(f"seed {seed}: protocol hash mismatch")
    if result.get("projective_equivalence") != projective_equivalence_metadata():
        raise ValueError(f"seed {seed}: projective-equivalence metadata mismatch")
    validate_runtime_versions(result, f"seed {seed}")

    contract = protocol["comparison_contract"]
    origins = [str(value) for value in contract["origins"]]
    representations = [str(value) for value in contract["representations"]]
    families = [str(value) for value in protocol["source_families"]]
    candidates = [float(value) for value in protocol["tuning"]["step_size_candidates"]]
    expected_keys = {f"{value:g}" for value in candidates}
    if set(result.get("training", {})) != set(origins):
        raise ValueError(f"seed {seed}: training origin set mismatch")
    if len({row["initial_state_sha256"] for row in result["training"].values()}) != 1:
        raise ValueError(f"seed {seed}: origin networks did not share initial weights")
    if len({int(row["parameter_count"]) for row in result["training"].values()}) != 1:
        raise ValueError(f"seed {seed}: unequal parameter count")
    for representation in representations:
        actual = [float(value) for value in result["step_sizes"][representation]]
        if actual != candidates:
            raise ValueError(f"seed {seed}/{representation}: tuning candidate order changed")

    collected = {representation: [] for representation in representations}
    expected_streams = {
        str(stream["name"]): stream for stream in protocol["tuning"]["streams"]
    }
    if set(result["streams"]) != set(expected_streams):
        raise ValueError(f"seed {seed}: tuning stream set mismatch")
    for stream_name, stream_contract in expected_streams.items():
        stream = result["streams"][stream_name]
        if int(stream["eval_seed_shift"]) != int(stream_contract["eval_seed_shift"]):
            raise ValueError(f"seed {seed}/{stream_name}: shift mismatch")
        if str(stream["geometry"]) != str(stream_contract["geometry"]):
            raise ValueError(f"seed {seed}/{stream_name}: geometry mismatch")
        if int(stream["eval_per_case"]) != int(stream_contract["eval_per_case"]):
            raise ValueError(f"seed {seed}/{stream_name}: sample-count mismatch")
        bounded_error(
            stream["maximum_initial_covariance_error"],
            contract["maximum_initial_covariance_error"],
            f"seed {seed}/{stream_name}/same-S0",
        )
        bounded_error(
            stream["maximum_initial_anchor_error"],
            contract["maximum_initial_anchor_error"],
            f"seed {seed}/{stream_name}/same-anchor",
        )
        bounded_error(
            stream["maximum_initial_csm_error"],
            contract["maximum_initial_csm_error"],
            f"seed {seed}/{stream_name}/same-initial-CSM",
        )
        bounded_error(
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
                validate_curvature_rows(
                    stream["empirical_directional_curvature"][origin][representation],
                    families,
                    contract,
                    f"{seed}/{stream_name}/{origin}/{representation}",
                )
                candidate_rows = stream["arms"][origin][representation]
                if set(candidate_rows) != expected_keys:
                    raise ValueError(
                        f"seed {seed}/{stream_name}/{origin}/{representation}: candidate set mismatch"
                    )
                for candidate in candidates:
                    key = f"{candidate:g}"
                    rows = candidate_rows[key]
                    if sorted(str(row["case"]) for row in rows) != sorted(families):
                        raise ValueError(
                            f"seed {seed}/{stream_name}/{origin}/{representation}/{key}: family set mismatch"
                        )
                    for row in rows:
                        label = f"{seed}/{stream_name}/{origin}/{representation}/{key}/{row['case']}"
                        validate_trajectory(row["trajectory"], int(contract["steps"]), label)
                        for metric in ("shape_l1", "fp_m20", "csm_error", "runtime_seconds"):
                            finite(row[metric], f"{label}/{metric}")
                        collected[representation].append(
                            (candidate, finite(row["trajectory"][-1]["objective"], label))
                        )
    return collected


def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--tuning-results-root", type=Path, required=True)
    parser.add_argument("--confirmatory-results-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.out.exists():
        raise FileExistsError(f"refusing to overwrite tuning lock: {args.out}")
    if args.confirmatory_results_root.exists() and any(
        args.confirmatory_results_root.rglob("result.json")
    ):
        raise ValueError("confirmatory results already exist; refusing to create a tuning lock")
    protocol, protocol_sha = load_json_snapshot(args.protocol)
    validate_protocol_contract(protocol)
    tune_seeds = [int(value) for value in protocol["tuning"]["seeds"]]
    discovered = {
        int(path.parent.name.removeprefix("seed_"))
        for path in args.tuning_results_root.glob("seed_*/result.json")
        if path.parent.name.removeprefix("seed_").isdigit()
    }
    if discovered != set(tune_seeds):
        raise ValueError(f"tuning seed set mismatch: {sorted(discovered)}")
    candidates = [float(value) for value in protocol["tuning"]["step_size_candidates"]]
    representations = [str(value) for value in protocol["comparison_contract"]["representations"]]
    all_values: dict[str, dict[float, list[float]]] = {
        representation: {candidate: [] for candidate in candidates}
        for representation in representations
    }
    inputs = []
    common_runtime_versions: dict[str, str] | None = None
    for seed in tune_seeds:
        path = args.tuning_results_root / f"seed_{seed}" / "result.json"
        if not path.is_file():
            raise FileNotFoundError(path)
        result, result_sha = load_json_snapshot(path)
        collected = validate_tuning_result(result, protocol, protocol_sha, seed)
        versions = validate_runtime_versions(result, f"seed {seed}")
        if common_runtime_versions is None:
            common_runtime_versions = versions
        elif versions != common_runtime_versions:
            raise ValueError("tuning jobs used different runtime versions")
        for representation, rows in collected.items():
            for candidate, objective in rows:
                all_values[representation][candidate].append(objective)
        inputs.append({"seed": seed, "path": str(path), "sha256": result_sha})

    selected: dict[str, float] = {}
    summaries: dict[str, Any] = {}
    for representation in representations:
        expected_count = (
            len(tune_seeds)
            * len(protocol["tuning"]["streams"])
            * len(protocol["comparison_contract"]["origins"])
            * len(protocol["source_families"])
        )
        candidate_means = {}
        for candidate in candidates:
            values = all_values[representation][candidate]
            if len(values) != expected_count:
                raise ValueError(
                    f"{representation}/{candidate:g}: expected {expected_count} objectives, got {len(values)}"
                )
            candidate_means[f"{candidate:g}"] = float(np.mean(values))
        winner = min(candidates, key=lambda value: (candidate_means[f"{value:g}"], value))
        if winner in (min(candidates), max(candidates)):
            raise ValueError(
                f"{representation}: selected step size {winner:g} is on the frozen grid boundary; "
                "the protocol forbids confirmatory execution"
            )
        selected[representation] = float(winner)
        summaries[representation] = {
            "candidate_terminal_objective_mean": candidate_means,
            "selected": float(winner),
            "observation_count_per_candidate": int(expected_count),
        }

    lock = {
        "schema_version": 1,
        "status": "locked_before_confirmatory_results",
        "paper_evidence_eligible": False,
        "protocol_sha256": protocol_sha,
        "selection_rule": protocol["tuning"]["selection_rule"],
        "tuning_seeds": tune_seeds,
        "step_size_candidates": candidates,
        "selected_step_size": selected,
        "selection_summary": summaries,
        "input_results": inputs,
        "confirmatory_results_absent_when_locked": True,
        "runtime_versions": common_runtime_versions,
        "projective_equivalence": projective_equivalence_metadata(),
    }
    if sha256_file(args.protocol) != protocol_sha:
        raise RuntimeError("protocol changed while the tuning lock was being created")
    validate_protocol_contract(protocol)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(lock, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(args.out)
    return lock


if __name__ == "__main__":
    main()
