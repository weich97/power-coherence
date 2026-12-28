#!/usr/bin/env python
"""Run a same-S0, same-objective covariance-coordinate comparison.

This runner is intentionally separate from the existing power--coherence study.
For each native initializer, it maps one physical covariance into conventional
and power--coherence coordinates, applies the same covariance-diagonal anchor,
and records the complete fixed-step optimization trajectory.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
PACKAGE_ROOT = ROOT.parents[1]
SRC = ROOT / "src"
SCRIPTS = ROOT / "scripts"
for search_path in (SRC, SCRIPTS):
    if str(search_path) not in sys.path:
        sys.path.insert(0, str(search_path))

import run_power_coherence_smoke as engine  # noqa: E402
from aero_loc_ml.geometry import multi_arm_spiral_array  # noqa: E402
from aero_loc_ml.projective_covariance_control import (  # noqa: E402
    covariance_diagonal_map,
    empirical_directional_curvature,
    matched_initial_coordinates,
    projective_objective,
    projective_equivalence_metadata,
    refine_projective_coordinates,
    trace_normalized_covariance,
    trace_normalized_csm,
)
from aero_loc_ml.refiner_aware import best_scaled_relative_error  # noqa: E402
from aero_loc_ml.training import dynamic_range_false_positive_rate  # noqa: E402


ORIGINS = {
    "legacy_trained": ("legacy_raw", "legacy"),
    "power_coherence_trained": ("separated_raw", "power_coherence"),
}
REPRESENTATIONS = ("legacy", "power_coherence")


def sha256_file(path: Path, hash_mode: str = "raw_v1") -> str:
    digest = hashlib.sha256()
    raw = path.read_bytes()
    if hash_mode == "text_lf_v1":
        raw = raw.replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    elif hash_mode != "raw_v1":
        raise ValueError(f"unsupported hash mode: {hash_mode}")
    digest.update(raw)
    return digest.hexdigest()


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


def recursive_finite(value: Any) -> bool:
    if isinstance(value, dict):
        return all(recursive_finite(item) for item in value.values())
    if isinstance(value, list):
        return all(recursive_finite(item) for item in value)
    if isinstance(value, float):
        return math.isfinite(value)
    return True


def update_finite_max(current: float, value: torch.Tensor | float, label: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise FloatingPointError(f"{label} is non-finite")
    return max(float(current), number)


def validate_protocol(protocol: dict[str, Any], *, allow_draft: bool) -> None:
    allowed_statuses = (
        {"draft_unexecuted", "frozen_before_results"}
        if allow_draft
        else {"frozen_before_results"}
    )
    if str(protocol.get("status")) not in allowed_statuses:
        raise ValueError(f"protocol status must be one of {sorted(allowed_statuses)}")
    if protocol.get("paper_evidence_eligible") is not False:
        raise ValueError("new results remain ineligible until the full control is complete")
    contract = protocol["comparison_contract"]
    if contract["origins"] != list(ORIGINS):
        raise ValueError("initializer-origin contract changed")
    if contract["representations"] != list(REPRESENTATIONS):
        raise ValueError("representation contract changed")
    if contract["anchor_target"] != "diag(S0)/trace(S0)":
        raise ValueError("anchor must be the common covariance diagonal")
    if int(contract["rank"]) <= 0 or int(contract["steps"]) < 0:
        raise ValueError("rank and steps must be valid")
    if int(protocol["training_config"]["rank"]) != int(contract["rank"]):
        raise ValueError("training and refinement ranks differ")
    if [str(value) for value in protocol["source_families"]] != list(engine.benchmark.CASES):
        raise ValueError("source-family contract differs from the simulator")
    if not 3 <= int(contract["curvature_directions"]) <= 64:
        raise ValueError("invalid directional-curvature budget")
    if not 1e-5 <= float(contract["curvature_radius"]) <= 0.125:
        raise ValueError("invalid directional-curvature radius")
    confirm_seeds = [int(value) for value in protocol["seeds"]]
    tuning_seeds = [int(value) for value in protocol["tuning"]["seeds"]]
    if len(confirm_seeds) != 8 or len(set(confirm_seeds)) != 8:
        raise ValueError("confirmatory protocol requires eight unique seeds")
    if not tuning_seeds or len(set(tuning_seeds)) != len(tuning_seeds):
        raise ValueError("tuning seeds must be nonempty and unique")
    if set(confirm_seeds).intersection(tuning_seeds):
        raise ValueError("tuning and confirmatory seeds must be disjoint")
    candidates = [float(value) for value in protocol["tuning"]["step_size_candidates"]]
    if (
        len(candidates) < 3
        or len(set(candidates)) != len(candidates)
        or candidates != sorted(candidates)
        or any(not math.isfinite(value) or value <= 0.0 for value in candidates)
    ):
        raise ValueError("step-size grid must be finite, positive, unique, and sorted")
    tuning_shifts = [int(stream["eval_seed_shift"]) for stream in protocol["tuning"]["streams"]]
    confirm_shifts = [
        int(stream["eval_seed_shift"]) for stream in protocol["confirmatory_streams"]
    ]
    if len(set(tuning_shifts + confirm_shifts)) != len(tuning_shifts + confirm_shifts):
        raise ValueError("development and confirmatory evaluation shifts must be distinct")
    for tolerance_name in (
        "maximum_initial_covariance_error",
        "maximum_initial_anchor_error",
        "maximum_initial_csm_error",
        "maximum_initial_objective_error",
    ):
        tolerance = float(contract[tolerance_name])
        if not math.isfinite(tolerance) or tolerance <= 0.0:
            raise ValueError(f"invalid tolerance: {tolerance_name}")
    if protocol.get("source_family_oracle_used") is not False:
        raise ValueError("source-family input is forbidden")
    manifest = protocol.get("implementation_files", [])
    if not manifest:
        raise ValueError("implementation manifest is missing")
    paths = [str(item["path"]) for item in manifest]
    if len(set(paths)) != len(paths):
        raise ValueError("implementation manifest contains duplicate paths")
    for item in manifest:
        path = PACKAGE_ROOT / str(item["path"])
        if not path.is_file():
            raise FileNotFoundError(path)
        expected = str(item.get("sha256", ""))
        if expected and sha256_file(path, str(item.get("hash_mode", "raw_v1"))) != expected:
            raise ValueError(f"implementation hash mismatch: {path}")


def build_args(protocol: dict[str, Any], seed: int, device: str) -> SimpleNamespace:
    values = copy.deepcopy(protocol["training_config"])
    values.update(
        {
            "seed": int(seed),
            "device": str(device),
            "train_seed_shift": int(protocol["training_seed_shift"]),
            "anchor_weight": float(protocol["comparison_contract"]["anchor_weight"]),
            "eval_anchor_sweep": str(protocol["comparison_contract"]["anchor_weight"]),
        }
    )
    return SimpleNamespace(**values)


def geometry_for_stream(stream: dict[str, Any], args, grid, circular_mics, grid_t):
    geometry = str(stream["geometry"])
    if geometry == "circular":
        return circular_mics, grid_t
    if geometry == "spiral":
        microphones = multi_arm_spiral_array(
            radius_m=float(args.array_radius), n_mics=int(args.n_mics)
        )
        return torch.as_tensor(microphones, dtype=torch.float32), grid_t
    raise ValueError(f"unsupported geometry: {geometry}")


def step_sizes_for_phase(
    protocol: dict[str, Any],
    phase: str,
    lock_path: Path | None,
    protocol_sha256: str,
) -> tuple[dict[str, list[float]], str | None]:
    if phase == "tune":
        candidates = [float(value) for value in protocol["tuning"]["step_size_candidates"]]
        if not candidates or any(not math.isfinite(value) or value <= 0.0 for value in candidates):
            raise ValueError("invalid step-size candidates")
        return {representation: candidates for representation in REPRESENTATIONS}, None
    if lock_path is None:
        raise ValueError("confirm phase requires --tuning-lock")
    lock, lock_sha = load_json_snapshot(lock_path)
    if lock.get("status") != "locked_before_confirmatory_results":
        raise ValueError("tuning lock is not final")
    if str(lock.get("protocol_sha256")) != protocol_sha256:
        raise ValueError("tuning lock belongs to another protocol")
    selected = lock["selected_step_size"]
    resolved = {representation: [float(selected[representation])] for representation in REPRESENTATIONS}
    if any(not math.isfinite(values[0]) or values[0] <= 0.0 for values in resolved.values()):
        raise ValueError("tuning lock contains an invalid step size")
    return resolved, lock_sha


def train_origins(args, grid, circular_mics, grid_t):
    known = {
        name: (representation, training, adapter)
        for name, representation, training, adapter in engine.ARMS
    }
    trained = {}
    records = {}
    for origin_name, (arm_name, native_representation) in ORIGINS.items():
        representation, training, adapter = known[arm_name]
        if representation != native_representation or training != "raw":
            raise ValueError(f"unexpected engine contract for {arm_name}")
        prior, head, record = engine.train_arm(
            arm_name,
            representation,
            training,
            adapter,
            args,
            grid,
            circular_mics,
            grid_t,
        )
        trained[origin_name] = (prior, head, native_representation, adapter)
        records[origin_name] = record
    if len({row["initial_state_sha256"] for row in records.values()}) != 1:
        raise AssertionError("origin networks did not share their initial weights")
    if len({row["parameter_count"] for row in records.values()}) != 1:
        raise AssertionError("origin networks do not have equal parameter counts")
    return trained, records


def evaluate_stream(
    protocol: dict[str, Any],
    args,
    stream: dict[str, Any],
    trained,
    grid,
    circular_mics,
    grid_t,
    step_sizes: dict[str, list[float]],
) -> dict[str, Any]:
    stream_args = copy.deepcopy(args)
    stream_args.eval_seed_shift = int(stream["eval_seed_shift"])
    stream_args.eval_per_case = int(stream["eval_per_case"])
    microphones, stream_grid_t = geometry_for_stream(
        stream, stream_args, grid, circular_mics, grid_t
    )
    batches = engine.fixed_eval_batches(
        stream_args, grid, microphones, stream_grid_t
    )
    contract = protocol["comparison_contract"]
    arms: dict[str, Any] = {}
    curvature: dict[str, Any] = {}
    maximum_s0_error = 0.0
    maximum_anchor_error = 0.0
    maximum_initial_csm_error = 0.0
    maximum_initial_objective_error = 0.0
    for origin_name, (prior, head, native_representation, adapter) in trained.items():
        origin_rows: dict[str, Any] = {representation: {} for representation in REPRESENTATIONS}
        origin_curvature: dict[str, list[dict[str, Any]]] = {
            representation: [] for representation in REPRESENTATIONS
        }
        for case, raw_batch in batches.items():
            batch = engine.move_batch(raw_batch, args.device)
            with torch.no_grad():
                native_power, native_factor = engine.initializer_outputs(
                    prior, head, batch, adapter
                )
                coordinates = matched_initial_coordinates(
                    native_power,
                    native_factor,
                    origin=native_representation,
                )
                optimizer_power = {}
                for representation in REPRESENTATIONS:
                    coordinate_power = coordinates[representation][0]
                    if torch.any(coordinate_power <= 0.0):
                        raise AssertionError(
                            f"{origin_name}/{case}/{representation}: nonpositive initial power"
                        )
                    optimizer_power[representation] = torch.softmax(
                        torch.log(coordinate_power), dim=-1
                    )
                legacy_covariance = trace_normalized_covariance(
                    optimizer_power["legacy"],
                    coordinates["legacy"][1],
                    "legacy",
                )
                separated_covariance = trace_normalized_covariance(
                    optimizer_power["power_coherence"],
                    coordinates["power_coherence"][1],
                    "power_coherence",
                )
                maximum_s0_error = update_finite_max(
                    maximum_s0_error,
                    torch.max(torch.abs(legacy_covariance - separated_covariance)),
                    "initial covariance error",
                )
                anchor_map = covariance_diagonal_map(
                    coordinates["power_coherence"][0],
                    coordinates["power_coherence"][1],
                    "power_coherence",
                ).detach()
                legacy_anchor = covariance_diagonal_map(
                    coordinates["legacy"][0],
                    coordinates["legacy"][1],
                    "legacy",
                )
                maximum_anchor_error = update_finite_max(
                    maximum_anchor_error,
                    torch.max(torch.abs(anchor_map - legacy_anchor)),
                    "initial anchor error",
                )
                initial_csms = {
                    representation: trace_normalized_csm(
                        batch["Hs"],
                        optimizer_power[representation],
                        coordinates[representation][1],
                        representation,
                    )
                    for representation in REPRESENTATIONS
                }
                maximum_initial_csm_error = update_finite_max(
                    maximum_initial_csm_error,
                    torch.max(
                        torch.abs(
                            initial_csms["legacy"]
                            - initial_csms["power_coherence"]
                        )
                    ),
                    "initial CSM error",
                )
                initial_objectives = {
                    representation: projective_objective(
                        batch["Cs"],
                        batch["Hs"],
                        optimizer_power[representation],
                        coordinates[representation][1],
                        representation=representation,
                        anchor_map=anchor_map,
                        anchor_weight=float(contract["anchor_weight"]),
                    )[0]
                    for representation in REPRESENTATIONS
                }
                maximum_initial_objective_error = update_finite_max(
                    maximum_initial_objective_error,
                    torch.abs(
                        initial_objectives["legacy"]
                        - initial_objectives["power_coherence"]
                    ),
                    "initial objective error",
                )
            target = engine.normalize_nonnegative_power(batch["target_power"])
            step_zero_objectives: dict[str, float] = {}
            for representation in REPRESENTATIONS:
                initial_power, initial_factor = coordinates[representation]
                diagnostic = empirical_directional_curvature(
                    batch["Cs"][0],
                    batch["Hs"][0],
                    initial_power[0],
                    initial_factor[0],
                    representation=representation,
                    anchor_map=anchor_map[0],
                    anchor_weight=float(contract["anchor_weight"]),
                    directions=int(contract["curvature_directions"]),
                    radius=float(contract["curvature_radius"]),
                    seed=(
                        int(args.seed)
                        + int(stream["eval_seed_shift"])
                        + int(contract["curvature_seed_offset"])
                        + 1009 * list(batches).index(case)
                    ),
                )
                diagnostic["case"] = case
                origin_curvature[representation].append(diagnostic)
                for step_size in step_sizes[representation]:
                    started = time.perf_counter()
                    final_map, final_csm, trajectory = refine_projective_coordinates(
                        batch["Cs"],
                        batch["Hs"],
                        initial_power,
                        initial_factor,
                        representation=representation,
                        anchor_map=anchor_map,
                        steps=int(contract["steps"]),
                        step_size=float(step_size),
                        anchor_weight=float(contract["anchor_weight"]),
                        beta1=float(contract["adam_beta1"]),
                        beta2=float(contract["adam_beta2"]),
                        epsilon=float(contract["adam_epsilon"]),
                    )
                    key = f"{float(step_size):g}"
                    if representation not in step_zero_objectives:
                        step_zero_objectives[representation] = float(
                            trajectory[0]["objective"]
                        )
                    origin_rows[representation].setdefault(key, []).append(
                        {
                            "case": case,
                            "shape_l1": float(
                                torch.mean(torch.sum(torch.abs(final_map - target), dim=-1))
                            ),
                            "fp_m20": float(
                                dynamic_range_false_positive_rate(
                                    final_map, target, threshold_db=-20.0
                                )
                            ),
                            "csm_error": float(
                                best_scaled_relative_error(batch["Cs"], final_csm)
                            ),
                            "runtime_seconds": float(time.perf_counter() - started),
                            "trajectory": trajectory,
                        }
                    )
            maximum_initial_objective_error = update_finite_max(
                maximum_initial_objective_error,
                abs(
                    step_zero_objectives["legacy"]
                    - step_zero_objectives["power_coherence"]
                ),
                "optimizer step-zero objective error",
            )
        arms[origin_name] = origin_rows
        curvature[origin_name] = origin_curvature
    if maximum_s0_error > float(contract["maximum_initial_covariance_error"]):
        raise AssertionError(f"same-S0 invariant failed: {maximum_s0_error}")
    if maximum_anchor_error > float(contract["maximum_initial_anchor_error"]):
        raise AssertionError(f"same-anchor invariant failed: {maximum_anchor_error}")
    if maximum_initial_csm_error > float(contract["maximum_initial_csm_error"]):
        raise AssertionError(f"same-initial-CSM invariant failed: {maximum_initial_csm_error}")
    if maximum_initial_objective_error > float(contract["maximum_initial_objective_error"]):
        raise AssertionError(
            f"same-initial-objective invariant failed: {maximum_initial_objective_error}"
        )
    return {
        "geometry": str(stream["geometry"]),
        "eval_seed_shift": int(stream["eval_seed_shift"]),
        "eval_per_case": int(stream["eval_per_case"]),
        "maximum_initial_covariance_error": float(maximum_s0_error),
        "maximum_initial_anchor_error": float(maximum_anchor_error),
        "maximum_initial_csm_error": float(maximum_initial_csm_error),
        "maximum_initial_objective_error": float(maximum_initial_objective_error),
        "arms": arms,
        "empirical_directional_curvature": curvature,
    }


def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--protocol",
        type=Path,
        default=PACKAGE_ROOT / "evidence" / "projective_parameterization_control_protocol.json",
    )
    parser.add_argument("--phase", choices=["tune", "confirm"], required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--tuning-lock", type=Path)
    parser.add_argument("--preflight", action="store_true")
    cli = parser.parse_args(argv)

    protocol, protocol_sha = load_json_snapshot(cli.protocol)
    validate_protocol(protocol, allow_draft=bool(cli.preflight))
    seeds = [int(value) for value in protocol["seeds"]]
    phase = str(cli.phase)
    allowed_seeds = (
        [int(value) for value in protocol["tuning"]["seeds"]]
        if phase == "tune"
        else seeds
    )
    if int(cli.seed) not in allowed_seeds:
        raise ValueError(f"seed {cli.seed} is not assigned to phase {phase}")
    if cli.preflight:
        result = {
            "preflight": "passed",
            "phase": str(cli.phase),
            "seed": int(cli.seed),
            "protocol_status": str(protocol["status"]),
            "protocol_sha256": protocol_sha,
        }
        print(json.dumps(result, sort_keys=True))
        return result
    if cli.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    if cli.out.exists():
        raise FileExistsError(f"refusing to overwrite {cli.out}")
    step_sizes, tuning_lock_sha = step_sizes_for_phase(
        protocol, phase, cli.tuning_lock, protocol_sha
    )
    streams = protocol["tuning"]["streams"] if phase == "tune" else protocol["confirmatory_streams"]

    torch.set_num_threads(int(protocol.get("torch_num_threads", 1)))
    args = build_args(protocol, int(cli.seed), str(cli.device))
    grid, circular_mics, grid_t = engine.make_geometry(args)
    trained, training_records = train_origins(args, grid, circular_mics, grid_t)
    evaluated = {
        str(stream["name"]): evaluate_stream(
            protocol,
            args,
            stream,
            trained,
            grid,
            circular_mics,
            grid_t,
            step_sizes,
        )
        for stream in streams
    }
    result = {
        "schema_version": 1,
        "experiment": "same_s0_projective_parameterization_control",
        "paper_evidence_eligible": False,
        "phase": phase,
        "seed": int(cli.seed),
        "protocol_sha256": protocol_sha,
        "tuning_lock_sha256": tuning_lock_sha,
        "source_family_oracle_used": False,
        "runtime_versions": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "torch": torch.__version__,
        },
        "projective_equivalence": projective_equivalence_metadata(),
        "shared_parameter_count": next(
            iter({row["parameter_count"] for row in training_records.values()})
        ),
        "training": training_records,
        "step_sizes": step_sizes,
        "streams": evaluated,
    }
    if not recursive_finite(result):
        raise FloatingPointError("result contains NaN or infinity")
    if sha256_file(cli.protocol) != protocol_sha:
        raise RuntimeError("protocol changed during execution")
    validate_protocol(protocol, allow_draft=False)
    if phase == "confirm" and (
        cli.tuning_lock is None or sha256_file(cli.tuning_lock) != tuning_lock_sha
    ):
        raise RuntimeError("tuning lock changed during execution")
    cli.out.parent.mkdir(parents=True, exist_ok=True)
    cli.out.write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(cli.out)
    return result


if __name__ == "__main__":
    main()
