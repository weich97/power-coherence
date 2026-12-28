#!/usr/bin/env python
"""Run a matched covariance-coordinate comparison on Acoular observations.

For each learned initializer origin, one trace-normalized complex source
covariance is mapped exactly into conventional and power--coherence
coordinates.  The two descriptions are then optimized against the same
Acoular-generated CSM with the same physical objective, rank, update count,
and Adam settings.  Step sizes are imported from the pre-existing internal
development lock; Acoular observations are never used for tuning.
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

import run_crosssim_acoular as crosssim  # noqa: E402
import run_power_coherence_smoke as engine  # noqa: E402
import run_projective_parameterization_control as base  # noqa: E402
from aero_loc_ml.projective_covariance_control import (  # noqa: E402
    covariance_diagonal_map,
    matched_initial_coordinates,
    projective_objective,
    refine_projective_coordinates,
    trace_normalized_covariance,
    trace_normalized_csm,
)
from aero_loc_ml.refiner_aware import best_scaled_relative_error  # noqa: E402
from aero_loc_ml.training import dynamic_range_false_positive_rate  # noqa: E402


ORIGINS = base.ORIGINS
REPRESENTATIONS = base.REPRESENTATIONS
CASES = ("points3", "coherent_pair")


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


def recursive_finite(value: Any) -> bool:
    if isinstance(value, dict):
        return all(recursive_finite(child) for child in value.values())
    if isinstance(value, list):
        return all(recursive_finite(child) for child in value)
    if isinstance(value, float):
        return math.isfinite(value)
    return True


def validate_protocol(protocol: dict[str, Any]) -> None:
    if protocol.get("status") != "frozen_before_results":
        raise ValueError("protocol is not frozen")
    if protocol.get("source_family_oracle_used") is not False:
        raise ValueError("source-family input is forbidden")
    seeds = [int(seed) for seed in protocol["seeds"]]
    if len(seeds) != 8 or len(set(seeds)) != 8:
        raise ValueError("the matched Acoular control requires eight unique seeds")
    contract = protocol["comparison_contract"]
    if contract["origins"] != list(ORIGINS):
        raise ValueError("initializer origins changed")
    if contract["representations"] != list(REPRESENTATIONS):
        raise ValueError("coordinate arms changed")
    if contract["anchor_target"] != "diag(S0)/trace(S0)":
        raise ValueError("anchor must be the common covariance diagonal")
    if int(contract["rank"]) != int(protocol["training_config"]["rank"]):
        raise ValueError("training and refinement ranks differ")
    if int(contract["steps"]) <= 0:
        raise ValueError("refinement budget must be positive")
    stream = protocol["acoular_stream"]
    if [str(case) for case in stream["cases"]] != list(CASES):
        raise ValueError("Acoular source-class contract changed")
    if int(stream["eval_per_case"]) <= 0:
        raise ValueError("Acoular per-class budget must be positive")
    tuning = protocol["imported_tuning"]
    if set(tuning["selected_step_size"]) != set(REPRESENTATIONS):
        raise ValueError("tuning lock must supply both coordinate step sizes")
    if any(
        not math.isfinite(float(tuning["selected_step_size"][representation]))
        or float(tuning["selected_step_size"][representation]) <= 0.0
        for representation in REPRESENTATIONS
    ):
        raise ValueError("invalid imported step size")
    manifest = protocol.get("implementation_files", [])
    if not manifest:
        raise ValueError("implementation manifest is missing")
    for item in manifest:
        path = PACKAGE_ROOT / str(item["path"])
        if not path.is_file():
            raise FileNotFoundError(path)
        if sha256_file(path, str(item.get("hash_mode", "raw_v1"))) != str(item["sha256"]):
            raise ValueError(f"implementation hash mismatch: {path}")


def validate_imported_tuning(protocol: dict[str, Any]) -> tuple[dict[str, float], str]:
    tuning = protocol["imported_tuning"]
    lock_path = PACKAGE_ROOT / str(tuning["lock_path"])
    lock, lock_sha = load_json_snapshot(lock_path)
    if lock_sha != str(tuning["lock_sha256"]):
        raise ValueError("imported tuning-lock hash mismatch")
    if lock.get("status") != "locked_before_confirmatory_results":
        raise ValueError("imported tuning lock is not final")
    if str(lock.get("protocol_sha256")) != str(tuning["source_protocol_sha256"]):
        raise ValueError("imported tuning lock belongs to another source protocol")
    selected = {key: float(value) for key, value in lock["selected_step_size"].items()}
    expected = {key: float(value) for key, value in tuning["selected_step_size"].items()}
    if selected != expected:
        raise ValueError("protocol step sizes do not match the imported lock")
    return expected, lock_sha


def build_acoular_batches(protocol: dict[str, Any], args, grid, mic_t, grid_t) -> dict[str, dict]:
    stream = protocol["acoular_stream"]
    config = stream["generator_config"]
    acoular_config = SimpleNamespace(
        fs=float(config["fs"]),
        block=int(config["block"]),
        duration_s=float(config["duration_s"]),
        noise_frac=float(config["noise_frac"]),
    )
    batches: dict[str, dict] = {}
    for case_index, case in enumerate(CASES):
        rng = np.random.default_rng(
            int(args.seed) + int(stream["eval_seed_shift"]) + 1009 * int(case_index)
        )
        rows = [
            crosssim.make_cross_observation(
                case, grid, mic_t, grid_t, args, acoular_config, rng
            )
            for _ in range(int(stream["eval_per_case"]))
        ]
        batches[case] = engine.benchmark.stack_rows(rows)
    return batches


def _finite_max(current: float, value: torch.Tensor | float, label: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise FloatingPointError(f"{label} is non-finite")
    return max(float(current), number)


def evaluate(
    protocol: dict[str, Any],
    args,
    trained,
    batches: dict[str, dict],
    step_sizes: dict[str, float],
) -> tuple[list[dict[str, Any]], dict[str, float]]:
    contract = protocol["comparison_contract"]
    rows: list[dict[str, Any]] = []
    maxima = {
        "initial_covariance": 0.0,
        "initial_anchor": 0.0,
        "initial_csm": 0.0,
        "initial_objective": 0.0,
    }
    for origin_name, (prior, head, native_representation, adapter) in trained.items():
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
                optimizer_power = {
                    representation: torch.softmax(
                        torch.log(coordinates[representation][0]), dim=-1
                    )
                    for representation in REPRESENTATIONS
                }
                covariances = {
                    representation: trace_normalized_covariance(
                        optimizer_power[representation],
                        coordinates[representation][1],
                        representation,
                    )
                    for representation in REPRESENTATIONS
                }
                maxima["initial_covariance"] = _finite_max(
                    maxima["initial_covariance"],
                    torch.max(
                        torch.abs(
                            covariances["legacy"] - covariances["power_coherence"]
                        )
                    ),
                    "initial covariance mismatch",
                )
                anchor_map = covariance_diagonal_map(
                    optimizer_power["power_coherence"],
                    coordinates["power_coherence"][1],
                    "power_coherence",
                ).detach()
                legacy_anchor = covariance_diagonal_map(
                    optimizer_power["legacy"], coordinates["legacy"][1], "legacy"
                )
                maxima["initial_anchor"] = _finite_max(
                    maxima["initial_anchor"],
                    torch.max(torch.abs(anchor_map - legacy_anchor)),
                    "initial anchor mismatch",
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
                maxima["initial_csm"] = _finite_max(
                    maxima["initial_csm"],
                    torch.max(
                        torch.abs(
                            initial_csms["legacy"]
                            - initial_csms["power_coherence"]
                        )
                    ),
                    "initial CSM mismatch",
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
                maxima["initial_objective"] = _finite_max(
                    maxima["initial_objective"],
                    torch.abs(
                        initial_objectives["legacy"]
                        - initial_objectives["power_coherence"]
                    ),
                    "initial objective mismatch",
                )

            target = engine.normalize_nonnegative_power(batch["target_power"])
            for representation in REPRESENTATIONS:
                initial_power, initial_factor = coordinates[representation]
                started = time.perf_counter()
                final_map, final_csm, trajectory = refine_projective_coordinates(
                    batch["Cs"],
                    batch["Hs"],
                    initial_power,
                    initial_factor,
                    representation=representation,
                    anchor_map=anchor_map,
                    steps=int(contract["steps"]),
                    step_size=float(step_sizes[representation]),
                    anchor_weight=float(contract["anchor_weight"]),
                    beta1=float(contract["adam_beta1"]),
                    beta2=float(contract["adam_beta2"]),
                    epsilon=float(contract["adam_epsilon"]),
                )
                final_map = engine.normalize_nonnegative_power(final_map)
                row = {
                    "origin": origin_name,
                    "case": case,
                    "representation": representation,
                    "sample_count": int(target.shape[0]),
                    "step_size": float(step_sizes[representation]),
                    "initial_objective": float(trajectory[0]["objective"]),
                    "terminal_objective": float(trajectory[-1]["objective"]),
                    "terminal_csm_error": float(
                        best_scaled_relative_error(batch["Cs"], final_csm)
                    ),
                    "terminal_shape_l1": float(
                        torch.mean(torch.sum(torch.abs(final_map - target), dim=-1))
                    ),
                    "terminal_fp_m20": float(
                        dynamic_range_false_positive_rate(
                            final_map, target, threshold_db=-20.0
                        )
                    ),
                    "runtime_seconds": float(time.perf_counter() - started),
                    "objective_by_step": [
                        float(point["objective"]) for point in trajectory
                    ],
                }
                if not recursive_finite(row):
                    raise FloatingPointError(
                        f"{origin_name}/{case}/{representation} produced non-finite output"
                    )
                rows.append(row)

    tolerances = contract["same_s0_tolerances"]
    for name, value in maxima.items():
        if value > float(tolerances[name]):
            raise AssertionError(f"same-S0 invariant {name} failed: {value}")
    return rows, maxima


def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--protocol",
        type=Path,
        default=PACKAGE_ROOT
        / "evidence"
        / "acoular_projective_coordinate_control_protocol.json",
    )
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--preflight", action="store_true")
    cli = parser.parse_args(argv)

    protocol, protocol_sha = load_json_snapshot(cli.protocol)
    validate_protocol(protocol)
    step_sizes, tuning_lock_sha = validate_imported_tuning(protocol)
    if int(cli.seed) not in [int(seed) for seed in protocol["seeds"]]:
        raise ValueError(f"seed {cli.seed} is not assigned to this control")
    if cli.preflight:
        result = {
            "preflight": "passed",
            "seed": int(cli.seed),
            "protocol_sha256": protocol_sha,
            "tuning_lock_sha256": tuning_lock_sha,
            "step_sizes": step_sizes,
            "acoular_version": str(getattr(crosssim.acoular, "__version__", "unknown")),
        }
        print(json.dumps(result, sort_keys=True))
        return result
    if cli.out.exists():
        raise FileExistsError(f"refusing to overwrite {cli.out}")
    if cli.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")

    torch.set_num_threads(int(protocol.get("torch_num_threads", 1)))
    args = base.build_args(protocol, int(cli.seed), str(cli.device))
    grid, mic_t, grid_t = engine.make_geometry(args)
    trained, training_records = base.train_origins(args, grid, mic_t, grid_t)
    batches = build_acoular_batches(protocol, args, grid, mic_t, grid_t)
    rows, maxima = evaluate(protocol, args, trained, batches, step_sizes)
    result = {
        "schema_version": 1,
        "experiment": "acoular_same_s0_projective_coordinate_control",
        "completed": True,
        "seed": int(cli.seed),
        "protocol_sha256": protocol_sha,
        "tuning_lock_sha256": tuning_lock_sha,
        "source_family_oracle_used": False,
        "conditioning_contract": "observable_only_v1",
        "acoular_version": str(getattr(crosssim.acoular, "__version__", "unknown")),
        "shared_parameter_count": next(
            iter({record["parameter_count"] for record in training_records.values()})
        ),
        "training": training_records,
        "step_sizes": step_sizes,
        "stream": copy.deepcopy(protocol["acoular_stream"]),
        "maximum_same_s0_error": maxima,
        "rows": rows,
    }
    if not recursive_finite(result):
        raise FloatingPointError("result contains NaN or infinity")
    if sha256_file(cli.protocol) != protocol_sha:
        raise RuntimeError("protocol changed during execution")
    if validate_imported_tuning(protocol)[1] != tuning_lock_sha:
        raise RuntimeError("tuning lock changed during execution")
    validate_protocol(protocol)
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
