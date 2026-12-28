#!/usr/bin/env python
"""Run optimizer and budget controls for matched projective coordinates.

The experiment reuses the frozen same-S0 data streams and initializer training
configuration.  It changes only the test-time optimizer/budget layer: Adam is
run with the previously locked learning rates, vanilla SGD is tuned on the
previously designated development seeds, and confirmatory trajectories extend
to 320 updates.  Every paired coordinate arm starts from the same unit-trace
source covariance and uses the same covariance-level objective and anchor.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import sys
import time
from itertools import product
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
PACKAGE_ROOT = ROOT.parents[1]
SRC = ROOT / "src"
SCRIPTS = ROOT / "scripts"
for search_path in (SRC, SCRIPTS):
    if str(search_path) not in sys.path:
        sys.path.insert(0, str(search_path))

import run_projective_parameterization_control as base  # noqa: E402
from aero_loc_ml.projective_covariance_control import (  # noqa: E402
    covariance_diagonal_map,
    matched_initial_coordinates,
    projective_equivalence_metadata,
    projective_objective,
    trace_normalized_covariance,
    trace_normalized_csm,
)
from aero_loc_ml.training import dynamic_range_false_positive_rate  # noqa: E402


REPRESENTATIONS = ("legacy", "power_coherence")
OPTIMIZERS = ("adam", "sgd")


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
        return all(recursive_finite(item) for item in value.values())
    if isinstance(value, list):
        return all(recursive_finite(item) for item in value)
    if isinstance(value, float):
        return math.isfinite(value)
    return True


def _validate_positive_grid(values: Iterable[float], label: str) -> list[float]:
    resolved = [float(value) for value in values]
    if (
        len(resolved) < 2
        or resolved != sorted(resolved)
        or len(set(resolved)) != len(resolved)
        or any(not math.isfinite(value) or value <= 0.0 for value in resolved)
    ):
        raise ValueError(f"{label} must be finite, positive, unique, and sorted")
    return resolved


def validate_protocol(protocol: dict[str, Any], *, allow_draft: bool) -> None:
    allowed = {"draft_unexecuted", "frozen_before_development"} if allow_draft else {
        "frozen_before_development"
    }
    if protocol.get("status") not in allowed:
        raise ValueError(f"invalid protocol status: {protocol.get('status')}")
    if protocol.get("paper_evidence_eligible") is not False:
        raise ValueError("results remain ineligible until strict aggregation completes")
    if protocol.get("source_family_oracle_used") is not False:
        raise ValueError("source-family conditioning is forbidden")
    contract = protocol["comparison_contract"]
    if contract["origins"] != list(base.ORIGINS):
        raise ValueError("initializer origins differ from the same-S0 control")
    if contract["representations"] != list(REPRESENTATIONS):
        raise ValueError("representation contract changed")
    if contract["optimizers"] != list(OPTIMIZERS):
        raise ValueError("optimizer contract changed")
    budgets = [int(value) for value in contract["update_budgets"]]
    if budgets != [20, 40, 80, 160, 320]:
        raise ValueError("the required update-budget ladder is 20/40/80/160/320")
    if int(contract["rank"]) != int(protocol["training_config"]["rank"]):
        raise ValueError("training and refinement ranks differ")
    if int(contract["rank"]) != 6:
        raise ValueError("the matched rank must remain six")
    if float(contract["anchor_weight"]) != 0.05:
        raise ValueError("the common covariance-diagonal anchor changed")
    if contract["anchor_target"] != "diag(S0)/trace(S0)":
        raise ValueError("the anchor target must be the common physical diagonal")
    if contract["objective"] != (
        "best_scaled_relative_CSM_error(C,HSH*) + "
        "lambda*D(diag(S)/trace(S),diag(S0)/trace(S0))"
    ):
        raise ValueError("the physical objective changed")
    if contract["equal_wall_clock_rule"] != (
        "Within each matched Adam pair, use the geometric mean of the two measured "
        "time-to-80-update values as the common target and select the closest recorded "
        "endpoint from each trajectory; reject the aggregate if either trajectory does "
        "not bracket that target."
    ):
        raise ValueError("equal-wall-clock selection rule changed")
    if contract["timing_scope"] != (
        "CPU perf_counter from the start of step-zero endpoint evaluation through each "
        "recorded post-update endpoint, including the identical objective and map metrics"
    ):
        raise ValueError("timing scope changed")
    if contract["gradient_evaluations_per_budget"] != {
        "20": 20,
        "40": 40,
        "80": 80,
        "160": 160,
        "320": 320,
    }:
        raise ValueError("gradient-evaluation accounting changed")
    timing = protocol["timing_replay"]
    if int(timing["maximum_updates"]) != 160:
        raise ValueError("timing replay must bracket the 80-update target with 160 updates")
    if int(timing["maximum_concurrent_processes"]) != 1:
        raise ValueError("formal timing replay must run one process at a time")
    if not 0.0 < float(timing["maximum_relative_endpoint_slack"]) <= 0.05:
        raise ValueError("invalid equal-time endpoint-slack tolerance")
    _validate_positive_grid(protocol["development"]["sgd_step_size_candidates"], "SGD grid")
    confirm_seeds = [int(value) for value in protocol["confirmatory_seeds"]]
    develop_seeds = [int(value) for value in protocol["development"]["seeds"]]
    if len(confirm_seeds) != 8 or len(set(confirm_seeds)) != 8:
        raise ValueError("eight unique confirmatory seeds are required")
    if len(develop_seeds) != 3 or len(set(develop_seeds)) != 3:
        raise ValueError("three unique development seeds are required")
    if set(confirm_seeds).intersection(develop_seeds):
        raise ValueError("development and confirmatory seeds overlap")
    expected_families = list(base.engine.benchmark.CASES)
    if protocol["source_families"] != expected_families:
        raise ValueError("source-family set changed")
    shifts = [int(protocol["development"]["stream"]["eval_seed_shift"])] + [
        int(stream["eval_seed_shift"]) for stream in protocol["confirmatory_streams"]
    ]
    if len(set(shifts)) != len(shifts):
        raise ValueError("evaluation shifts must be distinct")
    old_lock_path = PACKAGE_ROOT / protocol["adam_lock"]["path"]
    if sha256_file(old_lock_path) != protocol["adam_lock"]["sha256"]:
        raise ValueError("the previously frozen Adam lock changed")
    old_lock, _ = load_json_snapshot(old_lock_path)
    selected = old_lock["selected_step_size"]
    if {name: float(selected[name]) for name in REPRESENTATIONS} != {
        name: float(protocol["adam_lock"]["selected_step_size"][name])
        for name in REPRESENTATIONS
    }:
        raise ValueError("embedded Adam learning rates differ from the frozen lock")
    manifest = protocol.get("implementation_files", [])
    if not manifest:
        raise ValueError("implementation manifest is missing")
    if len({str(item["path"]) for item in manifest}) != len(manifest):
        raise ValueError("implementation manifest contains duplicate paths")
    for item in manifest:
        path = PACKAGE_ROOT / str(item["path"])
        if not path.is_file():
            raise FileNotFoundError(path)
        expected = str(item.get("sha256", ""))
        if expected and sha256_file(path, str(item.get("hash_mode", "raw_v1"))) != expected:
            raise ValueError(f"implementation hash mismatch: {path}")


def _adam_update(
    parameter: torch.Tensor,
    gradient: torch.Tensor,
    first_moment: torch.Tensor,
    second_moment: torch.Tensor,
    *,
    update: int,
    step_size: float,
    beta1: float,
    beta2: float,
    epsilon: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    first_moment = beta1 * first_moment + (1.0 - beta1) * gradient
    squared = torch.abs(gradient) ** 2 if gradient.is_complex() else gradient**2
    second_moment = beta2 * second_moment + (1.0 - beta2) * squared.real
    first_hat = first_moment / (1.0 - beta1**update)
    second_hat = second_moment / (1.0 - beta2**update)
    parameter = parameter - step_size * first_hat / (torch.sqrt(second_hat) + epsilon)
    return parameter, first_moment, second_moment


def _endpoint(
    observed_csm: torch.Tensor,
    steering: torch.Tensor,
    logits: torch.Tensor,
    factor: torch.Tensor,
    *,
    representation: str,
    anchor_map: torch.Tensor,
    anchor_weight: float,
    target: torch.Tensor,
    update: int,
    gradient_evaluations: int,
    elapsed_seconds: float,
    power_gradient_norm: float | None,
    factor_gradient_norm: float | None,
) -> dict[str, Any]:
    with torch.no_grad():
        power = torch.softmax(logits, dim=-1)
        objective, csm_loss, anchor_loss = projective_objective(
            observed_csm,
            steering,
            power,
            factor,
            representation=representation,
            anchor_map=anchor_map,
            anchor_weight=anchor_weight,
        )
        source_map = covariance_diagonal_map(power, factor, representation)
        shape_l1 = torch.mean(torch.sum(torch.abs(source_map - target), dim=-1))
        fp_m20 = dynamic_range_false_positive_rate(
            source_map, target, threshold_db=-20.0
        )
    row = {
        "updates": int(update),
        "gradient_evaluations": int(gradient_evaluations),
        "elapsed_seconds": float(elapsed_seconds),
        "objective": float(objective),
        "csm_error": float(csm_loss),
        "anchor": float(anchor_loss),
        "shape_l1": float(shape_l1),
        "fp_m20": float(fp_m20),
        "power_gradient_norm": power_gradient_norm,
        "factor_gradient_norm": factor_gradient_norm,
    }
    if not recursive_finite(row):
        raise FloatingPointError(f"non-finite endpoint at update {update}")
    return row


def refine_optimizer_trajectory(
    observed_csm: torch.Tensor,
    steering: torch.Tensor,
    initial_power: torch.Tensor,
    initial_factor: torch.Tensor,
    *,
    representation: str,
    optimizer: str,
    target: torch.Tensor,
    anchor_map: torch.Tensor,
    updates: int,
    step_size: float,
    anchor_weight: float,
    adam_beta1: float = 0.9,
    adam_beta2: float = 0.999,
    adam_epsilon: float = 1e-8,
    record_every_update: bool = True,
) -> list[dict[str, Any]]:
    """Refine one matched state with exact update/gradient accounting."""
    if representation not in REPRESENTATIONS:
        raise ValueError(f"unknown representation: {representation}")
    if optimizer not in OPTIMIZERS:
        raise ValueError(f"unknown optimizer: {optimizer}")
    if int(updates) < 1:
        raise ValueError("updates must be positive")
    if not math.isfinite(float(step_size)) or float(step_size) <= 0.0:
        raise ValueError("step size must be finite and positive")
    # Match the frozen same-S0 refiner's overflow-safe normalization exactly;
    # Adam is sensitive to even tiny changes when its second moment is small.
    scaled = initial_power / torch.amax(initial_power, dim=-1, keepdim=True)
    normalized = scaled / torch.sum(scaled, dim=-1, keepdim=True)
    if not bool(torch.all(torch.isfinite(normalized))) or bool(torch.any(normalized <= 0.0)):
        raise ValueError("initial power must be finite and strictly positive")
    logits = torch.log(normalized).detach().requires_grad_(True)
    factor = initial_factor.detach().requires_grad_(True)
    anchor_scaled = anchor_map / torch.amax(anchor_map, dim=-1, keepdim=True)
    anchor = (anchor_scaled / torch.sum(anchor_scaled, dim=-1, keepdim=True)).detach()
    first_logits = torch.zeros_like(logits)
    second_logits = torch.zeros_like(logits)
    first_factor = torch.zeros_like(factor)
    second_factor = torch.zeros_like(factor.real)
    trajectory: list[dict[str, Any]] = []
    started = time.perf_counter()
    trajectory.append(
        _endpoint(
            observed_csm,
            steering,
            logits,
            factor,
            representation=representation,
            anchor_map=anchor,
            anchor_weight=float(anchor_weight),
            target=target,
            update=0,
            gradient_evaluations=0,
            elapsed_seconds=time.perf_counter() - started,
            power_gradient_norm=None,
            factor_gradient_norm=None,
        )
    )
    for update in range(1, int(updates) + 1):
        power = torch.softmax(logits, dim=-1)
        objective = projective_objective(
            observed_csm,
            steering,
            power,
            factor,
            representation=representation,
            anchor_map=anchor,
            anchor_weight=float(anchor_weight),
        )[0]
        grad_logits, grad_factor = torch.autograd.grad(objective, (logits, factor))
        if not bool(torch.all(torch.isfinite(grad_logits))) or not bool(
            torch.all(torch.isfinite(grad_factor))
        ):
            raise FloatingPointError(f"non-finite {optimizer} gradient at update {update}")
        power_norm = float(torch.sqrt(torch.sum(grad_logits.detach() ** 2)).real)
        factor_norm = float(torch.sqrt(torch.sum(torch.abs(grad_factor.detach()) ** 2)).real)
        if optimizer == "adam":
            logits, first_logits, second_logits = _adam_update(
                logits,
                grad_logits,
                first_logits,
                second_logits,
                update=update,
                step_size=float(step_size),
                beta1=float(adam_beta1),
                beta2=float(adam_beta2),
                epsilon=float(adam_epsilon),
            )
            factor, first_factor, second_factor = _adam_update(
                factor,
                grad_factor,
                first_factor,
                second_factor,
                update=update,
                step_size=float(step_size),
                beta1=float(adam_beta1),
                beta2=float(adam_beta2),
                epsilon=float(adam_epsilon),
            )
        else:
            logits = logits - float(step_size) * grad_logits
            factor = factor - float(step_size) * grad_factor
        logits = logits.detach().requires_grad_(True)
        factor = factor.detach().requires_grad_(True)
        if record_every_update or update == int(updates):
            trajectory.append(
                _endpoint(
                    observed_csm,
                    steering,
                    logits,
                    factor,
                    representation=representation,
                    anchor_map=anchor,
                    anchor_weight=float(anchor_weight),
                    target=target,
                    update=update,
                    gradient_evaluations=update,
                    elapsed_seconds=time.perf_counter() - started,
                    power_gradient_norm=power_norm,
                    factor_gradient_norm=factor_norm,
                )
            )
    if trajectory[-1]["updates"] != int(updates):
        raise AssertionError("terminal endpoint was not recorded")
    return trajectory


def _arm_order(
    allowed_arms: set[tuple[str, str]],
    seed: int,
    stream_index: int,
    origin_index: int,
    case_index: int,
) -> list[tuple[str, str]]:
    """Return a deterministic order balanced on the arms actually executed."""
    canonical = [
        arm for arm in product(OPTIMIZERS, REPRESENTATIONS) if arm in allowed_arms
    ]
    if not canonical:
        raise ValueError("no optimizer arms were selected")
    balance_index = int(seed) + stream_index + origin_index + case_index
    if len(canonical) == 2:
        # Six source families give exactly three forward and three reverse
        # orders within every seed/stream/origin timing block.
        return canonical if balance_index % 2 == 0 else list(reversed(canonical))
    offset = balance_index % len(canonical)
    return canonical[offset:] + canonical[:offset]


def _phase_step_sizes(
    protocol: dict[str, Any], phase: str, development_lock: Path | None, protocol_sha: str
) -> tuple[dict[str, dict[str, list[float]]], str | None]:
    adam = {
        representation: [float(protocol["adam_lock"]["selected_step_size"][representation])]
        for representation in REPRESENTATIONS
    }
    if phase == "develop":
        sgd_grid = _validate_positive_grid(
            protocol["development"]["sgd_step_size_candidates"], "SGD grid"
        )
        return {"sgd": {representation: sgd_grid for representation in REPRESENTATIONS}}, None
    if development_lock is None:
        raise ValueError("confirm phase requires --development-lock")
    lock, lock_sha = load_json_snapshot(development_lock)
    if lock.get("status") != "locked_before_confirmatory_results":
        raise ValueError("development lock is not final")
    if lock.get("protocol_sha256") != protocol_sha:
        raise ValueError("development lock belongs to another protocol")
    sgd = {
        representation: [float(lock["selected_sgd_step_size"][representation])]
        for representation in REPRESENTATIONS
    }
    for value in [*adam.values(), *sgd.values()]:
        if len(value) != 1 or not math.isfinite(value[0]) or value[0] <= 0.0:
            raise ValueError("invalid locked step size")
    if phase == "timing":
        return {"adam": adam}, lock_sha
    return {"adam": adam, "sgd": sgd}, lock_sha


def save_trained_state_cache(
    path: Path,
    *,
    protocol_sha: str,
    seed: int,
    trained,
    training_records: dict[str, Any],
) -> str:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    payload = {
        "schema_version": 1,
        "experiment": "projective_optimizer_budget_trained_state_cache",
        "protocol_sha256": protocol_sha,
        "seed": int(seed),
        "source_family_oracle_used": False,
        "training": training_records,
        "origins": {
            origin: {
                "prior_state_dict": {
                    name: value.detach().cpu() for name, value in prior.state_dict().items()
                },
                "head_state_dict": {
                    name: value.detach().cpu() for name, value in head.state_dict().items()
                },
                "native_representation": native_representation,
                "adapter": adapter,
                "trained_state_sha256": base.engine.state_digest(prior, head),
            }
            for origin, (prior, head, native_representation, adapter) in trained.items()
        },
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)
    return sha256_file(path)


def load_trained_state_cache(
    path: Path,
    *,
    protocol_sha: str,
    seed: int,
    args,
    grid,
) -> tuple[dict[str, Any], dict[str, Any], str]:
    digest = sha256_file(path)
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict):
        raise ValueError("trained-state cache is not a dictionary")
    if payload.get("experiment") != "projective_optimizer_budget_trained_state_cache":
        raise ValueError("unexpected trained-state cache")
    if payload.get("protocol_sha256") != protocol_sha or int(payload.get("seed", -1)) != seed:
        raise ValueError("trained-state cache protocol/seed mismatch")
    if payload.get("source_family_oracle_used") is not False:
        raise ValueError("trained-state cache oracle flag changed")
    trained = {}
    for origin, (_, expected_representation) in base.ORIGINS.items():
        cached = payload["origins"][origin]
        if cached["native_representation"] != expected_representation:
            raise ValueError("cached native representation changed")
        prior, head = base.engine.make_models(args, grid)
        prior.load_state_dict(cached["prior_state_dict"], strict=True)
        head.load_state_dict(cached["head_state_dict"], strict=True)
        prior.eval()
        head.eval()
        if base.engine.state_digest(prior, head) != cached["trained_state_sha256"]:
            raise ValueError("trained-state cache digest mismatch")
        trained[origin] = (
            prior,
            head,
            str(cached["native_representation"]),
            str(cached["adapter"]),
        )
    return trained, payload["training"], digest


def _same_s0_state(
    prior,
    head,
    adapter: str,
    native_representation: str,
    batch: dict[str, torch.Tensor],
    *,
    anchor_weight: float,
) -> tuple[dict[str, tuple[torch.Tensor, torch.Tensor]], torch.Tensor, dict[str, float]]:
    with torch.no_grad():
        native_power, native_factor = base.engine.initializer_outputs(prior, head, batch, adapter)
        coordinates = matched_initial_coordinates(
            native_power, native_factor, origin=native_representation
        )
        powers = {
            representation: torch.softmax(torch.log(coordinates[representation][0]), dim=-1)
            for representation in REPRESENTATIONS
        }
        covariances = {
            representation: trace_normalized_covariance(
                powers[representation], coordinates[representation][1], representation
            )
            for representation in REPRESENTATIONS
        }
        anchor = covariance_diagonal_map(
            powers["power_coherence"], coordinates["power_coherence"][1], "power_coherence"
        ).detach()
        anchors = {
            representation: covariance_diagonal_map(
                powers[representation], coordinates[representation][1], representation
            )
            for representation in REPRESENTATIONS
        }
        csms = {
            representation: trace_normalized_csm(
                batch["Hs"], powers[representation], coordinates[representation][1], representation
            )
            for representation in REPRESENTATIONS
        }
        objectives = {
            representation: projective_objective(
                batch["Cs"],
                batch["Hs"],
                powers[representation],
                coordinates[representation][1],
                representation=representation,
                anchor_map=anchor,
                anchor_weight=float(anchor_weight),
            )[0]
            for representation in REPRESENTATIONS
        }
    invariants = {
        "covariance": float(torch.max(torch.abs(covariances["legacy"] - covariances["power_coherence"]))),
        "anchor": float(torch.max(torch.abs(anchors["legacy"] - anchors["power_coherence"]))),
        "csm": float(torch.max(torch.abs(csms["legacy"] - csms["power_coherence"]))),
        "objective": float(torch.abs(objectives["legacy"] - objectives["power_coherence"])),
    }
    if not recursive_finite(invariants):
        raise FloatingPointError("same-S0 invariant is non-finite")
    return coordinates, anchor, invariants


def evaluate_stream(
    protocol: dict[str, Any],
    args,
    stream: dict[str, Any],
    trained,
    grid,
    circular_mics,
    grid_t,
    *,
    phase: str,
    step_sizes: dict[str, dict[str, list[float]]],
    stream_index: int,
) -> dict[str, Any]:
    stream_args = copy.deepcopy(args)
    stream_args.eval_seed_shift = int(stream["eval_seed_shift"])
    stream_args.eval_per_case = int(stream["eval_per_case"])
    microphones, stream_grid_t = base.geometry_for_stream(
        stream, stream_args, grid, circular_mics, grid_t
    )
    batches = base.engine.fixed_eval_batches(stream_args, grid, microphones, stream_grid_t)
    contract = protocol["comparison_contract"]
    terminal_updates = (
        int(protocol["development"]["selection_update"])
        if phase == "develop"
        else (
            int(protocol["timing_replay"]["maximum_updates"])
            if phase == "timing"
            else max(int(value) for value in contract["update_budgets"])
        )
    )
    rows: list[dict[str, Any]] = []
    maxima = {"covariance": 0.0, "anchor": 0.0, "csm": 0.0, "objective": 0.0}
    for origin_index, (origin_name, trained_row) in enumerate(trained.items()):
        prior, head, native_representation, adapter = trained_row
        for case_index, (case, raw_batch) in enumerate(batches.items()):
            batch = base.engine.move_batch(raw_batch, args.device)
            coordinates, anchor, invariants = _same_s0_state(
                prior,
                head,
                adapter,
                native_representation,
                batch,
                anchor_weight=float(contract["anchor_weight"]),
            )
            for key, value in invariants.items():
                maxima[key] = max(maxima[key], value)
            target = base.engine.normalize_nonnegative_power(batch["target_power"])
            allowed_arms = {
                (optimizer, representation)
                for optimizer, by_representation in step_sizes.items()
                for representation in by_representation
            }
            for optimizer, representation in _arm_order(
                allowed_arms, int(args.seed), stream_index, origin_index, case_index
            ):
                initial_power, initial_factor = coordinates[representation]
                for step_size in step_sizes[optimizer][representation]:
                    trajectory = refine_optimizer_trajectory(
                        batch["Cs"],
                        batch["Hs"],
                        initial_power,
                        initial_factor,
                        representation=representation,
                        optimizer=optimizer,
                        target=target,
                        anchor_map=anchor,
                        updates=terminal_updates,
                        step_size=float(step_size),
                        anchor_weight=float(contract["anchor_weight"]),
                        adam_beta1=float(contract["adam_beta1"]),
                        adam_beta2=float(contract["adam_beta2"]),
                        adam_epsilon=float(contract["adam_epsilon"]),
                        record_every_update=phase in {"confirm", "timing"},
                    )
                    rows.append(
                        {
                            "origin": origin_name,
                            "case": case,
                            "optimizer": optimizer,
                            "representation": representation,
                            "step_size": float(step_size),
                            "trajectory": trajectory,
                        }
                    )
    tolerances = protocol["same_s0_tolerances"]
    for key, value in maxima.items():
        if value > float(tolerances[key]):
            raise AssertionError(f"same-S0 {key} invariant failed: {value}")
    return {
        "geometry": str(stream["geometry"]),
        "eval_seed_shift": int(stream["eval_seed_shift"]),
        "eval_per_case": int(stream["eval_per_case"]),
        "maximum_initial_errors": maxima,
        "rows": rows,
    }


def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--protocol",
        type=Path,
        default=PACKAGE_ROOT / "evidence" / "projective_optimizer_budget_protocol.json",
    )
    parser.add_argument("--phase", choices=["develop", "confirm", "timing"], required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--development-lock", type=Path)
    parser.add_argument("--state-cache", type=Path)
    parser.add_argument("--state-cache-out", type=Path)
    parser.add_argument("--device", choices=["cpu"], default="cpu")
    parser.add_argument("--preflight", action="store_true")
    cli = parser.parse_args(argv)

    protocol, protocol_sha = load_json_snapshot(cli.protocol)
    validate_protocol(protocol, allow_draft=bool(cli.preflight))
    allowed_seeds = (
        [int(value) for value in protocol["development"]["seeds"]]
        if cli.phase == "develop"
        else [int(value) for value in protocol["confirmatory_seeds"]]
    )
    if int(cli.seed) not in allowed_seeds:
        raise ValueError(f"seed {cli.seed} is not assigned to phase {cli.phase}")
    if cli.preflight:
        result = {
            "preflight": "passed",
            "phase": cli.phase,
            "seed": int(cli.seed),
            "protocol_sha256": protocol_sha,
        }
        print(json.dumps(result, sort_keys=True))
        return result
    if cli.out.exists():
        raise FileExistsError(f"refusing to overwrite {cli.out}")
    step_sizes, lock_sha = _phase_step_sizes(
        protocol, cli.phase, cli.development_lock, protocol_sha
    )
    torch.set_num_threads(int(protocol["torch_num_threads"]))
    args = base.build_args(protocol, int(cli.seed), cli.device)
    grid, circular_mics, grid_t = base.engine.make_geometry(args)
    state_cache_sha = None
    if cli.phase == "timing":
        if cli.state_cache is None or cli.state_cache_out is not None:
            raise ValueError("timing phase requires --state-cache and forbids --state-cache-out")
        trained, training_records, state_cache_sha = load_trained_state_cache(
            cli.state_cache,
            protocol_sha=protocol_sha,
            seed=int(cli.seed),
            args=args,
            grid=grid,
        )
    else:
        if cli.state_cache is not None:
            raise ValueError("develop/confirm phases do not accept --state-cache")
        trained, training_records = base.train_origins(args, grid, circular_mics, grid_t)
        if cli.phase == "confirm":
            if cli.state_cache_out is None:
                raise ValueError("confirm phase requires --state-cache-out for timing replay")
            state_cache_sha = save_trained_state_cache(
                cli.state_cache_out,
                protocol_sha=protocol_sha,
                seed=int(cli.seed),
                trained=trained,
                training_records=training_records,
            )
        elif cli.state_cache_out is not None:
            raise ValueError("develop phase does not accept --state-cache-out")
    streams = (
        [protocol["development"]["stream"]]
        if cli.phase == "develop"
        else protocol["confirmatory_streams"]
    )
    evaluated = {
        str(stream["name"]): evaluate_stream(
            protocol,
            args,
            stream,
            trained,
            grid,
            circular_mics,
            grid_t,
            phase=cli.phase,
            step_sizes=step_sizes,
            stream_index=stream_index,
        )
        for stream_index, stream in enumerate(streams)
    }
    result = {
        "schema_version": 1,
        "experiment": "projective_optimizer_budget_control",
        "paper_evidence_eligible": False,
        "phase": cli.phase,
        "seed": int(cli.seed),
        "protocol_sha256": protocol_sha,
        "development_lock_sha256": lock_sha,
        "trained_state_cache_sha256": state_cache_sha,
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
    if cli.phase == "confirm" and (
        cli.development_lock is None or sha256_file(cli.development_lock) != lock_sha
    ):
        raise RuntimeError("development lock changed during execution")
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
