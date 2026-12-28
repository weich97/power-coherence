#!/usr/bin/env python
"""Same-S0 anchor-weight sweep for matched covariance coordinates.

For every anchor weight ``lambda`` in the frozen sweep (including ``lambda = 0``
and the published ``lambda = 0.05``), the conventional and power--coherence
refiners start from the same trace-normalized physical covariance, the same
normalized-diagonal anchor target, and the same observations, then minimize

    best_scaled_relative_CSM_error(C, H S H*) + lambda * D(diag(S)/tr(S), diag(S0)/tr(S0))

with 80 Adam updates.  The initial covariance is supplied by the frozen rank-six
trained-state caches of the optimizer-budget experiment, so the initial physical
state, initial power map, and evaluation streams are identical across all
anchor weights.  Development selects one Adam step size per anchor weight and
coordinate system on disjoint development seeds; confirmation replays the locked
step sizes on fresh confirmatory streams.

Besides the terminal common objective, every trajectory records the CSM term,
the unweighted anchor divergence, the weighted anchor term, shape-L1, FP-pix,
and (at a fixed set of updates) the physical displacement of the unit-trace
covariance and of its normalized diagonal from the common initial state.  These
diagnostics describe finite-step trajectories; they do not establish a causal
mechanism or asymptotic behaviour.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import re
import sys
import time
from pathlib import Path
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

import run_projective_optimizer_budget_control as budget  # noqa: E402
import run_projective_parameterization_control as base  # noqa: E402
from aero_loc_ml.projective_covariance_control import (  # noqa: E402
    covariance_diagonal_map,
    projective_equivalence_metadata,
    projective_objective,
    trace_normalized_covariance,
)
from aero_loc_ml.training import dynamic_range_false_positive_rate  # noqa: E402


EXPERIMENT = "projective_anchor_weight_sweep_same_s0_v1"
ORIGINS = base.ORIGINS
REPRESENTATIONS = base.REPRESENTATIONS
DISPLACEMENT_UPDATES = (1, 2, 5, 10, 20, 40, 80)
CANDIDATE_PROTOCOL_PATH = "evidence/projective_anchor_weight_sweep_protocol_candidate.json"
FROZEN_PROTOCOL_PATH = "evidence/projective_anchor_weight_sweep_protocol.json"
IMPLEMENTATION_PATHS = (
    "code/ai_damas_project_v2/scripts/run_projective_anchor_weight_sweep.py",
    "code/ai_damas_project_v2/scripts/lock_projective_anchor_weight_sweep_development.py",
    "code/ai_damas_project_v2/scripts/aggregate_projective_anchor_weight_sweep.py",
    "code/ai_damas_project_v2/scripts/freeze_projective_anchor_weight_sweep_protocol.py",
    "code/ai_damas_project_v2/scripts/run_projective_optimizer_budget_control.py",
    "code/ai_damas_project_v2/scripts/run_projective_parameterization_control.py",
    "code/ai_damas_project_v2/scripts/run_power_coherence_smoke.py",
    "code/ai_damas_project_v2/scripts/train_submission_synthetic_benchmark.py",
    "code/ai_damas_project_v2/src/aero_loc_ml/projective_covariance_control.py",
    "code/ai_damas_project_v2/src/aero_loc_ml/power_coherence.py",
    "code/ai_damas_project_v2/src/aero_loc_ml/refiner_aware.py",
    "code/ai_damas_project_v2/src/aero_loc_ml/geometry.py",
    "code/ai_damas_project_v2/src/aero_loc_ml/training.py",
    "code/ai_damas_project_v2/src/aero_loc_ml/forward.py",
    "code/ai_damas_project_v2/src/aero_loc_ml/sources.py",
    "code/ai_damas_project_v2/tests/test_projective_anchor_weight_sweep.py",
)


FRESHNESS_REGISTRY_SCAN = (
    "at validation time, every evidence/*.json file not belonging to this experiment is scanned for "
    "eval_seed_shift, train_seed_shift, and training_seed_shift values; none may equal a development or "
    "confirmatory shift of this protocol"
)
_SHIFT_PATTERN = re.compile(r'"(?:eval_seed_shift|train_seed_shift|training_seed_shift)"\s*:\s*(\d+)')


def registered_seed_shifts(evidence_root: Path | None = None) -> set[int]:
    """Collect stream shifts registered by every other protocol or compact under evidence/."""
    root = evidence_root if evidence_root is not None else PACKAGE_ROOT / "evidence"
    shifts: set[int] = set()
    for path in sorted(root.glob("*.json")):
        if path.name.startswith("projective_anchor_weight_sweep"):
            continue
        for match in _SHIFT_PATTERN.finditer(path.read_text(encoding="utf-8", errors="replace")):
            shifts.add(int(match.group(1)))
    return shifts


def sha256_file(path: Path, hash_mode: str = "raw_v1") -> str:
    return base.sha256_file(path, hash_mode)


def load_json_snapshot(path: Path) -> tuple[dict[str, Any], str]:
    return base.load_json_snapshot(path)


def anchor_key(value: float) -> str:
    return f"{float(value):g}"


def _tensor_digest(*tensors: torch.Tensor) -> str:
    digest = hashlib.sha256()
    for tensor in tensors:
        value = tensor.detach().cpu().contiguous()
        digest.update(str(value.dtype).encode("ascii"))
        digest.update(json.dumps(list(value.shape), separators=(",", ":")).encode("ascii"))
        digest.update(value.numpy().tobytes(order="C"))
    return digest.hexdigest()


def _package_relative(value: Any, label: str) -> Path:
    relative = Path(str(value))
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"{label} must be package-relative")
    return PACKAGE_ROOT / relative


def canonical_paths(protocol: dict[str, Any]) -> dict[str, Path]:
    contract = protocol["output_contract"]
    root = _package_relative(contract["root"], "output root")
    return {
        "root": root,
        "development_root": root / "development",
        "confirmatory_root": root / "confirmatory",
        "development_lock": _package_relative(contract["development_lock"], "development lock"),
        "strict_compact": _package_relative(contract["strict_compact"], "strict compact"),
        "rendered_tables": [
            _package_relative(item, "rendered table") for item in contract["rendered_tables"]
        ],
    }


def result_path(protocol: dict[str, Any], *, phase: str, seed: int) -> Path:
    paths = canonical_paths(protocol)
    if phase == "develop":
        return paths["development_root"] / f"seed_{int(seed)}" / "result.json"
    if phase == "confirm":
        return paths["confirmatory_root"] / f"seed_{int(seed)}" / "result.json"
    raise ValueError(f"unknown phase: {phase}")


def _validate_grid(values: Any, label: str) -> list[float]:
    resolved = [float(value) for value in values]
    if (
        len(resolved) < 3
        or resolved != sorted(resolved)
        or len(set(resolved)) != len(resolved)
        or any(not math.isfinite(value) or value <= 0.0 for value in resolved)
    ):
        raise ValueError(f"{label} must be finite, positive, unique, and sorted")
    return resolved


def validate_protocol(protocol: dict[str, Any], *, allow_draft: bool) -> None:
    statuses = {"draft_unexecuted", "frozen_before_development"} if allow_draft else {
        "frozen_before_development"
    }
    if protocol.get("status") not in statuses:
        raise ValueError(f"invalid protocol status: {protocol.get('status')}")
    if protocol.get("experiment") != EXPERIMENT:
        raise ValueError("protocol experiment mismatch")
    if protocol.get("paper_evidence_eligible") is not False:
        raise ValueError("results remain ineligible until strict aggregation and audit complete")
    if protocol.get("source_family_oracle_used") is not False:
        raise ValueError("source-family conditioning is forbidden")
    contract = protocol["comparison_contract"]
    if contract["origins"] != list(ORIGINS):
        raise ValueError("initializer origins differ from the same-S0 control")
    if contract["representations"] != list(REPRESENTATIONS):
        raise ValueError("representation contract changed")
    if contract["optimizer"] != "adam":
        raise ValueError("the anchor-weight sweep is an Adam-only control")
    if int(contract["updates"]) != 80:
        raise ValueError("the sweep replays the 80-update operating point")
    if int(contract["rank"]) != 6 or int(protocol["training_config"]["rank"]) != 6:
        raise ValueError("the matched rank must remain six")
    if float(contract["anchor_weight"]) != 0.05:
        raise ValueError("the reference anchor weight used for training and invariants must stay 0.05")
    if contract["anchor_target"] != "diag(S0)/trace(S0)":
        raise ValueError("the anchor target must be the common physical diagonal")
    if contract["objective"] != (
        "best_scaled_relative_CSM_error(C,HSH*) + "
        "lambda*D(diag(S)/trace(S),diag(S0)/trace(S0))"
    ):
        raise ValueError("the physical objective changed")
    sweep = [float(value) for value in protocol["anchor_weight_sweep"]]
    if (
        len(sweep) < 3
        or sweep != sorted(sweep)
        or len(set(sweep)) != len(sweep)
        or any(not math.isfinite(value) or value < 0.0 for value in sweep)
    ):
        raise ValueError("anchor-weight sweep must be finite, nonnegative, unique, and sorted")
    if 0.0 not in sweep or 0.05 not in sweep:
        raise ValueError("the sweep must contain lambda = 0 and the published lambda = 0.05")
    if [anchor_key(value) for value in sweep] != list(protocol["anchor_weight_keys"]):
        raise ValueError("anchor-weight keys do not match the sweep values")
    if list(DISPLACEMENT_UPDATES) != [int(value) for value in protocol["displacement_updates"]]:
        raise ValueError("displacement diagnostic updates changed")
    development = protocol["development"]
    _validate_grid(development["step_size_candidates"], "Adam step-size grid")
    if int(development["selection_update"]) != int(contract["updates"]):
        raise ValueError("step sizes must be selected at the replayed update count")
    develop_seeds = [int(value) for value in development["seeds"]]
    confirm_seeds = [int(value) for value in protocol["confirmatory_seeds"]]
    if len(develop_seeds) != 3 or len(set(develop_seeds)) != 3:
        raise ValueError("three unique development seeds are required")
    if len(confirm_seeds) != 8 or len(set(confirm_seeds)) != 8:
        raise ValueError("eight unique confirmatory seeds are required")
    if set(develop_seeds).intersection(confirm_seeds):
        raise ValueError("development and confirmatory seeds overlap")
    if protocol["source_families"] != list(base.engine.benchmark.CASES):
        raise ValueError("source-family set changed")
    dev_stream = development["stream"]
    streams = list(protocol["confirmatory_streams"])
    if len(streams) != 2 or {stream["geometry"] for stream in streams} != {"circular", "spiral"}:
        raise ValueError("confirmatory streams must be one circular and one spiral stream")
    shifts = [int(dev_stream["eval_seed_shift"])] + [int(s["eval_seed_shift"]) for s in streams]
    if len(set(shifts)) != len(shifts):
        raise ValueError("evaluation shifts must be distinct")
    if protocol["freshness_contract"]["registry_scan"] != FRESHNESS_REGISTRY_SCAN:
        raise ValueError("freshness registry rule changed")
    collisions = sorted(set(shifts).intersection(registered_seed_shifts()))
    if collisions:
        raise ValueError(f"an evaluation shift reuses a previously registered stream: {collisions}")
    cache = protocol["trained_state_cache"]
    manifest_path = _package_relative(cache["manifest_path"], "cache manifest")
    if not manifest_path.is_file():
        raise FileNotFoundError(manifest_path)
    if sha256_file(manifest_path) != str(cache["manifest_sha256"]):
        raise ValueError("trained-state cache manifest changed")
    manifest = load_json_snapshot(manifest_path)[0]
    if manifest["source_protocol"]["sha256"] != str(cache["source_protocol_sha256"]):
        raise ValueError("cache source-protocol digest mismatch")
    if manifest["cache_experiment"] != str(cache["cache_experiment"]):
        raise ValueError("cache experiment mismatch")
    cached_seeds = {int(item["seed"]) for item in manifest["caches"]}
    if not set(confirm_seeds).issubset(cached_seeds):
        raise ValueError("a confirmatory seed has no frozen trained-state cache")
    if int(protocol["training_seed_shift"]) != int(cache["training_seed_shift"]):
        raise ValueError("training shift differs from the cached initializers")
    for key in ("covariance", "anchor", "csm", "objective"):
        tolerance = float(protocol["same_s0_tolerances"][key])
        if not math.isfinite(tolerance) or tolerance <= 0.0:
            raise ValueError(f"invalid same-S0 tolerance: {key}")
    if int(protocol["torch_num_threads"]) < 1:
        raise ValueError("torch_num_threads must be positive")
    canonical_paths(protocol)
    manifest_entries = protocol.get("implementation_files", [])
    if protocol["status"] == "frozen_before_development":
        if not manifest_entries:
            raise ValueError("a frozen protocol requires an implementation manifest")
        if {str(item["path"]) for item in manifest_entries} != set(IMPLEMENTATION_PATHS):
            raise ValueError("implementation manifest path set changed")
    for item in manifest_entries:
        path = _package_relative(item["path"], "implementation path")
        if not path.is_file():
            raise FileNotFoundError(path)
        expected = str(item.get("sha256", ""))
        if expected and sha256_file(path, str(item.get("hash_mode", "raw_v1"))) != expected:
            raise ValueError(f"implementation hash mismatch: {path}")


def implementation_manifest() -> list[dict[str, str]]:
    return [
        {
            "path": relative,
            "hash_mode": "text_lf_v1",
            "sha256": sha256_file(PACKAGE_ROOT / relative, "text_lf_v1"),
        }
        for relative in IMPLEMENTATION_PATHS
    ]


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
    elapsed_seconds: float,
    power_gradient_norm: float | None,
    factor_gradient_norm: float | None,
    reference: tuple[torch.Tensor, torch.Tensor] | None,
) -> tuple[dict[str, Any], tuple[torch.Tensor, torch.Tensor] | None]:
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
        fp_m20 = dynamic_range_false_positive_rate(source_map, target, threshold_db=-20.0)
        row: dict[str, Any] = {
            "updates": int(update),
            "elapsed_seconds": float(elapsed_seconds),
            "objective": float(objective),
            "csm_error": float(csm_loss),
            "anchor_divergence": float(anchor_loss),
            "anchor_term": float(anchor_weight) * float(anchor_loss),
            "shape_l1": float(shape_l1),
            "fp_m20": float(fp_m20),
            "power_gradient_norm": power_gradient_norm,
            "factor_gradient_norm": factor_gradient_norm,
        }
        new_reference = reference
        if update == 0 or update in DISPLACEMENT_UPDATES:
            covariance = trace_normalized_covariance(power, factor, representation)
            if update == 0:
                new_reference = (covariance.detach(), source_map.detach())
                row["covariance_displacement_fro"] = 0.0
                row["map_displacement_l1"] = 0.0
            else:
                if reference is None:
                    raise ValueError("displacement reference is missing")
                reference_covariance, reference_map = reference
                relative = torch.linalg.matrix_norm(covariance - reference_covariance) / (
                    torch.linalg.matrix_norm(reference_covariance)
                )
                row["covariance_displacement_fro"] = float(torch.mean(relative.real))
                row["map_displacement_l1"] = float(
                    torch.mean(torch.sum(torch.abs(source_map - reference_map), dim=-1))
                )
    if not base.recursive_finite(row):
        raise FloatingPointError(f"non-finite endpoint at update {update}")
    return row, new_reference


def refine_anchor_trajectory(
    observed_csm: torch.Tensor,
    steering: torch.Tensor,
    initial_power: torch.Tensor,
    initial_factor: torch.Tensor,
    *,
    representation: str,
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
    """Adam refinement of one matched state with per-update decomposition."""
    if representation not in REPRESENTATIONS:
        raise ValueError(f"unknown representation: {representation}")
    if int(updates) < 1:
        raise ValueError("updates must be positive")
    if not math.isfinite(float(step_size)) or float(step_size) <= 0.0:
        raise ValueError("step size must be finite and positive")
    if not math.isfinite(float(anchor_weight)) or float(anchor_weight) < 0.0:
        raise ValueError("anchor weight must be finite and nonnegative")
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
    started = time.perf_counter()
    row, reference = _endpoint(
        observed_csm,
        steering,
        logits,
        factor,
        representation=representation,
        anchor_map=anchor,
        anchor_weight=float(anchor_weight),
        target=target,
        update=0,
        elapsed_seconds=time.perf_counter() - started,
        power_gradient_norm=None,
        factor_gradient_norm=None,
        reference=None,
    )
    trajectory = [row]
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
            raise FloatingPointError(f"non-finite Adam gradient at update {update}")
        power_norm = float(torch.sqrt(torch.sum(grad_logits.detach() ** 2)).real)
        factor_norm = float(torch.sqrt(torch.sum(torch.abs(grad_factor.detach()) ** 2)).real)
        logits, first_logits, second_logits = budget._adam_update(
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
        factor, first_factor, second_factor = budget._adam_update(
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
        logits = logits.detach().requires_grad_(True)
        factor = factor.detach().requires_grad_(True)
        if record_every_update or update == int(updates) or update in DISPLACEMENT_UPDATES:
            row, reference = _endpoint(
                observed_csm,
                steering,
                logits,
                factor,
                representation=representation,
                anchor_map=anchor,
                anchor_weight=float(anchor_weight),
                target=target,
                update=update,
                elapsed_seconds=time.perf_counter() - started,
                power_gradient_norm=power_norm,
                factor_gradient_norm=factor_norm,
                reference=reference,
            )
            trajectory.append(row)
    if trajectory[-1]["updates"] != int(updates):
        raise AssertionError("terminal endpoint was not recorded")
    return trajectory


def phase_step_sizes(
    protocol: dict[str, Any], phase: str, development_lock: Path | None, protocol_sha: str
) -> tuple[dict[str, dict[str, list[float]]], str | None]:
    keys = list(protocol["anchor_weight_keys"])
    if phase == "develop":
        grid = _validate_grid(protocol["development"]["step_size_candidates"], "Adam grid")
        return {key: {representation: list(grid) for representation in REPRESENTATIONS} for key in keys}, None
    if development_lock is None:
        raise ValueError("confirm phase requires --development-lock")
    lock, lock_sha = load_json_snapshot(development_lock)
    if lock.get("status") != "locked_before_confirmatory_results":
        raise ValueError("development lock is not final")
    if lock.get("protocol_sha256") != protocol_sha:
        raise ValueError("development lock belongs to another protocol")
    selected = lock["selected_step_size"]
    if set(selected) != set(keys):
        raise ValueError("development lock anchor-weight keys mismatch")
    resolved: dict[str, dict[str, list[float]]] = {}
    for key in keys:
        resolved[key] = {}
        for representation in REPRESENTATIONS:
            value = float(selected[key][representation])
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError("invalid locked step size")
            resolved[key][representation] = [value]
    return resolved, lock_sha


def load_cache_for_seed(
    protocol: dict[str, Any], seed: int, args, grid
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    cache = protocol["trained_state_cache"]
    manifest = load_json_snapshot(_package_relative(cache["manifest_path"], "cache manifest"))[0]
    entry = next(item for item in manifest["caches"] if int(item["seed"]) == int(seed))
    path = _package_relative(entry["path"], "trained-state cache")
    if sha256_file(path) != str(entry["sha256"]):
        raise ValueError(f"trained-state cache digest mismatch for seed {seed}")
    trained, training_records, digest = budget.load_trained_state_cache(
        path,
        protocol_sha=str(cache["source_protocol_sha256"]),
        seed=int(seed),
        args=args,
        grid=grid,
    )
    training_records = copy.deepcopy(training_records)
    for origin, (prior, head, _representation, _adapter) in trained.items():
        training_records[origin]["trained_state_sha256"] = base.engine.state_digest(prior, head)
    provenance = {
        "relative_path": str(entry["path"]),
        "sha256": digest,
        "manifest_sha256": str(cache["manifest_sha256"]),
        "source_protocol_sha256": str(cache["source_protocol_sha256"]),
    }
    return trained, training_records, provenance


def _representation_order(seed: int, stream_index: int, origin_index: int, case_index: int) -> list[str]:
    canonical = list(REPRESENTATIONS)
    balance = int(seed) + stream_index + origin_index + case_index
    return canonical if balance % 2 == 0 else list(reversed(canonical))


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
    sweep = [float(value) for value in protocol["anchor_weight_sweep"]]
    rows: list[dict[str, Any]] = []
    maxima = {"covariance": 0.0, "anchor": 0.0, "csm": 0.0, "objective": 0.0}
    observation_digests: dict[str, str] = {}
    for origin_index, (origin_name, trained_row) in enumerate(trained.items()):
        prior, head, native_representation, adapter = trained_row
        for case_index, (case, raw_batch) in enumerate(batches.items()):
            batch = base.engine.move_batch(raw_batch, args.device)
            if origin_index == 0:
                observation_digests[str(case)] = _tensor_digest(
                    batch["Cs"], batch["Hs"], batch["target_power"]
                )
            coordinates, anchor, invariants = budget._same_s0_state(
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
            for anchor_weight in sweep:
                key = anchor_key(anchor_weight)
                for representation in _representation_order(
                    int(args.seed), stream_index, origin_index, case_index
                ):
                    initial_power, initial_factor = coordinates[representation]
                    for step_size in step_sizes[key][representation]:
                        trajectory = refine_anchor_trajectory(
                            batch["Cs"],
                            batch["Hs"],
                            initial_power,
                            initial_factor,
                            representation=representation,
                            target=target,
                            anchor_map=anchor,
                            updates=int(contract["updates"]),
                            step_size=float(step_size),
                            anchor_weight=float(anchor_weight),
                            adam_beta1=float(contract["adam_beta1"]),
                            adam_beta2=float(contract["adam_beta2"]),
                            adam_epsilon=float(contract["adam_epsilon"]),
                            record_every_update=(phase == "confirm"),
                        )
                        rows.append(
                            {
                                "origin": origin_name,
                                "case": str(case),
                                "anchor_weight": float(anchor_weight),
                                "anchor_weight_key": key,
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
        "observation_sha256_by_family": observation_digests,
        "maximum_initial_errors": maxima,
        "rows": rows,
    }


def expected_row_count(protocol: dict[str, Any], phase: str, streams: list[dict[str, Any]]) -> int:
    per_arm = (
        len(protocol["development"]["step_size_candidates"]) if phase == "develop" else 1
    )
    return (
        len(streams)
        * len(ORIGINS)
        * len(protocol["source_families"])
        * len(protocol["anchor_weight_sweep"])
        * len(REPRESENTATIONS)
        * per_arm
    )


def validate_result(
    result: dict[str, Any],
    protocol: dict[str, Any],
    protocol_sha: str,
    *,
    phase: str,
    seed: int,
) -> None:
    if result.get("experiment") != EXPERIMENT or result.get("phase") != phase:
        raise ValueError("result experiment/phase mismatch")
    if int(result.get("seed", -1)) != int(seed):
        raise ValueError("result seed mismatch")
    if result.get("protocol_sha256") != protocol_sha:
        raise ValueError("result belongs to another protocol")
    if result.get("paper_evidence_eligible") is not False:
        raise ValueError("per-seed results must remain ineligible")
    if result.get("source_family_oracle_used") is not False:
        raise ValueError("result oracle flag changed")
    if not base.recursive_finite(result):
        raise ValueError("result contains non-finite values")
    streams = (
        [protocol["development"]["stream"]] if phase == "develop" else protocol["confirmatory_streams"]
    )
    if set(result["streams"]) != {str(stream["name"]) for stream in streams}:
        raise ValueError("result stream set mismatch")
    expected_rows = expected_row_count(protocol, phase, streams) // len(streams)
    for stream in streams:
        payload = result["streams"][str(stream["name"])]
        if payload["eval_seed_shift"] != int(stream["eval_seed_shift"]):
            raise ValueError("result stream shift mismatch")
        if len(payload["rows"]) != expected_rows:
            raise ValueError(
                f"stream {stream['name']}: expected {expected_rows} rows, found {len(payload['rows'])}"
            )
        if set(payload["observation_sha256_by_family"]) != set(protocol["source_families"]):
            raise ValueError("observation digest family set mismatch")
        for row in payload["rows"]:
            terminal = row["trajectory"][-1]
            if int(terminal["updates"]) != int(protocol["comparison_contract"]["updates"]):
                raise ValueError("trajectory does not end at the contracted update count")
            if row["anchor_weight_key"] != anchor_key(row["anchor_weight"]):
                raise ValueError("anchor-weight key mismatch")
    for origin in ORIGINS:
        record = result["training"][origin]
        if len(str(record.get("trained_state_sha256", ""))) != 64:
            raise ValueError(f"training record for {origin} lacks its trained-state digest")
    if phase == "confirm":
        if not isinstance(result.get("development_lock_sha256"), str):
            raise ValueError("confirmatory result lacks its development lock digest")
        if not isinstance(result.get("trained_state_cache"), dict):
            raise ValueError("confirmatory result lacks trained-state cache provenance")


def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--protocol", type=Path, default=PACKAGE_ROOT / FROZEN_PROTOCOL_PATH
    )
    parser.add_argument("--phase", choices=["develop", "confirm"], required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--development-lock", type=Path)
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
    out = cli.out if cli.out is not None else result_path(protocol, phase=cli.phase, seed=int(cli.seed))
    if cli.preflight:
        result = {
            "preflight": "passed",
            "phase": cli.phase,
            "seed": int(cli.seed),
            "protocol_sha256": protocol_sha,
            "protocol_status": protocol["status"],
            "expected_rows": expected_row_count(
                protocol,
                cli.phase,
                [protocol["development"]["stream"]]
                if cli.phase == "develop"
                else list(protocol["confirmatory_streams"]),
            ),
            "output": str(out.relative_to(PACKAGE_ROOT)).replace("\\", "/"),
        }
        print(json.dumps(result, sort_keys=True))
        return result
    if protocol["status"] != "frozen_before_development":
        raise ValueError("formal execution requires the frozen protocol")
    if out.exists():
        raise FileExistsError(f"refusing to overwrite {out}")
    step_sizes, lock_sha = phase_step_sizes(protocol, cli.phase, cli.development_lock, protocol_sha)
    torch.set_num_threads(int(protocol["torch_num_threads"]))
    args = base.build_args(protocol, int(cli.seed), cli.device)
    grid, circular_mics, grid_t = base.engine.make_geometry(args)
    cache_provenance = None
    if cli.phase == "confirm":
        trained, training_records, cache_provenance = load_cache_for_seed(
            protocol, int(cli.seed), args, grid
        )
    else:
        trained, training_records = base.train_origins(args, grid, circular_mics, grid_t)
        training_records = copy.deepcopy(training_records)
        for origin, (prior, head, _representation, _adapter) in trained.items():
            training_records[origin]["trained_state_sha256"] = base.engine.state_digest(prior, head)
    streams = (
        [protocol["development"]["stream"]]
        if cli.phase == "develop"
        else list(protocol["confirmatory_streams"])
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
        "experiment": EXPERIMENT,
        "paper_evidence_eligible": False,
        "phase": cli.phase,
        "seed": int(cli.seed),
        "protocol_sha256": protocol_sha,
        "development_lock_sha256": lock_sha,
        "trained_state_cache": cache_provenance,
        "source_family_oracle_used": False,
        "runtime_versions": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "torch": torch.__version__,
        },
        "projective_equivalence": projective_equivalence_metadata(),
        "training": training_records,
        "anchor_weight_sweep": [float(value) for value in protocol["anchor_weight_sweep"]],
        "step_sizes": step_sizes,
        "streams": evaluated,
    }
    validate_result(result, protocol, protocol_sha, phase=cli.phase, seed=int(cli.seed))
    if sha256_file(cli.protocol) != protocol_sha:
        raise RuntimeError("protocol changed during execution")
    if cli.phase == "confirm" and sha256_file(cli.development_lock) != lock_sha:
        raise RuntimeError("development lock changed during execution")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n"
    )
    print(out)
    return result


if __name__ == "__main__":
    main()
