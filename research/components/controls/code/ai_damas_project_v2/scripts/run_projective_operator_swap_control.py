#!/usr/bin/env python
"""Operator-swap control: does the finite-budget coordinate effect need acoustic steering?

The same-S0 comparison of power--coherence and conventional diagonal-plus-low-rank
coordinates is repeated on the same 357-point scan grid and the same six source
families, but the 32-row array steering operator is replaced by non-acoustic
linear operators: an i.i.d. complex Gaussian sensing operator and a random
Fourier-sampling (aperture-synthesis) operator.  No initializer is trained; both
coordinate systems start from one deterministic beamform-then-factor origin
built from the observation itself, mapped exactly into both charts.  Everything
else (rank six, Adam, 80 updates, the common objective with anchor weights 0 and
0.05, seed-wise inference over eight confirmatory seeds, development-only step
size selection with boundary refusal, fresh stream shifts) follows the frozen
anchor-weight sweep.

Phases: ``develop`` evaluates the step-size grid on the development seeds and
streams; ``confirm`` evaluates the locked step sizes on the confirmatory seeds
and streams with per-update records.  ``--preflight`` validates without writing.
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
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
PACKAGE_ROOT = ROOT.parents[1]
SCRIPTS = ROOT / "scripts"
SRC = ROOT / "src"
for entry in (str(SCRIPTS), str(SRC)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import run_projective_anchor_weight_sweep as sweep  # noqa: E402
import run_projective_parameterization_control as base  # noqa: E402
from aero_loc_ml.forward import simulate_csm  # noqa: E402
from aero_loc_ml.projective_covariance_control import (  # noqa: E402
    covariance_diagonal_map,
    matched_initial_coordinates,
    projective_equivalence_metadata,
    projective_objective,
    trace_normalized_covariance,
)

EXPERIMENT = "projective_operator_swap_control_v1"
CANDIDATE_PROTOCOL_PATH = "evidence/projective_operator_swap_control_protocol_candidate.json"
FROZEN_PROTOCOL_PATH = "evidence/projective_operator_swap_control_protocol.json"
REPRESENTATIONS = ("legacy", "power_coherence")
OPERATORS = ("gaussian", "fourier")
ORIGIN_NAME = "beamform_then_factor"
IMPLEMENTATION_PATHS = (
    "code/ai_damas_project_v2/scripts/run_projective_operator_swap_control.py",
    "code/ai_damas_project_v2/scripts/lock_projective_operator_swap_development.py",
    "code/ai_damas_project_v2/scripts/aggregate_projective_operator_swap_control.py",
    "code/ai_damas_project_v2/scripts/run_projective_anchor_weight_sweep.py",
    "code/ai_damas_project_v2/scripts/run_projective_parameterization_control.py",
    "code/ai_damas_project_v2/scripts/run_power_coherence_smoke.py",
    "code/ai_damas_project_v2/scripts/train_submission_synthetic_benchmark.py",
    "code/ai_damas_project_v2/src/aero_loc_ml/projective_covariance_control.py",
    "code/ai_damas_project_v2/src/aero_loc_ml/power_coherence.py",
    "code/ai_damas_project_v2/src/aero_loc_ml/forward.py",
    "code/ai_damas_project_v2/src/aero_loc_ml/sources.py",
    "code/ai_damas_project_v2/src/aero_loc_ml/geometry.py",
)
FRESHNESS_REGISTRY_SCAN = (
    "at validation time, every evidence/*.json file not belonging to this experiment is scanned for "
    "eval_seed_shift, train_seed_shift, and training_seed_shift values; none may equal a development "
    "or confirmatory shift of this protocol"
)
_SHIFT_PATTERN = re.compile(r'"(?:eval_seed_shift|train_seed_shift|training_seed_shift)"\s*:\s*(\d+)')


# --------------------------------------------------------------------------- helpers
def sha256_file(path: Path, hash_mode: str = "raw_v1") -> str:
    return base.sha256_file(path, hash_mode)


def load_json_snapshot(path: Path) -> tuple[dict[str, Any], str]:
    return base.load_json_snapshot(path)


def anchor_key(value: float) -> str:
    return sweep.anchor_key(value)


def registered_seed_shifts(evidence_root: Path | None = None) -> set[int]:
    """Collect stream shifts registered by every other protocol, lock, or compact under evidence/."""
    root = evidence_root if evidence_root is not None else PACKAGE_ROOT / "evidence"
    shifts: set[int] = set()
    for path in sorted(root.glob("*.json")):
        if path.name.startswith("projective_operator_swap_control"):
            continue
        for match in _SHIFT_PATTERN.finditer(path.read_text(encoding="utf-8", errors="replace")):
            shifts.add(int(match.group(1)))
    return shifts


def _tensor_digest(*tensors: torch.Tensor) -> str:
    digest = hashlib.sha256()
    for tensor in tensors:
        array = tensor.detach().cpu().numpy()
        digest.update(str(array.dtype).encode("ascii"))
        digest.update(str(array.shape).encode("ascii"))
        digest.update(np.ascontiguousarray(array).tobytes())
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
        "rendered_tables": [_package_relative(item, "rendered table") for item in contract["rendered_tables"]],
    }


def result_path(protocol: dict[str, Any], *, phase: str, seed: int) -> Path:
    paths = canonical_paths(protocol)
    if phase == "develop":
        return paths["development_root"] / f"seed_{int(seed)}" / "result.json"
    if phase == "confirm":
        return paths["confirmatory_root"] / f"seed_{int(seed)}" / "result.json"
    raise ValueError(f"unknown phase: {phase}")


def implementation_manifest() -> list[dict[str, str]]:
    return [
        {"path": relative, "hash_mode": "text_lf_v1", "sha256": sha256_file(PACKAGE_ROOT / relative, "text_lf_v1")}
        for relative in IMPLEMENTATION_PATHS
    ]


def _validate_grid(values: Any, label: str) -> list[float]:
    resolved = [float(value) for value in values]
    if len(resolved) < 3 or resolved != sorted(resolved) or len(set(resolved)) != len(resolved) or any(
        not math.isfinite(value) or value <= 0.0 for value in resolved
    ):
        raise ValueError(f"{label} must be finite, positive, unique, and sorted")
    return resolved


def validate_protocol(protocol: dict[str, Any], *, allow_draft: bool) -> None:
    statuses = {"draft_unexecuted", "frozen_before_development"} if allow_draft else {"frozen_before_development"}
    if protocol.get("status") not in statuses:
        raise ValueError(f"invalid protocol status: {protocol.get('status')}")
    if protocol.get("experiment") != EXPERIMENT:
        raise ValueError("protocol experiment mismatch")
    if protocol.get("paper_evidence_eligible") is not False:
        raise ValueError("results remain ineligible until strict aggregation and audit complete")
    if protocol.get("source_family_oracle_used") is not False:
        raise ValueError("source-family conditioning is forbidden")
    if protocol.get("learned_initializer_used") is not False:
        raise ValueError("the operator-swap control must not use a learned initializer")
    contract = protocol["comparison_contract"]
    if contract["representations"] != list(REPRESENTATIONS):
        raise ValueError("representation contract changed")
    if contract["optimizer"] != "adam" or int(contract["updates"]) != 80 or int(contract["rank"]) != 6:
        raise ValueError("the control replays rank six, Adam, 80 updates")
    if contract["anchor_target"] != "diag(S0)/trace(S0)":
        raise ValueError("the anchor target must be the common diagonal of the origin")
    if contract["objective"] != (
        "best_scaled_relative_CSM_error(C,HSH*) + lambda*D(diag(S)/trace(S),diag(S0)/trace(S0))"
    ):
        raise ValueError("the physical objective changed")
    anchors = [float(value) for value in protocol["anchor_weights"]]
    if anchors != sorted(anchors) or len(set(anchors)) != len(anchors) or any(a < 0.0 for a in anchors):
        raise ValueError("anchor weights must be sorted, unique, and nonnegative")
    if 0.0 not in anchors or 0.05 not in anchors:
        raise ValueError("anchor weights must contain 0 and the published 0.05")
    if [anchor_key(value) for value in anchors] != list(protocol["anchor_weight_keys"]):
        raise ValueError("anchor-weight keys do not match the anchor weights")
    operators = protocol["operators"]
    if [str(item["name"]) for item in operators] != list(OPERATORS):
        raise ValueError("operator set changed")
    for item in operators:
        if int(item["rows"]) != int(protocol["geometry_config"]["n_mics"]):
            raise ValueError("operators must have as many rows as the acoustic array has microphones")
    origin = protocol["origin"]
    if origin["name"] != ORIGIN_NAME or int(origin["rank"]) != int(contract["rank"]):
        raise ValueError("origin contract changed")
    share = float(origin["coherent_share"])
    floor = float(origin["relative_power_floor"])
    if not 0.0 < share < 1.0 or not 0.0 < floor < 1.0:
        raise ValueError("origin coherent share and floor must lie strictly inside (0, 1)")
    if protocol["source_families"] != list(base.engine.benchmark.CASES):
        raise ValueError("source-family set changed")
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
    dev_streams = list(development["streams"])
    confirm_streams = list(protocol["confirmatory_streams"])
    for streams, label in ((dev_streams, "development"), (confirm_streams, "confirmatory")):
        if [str(s["operator"]) for s in streams] != list(OPERATORS):
            raise ValueError(f"{label} streams must cover each operator exactly once, in order")
        if any(int(s["eval_per_case"]) < 1 for s in streams):
            raise ValueError(f"{label} streams need at least one observation per family")
    shifts = [int(s["eval_seed_shift"]) for s in dev_streams + confirm_streams]
    if len(set(shifts)) != len(shifts):
        raise ValueError("evaluation shifts must be distinct")
    if protocol["freshness_contract"]["registry_scan"] != FRESHNESS_REGISTRY_SCAN:
        raise ValueError("freshness registry rule changed")
    collisions = sorted(set(shifts).intersection(registered_seed_shifts()))
    if collisions:
        raise ValueError(f"evaluation shifts collide with registered streams: {collisions}")
    if int(protocol["torch_num_threads"]) < 1:
        raise ValueError("torch_num_threads must be positive")
    canonical_paths(protocol)
    if protocol["status"] == "frozen_before_development":
        for row in protocol["implementation_files"]:
            actual = sha256_file(PACKAGE_ROOT / row["path"], row["hash_mode"])
            if actual != row["sha256"]:
                raise ValueError(f"implementation hash mismatch for {row['path']}")


# --------------------------------------------------------------------------- problem construction
def build_geometry(protocol: dict[str, Any]):
    args = SimpleNamespace(**copy.deepcopy(protocol["geometry_config"]))
    grid, microphones, grid_t = base.engine.make_geometry(args)
    return grid, microphones, grid_t


def grid_pitch(grid) -> float:
    return float(min(abs(grid.x[1] - grid.x[0]), abs(grid.y[1] - grid.y[0])))


def make_operator(name: str, rows: int, grid_xy: np.ndarray, pitch: float, rng: np.random.Generator) -> torch.Tensor:
    """Draw one fixed non-acoustic operator H of shape (rows, N) with unit-scale columns on average."""
    n_points = int(grid_xy.shape[0])
    if name == "gaussian":
        real = rng.standard_normal((rows, n_points))
        imag = rng.standard_normal((rows, n_points))
        matrix = (real + 1j * imag) / math.sqrt(2.0 * rows)
    elif name == "fourier":
        f_max = 0.5 / float(pitch)
        radius = f_max * np.sqrt(rng.uniform(0.0, 1.0, size=rows))
        angle = rng.uniform(0.0, 2.0 * math.pi, size=rows)
        baselines = np.stack([radius * np.cos(angle), radius * np.sin(angle)], axis=1)
        phase = -2.0 * math.pi * baselines @ grid_xy.T
        matrix = np.exp(1j * phase) / math.sqrt(rows)
    else:
        raise ValueError(f"unknown operator: {name}")
    tensor = torch.as_tensor(np.ascontiguousarray(matrix), dtype=torch.complex64)
    if not bool(torch.all(torch.isfinite(tensor))):
        raise FloatingPointError("operator is not finite")
    return tensor


def make_observation(case: str, grid, operator: torch.Tensor, rng: np.random.Generator, noise_min: float, noise_max: float) -> dict[str, Any]:
    source = base.engine.benchmark.make_source(case, grid, rng)
    log_noise = float(rng.uniform(np.log10(float(noise_min)), np.log10(float(noise_max))))
    noise_power = 10.0**log_noise
    csm = simulate_csm(operator, source.covariance.to(torch.complex64), noise_power=noise_power)
    return {"C": csm, "target": source.power.float(), "noise_power": float(noise_power)}


def beamform_then_factor_origin(
    csm: torch.Tensor,
    operator: torch.Tensor,
    *,
    rank: int,
    coherent_share: float,
    relative_power_floor: float,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
    """Deterministic conventional-chart origin (q, L) built from B = H* C H per observation.

    q is the floored, normalized beamformed diagonal; L holds the top-``rank``
    eigenvectors of B scaled so that the coherent block carries ``coherent_share``
    of the unit-trace covariance.  Both quantities depend only on the observation
    and the operator, never on source labels.
    """
    if csm.ndim != 3 or operator.ndim != 2:
        raise ValueError("csm must be (B, M, M) and operator (M, N)")
    source_domain = operator.conj().transpose(-2, -1) @ csm.to(operator.dtype) @ operator
    source_domain = 0.5 * (source_domain + source_domain.conj().transpose(-2, -1))
    diagonal = source_domain.diagonal(dim1=-2, dim2=-1).real
    if not bool(torch.all(torch.isfinite(diagonal))):
        raise FloatingPointError("beamformed diagonal is not finite")
    floor = float(relative_power_floor) * torch.amax(diagonal, dim=-1, keepdim=True)
    floored = torch.maximum(diagonal, floor)
    floor_fraction = float(torch.mean((diagonal < floor).float()))
    power = floored / torch.sum(floored, dim=-1, keepdim=True)
    eigenvalues, eigenvectors = torch.linalg.eigh(source_domain.to(torch.complex128))
    top_values = eigenvalues[..., -int(rank):].clamp_min(0.0)
    top_vectors = eigenvectors[..., -int(rank):]
    total = torch.sum(top_values, dim=-1, keepdim=True)
    if bool(torch.any(total <= 0.0)):
        raise ValueError("beamformed source-domain matrix has no positive spectrum")
    target_energy = float(coherent_share) / (1.0 - float(coherent_share))
    scale = torch.sqrt(target_energy * top_values / total)
    factor = (top_vectors * scale.unsqueeze(-2).to(top_vectors.dtype)).to(torch.complex64)
    diagnostics = {
        "floor_fraction": floor_fraction,
        "coherent_share_realized": float(torch.mean(torch.sum(torch.abs(factor) ** 2, dim=(-2, -1)) / (1.0 + torch.sum(torch.abs(factor) ** 2, dim=(-2, -1))))),
    }
    return power.float(), factor, diagnostics


def matched_origin(csm: torch.Tensor, operator: torch.Tensor, protocol: dict[str, Any]) -> tuple[dict[str, tuple[torch.Tensor, torch.Tensor]], torch.Tensor, dict[str, float]]:
    origin = protocol["origin"]
    power, factor, diagnostics = beamform_then_factor_origin(
        csm, operator, rank=int(origin["rank"]), coherent_share=float(origin["coherent_share"]),
        relative_power_floor=float(origin["relative_power_floor"]),
    )
    coordinates = matched_initial_coordinates(power, factor, origin="legacy")
    anchor = covariance_diagonal_map(power, factor, "legacy").detach()
    reference = trace_normalized_covariance(*coordinates["legacy"], "legacy")
    other = trace_normalized_covariance(*coordinates["power_coherence"], "power_coherence")
    invariants = {"covariance": float(torch.amax(torch.abs(reference - other)))}
    anchor_weight = float(protocol["comparison_contract"]["invariant_anchor_weight"])
    steering = operator.unsqueeze(0).expand(csm.shape[0], -1, -1)
    objectives = {}
    for representation in REPRESENTATIONS:
        power_r, factor_r = coordinates[representation]
        objective, csm_loss, anchor_loss = projective_objective(
            csm, steering, power_r, factor_r, representation=representation, anchor_map=anchor, anchor_weight=anchor_weight
        )
        objectives[representation] = (float(objective), float(csm_loss), float(anchor_loss))
    invariants["objective"] = abs(objectives["legacy"][0] - objectives["power_coherence"][0])
    invariants["csm"] = abs(objectives["legacy"][1] - objectives["power_coherence"][1])
    invariants["anchor"] = abs(objectives["legacy"][2] - objectives["power_coherence"][2])
    return coordinates, anchor, {**invariants, **diagnostics}


def _representation_order(seed: int, stream_index: int, case_index: int) -> list[str]:
    forward = (int(seed) + stream_index + case_index) % 2 == 0
    return list(REPRESENTATIONS) if forward else list(reversed(REPRESENTATIONS))


def evaluate_stream(
    protocol: dict[str, Any],
    stream: dict[str, Any],
    seed: int,
    grid,
    grid_t: torch.Tensor,
    *,
    phase: str,
    step_sizes: dict[str, dict[str, list[float]]],
    stream_index: int,
) -> dict[str, Any]:
    contract = protocol["comparison_contract"]
    operator_name = str(stream["operator"])
    operator_index = list(OPERATORS).index(operator_name)
    rows_count = int(next(item["rows"] for item in protocol["operators"] if item["name"] == operator_name))
    shift = int(stream["eval_seed_shift"])
    operator_rng = np.random.default_rng(int(seed) + shift + 7919 * operator_index)
    grid_xy = np.asarray(grid.points[:, :2], dtype=np.float64)
    operator = make_operator(operator_name, rows_count, grid_xy, grid_pitch(grid), operator_rng)
    anchors = [float(value) for value in protocol["anchor_weights"]]
    noise_min = float(protocol["geometry_config"]["noise_min"])
    noise_max = float(protocol["geometry_config"]["noise_max"])
    rows: list[dict[str, Any]] = []
    maxima = {"covariance": 0.0, "anchor": 0.0, "csm": 0.0, "objective": 0.0}
    origin_diagnostics = {"floor_fraction_max": 0.0, "coherent_share_realized_min": 1.0, "coherent_share_realized_max": 0.0}
    digests: dict[str, str] = {}
    for case_index, case in enumerate(protocol["source_families"]):
        rng = np.random.default_rng(int(seed) + shift + 1009 * case_index)
        observations = [make_observation(str(case), grid, operator, rng, noise_min, noise_max) for _ in range(int(stream["eval_per_case"]))]
        csm = torch.stack([obs["C"] for obs in observations])
        target = torch.stack([obs["target"] for obs in observations])
        target = base.engine.normalize_nonnegative_power(target)
        steering = operator.unsqueeze(0).expand(csm.shape[0], -1, -1)
        digests[str(case)] = _tensor_digest(csm, operator, target)
        coordinates, anchor, invariants = matched_origin(csm, operator, protocol)
        for key in maxima:
            maxima[key] = max(maxima[key], float(invariants[key]))
        origin_diagnostics["floor_fraction_max"] = max(origin_diagnostics["floor_fraction_max"], invariants["floor_fraction"])
        origin_diagnostics["coherent_share_realized_min"] = min(origin_diagnostics["coherent_share_realized_min"], invariants["coherent_share_realized"])
        origin_diagnostics["coherent_share_realized_max"] = max(origin_diagnostics["coherent_share_realized_max"], invariants["coherent_share_realized"])
        for anchor_weight in anchors:
            key = anchor_key(anchor_weight)
            for representation in _representation_order(int(seed), stream_index, case_index):
                initial_power, initial_factor = coordinates[representation]
                for step_size in step_sizes[key][representation]:
                    trajectory = sweep.refine_anchor_trajectory(
                        csm,
                        steering,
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
                    rows.append({
                        "operator": operator_name,
                        "case": str(case),
                        "anchor_weight": float(anchor_weight),
                        "anchor_weight_key": key,
                        "representation": representation,
                        "step_size": float(step_size),
                        "trajectory": trajectory,
                    })
    tolerances = protocol["same_s0_tolerances"]
    for key, value in maxima.items():
        if value > float(tolerances[key]):
            raise AssertionError(f"same-S0 {key} invariant failed: {value}")
    return {
        "name": str(stream["name"]),
        "operator": operator_name,
        "eval_seed_shift": shift,
        "eval_per_case": int(stream["eval_per_case"]),
        "operator_sha256": _tensor_digest(operator),
        "observation_sha256_by_family": digests,
        "maximum_initial_errors": maxima,
        "origin_diagnostics": origin_diagnostics,
        "rows": rows,
    }


def expected_row_count(protocol: dict[str, Any], phase: str, streams: list[dict[str, Any]]) -> int:
    per_arm = len(protocol["development"]["step_size_candidates"]) if phase == "develop" else 1
    return len(streams) * len(protocol["source_families"]) * len(protocol["anchor_weights"]) * len(REPRESENTATIONS) * per_arm


def validate_result(result: dict[str, Any], protocol: dict[str, Any], protocol_sha: str, *, phase: str, seed: int) -> None:
    if result.get("experiment") != EXPERIMENT or result.get("phase") != phase:
        raise ValueError("result experiment/phase mismatch")
    if int(result.get("seed", -1)) != int(seed):
        raise ValueError("result seed mismatch")
    if result.get("protocol_sha256") != protocol_sha:
        raise ValueError("result belongs to another protocol")
    if result.get("paper_evidence_eligible") is not False:
        raise ValueError("per-seed results must remain ineligible")
    if result.get("source_family_oracle_used") is not False or result.get("learned_initializer_used") is not False:
        raise ValueError("result provenance flags changed")
    if not base.recursive_finite(result):
        raise ValueError("result contains non-finite values")
    streams = list(protocol["development"]["streams"]) if phase == "develop" else list(protocol["confirmatory_streams"])
    if set(result["streams"]) != {str(stream["name"]) for stream in streams}:
        raise ValueError("result stream set mismatch")
    expected_rows = expected_row_count(protocol, phase, streams) // len(streams)
    for stream in streams:
        payload = result["streams"][str(stream["name"])]
        if payload["eval_seed_shift"] != int(stream["eval_seed_shift"]) or payload["operator"] != str(stream["operator"]):
            raise ValueError("result stream identity mismatch")
        if len(payload["rows"]) != expected_rows:
            raise ValueError(f"stream {stream['name']}: expected {expected_rows} rows, found {len(payload['rows'])}")
        if set(payload["observation_sha256_by_family"]) != set(protocol["source_families"]):
            raise ValueError("observation digest family set mismatch")
        if len(str(payload.get("operator_sha256", ""))) != 64:
            raise ValueError("stream lacks its operator digest")
        for row in payload["rows"]:
            terminal = row["trajectory"][-1]
            if int(terminal["updates"]) != int(protocol["comparison_contract"]["updates"]):
                raise ValueError("trajectory does not end at the contracted update count")
            if row["anchor_weight_key"] != anchor_key(row["anchor_weight"]):
                raise ValueError("anchor-weight key mismatch")
    if phase == "confirm" and not isinstance(result.get("development_lock_sha256"), str):
        raise ValueError("confirmatory result lacks its development lock digest")


def phase_step_sizes(protocol: dict[str, Any], phase: str, development_lock: Path | None, protocol_sha: str) -> tuple[dict[str, dict[str, list[float]]], str | None]:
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
    return lock["selected_step_size"], lock_sha


def resolve_stream_step_sizes(all_step_sizes: dict[str, Any], phase: str, operator: str) -> dict[str, dict[str, list[float]]]:
    """Development uses one grid for every operator; the lock stores per-operator selections."""
    if phase == "develop":
        return all_step_sizes
    selected = all_step_sizes[operator]
    return {key: {rep: [float(selected[key][rep])] for rep in REPRESENTATIONS} for key in selected}


def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=PACKAGE_ROOT / FROZEN_PROTOCOL_PATH)
    parser.add_argument("--phase", choices=["develop", "confirm"], required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--development-lock", type=Path)
    parser.add_argument("--device", choices=["cpu"], default="cpu")
    parser.add_argument("--preflight", action="store_true")
    cli = parser.parse_args(argv)

    protocol, protocol_sha = load_json_snapshot(cli.protocol)
    validate_protocol(protocol, allow_draft=bool(cli.preflight))
    allowed_seeds = [int(v) for v in protocol["development"]["seeds"]] if cli.phase == "develop" else [int(v) for v in protocol["confirmatory_seeds"]]
    if int(cli.seed) not in allowed_seeds:
        raise ValueError(f"seed {cli.seed} is not assigned to phase {cli.phase}")
    streams = list(protocol["development"]["streams"]) if cli.phase == "develop" else list(protocol["confirmatory_streams"])
    out = cli.out if cli.out is not None else result_path(protocol, phase=cli.phase, seed=int(cli.seed))
    if cli.preflight:
        result = {
            "preflight": "passed",
            "phase": cli.phase,
            "seed": int(cli.seed),
            "protocol_sha256": protocol_sha,
            "protocol_status": protocol["status"],
            "expected_rows": expected_row_count(protocol, cli.phase, streams),
            "output": str(out.relative_to(PACKAGE_ROOT)).replace("\\", "/"),
        }
        print(json.dumps(result, sort_keys=True))
        return result
    if protocol["status"] != "frozen_before_development":
        raise ValueError("formal execution requires the frozen protocol")
    if out.exists():
        raise FileExistsError(f"refusing to overwrite {out}")
    all_step_sizes, lock_sha = phase_step_sizes(protocol, cli.phase, cli.development_lock, protocol_sha)
    torch.set_num_threads(int(protocol["torch_num_threads"]))
    torch.manual_seed(int(cli.seed))
    grid, _microphones, grid_t = build_geometry(protocol)
    started = time.perf_counter()
    evaluated = {}
    for stream_index, stream in enumerate(streams):
        evaluated[str(stream["name"])] = evaluate_stream(
            protocol, stream, int(cli.seed), grid, grid_t,
            phase=cli.phase,
            step_sizes=resolve_stream_step_sizes(all_step_sizes, cli.phase, str(stream["operator"])),
            stream_index=stream_index,
        )
    result = {
        "schema_version": 1,
        "experiment": EXPERIMENT,
        "paper_evidence_eligible": False,
        "phase": cli.phase,
        "seed": int(cli.seed),
        "protocol_sha256": protocol_sha,
        "development_lock_sha256": lock_sha,
        "source_family_oracle_used": False,
        "learned_initializer_used": False,
        "runtime_versions": {"python": sys.version.split()[0], "numpy": np.__version__, "torch": torch.__version__},
        "projective_equivalence": projective_equivalence_metadata(),
        "anchor_weights": [float(value) for value in protocol["anchor_weights"]],
        "step_sizes": all_step_sizes,
        "grid_points": int(grid.points.shape[0]),
        "streams": evaluated,
        "runtime_seconds": float(time.perf_counter() - started),
    }
    validate_result(result, protocol, protocol_sha, phase=cli.phase, seed=int(cli.seed))
    if sha256_file(cli.protocol) != protocol_sha:
        raise RuntimeError("protocol changed during execution")
    if cli.phase == "confirm" and sha256_file(cli.development_lock) != lock_sha:
        raise RuntimeError("development lock changed during execution")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    print(out)
    return result


if __name__ == "__main__":
    main()
