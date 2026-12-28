#!/usr/bin/env python
"""Run a development-only 2x2 power--coherence/refiner-aware smoke test.

The four arms share architecture, initialization, training observations,
optimizer, parameter count, and refinement hyperparameters.  They differ only
in covariance representation and whether training targets raw or terminal
(post-refinement) outputs.  Results are explicitly ineligible as paper
evidence; a fresh protocol must be frozen before any confirmatory run.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import optim


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
SCRIPTS = ROOT / "scripts"
for search_path in (SRC, SCRIPTS):
    if str(search_path) not in sys.path:
        sys.path.insert(0, str(search_path))

import train_submission_synthetic_benchmark as benchmark  # noqa: E402
from aero_loc_ml.geometry import circular_array, rectangular_scan_grid  # noqa: E402
from aero_loc_ml.power_coherence import RawCoherenceFactorHead, normalize_nonnegative_power  # noqa: E402
from aero_loc_ml.refiner_aware import (  # noqa: E402
    best_scaled_relative_error,
    differentiable_refine,
    map_shape_loss,
    representation_covariance,
    representation_csm,
    representation_power_map,
)
from aero_loc_ml.training import dynamic_range_false_positive_rate  # noqa: E402


ARMS = (
    ("legacy_raw", "legacy", "raw", "power_gated_initial"),
    ("legacy_terminal", "legacy", "terminal", "power_gated_initial"),
    ("separated_raw", "power_coherence", "raw", "power_gated_initial"),
    ("separated_terminal", "power_coherence", "terminal", "power_gated_initial"),
    ("native_raw", "power_coherence", "raw", "raw_initial"),
    ("native_terminal", "power_coherence", "terminal", "raw_initial"),
)


def state_digest(*modules: torch.nn.Module) -> str:
    digest = hashlib.sha256()
    for module in modules:
        for name, value in sorted(module.state_dict().items()):
            digest.update(name.encode("utf-8"))
            tensor = value.detach().cpu().contiguous()
            digest.update(str(tensor.dtype).encode("ascii"))
            digest.update(np.asarray(tensor.shape, dtype=np.int64).tobytes())
            digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def data_args(args: argparse.Namespace) -> SimpleNamespace:
    """Observable-only simulator contract consumed by make_batch."""
    return SimpleNamespace(
        frequencies=str(args.frequencies),
        frequency_jitter=float(args.frequency_jitter),
        noise_min=float(args.noise_min),
        noise_max=float(args.noise_max),
        speed_of_sound=float(args.speed_of_sound),
        mic_dropout_fraction=0.0,
        array_jitter_std_m=0.0,
        train_mic_dropout_max=0.0,
        train_array_jitter_max_m=0.0,
    )


def make_geometry(args: argparse.Namespace):
    grid = rectangular_scan_grid(
        width_m=float(args.scan_width),
        height_m=float(args.scan_height),
        nx=int(args.grid_nx),
        ny=int(args.grid_ny),
        distance_m=float(args.scan_distance),
    )
    microphones = circular_array(radius_m=float(args.array_radius), n_mics=int(args.n_mics))
    return (
        grid,
        torch.as_tensor(microphones, dtype=torch.float32),
        torch.as_tensor(grid.points, dtype=torch.float32),
    )


def make_models(args: argparse.Namespace, grid):
    prior = benchmark.LearnedPriorNet(
        grid.shape,
        channels=int(args.channels),
        input_maps=2,
        case_conditioned=False,
    )
    head = RawCoherenceFactorHead(
        grid.shape,
        rank=int(args.rank),
        channels=int(args.head_channels),
    )
    device = torch.device(str(getattr(args, "device", "cpu")))
    return prior.to(device), head.to(device)


def move_batch(batch: dict, device: torch.device | str) -> dict:
    """Move tensor-valued observation fields while preserving labels/lists."""
    target = torch.device(device)
    return {
        key: value.to(target) if isinstance(value, torch.Tensor) else value
        for key, value in batch.items()
    }


def initializer_outputs(
    prior,
    head,
    batch: dict,
    factor_adapter: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    inputs = torch.stack([batch["bf"], batch["bf_dr"]], dim=1)
    power = normalize_nonnegative_power(prior(inputs, batch["frequency_norm"], None))
    factor = head(power)
    if factor_adapter == "power_gated_initial":
        factor = factor * torch.sqrt(power).to(factor.dtype).unsqueeze(-1)
    elif factor_adapter != "raw_initial":
        raise ValueError(f"unknown factor adapter: {factor_adapter}")
    return power, factor


def arm_outputs(
    batch: dict,
    power: torch.Tensor,
    factor: torch.Tensor,
    *,
    representation: str,
    training: str,
    args: argparse.Namespace,
    evaluation: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if training == "terminal":
        steps = int(args.eval_refine_steps if evaluation else args.train_refine_steps)
        return differentiable_refine(
            batch["Cs"],
            batch["Hs"],
            power,
            factor,
            representation=representation,
            steps=steps,
            step_size=float(args.refine_lr),
            anchor_weight=float(args.anchor_weight),
            create_graph=not evaluation,
        )
    source_map = representation_power_map(power, factor, representation)
    predicted_csm = representation_csm(batch["Hs"], power, factor, representation)
    inner = best_scaled_relative_error(batch["Cs"], predicted_csm)
    return source_map, predicted_csm, inner


def train_arm(
    name: str,
    representation: str,
    training: str,
    factor_adapter: str,
    args: argparse.Namespace,
    grid,
    mic_t: torch.Tensor,
    grid_t: torch.Tensor,
) -> tuple[torch.nn.Module, torch.nn.Module, dict]:
    torch.manual_seed(int(args.seed))
    prior, head = make_models(args, grid)
    initial_digest = state_digest(prior, head)
    parameter_count = sum(p.numel() for p in list(prior.parameters()) + list(head.parameters()))
    optimizer = optim.AdamW(
        list(prior.parameters()) + list(head.parameters()),
        lr=float(args.learning_rate),
        weight_decay=1e-5,
    )
    rng = np.random.default_rng(int(args.seed) + int(args.train_seed_shift))
    simulator_args = data_args(args)
    history = []
    start = time.perf_counter()
    for step in range(int(args.steps)):
        batch = benchmark.make_batch(
            benchmark.CASES,
            grid,
            mic_t,
            grid_t,
            simulator_args,
            rng,
            int(args.batch_size),
            augment=False,
        )
        batch = move_batch(batch, str(getattr(args, "device", "cpu")))
        power, factor = initializer_outputs(prior, head, batch, factor_adapter)
        source_map, predicted_csm, inner_loss = arm_outputs(
            batch,
            power,
            factor,
            representation=representation,
            training=training,
            args=args,
            evaluation=False,
        )
        loss_map = map_shape_loss(source_map, batch["target_power"])
        loss_csm = best_scaled_relative_error(batch["Cs"], predicted_csm)
        loss = loss_map + float(args.csm_weight) * loss_csm
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        gradient_norm = torch.nn.utils.clip_grad_norm_(
            list(prior.parameters()) + list(head.parameters()),
            float(args.gradient_clip),
        )
        if not torch.isfinite(gradient_norm):
            raise FloatingPointError(f"{name} produced a non-finite gradient at step {step}")
        optimizer.step()
        record = {
            "step": int(step),
            "loss": float(loss.detach()),
            "map": float(loss_map.detach()),
            "csm": float(loss_csm.detach()),
            "inner": float(inner_loss.detach()),
            "gradient_norm": float(gradient_norm.detach()),
        }
        if not all(np.isfinite(value) for value in record.values()):
            raise FloatingPointError(f"{name} produced a non-finite training record at step {step}")
        history.append(record)
    return prior.eval(), head.eval(), {
        "initial_state_sha256": initial_digest,
        "parameter_count": int(parameter_count),
        "runtime_seconds": float(time.perf_counter() - start),
        "first": history[0] if history else None,
        "last": history[-1] if history else None,
    }


def fixed_eval_batches(args, grid, mic_t, grid_t) -> dict[str, dict]:
    simulator_args = data_args(args)
    batches = {}
    for case_index, case in enumerate(benchmark.CASES):
        rng = np.random.default_rng(
            int(args.seed) + int(args.eval_seed_shift) + 1009 * int(case_index)
        )
        rows = [
            benchmark.make_observation(case, grid, mic_t, grid_t, simulator_args, rng)
            for _ in range(int(args.eval_per_case))
        ]
        batches[case] = benchmark.stack_rows(rows)
    return batches


def parse_float_list(values: str) -> list[float]:
    parsed = [float(value.strip()) for value in str(values).split(",") if value.strip()]
    if not parsed or any(value < 0.0 for value in parsed):
        raise ValueError("anchor sweep must contain nonnegative values")
    return parsed


def evaluate_arm(
    prior,
    head,
    representation: str,
    training: str,
    factor_adapter: str,
    args,
    batches,
) -> dict:
    del training  # Training target must not select the evaluation path.
    anchor_values = parse_float_list(args.eval_anchor_sweep)
    if not any(abs(value - float(args.anchor_weight)) < 1e-12 for value in anchor_values):
        anchor_values.append(float(args.anchor_weight))
    anchor_values = sorted(set(anchor_values))
    rows_by_anchor = {f"{value:g}": [] for value in anchor_values}
    max_diagonal_error = 0.0
    minimum_eigenvalue = float("inf")
    start = time.perf_counter()
    for case, batch in batches.items():
        batch = move_batch(batch, str(getattr(args, "device", "cpu")))
        with torch.no_grad():
            power, factor = initializer_outputs(prior, head, batch, factor_adapter)
            raw_map = representation_power_map(power, factor, representation)
            raw_csm = representation_csm(batch["Hs"], power, factor, representation)
            # One sample is sufficient for the expensive dense PSD diagnostic;
            # map/CSM metrics use the algebraically equivalent fast path.
            covariance = representation_covariance(power[:1], factor[:1], representation)
            diagonal = torch.diagonal(covariance, dim1=-2, dim2=-1).real
            diagonal_error = torch.max(
                torch.abs(diagonal - normalize_nonnegative_power(power[:1]))
            )
            max_diagonal_error = max(max_diagonal_error, float(diagonal_error))
            minimum_eigenvalue = min(
                minimum_eigenvalue,
                float(torch.linalg.eigvalsh(covariance).amin()),
            )
        target_n = normalize_nonnegative_power(batch["target_power"])
        raw_shape = float(torch.mean(torch.sum(torch.abs(raw_map - target_n), dim=-1)))
        raw_csm_error = float(best_scaled_relative_error(batch["Cs"], raw_csm))
        # Every arm is deployed through the identical refiner.  The sweep is a
        # diagnostic curve, not post-hoc selection of a winning anchor.
        for anchor_value in anchor_values:
            source_map, predicted_csm, _ = differentiable_refine(
                batch["Cs"],
                batch["Hs"],
                power.detach(),
                factor.detach(),
                representation=representation,
                steps=int(args.eval_refine_steps),
                step_size=float(args.refine_lr),
                anchor_weight=float(anchor_value),
                create_graph=False,
            )
            map_n = normalize_nonnegative_power(source_map.detach())
            predicted_csm = predicted_csm.detach()
            rows_by_anchor[f"{anchor_value:g}"].append(
                {
                    "case": case,
                    "raw_shape_l1": raw_shape,
                    "terminal_shape_l1": float(
                        torch.mean(torch.sum(torch.abs(map_n - target_n), dim=-1))
                    ),
                    "terminal_fp_m20": float(
                        dynamic_range_false_positive_rate(map_n, target_n, threshold_db=-20.0)
                    ),
                    "raw_csm_error": raw_csm_error,
                    "terminal_csm_error": float(
                        best_scaled_relative_error(batch["Cs"], predicted_csm)
                    ),
                }
            )
    sweep = {}
    for anchor_key, rows in rows_by_anchor.items():
        metric_keys = tuple(key for key in rows[0] if key != "case")
        aggregate = {key: float(np.mean([row[key] for row in rows])) for key in metric_keys}
        if not all(np.isfinite(value) for value in aggregate.values()):
            raise FloatingPointError("evaluation produced a non-finite aggregate")
        sweep[anchor_key] = {"aggregate": aggregate, "per_case": rows}
    primary = sweep[f"{float(args.anchor_weight):g}"]
    return {
        "aggregate": primary["aggregate"],
        "per_case": primary["per_case"],
        "primary_anchor_weight": float(args.anchor_weight),
        "anchor_sweep": sweep,
        "max_covariance_diagonal_error": float(max_diagonal_error),
        "minimum_covariance_eigenvalue": float(minimum_eigenvalue),
        "runtime_seconds": float(time.perf_counter() - start),
    }


def paired_differences(arms: dict) -> dict:
    comparisons = {}
    pairs = (
        ("separated_raw", "legacy_raw"),
        ("separated_terminal", "legacy_terminal"),
        ("legacy_terminal", "legacy_raw"),
        ("separated_terminal", "separated_raw"),
        ("native_raw", "legacy_raw"),
        ("native_terminal", "legacy_terminal"),
        ("native_terminal", "native_raw"),
        ("separated_raw", "native_raw"),
    )
    for left, right in pairs:
        if left not in arms or right not in arms:
            continue
        comparisons[f"{left}_minus_{right}"] = {
            metric: float(
                arms[left]["evaluation"]["aggregate"][metric]
                - arms[right]["evaluation"]["aggregate"][metric]
            )
            for metric in arms[left]["evaluation"]["aggregate"]
        }
    return comparisons


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "outputs" / "power_coherence_smoke" / "smoke.json")
    parser.add_argument(
        "--arms",
        default=",".join(name for name, _, _, _ in ARMS),
        help="Comma-separated development arms; a subset may be used for multi-seed screening.",
    )
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--train-seed-shift", type=int, default=1_910_000)
    parser.add_argument("--eval-seed-shift", type=int, default=1_920_000)
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--eval-per-case", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=1.5e-3)
    parser.add_argument("--csm-weight", type=float, default=0.8)
    parser.add_argument("--gradient-clip", type=float, default=1.0)
    parser.add_argument("--train-refine-steps", type=int, default=3)
    parser.add_argument("--eval-refine-steps", type=int, default=12)
    parser.add_argument("--refine-lr", type=float, default=0.05)
    parser.add_argument("--anchor-weight", type=float, default=0.20)
    parser.add_argument("--eval-anchor-sweep", default="0,0.05,0.2,1,4")
    parser.add_argument("--grid-nx", type=int, default=15)
    parser.add_argument("--grid-ny", type=int, default=11)
    parser.add_argument("--scan-width", type=float, default=1.2)
    parser.add_argument("--scan-height", type=float, default=0.9)
    parser.add_argument("--scan-distance", type=float, default=1.4)
    parser.add_argument("--n-mics", type=int, default=20)
    parser.add_argument("--array-radius", type=float, default=0.45)
    parser.add_argument("--speed-of-sound", type=float, default=343.0)
    parser.add_argument("--frequencies", default="1200,2200,3400")
    parser.add_argument("--frequency-jitter", type=float, default=0.08)
    parser.add_argument("--noise-min", type=float, default=1e-5)
    parser.add_argument("--noise-max", type=float, default=2e-3)
    parser.add_argument("--channels", type=int, default=16)
    parser.add_argument("--head-channels", type=int, default=12)
    parser.add_argument("--rank", type=int, default=4)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> dict:
    args = parse_args(argv)
    torch.set_num_threads(1)
    grid, mic_t, grid_t = make_geometry(args)
    batches = fixed_eval_batches(args, grid, mic_t, grid_t)
    arm_results = {}
    requested_arms = {value.strip() for value in str(args.arms).split(",") if value.strip()}
    known_arms = {name for name, _, _, _ in ARMS}
    if not requested_arms or not requested_arms.issubset(known_arms):
        raise ValueError(f"unknown or empty arm selection: {sorted(requested_arms - known_arms)}")
    selected_arms = [arm for arm in ARMS if arm[0] in requested_arms]
    for name, representation, training, factor_adapter in selected_arms:
        prior, head, train_record = train_arm(
            name,
            representation,
            training,
            factor_adapter,
            args,
            grid,
            mic_t,
            grid_t,
        )
        arm_results[name] = {
            "representation": representation,
            "training_target": training,
            "factor_adapter": factor_adapter,
            "training": train_record,
            "evaluation": evaluate_arm(
                prior, head, representation, training, factor_adapter, args, batches
            ),
        }

    digests = {result["training"]["initial_state_sha256"] for result in arm_results.values()}
    parameter_counts = {result["training"]["parameter_count"] for result in arm_results.values()}
    if len(digests) != 1 or len(parameter_counts) != 1:
        raise AssertionError("2x2 arms did not share initialization and parameter count")
    separated_diagonal_errors = [
        arm_results[name]["evaluation"]["max_covariance_diagonal_error"]
        for name in ("separated_raw", "separated_terminal", "native_raw", "native_terminal")
        if name in arm_results
    ]
    if separated_diagonal_errors and max(separated_diagonal_errors) > 3e-6:
        raise AssertionError(f"diagonal-preserving invariant failed: {separated_diagonal_errors}")

    result = {
        "schema_version": 1,
        "experiment": "power_coherence_2x2_development_smoke",
        "paper_evidence_eligible": False,
        "warning": "Development-only result; freeze a fresh protocol before confirmatory evaluation.",
        "conditioning_contract": "observable_only_v1",
        "case_conditioned": False,
        "source_family_oracle_used": False,
        "shared_initial_state_sha256": next(iter(digests)),
        "shared_parameter_count": next(iter(parameter_counts)),
        "config": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        "arms": arm_results,
        "paired_differences": paired_differences(arm_results),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(args.out)
    return result


if __name__ == "__main__":
    main()
