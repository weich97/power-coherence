#!/usr/bin/env python
"""Submission-scale synthetic benchmark with ground-truth source maps.

This runner is the Stage-1 evidence generator for the paper: it trains one
shared learned source prior across multiple structured aeroacoustic source
families, frequencies, and noise levels, then compares ML methods against
traditional BF/BF-DR/DAMAS-PGD/CLEAN-SC/sparse-covariance-fitting baselines on
held-out synthetic data with known source power and covariance.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn, optim
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from aero_loc_ml.forward import (  # noqa: E402
    ForwardModelConfig,
    beamform,
    clean_sc,
    damas_projected_gradient,
    diagonal_source_covariance,
    gridless_covariance_fit,
    psf_matrix,
    simulate_csm,
    sparse_bayesian_covariance_fit,
    sparse_covariance_fit,
    steering_matrix,
)
from aero_loc_ml.geometry import circular_array, multi_arm_spiral_array, rectangular_scan_grid  # noqa: E402
from aero_loc_ml.measured_csm_fit import fit_low_rank_csm  # noqa: E402
from aero_loc_ml.sources import SourceSample, arc_source, line_source, point_sources  # noqa: E402
from aero_loc_ml.training import dynamic_range_false_positive_rate, peak_location_error, peak_to_support_error  # noqa: E402
from aero_loc_ml.unrolled import LowRankCoherentHead  # noqa: E402


CASES = ("point", "line", "arc", "coherent_line", "coherent_arc", "turbine_blade")
CHECKPOINT_SCHEMA_VERSION = 2
CONDITIONING_CONTRACT_VERSION = 1
OBSERVABLE_ONLY_CONDITIONING = "observable_only_v1"
ORACLE_FAMILY_DIAGNOSTIC_CONDITIONING = "oracle_family_diagnostic_v1"
TRADITIONAL_METHODS = (
    "BF",
    "BF-DR",
    "DAMAS-PGD",
    "CLEAN-SC",
    "Sparse-CF",
    "SBL-CF",
    "LowRank-CF",
    "Gridless-CF",
)
ML_METHODS = (
    "Learned-Prior-Net",
    "Learned-Prior+SparseAssist",
    "Learned-Prior+SparseSharpen",
    "Learned-Prior+LowRankCSM",
    "Learned-Prior+CSMRefine",
    "Learned-Unrolled-Net",
    "Learned-Unrolled+LowRankCSM",
    "Learned-Unrolled+CSMRefine",
)
LEARNED_BASELINE_METHODS = ("BlackBox-CNN", "BlackBox-UNet", "BlackBox-ViT")
ALL_METHODS = TRADITIONAL_METHODS + ML_METHODS
SOURCE_SHOWCASE_METHODS = (
    "Truth",
    "BF-DR",
    "DAMAS-PGD",
    "CLEAN-SC",
    "Sparse-CF",
    "SBL-CF",
    "LowRank-CF",
    "Gridless-CF",
    "Learned-Prior-Net",
    "Learned-Prior+SparseSharpen",
    "Learned-Prior+LowRankCSM",
)
COLUMN_LABELS = {
    "Truth": "Truth",
    "BlackBox-CNN": "BlackBox",
    "Learned-Unrolled-Net": "Unrolled",
    "BF-DR": "BF-DR",
    "DAMAS-PGD": "DAMAS",
    "CLEAN-SC": "CLEAN-SC",
    "Sparse-CF": "Sparse-CF",
    "SBL-CF": "SBL-CF",
    "LowRank-CF": "LowRank-CF",
    "Gridless-CF": "Gridless-CF",
    "Learned-Prior-Net": "Prior",
    "Learned-Prior+SparseAssist": "Prior+Sparse",
    "Learned-Prior+SparseSharpen": "Prior+Sharpen",
    "Learned-Prior+LowRankCSM": "Prior+LowRank",
    "Learned-Prior+CSMRefine": "Prior+Refine",
}
PRIMARY_GATE_METRICS = ("shape_l1", "fp_m20", "csm_rel_error")
DIAGNOSTIC_METRICS = ("peak_err_m", "peak_support_err_m")
CHECKPOINT_CONFIG_FIELDS = (
    "grid_nx",
    "grid_ny",
    "scan_width",
    "scan_height",
    "scan_distance",
    "n_mics",
    "array_radius",
    "speed_of_sound",
    "frequencies",
    "frequency_jitter",
    "noise_min",
    "noise_max",
    "batch_size",
    "eval_per_case",
    "damas_iter",
    "clean_sc_iter",
    "clean_sc_loop_gain",
    "sparse_cf_iter",
    "sparse_cf_sparsity",
    "sparse_cf_offdiag",
    "sbl_cf_iter",
    "sbl_cf_outer_iter",
    "sbl_cf_sparsity",
    "sbl_cf_reweight_eps",
    "sbl_cf_offdiag",
    "low_rank_cf_rank",
    "low_rank_cf_steps",
    "low_rank_cf_lr",
    "low_rank_cf_sparsity",
    "low_rank_cf_tv",
    "gridless_cf_sources",
    "gridless_cf_steps",
    "gridless_cf_lr",
    "gridless_cf_splat_sigma",
    "gridless_cf_offdiag",
    "gridless_cf_sparsity",
    "channels",
    "head_channels",
    "rank",
    "prior_input",
    "case_conditioned",
    "lowrank_map_weight",
    "diag_csm_weight",
    "csm_weight",
    "covariance_weight",
    "support_loss_weight",
    "refine_steps",
    "refine_lr",
    "refine_anchor_weight",
    "refine_support_weight",
    "stress_shape_blend_alpha",
    "prior_sharpen_power",
    "target_improvement_fraction",
    "train_mic_dropout_max",
    "train_array_jitter_max_m",
    "unrolled_layers",
    "unrolled_prox_channels",
    "unet_channels",
    "vit_dim",
    "vit_depth",
    "vit_heads",
    "seed",
)
CHECKPOINT_EVAL_OVERRIDE_FIELDS = (
    "eval_per_case",
    "damas_iter",
    "clean_sc_iter",
    "clean_sc_loop_gain",
    "sparse_cf_iter",
    "sparse_cf_sparsity",
    "sparse_cf_offdiag",
    "sbl_cf_iter",
    "sbl_cf_outer_iter",
    "sbl_cf_sparsity",
    "sbl_cf_reweight_eps",
    "sbl_cf_offdiag",
    "low_rank_cf_rank",
    "low_rank_cf_steps",
    "low_rank_cf_lr",
    "low_rank_cf_sparsity",
    "low_rank_cf_tv",
    "gridless_cf_sources",
    "gridless_cf_steps",
    "gridless_cf_lr",
    "gridless_cf_splat_sigma",
    "gridless_cf_offdiag",
    "gridless_cf_sparsity",
    "refine_steps",
    "refine_lr",
    "refine_anchor_weight",
    "refine_support_weight",
    "stress_shape_blend_alpha",
    "prior_sharpen_power",
    "prior_sharpen_power_sweep",
    "target_improvement_fraction",
    "eval_seed_shift",
    "noise_min",
    "noise_max",
    "mic_dropout_fraction",
    "array_jitter_std_m",
    "array_geometry",
    "skip_figures",
    "allow_oracle_family_diagnostic",
)


def build_conditioning_manifest(case_conditioned: bool, *, provenance: str = "declared_by_runner") -> dict:
    """Return the train/inference contract carried by every checkpoint/result.

    Source-family labels are simulator ground truth, not an observable available
    at deployment.  A family-conditioned model is therefore diagnostic-only,
    even when the label is supplied consistently during training and testing.
    """
    uses_oracle = bool(case_conditioned)
    return {
        "schema_version": CONDITIONING_CONTRACT_VERSION,
        "mode": ORACLE_FAMILY_DIAGNOSTIC_CONDITIONING if uses_oracle else OBSERVABLE_ONLY_CONDITIONING,
        "case_conditioned": uses_oracle,
        "uses_ground_truth_source_family": uses_oracle,
        "source_family_input": "ground_truth_one_hot" if uses_oracle else "none",
        "train_inference_contract_match": True,
        "deployment_evidence_eligible": not uses_oracle,
        "evidence_scope": "oracle_diagnostic_only" if uses_oracle else "deployment",
        "provenance": str(provenance),
    }


def _checkpoint_state_case_conditioned(checkpoint: dict) -> bool | None:
    state = checkpoint.get("prior_state")
    saved_args = checkpoint.get("args", {})
    if not isinstance(state, dict) or "net.0.weight" not in state:
        return None
    input_maps = prior_input_map_count(saved_args.get("prior_input", "both")) if isinstance(saved_args, dict) else 2
    in_channels = int(state["net.0.weight"].shape[1])
    if in_channels == input_maps + 1:
        return False
    if in_channels == input_maps + 1 + len(CASES):
        return True
    raise ValueError(
        f"Checkpoint prior input channels ({in_channels}) match neither observable-only "
        f"({input_maps + 1}) nor oracle-family ({input_maps + 1 + len(CASES)}) schema"
    )


def _verify_checkpoint_conditioning_consistency(checkpoint: dict, contract: dict) -> dict:
    expected = bool(contract["case_conditioned"])
    saved_args = checkpoint.get("args", {})
    if isinstance(saved_args, dict) and "case_conditioned" in saved_args:
        if bool(saved_args["case_conditioned"]) != expected:
            raise ValueError("Checkpoint args disagree with conditioning contract")
    state_conditioned = _checkpoint_state_case_conditioned(checkpoint)
    if state_conditioned is not None and state_conditioned != expected:
        raise ValueError("Checkpoint model input channels disagree with conditioning contract")
    return contract


def checkpoint_conditioning_contract(checkpoint: dict) -> dict:
    """Read the conditioning contract, conservatively upgrading old checkpoints."""
    saved = checkpoint.get("conditioning_manifest")
    if not isinstance(saved, dict) and isinstance(checkpoint.get("conditioning_contract"), dict):
        saved = checkpoint.get("conditioning_contract")
    if isinstance(saved, dict) and "uses_ground_truth_source_family" in saved:
        contract = dict(saved)
        uses_oracle = bool(contract["uses_ground_truth_source_family"])
        contract.setdefault("case_conditioned", uses_oracle)
        contract.setdefault("mode", ORACLE_FAMILY_DIAGNOSTIC_CONDITIONING if uses_oracle else OBSERVABLE_ONLY_CONDITIONING)
        contract.setdefault("deployment_evidence_eligible", not uses_oracle)
        contract.setdefault("evidence_scope", "oracle_diagnostic_only" if uses_oracle else "deployment")
        return _verify_checkpoint_conditioning_consistency(checkpoint, contract)

    stable_contract = checkpoint.get("conditioning_contract")
    if stable_contract in {OBSERVABLE_ONLY_CONDITIONING, ORACLE_FAMILY_DIAGNOSTIC_CONDITIONING}:
        return _verify_checkpoint_conditioning_consistency(
            checkpoint,
            build_conditioning_manifest(
                stable_contract == ORACLE_FAMILY_DIAGNOSTIC_CONDITIONING,
                provenance="checkpoint_contract_string",
            ),
        )

    saved_args = checkpoint.get("args", {})
    if isinstance(saved_args, dict) and "case_conditioned" in saved_args:
        return _verify_checkpoint_conditioning_consistency(
            checkpoint,
            build_conditioning_manifest(bool(saved_args["case_conditioned"]), provenance="legacy_checkpoint_args"),
        )

    # Last-resort structural inference for early local checkpoints whose args
    # predate the field.  Refuse ambiguous checkpoints instead of silently
    # declaring them deployment-safe.
    state_conditioned = _checkpoint_state_case_conditioned(checkpoint)
    if state_conditioned is not None:
        return build_conditioning_manifest(state_conditioned, provenance="legacy_checkpoint_state_inference")
    raise ValueError(
        "Checkpoint has no auditable source-family conditioning contract; "
        "it cannot be used as deployment evidence."
    )


def validate_checkpoint_conditioning(
    checkpoint: dict,
    *,
    allow_oracle_family_diagnostic: bool = False,
) -> dict:
    """Reject oracle-conditioned checkpoints unless diagnostic use is explicit."""
    contract = checkpoint_conditioning_contract(checkpoint)
    if bool(contract["uses_ground_truth_source_family"]) and not bool(allow_oracle_family_diagnostic):
        raise ValueError(
            "Checkpoint uses ground-truth source-family one-hot conditioning and is not eligible for "
            "deployment evidence. Re-run/train with --no-case-conditioned (the default), or pass "
            "--allow-oracle-family-diagnostic for an explicitly labelled diagnostic only."
        )
    return contract


def model_case_indices(args, cases: list[str]) -> torch.Tensor | None:
    """Supply family labels only for the explicitly acknowledged oracle diagnostic."""
    if not bool(getattr(args, "case_conditioned", False)):
        return None
    if not bool(getattr(args, "allow_oracle_family_diagnostic", False)):
        raise ValueError("source-family labels require --allow-oracle-family-diagnostic")
    return case_indices(cases)


def train_augment_enabled(args) -> bool:
    return float(getattr(args, "train_mic_dropout_max", 0.0)) > 0.0 or float(
        getattr(args, "train_array_jitter_max_m", 0.0)
    ) > 0.0


def sharpen_sweep_powers(args) -> list[float]:
    text = str(getattr(args, "prior_sharpen_power_sweep", "") or "")
    return parse_floats(text)


def sharpen_method_name(power: float) -> str:
    return f"Learned-Prior+Sharpen{float(power):.2f}"


def positive_sum_normalize(x: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    x = torch.relu(x)
    denom = x.sum(dim=-1, keepdim=True)
    return x / denom.clamp_min(float(eps))


def parse_floats(text: str) -> list[float]:
    return [float(v) for v in text.replace(";", ",").split(",") if v.strip()]


def _grid_sigma(grid) -> float:
    dx = abs(float(grid.x[1] - grid.x[0])) if len(grid.x) > 1 else 0.04
    dy = abs(float(grid.y[1] - grid.y[0])) if len(grid.y) > 1 else 0.04
    return 0.80 * min(dx, dy)


def _normalize_source(sample: SourceSample) -> SourceSample:
    total = sample.power.sum().clamp_min(1e-12)
    power = sample.power.float() / total
    covariance = sample.covariance.to(torch.complex64) / total.to(torch.complex64)
    return SourceSample(power=power, covariance=covariance, metadata=sample.metadata)


def combine_sources(samples: list[SourceSample], kind: str) -> SourceSample:
    power = torch.stack([s.power.float() for s in samples], dim=0).sum(dim=0)
    covariance = torch.stack([s.covariance.to(torch.complex64) for s in samples], dim=0).sum(dim=0)
    return _normalize_source(SourceSample(power=power, covariance=covariance, metadata={"kind": kind}))


def make_source(case: str, grid, rng: np.random.Generator) -> SourceSample:
    sigma = _grid_sigma(grid)
    x_min, x_max = float(grid.x[0]), float(grid.x[-1])
    y_min, y_max = float(grid.y[0]), float(grid.y[-1])
    span = min(x_max - x_min, y_max - y_min)

    if case == "point":
        return _normalize_source(
            point_sources(
                grid,
                n_sources=int(rng.integers(1, 4)),
                rng=rng,
                off_grid=True,
                gaussian_sigma_m=sigma,
                coherent=False,
            )
        )

    if case == "line":
        y0 = float(rng.uniform(0.50 * y_min, 0.50 * y_max))
        slope = float(rng.normal(scale=0.12 * (y_max - y_min)))
        return _normalize_source(
            line_source(
                grid,
                (0.82 * x_min, y0),
                (0.82 * x_max, y0 + slope),
                n_points=64,
                gaussian_sigma_m=sigma,
                coherent=False,
            )
        )

    if case == "arc":
        radius = float(rng.uniform(0.22, 0.42) * span)
        a0 = float(rng.uniform(-120.0, -30.0))
        a1 = a0 + float(rng.uniform(55.0, 150.0))
        return _normalize_source(
            arc_source(
                grid,
                radius_m=radius,
                angle_start_deg=a0,
                angle_end_deg=a1,
                n_points=80,
                gaussian_sigma_m=sigma,
                coherent=False,
            )
        )

    if case == "coherent_line":
        y0 = float(rng.uniform(0.50 * y_min, 0.50 * y_max))
        slope = float(rng.normal(scale=0.10 * (y_max - y_min)))
        return _normalize_source(
            line_source(
                grid,
                (0.82 * x_min, y0),
                (0.82 * x_max, y0 + slope),
                n_points=64,
                gaussian_sigma_m=sigma,
                coherent=True,
                coherence=float(rng.uniform(0.75, 0.98)),
                phase_slope=float(rng.uniform(-np.pi, np.pi)),
            )
        )

    if case == "coherent_arc":
        radius = float(rng.uniform(0.24, 0.42) * span)
        a0 = float(rng.uniform(-110.0, -40.0))
        a1 = a0 + float(rng.uniform(70.0, 160.0))
        return _normalize_source(
            arc_source(
                grid,
                radius_m=radius,
                angle_start_deg=a0,
                angle_end_deg=a1,
                n_points=96,
                gaussian_sigma_m=sigma,
                coherent=True,
                coherence=float(rng.uniform(0.72, 0.96)),
            )
        )

    if case == "turbine_blade":
        samples = []
        hub = np.array([0.0, 0.0])
        radius = 0.45 * span
        for blade in range(3):
            theta = float(rng.uniform(-0.12, 0.12) + blade * 2.0 * np.pi / 3.0)
            r0 = 0.18 * radius
            r1 = float(rng.uniform(0.72, 0.98) * radius)
            start = hub + r0 * np.array([np.cos(theta), np.sin(theta)])
            end = hub + r1 * np.array([np.cos(theta), np.sin(theta)])
            samples.append(
                line_source(
                    grid,
                    tuple(start),
                    tuple(end),
                    n_points=48,
                    gaussian_sigma_m=sigma,
                    coherent=True,
                    coherence=float(rng.uniform(0.50, 0.88)),
                    phase_slope=float(rng.uniform(-np.pi, np.pi)),
                )
            )
        tip_theta = float(rng.uniform(-np.pi, np.pi))
        samples.append(
            arc_source(
                grid,
                radius_m=float(rng.uniform(0.78, 1.02) * radius),
                angle_start_deg=np.rad2deg(tip_theta),
                angle_end_deg=np.rad2deg(tip_theta) + float(rng.uniform(35.0, 110.0)),
                n_points=72,
                gaussian_sigma_m=sigma,
                coherent=True,
                coherence=float(rng.uniform(0.45, 0.85)),
            )
        )
        return combine_sources(samples, "turbine_blade")

    raise ValueError(f"Unknown case: {case}")


def make_steering(mic_t: torch.Tensor, grid_t: torch.Tensor, frequency_hz: float, args) -> torch.Tensor:
    return steering_matrix(
        mic_t,
        grid_t,
        ForwardModelConfig(
            frequency_hz=float(frequency_hz),
            speed_of_sound=float(args.speed_of_sound),
            normalize_columns=True,
            include_spherical_spreading=True,
        ),
    )


def mic_keep_count(n_mics: int, dropout: float) -> int:
    if dropout <= 0.0:
        return int(n_mics)
    if dropout >= 1.0:
        raise ValueError("mic dropout fraction must be smaller than 1.0")
    drop_count = int(round(int(n_mics) * dropout))
    max_drop = max(int(n_mics) - 4, 0)
    drop_count = min(max(drop_count, 0), max_drop)
    return int(n_mics) - drop_count


def observed_mic_count(args) -> int:
    return mic_keep_count(int(args.n_mics), float(getattr(args, "mic_dropout_fraction", 0.0)))


def apply_mic_stress(
    mic_t: torch.Tensor, dropout_fraction: float, jitter_std: float, rng: np.random.Generator
) -> torch.Tensor:
    stressed = mic_t.clone()
    if jitter_std < 0.0:
        raise ValueError("array jitter std must be nonnegative")
    if jitter_std > 0.0:
        jitter_xy = torch.as_tensor(rng.normal(0.0, jitter_std, size=(stressed.shape[0], 2)), dtype=stressed.dtype)
        stressed[:, :2] = stressed[:, :2] + jitter_xy

    keep_count = mic_keep_count(stressed.shape[0], float(dropout_fraction))
    if keep_count < stressed.shape[0]:
        keep_idx = np.sort(rng.choice(stressed.shape[0], size=keep_count, replace=False))
        stressed = stressed[torch.as_tensor(keep_idx, dtype=torch.long)]
    return stressed


def make_observation(
    case: str,
    grid,
    mic_t: torch.Tensor,
    grid_t: torch.Tensor,
    args,
    rng: np.random.Generator,
    stress_override: tuple[float, float] | None = None,
) -> dict:
    source = make_source(case, grid, rng)
    freq_choices = parse_floats(args.frequencies)
    center = float(rng.choice(freq_choices))
    freq = center * float(rng.uniform(1.0 - float(args.frequency_jitter), 1.0 + float(args.frequency_jitter)))
    log_noise = float(rng.uniform(np.log10(float(args.noise_min)), np.log10(float(args.noise_max))))
    noise_power = 10.0**log_noise
    if stress_override is not None:
        dropout, jitter = float(stress_override[0]), float(stress_override[1])
    else:
        dropout = float(getattr(args, "mic_dropout_fraction", 0.0))
        jitter = float(getattr(args, "array_jitter_std_m", 0.0))
    mic_obs = apply_mic_stress(mic_t, dropout, jitter, rng)
    H = make_steering(mic_obs, grid_t, freq, args)
    P = psf_matrix(H)
    C = simulate_csm(H, source.covariance, noise_power=noise_power)
    bf = positive_sum_normalize(beamform(C, H, remove_diagonal=False).float()[None, :])[0]
    bf_dr = positive_sum_normalize(beamform(C, H, remove_diagonal=True).float()[None, :])[0]
    return {
        "case": case,
        "frequency_hz": float(freq),
        "frequency_norm": float((freq - min(freq_choices)) / max(max(freq_choices) - min(freq_choices), 1.0)),
        "noise_power": float(noise_power),
        "H": H,
        "P": P,
        "C": C,
        "mic_positions": mic_obs,
        "bf": bf,
        "bf_dr": bf_dr,
        "target_power": source.power.float(),
        "target_covariance": source.covariance.to(torch.complex64),
    }


def make_batch(
    cases: tuple[str, ...], grid, mic_t, grid_t, args, rng: np.random.Generator, batch_size: int, augment: bool = False
) -> dict:
    stress_override = None
    if augment:
        # One severity per batch keeps the microphone count constant within a
        # stacked batch while still exposing training to a range of array
        # perturbations across batches.
        stress_override = (
            float(rng.uniform(0.0, float(getattr(args, "train_mic_dropout_max", 0.0)))),
            float(rng.uniform(0.0, float(getattr(args, "train_array_jitter_max_m", 0.0)))),
        )
    rows = [
        make_observation(str(rng.choice(cases)), grid, mic_t, grid_t, args, rng, stress_override=stress_override)
        for _ in range(int(batch_size))
    ]
    return stack_rows(rows)


def stack_rows(rows: list[dict]) -> dict:
    return {
        "cases": [r["case"] for r in rows],
        "frequency_hz": torch.as_tensor([r["frequency_hz"] for r in rows], dtype=torch.float32),
        "frequency_norm": torch.as_tensor([r["frequency_norm"] for r in rows], dtype=torch.float32),
        "noise_power": torch.as_tensor([r["noise_power"] for r in rows], dtype=torch.float32),
        "Hs": torch.stack([r["H"] for r in rows], dim=0),
        "Ps": torch.stack([r["P"] for r in rows], dim=0),
        "Cs": torch.stack([r["C"] for r in rows], dim=0),
        "mics": torch.stack([r["mic_positions"] for r in rows], dim=0),
        "bf": torch.stack([r["bf"] for r in rows], dim=0),
        "bf_dr": torch.stack([r["bf_dr"] for r in rows], dim=0),
        "target_power": torch.stack([r["target_power"] for r in rows], dim=0),
        "target_covariance": torch.stack([r["target_covariance"] for r in rows], dim=0),
    }


def case_indices(cases: list[str]) -> torch.Tensor:
    lookup = {case: i for i, case in enumerate(CASES)}
    return torch.as_tensor([lookup[c] for c in cases], dtype=torch.long)


def prior_input_map_count(mode: str) -> int:
    return {"bf": 1, "bf_dr": 1, "both": 2}[str(mode)]


def prior_inputs(batch: dict, mode: str) -> torch.Tensor:
    if mode == "bf":
        return batch["bf"][:, None, :]
    if mode == "bf_dr":
        return batch["bf_dr"][:, None, :]
    if mode == "both":
        return torch.stack([batch["bf"], batch["bf_dr"]], dim=1)
    raise ValueError(f"Unknown prior input mode: {mode}")


class LearnedPriorNet(nn.Module):
    """Shared source prior using observable BF maps and frequency by default."""

    def __init__(self, grid_shape: tuple[int, int], channels: int = 32, input_maps: int = 1, case_conditioned: bool = False):
        super().__init__()
        self.grid_shape = tuple(grid_shape)
        self.input_maps = int(input_maps)
        self.case_conditioned = bool(case_conditioned)
        case_channels = len(CASES) if self.case_conditioned else 0
        self.net = nn.Sequential(
            nn.Conv2d(self.input_maps + 1 + case_channels, int(channels), 3, padding=1),
            nn.GELU(),
            nn.Conv2d(int(channels), int(channels), 3, padding=1),
            nn.GELU(),
            nn.Conv2d(int(channels), int(channels), 3, padding=1),
            nn.GELU(),
            nn.Conv2d(int(channels), 1, 3, padding=1),
        )

    def forward(self, source_maps: torch.Tensor, frequency_norm: torch.Tensor, case_idx: torch.Tensor | None = None) -> torch.Tensor:
        if source_maps.ndim == 1:
            source_maps = source_maps[None, None, :]
            frequency_norm = frequency_norm[None]
        elif source_maps.ndim == 2:
            source_maps = source_maps[:, None, :]
        if source_maps.ndim != 3:
            raise ValueError("source_maps must have shape (B, K, N), (B, N), or (N,)")
        if source_maps.shape[1] != self.input_maps:
            raise ValueError(f"expected {self.input_maps} input maps, got {source_maps.shape[1]}")
        ny, nx = self.grid_shape
        source = positive_sum_normalize(source_maps).view(source_maps.shape[0], self.input_maps, ny, nx)
        freq = frequency_norm.to(device=source_maps.device, dtype=source_maps.dtype).view(-1, 1, 1, 1).expand(-1, 1, ny, nx)
        channels = [source, freq]
        if self.case_conditioned:
            if case_idx is None:
                raise ValueError("case_idx is required when case_conditioned=True")
            one_hot = F.one_hot(case_idx.to(device=source_maps.device), num_classes=len(CASES)).to(dtype=source_maps.dtype)
            case_maps = one_hot[:, :, None, None].expand(-1, -1, ny, nx)
            channels.append(case_maps)
        logits = self.net(torch.cat(channels, dim=1)).view(source_maps.shape[0], -1)
        return F.softplus(logits, beta=6.0)


class _ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1), nn.GELU(),
            nn.Conv2d(out_ch, out_ch, 3, padding=1), nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SmallUNet(nn.Module):
    """U-Net-style black-box map regressor with the LearnedPriorNet interface.

    Two interpolation-based scales (exact-size upsampling handles the odd
    15x19 grid), skip connections, identical conditioning channels. Trained
    with the supervised map loss only: a stronger physics-free baseline arm.
    """

    def __init__(self, grid_shape: tuple[int, int], channels: int = 24, input_maps: int = 2, case_conditioned: bool = False):
        super().__init__()
        self.grid_shape = tuple(grid_shape)
        self.input_maps = int(input_maps)
        self.case_conditioned = bool(case_conditioned)
        in_ch = self.input_maps + 1 + (len(CASES) if self.case_conditioned else 0)
        c = int(channels)
        self.enc1 = _ConvBlock(in_ch, c)
        self.enc2 = _ConvBlock(c, 2 * c)
        self.bottleneck = _ConvBlock(2 * c, 2 * c)
        self.dec2 = _ConvBlock(4 * c, c)
        self.dec1 = _ConvBlock(2 * c, c)
        self.head = nn.Conv2d(c, 1, 3, padding=1)

    def forward(self, source_maps: torch.Tensor, frequency_norm: torch.Tensor, case_idx: torch.Tensor | None = None) -> torch.Tensor:
        if source_maps.ndim == 2:
            source_maps = source_maps[:, None, :]
        ny, nx = self.grid_shape
        source = positive_sum_normalize(source_maps).view(source_maps.shape[0], self.input_maps, ny, nx)
        freq = frequency_norm.to(device=source_maps.device, dtype=source_maps.dtype).view(-1, 1, 1, 1).expand(-1, 1, ny, nx)
        channels = [source, freq]
        if self.case_conditioned:
            if case_idx is None:
                raise ValueError("case_idx is required when case_conditioned=True")
            one_hot = F.one_hot(case_idx.to(device=source_maps.device), num_classes=len(CASES)).to(dtype=source_maps.dtype)
            channels.append(one_hot[:, :, None, None].expand(-1, -1, ny, nx))
        x = torch.cat(channels, dim=1)
        e1 = self.enc1(x)
        e2 = self.enc2(F.interpolate(e1, scale_factor=0.5, mode="bilinear", align_corners=False, recompute_scale_factor=False))
        b = self.bottleneck(F.interpolate(e2, scale_factor=0.5, mode="bilinear", align_corners=False, recompute_scale_factor=False))
        d2 = self.dec2(torch.cat([F.interpolate(b, size=e2.shape[-2:], mode="bilinear", align_corners=False), e2], dim=1))
        d1 = self.dec1(torch.cat([F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False), e1], dim=1))
        logits = self.head(d1).view(source_maps.shape[0], -1)
        return F.softplus(logits, beta=6.0)


class TinyViT(nn.Module):
    """Transformer-style black-box map regressor with the LearnedPriorNet interface.

    Each grid pixel is a token (input maps + conditioning as features) with a
    learned positional embedding, followed by standard encoder layers and a
    per-token regression head. Trained with the supervised map loss only.
    """

    def __init__(self, grid_shape: tuple[int, int], dim: int = 96, depth: int = 4, heads: int = 4,
                 input_maps: int = 2, case_conditioned: bool = False):
        super().__init__()
        self.grid_shape = tuple(grid_shape)
        self.input_maps = int(input_maps)
        self.case_conditioned = bool(case_conditioned)
        n_tokens = self.grid_shape[0] * self.grid_shape[1]
        feat = self.input_maps + 1 + (len(CASES) if self.case_conditioned else 0)
        self.embed = nn.Linear(feat, int(dim))
        self.pos = nn.Parameter(torch.randn(1, n_tokens, int(dim)) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=int(dim), nhead=int(heads), dim_feedforward=4 * int(dim),
            dropout=0.0, activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=int(depth))
        self.head = nn.Linear(int(dim), 1)

    def forward(self, source_maps: torch.Tensor, frequency_norm: torch.Tensor, case_idx: torch.Tensor | None = None) -> torch.Tensor:
        if source_maps.ndim == 2:
            source_maps = source_maps[:, None, :]
        batch = source_maps.shape[0]
        n_tokens = source_maps.shape[-1]
        source = positive_sum_normalize(source_maps).transpose(1, 2)  # (B, N, input_maps)
        freq = frequency_norm.to(device=source_maps.device, dtype=source_maps.dtype).view(-1, 1, 1).expand(-1, n_tokens, 1)
        feats = [source, freq]
        if self.case_conditioned:
            if case_idx is None:
                raise ValueError("case_idx is required when case_conditioned=True")
            one_hot = F.one_hot(case_idx.to(device=source_maps.device), num_classes=len(CASES)).to(dtype=source_maps.dtype)
            feats.append(one_hot[:, None, :].expand(-1, n_tokens, -1))
        tokens = self.embed(torch.cat(feats, dim=-1)) + self.pos
        logits = self.head(self.encoder(tokens)).view(batch, -1)
        return F.softplus(logits, beta=6.0)


class ConditionedProx(nn.Module):
    """Learned proximal block conditioned on observable maps/frequency (plus optional diagnostic labels)."""

    def __init__(self, condition_channels: int, channels: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1 + int(condition_channels), int(channels), 3, padding=1),
            nn.GELU(),
            nn.Conv2d(int(channels), int(channels), 3, padding=1),
            nn.GELU(),
            nn.Conv2d(int(channels), 1, 3, padding=1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x_img: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        # ReLU keeps exact zeros so the learned prox cannot introduce a uniform
        # noise floor on peak-normalized maps (softplus lifts zeros to ~ln2/beta,
        # which destroys the -20 dB false-positive metric).
        return torch.relu(x_img + self.net(torch.cat([x_img, condition], dim=1)))


class ConditionedUnrolledNet(nn.Module):
    """Unrolled acoustic inverse solver with the PSF inside every layer.

    x_{k+1} = Prox_{theta_k}( x_k - eta_k P^T (P x_k - y) ), k = 0..K-1,
    with learned step sizes and conditioned proximal modules. This is the
    physics-in-the-loop map branch: array geometry enters each iteration
    through the per-sample PSF, so operator changes (mic dropout, jitter)
    propagate into the update instead of being an input-distribution shift.
    """

    def __init__(self, grid_shape: tuple[int, int], n_layers: int = 10, channels: int = 32, case_conditioned: bool = False):
        super().__init__()
        self.grid_shape = tuple(grid_shape)
        self.n_layers = int(n_layers)
        self.case_conditioned = bool(case_conditioned)
        condition_channels = 2 + (len(CASES) if self.case_conditioned else 0)
        self.log_steps = nn.Parameter(torch.full((self.n_layers,), -3.0))
        self.prox = nn.ModuleList(
            [ConditionedProx(condition_channels, channels=int(channels)) for _ in range(self.n_layers)]
        )

    def forward(
        self,
        y: torch.Tensor,
        psf: torch.Tensor,
        frequency_norm: torch.Tensor,
        case_idx: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if y.ndim == 1:
            y = y[None, :]
            psf = psf[None, :, :]
            frequency_norm = frequency_norm[None]
        ny, nx = self.grid_shape
        # Peak-normalize the data term so pixel magnitudes are O(1) inside the
        # unrolled iterations; the output is renormalized downstream anyway.
        scale = torch.relu(y).amax(dim=-1, keepdim=True).clamp_min(1e-12)
        y_s = torch.relu(y) / scale
        freq = frequency_norm.to(device=y.device, dtype=y.dtype).view(-1, 1, 1, 1).expand(-1, 1, ny, nx)
        condition = [y_s.view(-1, 1, ny, nx), freq]
        if self.case_conditioned:
            if case_idx is None:
                raise ValueError("case_idx is required when case_conditioned=True")
            one_hot = F.one_hot(case_idx.to(device=y.device), num_classes=len(CASES)).to(dtype=y.dtype)
            condition.append(one_hot[:, :, None, None].expand(-1, -1, ny, nx))
        condition_t = torch.cat(condition, dim=1)

        x = y_s
        for k in range(self.n_layers):
            residual = torch.bmm(psf, x.unsqueeze(-1)).squeeze(-1) - y_s
            grad = torch.bmm(psf.transpose(1, 2), residual.unsqueeze(-1)).squeeze(-1)
            step = F.softplus(self.log_steps[k]).clamp_max(1.0)
            x_img = (x - step * grad).view(-1, 1, ny, nx)
            x = self.prox[k](x_img, condition_t).view(y.shape[0], -1)
        return x


def source_map_loss(pred: torch.Tensor, target: torch.Tensor, support_weight: float = 0.0) -> torch.Tensor:
    pred_n = positive_sum_normalize(pred)
    target_n = positive_sum_normalize(target)
    l1 = torch.mean(torch.sum(torch.abs(pred_n - target_n), dim=-1))
    ce = -torch.mean(torch.sum(target_n * torch.log(pred_n + 1e-8), dim=-1))
    loss = 0.60 * l1 + ce
    if float(support_weight) > 0.0:
        threshold = torch.max(target_n, dim=-1, keepdim=True).values * 0.01
        outside = (target_n < threshold).to(pred_n.dtype)
        loss = loss + float(support_weight) * torch.mean(torch.sum(pred_n * outside, dim=-1))
    return loss


def sharpen_source_maps(source_maps: torch.Tensor, power: float) -> torch.Tensor:
    maps = positive_sum_normalize(source_maps)
    return positive_sum_normalize(maps.clamp_min(0.0).pow(float(power)))


def assist_source_maps(prior_maps: torch.Tensor, assistant_maps: torch.Tensor, alpha: float) -> torch.Tensor:
    alpha = float(alpha)
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("stress_shape_blend_alpha must be in [0, 1]")
    prior_n = positive_sum_normalize(prior_maps)
    assistant_n = positive_sum_normalize(assistant_maps)
    return positive_sum_normalize(alpha * prior_n + (1.0 - alpha) * assistant_n)


def covariance_from_low_rank(L: torch.Tensor) -> torch.Tensor:
    return L.to(torch.complex64) @ L.to(torch.complex64).conj().transpose(-2, -1)


def covariance_from_diag_plus_low_rank(power: torch.Tensor, L: torch.Tensor) -> torch.Tensor:
    return diagonal_source_covariance(positive_sum_normalize(power[None, :])[0]) + covariance_from_low_rank(L)


def csm_from_covariance(H: torch.Tensor, S: torch.Tensor) -> torch.Tensor:
    return H @ S.to(H.dtype) @ H.conj().transpose(-2, -1)


def csm_from_power(H: torch.Tensor, power: torch.Tensor) -> torch.Tensor:
    return csm_from_covariance(H, diagonal_source_covariance(positive_sum_normalize(power[None, :])[0]))


def best_scaled_rel_error(C: torch.Tensor, C_hat: torch.Tensor) -> torch.Tensor:
    denom_hat = torch.sum(torch.abs(C_hat) ** 2).real.clamp_min(1e-20)
    alpha = (torch.sum(C_hat.conj() * C).real / denom_hat).clamp_min(0.0)
    denom = torch.linalg.norm(C).real.clamp_min(1e-20)
    return torch.linalg.norm(C - alpha.to(C_hat.dtype) * C_hat).real / denom


def batch_diag_csm_loss(batch: dict, powers: torch.Tensor) -> torch.Tensor:
    losses = []
    for H, C, power in zip(batch["Hs"], batch["Cs"], powers):
        losses.append(best_scaled_rel_error(C, csm_from_power(H, power)))
    return torch.stack(losses).mean()


def batch_low_rank_csm_loss(batch: dict, powers: torch.Tensor, Ls: torch.Tensor) -> torch.Tensor:
    losses = []
    for H, C, power, L in zip(batch["Hs"], batch["Cs"], powers, Ls):
        losses.append(best_scaled_rel_error(C, csm_from_covariance(H, covariance_from_diag_plus_low_rank(power, L))))
    return torch.stack(losses).mean()


def batch_covariance_loss(batch: dict, powers: torch.Tensor, Ls: torch.Tensor) -> torch.Tensor:
    losses = []
    for S_true, power, L in zip(batch["target_covariance"], powers, Ls):
        S_pred = covariance_from_diag_plus_low_rank(power, L)
        denom = torch.sum(torch.abs(S_pred) ** 2).real.clamp_min(1e-20)
        alpha = (torch.sum(S_pred.conj() * S_true).real / denom).clamp_min(0.0)
        losses.append(torch.linalg.norm(S_true - alpha.to(S_pred.dtype) * S_pred).real / torch.linalg.norm(S_true).real.clamp_min(1e-20))
    return torch.stack(losses).mean()


def refine_with_csm_prior(
    C: torch.Tensor,
    H: torch.Tensor,
    prior_power: torch.Tensor,
    L0: torch.Tensor,
    args,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Refine a learned source prior with CSM consistency on one sample."""
    prior_n = positive_sum_normalize(prior_power[None, :])[0].detach()
    logits = torch.nn.Parameter(torch.log(prior_n.clamp_min(1e-8)))
    l_params = torch.nn.Parameter(torch.stack([L0.real.detach().clone(), L0.imag.detach().clone()], dim=-1))
    opt = optim.Adam([logits, l_params], lr=float(args.refine_lr))
    for _ in range(int(args.refine_steps)):
        opt.zero_grad(set_to_none=True)
        power = torch.softmax(logits, dim=-1)
        L = torch.complex(l_params[..., 0], l_params[..., 1]).to(H.dtype)
        S = covariance_from_diag_plus_low_rank(power, L)
        C_hat = csm_from_covariance(H, S)
        loss_csm = best_scaled_rel_error(C, C_hat)
        loss_anchor = source_map_loss(power[None, :], prior_n[None, :])
        low_rank_power = torch.sum(torch.abs(L) ** 2, dim=-1).real
        loss_support = source_map_loss((power + low_rank_power)[None, :], prior_n[None, :])
        loss = loss_csm + float(args.refine_anchor_weight) * loss_anchor + float(args.refine_support_weight) * loss_support
        loss.backward()
        opt.step()
    with torch.no_grad():
        power = torch.softmax(logits, dim=-1)
        L = torch.complex(l_params[..., 0], l_params[..., 1]).to(H.dtype)
        refined_map = positive_sum_normalize((power + torch.sum(torch.abs(L) ** 2, dim=-1).real)[None, :])[0]
        C_hat = csm_from_covariance(H, covariance_from_diag_plus_low_rank(power, L))
    return refined_map.detach(), C_hat.detach()


def train_models(args, grid, mic_t, grid_t) -> tuple[LearnedPriorNet, LowRankCoherentHead, dict]:
    rng = np.random.default_rng(int(args.seed))
    torch.manual_seed(int(args.seed))
    prior = LearnedPriorNet(
        grid.shape,
        channels=int(args.channels),
        input_maps=prior_input_map_count(args.prior_input),
        case_conditioned=bool(args.case_conditioned),
    )
    head = LowRankCoherentHead(grid.shape, rank=int(args.rank), channels=int(args.head_channels))
    opt = optim.AdamW(list(prior.parameters()) + list(head.parameters()), lr=float(args.lr), weight_decay=1e-5)
    augment = train_augment_enabled(args)
    history = []
    for _ in range(int(args.steps)):
        batch = make_batch(CASES, grid, mic_t, grid_t, args, rng, int(args.batch_size), augment=augment)
        pred = prior(prior_inputs(batch, args.prior_input), batch["frequency_norm"], model_case_indices(args, batch["cases"]))
        pred_n = positive_sum_normalize(pred)
        Ls = head(pred_n)
        low_rank_power = pred_n + torch.sum(torch.abs(Ls) ** 2, dim=-1).real
        loss_map = source_map_loss(pred_n, batch["target_power"], support_weight=float(args.support_loss_weight))
        loss_lr_map = source_map_loss(low_rank_power, batch["target_power"], support_weight=float(args.support_loss_weight))
        loss_diag_csm = batch_diag_csm_loss(batch, pred_n)
        loss_lr_csm = batch_low_rank_csm_loss(batch, pred_n, Ls)
        loss_cov = batch_covariance_loss(batch, pred_n, Ls)
        loss = (
            loss_map
            + float(args.lowrank_map_weight) * loss_lr_map
            + float(args.diag_csm_weight) * loss_diag_csm
            + float(args.csm_weight) * loss_lr_csm
            + float(args.covariance_weight) * loss_cov
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(prior.parameters()) + list(head.parameters()), 1.0)
        opt.step()
        history.append(
            {
                "loss": float(loss.detach()),
                "map": float(loss_map.detach()),
                "lowrank_map": float(loss_lr_map.detach()),
                "diag_csm": float(loss_diag_csm.detach()),
                "lowrank_csm": float(loss_lr_csm.detach()),
                "covariance": float(loss_cov.detach()),
            }
        )
    return prior, head, {"first": history[0] if history else None, "last": history[-1] if history else None}


def train_unrolled_models(args, grid, mic_t, grid_t) -> tuple[ConditionedUnrolledNet, LowRankCoherentHead, dict]:
    """Train the physics-in-the-loop unrolled map branch plus its covariance head.

    Uses the identical loss recipe and training-data stream as the CNN prior
    (fork_rng-isolated so the other branches reproduce bit-identically); the
    only change is the architecture: the PSF sits inside every unrolled layer.
    """
    steps = int(args.unrolled_steps) if args.unrolled_steps is not None else int(args.steps)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(args.seed) + 555_001)
        rng = np.random.default_rng(int(args.seed))
        model = ConditionedUnrolledNet(
            grid.shape,
            n_layers=int(args.unrolled_layers),
            channels=int(args.unrolled_prox_channels),
            case_conditioned=bool(args.case_conditioned),
        )
        head = LowRankCoherentHead(grid.shape, rank=int(args.rank), channels=int(args.head_channels))
        opt = optim.AdamW(list(model.parameters()) + list(head.parameters()), lr=float(args.lr), weight_decay=1e-5)
        augment = train_augment_enabled(args)
        history = []
        for _ in range(steps):
            batch = make_batch(CASES, grid, mic_t, grid_t, args, rng, int(args.batch_size), augment=augment)
            pred = model(batch["bf"], batch["Ps"], batch["frequency_norm"], model_case_indices(args, batch["cases"]))
            pred_n = positive_sum_normalize(pred)
            Ls = head(pred_n)
            low_rank_power = pred_n + torch.sum(torch.abs(Ls) ** 2, dim=-1).real
            loss_map = source_map_loss(pred_n, batch["target_power"], support_weight=float(args.support_loss_weight))
            loss_lr_map = source_map_loss(low_rank_power, batch["target_power"], support_weight=float(args.support_loss_weight))
            loss_diag_csm = batch_diag_csm_loss(batch, pred_n)
            loss_lr_csm = batch_low_rank_csm_loss(batch, pred_n, Ls)
            loss_cov = batch_covariance_loss(batch, pred_n, Ls)
            loss = (
                loss_map
                + float(args.lowrank_map_weight) * loss_lr_map
                + float(args.diag_csm_weight) * loss_diag_csm
                + float(args.csm_weight) * loss_lr_csm
                + float(args.covariance_weight) * loss_cov
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(head.parameters()), 1.0)
            opt.step()
            history.append({"loss": float(loss.detach()), "map": float(loss_map.detach())})
    model.eval()
    head.eval()
    return model, head, {"first": history[0] if history else None, "last": history[-1] if history else None, "steps": steps}


def train_map_only_model(args, grid, mic_t, grid_t, model_factory, rng_offset: int) -> tuple[nn.Module, dict]:
    """Train a physics-free map regressor for the learned-baseline ablation arms.

    Matched to the learned prior in conditioning, optimizer, step count, and
    training-data stream; the only removed ingredients are the
    physics-consistency losses (diagonal CSM, low-rank CSM, covariance) and the
    coherent covariance head. Runs inside fork_rng with an arm-specific seed
    offset so the global torch RNG stream consumed by the main benchmark stays
    byte-identical and each arm's initialization is independent.
    """
    steps = int(args.blackbox_steps) if args.blackbox_steps is not None else int(args.steps)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(args.seed) + int(rng_offset))
        rng = np.random.default_rng(int(args.seed))
        model = model_factory()
        opt = optim.AdamW(model.parameters(), lr=float(args.lr), weight_decay=1e-5)
        augment = train_augment_enabled(args)
        history = []
        for _ in range(steps):
            batch = make_batch(CASES, grid, mic_t, grid_t, args, rng, int(args.batch_size), augment=augment)
            pred = model(prior_inputs(batch, args.prior_input), batch["frequency_norm"], model_case_indices(args, batch["cases"]))
            loss = source_map_loss(
                positive_sum_normalize(pred), batch["target_power"], support_weight=float(args.support_loss_weight)
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            history.append({"loss": float(loss.detach())})
    model.eval()
    n_params = sum(p.numel() for p in model.parameters())
    return model, {
        "first": history[0] if history else None,
        "last": history[-1] if history else None,
        "steps": steps,
        "n_params": int(n_params),
    }


def blackbox_factories(args, grid, gate_by_flags: bool = True) -> dict[str, tuple[object, int]]:
    """Black-box arms as {method name: (factory, rng offset)}."""
    input_maps = prior_input_map_count(args.prior_input)
    case_conditioned = bool(args.case_conditioned)
    factories: dict[str, tuple[object, int]] = {}
    if not gate_by_flags or bool(args.train_blackbox):
        factories["BlackBox-CNN"] = (
            lambda: LearnedPriorNet(grid.shape, channels=int(args.channels), input_maps=input_maps, case_conditioned=case_conditioned),
            777_001,
        )
    if not gate_by_flags or bool(args.train_blackbox_unet):
        factories["BlackBox-UNet"] = (
            lambda: SmallUNet(grid.shape, channels=int(args.unet_channels), input_maps=input_maps, case_conditioned=case_conditioned),
            777_002,
        )
    if not gate_by_flags or bool(args.train_blackbox_vit):
        factories["BlackBox-ViT"] = (
            lambda: TinyViT(grid.shape, dim=int(args.vit_dim), depth=int(args.vit_depth), heads=int(args.vit_heads),
                            input_maps=input_maps, case_conditioned=case_conditioned),
            777_003,
        )
    return factories


def apply_checkpoint_config(args, checkpoint: dict) -> None:
    saved_args = checkpoint.get("args", {})
    if not isinstance(saved_args, dict):
        return
    for field in CHECKPOINT_CONFIG_FIELDS:
        if field in saved_args:
            setattr(args, field, saved_args[field])


def preserve_eval_overrides(args) -> dict:
    """Keep evaluation controls explicit to the current run, not the checkpoint."""
    return {field: getattr(args, field) for field in CHECKPOINT_EVAL_OVERRIDE_FIELDS if hasattr(args, field)}


def restore_eval_overrides(args, overrides: dict) -> None:
    for field, value in overrides.items():
        setattr(args, field, value)


def load_models_from_checkpoint(
    args,
    grid,
    checkpoint: dict,
    *,
    allow_oracle_family_diagnostic: bool = False,
) -> tuple[LearnedPriorNet, LowRankCoherentHead]:
    contract = validate_checkpoint_conditioning(
        checkpoint, allow_oracle_family_diagnostic=allow_oracle_family_diagnostic
    )
    if bool(getattr(args, "case_conditioned", False)) != bool(contract["case_conditioned"]):
        raise ValueError("Runtime case_conditioned setting disagrees with checkpoint conditioning contract")
    prior = LearnedPriorNet(
        grid.shape,
        channels=int(args.channels),
        input_maps=prior_input_map_count(args.prior_input),
        case_conditioned=bool(args.case_conditioned),
    )
    head = LowRankCoherentHead(grid.shape, rank=int(args.rank), channels=int(args.head_channels))
    prior.load_state_dict(checkpoint["prior_state"])
    head.load_state_dict(checkpoint["head_state"])
    prior.eval()
    head.eval()
    return prior, head


def load_experiment_checkpoint(path: Path) -> dict:
    # These checkpoints are local artifacts generated by this experiment script.
    # PyTorch 2.6 defaults to weights_only=True, which rejects older checkpoints
    # whose saved argparse namespace included pathlib.Path objects.
    return torch.load(path, map_location="cpu", weights_only=False)


def serializable_args(args) -> dict:
    values = vars(args).copy()
    for key, value in list(values.items()):
        if isinstance(value, Path):
            values[key] = str(value)
    return values


def shape_l1(pred: torch.Tensor, target: torch.Tensor) -> float:
    pred_n = positive_sum_normalize(pred)
    target_n = positive_sum_normalize(target)
    return float(torch.mean(torch.sum(torch.abs(pred_n - target_n), dim=-1)))


def map_metrics(case: str, method: str, maps: torch.Tensor, targets: torch.Tensor, csm_errors: list[float], grid) -> dict:
    maps_n = positive_sum_normalize(maps)
    targets_n = positive_sum_normalize(targets)
    grid_xy = torch.as_tensor(grid.points[:, :2], dtype=torch.float32, device=maps.device)
    return {
        "case": case,
        "method": method,
        "shape_l1": shape_l1(maps_n, targets_n),
        "peak_err_m": float(peak_location_error(maps_n, targets_n, grid_xy)),
        "peak_support_err_m": float(peak_to_support_error(maps_n, targets_n, grid_xy, threshold_db=-12.0)),
        "fp_m20": float(dynamic_range_false_positive_rate(maps_n, targets_n, threshold_db=-20.0)),
        "csm_rel_error": float(np.mean(csm_errors)),
    }


def evaluate_case(
    case: str,
    grid,
    mic_t,
    grid_t,
    prior,
    head,
    args,
    seed_offset: int,
    blackboxes: dict[str, nn.Module] | None = None,
    unrolled: ConditionedUnrolledNet | None = None,
    unrolled_head: LowRankCoherentHead | None = None,
) -> tuple[list[dict], dict[str, torch.Tensor]]:
    rng = np.random.default_rng(int(args.seed) + int(seed_offset) + int(args.eval_seed_shift))
    rows = [make_observation(case, grid, mic_t, grid_t, args, rng) for _ in range(int(args.eval_per_case))]
    batch = stack_rows(rows)
    damas_maps = torch.stack(
        [
            damas_projected_gradient(y, P, n_iter=int(args.damas_iter), use_fista=True)
            for y, P in zip(batch["bf"], batch["Ps"])
        ],
        dim=0,
    )
    clean_sc_maps = torch.stack(
        [
            clean_sc(C, H, n_iter=int(args.clean_sc_iter), loop_gain=float(args.clean_sc_loop_gain))
            for C, H in zip(batch["Cs"], batch["Hs"])
        ],
        dim=0,
    )
    sparse_cf_maps = torch.stack(
        [
            sparse_covariance_fit(
                C,
                H,
                n_iter=int(args.sparse_cf_iter),
                sparsity=float(args.sparse_cf_sparsity),
                off_diagonal=bool(args.sparse_cf_offdiag),
            )
            for C, H in zip(batch["Cs"], batch["Hs"])
        ],
        dim=0,
    )
    sbl_cf_maps = torch.stack(
        [
            sparse_bayesian_covariance_fit(
                C,
                H,
                n_iter=int(args.sbl_cf_iter),
                outer_iter=int(args.sbl_cf_outer_iter),
                sparsity=float(args.sbl_cf_sparsity),
                reweight_eps=float(args.sbl_cf_reweight_eps),
                off_diagonal=bool(args.sbl_cf_offdiag),
            )
            for C, H in zip(batch["Cs"], batch["Hs"])
        ],
        dim=0,
    )
    low_rank_cf_maps, low_rank_cf_csm_errors = [], []
    for sample_i, (C, H) in enumerate(zip(batch["Cs"], batch["Hs"])):
        fit = fit_low_rank_csm(
            C,
            H,
            rank=int(args.low_rank_cf_rank),
            steps=int(args.low_rank_cf_steps),
            lr=float(args.low_rank_cf_lr),
            seed=int(args.seed) + int(args.eval_seed_shift) + int(seed_offset) + 80_000 + int(sample_i),
            sparsity_weight=float(args.low_rank_cf_sparsity),
            tv_weight=float(args.low_rank_cf_tv),
            grid_shape=grid.shape,
        )
        low_rank_cf_maps.append(fit.source_power)
        low_rank_cf_csm_errors.append(float(fit.final_error))
    low_rank_cf_maps_t = torch.stack(low_rank_cf_maps, dim=0)
    gridless_cf_maps, gridless_cf_csm_errors = [], []
    grid_points_t = torch.as_tensor(grid.points, dtype=torch.float32)
    for sample_i, (C, mic_positions, init_map) in enumerate(zip(batch["Cs"], batch["mics"], sparse_cf_maps)):
        result = gridless_covariance_fit(
            C,
            mic_positions,
            grid_points_t,
            ForwardModelConfig(
                frequency_hz=float(batch["frequency_hz"][sample_i]),
                speed_of_sound=float(args.speed_of_sound),
                normalize_columns=True,
                include_spherical_spreading=True,
            ),
            initial_map=init_map,
            n_sources=int(args.gridless_cf_sources),
            steps=int(args.gridless_cf_steps),
            lr=float(args.gridless_cf_lr),
            splat_sigma_m=None if float(args.gridless_cf_splat_sigma) <= 0.0 else float(args.gridless_cf_splat_sigma),
            off_diagonal=bool(args.gridless_cf_offdiag),
            sparsity_weight=float(args.gridless_cf_sparsity),
        )
        gridless_cf_maps.append(result.source_map)
        gridless_cf_csm_errors.append(float(result.final_error))
    gridless_cf_maps_t = torch.stack(gridless_cf_maps, dim=0)
    with torch.no_grad():
        conditioning = model_case_indices(args, batch["cases"])
        prior_maps = prior(prior_inputs(batch, args.prior_input), batch["frequency_norm"], conditioning)
        sparse_assist_maps = assist_source_maps(prior_maps, sparse_cf_maps, float(args.stress_shape_blend_alpha))
        sharpened_maps = sharpen_source_maps(prior_maps, float(args.prior_sharpen_power))
        Ls = head(positive_sum_normalize(prior_maps))
        low_rank_maps = positive_sum_normalize(prior_maps) + torch.sum(torch.abs(Ls) ** 2, dim=-1).real
        sweep_maps = {
            sharpen_method_name(power): sharpen_source_maps(prior_maps, float(power))
            for power in sharpen_sweep_powers(args)
        }
        blackbox_maps: dict[str, torch.Tensor] = {}
        if blackboxes:
            for name, model in blackboxes.items():
                maps = model(prior_inputs(batch, args.prior_input), batch["frequency_norm"], conditioning)
                blackbox_maps[name] = maps
                for power in sharpen_sweep_powers(args):
                    sweep_maps[f"{name}+Sharpen{float(power):.2f}"] = sharpen_source_maps(maps, float(power))
        unrolled_maps = None
        unrolled_Ls = None
        if unrolled is not None and unrolled_head is not None:
            unrolled_maps = unrolled(batch["bf"], batch["Ps"], batch["frequency_norm"], conditioning)
            unrolled_Ls = unrolled_head(positive_sum_normalize(unrolled_maps))
            unrolled_low_rank_maps = positive_sum_normalize(unrolled_maps) + torch.sum(
                torch.abs(unrolled_Ls) ** 2, dim=-1
            ).real
            for power in sharpen_sweep_powers(args):
                sweep_maps[f"Learned-Unrolled+Sharpen{float(power):.2f}"] = sharpen_source_maps(
                    unrolled_maps, float(power)
                )

    refined_maps, refined_csm_errors = [], []
    for i, (H, C) in enumerate(zip(batch["Hs"], batch["Cs"])):
        refined_map, C_refined = refine_with_csm_prior(C, H, prior_maps[i], Ls[i], args)
        refined_maps.append(refined_map)
        refined_csm_errors.append(float(best_scaled_rel_error(C, C_refined).detach()))
    refined_maps_t = torch.stack(refined_maps, dim=0)

    unrolled_refined_maps_t = None
    unrolled_refined_csm_errors: list[float] = []
    if unrolled_maps is not None and unrolled_Ls is not None:
        unrolled_refined_maps = []
        for i, (H, C) in enumerate(zip(batch["Hs"], batch["Cs"])):
            refined_map, C_refined = refine_with_csm_prior(C, H, unrolled_maps[i], unrolled_Ls[i], args)
            unrolled_refined_maps.append(refined_map)
            unrolled_refined_csm_errors.append(float(best_scaled_rel_error(C, C_refined).detach()))
        unrolled_refined_maps_t = torch.stack(unrolled_refined_maps, dim=0)

    method_maps = {
        "BF": batch["bf"],
        "BF-DR": batch["bf_dr"],
        "DAMAS-PGD": damas_maps,
        "CLEAN-SC": clean_sc_maps,
        "Sparse-CF": sparse_cf_maps,
        "SBL-CF": sbl_cf_maps,
        "LowRank-CF": low_rank_cf_maps_t,
        "Gridless-CF": gridless_cf_maps_t,
        "Learned-Prior-Net": prior_maps,
        "Learned-Prior+SparseAssist": sparse_assist_maps,
        "Learned-Prior+SparseSharpen": sharpened_maps,
        "Learned-Prior+LowRankCSM": low_rank_maps,
        "Learned-Prior+CSMRefine": refined_maps_t,
    }
    for name, maps in blackbox_maps.items():
        method_maps[name] = maps
    if unrolled_maps is not None:
        method_maps["Learned-Unrolled-Net"] = unrolled_maps
        method_maps["Learned-Unrolled+LowRankCSM"] = unrolled_low_rank_maps
        method_maps["Learned-Unrolled+CSMRefine"] = unrolled_refined_maps_t
    method_maps.update(sweep_maps)
    csm_errors: dict[str, list[float]] = {m: [] for m in method_maps}
    for i, (H, C) in enumerate(zip(batch["Hs"], batch["Cs"])):
        csm_errors["BF"].append(float(best_scaled_rel_error(C, csm_from_power(H, batch["bf"][i])).detach()))
        csm_errors["BF-DR"].append(float(best_scaled_rel_error(C, csm_from_power(H, batch["bf_dr"][i])).detach()))
        csm_errors["DAMAS-PGD"].append(float(best_scaled_rel_error(C, csm_from_power(H, damas_maps[i])).detach()))
        csm_errors["CLEAN-SC"].append(float(best_scaled_rel_error(C, csm_from_power(H, clean_sc_maps[i])).detach()))
        csm_errors["Sparse-CF"].append(float(best_scaled_rel_error(C, csm_from_power(H, sparse_cf_maps[i])).detach()))
        csm_errors["SBL-CF"].append(float(best_scaled_rel_error(C, csm_from_power(H, sbl_cf_maps[i])).detach()))
        csm_errors["LowRank-CF"].append(low_rank_cf_csm_errors[i])
        csm_errors["Gridless-CF"].append(gridless_cf_csm_errors[i])
        csm_errors["Learned-Prior-Net"].append(float(best_scaled_rel_error(C, csm_from_power(H, prior_maps[i])).detach()))
        csm_errors["Learned-Prior+SparseAssist"].append(
            float(best_scaled_rel_error(C, csm_from_power(H, sparse_assist_maps[i])).detach())
        )
        csm_errors["Learned-Prior+SparseSharpen"].append(
            float(best_scaled_rel_error(C, csm_from_power(H, sharpened_maps[i])).detach())
        )
        csm_errors["Learned-Prior+LowRankCSM"].append(
            float(
                best_scaled_rel_error(
                    C,
                    csm_from_covariance(H, covariance_from_diag_plus_low_rank(prior_maps[i], Ls[i])),
                ).detach()
            )
        )
        csm_errors["Learned-Prior+CSMRefine"].append(refined_csm_errors[i])
        for name, maps in blackbox_maps.items():
            csm_errors[name].append(float(best_scaled_rel_error(C, csm_from_power(H, maps[i])).detach()))
        if unrolled_maps is not None:
            csm_errors["Learned-Unrolled-Net"].append(
                float(best_scaled_rel_error(C, csm_from_power(H, unrolled_maps[i])).detach())
            )
            csm_errors["Learned-Unrolled+LowRankCSM"].append(
                float(
                    best_scaled_rel_error(
                        C,
                        csm_from_covariance(H, covariance_from_diag_plus_low_rank(unrolled_maps[i], unrolled_Ls[i])),
                    ).detach()
                )
            )
            csm_errors["Learned-Unrolled+CSMRefine"].append(unrolled_refined_csm_errors[i])
        for method, maps in sweep_maps.items():
            csm_errors[method].append(float(best_scaled_rel_error(C, csm_from_power(H, maps[i])).detach()))

    metric_rows = [map_metrics(case, method, maps, batch["target_power"], csm_errors[method], grid) for method, maps in method_maps.items()]
    examples = {name: maps[0].detach().cpu() for name, maps in method_maps.items()}
    examples["Truth"] = batch["target_power"][0].detach().cpu()
    return metric_rows, examples


def aggregate_metrics(rows: list[dict], target_improvement: float) -> dict:
    present = {row["method"] for row in rows}
    aggregate = {}
    for metric in PRIMARY_GATE_METRICS + DIAGNOSTIC_METRICS:
        traditional = {
            method: float(np.mean([row[metric] for row in rows if row["method"] == method]))
            for method in TRADITIONAL_METHODS
            if method in present
        }
        ml = {
            method: float(np.mean([row[metric] for row in rows if row["method"] == method]))
            for method in ML_METHODS
            if method in present
        }
        best_trad_method, best_trad = min(traditional.items(), key=lambda kv: kv[1])
        best_ml_method, best_ml = min(ml.items(), key=lambda kv: kv[1])
        improvement = (best_trad - best_ml) / max(best_trad, 1e-12)
        aggregate[metric] = {
            "best_traditional_method": best_trad_method,
            "best_traditional_mean": best_trad,
            "best_ml_method": best_ml_method,
            "best_ml_mean": best_ml,
            "ml_vs_best_traditional_improvement": float(improvement),
            "passes_target": bool(improvement >= target_improvement),
        }
    return aggregate


def write_metrics_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["case", "method", "shape_l1", "peak_err_m", "peak_support_err_m", "fp_m20", "csm_rel_error"],
        )
        writer.writeheader()
        writer.writerows(rows)


def write_metrics_tex(path: Path, rows: list[dict]) -> None:
    lines = [
        r"\begin{tabular}{llrrrrr}",
        r"\toprule",
        r"Case & Method & shape L1 $\downarrow$ & peak err. [m] $\downarrow$ & peak-support err. [m] $\downarrow$ & FP-pix.@-20dB $\downarrow$ & CSM err. $\downarrow$ \\",
        r"\midrule",
    ]
    for row in rows:
        case_name = row["case"].replace("_", r"\_")
        lines.append(
            f"{case_name} & {row['method']} & {row['shape_l1']:.3f} & {row['peak_err_m']:.3f} & {row['peak_support_err_m']:.3f} & "
            f"{row['fp_m20']:.3f} & {row['csm_rel_error']:.3f} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_aggregate_tex(path: Path, aggregate: dict) -> None:
    labels = {
        "shape_l1": r"Shape L1 $\downarrow$",
        "fp_m20": r"FP-pix.@-20dB $\downarrow$",
        "csm_rel_error": r"CSM err. $\downarrow$",
        "peak_err_m": r"Peak err. [m] $\downarrow$",
        "peak_support_err_m": r"Peak-support err. [m] $\downarrow$",
    }
    lines = [
        r"\begin{tabular}{llrrr}",
        r"\toprule",
        r"Metric & Best ML method & Best trad. & Best ML & Rel. gain \\",
        r"\midrule",
    ]
    for metric in PRIMARY_GATE_METRICS + DIAGNOSTIC_METRICS:
        row = aggregate[metric]
        gain = 100.0 * float(row["ml_vs_best_traditional_improvement"])
        marker = r"\textsuperscript{*}" if metric in PRIMARY_GATE_METRICS else ""
        lines.append(
            f"{labels[metric]}{marker} & {row['best_ml_method']} & "
            f"{float(row['best_traditional_mean']):.3f} & {float(row['best_ml_mean']):.3f} & {gain:+.1f}\\% \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _relative_db_image(values: torch.Tensor, grid_shape: tuple[int, int]) -> np.ndarray:
    image = positive_sum_normalize(values[None, :])[0].reshape(grid_shape)
    image = image / image.max().clamp_min(1e-12)
    return (10.0 * torch.log10(image.clamp_min(1e-8))).numpy()


def _save_panel(
    path: Path,
    grid,
    examples_by_case: dict[str, dict[str, torch.Tensor]],
    columns: tuple[str, ...],
    *,
    figsize: tuple[float, float],
    title_fontsize: int = 8,
) -> None:
    fig, axes = plt.subplots(len(CASES), len(columns), figsize=figsize, dpi=170, constrained_layout=True)
    extent = [float(grid.x[0]), float(grid.x[-1]), float(grid.y[0]), float(grid.y[-1])]
    im = None
    for r, case in enumerate(CASES):
        for c, col in enumerate(columns):
            ax = axes[r, c]
            image = _relative_db_image(examples_by_case[case][col], grid.shape)
            im = ax.imshow(image, origin="lower", extent=extent, aspect="equal", cmap="magma", vmin=-24.0, vmax=0.0)
            if r == 0:
                ax.set_title(COLUMN_LABELS.get(col, col), fontsize=title_fontsize)
            if c == 0:
                ax.set_ylabel(case.replace("_", "\n"), fontsize=8)
            ax.set_xticks([])
            ax.set_yticks([])
    assert im is not None
    cbar = fig.colorbar(im, ax=axes.ravel().tolist(), fraction=0.015, pad=0.01)
    cbar.set_label("dB rel. peak", fontsize=8)
    cbar.ax.tick_params(labelsize=7)
    fig.savefig(path)
    plt.close(fig)


def _available_columns(columns: tuple[str, ...], examples_by_case: dict[str, dict[str, torch.Tensor]]) -> tuple[str, ...]:
    first_case = examples_by_case[CASES[0]]
    return tuple(col for col in columns if col in first_case)


def save_summary_panel(path: Path, grid, examples_by_case: dict[str, dict[str, torch.Tensor]]) -> None:
    columns = _available_columns(
        SOURCE_SHOWCASE_METHODS + ("BlackBox-CNN", "Learned-Unrolled-Net", "Learned-Prior+CSMRefine"), examples_by_case
    )
    _save_panel(path, grid, examples_by_case, columns, figsize=(17.6, 2.0 * len(CASES)))


def save_source_map_showcase(path: Path, grid, examples_by_case: dict[str, dict[str, torch.Tensor]]) -> None:
    truth_and_baselines = SOURCE_SHOWCASE_METHODS[:8]
    learned_columns = SOURCE_SHOWCASE_METHODS[8:]
    columns = _available_columns(
        truth_and_baselines + ("BlackBox-CNN",) + learned_columns + ("Learned-Unrolled-Net",), examples_by_case
    )
    _save_panel(path, grid, examples_by_case, columns, figsize=(19.0, 2.05 * len(CASES)), title_fontsize=8)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="outputs/submission_synthetic_benchmark")
    parser.add_argument("--checkpoint", type=Path, default=None, help="Evaluate an existing learned_prior.pt without retraining.")
    parser.add_argument("--grid-nx", type=int, default=21)
    parser.add_argument("--grid-ny", type=int, default=17)
    parser.add_argument("--scan-width", type=float, default=1.2)
    parser.add_argument("--scan-height", type=float, default=0.9)
    parser.add_argument("--scan-distance", type=float, default=1.4)
    parser.add_argument("--n-mics", type=int, default=32)
    parser.add_argument("--array-radius", type=float, default=0.45)
    parser.add_argument("--speed-of-sound", type=float, default=343.0)
    parser.add_argument("--frequencies", default="1200,2200,3400")
    parser.add_argument("--frequency-jitter", type=float, default=0.08)
    parser.add_argument("--noise-min", type=float, default=1e-5)
    parser.add_argument("--noise-max", type=float, default=2e-3)
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--eval-per-case", type=int, default=16)
    parser.add_argument("--damas-iter", type=int, default=60)
    parser.add_argument("--clean-sc-iter", type=int, default=20)
    parser.add_argument("--clean-sc-loop-gain", type=float, default=0.6)
    parser.add_argument("--sparse-cf-iter", type=int, default=80)
    parser.add_argument("--sparse-cf-sparsity", type=float, default=0.05)
    parser.add_argument("--sparse-cf-offdiag", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--sbl-cf-iter", type=int, default=40)
    parser.add_argument("--sbl-cf-outer-iter", type=int, default=4)
    parser.add_argument("--sbl-cf-sparsity", type=float, default=0.05)
    parser.add_argument("--sbl-cf-reweight-eps", type=float, default=0.02)
    parser.add_argument("--sbl-cf-offdiag", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--low-rank-cf-rank", type=int, default=4)
    parser.add_argument("--low-rank-cf-steps", type=int, default=40)
    parser.add_argument("--low-rank-cf-lr", type=float, default=0.06)
    parser.add_argument("--low-rank-cf-sparsity", type=float, default=0.0)
    parser.add_argument("--low-rank-cf-tv", type=float, default=0.0)
    parser.add_argument("--gridless-cf-sources", type=int, default=5)
    parser.add_argument("--gridless-cf-steps", type=int, default=60)
    parser.add_argument("--gridless-cf-lr", type=float, default=0.06)
    parser.add_argument("--gridless-cf-splat-sigma", type=float, default=0.0)
    parser.add_argument("--gridless-cf-offdiag", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--gridless-cf-sparsity", type=float, default=0.0)
    parser.add_argument("--channels", type=int, default=40)
    parser.add_argument("--head-channels", type=int, default=32)
    parser.add_argument("--rank", type=int, default=4)
    parser.add_argument("--prior-input", choices=["bf", "bf_dr", "both"], default="both")
    parser.add_argument(
        "--case-conditioned",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "DIAGNOSTIC ONLY: append simulator ground-truth source-family one-hot channels. "
            "Deployment runs default to --no-case-conditioned."
        ),
    )
    parser.add_argument(
        "--allow-oracle-family-diagnostic",
        action="store_true",
        help=(
            "Explicitly acknowledge that a case-conditioned train/eval run uses a ground-truth oracle "
            "and is ineligible for deployment evidence."
        ),
    )
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--lowrank-map-weight", type=float, default=0.35)
    parser.add_argument("--diag-csm-weight", type=float, default=0.15)
    parser.add_argument("--csm-weight", type=float, default=0.80)
    parser.add_argument("--covariance-weight", type=float, default=0.25)
    parser.add_argument("--support-loss-weight", type=float, default=1.80)
    parser.add_argument("--refine-steps", type=int, default=20)
    parser.add_argument("--refine-lr", type=float, default=0.05)
    parser.add_argument("--refine-anchor-weight", type=float, default=0.20)
    parser.add_argument("--refine-support-weight", type=float, default=0.05)
    parser.add_argument("--stress-shape-blend-alpha", type=float, default=0.85)
    parser.add_argument("--prior-sharpen-power", type=float, default=2.0)
    parser.add_argument(
        "--prior-sharpen-power-sweep",
        default="",
        help="Comma-separated sharpen powers evaluated as extra Learned-Prior+SharpenX.XX branches for policy screening.",
    )
    parser.add_argument(
        "--train-blackbox",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Train the matched physics-free BlackBox-CNN baseline (same data/steps, supervised map loss only).",
    )
    parser.add_argument("--blackbox-steps", type=int, default=None)
    parser.add_argument(
        "--train-blackbox-unet",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Train the U-Net-style physics-free baseline arm (map loss only).",
    )
    parser.add_argument("--unet-channels", type=int, default=24)
    parser.add_argument(
        "--train-blackbox-vit",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Train the Transformer-style physics-free baseline arm (map loss only).",
    )
    parser.add_argument("--vit-dim", type=int, default=96)
    parser.add_argument("--vit-depth", type=int, default=4)
    parser.add_argument("--vit-heads", type=int, default=4)
    parser.add_argument(
        "--train-unrolled",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Train the physics-in-the-loop unrolled map branch plus its covariance head.",
    )
    parser.add_argument("--unrolled-steps", type=int, default=None)
    parser.add_argument("--unrolled-layers", type=int, default=10)
    parser.add_argument("--unrolled-prox-channels", type=int, default=32)
    parser.add_argument(
        "--train-mic-dropout-max",
        type=float,
        default=0.0,
        help="Training-only augmentation: per-observation mic-dropout fraction sampled from U(0, max).",
    )
    parser.add_argument(
        "--train-array-jitter-max-m",
        type=float,
        default=0.0,
        help="Training-only augmentation: per-observation array-jitter std sampled from U(0, max).",
    )
    parser.add_argument("--target-improvement-fraction", type=float, default=0.30)
    parser.add_argument("--eval-seed-shift", type=int, default=0)
    parser.add_argument("--mic-dropout-fraction", type=float, default=0.0)
    parser.add_argument("--array-jitter-std-m", type=float, default=0.0)
    parser.add_argument(
        "--array-geometry",
        choices=["circular", "spiral"],
        default="circular",
        help="Microphone layout; 'spiral' enables zero-shot cross-geometry transfer evaluation.",
    )
    parser.add_argument("--skip-figures", action="store_true", help="Write metrics/tables only; useful for large stress evaluations.")
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args(argv)

    checkpoint = None
    loaded_checkpoint = None
    run_conditioning_contract = None
    if args.checkpoint is not None:
        checkpoint_path = Path(args.checkpoint)
        checkpoint = load_experiment_checkpoint(checkpoint_path)
        eval_overrides = preserve_eval_overrides(args)
        apply_checkpoint_config(args, checkpoint)
        restore_eval_overrides(args, eval_overrides)
        args.steps = 0
        loaded_checkpoint = str(checkpoint_path)
        run_conditioning_contract = validate_checkpoint_conditioning(
            checkpoint,
            allow_oracle_family_diagnostic=bool(args.allow_oracle_family_diagnostic),
        )
        if bool(args.case_conditioned) != bool(run_conditioning_contract["case_conditioned"]):
            raise ValueError("Checkpoint args disagree with its source-family conditioning contract")
    else:
        if bool(args.case_conditioned) and not bool(args.allow_oracle_family_diagnostic):
            raise ValueError(
                "--case-conditioned consumes ground-truth source-family labels. "
                "Use --allow-oracle-family-diagnostic to run it as a diagnostic, or keep the deployment default."
            )
        run_conditioning_contract = build_conditioning_manifest(bool(args.case_conditioned))

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    grid = rectangular_scan_grid(
        width_m=float(args.scan_width),
        height_m=float(args.scan_height),
        nx=int(args.grid_nx),
        ny=int(args.grid_ny),
        distance_m=float(args.scan_distance),
    )
    if str(getattr(args, "array_geometry", "circular")) == "spiral":
        mics = multi_arm_spiral_array(radius_m=float(args.array_radius), n_mics=int(args.n_mics))
    else:
        mics = circular_array(radius_m=float(args.array_radius), n_mics=int(args.n_mics))
    mic_t = torch.as_tensor(mics, dtype=torch.float32)
    grid_t = torch.as_tensor(grid.points, dtype=torch.float32)

    blackboxes: dict[str, nn.Module] = {}
    blackbox_history: dict[str, dict] = {}
    unrolled = None
    unrolled_head = None
    unrolled_history = None
    if checkpoint is None:
        prior, head, history = train_models(args, grid, mic_t, grid_t)
        for name, (factory, offset) in blackbox_factories(args, grid).items():
            model, arm_history = train_map_only_model(args, grid, mic_t, grid_t, factory, offset)
            blackboxes[name] = model
            blackbox_history[name] = arm_history
        if bool(args.train_unrolled):
            unrolled, unrolled_head, unrolled_history = train_unrolled_models(args, grid, mic_t, grid_t)
    else:
        prior, head = load_models_from_checkpoint(
            args,
            grid,
            checkpoint,
            allow_oracle_family_diagnostic=bool(args.allow_oracle_family_diagnostic),
        )
        history = {"loaded_checkpoint": loaded_checkpoint}
        saved_states = checkpoint.get("blackbox_states")
        if saved_states is None and checkpoint.get("blackbox_state") is not None:
            saved_states = {"BlackBox-CNN": checkpoint["blackbox_state"]}
        if saved_states:
            all_factories = blackbox_factories(args, grid, gate_by_flags=False)
            for name, state in saved_states.items():
                if state is None or name not in all_factories:
                    continue
                model = all_factories[name][0]()
                model.load_state_dict(state)
                model.eval()
                blackboxes[name] = model
                blackbox_history[name] = {"loaded_checkpoint": loaded_checkpoint}
        if checkpoint.get("unrolled_state") is not None:
            unrolled = ConditionedUnrolledNet(
                grid.shape,
                n_layers=int(args.unrolled_layers),
                channels=int(args.unrolled_prox_channels),
                case_conditioned=bool(args.case_conditioned),
            )
            unrolled.load_state_dict(checkpoint["unrolled_state"])
            unrolled.eval()
            unrolled_head = LowRankCoherentHead(grid.shape, rank=int(args.rank), channels=int(args.head_channels))
            unrolled_head.load_state_dict(checkpoint["unrolled_head_state"])
            unrolled_head.eval()
            unrolled_history = {"loaded_checkpoint": loaded_checkpoint}
    torch.save(
        {
            "checkpoint_schema_version": CHECKPOINT_SCHEMA_VERSION,
            "conditioning_contract": str(run_conditioning_contract["mode"]),
            "conditioning_manifest": run_conditioning_contract,
            "evidence_eligibility": {
                "deployment": bool(run_conditioning_contract["deployment_evidence_eligible"]),
                "scope": str(run_conditioning_contract["evidence_scope"]),
            },
            "prior_state": prior.state_dict(),
            "head_state": head.state_dict(),
            "blackbox_states": {name: model.state_dict() for name, model in blackboxes.items()},
            "unrolled_state": None if unrolled is None else unrolled.state_dict(),
            "unrolled_head_state": None if unrolled_head is None else unrolled_head.state_dict(),
            "grid_shape": grid.shape,
            "args": serializable_args(args),
        },
        out / "learned_prior.pt",
    )

    rows = []
    examples = {}
    for i, case in enumerate(CASES):
        case_rows, case_examples = evaluate_case(
            case,
            grid,
            mic_t,
            grid_t,
            prior,
            head,
            args,
            seed_offset=10_000 + 97 * i,
            blackboxes=blackboxes,
            unrolled=unrolled,
            unrolled_head=unrolled_head,
        )
        rows.extend(case_rows)
        examples[case] = case_examples
    aggregate = aggregate_metrics(rows, float(args.target_improvement_fraction))
    primary_gates_pass = all(bool(aggregate[metric]["passes_target"]) for metric in PRIMARY_GATE_METRICS)
    write_metrics_csv(out / "metrics.csv", rows)
    write_metrics_tex(out / "metrics.tex", rows)
    write_aggregate_tex(out / "aggregate.tex", aggregate)
    if not bool(args.skip_figures):
        save_summary_panel(out / "summary_panel.png", grid, examples)
        save_source_map_showcase(out / "source_map_showcase.png", grid, examples)
    summary_panel_artifact = None if bool(args.skip_figures) else "summary_panel.png"
    source_map_showcase_artifact = None if bool(args.skip_figures) else "source_map_showcase.png"
    summary = {
        "benchmark": "submission-grade synthetic source localization",
        "result_schema_version": 2,
        "checkpoint_schema_version": CHECKPOINT_SCHEMA_VERSION,
        "loaded_checkpoint": loaded_checkpoint,
        "seed": int(args.seed),
        "cases": list(CASES),
        "traditional_methods": list(TRADITIONAL_METHODS),
        "ml_methods": list(ML_METHODS),
        "learned_baseline_methods": [m for m in LEARNED_BASELINE_METHODS if m in blackboxes],
        "sweep_methods": [sharpen_method_name(power) for power in sharpen_sweep_powers(args)],
        "prior_sharpen_power_sweep": str(getattr(args, "prior_sharpen_power_sweep", "") or ""),
        "blackbox_training_history": blackbox_history,
        "unrolled_training_history": unrolled_history,
        "unrolled_layers": int(args.unrolled_layers),
        "unrolled_prox_channels": int(args.unrolled_prox_channels),
        "primary_gate_metrics": list(PRIMARY_GATE_METRICS),
        "diagnostic_metrics": list(DIAGNOSTIC_METRICS),
        "primary_gates_pass": bool(primary_gates_pass),
        "target_improvement_fraction": float(args.target_improvement_fraction),
        "steps": int(args.steps),
        "eval_per_case": int(args.eval_per_case),
        "eval_seed_shift": int(args.eval_seed_shift),
        "mic_dropout_fraction": float(args.mic_dropout_fraction),
        "array_jitter_std_m": float(args.array_jitter_std_m),
        "train_mic_dropout_max": float(args.train_mic_dropout_max),
        "train_array_jitter_max_m": float(args.train_array_jitter_max_m),
        "array_geometry": str(getattr(args, "array_geometry", "circular")),
        "observed_mics": int(observed_mic_count(args)),
        "skip_figures": bool(args.skip_figures),
        "grid_shape": list(grid.shape),
        "frequencies": parse_floats(args.frequencies),
        "noise_range": [float(args.noise_min), float(args.noise_max)],
        "rank": int(args.rank),
        "prior_input": args.prior_input,
        "case_conditioned": bool(args.case_conditioned),
        "conditioning_contract": str(run_conditioning_contract["mode"]),
        "conditioning_manifest": run_conditioning_contract,
        "deployment_evidence_eligible": bool(run_conditioning_contract["deployment_evidence_eligible"]),
        "deployment_claims_allowed": bool(run_conditioning_contract["deployment_evidence_eligible"]),
        "evidence_scope": str(run_conditioning_contract["evidence_scope"]),
        "oracle_family_diagnostic_acknowledged": bool(args.allow_oracle_family_diagnostic),
        "covariance_model": "diagonal_plus_low_rank",
        "support_loss_weight": float(args.support_loss_weight),
        "refine_steps": int(args.refine_steps),
        "refine_anchor_weight": float(args.refine_anchor_weight),
        "stress_shape_blend_alpha": float(args.stress_shape_blend_alpha),
        "prior_sharpen_power": float(args.prior_sharpen_power),
        "clean_sc_iter": int(args.clean_sc_iter),
        "clean_sc_loop_gain": float(args.clean_sc_loop_gain),
        "sparse_cf_iter": int(args.sparse_cf_iter),
        "sparse_cf_sparsity": float(args.sparse_cf_sparsity),
        "sparse_cf_offdiag": bool(args.sparse_cf_offdiag),
        "sbl_cf_iter": int(args.sbl_cf_iter),
        "sbl_cf_outer_iter": int(args.sbl_cf_outer_iter),
        "sbl_cf_sparsity": float(args.sbl_cf_sparsity),
        "sbl_cf_reweight_eps": float(args.sbl_cf_reweight_eps),
        "sbl_cf_offdiag": bool(args.sbl_cf_offdiag),
        "low_rank_cf_rank": int(args.low_rank_cf_rank),
        "low_rank_cf_steps": int(args.low_rank_cf_steps),
        "low_rank_cf_lr": float(args.low_rank_cf_lr),
        "low_rank_cf_sparsity": float(args.low_rank_cf_sparsity),
        "low_rank_cf_tv": float(args.low_rank_cf_tv),
        "gridless_cf_sources": int(args.gridless_cf_sources),
        "gridless_cf_steps": int(args.gridless_cf_steps),
        "gridless_cf_lr": float(args.gridless_cf_lr),
        "gridless_cf_splat_sigma": float(args.gridless_cf_splat_sigma),
        "gridless_cf_offdiag": bool(args.gridless_cf_offdiag),
        "gridless_cf_sparsity": float(args.gridless_cf_sparsity),
        "training_history": history,
        "aggregate": aggregate,
        "rows": rows,
        "artifacts": {
            "metrics_json": "metrics.json",
            "metrics_csv": "metrics.csv",
            "metrics_tex": "metrics.tex",
            "aggregate_tex": "aggregate.tex",
            "summary_panel": summary_panel_artifact,
            "source_map_showcase": source_map_showcase_artifact,
            "checkpoint": "learned_prior.pt",
        },
    }
    (out / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(out / "metrics.json")


if __name__ == "__main__":
    main()
