#!/usr/bin/env python
"""Synthetic-to-real ML adaptation for measured wind-turbine CSMs.

This script trains the measured low-rank adapter on synthetic turbine-like
coherent sources using the real 32-microphone wind-turbine geometry, then
fine-tunes the same network on recovered LabVIEW CSMs with self-supervised CSM
consistency. It writes a Figure-6-style panel with BF-DR, DAMAS, synthetic-only
ML, and real-adapted ML maps. It writes both a compact selected-band panel for
the main paper and an all-band panel for the appendix.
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
from torch import optim

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
SCRIPTS = ROOT / "scripts"
for path in (SRC, SCRIPTS):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from aero_loc_ml.forward import (  # noqa: E402
    ForwardModelConfig,
    beamform,
    clean_sc,
    sparse_bayesian_covariance_fit,
    sparse_covariance_fit,
    steering_matrix,
)
from aero_loc_ml.legacy_octave import legacy_green_matrix  # noqa: E402
from aero_loc_ml.measured_adaptation import MeasuredLowRankAdapter, best_scaled_csm_loss, normalize_positive_map  # noqa: E402
from aero_loc_ml.measured_csm_fit import csm_from_diagonal_power, csm_from_low_rank  # noqa: E402
from aero_loc_ml.sources import arc_source, line_source, point_sources  # noqa: E402
from aero_loc_ml.training import total_variation_2d  # noqa: E402
from aero_loc_ml.wind_turbine import WindTurbineExperimentConfig, build_wind_turbine_geometry, rotor_outline_xy  # noqa: E402
from train_measured_csm_adaptation import (  # noqa: E402
    _row_matches_center,
    build_condition_maps,
    build_dataset,
    build_global_features,
    coherent_eigenmaps,
    eigenmap_feature_multiplier,
    make_loss_matrix,
    parse_centers,
    split_indices,
    to_db_relative,
)


CLEAN_SC_COLUMN = "CLEAN-SC"
SPARSE_CF_COLUMN = "Sparse-CF"
SBL_CF_COLUMN = "SBL-CF"
LOW_RANK_CF_COLUMN = "LowRank-CF"
BASE_FIGURE_COLUMNS = ["BF-DR", "DAMAS", CLEAN_SC_COLUMN, SPARSE_CF_COLUMN, "Synthetic-only ML", "Real-adapted ML"]
DISTILLED_COLUMN = "Distilled real-adapted ML"
UNROLLED_COLUMN = "Real-adapted ML+Unrolled"
REFINE_COLUMN = "Real-adapted ML+Refine"
CHECKPOINT_MODEL_FIELDS = (
    "grid_nx",
    "grid_ny",
    "speed_of_sound",
    "rank",
    "channels",
    "global_feature_channels",
    "eigenmap_channels",
    "eigenmap_mode",
    "condition_mode",
    "global_feature_mode",
    "gate_floor",
    "loss_matrix",
    "seed",
)


def figure_columns(args) -> list[str]:
    columns = list(BASE_FIGURE_COLUMNS)
    if int(getattr(args, "sbl_cf_outer_iter", 0)) > 0:
        columns.insert(columns.index("Synthetic-only ML"), SBL_CF_COLUMN)
    if int(getattr(args, "low_rank_cf_steps", 0)) > 0:
        columns.insert(columns.index("Synthetic-only ML"), LOW_RANK_CF_COLUMN)
    if int(getattr(args, "distill_steps", 0)) > 0:
        columns.append(DISTILLED_COLUMN)
    if int(getattr(args, "unrolled_refine_steps", 0)) > 0:
        columns.append(UNROLLED_COLUMN)
    if int(getattr(args, "refine_steps", 0)) > 0:
        columns.append(REFINE_COLUMN)
    return columns


def load_experiment_checkpoint(path: Path) -> dict:
    """Load a trusted local experiment checkpoint written by this script."""
    return torch.load(Path(path), map_location="cpu", weights_only=False)


def _condition_channel_count(mode: str, eigenmap_channels: int, eigenmap_mode: str = "power") -> int:
    count = 0
    if "frequency" in mode:
        count += 1
    if "xy" in mode:
        count += 2
    return count + int(eigenmap_channels) * eigenmap_feature_multiplier(eigenmap_mode)


def _global_feature_dim(mode: str, n_mics: int) -> int:
    return 0 if mode == "none" else 2 * int(n_mics) * int(n_mics)


def apply_checkpoint_model_config(args, checkpoint: dict) -> None:
    saved_args = checkpoint.get("args", {})
    if not isinstance(saved_args, dict):
        return
    for field in CHECKPOINT_MODEL_FIELDS:
        if field in saved_args:
            setattr(args, field, saved_args[field])


def make_adapter(args, cfg, grid, device: torch.device) -> MeasuredLowRankAdapter:
    return MeasuredLowRankAdapter(
        grid.shape,
        rank=int(args.rank),
        channels=int(args.channels),
        n_condition_channels=_condition_channel_count(args.condition_mode, int(args.eigenmap_channels), args.eigenmap_mode),
        global_feature_dim=_global_feature_dim(args.global_feature_mode, cfg.n_mics),
        global_feature_channels=int(args.global_feature_channels),
        gate_floor=float(args.gate_floor),
    ).to(device)


def build_physical_steering(
    frequency_hz: float,
    args,
    cfg: WindTurbineExperimentConfig,
    mic_t: torch.Tensor,
    grid_t: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    if args.steering_mode == "legacy_green":
        return torch.as_tensor(legacy_green_matrix(float(frequency_hz), cfg), dtype=torch.complex64, device=device)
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


def load_adapter_from_checkpoint(checkpoint: dict, args, cfg, grid, device: torch.device) -> MeasuredLowRankAdapter:
    model = make_adapter(args, cfg, grid, device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model


def rotor_mask(grid, cfg: WindTurbineExperimentConfig, device: torch.device) -> torch.Tensor:
    xy = torch.as_tensor(grid.points[:, :2], dtype=torch.float32, device=device)
    r = torch.sqrt(xy[:, 0] ** 2 + (xy[:, 1] - float(cfg.hub_height_m)) ** 2)
    return (r <= float(cfg.rotor_radius_m)).float()


def _grid_sigma(grid) -> float:
    dx = abs(float(grid.x[1] - grid.x[0])) if len(grid.x) > 1 else 2.0
    dy = abs(float(grid.y[1] - grid.y[0])) if len(grid.y) > 1 else 2.0
    return 0.85 * min(dx, dy)


def sample_turbine_source(grid, cfg: WindTurbineExperimentConfig, rng: np.random.Generator) -> torch.Tensor:
    """Return a normalized synthetic turbine-like source map."""
    sigma = _grid_sigma(grid)
    kind = str(rng.choice(["tip_arc", "blade_line", "edge_line", "point"]))
    hub = (0.0, float(cfg.hub_height_m))
    radius = float(cfg.rotor_radius_m)
    if kind == "tip_arc":
        r = float(rng.uniform(0.72, 1.02) * radius)
        a0 = float(rng.uniform(-170.0, 80.0))
        a1 = a0 + float(rng.uniform(30.0, 120.0))
        source = arc_source(
            grid,
            radius_m=r,
            angle_start_deg=a0,
            angle_end_deg=a1,
            center_xy=hub,
            n_points=80,
            amplitude=1.0,
            gaussian_sigma_m=sigma,
        )
    elif kind == "blade_line":
        theta = float(rng.uniform(-np.pi, np.pi))
        r0 = float(rng.uniform(0.18, 0.45) * radius)
        r1 = float(rng.uniform(0.70, 1.00) * radius)
        start = (r0 * np.cos(theta), hub[1] + r0 * np.sin(theta))
        end = (r1 * np.cos(theta), hub[1] + r1 * np.sin(theta))
        source = line_source(grid, start, end, n_points=72, amplitude=1.0, gaussian_sigma_m=sigma)
    elif kind == "edge_line":
        theta = float(rng.uniform(-np.pi, np.pi))
        center = np.array([0.88 * radius * np.cos(theta), hub[1] + 0.88 * radius * np.sin(theta)])
        tangent = np.array([-np.sin(theta), np.cos(theta)])
        half_len = float(rng.uniform(0.08, 0.18) * radius)
        source = line_source(
            grid,
            tuple(center - half_len * tangent),
            tuple(center + half_len * tangent),
            n_points=48,
            amplitude=1.0,
            gaussian_sigma_m=sigma,
        )
    else:
        source = point_sources(grid, n_sources=int(rng.integers(1, 4)), rng=rng, gaussian_sigma_m=sigma, off_grid=True)
        mask = rotor_mask(grid, cfg, torch.device("cpu")).numpy()
        power_np = source.power.numpy() * mask
        if float(np.sum(power_np)) <= 1e-12:
            return sample_turbine_source(grid, cfg, rng)
        return torch.as_tensor(power_np / np.sum(power_np), dtype=torch.float32)
    power = source.power.float().clamp_min(0.0)
    return power / torch.sum(power).clamp_min(1e-12)


def synthetic_low_rank_csm(
    H: torch.Tensor,
    power: torch.Tensor,
    grid,
    rng: np.random.Generator,
    *,
    rank_true: int,
    noise_power: float,
) -> torch.Tensor:
    xy = torch.as_tensor(grid.points[:, :2], dtype=torch.float32, device=H.device)
    base_angle = torch.atan2(xy[:, 1] - torch.mean(xy[:, 1]), xy[:, 0] - torch.mean(xy[:, 0]))
    cols = []
    for k in range(int(rank_true)):
        phase = float(rng.uniform(-np.pi, np.pi)) + float(k + 1) * base_angle
        amp = torch.sqrt(power.to(H.device).clamp_min(0.0) / float(rank_true))
        cols.append(amp.to(H.dtype) * torch.polar(torch.ones_like(phase), phase).to(H.dtype))
    L_true = torch.stack(cols, dim=1)
    C = csm_from_low_rank(H, L_true)
    if noise_power:
        load = float(noise_power) * torch.trace(C).real.clamp_min(1e-12) / float(C.shape[0])
        C = C + load.to(C.dtype) * torch.eye(C.shape[0], dtype=C.dtype, device=C.device)
    return 0.5 * (C + C.conj().transpose(-1, -2))


def build_synthetic_batch(args, cfg, grid, mic_t, grid_t, device: torch.device, rng: np.random.Generator) -> dict:
    centers = parse_centers(args.centers)
    Cs, Hs, inputs, targets, bf_dr_maps, row_meta, eigenmaps = [], [], [], [], [], [], []
    for _ in range(int(args.synthetic_batch_size)):
        center = float(rng.choice(centers))
        freq = center * float(rng.uniform(0.90, 1.10))
        H = build_physical_steering(freq, args, cfg, mic_t, grid_t, device)
        power = sample_turbine_source(grid, cfg, rng).to(device)
        C = synthetic_low_rank_csm(H, power, grid, rng, rank_true=int(args.synthetic_true_rank), noise_power=float(args.synthetic_noise))
        y_bf = beamform(C, H, remove_diagonal=False).float()
        y_bf_dr = beamform(C, H, remove_diagonal=True).float()
        condition = y_bf_dr if torch.sum(y_bf_dr) > 0 else y_bf
        Cs.append(C)
        Hs.append(H)
        inputs.append(normalize_positive_map(condition[None, :])[0].float())
        targets.append(power.float())
        bf_dr_maps.append(y_bf_dr)
        row_meta.append({"frequency_hz": float(freq), "center_hz": center, "freq_idx": -1, "nominal_hz": float(freq), "centers_hz": [center]})
        if int(args.eigenmap_channels) > 0:
            eigenmaps.append(coherent_eigenmaps(C, H, int(args.eigenmap_channels), feature_mode=args.eigenmap_mode))

    Cs_t = torch.stack(Cs, dim=0)
    condition_maps = build_condition_maps(row_meta, grid, args.condition_mode, device)
    if eigenmaps:
        eigen_t = torch.stack(eigenmaps, dim=0)
        condition_maps = eigen_t if condition_maps is None else torch.cat([condition_maps, eigen_t], dim=1)
    return {
        "Cs": Cs_t,
        "Hs": torch.stack(Hs, dim=0),
        "inputs": torch.stack(inputs, dim=0),
        "targets": torch.stack(targets, dim=0),
        "bf_dr_maps": torch.stack(bf_dr_maps, dim=0),
        "condition_maps": condition_maps,
        "global_features": build_global_features(Cs_t, args.global_feature_mode),
    }


def predict_factors(model: MeasuredLowRankAdapter, batch: dict) -> torch.Tensor:
    return model(batch["inputs"], batch.get("condition_maps"), batch.get("global_features"))


def refine_anchor_mode(args) -> str:
    return str(getattr(args, "refine_anchor_mode", "row"))


def unrolled_anchor_mode(args) -> str:
    """Return the explicit unrolled-map anchor contract.

    Missing values mean ``none`` so historical runs keep their executed
    unanchored semantics even when ``refine_anchor_mode`` was recorded as row.
    """
    return str(getattr(args, "unrolled_anchor_mode", "none"))


def learned_band_anchor_power(model: MeasuredLowRankAdapter, dataset: dict, indices: list[int]) -> torch.Tensor:
    if not indices:
        raise ValueError("learned_band_anchor_power needs at least one index")
    device = dataset["Cs"].device
    batch = real_batch(dataset, np.asarray(indices, dtype=np.int64), device)
    model.eval()
    with torch.no_grad():
        Ls = predict_factors(model, batch)
        power = torch.sum(torch.abs(Ls) ** 2, dim=-1).real
    return torch.sum(power, dim=0, keepdim=True).detach()


def band_indices_for_sample(dataset: dict, sample_i: int) -> list[int]:
    center = float(dataset["row_meta"][sample_i]["center_hz"])
    return [i for i, row in enumerate(dataset["row_meta"]) if _row_matches_center(row, center)]


def _row_centers(row: dict) -> list[float]:
    centers = row.get("centers_hz")
    if centers:
        return sorted({float(c) for c in centers})
    center = row.get("center_hz")
    return [] if center is None else [float(center)]


def split_indices_leave_band_out(row_meta: list[dict], val_band_center: float) -> tuple[list[int], list[int]]:
    """Hold out every row associated with a requested legacy 1/3-octave band."""
    target = float(val_band_center)
    held_out = [i for i, row in enumerate(row_meta) if any(np.isclose(c, target) for c in _row_centers(row))]
    if not held_out:
        available = sorted({c for row in row_meta for c in _row_centers(row)})
        raise ValueError(f"No measured rows matched --val-band-center={target:g}; available centers are {available}")
    held = set(held_out)
    train = [i for i in range(len(row_meta)) if i not in held]
    if not train:
        raise ValueError("--val-band-center leaves no training rows; include at least one additional center.")
    return train, held_out


def split_metadata(row_meta: list[dict], indices: list[int]) -> dict:
    centers = sorted({c for i in indices for c in _row_centers(row_meta[i])})
    freqs = [float(row_meta[i]["frequency_hz"]) for i in indices]
    return {
        "n": len(indices),
        "centers_hz": centers,
        "frequency_hz_min": None if not freqs else float(min(freqs)),
        "frequency_hz_max": None if not freqs else float(max(freqs)),
    }


def batch_predicted_csm(Hs: torch.Tensor, Ls: torch.Tensor) -> torch.Tensor:
    return torch.stack([csm_from_low_rank(H, L) for H, L in zip(Hs, Ls)], dim=0)


def measured_traditional_map(C: torch.Tensor, H: torch.Tensor, method: str, args) -> torch.Tensor:
    if method == "BF-DR":
        return beamform(C, H, remove_diagonal=True).float()
    if method == CLEAN_SC_COLUMN:
        return clean_sc(
            C,
            H,
            n_iter=int(args.clean_sc_iter),
            loop_gain=float(args.clean_sc_loop_gain),
            remove_diagonal=bool(args.clean_sc_remove_diagonal),
        ).float()
    if method == SPARSE_CF_COLUMN:
        return sparse_covariance_fit(
            C,
            H,
            n_iter=int(args.sparse_cf_iter),
            sparsity=float(args.sparse_cf_sparsity),
            off_diagonal=bool(args.sparse_cf_offdiag),
        ).float()
    if method == SBL_CF_COLUMN:
        return sparse_bayesian_covariance_fit(
            C,
            H,
            n_iter=int(args.sbl_cf_iter),
            outer_iter=int(args.sbl_cf_outer_iter),
            sparsity=float(args.sbl_cf_sparsity),
            reweight_eps=float(args.sbl_cf_reweight_eps),
            off_diagonal=bool(args.sbl_cf_offdiag),
        ).float()
    raise ValueError(f"Unknown traditional map method: {method}")


def low_rank_cf_refine_args(args):
    refine_args = argparse.Namespace(**vars(args))
    refine_args.refine_steps = int(args.low_rank_cf_steps)
    refine_args.refine_restarts = int(args.low_rank_cf_restarts)
    refine_args.refine_jitter = float(args.low_rank_cf_jitter)
    refine_args.refine_lr = float(args.low_rank_cf_lr)
    refine_args.refine_anchor_weight = 0.0
    return refine_args


def low_rank_cf_distill_teacher_args(args):
    teacher_args = argparse.Namespace(**vars(args))
    if getattr(args, "distill_low_rank_cf_steps", None) is not None:
        teacher_args.low_rank_cf_steps = int(args.distill_low_rank_cf_steps)
    if getattr(args, "distill_low_rank_cf_restarts", None) is not None:
        teacher_args.low_rank_cf_restarts = int(args.distill_low_rank_cf_restarts)
    if getattr(args, "distill_low_rank_cf_jitter", None) is not None:
        teacher_args.low_rank_cf_jitter = float(args.distill_low_rank_cf_jitter)
    if getattr(args, "distill_low_rank_cf_lr", None) is not None:
        teacher_args.low_rank_cf_lr = float(args.distill_low_rank_cf_lr)
    return teacher_args


def low_rank_cf_initial_factor(C: torch.Tensor, H: torch.Tensor, args, sample_index: int) -> torch.Tensor:
    """Build a non-learned low-rank factor initialized from the BF-DR support."""
    power = measured_traditional_map(C, H, "BF-DR", args)
    power = normalize_positive_map(power[None, :])[0]
    if torch.sum(power) <= 0:
        power = torch.full_like(power, 1.0 / float(power.numel()))
    rank = int(args.rank)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(args.seed) + 70001 + int(sample_index))
    phase = 2.0 * np.pi * torch.rand((power.numel(), rank), generator=generator, dtype=torch.float32)
    phase = phase.to(device=C.device)
    amplitude = torch.sqrt(power.clamp_min(1e-12) / float(rank)).unsqueeze(-1)
    return (amplitude * torch.complex(torch.cos(phase), torch.sin(phase))).to(H.dtype)


def fit_low_rank_cf(
    C: torch.Tensor,
    H: torch.Tensor,
    mask: torch.Tensor,
    grid_shape: tuple[int, int],
    args,
    sample_index: int,
) -> torch.Tensor:
    L0 = low_rank_cf_initial_factor(C, H, args, sample_index)
    refine_args = low_rank_cf_refine_args(args)
    return refine_low_rank_structured_restarts(
        C,
        H,
        L0,
        mask,
        grid_shape,
        refine_args,
        sample_index=sample_index,
        anchor_power=None,
    )


def band_traditional_map(dataset: dict, indices: list[int], method: str, args) -> np.ndarray:
    maps = [
        measured_traditional_map(dataset["Cs"][sample_i], dataset["Hs"][sample_i], method, args).detach()
        for sample_i in indices
    ]
    return torch.sum(torch.stack(maps, dim=0), dim=0).cpu().numpy()


def band_low_rank_cf_map(dataset: dict, indices: list[int], args, cfg, grid) -> np.ndarray:
    if not indices:
        raise ValueError("band_low_rank_cf_map needs at least one index")
    mask = rotor_mask(grid, cfg, dataset["Cs"].device)
    powers = []
    for sample_i in indices:
        L_fit = fit_low_rank_cf(
            dataset["Cs"][sample_i],
            dataset["Hs"][sample_i],
            mask,
            grid.shape,
            args,
            sample_i,
        )
        powers.append(torch.sum(torch.abs(L_fit) ** 2, dim=-1).real.detach())
    return torch.sum(torch.stack(powers, dim=0), dim=0).cpu().numpy()


def normalized_map_l1(pred_power: torch.Tensor, target_power: torch.Tensor) -> torch.Tensor:
    pred = normalize_positive_map(pred_power)
    target = normalize_positive_map(target_power)
    return torch.mean(torch.sum(torch.abs(pred - target), dim=-1))


def best_scaled_factor_loss(L_pred: torch.Tensor, L_teacher: torch.Tensor) -> torch.Tensor:
    """Mean relative factor error after a per-sample complex scale fit."""
    losses = []
    for pred, target in zip(L_pred, L_teacher):
        denom_pred = torch.sum(torch.abs(pred) ** 2).real.clamp_min(1e-20)
        alpha = torch.sum(pred.conj() * target) / denom_pred.to(pred.dtype)
        denom = torch.linalg.norm(target).real.clamp_min(1e-20)
        losses.append(torch.linalg.norm(alpha.to(pred.dtype) * pred - target).real / denom)
    return torch.stack(losses).mean()


def scaled_csm_loss(C: torch.Tensor, C_hat: torch.Tensor, *, scale_mode: str = "nonnegative") -> torch.Tensor:
    if scale_mode == "nonnegative":
        return best_scaled_csm_loss(C, C_hat)
    if scale_mode == "signed":
        denom_hat = torch.sum(torch.abs(C_hat) ** 2).real.clamp_min(1e-20)
        alpha = torch.sum(C_hat.conj() * C).real / denom_hat
        denom = torch.linalg.norm(C).real.clamp_min(1e-20)
        return torch.linalg.norm(C - alpha.to(C_hat.dtype) * C_hat).real / denom
    raise ValueError(f"Unsupported CSM scale mode: {scale_mode}")


def batch_csm_loss(
    Cs: torch.Tensor,
    C_hats: torch.Tensor,
    matrix_mode: str,
    *,
    scale_mode: str = "nonnegative",
) -> torch.Tensor:
    losses = [
        scaled_csm_loss(make_loss_matrix(C, matrix_mode), make_loss_matrix(C_hat, matrix_mode), scale_mode=scale_mode)
        for C, C_hat in zip(Cs, C_hats)
    ]
    return torch.stack(losses).mean()


def structure_regularizer(power: torch.Tensor, mask: torch.Tensor, grid_shape: tuple[int, int], args) -> torch.Tensor:
    power_n = normalize_positive_map(power)
    outside = torch.mean(torch.sum(power_n * (1.0 - mask[None, :]), dim=-1))
    sparsity = torch.mean(torch.sqrt(power_n + 1e-12))
    tv = total_variation_2d(power_n, grid_shape)
    return float(args.rotor_weight) * outside + float(args.sparsity_weight) * sparsity + float(args.tv_weight) * tv


def refine_structure_regularizer(
    power: torch.Tensor,
    mask: torch.Tensor,
    grid_shape: tuple[int, int],
    args,
    anchor_power: torch.Tensor | None = None,
) -> torch.Tensor:
    power_n = normalize_positive_map(power)
    outside = torch.mean(torch.sum(power_n * (1.0 - mask[None, :]), dim=-1))
    sparsity = torch.mean(torch.sum(torch.sqrt(power_n + 1e-12), dim=-1))
    tv = total_variation_2d(power_n, grid_shape)
    loss = (
        float(args.refine_rotor_weight) * outside
        + float(args.refine_sparsity_weight) * sparsity
        + float(args.refine_tv_weight) * tv
    )
    if anchor_power is not None and float(getattr(args, "refine_anchor_weight", 0.0)) > 0.0:
        loss = loss + float(args.refine_anchor_weight) * normalized_map_l1(power, anchor_power)
    return loss


def refine_low_rank_structured(
    C: torch.Tensor,
    H: torch.Tensor,
    L0: torch.Tensor,
    mask: torch.Tensor,
    grid_shape: tuple[int, int],
    args,
    *,
    steps: int | None = None,
    lr: float | None = None,
    anchor_power: torch.Tensor | None = None,
) -> torch.Tensor:
    """Refine learned factors with CSM consistency and explicit source-map priors."""
    n_steps = int(args.refine_steps if steps is None else steps)
    step_lr = float(args.refine_lr if lr is None else lr)
    if n_steps <= 0:
        return L0.detach()
    params = torch.nn.Parameter(torch.stack([L0.real.detach().clone(), L0.imag.detach().clone()], dim=-1))
    opt = optim.Adam([params], lr=step_lr)
    target = make_loss_matrix(C, args.loss_matrix)
    support = mask.to(device=H.device, dtype=params.dtype).view(-1, 1, 1)
    if anchor_power is None and refine_anchor_mode(args) == "row":
        anchor_power_ref = torch.sum(torch.abs(L0.detach()) ** 2, dim=-1).real[None, :]
    elif anchor_power is not None:
        anchor_power_ref = anchor_power.to(device=H.device, dtype=params.dtype).detach()
        if anchor_power_ref.ndim == 1:
            anchor_power_ref = anchor_power_ref[None, :]
    else:
        anchor_power_ref = None
    for _ in range(n_steps):
        opt.zero_grad(set_to_none=True)
        L = torch.complex(params[..., 0], params[..., 1]).to(H.dtype)
        C_hat = csm_from_low_rank(H, L)
        csm_loss = best_scaled_csm_loss(target, make_loss_matrix(C_hat, args.loss_matrix))
        power = torch.sum(torch.abs(L) ** 2, dim=-1).real[None, :]
        prior_loss = refine_structure_regularizer(power, mask, grid_shape, args, anchor_power_ref)
        loss = float(args.refine_csm_weight) * csm_loss + prior_loss
        loss.backward()
        opt.step()
        with torch.no_grad():
            params.mul_(support)
    return torch.complex(params[..., 0], params[..., 1]).detach().to(H.dtype)


def _csm_error_for_factor(C: torch.Tensor, H: torch.Tensor, L: torch.Tensor, matrix_mode: str) -> float:
    C_hat = csm_from_low_rank(H, L)
    return float(best_scaled_csm_loss(make_loss_matrix(C, matrix_mode), make_loss_matrix(C_hat, matrix_mode)).detach())


def _jittered_factor(L0: torch.Tensor, args, sample_index: int, restart_i: int) -> torch.Tensor:
    jitter = float(getattr(args, "refine_jitter", 0.0))
    if restart_i <= 0 or jitter <= 0.0:
        return L0
    generator = torch.Generator(device=L0.real.device)
    generator.manual_seed(int(args.seed) + 104729 * int(sample_index) + 1009 * int(restart_i))
    scale = torch.sqrt(torch.mean(torch.abs(L0) ** 2).real).clamp_min(1e-6)
    real = torch.randn(L0.shape, generator=generator, device=L0.real.device, dtype=torch.float32)
    imag = torch.randn(L0.shape, generator=generator, device=L0.real.device, dtype=torch.float32)
    noise = torch.complex(real, imag).to(L0.dtype)
    return L0 + float(jitter) * scale.to(L0.dtype) * noise


def refine_low_rank_structured_restarts(
    C: torch.Tensor,
    H: torch.Tensor,
    L0: torch.Tensor,
    mask: torch.Tensor,
    grid_shape: tuple[int, int],
    args,
    *,
    sample_index: int,
    steps: int | None = None,
    lr: float | None = None,
    anchor_power: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run structured refinement from learned initialization plus optional jittered restarts."""
    n_restarts = max(1, int(getattr(args, "refine_restarts", 1)))
    best_L = None
    best_error = float("inf")
    support = mask.to(device=L0.device, dtype=L0.real.dtype).view(-1, 1)
    for restart_i in range(n_restarts):
        L_start = _jittered_factor(L0, args, sample_index, restart_i) * support.to(L0.dtype)
        L_refined = refine_low_rank_structured(C, H, L_start, mask, grid_shape, args, steps=steps, lr=lr, anchor_power=anchor_power)
        error = _csm_error_for_factor(C, H, L_refined, args.loss_matrix)
        if error < best_error:
            best_error = error
            best_L = L_refined
    assert best_L is not None
    return best_L


def _inverse_softplus(value: float) -> float:
    value = max(float(value), 1e-8)
    return float(np.log(np.expm1(value)))


class LearnedLowRankRefineSchedule(torch.nn.Module):
    """Tiny learned optimizer schedule for low-rank CSM refinement."""

    def __init__(self, steps: int, init_lr: float, init_anchor_weight: float):
        super().__init__()
        n_steps = max(0, int(steps))
        self.raw_lrs = torch.nn.Parameter(torch.full((n_steps,), _inverse_softplus(float(init_lr)), dtype=torch.float32))
        self.raw_anchor_weight = torch.nn.Parameter(torch.tensor(_inverse_softplus(float(init_anchor_weight)), dtype=torch.float32))

    @property
    def step_lrs(self) -> torch.Tensor:
        return torch.nn.functional.softplus(self.raw_lrs).clamp_min(1e-8)

    @property
    def anchor_weight(self) -> torch.Tensor:
        return torch.nn.functional.softplus(self.raw_anchor_weight).clamp_min(0.0)


def unrolled_structure_regularizer(
    power: torch.Tensor,
    mask: torch.Tensor,
    grid_shape: tuple[int, int],
    args,
    anchor_power: torch.Tensor | None,
    anchor_weight: torch.Tensor,
) -> torch.Tensor:
    power_n = normalize_positive_map(power)
    outside = torch.mean(torch.sum(power_n * (1.0 - mask[None, :]), dim=-1))
    sparsity = torch.mean(torch.sum(torch.sqrt(power_n + 1e-12), dim=-1))
    tv = total_variation_2d(power_n, grid_shape)
    loss = (
        float(args.unrolled_rotor_weight) * outside
        + float(args.unrolled_sparsity_weight) * sparsity
        + float(args.unrolled_tv_weight) * tv
    )
    if anchor_power is not None:
        anchor_power_ref = anchor_power.to(device=power.device, dtype=power.dtype).detach()
        if anchor_power_ref.ndim == 1:
            anchor_power_ref = anchor_power_ref[None, :]
        loss = loss + anchor_weight.to(power.dtype) * normalized_map_l1(power, anchor_power_ref)
    return loss


def apply_unrolled_low_rank_refinement(
    C: torch.Tensor,
    H: torch.Tensor,
    L0: torch.Tensor,
    mask: torch.Tensor,
    grid_shape: tuple[int, int],
    args,
    schedule: LearnedLowRankRefineSchedule,
    *,
    anchor_power: torch.Tensor | None = None,
    create_graph: bool = False,
) -> torch.Tensor:
    """Apply differentiable low-rank refinement with a learned step schedule."""
    if int(getattr(args, "unrolled_refine_steps", 0)) <= 0:
        return L0.detach()
    if anchor_power is None and unrolled_anchor_mode(args) == "row":
        # Explicit opt-in: historical runs omitted this mode and therefore
        # keep their executed unanchored semantics.
        anchor_power = torch.sum(torch.abs(L0.detach()) ** 2, dim=-1).real[None, :]
    optimizer_mode = str(getattr(args, "unrolled_optimizer", "gd"))
    target = make_loss_matrix(C, args.loss_matrix)
    support = mask.to(device=H.device, dtype=L0.real.dtype).view(-1, 1)
    L = (L0.detach() * support.to(L0.dtype)).requires_grad_(True)
    m_real = torch.zeros_like(L.real)
    v_real = torch.zeros_like(L.real)
    m_imag = torch.zeros_like(L.imag)
    v_imag = torch.zeros_like(L.imag)
    beta1 = float(getattr(args, "unrolled_adam_beta1", 0.9))
    beta2 = float(getattr(args, "unrolled_adam_beta2", 0.999))
    eps = float(getattr(args, "unrolled_adam_eps", 1e-8))
    for step_i, lr_t in enumerate(schedule.step_lrs, start=1):
        C_hat = csm_from_low_rank(H, L)
        csm_loss = best_scaled_csm_loss(target, make_loss_matrix(C_hat, args.loss_matrix))
        power = torch.sum(torch.abs(L) ** 2, dim=-1).real[None, :]
        prior_loss = unrolled_structure_regularizer(power, mask, grid_shape, args, anchor_power, schedule.anchor_weight)
        loss = float(args.unrolled_csm_weight) * csm_loss + prior_loss
        (grad_L,) = torch.autograd.grad(loss, L, create_graph=create_graph)
        if optimizer_mode == "gd":
            update = grad_L
        elif optimizer_mode == "adam":
            grad_real = grad_L.real
            grad_imag = grad_L.imag
            m_real = beta1 * m_real + (1.0 - beta1) * grad_real
            m_imag = beta1 * m_imag + (1.0 - beta1) * grad_imag
            v_real = beta2 * v_real + (1.0 - beta2) * grad_real.square()
            v_imag = beta2 * v_imag + (1.0 - beta2) * grad_imag.square()
            m_real_hat = m_real / max(1.0 - beta1**step_i, 1e-12)
            m_imag_hat = m_imag / max(1.0 - beta1**step_i, 1e-12)
            v_real_hat = v_real / max(1.0 - beta2**step_i, 1e-12)
            v_imag_hat = v_imag / max(1.0 - beta2**step_i, 1e-12)
            update = torch.complex(
                m_real_hat / (torch.sqrt(v_real_hat) + eps),
                m_imag_hat / (torch.sqrt(v_imag_hat) + eps),
            ).to(L.dtype)
        else:
            raise ValueError(f"Unsupported unrolled optimizer: {optimizer_mode}")
        L = (L - lr_t.to(L.dtype) * update) * support.to(L.dtype)
        L.requires_grad_(True)
    return L if create_graph else L.detach()


def train_unrolled_refine_schedule(
    model: MeasuredLowRankAdapter,
    dataset: dict,
    train_idx: list[int],
    args,
    cfg,
    grid,
    device: torch.device,
) -> tuple[LearnedLowRankRefineSchedule, dict]:
    schedule = LearnedLowRankRefineSchedule(
        int(args.unrolled_refine_steps),
        float(args.unrolled_refine_lr),
        float(args.unrolled_anchor_weight),
    ).to(device)
    steps = int(args.unrolled_train_steps)
    if steps <= 0 or int(args.unrolled_refine_steps) <= 0:
        return schedule, {"first": None, "last": None}

    opt = optim.AdamW(schedule.parameters(), lr=float(args.unrolled_train_lr), weight_decay=0.0)
    rng = np.random.default_rng(int(args.seed) + 880301)
    mask = rotor_mask(grid, cfg, device)
    batch_size = min(int(args.unrolled_batch_size or args.real_batch_size), len(train_idx))
    anchor_cache: dict[float, torch.Tensor] = {}
    history = []
    model.eval()
    for _ in range(steps):
        chosen = rng.choice(np.asarray(train_idx, dtype=np.int64), size=batch_size, replace=False)
        batch = real_batch(dataset, chosen, device)
        with torch.no_grad():
            Ls = predict_factors(model, batch).detach()
        C_hats = []
        for local_i, sample_i in enumerate(chosen.tolist()):
            anchor_power = None
            if unrolled_anchor_mode(args) == "band" and float(args.unrolled_anchor_weight) > 0.0:
                center = float(dataset["row_meta"][sample_i]["center_hz"])
                if center not in anchor_cache:
                    anchor_cache[center] = learned_band_anchor_power(model, dataset, band_indices_for_sample(dataset, sample_i))
                anchor_power = anchor_cache[center]
            L_refined = apply_unrolled_low_rank_refinement(
                dataset["Cs"][sample_i],
                dataset["Hs"][sample_i],
                Ls[local_i],
                mask,
                grid.shape,
                args,
                schedule,
                anchor_power=anchor_power,
                create_graph=True,
            )
            C_hats.append(csm_from_low_rank(dataset["Hs"][sample_i], L_refined))
        C_hats_t = torch.stack(C_hats, dim=0)
        loss = batch_csm_loss(batch["Cs"], C_hats_t, args.loss_matrix, scale_mode=args.train_scale_mode)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(schedule.parameters(), float(args.grad_clip))
        opt.step()
        history.append(
            {
                "loss": float(loss.detach()),
                "mean_lr": float(torch.mean(schedule.step_lrs).detach()),
                "anchor_weight": float(schedule.anchor_weight.detach()),
            }
        )
    return schedule, {"first": history[0] if history else None, "last": history[-1] if history else None}


def train_synthetic_model(args, cfg, grid, mic_t, grid_t, device: torch.device) -> tuple[MeasuredLowRankAdapter, dict]:
    torch.manual_seed(int(args.seed))
    rng = np.random.default_rng(int(args.seed))
    model = MeasuredLowRankAdapter(
        grid.shape,
        rank=int(args.rank),
        channels=int(args.channels),
        n_condition_channels=_condition_channel_count(args.condition_mode, int(args.eigenmap_channels), args.eigenmap_mode),
        global_feature_dim=_global_feature_dim(args.global_feature_mode, cfg.n_mics),
        global_feature_channels=int(args.global_feature_channels),
        gate_floor=float(args.gate_floor),
    ).to(device)
    opt = optim.AdamW(model.parameters(), lr=float(args.synthetic_lr), weight_decay=float(args.weight_decay))
    mask = rotor_mask(grid, cfg, device)
    history = []
    for _ in range(int(args.synthetic_steps)):
        batch = build_synthetic_batch(args, cfg, grid, mic_t, grid_t, device, rng)
        Ls = predict_factors(model, batch)
        power = torch.sum(torch.abs(Ls) ** 2, dim=-1).real
        C_hats = batch_predicted_csm(batch["Hs"], Ls)
        loss_map = normalized_map_l1(power, batch["targets"])
        loss_csm = batch_csm_loss(batch["Cs"], C_hats, args.loss_matrix, scale_mode=args.train_scale_mode)
        loss = float(args.synthetic_map_weight) * loss_map + float(args.synthetic_csm_weight) * loss_csm
        loss = loss + structure_regularizer(power, mask, grid.shape, args)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), float(args.grad_clip))
        opt.step()
        history.append({"loss": float(loss.detach()), "map_l1": float(loss_map.detach()), "csm": float(loss_csm.detach())})
    return model, {"first": history[0] if history else None, "last": history[-1] if history else None}


def real_batch(dataset: dict, indices: np.ndarray, device: torch.device) -> dict:
    choice_t = torch.as_tensor(indices, dtype=torch.long, device=device)
    return {
        "Cs": dataset["Cs"].index_select(0, choice_t),
        "Hs": dataset["Hs"].index_select(0, choice_t),
        "inputs": dataset["inputs"].index_select(0, choice_t),
        "condition_maps": None if dataset["condition_maps"] is None else dataset["condition_maps"].index_select(0, choice_t),
        "global_features": None if dataset["global_features"] is None else dataset["global_features"].index_select(0, choice_t),
    }


def finetune_real_model(model: MeasuredLowRankAdapter, dataset: dict, train_idx: list[int], args, cfg, grid, device: torch.device) -> dict:
    rng = np.random.default_rng(int(args.seed) + 1000)
    opt = optim.AdamW(model.parameters(), lr=float(args.finetune_lr), weight_decay=float(args.weight_decay))
    mask = rotor_mask(grid, cfg, device)
    train_np = np.asarray(train_idx, dtype=np.int64)
    batch_size = min(int(args.real_batch_size), len(train_np))
    history = []
    for _ in range(int(args.finetune_steps)):
        idx = rng.choice(train_np, size=batch_size, replace=len(train_np) < batch_size)
        batch = real_batch(dataset, idx, device)
        Ls = predict_factors(model, batch)
        power = torch.sum(torch.abs(Ls) ** 2, dim=-1).real
        C_hats = batch_predicted_csm(batch["Hs"], Ls)
        loss_csm = batch_csm_loss(batch["Cs"], C_hats, args.loss_matrix, scale_mode=args.train_scale_mode)
        loss = float(args.real_csm_weight) * loss_csm + structure_regularizer(power, mask, grid.shape, args)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), float(args.grad_clip))
        opt.step()
        history.append({"loss": float(loss.detach()), "csm": float(loss_csm.detach())})
    return {"first": history[0] if history else None, "last": history[-1] if history else None}


def build_teacher_power_cache(
    model: MeasuredLowRankAdapter,
    dataset: dict,
    train_idx: list[int],
    args,
    cfg,
    grid,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Cache structured-refinement teacher maps for measured training rows."""
    model.eval()
    mask = rotor_mask(grid, cfg, device)
    n_grid = grid.shape[0] * grid.shape[1]
    teacher_power = torch.zeros((len(dataset["row_meta"]), n_grid), dtype=torch.float32, device=device)
    teacher_factors = torch.zeros(
        (len(dataset["row_meta"]), n_grid, int(args.rank)),
        dtype=dataset["Hs"].dtype,
        device=device,
    )
    teacher_csms = torch.zeros_like(dataset["Cs"])
    train_set = set(int(i) for i in train_idx)
    anchor_cache: dict[float, torch.Tensor] = {}
    for sample_i in train_idx:
        batch = real_batch(dataset, np.asarray([sample_i], dtype=np.int64), device)
        with torch.no_grad():
            L0 = predict_factors(model, batch)[0]
        if str(getattr(args, "distill_teacher_mode", "structured_refine")) == "lowrank_cf":
            teacher_args = low_rank_cf_distill_teacher_args(args)
            L_teacher = fit_low_rank_cf(
                dataset["Cs"][sample_i],
                dataset["Hs"][sample_i],
                mask,
                grid.shape,
                teacher_args,
                sample_i,
            )
        else:
            anchor_power = None
            if refine_anchor_mode(args) == "band" and float(getattr(args, "refine_anchor_weight", 0.0)) > 0.0:
                center = float(dataset["row_meta"][sample_i]["center_hz"])
                if center not in anchor_cache:
                    train_band_indices = [i for i in band_indices_for_sample(dataset, sample_i) if i in train_set]
                    anchor_cache[center] = learned_band_anchor_power(model, dataset, train_band_indices)
                anchor_power = anchor_cache[center]
            L_teacher = refine_low_rank_structured_restarts(
                dataset["Cs"][sample_i],
                dataset["Hs"][sample_i],
                L0,
                mask,
                grid.shape,
                args,
                sample_index=sample_i,
                steps=int(args.teacher_refine_steps),
                lr=float(args.teacher_refine_lr),
                anchor_power=anchor_power,
            )
        power = torch.sum(torch.abs(L_teacher) ** 2, dim=-1).real[None, :]
        teacher_power[sample_i] = normalize_positive_map(power)[0].detach()
        teacher_factors[sample_i] = L_teacher.detach()
        teacher_csms[sample_i] = csm_from_low_rank(dataset["Hs"][sample_i], L_teacher).detach()
    return {"power": teacher_power, "factors": teacher_factors, "csms": teacher_csms}


def train_distilled_real_model(
    adapted_model: MeasuredLowRankAdapter,
    dataset: dict,
    train_idx: list[int],
    args,
    cfg,
    grid,
    device: torch.device,
) -> tuple[MeasuredLowRankAdapter, dict]:
    distilled = MeasuredLowRankAdapter(
        grid.shape,
        rank=int(args.rank),
        channels=int(args.channels),
        n_condition_channels=_condition_channel_count(args.condition_mode, int(args.eigenmap_channels), args.eigenmap_mode),
        global_feature_dim=_global_feature_dim(args.global_feature_mode, cfg.n_mics),
        global_feature_channels=int(args.global_feature_channels),
        gate_floor=float(args.gate_floor),
    ).to(device)
    distilled.load_state_dict(adapted_model.state_dict())
    teacher = build_teacher_power_cache(adapted_model, dataset, train_idx, args, cfg, grid, device)
    rng = np.random.default_rng(int(args.seed) + 2000)
    opt = optim.AdamW(distilled.parameters(), lr=float(args.distill_lr), weight_decay=float(args.weight_decay))
    mask = rotor_mask(grid, cfg, device)
    train_np = np.asarray(train_idx, dtype=np.int64)
    batch_size = min(int(args.distill_batch_size or args.real_batch_size), len(train_np))
    history = []
    for _ in range(int(args.distill_steps)):
        idx = rng.choice(train_np, size=batch_size, replace=len(train_np) < batch_size)
        batch = real_batch(dataset, idx, device)
        choice_t = torch.as_tensor(idx, dtype=torch.long, device=device)
        teacher_power = teacher["power"].index_select(0, choice_t)
        teacher_factors = teacher["factors"].index_select(0, choice_t)
        teacher_csms = teacher["csms"].index_select(0, choice_t)
        Ls = predict_factors(distilled, batch)
        power = torch.sum(torch.abs(Ls) ** 2, dim=-1).real
        C_hats = batch_predicted_csm(batch["Hs"], Ls)
        loss_map = normalized_map_l1(power, teacher_power)
        loss_factor = best_scaled_factor_loss(Ls, teacher_factors)
        loss_csm = batch_csm_loss(batch["Cs"], C_hats, args.loss_matrix, scale_mode=args.train_scale_mode)
        loss_teacher_csm = batch_csm_loss(teacher_csms, C_hats, args.loss_matrix, scale_mode=args.train_scale_mode)
        loss = (
            float(args.distill_map_weight) * loss_map
            + float(args.distill_factor_weight) * loss_factor
            + float(args.distill_csm_weight) * loss_csm
            + float(getattr(args, "distill_teacher_csm_weight", 0.0)) * loss_teacher_csm
        )
        loss = loss + structure_regularizer(power, mask, grid.shape, args)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(distilled.parameters(), float(args.grad_clip))
        opt.step()
        history.append(
            {
                "loss": float(loss.detach()),
                "teacher_l1": float(loss_map.detach()),
                "factor": float(loss_factor.detach()),
                "csm": float(loss_csm.detach()),
                "teacher_csm": float(loss_teacher_csm.detach()),
            }
        )
    return distilled, {
        "teacher_cache_n": len(train_idx),
        "first": history[0] if history else None,
        "last": history[-1] if history else None,
    }


def evaluate_real_csm(
    model: MeasuredLowRankAdapter,
    dataset: dict,
    indices: list[int],
    method: str,
    args,
    cfg,
    grid,
    split: str = "held_out",
    unrolled_schedule: LearnedLowRankRefineSchedule | None = None,
) -> list[dict]:
    rows = []
    model.eval()
    batch = real_batch(dataset, np.asarray(indices, dtype=np.int64), dataset["Cs"].device)
    with torch.no_grad():
        Ls = predict_factors(model, batch)
    mask = rotor_mask(grid, cfg, dataset["Cs"].device)
    anchor_cache: dict[float, torch.Tensor] = {}
    for local_i, sample_i in enumerate(indices):
        C = dataset["Cs"][sample_i]
        H = dataset["Hs"][sample_i]
        if method in {"BF-DR", CLEAN_SC_COLUMN, SPARSE_CF_COLUMN, SBL_CF_COLUMN}:
            source_map = measured_traditional_map(C, H, method, args)
            C_hat = csm_from_diagonal_power(H, source_map)
        elif method == LOW_RANK_CF_COLUMN:
            L_fit = fit_low_rank_cf(C, H, mask, grid.shape, args, sample_i)
            C_hat = csm_from_low_rank(H, L_fit)
        elif method == REFINE_COLUMN:
            anchor_power = None
            if refine_anchor_mode(args) == "band" and float(getattr(args, "refine_anchor_weight", 0.0)) > 0.0:
                center = float(dataset["row_meta"][sample_i]["center_hz"])
                if center not in anchor_cache:
                    anchor_cache[center] = learned_band_anchor_power(model, dataset, band_indices_for_sample(dataset, sample_i))
                anchor_power = anchor_cache[center]
            L_refined = refine_low_rank_structured_restarts(
                C,
                H,
                Ls[local_i],
                mask,
                grid.shape,
                args,
                sample_index=sample_i,
                anchor_power=anchor_power,
            )
            C_hat = csm_from_low_rank(H, L_refined)
        elif method == UNROLLED_COLUMN:
            if unrolled_schedule is None:
                raise ValueError("unrolled_schedule is required for Real-adapted ML+Unrolled")
            anchor_power = None
            if unrolled_anchor_mode(args) == "band" and float(getattr(args, "unrolled_anchor_weight", 0.0)) > 0.0:
                center = float(dataset["row_meta"][sample_i]["center_hz"])
                if center not in anchor_cache:
                    anchor_cache[center] = learned_band_anchor_power(model, dataset, band_indices_for_sample(dataset, sample_i))
                anchor_power = anchor_cache[center]
            L_refined = apply_unrolled_low_rank_refinement(
                C,
                H,
                Ls[local_i],
                mask,
                grid.shape,
                args,
                unrolled_schedule,
                anchor_power=anchor_power,
                create_graph=False,
            )
            C_hat = csm_from_low_rank(H, L_refined)
        else:
            C_hat = csm_from_low_rank(H, Ls[local_i])
        rows.append(
            {
                "split": split,
                "sample_index": sample_i,
                "frequency_hz": float(dataset["row_meta"][sample_i]["frequency_hz"]),
                "method": method,
                "offdiag_csm_error": float(best_scaled_csm_loss(make_loss_matrix(C, "offdiag"), make_loss_matrix(C_hat, "offdiag")).detach()),
                "full_csm_error": float(best_scaled_csm_loss(C, C_hat).detach()),
            }
        )
    return rows


def summarize_metric_rows(rows: list[dict], split: str | None = None) -> dict:
    filtered = [row for row in rows if split is None or row.get("split") == split]
    grouped = {}
    for method in sorted({row["method"] for row in filtered}):
        mr = [row for row in filtered if row["method"] == method]
        if not mr:
            continue
        offdiag = np.array([row["offdiag_csm_error"] for row in mr], dtype=float)
        full = np.array([row["full_csm_error"] for row in mr], dtype=float)
        grouped[method] = {
            "n": len(mr),
            "offdiag_csm_error_mean": float(np.mean(offdiag)),
            "offdiag_csm_error_median": float(np.median(offdiag)),
            "offdiag_csm_error_max": float(np.max(offdiag)),
            "full_csm_error_mean": float(np.mean(full)),
        }
    return grouped


def load_damas_band(center: float, grid, damas_dir: Path) -> np.ndarray | None:
    path = damas_dir / f"{int(center) if abs(center - int(center)) < 1e-6 else center:g}Hz" / "maps.npz"
    if not path.exists():
        return None
    with np.load(path) as data:
        if "damas" not in data:
            return None
        values = np.asarray(data["damas"], dtype=np.float32)
        if values.size != int(grid.shape[0] * grid.shape[1]):
            return None
        values = values.reshape(grid.shape)
    return values


def band_ml_map(
    model: MeasuredLowRankAdapter,
    dataset: dict,
    indices: list[int],
    args=None,
    cfg=None,
    grid=None,
    *,
    refine: bool = False,
    unrolled_schedule: LearnedLowRankRefineSchedule | None = None,
) -> np.ndarray:
    if not indices:
        raise ValueError("band_ml_map needs at least one index")
    batch = real_batch(dataset, np.asarray(indices, dtype=np.int64), dataset["Cs"].device)
    model.eval()
    with torch.no_grad():
        Ls = predict_factors(model, batch)
    if refine or unrolled_schedule is not None:
        if args is None:
            raise ValueError("refined band map requires args")
        if cfg is None or grid is None:
            raise ValueError("refined band map requires cfg and grid")
        mask = rotor_mask(grid, cfg, dataset["Cs"].device)
        anchor_power = None
        anchor_weight = float(getattr(args, "unrolled_anchor_weight", 0.0)) if unrolled_schedule is not None else float(getattr(args, "refine_anchor_weight", 0.0))
        anchor_mode = unrolled_anchor_mode(args) if unrolled_schedule is not None else refine_anchor_mode(args)
        if anchor_mode == "band" and anchor_weight > 0.0:
            anchor_power = torch.sum(torch.sum(torch.abs(Ls) ** 2, dim=-1).real, dim=0, keepdim=True).detach()
        powers = []
        for local_i, sample_i in enumerate(indices):
            if unrolled_schedule is None:
                L_refined = refine_low_rank_structured_restarts(
                    dataset["Cs"][sample_i],
                    dataset["Hs"][sample_i],
                    Ls[local_i],
                    mask,
                    grid.shape,
                    args,
                    sample_index=sample_i,
                    anchor_power=anchor_power,
                )
            else:
                L_refined = apply_unrolled_low_rank_refinement(
                    dataset["Cs"][sample_i],
                    dataset["Hs"][sample_i],
                    Ls[local_i],
                    mask,
                    grid.shape,
                    args,
                    unrolled_schedule,
                    anchor_power=anchor_power,
                    create_graph=False,
                )
            powers.append(torch.sum(torch.abs(L_refined) ** 2, dim=-1).real.detach())
        return torch.sum(torch.stack(powers, dim=0), dim=0).cpu().numpy()
    with torch.no_grad():
        power = torch.sum(torch.abs(Ls) ** 2, dim=-1).real
    return torch.sum(power, dim=0).detach().cpu().numpy()


def _comparison_bands(dataset: dict, centers: list[float]) -> list[tuple[float, list[int]]]:
    bands = [(c, [i for i, row in enumerate(dataset["row_meta"]) if _row_matches_center(row, c)]) for c in centers]
    return [(c, idx) for c, idx in bands if idx]


def _selected_bands(dataset: dict, args) -> list[tuple[float, list[int]]]:
    requested = _comparison_bands(dataset, parse_centers(args.selected_centers))
    if requested:
        return requested
    all_bands = _comparison_bands(dataset, parse_centers(args.centers))
    if len(all_bands) <= 3:
        return all_bands
    picks = [0, len(all_bands) // 2, len(all_bands) - 1]
    return [all_bands[i] for i in picks]


def thresholded_peak_db_map(values: np.ndarray, *, dynamic_range_db: float) -> np.ma.MaskedArray:
    """Convert a source map to dB re peak and mask values below the display range."""
    db = to_db_relative(values)
    threshold = -float(dynamic_range_db)
    return np.ma.masked_where(db < threshold, db)


def peak_db_contour_levels(*, dynamic_range_db: float, n_levels: int = 25) -> np.ndarray:
    """Return monotonically increasing contour levels from peak-dB threshold to 0 dB."""
    return np.linspace(-float(dynamic_range_db), 0.0, max(2, int(n_levels)), dtype=np.float64)


def rotor_support_mask_image(grid, cfg, *, margin_m: float = 0.0) -> np.ndarray:
    """Return a scan-grid mask for the rotor swept disk used by map diagnostics."""
    # ScanGrid.shape is (ny, nx), because grid points are flattened from an
    # ``indexing="xy"`` mesh. Keep image masks in that canonical order.
    xg, yg = np.meshgrid(np.asarray(grid.x, dtype=float), np.asarray(grid.y, dtype=float), indexing="xy")
    rr = np.sqrt(xg**2 + (yg - float(cfg.hub_height_m)) ** 2)
    return rr <= float(cfg.rotor_radius_m) + float(margin_m)


def _coerce_map_to_mask_shape(values: np.ndarray, mask: np.ndarray) -> np.ndarray:
    image = np.asarray(values, dtype=np.float64)
    if image.shape == mask.shape:
        return image
    if image.T.shape == mask.shape:
        return image.T
    raise ValueError(f"Map shape {image.shape} is incompatible with mask shape {mask.shape}")


def map_plausibility_metrics(
    values: np.ndarray,
    rotor_mask: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    *,
    dynamic_range_db: float,
) -> dict[str, float]:
    """Compute no-ground-truth map plausibility diagnostics for measured bands.

    These are not localization-accuracy metrics. They quantify how much displayed
    source power lies in the rotor swept disk and how compact the map is.
    """
    mask = np.asarray(rotor_mask, dtype=bool)
    power = np.clip(np.nan_to_num(_coerce_map_to_mask_shape(values, mask), nan=0.0, posinf=0.0, neginf=0.0), 0.0, None)
    total = float(np.sum(power))
    if total <= 0.0:
        return {
            "rotor_mass_fraction": 0.0,
            "off_rotor_mass_fraction": 0.0,
            "displayed_area_fraction": 0.0,
            "effective_area_fraction": 0.0,
            "peak_distance_to_rotor_m": float("nan"),
        }
    rotor_mass = float(np.sum(power[mask]))
    probs = power.reshape(-1) / total
    entropy = -float(np.sum(probs[probs > 0.0] * np.log(probs[probs > 0.0])))
    effective_area = float(np.exp(entropy) / float(power.size))
    peak = float(np.max(power))
    display_threshold = peak * (10.0 ** (-float(dynamic_range_db) / 10.0))
    displayed_area = float(np.count_nonzero(power >= display_threshold) / float(power.size))

    peak_idx = np.unravel_index(int(np.argmax(power)), power.shape)
    if bool(mask[peak_idx]):
        peak_distance = 0.0
    elif np.any(mask):
        xg, yg = np.meshgrid(np.asarray(x, dtype=float), np.asarray(y, dtype=float), indexing="xy")
        peak_x = float(xg[peak_idx])
        peak_y = float(yg[peak_idx])
        peak_distance = float(np.min(np.sqrt((xg[mask] - peak_x) ** 2 + (yg[mask] - peak_y) ** 2)))
    else:
        peak_distance = float("nan")
    return {
        "rotor_mass_fraction": rotor_mass / total,
        "off_rotor_mass_fraction": 1.0 - rotor_mass / total,
        "displayed_area_fraction": displayed_area,
        "effective_area_fraction": effective_area,
        "peak_distance_to_rotor_m": peak_distance,
    }


def _mesh_for_map(grid, image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    image_shape = tuple(np.asarray(image).shape)
    canonical_shape = (len(grid.y), len(grid.x))
    if image_shape == canonical_shape:
        return np.meshgrid(np.asarray(grid.x, dtype=float), np.asarray(grid.y, dtype=float), indexing="xy")
    transposed_shape = (len(grid.x), len(grid.y))
    if image_shape == transposed_shape and transposed_shape != canonical_shape:
        return np.meshgrid(np.asarray(grid.x, dtype=float), np.asarray(grid.y, dtype=float), indexing="ij")
    raise ValueError(f"Map shape {image_shape} is incompatible with grid axes {(len(grid.x), len(grid.y))}")


def comparison_band_maps(
    center: float,
    indices: list[int],
    synthetic_model,
    adapted_model,
    dataset: dict,
    args,
    cfg,
    grid,
    distilled_model=None,
    unrolled_schedule: LearnedLowRankRefineSchedule | None = None,
) -> list[tuple[str, np.ndarray]]:
    """Return the method maps used for measured wind-turbine visual comparisons."""
    damas_dir = Path(args.damas_dir)
    bf_dr = torch.sum(dataset["bf_dr_maps"][indices], dim=0).detach().cpu().numpy()
    damas = load_damas_band(center, grid, damas_dir)
    if damas is None:
        damas = bf_dr.reshape(grid.shape)
    clean = band_traditional_map(dataset, indices, CLEAN_SC_COLUMN, args)
    sparse = band_traditional_map(dataset, indices, SPARSE_CF_COLUMN, args)
    sbl = band_traditional_map(dataset, indices, SBL_CF_COLUMN, args) if int(getattr(args, "sbl_cf_outer_iter", 0)) > 0 else None
    low_rank_cf = band_low_rank_cf_map(dataset, indices, args, cfg, grid) if int(getattr(args, "low_rank_cf_steps", 0)) > 0 else None
    synth = band_ml_map(synthetic_model, dataset, indices)
    adapted = band_ml_map(adapted_model, dataset, indices)
    images = [
        bf_dr.reshape(grid.shape),
        damas.reshape(grid.shape),
        clean.reshape(grid.shape),
        sparse.reshape(grid.shape),
    ]
    if sbl is not None:
        images.append(sbl.reshape(grid.shape))
    if low_rank_cf is not None:
        images.append(low_rank_cf.reshape(grid.shape))
    images.extend([synth.reshape(grid.shape), adapted.reshape(grid.shape)])
    if int(getattr(args, "distill_steps", 0)) > 0:
        if distilled_model is None:
            raise ValueError("distilled_model is required when distill_steps > 0")
        images.append(band_ml_map(distilled_model, dataset, indices).reshape(grid.shape))
    if int(getattr(args, "unrolled_refine_steps", 0)) > 0:
        if unrolled_schedule is None:
            raise ValueError("unrolled_schedule is required when unrolled_refine_steps > 0")
        images.append(band_ml_map(adapted_model, dataset, indices, args, cfg, grid, unrolled_schedule=unrolled_schedule).reshape(grid.shape))
    if int(args.refine_steps) > 0:
        images.append(band_ml_map(adapted_model, dataset, indices, args, cfg, grid, refine=True).reshape(grid.shape))
    return list(zip(figure_columns(args), images))


def map_plausibility_rows(
    bands: list[tuple[float, list[int]]],
    synthetic_model,
    adapted_model,
    dataset: dict,
    args,
    cfg,
    grid,
    distilled_model=None,
    unrolled_schedule: LearnedLowRankRefineSchedule | None = None,
) -> list[dict]:
    rotor_mask_np = rotor_support_mask_image(grid, cfg)
    rows = []
    for center, indices in bands:
        for method, image in comparison_band_maps(
            center,
            indices,
            synthetic_model,
            adapted_model,
            dataset,
            args,
            cfg,
            grid,
            distilled_model,
            unrolled_schedule,
        ):
            metrics = map_plausibility_metrics(
                image,
                rotor_mask_np,
                np.asarray(grid.x, dtype=float),
                np.asarray(grid.y, dtype=float),
                dynamic_range_db=float(args.dynamic_range_db),
            )
            rows.append({"center_hz": float(center), "method": method, **metrics})
    return rows


def summarize_map_plausibility_rows(rows: list[dict]) -> dict[str, dict]:
    grouped: dict[str, dict] = {}
    metrics = [
        "rotor_mass_fraction",
        "off_rotor_mass_fraction",
        "displayed_area_fraction",
        "effective_area_fraction",
        "peak_distance_to_rotor_m",
    ]
    for method in sorted({str(row["method"]) for row in rows}):
        mr = [row for row in rows if row["method"] == method]
        grouped[method] = {"n": len(mr)}
        for metric in metrics:
            values = np.asarray([row[metric] for row in mr], dtype=float)
            grouped[method][f"{metric}_mean"] = float(np.nanmean(values))
            grouped[method][f"{metric}_median"] = float(np.nanmedian(values))
    return grouped


def write_map_plausibility_metrics(path: Path, rows: list[dict]) -> None:
    fieldnames = [
        "center_hz",
        "method",
        "rotor_mass_fraction",
        "off_rotor_mass_fraction",
        "displayed_area_fraction",
        "effective_area_fraction",
        "peak_distance_to_rotor_m",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def save_comparison_panel(
    path: Path,
    bands: list[tuple[float, list[int]]],
    synthetic_model,
    adapted_model,
    dataset: dict,
    args,
    cfg,
    grid,
    distilled_model=None,
    unrolled_schedule: LearnedLowRankRefineSchedule | None = None,
) -> None:
    if not bands:
        raise ValueError("No requested bands found in measured dataset.")
    damas_dir = Path(args.damas_dir)
    columns = figure_columns(args)
    fig, axes = plt.subplots(len(bands), len(columns), figsize=(3.2 * len(columns), 2.35 * len(bands)), dpi=170, squeeze=False, constrained_layout=True)
    extent = [float(grid.x[0]), float(grid.x[-1]), float(grid.y[0]), float(grid.y[-1])]
    rx, ry = rotor_outline_xy(cfg)
    cmap = plt.get_cmap("magma").copy()
    cmap.set_bad(color="white")
    levels = peak_db_contour_levels(dynamic_range_db=float(args.dynamic_range_db))
    im = None
    for r, (center, indices) in enumerate(bands):
        for c, (title, image) in enumerate(
            comparison_band_maps(center, indices, synthetic_model, adapted_model, dataset, args, cfg, grid, distilled_model, unrolled_schedule)
        ):
            ax = axes[r, c]
            db = thresholded_peak_db_map(image, dynamic_range_db=float(args.dynamic_range_db))
            xg, yg = _mesh_for_map(grid, db)
            ax.set_facecolor("white")
            if np.ma.count(db) > 0:
                im = ax.contourf(xg, yg, db, levels=levels, cmap=cmap, vmin=-float(args.dynamic_range_db), vmax=0.0)
                ax.contour(xg, yg, db, levels=levels[::4], colors="#303030", linewidths=0.18, alpha=0.45)
            else:
                im = ax.imshow(db, origin="lower", extent=extent, aspect="equal", cmap=cmap, vmin=-float(args.dynamic_range_db), vmax=0.0)
            ax.plot(rx, ry, color="#6f6f6f", linewidth=0.75, alpha=0.9)
            if r == 0:
                ax.set_title(title, fontsize=8)
            if c == 0:
                ax.set_ylabel(f"{center:g} Hz", fontsize=8)
            ax.set_xticks([])
            ax.set_yticks([])
    assert im is not None
    cbar = fig.colorbar(im, ax=axes.ravel().tolist(), fraction=0.018, pad=0.01)
    cbar.set_label("dB re peak", fontsize=8)
    cbar.ax.tick_params(labelsize=7)
    fig.savefig(path)
    plt.close(fig)


def write_metrics(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["split", "sample_index", "frequency_hz", "method", "offdiag_csm_error", "full_csm_error"])
        writer.writeheader()
        writer.writerows(rows)


def save_residual_summary_figure(path: Path, grouped: dict[str, dict]) -> None:
    preferred_order = [
        "BF-DR",
        CLEAN_SC_COLUMN,
        SPARSE_CF_COLUMN,
        SBL_CF_COLUMN,
        LOW_RANK_CF_COLUMN,
        "Synthetic-only ML",
        "Real-adapted ML",
        DISTILLED_COLUMN,
        UNROLLED_COLUMN,
        REFINE_COLUMN,
    ]
    methods = [method for method in preferred_order if method in grouped]
    if not methods:
        raise ValueError("No held-out CSM metrics are available for residual summary figure.")

    means = np.array([float(grouped[method]["offdiag_csm_error_mean"]) for method in methods], dtype=float)
    colors = []
    for method in methods:
        if method == REFINE_COLUMN:
            colors.append("#59A14F")
        elif "ML" in method:
            colors.append("#F28E2B")
        elif method == SPARSE_CF_COLUMN:
            colors.append("#4C78A8")
        elif method == SBL_CF_COLUMN:
            colors.append("#B279A2")
        elif method == LOW_RANK_CF_COLUMN:
            colors.append("#72B7B2")
        else:
            colors.append("#8C8C8C")

    plt.rcParams.update(
        {
            "font.size": 8,
            "axes.labelsize": 8,
            "axes.titlesize": 9,
            "xtick.labelsize": 7,
            "ytick.labelsize": 8,
        }
    )
    fig, ax = plt.subplots(figsize=(5.8, 2.45), dpi=220)
    x = np.arange(len(methods))
    ax.bar(x, means, width=0.64, color=colors, edgecolor="#222222", linewidth=0.55, zorder=3)
    for xi, value in zip(x, means):
        ax.text(xi, value * 1.12, f"{value:.3f}", ha="center", va="bottom", fontsize=7)

    traditional = [method for method in ("BF-DR", CLEAN_SC_COLUMN, SPARSE_CF_COLUMN, SBL_CF_COLUMN, LOW_RANK_CF_COLUMN) if method in grouped]
    if traditional and REFINE_COLUMN in grouped:
        best_trad = min(traditional, key=lambda method: float(grouped[method]["offdiag_csm_error_mean"]))
        best_value = float(grouped[best_trad]["offdiag_csm_error_mean"])
        refined_value = float(grouped[REFINE_COLUMN]["offdiag_csm_error_mean"])
        ax.axhline(best_value, color="#333333", linestyle="--", linewidth=0.8, zorder=2)
        ax.text(
            len(methods) - 0.35,
            best_value * 1.05,
            f"best traditional: {best_trad}",
            ha="right",
            va="bottom",
            fontsize=7,
            color="#333333",
        )
        if refined_value > 0:
            gain = best_value / refined_value
            ax.text(
                methods.index(REFINE_COLUMN),
                refined_value * 0.72,
                f"{gain:.1f}x lower",
                ha="center",
                va="top",
                fontsize=7,
                color="#174A1E",
            )

    ax.set_yscale("log")
    ax.set_ylim(max(float(means.min()) * 0.35, 1e-3), min(max(float(means.max()) * 2.2, 1.2), 2.5))
    ax.set_ylabel("Held-out off-diagonal CSM residual")
    ax.set_title("Measured LabVIEW synthetic-to-real CSM consistency")
    ax.set_xticks(x)
    ax.set_xticklabels(methods, rotation=25, ha="right")
    ax.grid(axis="y", color="#D8D8D8", linewidth=0.6, which="both", zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout(pad=0.45)
    fig.savefig(path)
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--out", default="outputs/turbine_synthetic_to_real")
    parser.add_argument("--synthetic-checkpoint", type=Path, default=None)
    parser.add_argument("--real-adapted-checkpoint", type=Path, default=None)
    parser.add_argument("--centers", default="315,800,1000,1250,1600,2000")
    parser.add_argument("--selected-centers", default="315,1000,2000")
    parser.add_argument("--damas-dir", default="outputs/labview_pairwise_legacy_octave")
    parser.add_argument("--grid-nx", type=int, default=51)
    parser.add_argument("--grid-ny", type=int, default=51)
    parser.add_argument("--speed-of-sound", type=float, default=344.0)
    parser.add_argument("--steering-mode", choices=["generic", "legacy_green"], default="generic")
    parser.add_argument("--rank", type=int, default=12)
    parser.add_argument("--channels", type=int, default=32)
    parser.add_argument("--global-feature-channels", type=int, default=16)
    parser.add_argument("--eigenmap-channels", type=int, default=3)
    parser.add_argument("--eigenmap-mode", choices=["power", "complex"], default="power")
    parser.add_argument("--condition-mode", choices=["none", "frequency", "frequency_xy"], default="frequency_xy")
    parser.add_argument("--global-feature-mode", choices=["none", "csm_offdiag"], default="csm_offdiag")
    parser.add_argument("--gate-floor", type=float, default=0.20)
    parser.add_argument("--loss-matrix", choices=["offdiag", "full"], default="offdiag")
    parser.add_argument(
        "--train-scale-mode",
        choices=["nonnegative", "signed"],
        default="nonnegative",
        help="Scale fit used inside training losses; evaluation always reports nonnegative best-scale residuals.",
    )
    parser.add_argument("--synthetic-steps", type=int, default=600)
    parser.add_argument("--finetune-steps", type=int, default=300)
    parser.add_argument("--distill-steps", type=int, default=0)
    parser.add_argument("--distill-teacher-mode", choices=["structured_refine", "lowrank_cf"], default="structured_refine")
    parser.add_argument("--distill-low-rank-cf-steps", type=int, default=None)
    parser.add_argument("--distill-low-rank-cf-restarts", type=int, default=None)
    parser.add_argument("--distill-low-rank-cf-jitter", type=float, default=None)
    parser.add_argument("--distill-low-rank-cf-lr", type=float, default=None)
    parser.add_argument("--teacher-refine-steps", type=int, default=20)
    parser.add_argument("--synthetic-batch-size", type=int, default=4)
    parser.add_argument("--real-batch-size", type=int, default=8)
    parser.add_argument("--distill-batch-size", type=int, default=0)
    parser.add_argument("--synthetic-lr", type=float, default=2e-3)
    parser.add_argument("--finetune-lr", type=float, default=8e-4)
    parser.add_argument("--distill-lr", type=float, default=6e-4)
    parser.add_argument("--teacher-refine-lr", type=float, default=0.05)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--synthetic-map-weight", type=float, default=1.0)
    parser.add_argument("--synthetic-csm-weight", type=float, default=0.35)
    parser.add_argument("--real-csm-weight", type=float, default=1.0)
    parser.add_argument("--distill-map-weight", type=float, default=1.0)
    parser.add_argument("--distill-factor-weight", type=float, default=0.5)
    parser.add_argument("--distill-csm-weight", type=float, default=0.35)
    parser.add_argument("--distill-teacher-csm-weight", type=float, default=0.0)
    parser.add_argument("--rotor-weight", type=float, default=0.08)
    parser.add_argument("--sparsity-weight", type=float, default=0.015)
    parser.add_argument("--tv-weight", type=float, default=0.04)
    parser.add_argument("--synthetic-true-rank", type=int, default=2)
    parser.add_argument("--synthetic-noise", type=float, default=1e-3)
    parser.add_argument("--dynamic-range-db", type=float, default=12.0)
    parser.add_argument("--clean-sc-iter", type=int, default=12)
    parser.add_argument("--clean-sc-loop-gain", type=float, default=0.6)
    parser.add_argument("--clean-sc-remove-diagonal", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--sparse-cf-iter", type=int, default=40)
    parser.add_argument("--sparse-cf-sparsity", type=float, default=0.0)
    parser.add_argument("--sparse-cf-offdiag", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--sbl-cf-iter", type=int, default=30)
    parser.add_argument("--sbl-cf-outer-iter", type=int, default=0)
    parser.add_argument("--sbl-cf-sparsity", type=float, default=0.0)
    parser.add_argument("--sbl-cf-reweight-eps", type=float, default=0.02)
    parser.add_argument("--sbl-cf-offdiag", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--low-rank-cf-steps", type=int, default=0)
    parser.add_argument("--low-rank-cf-restarts", type=int, default=4)
    parser.add_argument("--low-rank-cf-jitter", type=float, default=0.2)
    parser.add_argument("--low-rank-cf-lr", type=float, default=0.05)
    parser.add_argument("--unrolled-refine-steps", type=int, default=0)
    parser.add_argument("--unrolled-train-steps", type=int, default=0)
    parser.add_argument("--unrolled-batch-size", type=int, default=0)
    parser.add_argument("--unrolled-refine-lr", type=float, default=0.05)
    parser.add_argument("--unrolled-train-lr", type=float, default=2e-2)
    parser.add_argument("--unrolled-optimizer", choices=["gd", "adam"], default="gd")
    parser.add_argument("--unrolled-adam-beta1", type=float, default=0.9)
    parser.add_argument("--unrolled-adam-beta2", type=float, default=0.999)
    parser.add_argument("--unrolled-adam-eps", type=float, default=1e-8)
    parser.add_argument("--unrolled-csm-weight", type=float, default=1.0)
    parser.add_argument("--unrolled-rotor-weight", type=float, default=1.0)
    parser.add_argument("--unrolled-sparsity-weight", type=float, default=0.03)
    parser.add_argument("--unrolled-tv-weight", type=float, default=0.02)
    parser.add_argument(
        "--unrolled-anchor-weight",
        type=float,
        default=0.0,
        help="Initial learned map-anchor weight; ignored when --unrolled-anchor-mode=none.",
    )
    parser.add_argument(
        "--unrolled-anchor-mode",
        choices=["none", "row", "band"],
        default="none",
        help="Explicit unrolled-map anchor contract; none preserves historical unanchored behavior.",
    )
    parser.add_argument("--refine-steps", type=int, default=0)
    parser.add_argument("--refine-restarts", type=int, default=1)
    parser.add_argument("--refine-jitter", type=float, default=0.0)
    parser.add_argument("--refine-lr", type=float, default=0.05)
    parser.add_argument("--refine-csm-weight", type=float, default=1.0)
    parser.add_argument("--refine-rotor-weight", type=float, default=1.0)
    parser.add_argument("--refine-sparsity-weight", type=float, default=0.03)
    parser.add_argument("--refine-tv-weight", type=float, default=0.02)
    parser.add_argument("--refine-anchor-weight", type=float, default=0.0)
    parser.add_argument("--refine-anchor-mode", choices=["none", "row", "band"], default="row")
    parser.add_argument(
        "--eval-train-metrics",
        action="store_true",
        help="Also evaluate lightweight train-split residuals for feed-forward generalization diagnostics.",
    )
    parser.add_argument(
        "--metrics-only",
        action="store_true",
        help="Write metrics and summary only; skip comparison and residual figures for stress runs.",
    )
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--val-stride", type=int, default=5)
    parser.add_argument(
        "--val-band-center",
        type=float,
        default=None,
        help="Hold out all rows from one requested legacy 1/3-octave center instead of using --val-stride.",
    )
    parser.add_argument("--seed", type=int, default=91)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)

    synthetic_checkpoint = None
    adapted_checkpoint = None
    if args.synthetic_checkpoint is None and args.real_adapted_checkpoint is not None:
        raise ValueError("--real-adapted-checkpoint requires --synthetic-checkpoint for the synthetic-only comparison")
    if args.synthetic_checkpoint is not None:
        synthetic_checkpoint = load_experiment_checkpoint(Path(args.synthetic_checkpoint))
        apply_checkpoint_model_config(args, synthetic_checkpoint)
        args.synthetic_steps = 0
        if args.real_adapted_checkpoint is not None:
            adapted_checkpoint = load_experiment_checkpoint(Path(args.real_adapted_checkpoint))
            args.finetune_steps = 0
        # Distillation is a separate post-adaptation stage, so keep a user-supplied
        # --distill-steps value even when synthetic and real-adapted checkpoints
        # are loaded instead of retrained.

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    cfg = WindTurbineExperimentConfig(scan_nx=int(args.grid_nx), scan_ny=int(args.grid_ny), speed_of_sound_m_s=float(args.speed_of_sound))
    mics, grid = build_wind_turbine_geometry(cfg)
    mic_t = torch.as_tensor(mics, dtype=torch.float32, device=device)
    grid_t = torch.as_tensor(grid.points, dtype=torch.float32, device=device)

    real_args = argparse.Namespace(
        input=args.input,
        grid_nx=args.grid_nx,
        grid_ny=args.grid_ny,
        speed_of_sound=args.speed_of_sound,
        steering_mode=args.steering_mode,
        sample_mode="legacy",
        centers=args.centers,
        max_samples=None,
        condition_mode=args.condition_mode,
        global_feature_mode=args.global_feature_mode,
        eigenmap_channels=args.eigenmap_channels,
        eigenmap_mode=args.eigenmap_mode,
    )
    real_dataset = build_dataset(real_args, device)
    if args.val_band_center is None:
        train_idx, held_out_idx = split_indices(len(real_dataset["row_meta"]), int(args.val_stride))
        split_mode = "stride"
    else:
        train_idx, held_out_idx = split_indices_leave_band_out(real_dataset["row_meta"], float(args.val_band_center))
        split_mode = "leave_band_out"

    if synthetic_checkpoint is None:
        synthetic_model, synthetic_history = train_synthetic_model(args, cfg, grid, mic_t, grid_t, device)
    else:
        synthetic_model = load_adapter_from_checkpoint(synthetic_checkpoint, args, cfg, grid, device)
        synthetic_history = {"loaded_checkpoint": str(args.synthetic_checkpoint)}
    torch.save({"model_state": synthetic_model.state_dict(), "args": vars(args)}, out / "synthetic_pretrained.pt")

    if adapted_checkpoint is None:
        adapted_model = make_adapter(args, cfg, grid, device)
        adapted_model.load_state_dict(synthetic_model.state_dict())
        finetune_history = finetune_real_model(adapted_model, real_dataset, train_idx, args, cfg, grid, device)
    else:
        adapted_model = load_adapter_from_checkpoint(adapted_checkpoint, args, cfg, grid, device)
        finetune_history = {"loaded_checkpoint": str(args.real_adapted_checkpoint)}
    torch.save({"model_state": adapted_model.state_dict(), "args": vars(args)}, out / "real_adapted.pt")

    distilled_model = None
    distill_history = None
    if int(args.distill_steps) > 0:
        distilled_model, distill_history = train_distilled_real_model(adapted_model, real_dataset, train_idx, args, cfg, grid, device)
        torch.save({"model_state": distilled_model.state_dict(), "args": vars(args)}, out / "distilled_real_adapted.pt")

    unrolled_schedule = None
    unrolled_history = None
    if int(args.unrolled_refine_steps) > 0:
        unrolled_schedule, unrolled_history = train_unrolled_refine_schedule(adapted_model, real_dataset, train_idx, args, cfg, grid, device)
        torch.save({"schedule_state": unrolled_schedule.state_dict(), "args": vars(args)}, out / "unrolled_refine_schedule.pt")

    metric_rows = []
    metric_rows.extend(evaluate_real_csm(synthetic_model, real_dataset, held_out_idx, "BF-DR", args, cfg, grid))
    metric_rows.extend(evaluate_real_csm(synthetic_model, real_dataset, held_out_idx, CLEAN_SC_COLUMN, args, cfg, grid))
    metric_rows.extend(evaluate_real_csm(synthetic_model, real_dataset, held_out_idx, SPARSE_CF_COLUMN, args, cfg, grid))
    if int(args.sbl_cf_outer_iter) > 0:
        metric_rows.extend(evaluate_real_csm(synthetic_model, real_dataset, held_out_idx, SBL_CF_COLUMN, args, cfg, grid))
    if int(args.low_rank_cf_steps) > 0:
        metric_rows.extend(evaluate_real_csm(synthetic_model, real_dataset, held_out_idx, LOW_RANK_CF_COLUMN, args, cfg, grid))
    metric_rows.extend(evaluate_real_csm(synthetic_model, real_dataset, held_out_idx, "Synthetic-only ML", args, cfg, grid))
    metric_rows.extend(evaluate_real_csm(adapted_model, real_dataset, held_out_idx, "Real-adapted ML", args, cfg, grid))
    if distilled_model is not None:
        metric_rows.extend(evaluate_real_csm(distilled_model, real_dataset, held_out_idx, DISTILLED_COLUMN, args, cfg, grid))
    if unrolled_schedule is not None:
        metric_rows.extend(evaluate_real_csm(adapted_model, real_dataset, held_out_idx, UNROLLED_COLUMN, args, cfg, grid, unrolled_schedule=unrolled_schedule))
    if int(args.refine_steps) > 0:
        metric_rows.extend(evaluate_real_csm(adapted_model, real_dataset, held_out_idx, REFINE_COLUMN, args, cfg, grid))
    if bool(args.eval_train_metrics):
        metric_rows.extend(evaluate_real_csm(synthetic_model, real_dataset, train_idx, "BF-DR", args, cfg, grid, split="train"))
        metric_rows.extend(evaluate_real_csm(synthetic_model, real_dataset, train_idx, "Synthetic-only ML", args, cfg, grid, split="train"))
        metric_rows.extend(evaluate_real_csm(adapted_model, real_dataset, train_idx, "Real-adapted ML", args, cfg, grid, split="train"))
    write_metrics(out / "metrics.csv", metric_rows)
    selected_bands = _selected_bands(real_dataset, args)

    grouped = summarize_metric_rows(metric_rows, split="held_out")
    train_grouped = summarize_metric_rows(metric_rows, split="train")
    map_plausibility_grouped = {}
    if not bool(args.metrics_only):
        all_bands = _comparison_bands(real_dataset, parse_centers(args.centers))
        map_rows = map_plausibility_rows(
            all_bands,
            synthetic_model,
            adapted_model,
            real_dataset,
            args,
            cfg,
            grid,
            distilled_model,
            unrolled_schedule,
        )
        write_map_plausibility_metrics(out / "map_plausibility_metrics.csv", map_rows)
        map_plausibility_grouped = summarize_map_plausibility_rows(map_rows)
        (out / "map_plausibility_summary.json").write_text(json.dumps(map_plausibility_grouped, indent=2), encoding="utf-8")
        save_comparison_panel(
            out / "figure6_selected_synthetic_to_real.png",
            selected_bands,
            synthetic_model,
            adapted_model,
            real_dataset,
            args,
            cfg,
            grid,
            distilled_model,
            unrolled_schedule,
        )
        save_comparison_panel(
            out / "figure6_synthetic_to_real.png",
            all_bands,
            synthetic_model,
            adapted_model,
            real_dataset,
            args,
            cfg,
            grid,
            distilled_model,
            unrolled_schedule,
        )
        save_residual_summary_figure(out / "figure6_residual_summary.png", grouped)
    artifacts = {
        "metrics_csv": "metrics.csv",
        "synthetic_checkpoint": "synthetic_pretrained.pt",
        "real_adapted_checkpoint": "real_adapted.pt",
    }
    if not bool(args.metrics_only):
        artifacts.update(
            {
                "map_plausibility_csv": "map_plausibility_metrics.csv",
                "map_plausibility_summary": "map_plausibility_summary.json",
                "selected_figure": "figure6_selected_synthetic_to_real.png",
                "figure6": "figure6_synthetic_to_real.png",
                "residual_summary_figure": "figure6_residual_summary.png",
            }
        )
    summary = {
        "method": "synthetic-to-real turbine ML adaptation",
        "input": str(args.input),
        "loaded_checkpoints": {
            "synthetic": None if args.synthetic_checkpoint is None else str(args.synthetic_checkpoint),
            "real_adapted": None if args.real_adapted_checkpoint is None else str(args.real_adapted_checkpoint),
        },
        "centers": parse_centers(args.centers),
        "steering_mode": args.steering_mode,
        "train_scale_mode": args.train_scale_mode,
        "synthetic_steps": int(args.synthetic_steps),
        "finetune_steps": int(args.finetune_steps),
        "distill_steps": int(args.distill_steps),
        "distill_teacher_mode": str(args.distill_teacher_mode),
        "distill_low_rank_cf_steps": None if args.distill_low_rank_cf_steps is None else int(args.distill_low_rank_cf_steps),
        "distill_low_rank_cf_restarts": None if args.distill_low_rank_cf_restarts is None else int(args.distill_low_rank_cf_restarts),
        "distill_low_rank_cf_jitter": None if args.distill_low_rank_cf_jitter is None else float(args.distill_low_rank_cf_jitter),
        "distill_low_rank_cf_lr": None if args.distill_low_rank_cf_lr is None else float(args.distill_low_rank_cf_lr),
        "teacher_refine_steps": int(args.teacher_refine_steps),
        "distill_factor_weight": float(args.distill_factor_weight),
        "distill_teacher_csm_weight": float(args.distill_teacher_csm_weight),
        "eval_train_metrics": bool(args.eval_train_metrics),
        "metrics_only": bool(args.metrics_only),
        "clean_sc_iter": int(args.clean_sc_iter),
        "clean_sc_loop_gain": float(args.clean_sc_loop_gain),
        "clean_sc_remove_diagonal": bool(args.clean_sc_remove_diagonal),
        "sparse_cf_iter": int(args.sparse_cf_iter),
        "sparse_cf_sparsity": float(args.sparse_cf_sparsity),
        "sparse_cf_offdiag": bool(args.sparse_cf_offdiag),
        "sbl_cf_iter": int(args.sbl_cf_iter),
        "sbl_cf_outer_iter": int(args.sbl_cf_outer_iter),
        "sbl_cf_sparsity": float(args.sbl_cf_sparsity),
        "sbl_cf_reweight_eps": float(args.sbl_cf_reweight_eps),
        "sbl_cf_offdiag": bool(args.sbl_cf_offdiag),
        "low_rank_cf_steps": int(args.low_rank_cf_steps),
        "low_rank_cf_restarts": int(args.low_rank_cf_restarts),
        "low_rank_cf_jitter": float(args.low_rank_cf_jitter),
        "low_rank_cf_lr": float(args.low_rank_cf_lr),
        "unrolled_refine_steps": int(args.unrolled_refine_steps),
        "unrolled_train_steps": int(args.unrolled_train_steps),
        "unrolled_batch_size": int(args.unrolled_batch_size),
        "unrolled_refine_lr": float(args.unrolled_refine_lr),
        "unrolled_train_lr": float(args.unrolled_train_lr),
        "unrolled_optimizer": str(args.unrolled_optimizer),
        "unrolled_adam_beta1": float(args.unrolled_adam_beta1),
        "unrolled_adam_beta2": float(args.unrolled_adam_beta2),
        "unrolled_adam_eps": float(args.unrolled_adam_eps),
        "unrolled_csm_weight": float(args.unrolled_csm_weight),
        "unrolled_rotor_weight": float(args.unrolled_rotor_weight),
        "unrolled_sparsity_weight": float(args.unrolled_sparsity_weight),
        "unrolled_tv_weight": float(args.unrolled_tv_weight),
        "unrolled_anchor_weight": float(args.unrolled_anchor_weight),
        "unrolled_anchor_contract": (
            "disabled"
            if (
                int(args.unrolled_refine_steps) <= 0
                or float(args.unrolled_anchor_weight) <= 0.0
                or unrolled_anchor_mode(args) == "none"
            )
            else "row_initializer"
            if unrolled_anchor_mode(args) == "row"
            else "band_aggregate"
        ),
        "refine_steps": int(args.refine_steps),
        "refine_restarts": int(args.refine_restarts),
        "refine_jitter": float(args.refine_jitter),
        "refine_lr": float(args.refine_lr),
        "refine_anchor_weight": float(args.refine_anchor_weight),
        "refine_anchor_mode": refine_anchor_mode(args),
        "unrolled_anchor_mode": unrolled_anchor_mode(args),
        "dynamic_range_db": float(args.dynamic_range_db),
        "map_display": "peak_relative_thresholded_contourf",
        "rank": int(args.rank),
        "channels": int(args.channels),
        "eigenmap_mode": args.eigenmap_mode,
        "n_real_samples": len(real_dataset["row_meta"]),
        "val_stride": int(args.val_stride),
        "val_band_center": None if args.val_band_center is None else float(args.val_band_center),
        "split_mode": split_mode,
        "splits": {
            "train": split_metadata(real_dataset["row_meta"], train_idx),
            "held_out": split_metadata(real_dataset["row_meta"], held_out_idx),
        },
        "synthetic_history": synthetic_history,
        "finetune_history": finetune_history,
        "distill_history": distill_history,
        "unrolled_history": unrolled_history,
        "held_out_metrics": grouped,
        "train_metrics": train_grouped,
        "map_plausibility_summary": map_plausibility_grouped,
        "figure6_columns": figure_columns(args),
        "selected_centers": [float(c) for c, _ in selected_bands],
        "artifacts": artifacts,
    }
    if distilled_model is not None:
        summary["artifacts"]["distilled_checkpoint"] = "distilled_real_adapted.pt"
    if unrolled_schedule is not None:
        summary["artifacts"]["unrolled_schedule_checkpoint"] = "unrolled_refine_schedule.pt"
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(out / "summary.json")


if __name__ == "__main__":
    main()
