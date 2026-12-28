#!/usr/bin/env python
"""Train an amortized low-rank coherent adapter on measured LabVIEW CSMs.

The measured spectra do not provide source-map labels. This script therefore
uses self-supervised CSM consistency: a shared CNN predicts a low-rank source
factor ``L`` from a measured BF/BF-DR map, and the loss compares
``C`` with ``H L L^H H^H`` on held-out measured frequency bins.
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
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from aero_loc_ml.forward import ForwardModelConfig, beamform, steering_matrix  # noqa: E402
from aero_loc_ml.io_real import load_real_data  # noqa: E402
from aero_loc_ml.legacy_octave import legacy_band_frequencies, legacy_frequency_indices, legacy_green_matrix  # noqa: E402
from aero_loc_ml.measured_adaptation import (  # noqa: E402
    MeasuredLowRankAdapter,
    best_scaled_csm_loss,
    normalize_positive_map,
)
from aero_loc_ml.measured_csm_fit import csm_from_diagonal_power, csm_from_low_rank  # noqa: E402
from aero_loc_ml.wind_turbine import WindTurbineExperimentConfig, build_wind_turbine_geometry, rotor_outline_xy  # noqa: E402


METHOD_ORDER = ("BF-diag", "BF-DR-diag", "Adapted-LowRank-Net", "Random+Refine", "Adapted+Refine")


def parse_centers(text: str) -> list[float]:
    return [float(x) for x in text.replace(";", ",").split(",") if x.strip()]


def _offdiag(C: torch.Tensor) -> torch.Tensor:
    out = C.clone()
    idx = torch.arange(out.shape[-1], device=out.device)
    out[..., idx, idx] = 0.0
    return out


def _band_key(center_hz: float | None) -> str:
    if center_hz is None:
        return "all"
    return f"{int(center_hz) if abs(center_hz - int(center_hz)) < 1e-6 else center_hz:g}Hz"


def select_frequency_rows(
    freqs: np.ndarray,
    *,
    sample_mode: str,
    centers: list[float],
) -> list[dict]:
    """Return measured frequency rows used as self-supervised samples."""
    if sample_mode == "all":
        return [
            {
                "freq_idx": int(i),
                "frequency_hz": float(f),
                "center_hz": None,
                "nominal_hz": float(f),
            }
            for i, f in enumerate(np.asarray(freqs, dtype=np.float64).ravel())
        ]

    rows_by_idx: dict[int, dict] = {}
    f = np.asarray(freqs, dtype=np.float64).ravel()
    for center in centers:
        nominal = legacy_band_frequencies(center)
        idx = legacy_frequency_indices(f, nominal)
        for nominal_hz, row_idx in zip(nominal, idx):
            row = rows_by_idx.setdefault(
                int(row_idx),
                {
                    "freq_idx": int(row_idx),
                    "frequency_hz": float(f[int(row_idx)]),
                    "center_hz": float(center),
                    "nominal_hz": float(nominal_hz),
                    "centers_hz": [],
                },
            )
            row["centers_hz"].append(float(center))
    return [rows_by_idx[k] for k in sorted(rows_by_idx)]


def split_indices(n_samples: int, val_stride: int) -> tuple[list[int], list[int]]:
    if n_samples < 2:
        raise ValueError("At least two measured CSM samples are required for a held-out split.")
    stride = max(2, int(val_stride))
    held_out = [i for i in range(n_samples) if (i + 1) % stride == 0]
    if not held_out:
        held_out = [n_samples - 1]
    train = [i for i in range(n_samples) if i not in set(held_out)]
    if not train:
        train = [i for i in range(n_samples - 1)]
        held_out = [n_samples - 1]
    return train, held_out


def make_loss_matrix(C: torch.Tensor, mode: str) -> torch.Tensor:
    if mode == "full":
        return C
    if mode == "offdiag":
        return _offdiag(C)
    raise ValueError(f"Unsupported loss matrix mode: {mode}")


def build_condition_maps(row_meta: list[dict], grid, mode: str, device: torch.device) -> torch.Tensor | None:
    """Build per-sample condition maps for frequency and scan-plane location."""
    if mode == "none":
        return None
    n_samples = len(row_meta)
    n_grid = grid.n_points
    features: list[np.ndarray] = []
    if "frequency" in mode:
        logf = np.log10(np.maximum([float(row["frequency_hz"]) for row in row_meta], 1e-6))
        logf = (logf - float(np.mean(logf))) / max(float(np.std(logf)), 1e-6)
        features.append(np.repeat(logf[:, None], n_grid, axis=1))
    if "xy" in mode:
        x = grid.points[:, 0]
        y = grid.points[:, 1]
        x = (x - float(np.mean(x))) / max(0.5 * float(np.ptp(x)), 1e-6)
        y = (y - float(np.mean(y))) / max(0.5 * float(np.ptp(y)), 1e-6)
        features.append(np.repeat(x[None, :], n_samples, axis=0))
        features.append(np.repeat(y[None, :], n_samples, axis=0))
    if not features:
        raise ValueError(f"Unsupported condition mode: {mode}")
    arr = np.stack(features, axis=1).astype(np.float32)
    return torch.as_tensor(arr, dtype=torch.float32, device=device)


def build_global_features(Cs: torch.Tensor, mode: str) -> torch.Tensor | None:
    """Return normalized CSM-level features consumed by the global encoder."""
    if mode == "none":
        return None
    if mode != "csm_offdiag":
        raise ValueError(f"Unsupported global feature mode: {mode}")
    C = _offdiag(Cs)
    flat = torch.cat([C.real.flatten(start_dim=1), C.imag.flatten(start_dim=1)], dim=1)
    return flat / torch.linalg.norm(flat, dim=1, keepdim=True).clamp_min(1e-12)


def eigenmap_feature_multiplier(feature_mode: str) -> int:
    if feature_mode == "power":
        return 1
    if feature_mode == "complex":
        return 3
    raise ValueError(f"Unsupported eigenmap feature mode: {feature_mode}")


def _canonicalize_projected_mode(z: torch.Tensor) -> torch.Tensor:
    peak = int(torch.argmax(torch.abs(z)).item())
    phase = torch.angle(z[peak])
    return z * torch.exp((-1j * phase).to(z.dtype))


def coherent_eigenmaps(C: torch.Tensor, H: torch.Tensor, n_modes: int, feature_mode: str = "power") -> torch.Tensor | None:
    """Project dominant measured CSM eigenvectors onto the scan grid."""
    if n_modes <= 0:
        return None
    multiplier = eigenmap_feature_multiplier(feature_mode)
    C_h = 0.5 * (C + C.conj().transpose(-1, -2))
    evals, evecs = torch.linalg.eigh(C_h)
    order = torch.argsort(evals.real, descending=True)[: int(n_modes)]
    maps = []
    for idx in order:
        u = evecs[:, idx]
        weight = evals[idx].real.clamp_min(0.0)
        z = torch.sqrt(weight).to(H.dtype) * (H.conj().transpose(0, 1) @ u)
        z = _canonicalize_projected_mode(z)
        mode_map = torch.abs(z) ** 2
        maps.append(normalize_positive_map(mode_map.float()[None, :])[0])
        if feature_mode == "complex":
            scale = torch.max(torch.abs(z)).real.clamp_min(1e-12)
            maps.append((z.real / scale).float())
            maps.append((z.imag / scale).float())
    while len(maps) < int(n_modes) * multiplier:
        maps.append(torch.zeros(H.shape[1], dtype=torch.float32, device=H.device))
    return torch.stack(maps, dim=0)


def build_dataset(args, device: torch.device) -> dict:
    cfg = WindTurbineExperimentConfig(
        scan_nx=int(args.grid_nx),
        scan_ny=int(args.grid_ny),
        speed_of_sound_m_s=float(args.speed_of_sound),
    )
    default_mics, grid = build_wind_turbine_geometry(cfg)
    data = load_real_data(args.input, n_mics=cfg.n_mics)
    if data.kind != "csm" or data.csm is None or data.freqs is None:
        raise ValueError("train_measured_csm_adaptation expects a .npz CSM artifact with `csm` and `freqs`.")

    mic_positions = data.mic_positions if data.mic_positions is not None else default_mics
    mic_t = torch.as_tensor(mic_positions, dtype=torch.float32, device=device)
    grid_t = torch.as_tensor(grid.points, dtype=torch.float32, device=device)
    row_meta = select_frequency_rows(
        data.freqs,
        sample_mode=args.sample_mode,
        centers=parse_centers(args.centers),
    )
    if args.max_samples is not None:
        row_meta = row_meta[: int(args.max_samples)]
    if len(row_meta) < 2:
        raise ValueError("Frequency-row selection produced fewer than two samples.")
    condition_maps = build_condition_maps(row_meta, grid, args.condition_mode, device)

    Cs, Hs, bf_maps, bf_dr_maps, inputs, eigenmaps = [], [], [], [], [], []
    for row in row_meta:
        frequency_hz = float(row["frequency_hz"])
        C = torch.as_tensor(data.csm[int(row["freq_idx"])], dtype=torch.complex64, device=device)
        if getattr(args, "steering_mode", "generic") == "legacy_green":
            H = torch.as_tensor(legacy_green_matrix(frequency_hz, cfg), dtype=torch.complex64, device=device)
        else:
            H = steering_matrix(
                mic_t,
                grid_t,
                ForwardModelConfig(
                    frequency_hz=frequency_hz,
                    speed_of_sound=float(args.speed_of_sound),
                    normalize_columns=True,
                    include_spherical_spreading=True,
                ),
            )
        y_bf = beamform(C, H, remove_diagonal=False).float()
        y_bf_dr = beamform(C, H, remove_diagonal=True).float()
        condition = y_bf_dr if torch.sum(y_bf_dr) > 0 else y_bf
        Cs.append(C)
        Hs.append(H)
        bf_maps.append(y_bf)
        bf_dr_maps.append(y_bf_dr)
        inputs.append(normalize_positive_map(condition[None, :])[0].float())
        if int(args.eigenmap_channels) > 0:
            eigenmaps.append(
                coherent_eigenmaps(C, H, int(args.eigenmap_channels), feature_mode=getattr(args, "eigenmap_mode", "power"))
            )

    Cs_t = torch.stack(Cs, dim=0)
    Hs_t = torch.stack(Hs, dim=0)
    bf_t = torch.stack(bf_maps, dim=0)
    bf_dr_t = torch.stack(bf_dr_maps, dim=0)
    inputs_t = torch.stack(inputs, dim=0)
    global_features = build_global_features(Cs_t, args.global_feature_mode)
    if eigenmaps:
        eigen_t = torch.stack(eigenmaps, dim=0)
        condition_maps = eigen_t if condition_maps is None else torch.cat([condition_maps, eigen_t], dim=1)

    return {
        "cfg": cfg,
        "grid": grid,
        "row_meta": row_meta,
        "Cs": Cs_t,
        "Hs": Hs_t,
        "bf_maps": bf_t,
        "bf_dr_maps": bf_dr_t,
        "inputs": inputs_t,
        "condition_maps": condition_maps,
        "global_features": global_features,
        "freq_min_hz": float(np.min(data.freqs)),
        "freq_max_hz": float(np.max(data.freqs)),
    }


def csm_predictions_from_model(
    model: MeasuredLowRankAdapter,
    Hs: torch.Tensor,
    inputs: torch.Tensor,
    condition_maps: torch.Tensor | None = None,
    global_features: torch.Tensor | None = None,
) -> torch.Tensor:
    Ls = model(inputs, condition_maps, global_features)
    return torch.stack([csm_from_low_rank(H, L) for H, L in zip(Hs, Ls)], dim=0)


def batch_csm_loss(Cs: torch.Tensor, C_hats: torch.Tensor, *, matrix_mode: str) -> torch.Tensor:
    losses = [
        best_scaled_csm_loss(make_loss_matrix(C, matrix_mode), make_loss_matrix(C_hat, matrix_mode))
        for C, C_hat in zip(Cs, C_hats)
    ]
    return torch.stack(losses).mean()


def refine_low_rank_from_init(
    C: torch.Tensor,
    H: torch.Tensor,
    L0: torch.Tensor,
    *,
    steps: int,
    lr: float,
    matrix_mode: str,
) -> torch.Tensor:
    """Run a few test-time physics steps starting from the learned factor."""
    if steps <= 0:
        return L0.detach()
    params = torch.nn.Parameter(torch.stack([L0.real.detach().clone(), L0.imag.detach().clone()], dim=-1))
    opt = optim.Adam([params], lr=float(lr))
    target = make_loss_matrix(C, matrix_mode)
    for _ in range(int(steps)):
        opt.zero_grad(set_to_none=True)
        L = torch.complex(params[..., 0], params[..., 1]).to(H.dtype)
        C_hat = csm_from_low_rank(H, L)
        loss = best_scaled_csm_loss(target, make_loss_matrix(C_hat, matrix_mode))
        loss.backward()
        opt.step()
    return torch.complex(params[..., 0], params[..., 1]).detach().to(H.dtype)


def random_low_rank_init(C: torch.Tensor, H: torch.Tensor, rank: int, seed: int) -> torch.Tensor:
    """Deterministic random low-rank initializer for refinement controls."""
    generator = torch.Generator(device=H.device)
    generator.manual_seed(int(seed))
    n_grid = H.shape[1]
    trace_scale = torch.trace(C).real.clamp_min(1e-12)
    init_scale = torch.sqrt(trace_scale / max(float(rank * C.shape[0]), 1.0))
    real = torch.randn(n_grid, int(rank), generator=generator, device=H.device, dtype=torch.float32) * float(init_scale) * 0.05
    imag = torch.randn(n_grid, int(rank), generator=generator, device=H.device, dtype=torch.float32) * float(init_scale) * 0.05
    return torch.complex(real, imag).to(H.dtype)


def normalized_power_for_regularization(Ls: torch.Tensor, grid_shape: tuple[int, int]) -> torch.Tensor:
    power = torch.sum(torch.abs(Ls) ** 2, dim=-1).real
    return normalize_positive_map(power).reshape(-1, *grid_shape)


def tv_loss(power_images: torch.Tensor) -> torch.Tensor:
    return torch.mean(torch.abs(power_images[:, 1:, :] - power_images[:, :-1, :])) + torch.mean(
        torch.abs(power_images[:, :, 1:] - power_images[:, :, :-1])
    )


def train_model(dataset: dict, train_idx: list[int], args, device: torch.device) -> tuple[MeasuredLowRankAdapter, list[float]]:
    torch.manual_seed(int(args.seed))
    n_condition_channels = 0 if dataset["condition_maps"] is None else int(dataset["condition_maps"].shape[1])
    global_feature_dim = 0 if dataset["global_features"] is None else int(dataset["global_features"].shape[1])
    model = MeasuredLowRankAdapter(
        dataset["grid"].shape,
        rank=int(args.rank),
        channels=int(args.channels),
        n_condition_channels=n_condition_channels,
        global_feature_dim=global_feature_dim,
        global_feature_channels=int(args.global_feature_channels),
        gate_floor=float(args.gate_floor),
    ).to(device)
    opt = optim.AdamW(model.parameters(), lr=float(args.lr), weight_decay=float(args.weight_decay))
    rng = np.random.default_rng(int(args.seed))
    losses: list[float] = []
    train_idx_np = np.asarray(train_idx, dtype=np.int64)
    batch_size = min(int(args.batch_size), len(train_idx))

    for _ in range(int(args.steps)):
        choice = rng.choice(train_idx_np, size=batch_size, replace=len(train_idx_np) < batch_size)
        choice_t = torch.as_tensor(choice, dtype=torch.long, device=device)
        inputs = dataset["inputs"].index_select(0, choice_t)
        Hs = dataset["Hs"].index_select(0, choice_t)
        Cs = dataset["Cs"].index_select(0, choice_t)
        cond = None if dataset["condition_maps"] is None else dataset["condition_maps"].index_select(0, choice_t)
        glob = None if dataset["global_features"] is None else dataset["global_features"].index_select(0, choice_t)
        Ls = model(inputs, cond, glob)
        C_hats = torch.stack([csm_from_low_rank(H, L) for H, L in zip(Hs, Ls)], dim=0)
        loss = batch_csm_loss(Cs, C_hats, matrix_mode=args.loss_matrix)
        if args.tv_weight:
            loss = loss + float(args.tv_weight) * tv_loss(normalized_power_for_regularization(Ls, dataset["grid"].shape))
        if args.sparsity_weight:
            power_n = normalize_positive_map(torch.sum(torch.abs(Ls) ** 2, dim=-1).real)
            loss = loss + float(args.sparsity_weight) * torch.mean(torch.sqrt(power_n + 1e-12))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), float(args.grad_clip))
        opt.step()
        losses.append(float(loss.detach().cpu()))
    return model, losses


def method_csm(method: str, H: torch.Tensor, maps: dict[str, torch.Tensor], L: torch.Tensor | None) -> torch.Tensor:
    if method == "BF-diag":
        return csm_from_diagonal_power(H, maps["bf"])
    if method == "BF-DR-diag":
        return csm_from_diagonal_power(H, maps["bf_dr"])
    if method in {"Adapted-LowRank-Net", "Random+Refine", "Adapted+Refine"}:
        if L is None:
            raise ValueError(f"{method} requires a predicted L")
        return csm_from_low_rank(H, L)
    raise ValueError(f"Unknown method: {method}")


def evaluate_model(model: MeasuredLowRankAdapter, dataset: dict, indices: list[int], split_name: str, args) -> list[dict]:
    rows: list[dict] = []
    model.eval()
    cond = None if dataset["condition_maps"] is None else dataset["condition_maps"][indices]
    glob = None if dataset["global_features"] is None else dataset["global_features"][indices]
    with torch.no_grad():
        Ls = model(dataset["inputs"][indices], cond, glob)
    include_refine = int(args.refine_steps) > 0 and args.refine_eval_split in {split_name, "all"}
    for local_i, sample_i in enumerate(indices):
        C = dataset["Cs"][sample_i]
        H = dataset["Hs"][sample_i]
        maps = {"bf": dataset["bf_maps"][sample_i], "bf_dr": dataset["bf_dr_maps"][sample_i]}
        meta = dataset["row_meta"][sample_i]
        method_factors = {"Adapted-LowRank-Net": Ls[local_i]}
        if include_refine:
            L_random = random_low_rank_init(C, H, int(args.rank), int(args.seed) + 50_000 + int(sample_i))
            method_factors["Random+Refine"] = refine_low_rank_from_init(
                C,
                H,
                L_random,
                steps=int(args.refine_steps),
                lr=float(args.refine_lr),
                matrix_mode=args.loss_matrix,
            )
            method_factors["Adapted+Refine"] = refine_low_rank_from_init(
                C,
                H,
                Ls[local_i],
                steps=int(args.refine_steps),
                lr=float(args.refine_lr),
                matrix_mode=args.loss_matrix,
            )
        active_methods = ["BF-diag", "BF-DR-diag", "Adapted-LowRank-Net"]
        if include_refine:
            active_methods.append("Random+Refine")
            active_methods.append("Adapted+Refine")
        for method in active_methods:
            L = method_factors.get(method)
            C_hat = method_csm(method, H, maps, L)
            rows.append(
                {
                    "split": split_name,
                    "sample_index": sample_i,
                    "freq_idx": int(meta["freq_idx"]),
                    "frequency_hz": float(meta["frequency_hz"]),
                    "center_hz": meta["center_hz"],
                    "method": method,
                    "offdiag_csm_error": float(
                        best_scaled_csm_loss(make_loss_matrix(C, "offdiag"), make_loss_matrix(C_hat, "offdiag")).detach().cpu()
                    ),
                    "full_csm_error": float(best_scaled_csm_loss(C, C_hat).detach().cpu()),
                }
            )
    return rows


def summarize_rows(rows: list[dict]) -> dict:
    out: dict = {}
    for split in sorted({row["split"] for row in rows}):
        out[split] = {}
        for method in METHOD_ORDER:
            mr = [row for row in rows if row["split"] == split and row["method"] == method]
            if not mr:
                continue
            out[split][method] = {
                "n": len(mr),
                "offdiag_csm_error_mean": float(np.mean([row["offdiag_csm_error"] for row in mr])),
                "full_csm_error_mean": float(np.mean([row["full_csm_error"] for row in mr])),
            }
    return out


def write_metrics_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        fieldnames = ["split", "sample_index", "freq_idx", "frequency_hz", "center_hz", "method", "offdiag_csm_error", "full_csm_error"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_metrics_tex(path: Path, metrics_by_split: dict) -> None:
    lines = [
        r"\begin{tabular}{llrr}",
        r"\toprule",
        r"Split & Method & off-diag CSM err. $\downarrow$ & full CSM err. $\downarrow$ \\",
        r"\midrule",
    ]
    for split in ("train", "held_out"):
        if split not in metrics_by_split:
            continue
        best = min(metrics_by_split[split], key=lambda m: metrics_by_split[split][m]["offdiag_csm_error_mean"])
        for method in METHOD_ORDER:
            if method not in metrics_by_split[split]:
                continue
            display = r"\textbf{" + method + "}" if method == best else method
            stats = metrics_by_split[split][method]
            split_display = split.replace("_", r"\_")
            lines.append(
                f"{split_display} & {display} & {stats['offdiag_csm_error_mean']:.3f} & {stats['full_csm_error_mean']:.3f} \\\\"
            )
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def to_db_relative(values: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    peak = float(np.max(arr)) if arr.size else 0.0
    return 10.0 * np.log10(np.maximum(arr, 0.0) / max(peak, eps) + eps)


def save_panel(path: Path, model: MeasuredLowRankAdapter, dataset: dict, held_out_idx: list[int], dynamic_range_db: float, max_rows: int, args) -> None:
    grid = dataset["grid"]
    cfg = dataset["cfg"]
    rows = held_out_idx[: max(1, min(int(max_rows), len(held_out_idx)))]
    n_cols = 3 if int(args.refine_steps) > 0 else 2
    fig, axes = plt.subplots(len(rows), n_cols, figsize=(3.7 * n_cols, 2.65 * len(rows)), dpi=170, squeeze=False, constrained_layout=True)
    extent = [float(grid.x[0]), float(grid.x[-1]), float(grid.y[0]), float(grid.y[-1])]
    rx, ry = rotor_outline_xy(cfg)
    model.eval()
    cond = None if dataset["condition_maps"] is None else dataset["condition_maps"][rows]
    glob = None if dataset["global_features"] is None else dataset["global_features"][rows]
    with torch.no_grad():
        Ls = model(dataset["inputs"][rows], cond, glob)
        powers = torch.sum(torch.abs(Ls) ** 2, dim=-1).real.detach().cpu().numpy()
    bf_dr = dataset["bf_dr_maps"][rows].detach().cpu().numpy()
    for r, sample_i in enumerate(rows):
        meta = dataset["row_meta"][sample_i]
        images = [bf_dr[r].reshape(grid.shape), powers[r].reshape(grid.shape)]
        titles = [f"BF-DR input | {meta['frequency_hz']:.0f} Hz", "Adapted LowRank-Net"]
        if int(args.refine_steps) > 0:
            L_refined = refine_low_rank_from_init(
                dataset["Cs"][sample_i],
                dataset["Hs"][sample_i],
                Ls[r],
                steps=int(args.refine_steps),
                lr=float(args.refine_lr),
                matrix_mode=args.loss_matrix,
            )
            refined_power = torch.sum(torch.abs(L_refined) ** 2, dim=-1).real.detach().cpu().numpy()
            images.append(refined_power.reshape(grid.shape))
            titles.append("Adapted+Refine")
        for c, (image, title) in enumerate(zip(images, titles)):
            db = to_db_relative(image)
            ax = axes[r, c]
            im = ax.imshow(db, origin="lower", extent=extent, aspect="equal", cmap="magma", vmin=-float(dynamic_range_db), vmax=0.0)
            ax.plot(rx, ry, color="white", linewidth=0.8, alpha=0.9)
            ax.set_title(title, fontsize=8)
            ax.set_xticks([])
            ax.set_yticks([])
    cbar = fig.colorbar(im, ax=axes.ravel().tolist(), fraction=0.025, pad=0.01)
    cbar.set_label("dB re peak", fontsize=8)
    cbar.ax.tick_params(labelsize=7)
    fig.savefig(path)
    plt.close(fig)


def _row_matches_center(row: dict, center: float) -> bool:
    if row.get("center_hz") is not None and np.isclose(float(row["center_hz"]), float(center)):
        return True
    return any(np.isclose(float(c), float(center)) for c in row.get("centers_hz", []))


def save_band_panel(path: Path, model: MeasuredLowRankAdapter, dataset: dict, dynamic_range_db: float, args) -> None:
    """Save all requested legacy bands with BF-DR and learned adaptation maps."""
    grid = dataset["grid"]
    cfg = dataset["cfg"]
    centers = parse_centers(args.centers)
    band_indices = [
        (center, [i for i, row in enumerate(dataset["row_meta"]) if _row_matches_center(row, center)])
        for center in centers
    ]
    band_indices = [(center, idx) for center, idx in band_indices if idx]
    if not band_indices:
        return

    n_cols = 3 if int(args.refine_steps) > 0 else 2
    fig, axes = plt.subplots(
        len(band_indices),
        n_cols,
        figsize=(3.45 * n_cols, 2.35 * len(band_indices)),
        dpi=170,
        squeeze=False,
        constrained_layout=True,
    )
    extent = [float(grid.x[0]), float(grid.x[-1]), float(grid.y[0]), float(grid.y[-1])]
    rx, ry = rotor_outline_xy(cfg)
    model.eval()
    im = None
    for r, (center, indices) in enumerate(band_indices):
        cond = None if dataset["condition_maps"] is None else dataset["condition_maps"][indices]
        glob = None if dataset["global_features"] is None else dataset["global_features"][indices]
        with torch.no_grad():
            Ls = model(dataset["inputs"][indices], cond, glob)
            adapted_stack = torch.sum(torch.abs(Ls) ** 2, dim=-1).real
        bf_dr_sum = torch.sum(dataset["bf_dr_maps"][indices], dim=0).detach().cpu().numpy()
        adapted_sum = torch.sum(adapted_stack, dim=0).detach().cpu().numpy()
        images = [bf_dr_sum.reshape(grid.shape), adapted_sum.reshape(grid.shape)]
        titles = ["BF-DR", "Adapted LowRank-Net"]

        if int(args.refine_steps) > 0:
            refined_maps = []
            for local_i, sample_i in enumerate(indices):
                L_refined = refine_low_rank_from_init(
                    dataset["Cs"][sample_i],
                    dataset["Hs"][sample_i],
                    Ls[local_i],
                    steps=int(args.refine_steps),
                    lr=float(args.refine_lr),
                    matrix_mode=args.loss_matrix,
                )
                refined_maps.append(torch.sum(torch.abs(L_refined) ** 2, dim=-1).real.detach())
            refined_sum = torch.sum(torch.stack(refined_maps, dim=0), dim=0).cpu().numpy()
            images.append(refined_sum.reshape(grid.shape))
            titles.append("Adapted+Refine")

        for c, (image, title) in enumerate(zip(images, titles)):
            ax = axes[r, c]
            db = to_db_relative(image)
            im = ax.imshow(db, origin="lower", extent=extent, aspect="equal", cmap="magma", vmin=-float(dynamic_range_db), vmax=0.0)
            ax.plot(rx, ry, color="white", linewidth=0.8, alpha=0.9)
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


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="PSD CSM .npz produced by convert_labview_pairwise_spectra.py")
    parser.add_argument("--out", default="outputs/measured_csm_adaptation")
    parser.add_argument("--sample-mode", choices=["legacy", "all"], default="legacy")
    parser.add_argument("--centers", default="315,800,1000,1250,1600,2000")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--val-stride", type=int, default=5)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--channels", type=int, default=24)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--tv-weight", type=float, default=0.0)
    parser.add_argument("--sparsity-weight", type=float, default=0.0)
    parser.add_argument("--loss-matrix", choices=["offdiag", "full"], default="offdiag")
    parser.add_argument("--condition-mode", choices=["none", "frequency", "frequency_xy"], default="frequency_xy")
    parser.add_argument("--global-feature-mode", choices=["none", "csm_offdiag"], default="csm_offdiag")
    parser.add_argument("--global-feature-channels", type=int, default=16)
    parser.add_argument("--eigenmap-channels", type=int, default=3)
    parser.add_argument("--eigenmap-mode", choices=["power", "complex"], default="power")
    parser.add_argument("--gate-floor", type=float, default=0.20)
    parser.add_argument("--refine-steps", type=int, default=0)
    parser.add_argument("--refine-lr", type=float, default=0.05)
    parser.add_argument("--refine-eval-split", choices=["held_out", "train", "all"], default="held_out")
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--grid-nx", type=int, default=51)
    parser.add_argument("--grid-ny", type=int, default=51)
    parser.add_argument("--speed-of-sound", type=float, default=344.0)
    parser.add_argument("--steering-mode", choices=["generic", "legacy_green"], default="generic")
    parser.add_argument("--dynamic-range-db", type=float, default=12.0)
    parser.add_argument("--panel-rows", type=int, default=4)
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)

    device = torch.device(args.device)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    dataset = build_dataset(args, device)
    train_idx, held_out_idx = split_indices(len(dataset["row_meta"]), int(args.val_stride))
    model, losses = train_model(dataset, train_idx, args, device)

    rows = evaluate_model(model, dataset, train_idx, "train", args)
    rows.extend(evaluate_model(model, dataset, held_out_idx, "held_out", args))
    metrics_by_split = summarize_rows(rows)

    write_metrics_csv(out / "metrics.csv", rows)
    write_metrics_tex(out / "metrics.tex", metrics_by_split)
    save_panel(out / "adapted_panel.png", model, dataset, held_out_idx, float(args.dynamic_range_db), int(args.panel_rows), args)
    save_band_panel(out / "adapted_bands_panel.png", model, dataset, float(args.dynamic_range_db), args)
    torch.save(
        {
            "model_state": model.state_dict(),
            "grid_shape": dataset["grid"].shape,
            "rank": int(args.rank),
            "channels": int(args.channels),
            "n_condition_channels": 0 if dataset["condition_maps"] is None else int(dataset["condition_maps"].shape[1]),
            "condition_mode": args.condition_mode,
            "global_feature_dim": 0 if dataset["global_features"] is None else int(dataset["global_features"].shape[1]),
            "global_feature_mode": args.global_feature_mode,
            "global_feature_channels": int(args.global_feature_channels),
            "eigenmap_channels": int(args.eigenmap_channels),
            "eigenmap_mode": args.eigenmap_mode,
            "gate_floor": float(args.gate_floor),
            "refine_steps": int(args.refine_steps),
            "refine_lr": float(args.refine_lr),
            "refine_eval_split": args.refine_eval_split,
            "args": vars(args),
            "metrics_by_split": metrics_by_split,
        },
        out / "measured_lowrank_adapter.pt",
    )

    summary = {
        "method": "amortized measured low-rank CSM adaptation",
        "input": str(args.input),
        "sample_mode": args.sample_mode,
        "steering_mode": args.steering_mode,
        "centers": parse_centers(args.centers),
        "loss_matrix": args.loss_matrix,
        "condition_mode": args.condition_mode,
        "global_feature_mode": args.global_feature_mode,
        "global_feature_channels": int(args.global_feature_channels),
        "eigenmap_channels": int(args.eigenmap_channels),
        "eigenmap_mode": args.eigenmap_mode,
        "gate_floor": float(args.gate_floor),
        "refine_steps": int(args.refine_steps),
        "refine_lr": float(args.refine_lr),
        "refine_eval_split": args.refine_eval_split,
        "rank": int(args.rank),
        "channels": int(args.channels),
        "steps": int(args.steps),
        "batch_size": int(args.batch_size),
        "lr": float(args.lr),
        "n_samples": len(dataset["row_meta"]),
        "frequency_min_hz": dataset["freq_min_hz"],
        "frequency_max_hz": dataset["freq_max_hz"],
        "splits": {
            "train": {"n": len(train_idx), "indices": train_idx},
            "held_out": {"n": len(held_out_idx), "indices": held_out_idx},
        },
        "loss_history": {"first": losses[0] if losses else None, "last": losses[-1] if losses else None},
        "metrics_by_split": metrics_by_split,
        "artifacts": {
            "metrics_csv": "metrics.csv",
            "metrics_tex": "metrics.tex",
            "panel_png": "adapted_panel.png",
            "band_panel_png": "adapted_bands_panel.png",
            "checkpoint": "measured_lowrank_adapter.pt",
        },
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(out / "summary.json")


if __name__ == "__main__":
    main()
