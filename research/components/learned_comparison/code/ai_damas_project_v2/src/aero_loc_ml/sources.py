"""Synthetic source-map generators for aeroacoustic localization experiments."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional

import numpy as np
import torch

from .geometry import ScanGrid
from .forward import diagonal_source_covariance, coherent_source_covariance


@dataclass
class SourceSample:
    """A simulated source field on a scan grid."""

    power: torch.Tensor  # (N,), non-negative source intensity
    covariance: torch.Tensor  # (N, N), complex PSD covariance
    metadata: dict


def _nearest_grid_indices(grid: ScanGrid, xy: np.ndarray) -> np.ndarray:
    pts_xy = grid.points[:, :2]
    d2 = np.sum((pts_xy[None, :, :] - xy[:, None, :]) ** 2, axis=-1)
    return np.argmin(d2, axis=1)


def _paint_gaussian(grid: ScanGrid, centers_xy: np.ndarray, amplitudes: np.ndarray, sigma_m: float) -> np.ndarray:
    pts = grid.points[:, :2]
    power = np.zeros(grid.n_points, dtype=np.float32)
    sigma2 = max(float(sigma_m) ** 2, 1e-12)
    for c, a in zip(centers_xy, amplitudes):
        d2 = np.sum((pts - c[None, :]) ** 2, axis=-1)
        power += float(a) * np.exp(-0.5 * d2 / sigma2).astype(np.float32)
    return power


def point_sources(
    grid: ScanGrid,
    n_sources: int,
    rng: np.random.Generator,
    amplitude_range: tuple[float, float] = (0.5, 1.0),
    off_grid: bool = True,
    gaussian_sigma_m: float = 0.0,
    coherent: bool = False,
    coherence: float = 0.0,
) -> SourceSample:
    """Generate random point sources.

    If `gaussian_sigma_m == 0`, energy is snapped to the nearest grid points.
    Otherwise, each source is painted as a small Gaussian, which is useful for
    off-grid training targets.
    """
    x_min, x_max = float(grid.x[0]), float(grid.x[-1])
    y_min, y_max = float(grid.y[0]), float(grid.y[-1])
    centers = np.stack(
        [rng.uniform(x_min, x_max, n_sources), rng.uniform(y_min, y_max, n_sources)],
        axis=-1,
    )
    amps = rng.uniform(amplitude_range[0], amplitude_range[1], n_sources).astype(np.float32)
    if not off_grid:
        idx = _nearest_grid_indices(grid, centers)
        centers = grid.points[idx, :2]

    if gaussian_sigma_m > 0:
        power_np = _paint_gaussian(grid, centers, amps, gaussian_sigma_m)
    else:
        power_np = np.zeros(grid.n_points, dtype=np.float32)
        idx = _nearest_grid_indices(grid, centers)
        np.add.at(power_np, idx, amps)

    power = torch.as_tensor(power_np, dtype=torch.float32)
    if coherent:
        phase = torch.linspace(0, np.pi, grid.n_points)
        cov = coherent_source_covariance(power, coherence=coherence, phase=phase)
    else:
        cov = diagonal_source_covariance(power)
    return SourceSample(power=power, covariance=cov, metadata={"kind": "point", "centers_xy": centers, "amps": amps})


def line_source(
    grid: ScanGrid,
    start_xy: tuple[float, float],
    end_xy: tuple[float, float],
    n_points: int = 64,
    amplitude: float = 1.0,
    gaussian_sigma_m: float = 0.0,
    coherent: bool = False,
    coherence: float = 0.75,
    phase_slope: float = 0.0,
) -> SourceSample:
    """Generate a straight line source on the scan grid."""
    t = np.linspace(0.0, 1.0, int(n_points), dtype=np.float64)
    start = np.asarray(start_xy, dtype=np.float64)
    end = np.asarray(end_xy, dtype=np.float64)
    centers = (1.0 - t[:, None]) * start[None, :] + t[:, None] * end[None, :]
    amps = np.full(int(n_points), float(amplitude) / max(n_points, 1), dtype=np.float32)
    if gaussian_sigma_m > 0:
        power_np = _paint_gaussian(grid, centers, amps, gaussian_sigma_m)
    else:
        power_np = np.zeros(grid.n_points, dtype=np.float32)
        idx = _nearest_grid_indices(grid, centers)
        np.add.at(power_np, idx, amps)
    power = torch.as_tensor(power_np, dtype=torch.float32)
    if coherent:
        # Phase increases along x/y to mimic convecting trailing-edge structures.
        xy = torch.as_tensor(grid.points[:, :2], dtype=torch.float32)
        phase = phase_slope * (xy[:, 0] - xy[:, 0].min()) / (xy[:, 0].max() - xy[:, 0].min()).clamp_min(1e-6)
        cov = coherent_source_covariance(power, coherence=coherence, phase=phase)
    else:
        cov = diagonal_source_covariance(power)
    return SourceSample(
        power=power,
        covariance=cov,
        metadata={"kind": "line", "start_xy": start_xy, "end_xy": end_xy, "coherent": coherent},
    )


def arc_source(
    grid: ScanGrid,
    radius_m: float,
    angle_start_deg: float,
    angle_end_deg: float,
    center_xy: tuple[float, float] = (0.0, 0.0),
    n_points: int = 96,
    amplitude: float = 1.0,
    gaussian_sigma_m: float = 0.0,
    coherent: bool = False,
    coherence: float = 0.75,
) -> SourceSample:
    """Generate a circular arc source, useful for wind-turbine blade sweeps."""
    angles = np.deg2rad(np.linspace(angle_start_deg, angle_end_deg, int(n_points)))
    cx, cy = center_xy
    centers = np.stack([cx + radius_m * np.cos(angles), cy + radius_m * np.sin(angles)], axis=-1)
    amps = np.full(int(n_points), float(amplitude) / max(n_points, 1), dtype=np.float32)
    if gaussian_sigma_m > 0:
        power_np = _paint_gaussian(grid, centers, amps, gaussian_sigma_m)
    else:
        power_np = np.zeros(grid.n_points, dtype=np.float32)
        idx = _nearest_grid_indices(grid, centers)
        np.add.at(power_np, idx, amps)
    power = torch.as_tensor(power_np, dtype=torch.float32)
    if coherent:
        # Coherent phase around the arc.
        xy = torch.as_tensor(grid.points[:, :2], dtype=torch.float32)
        phase = torch.atan2(xy[:, 1] - float(cy), xy[:, 0] - float(cx))
        cov = coherent_source_covariance(power, coherence=coherence, phase=phase)
    else:
        cov = diagonal_source_covariance(power)
    return SourceSample(
        power=power,
        covariance=cov,
        metadata={"kind": "arc", "radius_m": radius_m, "angle_range_deg": (angle_start_deg, angle_end_deg)},
    )


def random_aero_source(
    grid: ScanGrid,
    rng: np.random.Generator,
    kind: Literal["point", "line", "arc", "mixed"] = "mixed",
    coherent_probability: float = 0.35,
) -> SourceSample:
    """Sample one source field from a simple aeroacoustic prior."""
    if kind == "mixed":
        kind = rng.choice(["point", "line", "arc"]).item()
    coherent = bool(rng.random() < coherent_probability)
    sigma = float(rng.uniform(0.0, max((grid.x[1] - grid.x[0]) if len(grid.x) > 1 else 0.01, 0.005)))

    if kind == "point":
        return point_sources(
            grid,
            n_sources=int(rng.integers(1, 5)),
            rng=rng,
            off_grid=True,
            gaussian_sigma_m=sigma,
            coherent=coherent,
            coherence=float(rng.uniform(0.2, 0.9)),
        )
    if kind == "line":
        x_min, x_max = float(grid.x[0]), float(grid.x[-1])
        y_min, y_max = float(grid.y[0]), float(grid.y[-1])
        y0 = float(rng.uniform(y_min * 0.5, y_max * 0.5))
        x0 = float(rng.uniform(x_min, x_min * 0.2))
        x1 = float(rng.uniform(x_max * 0.2, x_max))
        return line_source(
            grid,
            (x0, y0),
            (x1, y0 + float(rng.normal(scale=0.05 * (y_max - y_min)))),
            n_points=64,
            amplitude=float(rng.uniform(0.5, 1.5)),
            gaussian_sigma_m=sigma,
            coherent=coherent,
            coherence=float(rng.uniform(0.2, 0.9)),
            phase_slope=float(rng.uniform(-np.pi, np.pi)),
        )
    if kind == "arc":
        r = float(rng.uniform(0.25, 0.48) * min(float(grid.x[-1] - grid.x[0]), float(grid.y[-1] - grid.y[0])))
        a0 = float(rng.uniform(-100, 40))
        a1 = a0 + float(rng.uniform(30, 160))
        return arc_source(
            grid,
            r,
            a0,
            a1,
            n_points=96,
            amplitude=float(rng.uniform(0.5, 1.5)),
            gaussian_sigma_m=sigma,
            coherent=coherent,
            coherence=float(rng.uniform(0.2, 0.9)),
        )
    raise ValueError(f"Unknown source kind: {kind}")
