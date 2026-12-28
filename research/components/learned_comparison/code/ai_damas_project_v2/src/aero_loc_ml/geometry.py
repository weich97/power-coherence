"""Array and scan-grid geometry utilities.

Coordinate convention used by the scaffold
------------------------------------------
- Microphones lie near the plane z = 0.
- The scan/source plane lies at z = distance_m.
- The scan image axes are x and y.

This is deliberately simple. Wind-tunnel shear-layer and moving-source
corrections can be plugged in later by changing the propagation delay model
in `forward.py`.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Tuple

import numpy as np


@dataclass(frozen=True)
class ScanGrid:
    """A rectangular source-scan grid."""

    points: np.ndarray  # (N, 3)
    shape: Tuple[int, int]  # (ny, nx)
    x: np.ndarray  # (nx,)
    y: np.ndarray  # (ny,)

    @property
    def n_points(self) -> int:
        return int(self.points.shape[0])


def rectangular_scan_grid(
    width_m: float,
    height_m: float,
    nx: int,
    ny: int,
    distance_m: float,
    center_xy: tuple[float, float] = (0.0, 0.0),
) -> ScanGrid:
    """Create a rectangular scan plane at fixed z = distance_m."""
    cx, cy = center_xy
    x = np.linspace(cx - width_m / 2.0, cx + width_m / 2.0, nx, dtype=np.float64)
    y = np.linspace(cy - height_m / 2.0, cy + height_m / 2.0, ny, dtype=np.float64)
    xx, yy = np.meshgrid(x, y, indexing="xy")
    zz = np.full_like(xx, float(distance_m), dtype=np.float64)
    points = np.stack([xx.ravel(), yy.ravel(), zz.ravel()], axis=-1)
    return ScanGrid(points=points, shape=(ny, nx), x=x, y=y)


def circular_array(radius_m: float, n_mics: int, z_m: float = 0.0) -> np.ndarray:
    """Equiangular circular microphone array."""
    angles = np.linspace(0.0, 2.0 * np.pi, n_mics, endpoint=False)
    return np.stack(
        [radius_m * np.cos(angles), radius_m * np.sin(angles), np.full(n_mics, z_m)],
        axis=-1,
    ).astype(np.float64)


def multi_arm_spiral_array(
    radius_m: float,
    n_mics: int,
    n_arms: int = 4,
    turns: float = 0.75,
    inner_radius_fraction: float = 0.22,
    z_m: float = 0.0,
) -> np.ndarray:
    """Multi-arm Archimedean spiral array, a standard aeroacoustic layout.

    Microphones are distributed evenly across ``n_arms`` spiral arms. Each arm
    sweeps ``turns`` revolutions from ``inner_radius_fraction * radius_m`` out
    to ``radius_m``. The layout is deterministic, shares the aperture of
    :func:`circular_array` for the same ``radius_m``, and is used for
    cross-geometry transfer experiments.
    """
    if n_arms < 1:
        raise ValueError("n_arms must be positive")
    if n_mics < n_arms:
        raise ValueError("n_mics must be at least n_arms")
    positions = np.zeros((n_mics, 3), dtype=np.float64)
    positions[:, 2] = z_m
    r0 = float(inner_radius_fraction) * float(radius_m)
    for m in range(n_mics):
        arm = m % n_arms
        # Fractional position along this arm in [0, 1].
        idx_on_arm = m // n_arms
        n_on_arm = (n_mics - arm - 1) // n_arms + 1
        t = idx_on_arm / max(n_on_arm - 1, 1)
        radius = r0 + (float(radius_m) - r0) * t
        angle = 2.0 * np.pi * (arm / n_arms + float(turns) * t)
        positions[m, 0] = radius * np.cos(angle)
        positions[m, 1] = radius * np.sin(angle)
    return positions


def circular_rings_array(
    radii_m: Iterable[float],
    mics_per_ring: int | Iterable[int],
    z_m: float = 0.0,
    angle_offsets: Iterable[float] | None = None,
) -> np.ndarray:
    """Create one or more circular rings.

    Parameters
    ----------
    radii_m:
        Ring radii in meters.
    mics_per_ring:
        Either a single integer shared by all rings, or one integer per ring.
    angle_offsets:
        Optional angular offsets per ring, useful for avoiding radial alignment.
    """
    radii = list(radii_m)
    if isinstance(mics_per_ring, int):
        counts = [mics_per_ring] * len(radii)
    else:
        counts = list(mics_per_ring)
    if len(counts) != len(radii):
        raise ValueError("mics_per_ring must be an int or have the same length as radii_m")
    if angle_offsets is None:
        offsets = [0.0] * len(radii)
    else:
        offsets = list(angle_offsets)
        if len(offsets) != len(radii):
            raise ValueError("angle_offsets must match radii_m")

    rings = []
    for r, n, off in zip(radii, counts, offsets):
        angles = np.linspace(0.0, 2.0 * np.pi, int(n), endpoint=False) + float(off)
        rings.append(
            np.stack([r * np.cos(angles), r * np.sin(angles), np.full(int(n), z_m)], axis=-1)
        )
    return np.concatenate(rings, axis=0).astype(np.float64)


def elliptical_rings_array(
    semi_major_axes_m: Iterable[float],
    semi_minor_axes_m: Iterable[float],
    mics_per_ring: Iterable[int],
    z_m: float = 0.0,
    angle_offsets: Iterable[float] | None = None,
) -> np.ndarray:
    """Create the two-ellipse style array used in wind-turbine measurements."""
    a_list = list(semi_major_axes_m)
    b_list = list(semi_minor_axes_m)
    counts = list(mics_per_ring)
    if not (len(a_list) == len(b_list) == len(counts)):
        raise ValueError("semi-major axes, semi-minor axes and counts must match")
    if angle_offsets is None:
        offsets = [0.0] * len(a_list)
    else:
        offsets = list(angle_offsets)
        if len(offsets) != len(a_list):
            raise ValueError("angle_offsets must match rings")

    rings = []
    for a, b, n, off in zip(a_list, b_list, counts, offsets):
        angles = np.linspace(0.0, 2.0 * np.pi, int(n), endpoint=False) + float(off)
        rings.append(np.stack([a * np.cos(angles), b * np.sin(angles), np.full(int(n), z_m)], axis=-1))
    return np.concatenate(rings, axis=0).astype(np.float64)


def add_position_jitter(mic_positions: np.ndarray, std_m: float, rng: np.random.Generator) -> np.ndarray:
    """Perturb microphone locations to simulate calibration / installation error."""
    return mic_positions + rng.normal(scale=std_m, size=mic_positions.shape)
