"""Geometry helpers for the real 1.5 MW wind-turbine measurement case."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np

from .geometry import ScanGrid, elliptical_rings_array, rectangular_scan_grid


@dataclass(frozen=True)
class WindTurbineExperimentConfig:
    """Default parameters taken from the published real wind-turbine case.

    Coordinate convention used here:
    - scan-grid x: horizontal coordinate in the rotor plane, in meters;
    - scan-grid y: vertical coordinate / height, in meters;
    - propagation coordinate z: array-to-rotor-plane distance.

    This maps the physical rotor plane (x, height) to the image plane used by
    the generic forward model in `geometry.py`.
    """

    rotor_radius_m: float = 44.0
    hub_height_m: float = 75.0
    rpm: float = 17.0
    inflow_speed_m_s: float = 7.0
    array_to_rotor_distance_m: float = 72.0
    scan_width_m: float = 100.0
    scan_height_m: float = 100.0
    scan_min_height_m: float = 25.5
    scan_nx: int = 51
    scan_ny: int = 51
    # Ground-plane two-ring array. The published table reports ellipse
    # semi-major/minor axes as 2/1 m and 4/2 m; in the MATLAB coordinate
    # convention below, x is the smaller horizontal half-axis and y is the
    # larger ground-plane half-axis.
    inner_a_m: float = 1.0
    inner_b_m: float = 2.0
    outer_a_m: float = 2.0
    outer_b_m: float = 4.0
    inner_mics: int = 12
    outer_mics: int = 20
    inner_angle_offset_rad: float = 1.5707963267948966
    outer_angle_offset_rad: float = 1.5707963267948966
    speed_of_sound_m_s: float = 344.0

    @property
    def n_mics(self) -> int:
        return int(self.inner_mics + self.outer_mics)


def build_wind_turbine_geometry(
    cfg: WindTurbineExperimentConfig = WindTurbineExperimentConfig(),
) -> tuple[np.ndarray, ScanGrid]:
    """Return microphone positions and rotor-plane scan grid for the real case."""
    # The recovered LabVIEW/MATLAB pair files follow the legacy acquisition
    # order: 20 microphones on the outer ellipse first, then 12 on the inner
    # ellipse. Keep this order so CSM channel indices match microphone geometry.
    mics = elliptical_rings_array(
        semi_major_axes_m=[cfg.outer_a_m, cfg.inner_a_m],
        semi_minor_axes_m=[cfg.outer_b_m, cfg.inner_b_m],
        mics_per_ring=[cfg.outer_mics, cfg.inner_mics],
        z_m=0.0,
        angle_offsets=[cfg.outer_angle_offset_rad, cfg.inner_angle_offset_rad],
    )
    grid_center_height = float(cfg.scan_min_height_m) + 0.5 * float(cfg.scan_height_m)
    grid = rectangular_scan_grid(
        width_m=cfg.scan_width_m,
        height_m=cfg.scan_height_m,
        nx=cfg.scan_nx,
        ny=cfg.scan_ny,
        distance_m=cfg.array_to_rotor_distance_m,
        center_xy=(0.0, grid_center_height),
    )
    return mics, grid


def rotor_outline_xy(cfg: WindTurbineExperimentConfig, n: int = 361) -> tuple[np.ndarray, np.ndarray]:
    """Rotor circle coordinates in the scan image plane."""
    theta = np.linspace(0.0, 2.0 * np.pi, int(n))
    x = cfg.rotor_radius_m * np.cos(theta)
    y = cfg.hub_height_m + cfg.rotor_radius_m * np.sin(theta)
    return x, y


def blade_lines_xy(
    cfg: WindTurbineExperimentConfig,
    phase_rad: float = 0.0,
    n_blades: int = 3,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Simple rotor blade centerlines for plotting when phase is known/assumed."""
    lines = []
    for b in range(int(n_blades)):
        theta = phase_rad + 2.0 * np.pi * b / float(n_blades)
        r = np.array([0.0, cfg.rotor_radius_m])
        x = r * np.cos(theta)
        y = cfg.hub_height_m + r * np.sin(theta)
        lines.append((x, y))
    return lines


def map_to_image(values: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Reshape a flattened source map to scan-grid image order."""
    arr = np.asarray(values)
    if arr.size != shape[0] * shape[1]:
        raise ValueError(f"Map size {arr.size} does not match shape {shape}")
    return arr.reshape(shape)
