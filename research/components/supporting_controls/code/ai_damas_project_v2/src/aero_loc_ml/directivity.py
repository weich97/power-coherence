"""Simple non-monopole directivity models.

These are first-pass compact-source approximations. They let us move beyond the
classic uncorrelated-monopole assumption before implementing high-fidelity CFD / 
FW-H style source models.
"""
from __future__ import annotations

import torch


def dipole_directivity(
    mic_positions: torch.Tensor,
    grid_points: torch.Tensor,
    dipole_axis: tuple[float, float, float] = (0.0, 1.0, 0.0),
    min_gain: float = 0.05,
) -> torch.Tensor:
    """Directional gain for a compact dipole source.

    The gain is |cos(theta)| where theta is the angle between source-to-mic
    direction and the dipole axis. `min_gain` avoids exact nulls in synthetic
    experiments unless desired.
    """
    mic = torch.as_tensor(mic_positions, dtype=torch.float32)
    grid = torch.as_tensor(grid_points, dtype=torch.float32)
    axis = torch.as_tensor(dipole_axis, dtype=torch.float32)
    axis = axis / torch.linalg.norm(axis).clamp_min(1e-12)
    direction = mic[:, None, :] - grid[None, :, :]
    direction = direction / torch.linalg.norm(direction, dim=-1, keepdim=True).clamp_min(1e-12)
    gain = torch.abs(torch.einsum("mnc,c->mn", direction, axis)).clamp_min(float(min_gain))
    return gain.to(torch.complex64)


def cardioid_directivity(
    mic_positions: torch.Tensor,
    grid_points: torch.Tensor,
    axis: tuple[float, float, float] = (0.0, 1.0, 0.0),
    rear_rejection: float = 0.25,
) -> torch.Tensor:
    """A smooth directional model: rear_rejection + (1-rear_rejection)*(1+cos)/2."""
    mic = torch.as_tensor(mic_positions, dtype=torch.float32)
    grid = torch.as_tensor(grid_points, dtype=torch.float32)
    a = torch.as_tensor(axis, dtype=torch.float32)
    a = a / torch.linalg.norm(a).clamp_min(1e-12)
    direction = mic[:, None, :] - grid[None, :, :]
    direction = direction / torch.linalg.norm(direction, dim=-1, keepdim=True).clamp_min(1e-12)
    cos_theta = torch.einsum("mnc,c->mn", direction, a)
    gain = float(rear_rejection) + (1.0 - float(rear_rejection)) * 0.5 * (1.0 + cos_theta)
    return gain.clamp_min(1e-6).to(torch.complex64)
