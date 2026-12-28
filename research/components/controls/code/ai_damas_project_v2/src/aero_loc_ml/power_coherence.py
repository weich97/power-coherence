"""Diagonal-preserving power--coherence covariance parameterization.

The legacy prototype uses ``diag(p) + L L*``.  Its covariance diagonal is
therefore ``p + row_norm(L)^2``, so the coherent factor can silently move
source-map power.  This module instead parameterizes

    S = diag(sqrt(p)) [diag(1 - ||V_i||^2) + V V*] diag(sqrt(p)),

with ``V_i = Z_i / sqrt(1 + ||Z_i||^2)``.  The bracketed matrix is PSD and
has unit diagonal, hence ``S`` is PSD and ``diag(S) == p`` by construction.
The remaining diagonal plus rank-r structure admits an O(M N r) forward
projection without materializing the N x N covariance.
"""
from __future__ import annotations

import torch
from torch import nn


class RawCoherenceFactorHead(nn.Module):
    """Predict an unconstrained complex coherence factor without power gating.

    Its convolutional parameterization exactly matches ``LowRankCoherentHead``;
    the sole semantic difference is that the common ``sqrt(p)`` gate lives in
    the covariance representation rather than being hidden inside the head.
    """

    def __init__(self, grid_shape: tuple[int, int], rank: int = 4, channels: int = 32):
        super().__init__()
        self.grid_shape = tuple(grid_shape)
        self.rank = int(rank)
        self.net = nn.Sequential(
            nn.Conv2d(1, int(channels), 3, padding=1),
            nn.GELU(),
            nn.Conv2d(int(channels), int(channels), 3, padding=1),
            nn.GELU(),
            nn.Conv2d(int(channels), 2 * self.rank, 3, padding=1),
        )

    def forward(self, source_map: torch.Tensor) -> torch.Tensor:
        squeeze = False
        if source_map.ndim == 1:
            source_map = source_map[None, :]
            squeeze = True
        ny, nx = self.grid_shape
        if source_map.shape[-1] != ny * nx:
            raise ValueError(f"expected {ny * nx} source pixels, got {source_map.shape[-1]}")
        output = self.net(source_map.view(-1, 1, ny, nx)).view(
            source_map.shape[0], 2, self.rank, ny * nx
        )
        real = output[:, 0].transpose(1, 2)
        imag = output[:, 1].transpose(1, 2)
        factor = torch.complex(real, imag)
        return factor[0] if squeeze else factor


def normalize_nonnegative_power(power: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Clamp and normalize source power along the final dimension."""
    if power.ndim < 1:
        raise ValueError("power must have at least one dimension")
    nonnegative = torch.clamp(power.real, min=0.0)
    return nonnegative / nonnegative.sum(dim=-1, keepdim=True).clamp_min(float(eps))


def bounded_row_coherence(raw_factor: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return a row-bounded factor V and the complementary diagonal weight.

    Each row satisfies ``||V_i||^2 < 1`` and the returned residual is exactly
    ``1 - ||V_i||^2`` up to floating-point roundoff.
    """
    if raw_factor.ndim < 2:
        raise ValueError("raw_factor must have shape (..., n_sources, rank)")
    if not raw_factor.is_complex():
        raw_factor = torch.complex(raw_factor, torch.zeros_like(raw_factor))
    norm_sq = torch.sum(torch.abs(raw_factor) ** 2, dim=-1).real
    denominator_sq = 1.0 + norm_sq
    bounded = raw_factor / torch.sqrt(denominator_sq).to(raw_factor.dtype).unsqueeze(-1)
    diagonal_residual = torch.reciprocal(denominator_sq)
    return bounded, diagonal_residual


def power_coherence_components(
    power: torch.Tensor,
    raw_factor: torch.Tensor,
    coherence_gate_exponent: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return normalized power, power-scaled coherent factor, and diagonal.

    The covariance equals ``W W* + diag(diagonal_power)``.  Both components
    share the source power, and their diagonal contributions sum exactly to it.
    """
    if power.shape[-1] != raw_factor.shape[-2]:
        raise ValueError(
            f"source dimension mismatch: power={power.shape}, raw_factor={raw_factor.shape}"
        )
    if float(coherence_gate_exponent) < 0.0:
        raise ValueError("coherence_gate_exponent must be nonnegative")
    normalized = normalize_nonnegative_power(power)
    gate = normalized.clamp_min(1e-12).pow(0.5 * float(coherence_gate_exponent))
    effective_factor = raw_factor * gate.to(raw_factor.dtype).unsqueeze(-1)
    bounded, diagonal_residual = bounded_row_coherence(effective_factor)
    scaled_factor = torch.sqrt(normalized).to(bounded.dtype).unsqueeze(-1) * bounded
    diagonal_power = normalized * diagonal_residual.to(normalized.dtype)
    return normalized, scaled_factor, diagonal_power


def power_coherence_covariance(
    power: torch.Tensor,
    raw_factor: torch.Tensor,
    coherence_gate_exponent: float = 0.0,
) -> torch.Tensor:
    """Construct the dense diagonal-preserving PSD source covariance."""
    _, scaled_factor, diagonal_power = power_coherence_components(
        power, raw_factor, coherence_gate_exponent
    )
    coherent = scaled_factor @ scaled_factor.conj().transpose(-2, -1)
    diagonal = torch.diag_embed(diagonal_power).to(coherent.dtype)
    return coherent + diagonal


def power_coherence_csm(
    steering: torch.Tensor,
    power: torch.Tensor,
    raw_factor: torch.Tensor,
    coherence_gate_exponent: float = 0.0,
) -> torch.Tensor:
    """Project the covariance as H S H* without materializing S."""
    if steering.shape[-1] != power.shape[-1]:
        raise ValueError(
            f"steering/source mismatch: steering={steering.shape}, power={power.shape}"
        )
    _, scaled_factor, diagonal_power = power_coherence_components(
        power, raw_factor, coherence_gate_exponent
    )
    scaled_factor = scaled_factor.to(steering.dtype)
    diagonal_power = diagonal_power.to(steering.real.dtype)
    projected_factor = steering @ scaled_factor
    coherent_csm = projected_factor @ projected_factor.conj().transpose(-2, -1)
    diagonal_csm = (steering * diagonal_power.unsqueeze(-2).to(steering.dtype)) @ steering.conj().transpose(-2, -1)
    return coherent_csm + diagonal_csm


def covariance_power_map(
    power: torch.Tensor,
    raw_factor: torch.Tensor,
    coherence_gate_exponent: float = 0.0,
) -> torch.Tensor:
    """Return diag(S); raw_factor is checked but cannot alter the result."""
    normalized, _, _ = power_coherence_components(power, raw_factor, coherence_gate_exponent)
    return normalized
