"""Common interfaces for classical acoustic localization experts."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch

from .forward import beamform, clean_sc, damas_projected_gradient


@dataclass
class SourceEstimate:
    method: str
    source_map: torch.Tensor | None = None
    covariance: torch.Tensor | None = None
    factor: torch.Tensor | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


def _expert_metadata(method: str, **kwargs: Any) -> dict[str, Any]:
    metadata = {"family": "classical_expert", "method": method}
    metadata.update(kwargs)
    return metadata


def run_beamforming_expert(C: torch.Tensor, H: torch.Tensor, remove_diagonal: bool = False) -> SourceEstimate:
    method = "BF-DR" if remove_diagonal else "BF"
    source_map = beamform(C, H, remove_diagonal=remove_diagonal)
    return SourceEstimate(
        method=method,
        source_map=source_map,
        metadata=_expert_metadata(method, remove_diagonal=bool(remove_diagonal)),
    )


def run_damas_pgd_expert(
    C: torch.Tensor,
    H: torch.Tensor,
    psf: torch.Tensor,
    n_iter: int = 80,
    step_size: float | None = None,
) -> SourceEstimate:
    method = "DAMAS-PGD"
    dirty_map = beamform(C, H, remove_diagonal=False)
    source_map = damas_projected_gradient(dirty_map, psf, n_iter=n_iter, step_size=step_size)
    return SourceEstimate(
        method=method,
        source_map=source_map,
        metadata=_expert_metadata(method, n_iter=int(n_iter), step_size=step_size),
    )


def run_clean_sc_expert(
    C: torch.Tensor,
    H: torch.Tensor,
    n_iter: int = 20,
    loop_gain: float = 0.6,
) -> SourceEstimate:
    method = "CLEAN-SC"
    source_map = clean_sc(C, H, n_iter=n_iter, loop_gain=loop_gain)
    return SourceEstimate(
        method=method,
        source_map=source_map,
        metadata=_expert_metadata(method, n_iter=int(n_iter), loop_gain=float(loop_gain)),
    )


__all__ = [
    "SourceEstimate",
    "run_beamforming_expert",
    "run_clean_sc_expert",
    "run_damas_pgd_expert",
]
