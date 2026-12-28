"""Amortized measured-data adaptation for low-rank coherent CSM models."""
from __future__ import annotations

from typing import Iterable

import torch
from torch import nn

from .measured_csm_fit import csm_from_low_rank


def normalize_positive_map(source_map: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Clamp a source-map condition to nonnegative unit energy.

    A zero input remains exactly zero. This makes BF and BF-DR maps comparable
    across measured frequency bins without injecting artificial support.
    """
    x = torch.relu(source_map)
    denom = torch.sum(x, dim=-1, keepdim=True)
    normalized = x / denom.clamp_min(float(eps))
    return torch.where(denom > float(eps), normalized, torch.zeros_like(x))


def best_scaled_csm_loss(C: torch.Tensor, C_hat: torch.Tensor) -> torch.Tensor:
    """Differentiable relative CSM error after fitting one nonnegative scale."""
    denom_hat = torch.sum(torch.abs(C_hat) ** 2).real.clamp_min(1e-20)
    alpha = (torch.sum(C_hat.conj() * C).real / denom_hat).clamp_min(0.0)
    denom = torch.linalg.norm(C).real.clamp_min(1e-20)
    return torch.linalg.norm(C - alpha.to(C_hat.dtype) * C_hat).real / denom


def batch_best_scaled_csm_loss(Cs: torch.Tensor, C_hats: torch.Tensor) -> torch.Tensor:
    """Mean best-scaled CSM consistency loss for a batch of matrices."""
    if Cs.ndim != 3 or C_hats.ndim != 3:
        raise ValueError("Cs and C_hats must have shape (B, M, M)")
    if Cs.shape != C_hats.shape:
        raise ValueError(f"shape mismatch: Cs {tuple(Cs.shape)} vs C_hats {tuple(C_hats.shape)}")
    return torch.stack([best_scaled_csm_loss(C, C_hat) for C, C_hat in zip(Cs, C_hats)]).mean()


class MeasuredLowRankAdapter(nn.Module):
    """Shared neural adapter from measured BF maps to coherent source factors.

    The adapter is intentionally amortized: one set of CNN parameters is shared
    across many measured frequency bins. It predicts ``L`` in ``S = L L^H`` and
    is trained with CSM consistency, so no measured source-map labels are needed.
    """

    def __init__(
        self,
        grid_shape: tuple[int, int],
        rank: int = 4,
        channels: int = 32,
        n_condition_channels: int = 0,
        global_feature_dim: int = 0,
        global_feature_channels: int = 8,
        gate_floor: float = 0.05,
    ):
        super().__init__()
        self.grid_shape = tuple(grid_shape)
        self.rank = int(rank)
        self.n_condition_channels = int(n_condition_channels)
        self.global_feature_dim = int(global_feature_dim)
        self.global_feature_channels = int(global_feature_channels) if self.global_feature_dim else 0
        self.gate_floor = float(gate_floor)
        out_channels = 2 * self.rank
        if self.global_feature_dim:
            self.global_encoder = nn.Sequential(
                nn.Linear(self.global_feature_dim, int(channels)),
                nn.GELU(),
                nn.Linear(int(channels), self.global_feature_channels),
            )
        else:
            self.global_encoder = None
        self.net = nn.Sequential(
            nn.Conv2d(1 + self.n_condition_channels + self.global_feature_channels, int(channels), 3, padding=1),
            nn.GELU(),
            nn.Conv2d(int(channels), int(channels), 3, padding=1),
            nn.GELU(),
            nn.Conv2d(int(channels), out_channels, 3, padding=1),
        )

    def forward(
        self,
        source_map: torch.Tensor,
        condition_maps: torch.Tensor | None = None,
        global_features: torch.Tensor | None = None,
    ) -> torch.Tensor:
        squeeze = False
        if source_map.ndim == 1:
            source_map = source_map[None, :]
            squeeze = True
        source_map = normalize_positive_map(source_map)
        ny, nx = self.grid_shape
        if source_map.shape[-1] != ny * nx:
            raise ValueError(f"source_map length {source_map.shape[-1]} does not match grid_shape {self.grid_shape}")
        z = source_map.view(-1, 1, ny, nx)
        if self.n_condition_channels:
            cond = self._condition_tensor(condition_maps, source_map.shape[0], source_map.device, source_map.dtype)
            z = torch.cat([z, cond.view(source_map.shape[0], self.n_condition_channels, ny, nx)], dim=1)
        if self.global_encoder is not None:
            global_maps = self._global_condition_tensor(global_features, source_map.shape[0], source_map.device, source_map.dtype)
            z = torch.cat([z, global_maps.view(source_map.shape[0], self.global_feature_channels, ny, nx)], dim=1)
        out = self.net(z).view(source_map.shape[0], 2, self.rank, ny * nx)
        real = out[:, 0].transpose(1, 2)
        imag = out[:, 1].transpose(1, 2)
        L = torch.complex(real, imag)

        floor = max(0.0, min(1.0, self.gate_floor))
        support = (1.0 - floor) * source_map + floor / float(ny * nx)
        L = L * torch.sqrt(support.clamp_min(1e-12)).unsqueeze(-1)
        return L[0] if squeeze else L

    def _condition_tensor(
        self,
        condition_maps: torch.Tensor | None,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        if condition_maps is None:
            raise ValueError("condition_maps is required when n_condition_channels > 0")
        cond = condition_maps.to(device=device, dtype=dtype)
        ny, nx = self.grid_shape
        n_grid = ny * nx
        if cond.ndim == 2 and cond.shape == (batch_size, self.n_condition_channels):
            return cond[:, :, None].expand(-1, -1, n_grid)
        if cond.ndim == 2 and self.n_condition_channels == 1 and cond.shape == (batch_size, n_grid):
            return cond[:, None, :]
        if cond.ndim == 3 and cond.shape == (batch_size, self.n_condition_channels, n_grid):
            return cond
        raise ValueError(
            "condition_maps must have shape (B, K), (B, K, N), or (B, N) when K=1; "
            f"got {tuple(cond.shape)} for B={batch_size}, K={self.n_condition_channels}, N={n_grid}"
        )

    def _global_condition_tensor(
        self,
        global_features: torch.Tensor | None,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        if global_features is None:
            raise ValueError("global_features is required when global_feature_dim > 0")
        features = global_features.to(device=device, dtype=dtype)
        if features.shape != (batch_size, self.global_feature_dim):
            raise ValueError(
                f"global_features must have shape {(batch_size, self.global_feature_dim)}, got {tuple(features.shape)}"
            )
        assert self.global_encoder is not None
        encoded = self.global_encoder(features)
        n_grid = self.grid_shape[0] * self.grid_shape[1]
        return encoded[:, :, None].expand(-1, -1, n_grid)

    def source_power(
        self,
        source_map: torch.Tensor,
        condition_maps: torch.Tensor | None = None,
        global_features: torch.Tensor | None = None,
    ) -> torch.Tensor:
        L = self(source_map, condition_maps, global_features)
        return torch.sum(torch.abs(L) ** 2, dim=-1).real

    def predict_csm(
        self,
        H: torch.Tensor,
        source_map: torch.Tensor,
        condition_maps: torch.Tensor | None = None,
        global_features: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return ``H L L^H H^H`` for one sample or a batch of samples."""
        L = self(source_map, condition_maps, global_features)
        if source_map.ndim == 1:
            return csm_from_low_rank(H, L)
        csm_pred = []
        for H_i, L_i in _zip_steering_and_factor(H, L):
            csm_pred.append(csm_from_low_rank(H_i, L_i))
        return torch.stack(csm_pred, dim=0)


def _zip_steering_and_factor(H: torch.Tensor, L: torch.Tensor) -> Iterable[tuple[torch.Tensor, torch.Tensor]]:
    if H.ndim == 2:
        for L_i in L:
            yield H, L_i
        return
    if H.ndim == 3 and H.shape[0] == L.shape[0]:
        for H_i, L_i in zip(H, L):
            yield H_i, L_i
        return
    raise ValueError(f"H must have shape (M, N) or (B, M, N), got {tuple(H.shape)}")
