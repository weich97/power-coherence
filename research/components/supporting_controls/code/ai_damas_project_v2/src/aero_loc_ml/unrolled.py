"""Learned unrolled solvers for acoustic inverse localization."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import torch
from torch import nn
import torch.nn.functional as F


class SmallImageProx(nn.Module):
    """A small learned proximal operator for 2-D source maps.

    This block is intentionally small so that early experiments can test whether
    learned priors help beyond plain unrolled gradient descent. It can later be
    replaced by a U-Net, transformer, or diffusion denoiser.
    """

    def __init__(self, channels: int = 32, depth: int = 3):
        super().__init__()
        layers: list[nn.Module] = [nn.Conv2d(1, channels, 3, padding=1), nn.GELU()]
        for _ in range(max(0, depth - 2)):
            layers += [nn.Conv2d(channels, channels, 3, padding=1), nn.GELU()]
        layers += [nn.Conv2d(channels, 1, 3, padding=1)]
        self.net = nn.Sequential(*layers)
        # Start close to identity. This reduces early training instability.
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.softplus(x + self.net(x), beta=10.0)


class UnrolledAcousticInverseNet(nn.Module):
    """A learned fixed-depth acoustic inverse solver for P x = y.

    The classic DAMAS solver may require hundreds or thousands of Gauss-Seidel
    sweeps. This network performs K learned proximal-gradient-like steps:

        x_{k+1} = Prox_k( x_k - alpha_k P^T(P x_k - y) )

    It keeps the known PSF matrix P in the loop, making the architecture a
    physics-guided inverse solver rather than a pure image-to-image model.
    """

    def __init__(
        self,
        grid_shape: Tuple[int, int],
        n_layers: int = 12,
        prox_channels: int = 32,
        use_learned_prox: bool = True,
    ):
        super().__init__()
        self.grid_shape = tuple(grid_shape)
        self.n_layers = int(n_layers)
        self.log_steps = nn.Parameter(torch.full((self.n_layers,), -3.0))
        self.use_learned_prox = bool(use_learned_prox)
        if self.use_learned_prox:
            self.prox = nn.ModuleList([SmallImageProx(channels=prox_channels) for _ in range(self.n_layers)])
        else:
            self.prox = nn.ModuleList([nn.Identity() for _ in range(self.n_layers)])

    def forward(
        self,
        y: torch.Tensor,
        psf: torch.Tensor,
        x0: Optional[torch.Tensor] = None,
        return_all: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        """Run the unrolled solver.

        Parameters
        ----------
        y:
            Beamforming map / right-hand side. Shape (B, N) or (N,).
        psf:
            PSF matrix. Shape (N, N) or (B, N, N).
        x0:
            Optional initial source map. Shape like y. If omitted, use relu(y).
        return_all:
            If True, return all intermediate maps for diagnostics.
        """
        squeeze = False
        if y.ndim == 1:
            y = y[None, :]
            squeeze = True
        if psf.ndim == 2:
            psf_b = psf[None, :, :].expand(y.shape[0], -1, -1)
        elif psf.ndim == 3:
            psf_b = psf
        else:
            raise ValueError("psf must have shape (N, N) or (B, N, N)")
        if psf_b.shape[0] != y.shape[0] or psf_b.shape[-1] != y.shape[-1]:
            raise ValueError("Batch or N mismatch between y and psf")

        x = torch.relu(y) if x0 is None else torch.relu(x0)
        maps: list[torch.Tensor] = []
        ny, nx = self.grid_shape
        if y.shape[-1] != ny * nx:
            raise ValueError(f"y length {y.shape[-1]} does not match grid_shape {self.grid_shape}")

        for k in range(self.n_layers):
            Px_minus_y = torch.bmm(psf_b, x.unsqueeze(-1)).squeeze(-1) - y
            grad = torch.bmm(psf_b.transpose(1, 2), Px_minus_y.unsqueeze(-1)).squeeze(-1)
            step = F.softplus(self.log_steps[k]).clamp_max(1.0)
            x = x - step * grad
            x_img = x.view(-1, 1, ny, nx)
            if self.use_learned_prox:
                x_img = self.prox[k](x_img)
            else:
                x_img = F.softplus(x_img, beta=10.0)
            x = x_img.view(y.shape[0], -1)
            if return_all:
                maps.append(x)
        if squeeze:
            x = x[0]
            maps = [m[0] for m in maps]
        return (x, maps) if return_all else x


UnrolledDamasNet = UnrolledAcousticInverseNet


class LowRankCoherentHead(nn.Module):
    """Prototype head for coherent source covariance S = L L^H.

    Directly predicting an N x N source covariance is too expensive. This module
    predicts a low-rank complex factor L with shape (N, rank). Its diagonal power
    map is sum_r |L[:, r]|^2. This is the starting point for Step 3.
    """

    def __init__(self, grid_shape: Tuple[int, int], rank: int = 4, channels: int = 32):
        super().__init__()
        self.grid_shape = tuple(grid_shape)
        self.rank = int(rank)
        out_channels = 2 * self.rank  # real and imaginary parts
        self.net = nn.Sequential(
            nn.Conv2d(1, channels, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(channels, out_channels, 3, padding=1),
        )

    def forward(self, source_map: torch.Tensor) -> torch.Tensor:
        """Return complex low-rank factors with shape (B, N, rank)."""
        squeeze = False
        if source_map.ndim == 1:
            source_map = source_map[None, :]
            squeeze = True
        ny, nx = self.grid_shape
        z = source_map.view(-1, 1, ny, nx)
        out = self.net(z).view(source_map.shape[0], 2, self.rank, ny * nx)
        real = out[:, 0].transpose(1, 2)
        imag = out[:, 1].transpose(1, 2)
        L = torch.complex(real, imag)
        # Gate by sqrt(source_map) so the covariance support remains tied to the map.
        gate = torch.sqrt(torch.relu(source_map) + 1e-12).unsqueeze(-1)
        L = L * gate
        return L[0] if squeeze else L
