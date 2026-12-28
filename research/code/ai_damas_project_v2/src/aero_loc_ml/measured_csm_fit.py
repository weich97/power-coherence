"""Self-supervised CSM fitting for measured microphone-array data."""
from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class LowRankFitResult:
    """Result of fitting a low-rank source covariance to a measured CSM."""

    L: torch.Tensor
    source_power: torch.Tensor
    initial_error: float
    final_error: float
    loss_history: list[float]


def csm_from_low_rank(H: torch.Tensor, L: torch.Tensor) -> torch.Tensor:
    """Return ``H L L^H H^H`` without materializing the source covariance."""
    B = H @ L
    return B @ B.conj().transpose(-1, -2)


def csm_from_diagonal_power(H: torch.Tensor, source_power: torch.Tensor) -> torch.Tensor:
    """Return ``H diag(source_power) H^H``."""
    return (H * source_power.real.clamp_min(0.0).to(H.dtype).unsqueeze(0)) @ H.conj().transpose(-1, -2)


def _best_scaled_relative_loss(C: torch.Tensor, C_hat: torch.Tensor) -> torch.Tensor:
    denom_hat = torch.sum(torch.abs(C_hat) ** 2).real.clamp_min(1e-20)
    alpha = (torch.sum(C_hat.conj() * C).real / denom_hat).clamp_min(0.0)
    denom = torch.linalg.norm(C).real.clamp_min(1e-20)
    return torch.linalg.norm(C - alpha * C_hat).real / denom


def best_scaled_relative_error(C: torch.Tensor, C_hat: torch.Tensor) -> float:
    """Relative CSM error after fitting one nonnegative scalar to ``C_hat``."""
    with torch.no_grad():
        return float(_best_scaled_relative_loss(C, C_hat).detach().cpu())


def total_variation_2d(power: torch.Tensor, grid_shape: tuple[int, int] | None) -> torch.Tensor:
    """Anisotropic TV for a flattened source-power map."""
    if grid_shape is None:
        return torch.zeros((), dtype=power.dtype, device=power.device)
    image = power.reshape(grid_shape)
    return torch.mean(torch.abs(image[1:, :] - image[:-1, :])) + torch.mean(torch.abs(image[:, 1:] - image[:, :-1]))


def fit_low_rank_csm(
    C: torch.Tensor,
    H: torch.Tensor,
    *,
    rank: int = 2,
    steps: int = 200,
    lr: float = 0.05,
    seed: int = 0,
    sparsity_weight: float = 0.0,
    tv_weight: float = 0.0,
    grid_shape: tuple[int, int] | None = None,
) -> LowRankFitResult:
    """Fit a low-rank source factor to a measured CSM using CSM consistency."""
    if C.ndim != 2 or C.shape[0] != C.shape[1]:
        raise ValueError(f"C must have shape (M, M), got {tuple(C.shape)}")
    if H.ndim != 2 or H.shape[0] != C.shape[0]:
        raise ValueError(f"H must have shape (M, N) with M={C.shape[0]}, got {tuple(H.shape)}")
    if rank <= 0:
        raise ValueError("rank must be positive")

    C = 0.5 * (C + C.conj().transpose(-1, -2))
    generator = torch.Generator(device=H.device)
    generator.manual_seed(int(seed))
    n_grid = H.shape[1]
    trace_scale = torch.trace(C).real.clamp_min(1e-12)
    init_scale = torch.sqrt(trace_scale / max(float(rank * C.shape[0]), 1.0))
    real = torch.randn(n_grid, rank, generator=generator, device=H.device, dtype=torch.float32) * float(init_scale) * 0.05
    imag = torch.randn(n_grid, rank, generator=generator, device=H.device, dtype=torch.float32) * float(init_scale) * 0.05
    params = torch.nn.Parameter(torch.stack([real, imag], dim=-1))

    def current_L() -> torch.Tensor:
        return torch.complex(params[..., 0], params[..., 1]).to(H.dtype)

    initial_error = best_scaled_relative_error(C, csm_from_low_rank(H, current_L()))
    opt = torch.optim.Adam([params], lr=float(lr))
    history: list[float] = []
    for _ in range(int(steps)):
        opt.zero_grad(set_to_none=True)
        L = current_L()
        C_hat = csm_from_low_rank(H, L)
        loss = _best_scaled_relative_loss(C, C_hat)
        power = torch.sum(torch.abs(L) ** 2, dim=-1).real
        if sparsity_weight:
            loss = loss + float(sparsity_weight) * torch.mean(torch.sqrt(power + 1e-12))
        if tv_weight:
            loss = loss + float(tv_weight) * total_variation_2d(power, grid_shape)
        loss.backward()
        opt.step()
        history.append(float(loss.detach().cpu()))

    L_final = current_L().detach()
    power_final = torch.sum(torch.abs(L_final) ** 2, dim=-1).real
    final_error = best_scaled_relative_error(C, csm_from_low_rank(H, L_final))
    return LowRankFitResult(
        L=L_final,
        source_power=power_final.detach(),
        initial_error=float(initial_error),
        final_error=float(final_error),
        loss_history=history,
    )
