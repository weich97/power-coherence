"""Differentiable acoustic forward model and classic source-map algorithms."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch


@dataclass(frozen=True)
class ForwardModelConfig:
    frequency_hz: float
    speed_of_sound: float = 343.0
    normalize_columns: bool = True
    include_spherical_spreading: bool = True


@dataclass(frozen=True)
class GridlessCovarianceFitResult:
    """Continuous sparse covariance-fit result projected back to the scan grid."""

    source_map: torch.Tensor
    positions: torch.Tensor
    powers: torch.Tensor
    initial_error: float
    final_error: float
    loss_history: list[float]


def _to_tensor(x: torch.Tensor | object, *, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    if isinstance(x, torch.Tensor):
        return x.to(dtype=dtype)
    return torch.as_tensor(x, dtype=dtype)


def steering_matrix(
    mic_positions: torch.Tensor | object,
    grid_points: torch.Tensor | object,
    cfg: ForwardModelConfig,
    source_directivity: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Build a narrowband complex steering matrix H with shape (M, N).

    H[:, n] is the array response for a unit source at grid point n.
    The default phase uses free-field propagation exp(-i k r). The amplitude
    can include spherical spreading 1/r. Columns are normalized by default,
    which makes the beamforming PSF diagonal exactly one.

    Parameters
    ----------
    mic_positions:
        Real tensor / array with shape (M, 3).
    grid_points:
        Real tensor / array with shape (N, 3).
    cfg:
        Forward model configuration.
    source_directivity:
        Optional complex or real multiplier with shape (M, N), for dipole or
        empirical directivity models. Use this later for non-monopole sources.
    """
    mic = _to_tensor(mic_positions)
    grid = _to_tensor(grid_points)
    if mic.ndim != 2 or mic.shape[-1] != 3:
        raise ValueError("mic_positions must have shape (M, 3)")
    if grid.ndim != 2 or grid.shape[-1] != 3:
        raise ValueError("grid_points must have shape (N, 3)")

    diff = mic[:, None, :] - grid[None, :, :]
    dist = torch.linalg.norm(diff, dim=-1).clamp_min(1e-9)  # (M, N)
    k = 2.0 * torch.pi * float(cfg.frequency_hz) / float(cfg.speed_of_sound)
    phase = -k * dist
    H = torch.polar(torch.ones_like(phase), phase).to(torch.complex64)
    if cfg.include_spherical_spreading:
        # Relative spreading. The mean distance factor avoids extreme scale drift
        # when comparing different scan-plane distances.
        mean_dist = torch.mean(dist, dim=0, keepdim=True).clamp_min(1e-9)
        H = H * (mean_dist / dist).to(torch.complex64)
    if source_directivity is not None:
        D = source_directivity
        if not isinstance(D, torch.Tensor):
            D = torch.as_tensor(D)
        H = H * D.to(H.dtype)
    if cfg.normalize_columns:
        H = H / torch.linalg.norm(H, dim=0, keepdim=True).clamp_min(1e-12)
    return H


def simulate_csm(
    H: torch.Tensor,
    source_covariance: torch.Tensor,
    noise_power: float | torch.Tensor = 0.0,
    diagonal_loading: float = 0.0,
) -> torch.Tensor:
    """Simulate a cross-spectral matrix C = H S H^H + noise I.

    Parameters
    ----------
    H:
        Complex steering matrix, shape (M, N).
    source_covariance:
        Complex source covariance S, shape (N, N). A diagonal matrix gives the
        uncorrelated-monopole model assumed by classic DAMAS. Non-diagonal PSD
        matrices model coherent or partially coherent source fields.
    noise_power:
        White microphone noise power added to the diagonal.
    diagonal_loading:
        Extra numerical diagonal loading.
    """
    if H.ndim != 2:
        raise ValueError("H must have shape (M, N)")
    S = source_covariance.to(H.dtype)
    if S.shape != (H.shape[1], H.shape[1]):
        raise ValueError(f"source_covariance must have shape {(H.shape[1], H.shape[1])}")
    C = H @ S @ H.conj().transpose(-2, -1)
    load = noise_power + diagonal_loading
    if isinstance(load, torch.Tensor):
        load_value = load.to(C.real.dtype)
    else:
        load_value = torch.tensor(float(load), dtype=C.real.dtype, device=C.device)
    if torch.any(load_value != 0):
        C = C + load_value.to(C.dtype) * torch.eye(H.shape[0], dtype=C.dtype, device=H.device)
    # Hermitian symmetrization helps with numerical noise.
    return 0.5 * (C + C.conj().transpose(-2, -1))


def diagonal_source_covariance(power: torch.Tensor | object) -> torch.Tensor:
    """Create a diagonal source covariance matrix from a non-negative source map."""
    p = _to_tensor(power).flatten().clamp_min(0.0)
    return torch.diag(p).to(torch.complex64)


def coherent_source_covariance(
    power: torch.Tensor | object,
    coherence: float = 0.75,
    phase: Optional[torch.Tensor] = None,
    active_threshold: float = 1e-12,
) -> torch.Tensor:
    """Build a simple PSD covariance with independent + one coherent component.

    S = (1-rho) diag(power) + rho * v v^H, where |v_i| = sqrt(power_i).
    This models partially coherent sources without estimating a full NxN matrix.
    """
    p = _to_tensor(power).flatten().clamp_min(0.0)
    rho = float(max(0.0, min(1.0, coherence)))
    if phase is None:
        ph = torch.zeros_like(p)
    else:
        ph = _to_tensor(phase).flatten().to(p.dtype)
        if ph.shape != p.shape:
            raise ValueError("phase must have the same flattened shape as power")
    active = (p > active_threshold).to(p.dtype)
    v = torch.sqrt(p.clamp_min(0.0)) * active
    v_complex = v.to(torch.complex64) * torch.polar(torch.ones_like(ph), ph).to(torch.complex64)
    S = (1.0 - rho) * torch.diag(p).to(torch.complex64) + rho * torch.outer(v_complex, v_complex.conj())
    return S


def beamform(C: torch.Tensor, H: torch.Tensor, remove_diagonal: bool = False) -> torch.Tensor:
    """Conventional narrowband beamforming source map.

    With normalized H columns, y[n] = h_n^H C h_n. If `remove_diagonal=True`,
    the CSM diagonal is set to zero before evaluating the map, mimicking the
    diagonal-removal beamforming used to suppress microphone auto-noise.
    """
    if remove_diagonal:
        C = C.clone()
        idx = torch.arange(C.shape[-1], device=C.device)
        C[idx, idx] = 0.0
    Y = torch.einsum("mn,mp,pn->n", H.conj(), C, H)
    return Y.real.clamp_min(0.0)


def psf_matrix(H: torch.Tensor) -> torch.Tensor:
    """Point-spread-function matrix P[n, j] = |h_n^H h_j|^2."""
    G = H.conj().transpose(-2, -1) @ H
    P = torch.abs(G) ** 2
    # Normalize small numerical drift: diagonal should be one for normalized H.
    diag = torch.diag(P).clamp_min(1e-12)
    P = P / torch.sqrt(diag[:, None] * diag[None, :])
    return P.real


def damas_gauss_seidel(
    y: torch.Tensor,
    P: torch.Tensor,
    n_iter: int = 500,
    x0: Optional[torch.Tensor] = None,
    nonnegative: bool = True,
    sweep: str = "symmetric",
) -> torch.Tensor:
    """DAMAS-style non-negative Gauss-Seidel solver for P x = y.

    This is intentionally transparent and slow-ish. It is a baseline and a
    target for unrolled learned solvers, not an optimized production solver.
    """
    if y.ndim != 1:
        raise ValueError("y must be a vector")
    if P.shape != (y.numel(), y.numel()):
        raise ValueError("P must have shape (N, N)")
    x = torch.zeros_like(y) if x0 is None else x0.clone().to(y.dtype)
    diag = torch.diag(P).clamp_min(1e-12)
    N = y.numel()

    def update_order(indices):
        nonlocal x
        for i in indices:
            residual_without_i = torch.dot(P[i, :], x) - P[i, i] * x[i]
            xi = (y[i] - residual_without_i) / diag[i]
            x[i] = torch.clamp(xi, min=0.0) if nonnegative else xi

    for _ in range(int(n_iter)):
        update_order(range(N))
        if sweep == "symmetric":
            update_order(range(N - 1, -1, -1))
    return x



def damas_projected_gradient(
    y: torch.Tensor,
    P: torch.Tensor,
    n_iter: int = 400,
    x0: Optional[torch.Tensor] = None,
    step_size: Optional[float] = None,
    estimate_lipschitz_iter: int = 20,
    use_fista: bool = True,
) -> torch.Tensor:
    """Vectorized projected-gradient/FISTA solver for the DAMAS inverse problem.

    It solves the same non-negative least-squares objective behind DAMAS,

        min_x 0.5 ||P x - y||_2^2,  subject to x >= 0,

    but avoids the Python-level grid-point loop of Gauss-Seidel. This is useful
    for the 51 x 51 real wind-turbine grid where a transparent baseline must run
    reasonably fast. Use `damas_gauss_seidel` when exact classic DAMAS sweeps are
    required for small grids.
    """
    if y.ndim != 1:
        raise ValueError("y must be a vector")
    if P.shape != (y.numel(), y.numel()):
        raise ValueError("P must have shape (N, N)")
    x = torch.relu(y.clone()) if x0 is None else torch.relu(x0.clone().to(y.dtype))
    z = x.clone()
    t = torch.tensor(1.0, dtype=y.dtype, device=y.device)

    if step_size is None:
        # Estimate ||P^T P||_2 with a small power iteration. P is symmetric for
        # standard PSFs, but the expression below is robust to small deviations.
        v = torch.randn_like(y)
        v = v / torch.linalg.norm(v).clamp_min(1e-12)
        for _ in range(int(estimate_lipschitz_iter)):
            v = P.transpose(0, 1) @ (P @ v)
            v = v / torch.linalg.norm(v).clamp_min(1e-12)
        L = torch.dot(v, P.transpose(0, 1) @ (P @ v)).abs().clamp_min(1e-12)
        step = 0.95 / L
    else:
        step = torch.tensor(float(step_size), dtype=y.dtype, device=y.device)

    for _ in range(int(n_iter)):
        grad = P.transpose(0, 1) @ (P @ z - y)
        x_next = torch.relu(z - step * grad)
        if use_fista:
            t_next = 0.5 * (1.0 + torch.sqrt(1.0 + 4.0 * t * t))
            z = x_next + ((t - 1.0) / t_next) * (x_next - x)
            t = t_next
        else:
            z = x_next
        x = x_next
    return x


def sparse_covariance_fit(
    C: torch.Tensor,
    H: torch.Tensor,
    n_iter: int = 120,
    sparsity: float = 1e-3,
    off_diagonal: bool = True,
    x0: Optional[torch.Tensor] = None,
    l1_weights: Optional[torch.Tensor] = None,
    step_size: Optional[float] = None,
    estimate_lipschitz_iter: int = 20,
    use_fista: bool = True,
) -> torch.Tensor:
    """Sparse nonnegative diagonal covariance fitting baseline.

    Solves a LASSO-style acoustic covariance fit,

        min_x 0.5 ||A x - vec(C)||_2^2 + lambda ||w * x||_1,  x >= 0,

    where column j of A is vec(h_j h_j^H). When ``off_diagonal`` is true the
    CSM diagonal is excluded, matching common cross-spectral fitting practice
    for measured arrays with uncertain microphone auto-noise. ``l1_weights``
    defaults to one and is exposed for reweighted/SBL-style baselines.
    """
    if C.ndim != 2 or C.shape[0] != C.shape[1]:
        raise ValueError("C must have shape (M, M)")
    if H.ndim != 2 or H.shape[0] != C.shape[0]:
        raise ValueError("H must have shape (M, N) with the same microphone count as C")
    if float(sparsity) < 0.0:
        raise ValueError("sparsity must be non-negative")

    Hc = H.to(torch.complex64)
    Cc = 0.5 * (C.to(torch.complex64) + C.to(torch.complex64).conj().transpose(-2, -1))
    atoms = Hc[:, None, :] * Hc.conj()[None, :, :]
    if off_diagonal:
        mask = ~torch.eye(Cc.shape[0], dtype=torch.bool, device=Cc.device)
        A = atoms[mask, :]
        c = Cc[mask]
    else:
        A = atoms.reshape(-1, Hc.shape[1])
        c = Cc.reshape(-1)

    gram = (A.conj().transpose(0, 1) @ A).real
    rhs = (A.conj().transpose(0, 1) @ c).real
    x = torch.relu(rhs) if x0 is None else torch.relu(x0.clone().to(dtype=rhs.dtype, device=rhs.device))
    z = x.clone()
    t = torch.tensor(1.0, dtype=rhs.dtype, device=rhs.device)
    if l1_weights is None:
        weights = torch.ones_like(rhs)
    else:
        weights = l1_weights.flatten().to(dtype=rhs.dtype, device=rhs.device)
        if weights.shape != rhs.shape:
            raise ValueError("l1_weights must have the same flattened shape as the source grid")
        weights = weights.clamp_min(0.0)

    if step_size is None:
        v = torch.ones_like(rhs)
        v = v / torch.linalg.norm(v).clamp_min(1e-12)
        for _ in range(int(estimate_lipschitz_iter)):
            v = gram @ v
            v = v / torch.linalg.norm(v).clamp_min(1e-12)
        lipschitz = torch.dot(v, gram @ v).abs().clamp_min(1e-12)
        step = 0.95 / lipschitz
    else:
        step = torch.tensor(float(step_size), dtype=rhs.dtype, device=rhs.device)
    threshold = step * float(sparsity) * weights

    for _ in range(int(n_iter)):
        grad = gram @ z - rhs
        x_next = torch.relu(z - step * grad - threshold)
        if use_fista:
            t_next = 0.5 * (1.0 + torch.sqrt(1.0 + 4.0 * t * t))
            z = x_next + ((t - 1.0) / t_next) * (x_next - x)
            t = t_next
        else:
            z = x_next
        x = x_next
    return x.clamp_min(0.0)


def sparse_bayesian_covariance_fit(
    C: torch.Tensor,
    H: torch.Tensor,
    n_iter: int = 60,
    outer_iter: int = 5,
    sparsity: float = 1e-3,
    reweight_eps: float = 1e-2,
    off_diagonal: bool = True,
    x0: Optional[torch.Tensor] = None,
    step_size: Optional[float] = None,
    estimate_lipschitz_iter: int = 20,
    use_fista: bool = True,
) -> torch.Tensor:
    """SBL/ARD-inspired reweighted sparse diagonal covariance fitting.

    This is a stronger classical covariance-fitting baseline than a single
    LASSO pass. Each outer iteration solves a weighted nonnegative sparse
    covariance fit, then updates the per-grid weights as ``1 / (x + eps)`` so
    weak candidate sources receive stronger shrinkage while persistent sources
    keep low penalty. The objective remains physics-only and uses no learned
    parameters.
    """
    if int(outer_iter) < 1:
        raise ValueError("outer_iter must be at least 1")
    if float(reweight_eps) <= 0.0:
        raise ValueError("reweight_eps must be positive")

    x = None if x0 is None else x0.flatten().clone()
    weights: Optional[torch.Tensor] = None
    for _ in range(int(outer_iter)):
        x = sparse_covariance_fit(
            C,
            H,
            n_iter=int(n_iter),
            sparsity=float(sparsity),
            off_diagonal=bool(off_diagonal),
            x0=x,
            l1_weights=weights,
            step_size=step_size,
            estimate_lipschitz_iter=int(estimate_lipschitz_iter),
            use_fista=bool(use_fista),
        )
        positive = x[x > 0.0]
        if positive.numel() > 0:
            scale = torch.median(positive).clamp_min(1e-12)
        else:
            scale = torch.tensor(1.0, dtype=x.dtype, device=x.device)
        weights = 1.0 / (x / scale + float(reweight_eps))
        weights = weights / torch.mean(weights).clamp_min(1e-12)
    return x.clamp_min(0.0)


def _masked_best_scaled_relative_loss(C: torch.Tensor, C_hat: torch.Tensor, off_diagonal: bool) -> torch.Tensor:
    if off_diagonal:
        mask = ~torch.eye(C.shape[0], dtype=torch.bool, device=C.device)
        target = C[mask]
        pred = C_hat[mask]
    else:
        target = C.reshape(-1)
        pred = C_hat.reshape(-1)
    denom_pred = torch.sum(torch.abs(pred) ** 2).real.clamp_min(1e-20)
    alpha = (torch.sum(pred.conj() * target).real / denom_pred).clamp_min(0.0)
    denom = torch.linalg.norm(target).real.clamp_min(1e-20)
    return torch.linalg.norm(target - alpha * pred).real / denom


def _inverse_sigmoid(x: torch.Tensor) -> torch.Tensor:
    x = x.clamp(1e-4, 1.0 - 1e-4)
    return torch.log(x / (1.0 - x))


def _softplus_inverse(x: torch.Tensor) -> torch.Tensor:
    x = x.clamp_min(1e-8)
    return torch.log(torch.expm1(x).clamp_min(1e-8))


def gridless_covariance_fit(
    C: torch.Tensor,
    mic_positions: torch.Tensor | object,
    grid_points: torch.Tensor | object,
    cfg: ForwardModelConfig,
    *,
    initial_map: Optional[torch.Tensor] = None,
    n_sources: int = 4,
    steps: int = 120,
    lr: float = 0.06,
    splat_sigma_m: Optional[float] = None,
    off_diagonal: bool = True,
    sparsity_weight: float = 0.0,
) -> GridlessCovarianceFitResult:
    """Fit a small set of continuous incoherent sources to a CSM.

    This is a non-learned gridless covariance-fitting baseline. It initializes
    continuous source coordinates from peaks on a grid map, then optimizes
    source positions and nonnegative powers directly through the acoustic
    steering model. The returned continuous sources are splatted back to the
    supplied grid only for map-quality metrics and visualization.
    """
    if C.ndim != 2 or C.shape[0] != C.shape[1]:
        raise ValueError("C must have shape (M, M)")
    if int(n_sources) <= 0:
        raise ValueError("n_sources must be positive")
    if int(steps) < 0:
        raise ValueError("steps must be non-negative")

    Cc = 0.5 * (C.to(torch.complex64) + C.to(torch.complex64).conj().transpose(-2, -1))
    mic = _to_tensor(mic_positions, dtype=torch.float32).to(Cc.device)
    grid = _to_tensor(grid_points, dtype=torch.float32).to(Cc.device)
    if mic.ndim != 2 or mic.shape[-1] != 3:
        raise ValueError("mic_positions must have shape (M, 3)")
    if grid.ndim != 2 or grid.shape[-1] != 3:
        raise ValueError("grid_points must have shape (N, 3)")
    if mic.shape[0] != Cc.shape[0]:
        raise ValueError("mic_positions and C must use the same microphone count")

    n_grid = grid.shape[0]
    k = min(int(n_sources), int(n_grid))
    if initial_map is None:
        H_grid = steering_matrix(mic, grid, cfg)
        score = beamform(Cc, H_grid, remove_diagonal=bool(off_diagonal)).real
    else:
        score = _to_tensor(initial_map, dtype=torch.float32).flatten().to(Cc.device)
        if score.shape != (n_grid,):
            raise ValueError("initial_map must have one value per grid point")
    score = score.clamp_min(0.0)
    if float(torch.sum(score).detach().cpu()) <= 0.0:
        score = torch.ones_like(score)
    top = torch.topk(score, k=k).indices
    xy_min = torch.min(grid[:, :2], dim=0).values
    xy_max = torch.max(grid[:, :2], dim=0).values
    xy_span = (xy_max - xy_min).clamp_min(1e-6)
    init_xy01 = (grid[top, :2] - xy_min) / xy_span
    xy_param = torch.nn.Parameter(_inverse_sigmoid(init_xy01).detach())
    init_power = score[top] / score[top].mean().clamp_min(1e-8)
    power_param = torch.nn.Parameter(_softplus_inverse(init_power).detach())
    z_value = torch.mean(grid[:, 2]).detach()

    def current_positions_and_powers() -> tuple[torch.Tensor, torch.Tensor]:
        xy = xy_min + torch.sigmoid(xy_param) * xy_span
        z = torch.full((k, 1), float(z_value.detach().cpu()), dtype=xy.dtype, device=xy.device)
        positions = torch.cat([xy, z], dim=1)
        powers = torch.nn.functional.softplus(power_param).clamp_min(0.0)
        return positions, powers

    def current_csm() -> torch.Tensor:
        positions, powers = current_positions_and_powers()
        H_cont = steering_matrix(mic, positions, cfg)
        return (H_cont * powers.to(H_cont.dtype).unsqueeze(0)) @ H_cont.conj().transpose(-2, -1)

    initial_error = float(_masked_best_scaled_relative_loss(Cc, current_csm(), bool(off_diagonal)).detach().cpu())
    opt = torch.optim.Adam([xy_param, power_param], lr=float(lr))
    history: list[float] = []
    for _ in range(int(steps)):
        opt.zero_grad(set_to_none=True)
        positions, powers = current_positions_and_powers()
        H_cont = steering_matrix(mic, positions, cfg)
        C_hat = (H_cont * powers.to(H_cont.dtype).unsqueeze(0)) @ H_cont.conj().transpose(-2, -1)
        loss = _masked_best_scaled_relative_loss(Cc, C_hat, bool(off_diagonal))
        if sparsity_weight:
            loss = loss + float(sparsity_weight) * torch.mean(torch.sqrt(powers + 1e-12))
        loss.backward()
        opt.step()
        history.append(float(loss.detach().cpu()))

    positions, powers = current_positions_and_powers()
    C_final = current_csm()
    final_error = float(_masked_best_scaled_relative_loss(Cc, C_final, bool(off_diagonal)).detach().cpu())
    if splat_sigma_m is None:
        unique_x = torch.unique(grid[:, 0])
        unique_y = torch.unique(grid[:, 1])
        dx = torch.min(torch.diff(unique_x)).abs() if unique_x.numel() > 1 else torch.tensor(0.05, device=grid.device)
        dy = torch.min(torch.diff(unique_y)).abs() if unique_y.numel() > 1 else torch.tensor(0.05, device=grid.device)
        sigma = 0.85 * torch.minimum(dx, dy).clamp_min(1e-4)
    else:
        sigma = torch.tensor(float(splat_sigma_m), dtype=grid.dtype, device=grid.device).clamp_min(1e-4)
    d2 = torch.sum((grid[:, None, :2] - positions.detach()[None, :, :2]) ** 2, dim=-1)
    weights = torch.exp(-0.5 * d2 / (sigma**2))
    source_map = weights @ powers.detach().real
    return GridlessCovarianceFitResult(
        source_map=source_map.detach().clamp_min(0.0),
        positions=positions.detach(),
        powers=powers.detach(),
        initial_error=initial_error,
        final_error=final_error,
        loss_history=history,
    )


def clean_sc(
    C: torch.Tensor,
    H: torch.Tensor,
    n_iter: int = 20,
    loop_gain: float = 0.6,
    stop_fraction: float = 1e-3,
    remove_diagonal: bool = False,
    include_residual: bool = True,
) -> torch.Tensor:
    """CLEAN-SC-style coherent rank-one subtraction baseline.

    The routine repeatedly finds the peak of the residual beamforming map,
    estimates the coherent rank-one CSM component associated with that peak,
    subtracts a loop-gain fraction of it, and stores the component power at the
    peak grid location. By default the residual dirty map is added back, matching
    the restored-map convention used by CLEAN-style source maps and avoiding an
    unfair delta-only comparison against continuous source distributions.
    """
    if C.ndim != 2 or C.shape[0] != C.shape[1]:
        raise ValueError("C must have shape (M, M)")
    if H.ndim != 2 or H.shape[0] != C.shape[0]:
        raise ValueError("H must have shape (M, N) with the same microphone count as C")
    if not (0.0 < float(loop_gain) <= 1.0):
        raise ValueError("loop_gain must be in (0, 1]")

    residual = 0.5 * (C.clone().to(torch.complex64) + C.clone().to(torch.complex64).conj().transpose(-2, -1))
    clean_map = torch.zeros(H.shape[1], dtype=residual.real.dtype, device=H.device)
    first_peak: Optional[torch.Tensor] = None
    gain = torch.tensor(float(loop_gain), dtype=residual.real.dtype, device=H.device)

    for _ in range(int(n_iter)):
        dirty = beamform(residual, H, remove_diagonal=remove_diagonal)
        peak_power = torch.max(dirty).real.clamp_min(0.0)
        if first_peak is None:
            first_peak = peak_power.detach()
        if peak_power <= first_peak.clamp_min(1e-20) * float(stop_fraction):
            break
        peak_idx = int(torch.argmax(dirty).item())
        h = H[:, peak_idx]
        coherent_mode = residual @ h / torch.sqrt(peak_power.to(residual.real.dtype).clamp_min(1e-20)).to(residual.dtype)
        component = torch.outer(coherent_mode, coherent_mode.conj())
        residual = residual - gain.to(residual.dtype) * component
        residual = 0.5 * (residual + residual.conj().transpose(-2, -1))
        clean_map[peak_idx] = clean_map[peak_idx] + gain * peak_power
    if include_residual:
        clean_map = clean_map + beamform(residual, H, remove_diagonal=remove_diagonal)
    return clean_map.clamp_min(0.0)


def csm_consistency_loss(C: torch.Tensor, H: torch.Tensor, source_power: torch.Tensor) -> torch.Tensor:
    """Self-supervised physics loss for uncorrelated source maps."""
    S = diagonal_source_covariance(source_power)
    C_hat = simulate_csm(H, S)
    denom = torch.linalg.norm(C).clamp_min(1e-12)
    return torch.linalg.norm(C_hat - C) / denom


def coherent_csm_consistency_loss(C: torch.Tensor, H: torch.Tensor, L: torch.Tensor) -> torch.Tensor:
    """Physics loss when a low-rank coherent source covariance S = L L^H is used."""
    S = L.to(torch.complex64) @ L.to(torch.complex64).conj().transpose(-2, -1)
    C_hat = simulate_csm(H, S)
    denom = torch.linalg.norm(C).clamp_min(1e-12)
    return torch.linalg.norm(C_hat - C) / denom
