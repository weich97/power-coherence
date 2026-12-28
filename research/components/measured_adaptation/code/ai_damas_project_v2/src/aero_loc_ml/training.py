"""Training losses and metrics for learned acoustic source mapping."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def normalized_l1(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    return torch.mean(torch.sum(torch.abs(pred - target), dim=-1) / torch.sum(torch.abs(target), dim=-1).clamp_min(eps))


def log_power_mse(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    pred_log = torch.log10(torch.relu(pred) + eps)
    target_log = torch.log10(torch.relu(target) + eps)
    return F.mse_loss(pred_log, target_log)


def total_variation_2d(x: torch.Tensor, grid_shape: tuple[int, int]) -> torch.Tensor:
    squeeze = False
    if x.ndim == 1:
        x = x[None, :]
        squeeze = True
    ny, nx = grid_shape
    img = x.view(-1, 1, ny, nx)
    tv_x = torch.mean(torch.abs(img[:, :, :, 1:] - img[:, :, :, :-1]))
    tv_y = torch.mean(torch.abs(img[:, :, 1:, :] - img[:, :, :-1, :]))
    return tv_x + tv_y


def peak_location_error(pred: torch.Tensor, target: torch.Tensor, grid_points_xy: torch.Tensor) -> torch.Tensor:
    """Euclidean error between the strongest predicted and true grid locations."""
    if pred.ndim == 1:
        pred = pred[None, :]
        target = target[None, :]
    pred_idx = torch.argmax(pred, dim=-1)
    target_idx = torch.argmax(target, dim=-1)
    xy = grid_points_xy.to(pred.device, dtype=pred.dtype)
    return torch.linalg.norm(xy[pred_idx] - xy[target_idx], dim=-1).mean()


def peak_centroid_error(
    pred: torch.Tensor,
    target: torch.Tensor,
    grid_points_xy: torch.Tensor,
    grid_shape: tuple[int, int],
    window: int = 1,
) -> torch.Tensor:
    """Sub-pixel peak error: power-weighted centroid in a window around each argmax.

    Same readout applied to prediction and target, so a peak that sits on the
    correct lobe but is quantized to a neighbouring pixel is not counted as a
    localization failure, while a peak on the wrong lobe still is.
    """
    if pred.ndim == 1:
        pred = pred[None, :]
        target = target[None, :]
    ny, nx = int(grid_shape[0]), int(grid_shape[1])
    xy = grid_points_xy.to(pred.device, dtype=pred.dtype)

    def centroids(maps: torch.Tensor) -> torch.Tensor:
        idx = torch.argmax(maps, dim=-1)
        rows, cols = torch.div(idx, nx, rounding_mode="floor"), idx % nx
        out = []
        for i in range(maps.shape[0]):
            r0, r1 = int(max(rows[i] - window, 0)), int(min(rows[i] + window + 1, ny))
            c0, c1 = int(max(cols[i] - window, 0)), int(min(cols[i] + window + 1, nx))
            grid_idx = torch.stack(
                [
                    torch.arange(r0, r1, device=maps.device).repeat_interleave(c1 - c0) * nx
                    + torch.arange(c0, c1, device=maps.device).repeat(r1 - r0)
                ]
            )[0]
            w = torch.relu(maps[i][grid_idx])
            total = w.sum().clamp_min(1e-12)
            out.append((w[:, None] * xy[grid_idx]).sum(dim=0) / total)
        return torch.stack(out)

    return torch.linalg.norm(centroids(pred) - centroids(target), dim=-1).mean()


def peak_to_support_error(
    pred: torch.Tensor,
    target: torch.Tensor,
    grid_points_xy: torch.Tensor,
    threshold_db: float = -12.0,
    eps: float = 1e-12,
) -> torch.Tensor:
    """Distance from the predicted peak to the nearest high-level target support pixel.

    This is a localization diagnostic for extended sources: a predicted peak on
    the same line, arc, or blade support should not be penalized only because it
    does not coincide with the single brightest target pixel.
    """
    if pred.ndim == 1:
        pred = pred[None, :]
        target = target[None, :]
    pred_idx = torch.argmax(pred, dim=-1)
    xy = grid_points_xy.to(pred.device, dtype=pred.dtype)
    target_db = 10.0 * torch.log10(torch.relu(target) + float(eps))
    support = target_db >= (torch.max(target_db, dim=-1, keepdim=True).values + float(threshold_db))
    errors = []
    for i in range(pred.shape[0]):
        support_i = support[i]
        if not bool(torch.any(support_i)):
            support_i = torch.zeros_like(support_i)
            support_i[torch.argmax(target[i])] = True
        distances = torch.linalg.norm(xy[support_i] - xy[pred_idx[i]], dim=-1)
        errors.append(torch.min(distances))
    return torch.stack(errors).mean()


def dynamic_range_false_positive_rate(
    pred: torch.Tensor,
    target: torch.Tensor,
    threshold_db: float = -20.0,
    eps: float = 1e-12,
) -> torch.Tensor:
    """Fraction of high-level predicted pixels outside the target support.

    Pixels within `threshold_db` of the prediction peak are treated as active.
    Target support is defined similarly from the target map.
    """
    if pred.ndim == 1:
        pred = pred[None, :]
        target = target[None, :]
    pred_db = 10.0 * torch.log10(torch.relu(pred) + eps)
    tgt_db = 10.0 * torch.log10(torch.relu(target) + eps)
    pred_active = pred_db >= (torch.max(pred_db, dim=-1, keepdim=True).values + threshold_db)
    tgt_active = tgt_db >= (torch.max(tgt_db, dim=-1, keepdim=True).values + threshold_db)
    fp = pred_active & (~tgt_active)
    return fp.sum(dim=-1).float().div(pred_active.sum(dim=-1).clamp_min(1).float()).mean()


def source_mapping_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    grid_shape: tuple[int, int],
    l1_weight: float = 1.0,
    log_weight: float = 0.2,
    tv_weight: float = 0.0,
) -> torch.Tensor:
    return (
        l1_weight * normalized_l1(pred, target)
        + log_weight * log_power_mse(pred, target)
        + tv_weight * total_variation_2d(pred, grid_shape)
    )
