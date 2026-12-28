"""Supplementary paired controls with separate power and factor learning rates."""
from __future__ import annotations

import math
import time
from typing import Any

import torch

from .power_coherence import normalize_nonnegative_power
from .projective_covariance_control import (
    _adam_update, _strict_normalized_power, covariance_diagonal_map,
    projective_objective, trace_normalized_csm,
)


def map_metrics(prediction: torch.Tensor, target: torch.Tensor) -> dict[str, torch.Tensor]:
    """Per-observation map metrics using the existing peak-minus-20-dB rule."""
    if prediction.shape != target.shape or prediction.ndim != 2:
        raise ValueError("Maps must have equal (observations, pixels) shapes")
    if not bool(torch.isfinite(prediction).all() and torch.isfinite(target).all()):
        raise FloatingPointError("Nonfinite map")
    p = normalize_nonnegative_power(prediction)
    t = normalize_nonnegative_power(target)
    masks = []
    for values in (p, t):
        db = 10.0 * torch.log10(torch.relu(values) + 1e-12)
        masks.append((db >= db.amax(dim=-1, keepdim=True) - 20.0) & (values.amax(dim=-1, keepdim=True) > 0))
    predicted, truth = masks
    tp = (predicted & truth).sum(-1).float()
    predicted_size = predicted.sum(-1).float()
    truth_size = truth.sum(-1).float()
    union = (predicted | truth).sum(-1).float()
    return dict(shape_l1=(p-t).abs().sum(-1),
        fp_m20=(predicted & ~truth).sum(-1).float() / predicted_size.clamp_min(1),
        recall_m20=torch.where(truth_size > 0, tp / truth_size.clamp_min(1), torch.ones_like(tp)),
        iou_m20=torch.where(union > 0, tp / union.clamp_min(1), torch.ones_like(tp)))


def endpoint(observed: torch.Tensor, steering: torch.Tensor, power: torch.Tensor,
             factor: torch.Tensor, representation: str, anchor: torch.Tensor,
             weight: float, target: torch.Tensor) -> tuple[dict[str, list[float]], torch.Tensor]:
    with torch.no_grad():
        source_map = covariance_diagonal_map(power, factor, representation)
        values = map_metrics(source_map, target)
        objectives = [projective_objective(observed[i], steering[i], power[i], factor[i],
            representation=representation, anchor_map=anchor[i], anchor_weight=weight)
            for i in range(len(observed))]
        for index, name in enumerate(("objective", "csm_error", "anchor_divergence")):
            values[name] = torch.stack([item[index] for item in objectives])
        values["weighted_anchor"] = float(weight) * values["anchor_divergence"]
        if not all(bool(torch.isfinite(value).all()) for value in values.values()):
            raise FloatingPointError("Nonfinite endpoint")
        return {name: value.cpu().tolist() for name, value in values.items()}, source_map.detach().cpu()


def refine(observed: torch.Tensor, steering: torch.Tensor, initial_power: torch.Tensor,
           initial_factor: torch.Tensor, *, representation: str, anchor: torch.Tensor,
           target: torch.Tensor, anchor_weight: float, power_lr: float, factor_lr: float,
           updates: tuple[int, ...] = (0, 20, 80)) -> dict[str, Any]:
    """Run the frozen complex Adam convention with one rate per parameter block.

    Target maps enter endpoint reporting only, never the objective or gradient.
    Rates on the diagonal reproduce the original one-rate update sequence.
    """
    if representation not in ("legacy", "power_coherence"):
        raise ValueError("Unknown parameterization")
    if any(not math.isfinite(value) or value <= 0 for value in (power_lr, factor_lr)):
        raise ValueError("Learning rates must be finite and positive")
    if not updates or updates[0] != 0 or tuple(sorted(set(updates))) != updates:
        raise ValueError("Update checkpoints must be sorted, unique, and start at zero")
    if not math.isfinite(anchor_weight) or anchor_weight < 0:
        raise ValueError("Invalid anchor weight")
    logits = torch.log(_strict_normalized_power(initial_power)).detach().requires_grad_(True)
    factor = initial_factor.detach().clone().requires_grad_(True)
    anchor = _strict_normalized_power(anchor).detach()
    moments = [torch.zeros_like(logits), torch.zeros_like(logits),
               torch.zeros_like(factor), torch.zeros_like(factor.real)]
    records, maps = [], []
    started = time.perf_counter()
    for update in range(updates[-1] + 1):
        power = torch.softmax(logits, dim=-1)
        if not bool(torch.isfinite(power).all() and (power > 0).all() and torch.isfinite(factor).all()):
            raise FloatingPointError(f"Refinement left the finite positive interior at update {update}")
        if update in updates:
            metrics, source_map = endpoint(observed, steering, power, factor, representation,
                                            anchor, anchor_weight, target)
            records.append(dict(updates=update, metrics=metrics, elapsed_seconds=time.perf_counter()-started))
            maps.append(source_map)
        if update == updates[-1]:
            break
        loss = projective_objective(observed, steering, power, factor, representation=representation,
                                    anchor_map=anchor, anchor_weight=anchor_weight)[0]
        gp, gf = torch.autograd.grad(loss, (logits, factor))
        if not bool(torch.isfinite(gp).all() and torch.isfinite(gf).all()):
            raise FloatingPointError(f"Nonfinite gradient at update {update}")
        logits, moments[0], moments[1] = _adam_update(logits, gp, moments[0], moments[1],
            step=update+1, step_size=power_lr, beta1=0.9, beta2=0.999, epsilon=1e-8)
        factor, moments[2], moments[3] = _adam_update(factor, gf, moments[2], moments[3],
            step=update+1, step_size=factor_lr, beta1=0.9, beta2=0.999, epsilon=1e-8)
        logits = logits.detach().requires_grad_(True)
        factor = factor.detach().requires_grad_(True)
    with torch.no_grad():
        prediction = trace_normalized_csm(steering, torch.softmax(logits, -1), factor, representation)
    return dict(records=records, maps=maps, final_csm=prediction.detach().cpu(),
                final_factor=factor.detach().cpu(), final_power=torch.softmax(logits, -1).detach().cpu())
