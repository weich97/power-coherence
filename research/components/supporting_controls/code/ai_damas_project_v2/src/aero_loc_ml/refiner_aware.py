"""Matched refinement utilities for power--coherence experiments.

This module deliberately supports both the legacy ``diag(p) + L L*`` model
and the diagonal-preserving power--coherence model.  The same objective and
gradient-descent update are used for both so representation and terminal-loss
effects can be isolated in a 2x2 experiment.
"""
from __future__ import annotations

from typing import Literal

import torch

from .power_coherence import (
    normalize_nonnegative_power,
    power_coherence_covariance,
    power_coherence_csm,
)


Representation = Literal["legacy", "power_coherence", "power_coherence_gated"]


def best_scaled_relative_error(observed: torch.Tensor, predicted: torch.Tensor) -> torch.Tensor:
    """Mean best-scaled relative Frobenius error for one CSM or a batch."""
    if observed.shape != predicted.shape or observed.ndim < 2:
        raise ValueError(f"CSM shapes must match and be matrices: {observed.shape}, {predicted.shape}")
    matrix_dims = (-2, -1)
    denominator_hat = torch.sum(torch.abs(predicted) ** 2, dim=matrix_dims).real.clamp_min(1e-20)
    scale = (
        torch.sum(predicted.conj() * observed, dim=matrix_dims).real / denominator_hat
    ).clamp_min(0.0)
    residual = observed - scale[..., None, None].to(predicted.dtype) * predicted
    denominator = torch.linalg.matrix_norm(observed).real.clamp_min(1e-20)
    return torch.mean(torch.linalg.matrix_norm(residual).real / denominator)


def map_shape_loss(predicted: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Normalized L1 plus cross-entropy map loss used for every arm."""
    predicted_n = normalize_nonnegative_power(predicted)
    target_n = normalize_nonnegative_power(target)
    l1 = torch.mean(torch.sum(torch.abs(predicted_n - target_n), dim=-1))
    cross_entropy = -torch.mean(torch.sum(target_n * torch.log(predicted_n.clamp_min(1e-8)), dim=-1))
    return 0.60 * l1 + cross_entropy


def map_anchor_divergence(predicted: torch.Tensor, anchor: torch.Tensor) -> torch.Tensor:
    """A nonnegative map anchor whose value and gradient vanish at equality."""
    predicted_n = normalize_nonnegative_power(predicted).clamp_min(1e-8)
    anchor_n = normalize_nonnegative_power(anchor).clamp_min(1e-8)
    l1 = torch.mean(torch.sum(torch.abs(predicted_n - anchor_n), dim=-1))
    kl = torch.mean(
        torch.sum(anchor_n * (torch.log(anchor_n) - torch.log(predicted_n)), dim=-1)
    )
    return 0.60 * l1 + kl


def _adam_update(
    parameter: torch.Tensor,
    gradient: torch.Tensor,
    first_moment: torch.Tensor,
    second_moment: torch.Tensor,
    *,
    step: int,
    step_size: float,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Functional Adam update, including rotationally invariant complex scale."""
    first_moment = beta1 * first_moment + (1.0 - beta1) * gradient
    gradient_sq = torch.abs(gradient) ** 2 if gradient.is_complex() else gradient**2
    second_moment = beta2 * second_moment + (1.0 - beta2) * gradient_sq.real
    first_hat = first_moment / (1.0 - beta1**int(step))
    second_hat = second_moment / (1.0 - beta2**int(step))
    updated = parameter - float(step_size) * first_hat / (torch.sqrt(second_hat) + float(eps))
    return updated, first_moment, second_moment


def legacy_covariance(power: torch.Tensor, raw_factor: torch.Tensor) -> torch.Tensor:
    """Legacy covariance ``diag(p) + L L*`` for a supplied factor coordinate."""
    normalized = normalize_nonnegative_power(power)
    factor = (
        raw_factor
        if raw_factor.is_complex()
        else torch.complex(raw_factor, torch.zeros_like(raw_factor))
    )
    return torch.diag_embed(normalized).to(factor.dtype) + factor @ factor.conj().transpose(-2, -1)


def representation_covariance(
    power: torch.Tensor,
    raw_factor: torch.Tensor,
    representation: Representation,
) -> torch.Tensor:
    if representation == "legacy":
        return legacy_covariance(power, raw_factor)
    if representation == "power_coherence":
        return power_coherence_covariance(power, raw_factor)
    if representation == "power_coherence_gated":
        return power_coherence_covariance(power, raw_factor, coherence_gate_exponent=1.0)
    raise ValueError(f"unknown representation: {representation}")


def representation_power_map(
    power: torch.Tensor,
    raw_factor: torch.Tensor,
    representation: Representation,
) -> torch.Tensor:
    """Return the normalized covariance diagonal seen as the source map."""
    normalized = normalize_nonnegative_power(power)
    if representation == "legacy":
        diagonal = normalized + torch.sum(torch.abs(raw_factor) ** 2, dim=-1).real
        return normalize_nonnegative_power(diagonal)
    if representation in ("power_coherence", "power_coherence_gated"):
        return normalized
    raise ValueError(f"unknown representation: {representation}")


def representation_csm(
    steering: torch.Tensor,
    power: torch.Tensor,
    raw_factor: torch.Tensor,
    representation: Representation,
) -> torch.Tensor:
    """Project a representation to the microphone CSM."""
    if representation == "legacy":
        normalized = normalize_nonnegative_power(power)
        factor = raw_factor.to(steering.dtype)
        projected = steering @ factor
        coherent = projected @ projected.conj().transpose(-2, -1)
        diagonal = (
            steering * normalized.to(steering.dtype).unsqueeze(-2)
        ) @ steering.conj().transpose(-2, -1)
        return coherent + diagonal
    if representation == "power_coherence":
        return power_coherence_csm(steering, power, raw_factor)
    if representation == "power_coherence_gated":
        return power_coherence_csm(
            steering, power, raw_factor, coherence_gate_exponent=1.0
        )
    raise ValueError(f"unknown representation: {representation}")


def differentiable_refine(
    observed_csm: torch.Tensor,
    steering: torch.Tensor,
    initial_power: torch.Tensor,
    initial_factor: torch.Tensor,
    *,
    representation: Representation,
    steps: int,
    step_size: float,
    anchor_weight: float,
    create_graph: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run matched fixed-step refinement and return map, CSM, and inner loss.

    With ``create_graph=True``, gradients of a terminal loss flow through every
    update into the initializer.  Inputs should be detached first for ordinary
    evaluation with ``create_graph=False``.
    """
    if int(steps) < 0:
        raise ValueError("steps must be nonnegative")
    if float(step_size) <= 0.0:
        raise ValueError("step_size must be positive")
    if float(anchor_weight) < 0.0:
        raise ValueError("anchor_weight must be nonnegative")
    if observed_csm.shape[0] != initial_power.shape[0]:
        raise ValueError("batch dimensions do not match")

    normalized = normalize_nonnegative_power(initial_power)
    logits = torch.log(normalized.clamp_min(1e-8))
    factor = initial_factor
    if not logits.requires_grad:
        logits = logits.detach().requires_grad_(True)
    if not factor.requires_grad:
        factor = factor.detach().requires_grad_(True)
    anchor_map = representation_power_map(normalized, factor, representation)
    first_logits = torch.zeros_like(logits)
    second_logits = torch.zeros_like(logits)
    first_factor = torch.zeros_like(factor)
    second_factor = torch.zeros_like(factor.real)

    inner_loss = torch.zeros((), dtype=normalized.dtype, device=normalized.device)
    for step_index in range(1, int(steps) + 1):
        current_power = torch.softmax(logits, dim=-1)
        current_csm = representation_csm(steering, current_power, factor, representation)
        current_map = representation_power_map(current_power, factor, representation)
        inner_loss = best_scaled_relative_error(observed_csm, current_csm)
        inner_loss = inner_loss + float(anchor_weight) * map_anchor_divergence(current_map, anchor_map)
        grad_logits, grad_factor = torch.autograd.grad(
            inner_loss,
            (logits, factor),
            create_graph=bool(create_graph),
        )
        logits, first_logits, second_logits = _adam_update(
            logits,
            grad_logits,
            first_logits,
            second_logits,
            step=step_index,
            step_size=float(step_size),
        )
        factor, first_factor, second_factor = _adam_update(
            factor,
            grad_factor,
            first_factor,
            second_factor,
            step=step_index,
            step_size=float(step_size),
        )

    final_power = torch.softmax(logits, dim=-1)
    final_csm = representation_csm(steering, final_power, factor, representation)
    final_map = representation_power_map(final_power, factor, representation)
    if int(steps) == 0:
        inner_loss = best_scaled_relative_error(observed_csm, final_csm)
        inner_loss = inner_loss + float(anchor_weight) * map_anchor_divergence(final_map, anchor_map)
    return final_map, final_csm, inner_loss
