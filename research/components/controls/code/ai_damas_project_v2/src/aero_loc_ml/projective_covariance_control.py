"""Fair projective-coordinate controls for covariance refinement.

The conventional ``diag(q) + L L*`` and power--coherence constructions are
bijective up to a positive scalar on the finite, strictly positive
diagonal-residual interior; their closures coincide.  This module provides
coordinate conversions on that interior, trace-normalized physical states,
and a shared covariance-level refinement objective.  It is separate from the
existing power--coherence implementation so the two experiments retain
distinct mathematical contracts.
"""
from __future__ import annotations

import math
from typing import Any, Literal

import torch

from .power_coherence import (
    bounded_row_coherence,
)
from .refiner_aware import (
    best_scaled_relative_error,
    map_anchor_divergence,
    representation_covariance,
    representation_csm,
    representation_power_map,
)


Representation = Literal["legacy", "power_coherence"]
Origin = Literal["legacy", "power_coherence"]


def projective_equivalence_metadata() -> dict[str, str]:
    """Return the algebraic equivalence used by every control artifact."""
    return {
        "legacy_to_power_coherence": (
            "For strictly positive q in S_l=diag(q)+LL*, t=trace(S_l), "
            "set p_i=(q_i+||L_i||^2)/t "
            "and Z_i=L_i/sqrt(q_i); then S_PC(p,Z)=S_l/t."
        ),
        "power_coherence_to_legacy": (
            "For S_PC=diag(d)+WW*, c=sum_i d_i, set q=d/c and L=W/sqrt(c); "
            "then diag(q)+LL*=S_PC/c."
        ),
        "consequence": (
            "With a fitted positive CSM scale, both rank-r constructions parameterize the same "
            "projective covariance family in the strictly positive diagonal-residual interior "
            "and have the same closure; a controlled difference is an optimization-coordinate "
            "effect, not a representational-capacity effect."
        ),
    }


def _require_factor_shape(power: torch.Tensor, factor: torch.Tensor) -> None:
    if power.ndim < 1 or factor.ndim < 2:
        raise ValueError("power and factor must have source and rank dimensions")
    if power.shape[:-1] != factor.shape[:-2] or power.shape[-1] != factor.shape[-2]:
        raise ValueError(f"incompatible power/factor shapes: {power.shape}, {factor.shape}")
    if not bool(torch.all(torch.isfinite(power))):
        raise ValueError("power coordinates must be finite")
    if not bool(torch.all(torch.isfinite(factor))):
        raise ValueError("factor coordinates must be finite")


def _strict_normalized_power(power: torch.Tensor) -> torch.Tensor:
    """Normalize a finite, strictly positive real coordinate vector."""
    if power.is_complex() and not bool(torch.all(power.imag == 0.0)):
        raise ValueError("power coordinates must be real")
    real = power.real
    if not bool(torch.all(torch.isfinite(real))):
        raise ValueError("power coordinates must be finite")
    if bool(torch.any(real <= 0.0)):
        raise ValueError("projective control requires strictly positive power coordinates")
    scale = torch.amax(real, dim=-1, keepdim=True)
    scaled = real / scale
    mass = torch.sum(scaled, dim=-1, keepdim=True)
    if not bool(torch.all(torch.isfinite(mass))) or bool(torch.any(mass <= 0.0)):
        raise ValueError("power coordinates must have finite positive mass")
    normalized = scaled / mass
    if not bool(torch.all(torch.isfinite(normalized))) or bool(torch.any(normalized <= 0.0)):
        raise ValueError("normalized power left the strictly positive finite interior")
    return normalized


def _require_finite_derived(label: str, *values: torch.Tensor) -> None:
    if any(not bool(torch.all(torch.isfinite(value))) for value in values):
        raise FloatingPointError(f"{label} produced a non-finite derived quantity")


def _require_finite_observation(observed_csm: torch.Tensor, steering: torch.Tensor) -> None:
    if not bool(torch.all(torch.isfinite(observed_csm))):
        raise ValueError("observed CSM must be finite")
    if not bool(torch.all(torch.isfinite(steering))):
        raise ValueError("steering matrix must be finite")


def representation_trace(
    power: torch.Tensor,
    factor: torch.Tensor,
    representation: Representation,
) -> torch.Tensor:
    """Return the source-covariance trace for the supplied coordinates."""
    _require_factor_shape(power, factor)
    _strict_normalized_power(power)
    if representation == "legacy":
        # The strict normalized power has unit sum.
        trace = 1.0 + torch.sum(torch.abs(factor) ** 2, dim=(-2, -1)).real
        _require_finite_derived("legacy trace", trace)
        return trace
    if representation == "power_coherence":
        return torch.ones(power.shape[:-1], dtype=power.real.dtype, device=power.device)
    raise ValueError(f"unknown representation: {representation}")


def trace_normalized_covariance(
    power: torch.Tensor,
    factor: torch.Tensor,
    representation: Representation,
) -> torch.Tensor:
    """Return a unit-trace covariance, removing the fitted-scale gauge."""
    normalized = _strict_normalized_power(power)
    covariance = representation_covariance(normalized, factor, representation)
    _require_finite_derived("source covariance", covariance)
    trace = representation_trace(power, factor, representation)
    return covariance / trace[..., None, None].to(covariance.dtype)


def trace_normalized_csm(
    steering: torch.Tensor,
    power: torch.Tensor,
    factor: torch.Tensor,
    representation: Representation,
) -> torch.Tensor:
    """Project the unit-trace covariance without changing its physical state."""
    if not bool(torch.all(torch.isfinite(steering))):
        raise ValueError("steering matrix must be finite")
    normalized = _strict_normalized_power(power)
    predicted = representation_csm(steering, normalized, factor, representation)
    _require_finite_derived("projected CSM", predicted)
    trace = representation_trace(power, factor, representation)
    return predicted / trace[..., None, None].to(predicted.dtype)


def covariance_diagonal_map(
    power: torch.Tensor,
    factor: torch.Tensor,
    representation: Representation,
) -> torch.Tensor:
    """Return ``diag(S) / trace(S)`` for either coordinate system."""
    normalized = _strict_normalized_power(power)
    return representation_power_map(normalized, factor, representation)


def legacy_to_power_coherence_coordinates(
    power: torch.Tensor,
    legacy_factor: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Map legacy coordinates to the identical unit-trace covariance.

    If ``S_l = diag(q) + L L*`` and ``t = trace(S_l)``, the returned
    power--coherence coordinates represent exactly ``S_l / t``.  The finite
    coordinate map is defined on the strictly positive diagonal-residual
    interior; boundary points belong to the common closure but are rejected.
    """
    _require_factor_shape(power, legacy_factor)
    q = _strict_normalized_power(power)
    row_energy = torch.sum(torch.abs(legacy_factor) ** 2, dim=-1).real
    _require_finite_derived("legacy row energy", row_energy)
    denominator = torch.sqrt(q).to(legacy_factor.dtype)
    raw_coherence = legacy_factor / denominator.unsqueeze(-1)
    trace = 1.0 + torch.sum(row_energy, dim=-1, keepdim=True)
    diagonal = q + row_energy
    covariance_power = diagonal / trace
    _require_finite_derived(
        "legacy-to-power--coherence mapping",
        raw_coherence,
        trace,
        diagonal,
        covariance_power,
    )
    return covariance_power, raw_coherence


def power_coherence_to_legacy_coordinates(
    power: torch.Tensor,
    raw_coherence: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Map power--coherence coordinates to the same projective covariance.

    The returned legacy covariance differs by one positive scalar; its
    trace-normalized version is exactly the input covariance.
    """
    _require_factor_shape(power, raw_coherence)
    p = _strict_normalized_power(power)
    bounded, residual = bounded_row_coherence(raw_coherence)
    _require_finite_derived("bounded coherence", bounded, residual)
    if torch.any(residual <= 0.0):
        raise ValueError("power--coherence state lies outside the finite-coordinate interior")
    diagonal_residual = p * residual.to(p.dtype)
    residual_mass = torch.sum(diagonal_residual, dim=-1, keepdim=True)
    if bool(torch.any(residual_mass <= 0.0)):
        raise ValueError("power--coherence state has zero numerical diagonal-residual mass")
    legacy_power = diagonal_residual / residual_mass
    scaled_factor = torch.sqrt(p).to(bounded.dtype).unsqueeze(-1) * bounded
    legacy_factor = scaled_factor / torch.sqrt(residual_mass).to(bounded.dtype).unsqueeze(-1)
    _require_finite_derived(
        "power--coherence-to-legacy mapping",
        diagonal_residual,
        residual_mass,
        legacy_power,
        legacy_factor,
    )
    return legacy_power, legacy_factor


def matched_initial_coordinates(
    power: torch.Tensor,
    factor: torch.Tensor,
    *,
    origin: Origin,
) -> dict[Representation, tuple[torch.Tensor, torch.Tensor]]:
    """Return both coordinate descriptions of one initial covariance."""
    if origin == "legacy":
        legacy = (_strict_normalized_power(power), factor)
        separated = legacy_to_power_coherence_coordinates(*legacy)
    elif origin == "power_coherence":
        separated = (_strict_normalized_power(power), factor)
        legacy = power_coherence_to_legacy_coordinates(*separated)
    else:
        raise ValueError(f"unknown coordinate origin: {origin}")
    return {"legacy": legacy, "power_coherence": separated}


def projective_objective(
    observed_csm: torch.Tensor,
    steering: torch.Tensor,
    power: torch.Tensor,
    factor: torch.Tensor,
    *,
    representation: Representation,
    anchor_map: torch.Tensor,
    anchor_weight: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Evaluate the common CSM-plus-covariance-diagonal objective."""
    if not math.isfinite(float(anchor_weight)) or float(anchor_weight) < 0.0:
        raise ValueError("anchor_weight must be nonnegative")
    _require_finite_observation(observed_csm, steering)
    predicted_csm = trace_normalized_csm(steering, power, factor, representation)
    source_map = covariance_diagonal_map(power, factor, representation)
    anchor = _strict_normalized_power(anchor_map)
    csm_loss = best_scaled_relative_error(observed_csm, predicted_csm)
    anchor_loss = map_anchor_divergence(source_map, anchor)
    objective = csm_loss + float(anchor_weight) * anchor_loss
    _require_finite_derived("projective objective", objective, csm_loss, anchor_loss)
    return objective, csm_loss, anchor_loss


def empirical_directional_curvature(
    observed_csm: torch.Tensor,
    steering: torch.Tensor,
    initial_power: torch.Tensor,
    initial_factor: torch.Tensor,
    *,
    representation: Representation,
    anchor_map: torch.Tensor,
    anchor_weight: float,
    directions: int,
    radius: float,
    seed: int,
) -> dict[str, Any]:
    """Estimate local curvature spread of the smooth objective component.

    This is a bounded empirical diagnostic, not a Hessian condition number.
    Central second differences are evaluated along deterministic, unit-norm
    directions in the joint power-logit and complex-factor coordinates.  The
    two coordinate blocks receive equal norm so the much larger factor block
    does not dominate by dimension alone.  The nonsmooth L1 anchor term is
    excluded; the diagnostic uses the CSM loss plus the smooth KL anchor term.
    The same seed gives the same directions for two shape-matched
    representations.
    """
    if initial_power.ndim != 1 or initial_factor.ndim != 2:
        raise ValueError("directional curvature expects one unbatched covariance state")
    if int(directions) < 3 or int(directions) > 64:
        raise ValueError("directions must be between 3 and 64")
    if not 1e-5 <= float(radius) <= 0.125:
        raise ValueError("central radius must lie in [1e-5, 0.125]")
    _require_finite_observation(observed_csm, steering)
    normalized = _strict_normalized_power(initial_power).to(torch.float64)
    logits = torch.log(normalized).detach()
    factor = initial_factor.detach().to(torch.complex128)
    anchor = _strict_normalized_power(anchor_map).detach().to(torch.float64)
    observed = observed_csm.detach().to(torch.complex128)
    steering_high_precision = steering.detach().to(torch.complex128)

    def value(logit_value: torch.Tensor, factor_value: torch.Tensor) -> torch.Tensor:
        power_value = torch.softmax(logit_value, dim=-1)
        predicted_csm = trace_normalized_csm(
            steering_high_precision, power_value, factor_value, representation
        )
        source_map = covariance_diagonal_map(power_value, factor_value, representation)
        source_map = _strict_normalized_power(source_map)
        anchor_n = _strict_normalized_power(anchor)
        predicted_energy = torch.sum(torch.abs(predicted_csm) ** 2).real.clamp_min(1e-30)
        fitted_scale = torch.clamp(
            torch.sum((predicted_csm.conj() * observed).real) / predicted_energy,
            min=0.0,
        )
        residual = observed - fitted_scale.to(predicted_csm.dtype) * predicted_csm
        csm_loss = torch.sum(torch.abs(residual) ** 2).real / torch.sum(
            torch.abs(observed) ** 2
        ).real.clamp_min(1e-30)
        kl_anchor = torch.mean(
            torch.sum(anchor_n * (torch.log(anchor_n) - torch.log(source_map)), dim=-1)
        )
        return (csm_loss + float(anchor_weight) * kl_anchor).detach()

    generator = torch.Generator(device=logits.device)
    generator.manual_seed(int(seed))
    center = value(logits, factor)
    radii = (0.5 * float(radius), float(radius), 2.0 * float(radius))
    curvatures_by_radius: dict[float, list[torch.Tensor]] = {value: [] for value in radii}
    for _ in range(int(directions)):
        logit_direction = torch.randn(
            logits.shape,
            generator=generator,
            device=logits.device,
            dtype=logits.dtype,
        )
        # Remove the softmax gauge direction before joint normalization.
        logit_direction = logit_direction - torch.mean(logit_direction)
        factor_real = torch.randn(
            factor.shape,
            generator=generator,
            device=factor.device,
            dtype=factor.real.dtype,
        )
        factor_imag = torch.randn(
            factor.shape,
            generator=generator,
            device=factor.device,
            dtype=factor.real.dtype,
        )
        factor_direction = torch.complex(factor_real, factor_imag).to(factor.dtype)
        block_scale = 2.0**-0.5
        logit_norm = torch.sqrt(torch.sum(logit_direction**2)).clamp_min(1e-12)
        factor_norm = torch.sqrt(torch.sum(torch.abs(factor_direction) ** 2).real).clamp_min(1e-12)
        logit_direction = block_scale * logit_direction / logit_norm
        factor_direction = block_scale * factor_direction / factor_norm.to(factor.dtype)
        for evaluation_radius in radii:
            plus = value(
                logits + evaluation_radius * logit_direction,
                factor + evaluation_radius * factor_direction,
            )
            minus = value(
                logits - evaluation_radius * logit_direction,
                factor - evaluation_radius * factor_direction,
            )
            curvature = (plus - 2.0 * center + minus) / evaluation_radius**2
            curvatures_by_radius[evaluation_radius].append(curvature.real)

    def summarize(evaluation_radius: float) -> tuple[torch.Tensor, dict[str, float]]:
        signed_values = torch.stack(curvatures_by_radius[evaluation_radius]).to(torch.float64)
        absolute = torch.abs(signed_values)
        quantiles = torch.quantile(
            absolute,
            torch.tensor([0.1, 0.5, 0.9], dtype=absolute.dtype, device=absolute.device),
        )
        denominator = quantiles[0].clamp_min(1e-12)
        return signed_values, {
            "radius": float(evaluation_radius),
            "signed_min": float(torch.min(signed_values)),
            "signed_max": float(torch.max(signed_values)),
            "negative_fraction": float(
                torch.mean((signed_values < 0.0).to(torch.float64))
            ),
            "absolute_p10": float(quantiles[0]),
            "absolute_median": float(quantiles[1]),
            "absolute_p90": float(quantiles[2]),
            "absolute_p90_over_p10": float(quantiles[2] / denominator),
        }

    radius_summaries = []
    signed_by_radius = []
    for evaluation_radius in radii:
        signed_values, summary = summarize(evaluation_radius)
        signed_by_radius.append(signed_values)
        radius_summaries.append(summary)
    signed = signed_by_radius[1]
    central = radius_summaries[1]
    stacked = torch.stack(signed_by_radius)
    relative_range = (torch.max(stacked, dim=0).values - torch.min(stacked, dim=0).values) / torch.abs(
        signed
    ).clamp_min(1e-12)
    return {
        "label": (
            "radius-dependent directional curvature of the squared CSM residual plus KL "
            "anchor in float64/complex128 with equal-norm coordinate blocks; not a Hessian "
            "condition number"
        ),
        "directions": int(directions),
        "radius": float(radius),
        "radii": [float(value) for value in radii],
        "seed": int(seed),
        "signed_min": central["signed_min"],
        "signed_max": central["signed_max"],
        "negative_fraction": central["negative_fraction"],
        "absolute_p10": central["absolute_p10"],
        "absolute_median": central["absolute_median"],
        "absolute_p90": central["absolute_p90"],
        "absolute_p90_over_p10": central["absolute_p90_over_p10"],
        "median_relative_range_across_radii": float(torch.median(relative_range)),
        "radius_summaries": radius_summaries,
    }


def _adam_update(
    parameter: torch.Tensor,
    gradient: torch.Tensor,
    first_moment: torch.Tensor,
    second_moment: torch.Tensor,
    *,
    step: int,
    step_size: float,
    beta1: float,
    beta2: float,
    epsilon: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    first_moment = float(beta1) * first_moment + (1.0 - float(beta1)) * gradient
    squared = torch.abs(gradient) ** 2 if gradient.is_complex() else gradient**2
    second_moment = float(beta2) * second_moment + (1.0 - float(beta2)) * squared.real
    first_hat = first_moment / (1.0 - float(beta1) ** int(step))
    second_hat = second_moment / (1.0 - float(beta2) ** int(step))
    updated = parameter - float(step_size) * first_hat / (
        torch.sqrt(second_hat) + float(epsilon)
    )
    return updated, first_moment, second_moment


def refine_projective_coordinates(
    observed_csm: torch.Tensor,
    steering: torch.Tensor,
    initial_power: torch.Tensor,
    initial_factor: torch.Tensor,
    *,
    representation: Representation,
    anchor_map: torch.Tensor,
    steps: int,
    step_size: float,
    anchor_weight: float,
    beta1: float = 0.9,
    beta2: float = 0.999,
    epsilon: float = 1e-8,
) -> tuple[torch.Tensor, torch.Tensor, list[dict[str, float]]]:
    """Refine either coordinate system and retain a stepwise trajectory.

    Both arms use the same physical objective.  A caller may tune ``step_size``
    separately using an equal candidate budget because coordinate scaling is
    part of the comparison.
    """
    if int(steps) < 0:
        raise ValueError("steps must be nonnegative")
    if not math.isfinite(float(step_size)) or float(step_size) <= 0.0:
        raise ValueError("step_size must be positive")
    if not math.isfinite(float(anchor_weight)) or float(anchor_weight) < 0.0:
        raise ValueError("anchor_weight must be finite and nonnegative")
    if not 0.0 <= float(beta1) < 1.0 or not math.isfinite(float(beta1)):
        raise ValueError("beta1 must be finite and in [0,1)")
    if not 0.0 <= float(beta2) < 1.0 or not math.isfinite(float(beta2)):
        raise ValueError("beta2 must be finite and in [0,1)")
    if not math.isfinite(float(epsilon)) or float(epsilon) <= 0.0:
        raise ValueError("epsilon must be finite and positive")
    _require_factor_shape(initial_power, initial_factor)
    _require_finite_observation(observed_csm, steering)
    normalized = _strict_normalized_power(initial_power)
    logits = torch.log(normalized).detach().requires_grad_(True)
    factor = initial_factor.detach().requires_grad_(True)
    anchor = _strict_normalized_power(anchor_map).detach()
    first_logits = torch.zeros_like(logits)
    second_logits = torch.zeros_like(logits)
    first_factor = torch.zeros_like(factor)
    second_factor = torch.zeros_like(factor.real)
    trajectory: list[dict[str, float]] = []

    for step_index in range(int(steps) + 1):
        current_power = torch.softmax(logits, dim=-1)
        objective, csm_loss, anchor_loss = projective_objective(
            observed_csm,
            steering,
            current_power,
            factor,
            representation=representation,
            anchor_map=anchor,
            anchor_weight=float(anchor_weight),
        )
        grad_logits, grad_factor = torch.autograd.grad(
            objective,
            (logits, factor),
            create_graph=False,
        )
        if not bool(torch.all(torch.isfinite(grad_logits))) or not bool(
            torch.all(torch.isfinite(grad_factor))
        ):
            raise FloatingPointError(f"non-finite projective gradient at step {step_index}")
        logits_norm = torch.sqrt(torch.sum(grad_logits.detach() ** 2)).real
        factor_norm = torch.sqrt(torch.sum(torch.abs(grad_factor.detach()) ** 2)).real
        trajectory.append(
            {
                "step": float(step_index),
                "objective": float(objective.detach()),
                "csm": float(csm_loss.detach()),
                "anchor": float(anchor_loss.detach()),
                "power_gradient_norm": float(logits_norm),
                "factor_gradient_norm": float(factor_norm),
            }
        )
        if step_index == int(steps):
            break
        logits, first_logits, second_logits = _adam_update(
            logits,
            grad_logits,
            first_logits,
            second_logits,
            step=step_index + 1,
            step_size=float(step_size),
            beta1=float(beta1),
            beta2=float(beta2),
            epsilon=float(epsilon),
        )
        factor, first_factor, second_factor = _adam_update(
            factor,
            grad_factor,
            first_factor,
            second_factor,
            step=step_index + 1,
            step_size=float(step_size),
            beta1=float(beta1),
            beta2=float(beta2),
            epsilon=float(epsilon),
        )
        logits = logits.detach().requires_grad_(True)
        factor = factor.detach().requires_grad_(True)

    final_power = torch.softmax(logits, dim=-1)
    final_map = covariance_diagonal_map(final_power, factor, representation)
    final_csm = trace_normalized_csm(steering, final_power, factor, representation)
    return final_map.detach(), final_csm.detach(), trajectory
