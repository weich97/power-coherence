from __future__ import annotations

import torch

from aero_loc_ml.power_coherence import (
    RawCoherenceFactorHead,
    bounded_row_coherence,
    covariance_power_map,
    normalize_nonnegative_power,
    power_coherence_covariance,
    power_coherence_csm,
)
from aero_loc_ml.unrolled import LowRankCoherentHead


def complex_randn(*shape: int, requires_grad: bool = False) -> torch.Tensor:
    real = torch.randn(*shape)
    imag = torch.randn(*shape)
    value = torch.complex(real, imag)
    return value.requires_grad_(requires_grad)


def test_covariance_is_psd_hermitian_and_diagonal_preserving() -> None:
    torch.manual_seed(7)
    power = torch.rand(3, 11, requires_grad=True)
    raw_factor = complex_randn(3, 11, 4, requires_grad=True)
    covariance = power_coherence_covariance(power, raw_factor)
    expected_power = normalize_nonnegative_power(power)

    assert covariance.shape == (3, 11, 11)
    assert torch.allclose(covariance, covariance.conj().transpose(-2, -1), atol=2e-6, rtol=2e-6)
    assert torch.allclose(torch.diagonal(covariance, dim1=-2, dim2=-1).real, expected_power, atol=2e-6, rtol=2e-6)
    assert torch.linalg.eigvalsh(covariance).amin().item() >= -2e-6
    assert torch.allclose(covariance_power_map(power, raw_factor), expected_power, atol=1e-7, rtol=1e-7)

    loss = torch.sum(torch.abs(covariance) ** 2)
    loss.backward()
    assert power.grad is not None and torch.isfinite(power.grad).all()
    assert raw_factor.grad is not None and torch.isfinite(raw_factor.grad.real).all()
    assert torch.isfinite(raw_factor.grad.imag).all()


def test_fast_csm_matches_dense_projection_for_batched_inputs() -> None:
    torch.manual_seed(11)
    batch, microphones, sources, rank = 2, 6, 13, 3
    steering = complex_randn(batch, microphones, sources)
    power = torch.rand(batch, sources)
    raw_factor = complex_randn(batch, sources, rank)
    dense = steering @ power_coherence_covariance(power, raw_factor) @ steering.conj().transpose(-2, -1)
    fast = power_coherence_csm(steering, power, raw_factor)
    assert torch.allclose(fast, dense, atol=4e-6, rtol=4e-6)


def test_zero_factor_reduces_to_diagonal_covariance_without_nan() -> None:
    power = torch.tensor([1.0, 2.0, 3.0, 4.0])
    raw_factor = torch.zeros(4, 2, dtype=torch.complex64, requires_grad=True)
    covariance = power_coherence_covariance(power, raw_factor)
    expected = torch.diag(normalize_nonnegative_power(power)).to(torch.complex64)
    assert torch.equal(covariance, expected)
    covariance.real.sum().backward()
    assert raw_factor.grad is not None and torch.isfinite(raw_factor.grad).all()


def test_row_coherence_is_bounded_with_exact_complement() -> None:
    torch.manual_seed(19)
    raw_factor = 1000.0 * complex_randn(17, 5)
    bounded, residual = bounded_row_coherence(raw_factor)
    norm_sq = torch.sum(torch.abs(bounded) ** 2, dim=-1).real
    assert torch.all(norm_sq < 1.0 + 1e-6)
    assert torch.all(residual >= 0.0)
    assert torch.allclose(norm_sq + residual, torch.ones_like(residual), atol=2e-6, rtol=2e-6)


def test_shape_contracts_fail_closed() -> None:
    power = torch.ones(5)
    raw_factor = torch.ones(4, 2, dtype=torch.complex64)
    steering = torch.ones(3, 6, dtype=torch.complex64)
    try:
        power_coherence_covariance(power, raw_factor)
    except ValueError as exc:
        assert "source dimension mismatch" in str(exc)
    else:
        raise AssertionError("source mismatch was accepted")
    try:
        power_coherence_csm(steering, power, torch.ones(5, 2, dtype=torch.complex64))
    except ValueError as exc:
        assert "steering/source mismatch" in str(exc)
    else:
        raise AssertionError("steering mismatch was accepted")


def test_raw_head_matches_legacy_head_before_its_hidden_power_gate() -> None:
    torch.manual_seed(23)
    power = normalize_nonnegative_power(torch.rand(2, 5 * 7))
    legacy = LowRankCoherentHead((5, 7), rank=3, channels=4)
    raw = RawCoherenceFactorHead((5, 7), rank=3, channels=4)
    raw.load_state_dict(legacy.state_dict())
    expected = raw(power) * torch.sqrt(power).unsqueeze(-1)
    assert sum(p.numel() for p in raw.parameters()) == sum(p.numel() for p in legacy.parameters())
    assert torch.allclose(legacy(power), expected, atol=1e-7, rtol=1e-7)


def test_activation_gated_variant_preserves_the_same_covariance_diagonal() -> None:
    torch.manual_seed(29)
    power = torch.rand(2, 14)
    factor = complex_randn(2, 14, 3)
    covariance = power_coherence_covariance(
        power, factor, coherence_gate_exponent=1.0
    )
    assert torch.allclose(
        torch.diagonal(covariance, dim1=-2, dim2=-1).real,
        normalize_nonnegative_power(power),
        atol=2e-6,
        rtol=2e-6,
    )
