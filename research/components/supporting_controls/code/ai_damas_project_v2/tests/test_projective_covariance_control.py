from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import pytest
import torch

from aero_loc_ml.power_coherence import power_coherence_components

from aero_loc_ml.projective_covariance_control import (
    covariance_diagonal_map,
    empirical_directional_curvature,
    legacy_to_power_coherence_coordinates,
    matched_initial_coordinates,
    power_coherence_to_legacy_coordinates,
    projective_objective,
    projective_equivalence_metadata,
    refine_projective_coordinates,
    trace_normalized_covariance,
    trace_normalized_csm,
)


ROOT = Path(__file__).resolve().parents[1]
PACKAGE_ROOT = ROOT.parents[1]
RUNNER = ROOT / "scripts" / "run_projective_parameterization_control.py"
PROTOCOL = PACKAGE_ROOT / "evidence" / "projective_parameterization_control_protocol.json"


def load_runner():
    spec = importlib.util.spec_from_file_location("run_projective_parameterization_control", RUNNER)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def complex_randn(*shape: int) -> torch.Tensor:
    return torch.complex(torch.randn(*shape), torch.randn(*shape))


@pytest.mark.parametrize("batched", [False, True])
def test_legacy_conversion_preserves_the_full_unit_trace_covariance(batched: bool) -> None:
    torch.manual_seed(101)
    shape = (3, 13) if batched else (13,)
    factor_shape = (3, 13, 4) if batched else (13, 4)
    power = torch.rand(*shape) + 0.1
    legacy_factor = 0.2 * complex_randn(*factor_shape)
    separated_power, separated_factor = legacy_to_power_coherence_coordinates(
        power, legacy_factor
    )

    legacy_covariance = trace_normalized_covariance(power, legacy_factor, "legacy")
    separated_covariance = trace_normalized_covariance(
        separated_power, separated_factor, "power_coherence"
    )
    assert torch.allclose(legacy_covariance, separated_covariance, atol=3e-6, rtol=3e-6)
    assert torch.allclose(
        covariance_diagonal_map(power, legacy_factor, "legacy"),
        covariance_diagonal_map(separated_power, separated_factor, "power_coherence"),
        atol=2e-6,
        rtol=2e-6,
    )


@pytest.mark.parametrize("batched", [False, True])
def test_power_coherence_conversion_preserves_covariance_and_rank(batched: bool) -> None:
    torch.manual_seed(103)
    shape = (2, 11) if batched else (11,)
    factor_shape = (2, 11, 3) if batched else (11, 3)
    power = torch.rand(*shape) + 0.1
    separated_factor = 0.4 * complex_randn(*factor_shape)
    legacy_power, legacy_factor = power_coherence_to_legacy_coordinates(
        power, separated_factor
    )
    expected = trace_normalized_covariance(power, separated_factor, "power_coherence")
    actual = trace_normalized_covariance(legacy_power, legacy_factor, "legacy")
    assert legacy_factor.shape[-1] == separated_factor.shape[-1]
    assert torch.allclose(expected, actual, atol=3e-6, rtol=3e-6)
    assert torch.allclose(expected, expected.conj().transpose(-2, -1), atol=2e-6, rtol=2e-6)
    assert float(torch.min(torch.linalg.eigvalsh(expected)).real) >= -3e-6
    _, coherent_factor, _ = power_coherence_components(power, separated_factor)
    coherent_terms = coherent_factor @ coherent_factor.conj().transpose(-2, -1)
    legacy_terms = legacy_factor @ legacy_factor.conj().transpose(-2, -1)
    assert int(torch.linalg.matrix_rank(coherent_terms).max()) <= separated_factor.shape[-1]
    assert int(torch.linalg.matrix_rank(legacy_terms).max()) <= separated_factor.shape[-1]


@pytest.mark.parametrize("origin", ["legacy", "power_coherence"])
def test_same_s0_has_identical_anchor_csm_and_initial_objective(origin: str) -> None:
    torch.manual_seed(107)
    batch, microphones, sources, rank = 2, 7, 12, 3
    power = torch.rand(batch, sources) + 0.2
    factor = 0.25 * complex_randn(batch, sources, rank)
    steering = complex_randn(batch, microphones, sources)
    coordinates = matched_initial_coordinates(power, factor, origin=origin)
    legacy_power, legacy_factor = coordinates["legacy"]
    separated_power, separated_factor = coordinates["power_coherence"]
    covariance = trace_normalized_covariance(legacy_power, legacy_factor, "legacy")
    anchor = torch.diagonal(covariance, dim1=-2, dim2=-1).real
    observed = trace_normalized_csm(
        steering, separated_power, separated_factor, "power_coherence"
    )
    observed = observed + 0.01 * torch.eye(microphones, dtype=observed.dtype)

    legacy_csm = trace_normalized_csm(steering, legacy_power, legacy_factor, "legacy")
    separated_csm = trace_normalized_csm(
        steering, separated_power, separated_factor, "power_coherence"
    )
    assert torch.allclose(legacy_csm, separated_csm, atol=4e-6, rtol=4e-6)
    legacy_losses = projective_objective(
        observed,
        steering,
        legacy_power,
        legacy_factor,
        representation="legacy",
        anchor_map=anchor,
        anchor_weight=0.05,
    )
    separated_losses = projective_objective(
        observed,
        steering,
        separated_power,
        separated_factor,
        representation="power_coherence",
        anchor_map=anchor,
        anchor_weight=0.05,
    )
    for legacy_value, separated_value in zip(legacy_losses, separated_losses):
        assert torch.allclose(legacy_value, separated_value, atol=2e-6, rtol=2e-6)


def test_refinement_uses_equal_step_count_and_finite_common_objective() -> None:
    torch.manual_seed(109)
    microphones, sources, rank = 6, 10, 2
    power = torch.rand(sources) + 0.1
    factor = 0.2 * complex_randn(sources, rank)
    steering = complex_randn(microphones, sources)
    coordinates = matched_initial_coordinates(power, factor, origin="power_coherence")
    pc_power, pc_factor = coordinates["power_coherence"]
    target_factor = pc_factor + 0.05 * complex_randn(sources, rank)
    observed = trace_normalized_csm(
        steering, pc_power, target_factor, "power_coherence"
    )
    anchor = covariance_diagonal_map(pc_power, pc_factor, "power_coherence")

    initial_objectives = []
    for representation in ("legacy", "power_coherence"):
        initial_power, initial_factor = coordinates[representation]
        final_map, final_csm, trajectory = refine_projective_coordinates(
            observed,
            steering,
            initial_power,
            initial_factor,
            representation=representation,
            anchor_map=anchor,
            steps=2,
            step_size=0.01,
            anchor_weight=0.05,
        )
        assert len(trajectory) == 3
        assert [row["step"] for row in trajectory] == [0.0, 1.0, 2.0]
        assert torch.isfinite(final_map).all()
        assert torch.isfinite(final_csm).all()
        assert all(
            math.isfinite(value)
            for row in trajectory
            for key, value in row.items()
            if key != "step"
        )
        initial_objectives.append(trajectory[0]["objective"])
    assert initial_objectives[0] == pytest.approx(initial_objectives[1], abs=2e-6)


def test_zero_legacy_rows_are_rejected_as_boundary_points() -> None:
    power = torch.tensor([0.0, 1.0, 2.0])
    factor = torch.zeros(3, 2, dtype=torch.complex64)
    with pytest.raises(ValueError, match="strictly positive"):
        legacy_to_power_coherence_coordinates(power, factor)


def test_tiny_positive_legacy_row_is_not_silently_truncated() -> None:
    power = torch.tensor([1e-24, 1.0, 2.0], dtype=torch.float64)
    factor = torch.zeros(3, 2, dtype=torch.complex128)
    factor[0, 0] = 1e-13 + 2e-13j
    converted_power, converted_factor = legacy_to_power_coherence_coordinates(power, factor)
    expected = trace_normalized_covariance(power, factor, "legacy")
    actual = trace_normalized_covariance(
        converted_power, converted_factor, "power_coherence"
    )
    assert converted_factor[0, 0] != 0
    assert torch.allclose(expected, actual, atol=1e-13, rtol=1e-11)


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_nonfinite_power_is_rejected(bad: float) -> None:
    power = torch.tensor([1.0, bad, 2.0])
    factor = torch.zeros(3, 2, dtype=torch.complex64)
    with pytest.raises(ValueError, match="finite"):
        legacy_to_power_coherence_coordinates(power, factor)


def test_frozen_protocol_preflight_does_not_generate_results(tmp_path: Path) -> None:
    runner = load_runner()
    output = tmp_path / "result.json"
    result = runner.main(
        [
            "--protocol",
            str(PROTOCOL),
            "--phase",
            "tune",
            "--seed",
            "7",
            "--out",
            str(output),
            "--preflight",
        ]
    )
    assert result["preflight"] == "passed"
    assert result["protocol_status"] == "frozen_before_results"
    assert not output.exists()


def test_projective_equivalence_metadata_states_both_coordinate_maps() -> None:
    metadata = projective_equivalence_metadata()
    assert set(metadata) == {
        "legacy_to_power_coherence",
        "power_coherence_to_legacy",
        "consequence",
    }
    assert "S_PC(p,Z)=S_l/t" in metadata["legacy_to_power_coherence"]
    assert "same projective covariance family" in metadata["consequence"]


def test_directional_curvature_is_bounded_deterministic_and_labeled_empirical() -> None:
    torch.manual_seed(113)
    microphones, sources, rank = 5, 8, 2
    power = torch.rand(sources) + 0.2
    factor = 0.15 * complex_randn(sources, rank)
    steering = complex_randn(microphones, sources)
    observed = trace_normalized_csm(steering, power, factor, "power_coherence")
    anchor = covariance_diagonal_map(power, factor, "power_coherence")
    kwargs = dict(
        representation="power_coherence",
        anchor_map=anchor,
        anchor_weight=0.05,
        directions=5,
        radius=0.01,
        seed=2718,
    )
    first = empirical_directional_curvature(
        observed, steering, power, factor, **kwargs
    )
    second = empirical_directional_curvature(
        observed, steering, power, factor, **kwargs
    )
    assert first == second
    assert first["directions"] == 5
    assert first["radii"] == [0.005, 0.01, 0.02]
    assert len(first["radius_summaries"]) == 3
    assert "not a Hessian condition number" in str(first["label"])
    assert float(first["absolute_p10"]) >= 0.0
    assert float(first["absolute_p90"]) >= float(first["absolute_p10"])
    assert math.isfinite(float(first["absolute_p90_over_p10"]))
    assert math.isfinite(float(first["median_relative_range_across_radii"]))


def test_complex128_legacy_covariance_preserves_precision() -> None:
    power = torch.tensor([0.2, 0.3, 0.5], dtype=torch.float64)
    factor = torch.tensor(
        [[1e-9 + 2e-9j], [3e-9 - 1e-9j], [2e-9 + 4e-9j]],
        dtype=torch.complex128,
    )
    covariance = trace_normalized_covariance(power, factor, "legacy")
    assert covariance.dtype == torch.complex128
