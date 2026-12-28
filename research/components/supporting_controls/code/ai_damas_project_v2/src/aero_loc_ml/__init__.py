"""Generalized acoustic localization with physics-guided ML."""

from .directivity import cardioid_directivity, dipole_directivity
from .assistants import ExpertConditionedMapRefiner
from .experts import SourceEstimate, run_beamforming_expert, run_clean_sc_expert, run_damas_pgd_expert
from .forward import (
    ForwardModelConfig,
    GridlessCovarianceFitResult,
    beamform,
    clean_sc,
    coherent_csm_consistency_loss,
    coherent_source_covariance,
    csm_consistency_loss,
    damas_gauss_seidel,
    damas_projected_gradient,
    diagonal_source_covariance,
    gridless_covariance_fit,
    psf_matrix,
    simulate_csm,
    steering_matrix,
)
from .power_coherence import (
    RawCoherenceFactorHead,
    bounded_row_coherence,
    covariance_power_map,
    normalize_nonnegative_power,
    power_coherence_components,
    power_coherence_covariance,
    power_coherence_csm,
)
from .refiner_aware import (
    best_scaled_relative_error,
    differentiable_refine,
    map_anchor_divergence,
    map_shape_loss,
    representation_covariance,
    representation_csm,
    representation_power_map,
)
from .geometry import (
    ScanGrid,
    add_position_jitter,
    circular_array,
    circular_rings_array,
    elliptical_rings_array,
    rectangular_scan_grid,
)
from .sources import SourceSample, arc_source, line_source, point_sources, random_aero_source
from .training import (
    dynamic_range_false_positive_rate,
    log_power_mse,
    normalized_l1,
    peak_location_error,
    source_mapping_loss,
    total_variation_2d,
)
from .unrolled import (
    LowRankCoherentHead,
    SmallImageProx,
    UnrolledAcousticInverseNet,
    UnrolledDamasNet,
)
from .wind_turbine import (
    WindTurbineExperimentConfig,
    blade_lines_xy,
    build_wind_turbine_geometry,
    map_to_image,
    rotor_outline_xy,
)

csm_from_source_covariance = simulate_csm


def diagonal_removal(C, H):
    """Diagonal-removal beamforming convenience wrapper."""
    return beamform(C, H, remove_diagonal=True)

__all__ = [
    "ForwardModelConfig",
    "GridlessCovarianceFitResult",
    "ExpertConditionedMapRefiner",
    "SourceEstimate",
    "run_beamforming_expert",
    "run_clean_sc_expert",
    "run_damas_pgd_expert",
    "beamform",
    "clean_sc",
    "coherent_csm_consistency_loss",
    "coherent_source_covariance",
    "csm_consistency_loss",
    "csm_from_source_covariance",
    "damas_gauss_seidel",
    "damas_projected_gradient",
    "diagonal_removal",
    "diagonal_source_covariance",
    "bounded_row_coherence",
    "RawCoherenceFactorHead",
    "covariance_power_map",
    "normalize_nonnegative_power",
    "power_coherence_components",
    "power_coherence_covariance",
    "power_coherence_csm",
    "best_scaled_relative_error",
    "differentiable_refine",
    "map_anchor_divergence",
    "map_shape_loss",
    "representation_covariance",
    "representation_csm",
    "representation_power_map",
    "gridless_covariance_fit",
    "psf_matrix",
    "simulate_csm",
    "steering_matrix",
    "ScanGrid",
    "add_position_jitter",
    "circular_array",
    "circular_rings_array",
    "elliptical_rings_array",
    "rectangular_scan_grid",
    "SourceSample",
    "arc_source",
    "line_source",
    "point_sources",
    "random_aero_source",
    "dynamic_range_false_positive_rate",
    "log_power_mse",
    "normalized_l1",
    "peak_location_error",
    "source_mapping_loss",
    "total_variation_2d",
    "SmallImageProx",
    "UnrolledAcousticInverseNet",
    "UnrolledDamasNet",
    "LowRankCoherentHead",
    "cardioid_directivity",
    "dipole_directivity",
    "WindTurbineExperimentConfig",
    "blade_lines_xy",
    "build_wind_turbine_geometry",
    "map_to_image",
    "rotor_outline_xy",
]
