"""Legacy MATLAB-style 1/3-octave wind-turbine processing.

The published wind-turbine figures were produced by looping over nominal
20 Hz-spaced frequencies inside hand-written 1/3-octave band edges, computing
BF/DAMAS maps at every frequency, and summing source-map energy across the
band. This module keeps that behavior separate from the cleaner PSD CSM
band-averaging pipeline used for CSM-consistency experiments.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .wind_turbine import WindTurbineExperimentConfig, build_wind_turbine_geometry


LEGACY_BAND_EDGES_HZ = np.array([180, 224, 280, 355, 450, 560, 710, 900, 1120, 1400, 1800, 2240], dtype=np.float64)
LEGACY_CENTERS_HZ = np.array([200, 250, 315, 400, 500, 630, 800, 1000, 1250, 1600, 2000], dtype=np.float64)


@dataclass(frozen=True)
class LegacyWindSteering:
    """Legacy steering vectors and scan-grid metadata."""

    et: np.ndarray
    green: np.ndarray
    x: np.ndarray
    height: np.ndarray
    shape: tuple[int, int]


def legacy_band_frequencies(center_hz: float, *, step_hz: float = 20.0) -> np.ndarray:
    """Return the nominal MATLAB ``fc(tt):20:fc(tt+1)`` frequencies."""
    center = float(center_hz)
    matches = np.where(np.isclose(LEGACY_CENTERS_HZ, center, rtol=0.0, atol=1e-9))[0]
    if matches.size == 0:
        raise ValueError(f"Unsupported legacy 1/3-octave center {center_hz!r}. Expected one of {LEGACY_CENTERS_HZ.tolist()}")
    i = int(matches[0])
    lo = float(LEGACY_BAND_EDGES_HZ[i])
    hi = float(LEGACY_BAND_EDGES_HZ[i + 1])
    n = int(np.floor((hi - lo) / float(step_hz))) + 1
    return lo + float(step_hz) * np.arange(n, dtype=np.float64)


def _matlab_round_positive(x: np.ndarray) -> np.ndarray:
    return np.floor(np.asarray(x, dtype=np.float64) + 0.5).astype(np.int64)


def legacy_frequency_indices(freqs: np.ndarray, nominal_frequencies_hz: np.ndarray, *, bin_width_hz: float = 20.0) -> np.ndarray:
    """Map nominal MATLAB frequencies to rows using MATLAB positive rounding.

    The original code indexes rows as ``round(f/20)+1``. For half-bin values
    such as 710 Hz, MATLAB rounds up to the 720 Hz row.
    """
    f = np.asarray(freqs, dtype=np.float64).ravel()
    nominal = np.asarray(nominal_frequencies_hz, dtype=np.float64).ravel()
    target_freqs = float(bin_width_hz) * _matlab_round_positive(nominal / float(bin_width_hz))
    idx = []
    for target in target_freqs:
        k = int(np.argmin(np.abs(f - target)))
        if not np.isclose(f[k], target, rtol=0.0, atol=max(1e-6, 0.01 * float(bin_width_hz))):
            raise ValueError(f"Could not find rounded legacy frequency row {target:g} Hz in available frequency vector")
        idx.append(k)
    return np.asarray(idx, dtype=np.int64)


def legacy_wind_steering(
    frequency_hz: float,
    cfg: WindTurbineExperimentConfig = WindTurbineExperimentConfig(),
) -> LegacyWindSteering:
    """Compute the steering vectors used by ``FormerDAMAS13octavemeasure.m``."""
    mics, grid = build_wind_turbine_geometry(cfg)
    x = grid.points[:, 0].astype(np.float64)
    height = grid.points[:, 1].astype(np.float64)
    y_plane = np.full_like(x, float(cfg.array_to_rotor_distance_m))
    zw = height - float(cfg.hub_height_m)
    xw = x

    omega = float(cfg.rpm) * np.pi / 30.0
    c0 = float(cfg.speed_of_sound_m_s)
    u0 = float(cfg.inflow_speed_m_s)
    urr = np.array([0.0, u0, 0.0], dtype=np.float64)
    mach = urr / c0
    beta2 = float(1.0 - mach @ mach)
    rc = float(np.sqrt(cfg.array_to_rotor_distance_m**2 + cfg.hub_height_m**2))

    ur = np.stack([omega * zw, np.zeros_like(zw), -omega * xw], axis=1)
    m1 = (urr[None, :] - ur) / c0

    rn = np.empty((grid.n_points, cfg.n_mics, 3), dtype=np.float64)
    rn[:, :, 0] = mics[None, :, 0] - x[:, None]
    rn[:, :, 1] = mics[None, :, 1] - y_plane[:, None]
    rn[:, :, 2] = -height[:, None]

    m_dot_rn = np.einsum("j,nmj->nm", mach, rn, optimize=True)
    rnl2 = np.einsum("nmj,nmj->nm", rn, rn, optimize=True)
    tn = (-m_dot_rn + np.sqrt(np.maximum(m_dot_rn**2 + beta2 * rnl2, 0.0))) / (beta2 * c0)
    rne = rn - urr[None, None, :] * tn[:, :, None]
    rnel = c0 * tn + np.einsum("nj,nmj->nm", m1, rne, optimize=True)
    et = np.exp(2j * np.pi * float(frequency_hz) * tn) * (rnel / rc)
    green = np.exp(-2j * np.pi * float(frequency_hz) * tn) / (4.0 * np.pi * rnel)
    return LegacyWindSteering(
        et=et.astype(np.complex64),
        green=green.T.astype(np.complex64),
        x=grid.x,
        height=grid.y,
        shape=grid.shape,
    )


def legacy_green_matrix(
    frequency_hz: float,
    cfg: WindTurbineExperimentConfig = WindTurbineExperimentConfig(),
    *,
    normalize_columns: bool = True,
) -> np.ndarray:
    """Return the legacy MATLAB wind-turbine Green steering matrix.

    The matrix has shape ``(M, N)`` and uses the propagation model from
    ``FormerBFNew13octaveenergy.m``: ``exp(-i omega tau)/(4 pi r_e)``. Column
    normalization makes it compatible with the package's CSM-fitting baselines.
    """
    H = legacy_wind_steering(frequency_hz, cfg).green.astype(np.complex64, copy=True)
    if normalize_columns:
        norm = np.linalg.norm(H, axis=0, keepdims=True)
        H = H / np.maximum(norm, 1e-12)
    return H.astype(np.complex64)


def legacy_beamform(csm: np.ndarray, et: np.ndarray, *, remove_diagonal: bool = False) -> np.ndarray:
    """Evaluate the MATLAB BF expression for every scan point."""
    C = np.asarray(csm, dtype=np.complex64)
    if C.ndim != 2 or C.shape[0] != C.shape[1]:
        raise ValueError(f"CSM must be square, got {C.shape}")
    if remove_diagonal:
        C = C.copy()
        np.fill_diagonal(C, 0.0)
        denom = C.shape[0] * C.shape[0] - C.shape[0]
    else:
        denom = C.shape[0] * C.shape[0]
    y = np.einsum("nm,mp,np->n", np.conj(et), np.conj(C), et, optimize=True).real / float(denom)
    return np.maximum(y.astype(np.float32), 0.0)


def legacy_psf_matrix(et: np.ndarray) -> np.ndarray:
    """Return MATLAB's DAMAS A matrix, ``|sum_m et_i / et_j|^2 / M^2``."""
    E = np.asarray(et, dtype=np.complex64)
    ratios = E @ (1.0 / E).T
    P = (np.abs(ratios) ** 2) / float(E.shape[1] * E.shape[1])
    return P.astype(np.float32)


def sum_frequency_maps(maps: np.ndarray) -> np.ndarray:
    """Sum maps across frequency in linear energy units."""
    arr = np.asarray(maps)
    if arr.ndim < 2:
        raise ValueError("maps must have frequency as the first dimension")
    return np.sum(arr, axis=0)
