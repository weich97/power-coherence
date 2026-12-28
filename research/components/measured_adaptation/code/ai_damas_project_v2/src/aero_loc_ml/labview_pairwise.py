"""Convert LabVIEW/MATLAB pairwise spectra into CSM stacks.

The wind-turbine measurements recovered from the MATLAB workflow are stored as
upper-triangular microphone-pair text files:

```
New method/<i>/test_1-<j>.txt, i <= j
```

Each text file has columns ``frequency_hz, amplitude_db, phase_rad``. The legacy
MATLAB script uses diagonal files for channel amplitudes and pair files for
relative phase, then forms ``C_ij = p_i conj(p_j)``. This module reproduces that
convention and adds explicit Hermitian/PSD preprocessing for downstream CSM
consistency losses.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


P_REF = 2e-5


def _as_stack(csm: np.ndarray) -> np.ndarray:
    C = np.asarray(csm, dtype=np.complex128)
    if C.ndim == 2:
        C = C[None, ...]
    if C.ndim != 3 or C.shape[-1] != C.shape[-2]:
        raise ValueError(f"CSM must have shape (F, M, M), got {C.shape}")
    return C


def hermitianize_stack(csm: np.ndarray) -> np.ndarray:
    """Return a Hermitian CSM stack."""
    C = _as_stack(csm)
    return 0.5 * (C + np.swapaxes(C.conj(), -1, -2))


def _pair_path(root: Path, i: int, j: int) -> Path:
    return root / str(i) / f"test_1-{j}.txt"


def _load_pair_file(root: Path, i: int, j: int) -> np.ndarray:
    path = _pair_path(root, i, j)
    if not path.exists():
        raise FileNotFoundError(f"Missing pairwise spectrum file: {path}")
    data = np.loadtxt(path, dtype=np.float64)
    if data.ndim != 2 or data.shape[1] < 3:
        raise ValueError(f"{path} must have at least 3 columns: frequency, dB, phase")
    return data[:, :3]


def audit_pairwise_reference_format(
    root: str | Path,
    *,
    n_mics: int = 32,
    max_rows: int | None = None,
    amplitude_tol_db: float = 1e-9,
    phase_tol_rad: float = 1e-12,
) -> dict[str, Any]:
    """Audit whether files encode choice-channel spectra relative to a reference.

    The LabVIEW UI labels the top-level directory index as ``channel to
    reference`` and the file suffix as ``choice channel``. In that format,
    ``root/i/test_1-j.txt`` should have the same dB column as the diagonal file
    for choice channel ``j``; the pair file contributes relative phase rather
    than an independently averaged cross-spectrum magnitude.
    """
    root = Path(root)

    def load_file(i: int, j: int) -> np.ndarray:
        path = _pair_path(root, i, j)
        if not path.exists():
            raise FileNotFoundError(f"Missing pairwise spectrum file: {path}")
        kwargs = {} if max_rows is None else {"max_rows": int(max_rows)}
        data = np.loadtxt(path, dtype=np.float64, **kwargs)
        if data.ndim != 2 or data.shape[1] < 3:
            raise ValueError(f"{path} must have at least 3 columns: frequency, dB, phase")
        return data[:, :3]

    diag_data: list[np.ndarray] = []
    missing: list[tuple[int, int]] = []
    for i in range(n_mics):
        try:
            diag_data.append(load_file(i, i))
        except FileNotFoundError:
            missing.append((i, i))
            diag_data.append(np.empty((0, 3), dtype=np.float64))
    if any(data.size == 0 for data in diag_data):
        return {
            "n_mics": int(n_mics),
            "missing_pair_count": len(missing),
            "missing_pairs_preview": missing[:8],
            "likely_format": "incomplete",
            "csm_interpretation": "unusable_without_missing_files",
        }

    freqs = diag_data[0][:, 0]
    frequency_mismatch_count = 0
    max_amp_mismatch = 0.0
    amp_mismatch_count = 0
    amp_mismatch_preview: list[dict[str, float | int]] = []
    max_abs_pair_phase = 0.0
    max_abs_diagonal_phase = 0.0

    for i in range(n_mics):
        if diag_data[i].shape[0] != freqs.size or not np.allclose(diag_data[i][:, 0], freqs):
            frequency_mismatch_count += 1
        max_abs_diagonal_phase = max(max_abs_diagonal_phase, float(np.max(np.abs(diag_data[i][:, 2]))))
        for j in range(i, n_mics):
            try:
                data = load_file(i, j)
            except FileNotFoundError:
                missing.append((i, j))
                continue
            if data.shape[0] != freqs.size or not np.allclose(data[:, 0], freqs):
                frequency_mismatch_count += 1
            if data.shape[0] == diag_data[j].shape[0]:
                diff = np.abs(data[:, 1] - diag_data[j][:, 1])
                current_max = float(np.max(diff))
                max_amp_mismatch = max(max_amp_mismatch, current_max)
                if current_max > float(amplitude_tol_db):
                    amp_mismatch_count += 1
                    if len(amp_mismatch_preview) < 8:
                        k = int(np.argmax(diff))
                        amp_mismatch_preview.append(
                            {
                                "reference": int(i),
                                "choice": int(j),
                                "freq_hz": float(data[k, 0]),
                                "pair_db": float(data[k, 1]),
                                "target_diag_db": float(diag_data[j][k, 1]),
                                "abs_diff_db": float(diff[k]),
                                "pair_phase_rad": float(data[k, 2]),
                            }
                        )
            else:
                amp_mismatch_count += 1
                if len(amp_mismatch_preview) < 8:
                    amp_mismatch_preview.append(
                        {
                            "reference": int(i),
                            "choice": int(j),
                            "freq_hz": float("nan"),
                            "pair_db": float("nan"),
                            "target_diag_db": float("nan"),
                            "abs_diff_db": float("inf"),
                            "pair_phase_rad": float("nan"),
                        }
                    )
            max_abs_pair_phase = max(max_abs_pair_phase, float(np.max(np.abs(data[:, 2]))))

    n_pair_files = n_mics * (n_mics + 1) // 2
    has_reference_relative_structure = (
        len(missing) == 0
        and frequency_mismatch_count == 0
        and max_abs_diagonal_phase <= float(phase_tol_rad)
    )
    anomaly_fraction = amp_mismatch_count / max(1, n_pair_files)
    has_only_rare_amplitude_anomalies = has_reference_relative_structure and amp_mismatch_count > 0 and anomaly_fraction <= 0.01
    is_reference_relative = has_reference_relative_structure and amp_mismatch_count == 0
    if is_reference_relative:
        likely_format = "reference_relative_channel_spectra"
        csm_interpretation = "proxy_from_channel_amplitude_and_relative_phase"
    elif has_only_rare_amplitude_anomalies:
        likely_format = "reference_relative_channel_spectra_with_amplitude_anomalies"
        csm_interpretation = "proxy_from_channel_amplitude_and_relative_phase_with_flagged_anomalies"
    else:
        likely_format = "mixed_or_unverified_pairwise_spectra"
        csm_interpretation = "requires_manual_validation_before_csm_claims"
    return {
        "n_mics": int(n_mics),
        "n_rows_checked": int(freqs.size),
        "n_pair_files_checked": int(n_pair_files - len(missing)),
        "frequency_min_hz": float(freqs[0]),
        "frequency_max_hz": float(freqs[-1]),
        "missing_pair_count": int(len(missing)),
        "missing_pairs_preview": missing[:8],
        "frequency_mismatch_count": int(frequency_mismatch_count),
        "pair_amplitude_target_diag_mismatch_count": int(amp_mismatch_count),
        "amplitude_mismatch_preview": amp_mismatch_preview,
        "max_pair_amplitude_target_diag_mismatch_db": float(max_amp_mismatch),
        "max_abs_diagonal_phase_rad": float(max_abs_diagonal_phase),
        "max_abs_pair_phase_rad": float(max_abs_pair_phase),
        "likely_format": likely_format,
        "csm_interpretation": csm_interpretation,
    }


def _wrap_phase_rad(values: np.ndarray) -> np.ndarray:
    return np.angle(np.exp(1j * values))


def audit_pairwise_phase_transitivity_from_phases(
    freqs_hz: np.ndarray,
    pair_phase_rad: np.ndarray,
    *,
    freq_min_hz: float | None = None,
    freq_max_hz: float | None = None,
    phase_tol_rad: float = 0.1,
    max_worst_triplets: int = 10,
    frequency_mismatch_count: int = 0,
    bands: list[tuple[str, float, float]] | None = None,
) -> dict[str, Any]:
    """Audit whether pair phases are compatible with one channel-phase vector."""
    freqs = np.asarray(freqs_hz, dtype=np.float64)
    phase = np.asarray(pair_phase_rad, dtype=np.float64)
    if freqs.ndim != 1:
        raise ValueError("freqs_hz must be a one-dimensional array")
    if phase.ndim != 3 or phase.shape[0] != freqs.size or phase.shape[1] != phase.shape[2]:
        raise ValueError("pair_phase_rad must have shape (n_freq, n_mics, n_mics)")
    n_mics = int(phase.shape[1])

    mask = np.ones(freqs.shape, dtype=bool)
    if freq_min_hz is not None:
        mask &= freqs >= float(freq_min_hz)
    if freq_max_hz is not None:
        mask &= freqs <= float(freq_max_hz)
    eval_freqs = freqs[mask]
    if eval_freqs.size == 0:
        raise ValueError("No frequency rows remain after transitivity audit filtering")

    errors: list[np.ndarray] = []
    triplet_summaries: list[dict[str, float | int]] = []
    for i in range(n_mics):
        for j in range(i + 1, n_mics):
            for k in range(j + 1, n_mics):
                err = _wrap_phase_rad(phase[mask, i, j] + phase[mask, j, k] - phase[mask, i, k])
                abs_err = np.abs(err)
                errors.append(abs_err)
                triplet_summaries.append(
                    {
                        "i": int(i),
                        "j": int(j),
                        "k": int(k),
                        "median_abs_error_rad": float(np.median(abs_err)),
                        "p90_abs_error_rad": float(np.percentile(abs_err, 90.0)),
                        "max_abs_error_rad": float(np.max(abs_err)),
                    }
                )
    if not errors:
        raise ValueError("Need at least three microphones for phase transitivity audit")
    all_errors = np.concatenate(errors)
    median_abs = float(np.median(all_errors))
    p90_abs = float(np.percentile(all_errors, 90.0))
    status = (
        "phase_transitivity_consistent"
        if int(frequency_mismatch_count) == 0
        and median_abs <= float(phase_tol_rad)
        and p90_abs <= 3.0 * float(phase_tol_rad)
        else "phase_transitivity_inconsistent"
    )
    triplet_summaries.sort(key=lambda row: float(row["median_abs_error_rad"]), reverse=True)
    audit = {
        "status": status,
        "n_mics": n_mics,
        "n_frequency_rows": int(eval_freqs.size),
        "freq_min_hz": float(eval_freqs[0]),
        "freq_max_hz": float(eval_freqs[-1]),
        "n_triplets": int(len(errors)),
        "phase_tol_rad": float(phase_tol_rad),
        "frequency_mismatch_count": int(frequency_mismatch_count),
        "median_abs_transitivity_error_rad": median_abs,
        "mean_abs_transitivity_error_rad": float(np.mean(all_errors)),
        "p90_abs_transitivity_error_rad": p90_abs,
        "max_abs_transitivity_error_rad": float(np.max(all_errors)),
        "fraction_below_tol": float(np.mean(all_errors <= float(phase_tol_rad))),
        "worst_triplets": triplet_summaries[: int(max_worst_triplets)],
    }
    if bands is not None:
        band_rows = []
        for label, lo, hi in bands:
            band_audit = audit_pairwise_phase_transitivity_from_phases(
                freqs,
                phase,
                freq_min_hz=float(lo),
                freq_max_hz=float(hi),
                phase_tol_rad=phase_tol_rad,
                max_worst_triplets=0,
                frequency_mismatch_count=frequency_mismatch_count,
            )
            band_audit["label"] = str(label)
            band_audit["band_low_hz"] = float(lo)
            band_audit["band_high_hz"] = float(hi)
            band_rows.append(band_audit)
        audit["bands"] = band_rows
    return audit


def audit_pairwise_phase_transitivity_from_csm(
    freqs_hz: np.ndarray,
    csm: np.ndarray,
    *,
    freq_min_hz: float | None = None,
    freq_max_hz: float | None = None,
    phase_tol_rad: float = 0.1,
    max_worst_triplets: int = 10,
    bands: list[tuple[str, float, float]] | None = None,
) -> dict[str, Any]:
    """Audit phase transitivity after extracting pair phases from a CSM stack."""
    csm_arr = np.asarray(csm)
    if csm_arr.ndim != 3 or csm_arr.shape[1] != csm_arr.shape[2]:
        raise ValueError("csm must have shape (n_freq, n_mics, n_mics)")
    return audit_pairwise_phase_transitivity_from_phases(
        np.asarray(freqs_hz, dtype=np.float64),
        np.angle(csm_arr),
        freq_min_hz=freq_min_hz,
        freq_max_hz=freq_max_hz,
        phase_tol_rad=phase_tol_rad,
        max_worst_triplets=max_worst_triplets,
        bands=bands,
    )


def audit_pairwise_phase_transitivity(
    root: str | Path,
    *,
    n_mics: int = 32,
    freq_min_hz: float | None = None,
    freq_max_hz: float | None = None,
    phase_tol_rad: float = 0.1,
    max_worst_triplets: int = 10,
    bands: list[tuple[str, float, float]] | None = None,
) -> dict[str, Any]:
    """Audit whether pairwise phases are compatible with global channel phases.

    For reference-relative phase files, a consistent set should satisfy
    ``phi_ij + phi_jk = phi_ik (mod 2*pi)`` for every ``i < j < k``.
    """
    root = Path(root)
    diag = _load_pair_file(root, 0, 0)
    freqs = diag[:, 0].astype(np.float64)
    phase = np.zeros((freqs.size, n_mics, n_mics), dtype=np.float64)
    frequency_mismatch_count = 0
    for i in range(n_mics):
        for j in range(i, n_mics):
            data = _load_pair_file(root, i, j)
            if data.shape[0] != freqs.size or not np.allclose(data[:, 0], freqs):
                frequency_mismatch_count += 1
                continue
            phase[:, i, j] = data[:, 2]
            if i != j:
                phase[:, j, i] = -data[:, 2]

    return audit_pairwise_phase_transitivity_from_phases(
        freqs,
        phase,
        freq_min_hz=freq_min_hz,
        freq_max_hz=freq_max_hz,
        phase_tol_rad=phase_tol_rad,
        max_worst_triplets=max_worst_triplets,
        frequency_mismatch_count=frequency_mismatch_count,
        bands=bands,
    )


def build_pairwise_csm(
    root: str | Path,
    *,
    n_mics: int = 32,
    pressure_ref: float = P_REF,
    phase_sign: float = -1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Build a Hermitian CSM stack from LabVIEW/MATLAB pairwise spectra.

    The default ``phase_sign=-1`` matches the legacy MATLAB formula
    ``PP(ii,jj)=PPi*conj(PPj)`` where ``PPj`` carries the pairwise phase.
    """
    root = Path(root)
    diag_data = [_load_pair_file(root, i, i) for i in range(n_mics)]
    freqs = diag_data[0][:, 0].astype(np.float64)
    for i, data in enumerate(diag_data[1:], start=1):
        if data.shape[0] != freqs.size or not np.allclose(data[:, 0], freqs):
            raise ValueError(f"Frequency grid mismatch in diagonal file for microphone {i}")

    amplitudes = np.stack([pressure_ref * np.power(10.0, data[:, 1] / 20.0) for data in diag_data], axis=1)
    csm = np.zeros((freqs.size, n_mics, n_mics), dtype=np.complex128)
    for i in range(n_mics):
        for j in range(i, n_mics):
            pair = _load_pair_file(root, i, j)
            if pair.shape[0] != freqs.size or not np.allclose(pair[:, 0], freqs):
                raise ValueError(f"Frequency grid mismatch in pair file ({i}, {j})")
            phase = pair[:, 2]
            csm[:, i, j] = amplitudes[:, i] * amplitudes[:, j] * np.exp(1j * float(phase_sign) * phase)
            if i != j:
                csm[:, j, i] = np.conj(csm[:, i, j])
    return freqs, hermitianize_stack(csm)


def csm_stack_diagnostics(csm: np.ndarray, *, negative_tol: float = 1e-12) -> dict[str, Any]:
    """Summarize Hermitian and PSD quality of a CSM stack."""
    C = _as_stack(csm)
    herm = hermitianize_stack(C)
    herm_rel = np.linalg.norm(C - np.swapaxes(C.conj(), -1, -2), axis=(-2, -1)) / np.maximum(
        np.linalg.norm(C, axis=(-2, -1)), 1e-30
    )
    eigvals = np.linalg.eigvalsh(herm)
    neg_mask = eigvals < -float(negative_tol)
    return {
        "n_freqs": int(C.shape[0]),
        "n_mics": int(C.shape[1]),
        "max_hermitian_relative_error": float(np.max(herm_rel)),
        "mean_min_eigenvalue": float(np.mean(np.min(eigvals, axis=1))),
        "min_eigenvalue": float(np.min(eigvals)),
        "negative_eig_count_total": int(np.sum(neg_mask)),
        "negative_eig_count_max_per_freq": int(np.max(np.sum(neg_mask, axis=1))),
        "negative_eig_abs_sum": float(np.sum(np.abs(eigvals[neg_mask]))),
        "mean_trace_real": float(np.mean(np.trace(herm, axis1=-2, axis2=-1).real)),
    }


def project_csm_stack_to_psd(
    csm: np.ndarray,
    *,
    eigenvalue_floor_fraction: float = 0.0,
    diagonal_loading_fraction: float = 0.0,
    negative_tol: float = 1e-12,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Hermitianize a CSM stack and project every matrix to the PSD cone.

    ``diagonal_loading_fraction`` adds a small fraction of the mean diagonal
    before projection. ``eigenvalue_floor_fraction`` clips eigenvalues to a
    fraction of the mean diagonal; the default floor is zero.
    """
    C = hermitianize_stack(csm)
    projected = np.empty_like(C)
    pre_eigs = []
    post_eigs = []
    rel_corrections = []
    for k, mat in enumerate(C):
        mean_diag = float(np.mean(np.real(np.diag(mat))))
        scale = max(mean_diag, 0.0)
        loaded = mat.copy()
        if diagonal_loading_fraction > 0.0 and scale > 0.0:
            loaded = loaded + np.eye(mat.shape[0], dtype=mat.dtype) * (float(diagonal_loading_fraction) * scale)
        eigvals, eigvecs = np.linalg.eigh(loaded)
        floor = float(eigenvalue_floor_fraction) * scale
        eigvals_proj = np.maximum(eigvals, floor)
        fixed = (eigvecs * eigvals_proj) @ eigvecs.conj().T
        fixed = hermitianize_stack(fixed)[0]
        projected[k] = fixed
        pre_eigs.append(np.linalg.eigvalsh(mat))
        post_eigs.append(np.linalg.eigvalsh(fixed))
        rel_corrections.append(float(np.linalg.norm(fixed - mat) / max(np.linalg.norm(mat), 1e-30)))

    pre = np.stack(pre_eigs, axis=0)
    post = np.stack(post_eigs, axis=0)
    pre_neg = pre < -float(negative_tol)
    post_neg = post < -float(negative_tol)
    diagnostics = {
        "n_freqs": int(C.shape[0]),
        "n_mics": int(C.shape[1]),
        "eigenvalue_floor_fraction": float(eigenvalue_floor_fraction),
        "diagonal_loading_fraction": float(diagonal_loading_fraction),
        "pre_min_eigenvalue": float(np.min(pre)),
        "post_min_eigenvalue": float(np.min(post)),
        "pre_negative_eig_count_total": int(np.sum(pre_neg)),
        "post_negative_eig_count_total": int(np.sum(post_neg)),
        "pre_negative_eig_abs_sum": float(np.sum(np.abs(pre[pre_neg]))),
        "post_negative_eig_abs_sum": float(np.sum(np.abs(post[post_neg]))),
        "mean_relative_psd_correction": float(np.mean(rel_corrections)),
        "max_relative_psd_correction": float(np.max(rel_corrections)),
    }
    return projected, diagnostics


def _frequency_psd_projection_rows(
    freqs: np.ndarray,
    raw_csm: np.ndarray,
    projected_csm: np.ndarray,
    *,
    negative_tol: float,
    heavy_correction_threshold: float,
) -> list[dict[str, Any]]:
    raw = hermitianize_stack(raw_csm)
    projected = hermitianize_stack(projected_csm)
    freqs = np.asarray(freqs, dtype=np.float64)
    if raw.shape != projected.shape:
        raise ValueError(f"raw_csm and projected_csm shape mismatch: {raw.shape} vs {projected.shape}")
    if freqs.ndim != 1 or freqs.size != raw.shape[0]:
        raise ValueError(f"freqs must have shape ({raw.shape[0]},), got {freqs.shape}")

    rows: list[dict[str, Any]] = []
    for freq, raw_mat, projected_mat in zip(freqs, raw, projected):
        raw_eig = np.linalg.eigvalsh(raw_mat)
        projected_eig = np.linalg.eigvalsh(projected_mat)
        raw_neg = raw_eig < -float(negative_tol)
        projected_neg = projected_eig < -float(negative_tol)
        raw_norm = max(float(np.linalg.norm(raw_mat)), 1e-30)
        rel_correction = float(np.linalg.norm(projected_mat - raw_mat) / raw_norm)
        raw_diag = np.real(np.diag(raw_mat))
        projected_diag = np.real(np.diag(projected_mat))
        diag_norm = max(float(np.linalg.norm(raw_diag)), 1e-30)
        rows.append(
            {
                "frequency_hz": float(freq),
                "relative_psd_correction": rel_correction,
                "diagonal_relative_change": float(np.linalg.norm(projected_diag - raw_diag) / diag_norm),
                "raw_min_eigenvalue": float(np.min(raw_eig)),
                "projected_min_eigenvalue": float(np.min(projected_eig)),
                "negative_eig_count_raw": int(np.sum(raw_neg)),
                "negative_eig_count_projected": int(np.sum(projected_neg)),
                "negative_eig_abs_sum_raw": float(np.sum(np.abs(raw_eig[raw_neg]))),
                "negative_eig_abs_sum_projected": float(np.sum(np.abs(projected_eig[projected_neg]))),
                "trace_raw_real": float(np.trace(raw_mat).real),
                "trace_projected_real": float(np.trace(projected_mat).real),
                "is_heavy_correction": bool(rel_correction > float(heavy_correction_threshold)),
            }
        )
    return rows


def _summarize_psd_projection_rows(rows: list[dict[str, Any]], *, heavy_correction_threshold: float) -> dict[str, Any]:
    if not rows:
        return {
            "n_frequency_rows": 0,
            "heavy_correction_threshold": float(heavy_correction_threshold),
            "n_heavy_correction_rows": 0,
            "heavy_correction_fraction": 0.0,
            "mean_relative_psd_correction": 0.0,
            "median_relative_psd_correction": 0.0,
            "p90_relative_psd_correction": 0.0,
            "max_relative_psd_correction": 0.0,
            "raw_negative_eig_count_total": 0,
            "raw_negative_eig_abs_sum_total": 0.0,
        }
    corrections = np.asarray([float(row["relative_psd_correction"]) for row in rows], dtype=np.float64)
    heavy = np.asarray([bool(row["is_heavy_correction"]) for row in rows], dtype=bool)
    return {
        "n_frequency_rows": int(len(rows)),
        "heavy_correction_threshold": float(heavy_correction_threshold),
        "n_heavy_correction_rows": int(np.sum(heavy)),
        "heavy_correction_fraction": float(np.mean(heavy)),
        "mean_relative_psd_correction": float(np.mean(corrections)),
        "median_relative_psd_correction": float(np.median(corrections)),
        "p90_relative_psd_correction": float(np.percentile(corrections, 90.0)),
        "max_relative_psd_correction": float(np.max(corrections)),
        "raw_negative_eig_count_total": int(sum(int(row["negative_eig_count_raw"]) for row in rows)),
        "raw_negative_eig_abs_sum_total": float(sum(float(row["negative_eig_abs_sum_raw"]) for row in rows)),
    }


def psd_projection_sensitivity_report(
    freqs: np.ndarray,
    raw_csm: np.ndarray,
    projected_csm: np.ndarray,
    *,
    bands: list[tuple[str, float, float]] | None = None,
    negative_tol: float = 1e-12,
    heavy_correction_threshold: float = 0.25,
    max_worst_rows: int = 12,
) -> dict[str, Any]:
    """Quantify how strongly PSD projection changes a LabVIEW proxy CSM stack."""
    rows = _frequency_psd_projection_rows(
        freqs,
        raw_csm,
        projected_csm,
        negative_tol=negative_tol,
        heavy_correction_threshold=heavy_correction_threshold,
    )
    summary = _summarize_psd_projection_rows(rows, heavy_correction_threshold=heavy_correction_threshold)
    row_freqs = np.asarray([float(row["frequency_hz"]) for row in rows], dtype=np.float64)
    band_rows: list[dict[str, Any]] = []
    for label, lo, hi in bands or []:
        selected = [row for row in rows if float(lo) <= float(row["frequency_hz"]) <= float(hi)]
        band_summary = _summarize_psd_projection_rows(selected, heavy_correction_threshold=heavy_correction_threshold)
        band_rows.append(
            {
                "label": str(label),
                "freq_min_hz": float(lo),
                "freq_max_hz": float(hi),
                **band_summary,
            }
        )
    worst_rows = sorted(rows, key=lambda row: float(row["relative_psd_correction"]), reverse=True)[: int(max_worst_rows)]
    return {
        "audit_type": "labview_psd_projection_sensitivity",
        "claim_scope": "psd_projected_proxy_csm_sensitivity_not_raw_csm_validation",
        "n_mics": int(_as_stack(raw_csm).shape[1]),
        "frequency_min_hz": float(np.min(row_freqs)) if row_freqs.size else float("nan"),
        "frequency_max_hz": float(np.max(row_freqs)) if row_freqs.size else float("nan"),
        "summary": summary,
        "bands": band_rows,
        "worst_frequency_rows": worst_rows,
        "per_frequency": rows,
    }


def save_csm_npz(
    path: str | Path,
    *,
    freqs: np.ndarray,
    csm: np.ndarray,
    raw_csm: np.ndarray | None = None,
    metadata: dict[str, Any] | None = None,
) -> None:
    """Save a CSM stack in the format consumed by ``run_real_wind_turbine.py``."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "freqs": np.asarray(freqs, dtype=np.float64),
        "csm": np.asarray(csm, dtype=np.complex64),
        "metadata_json": json.dumps(metadata or {}, ensure_ascii=False),
    }
    if raw_csm is not None:
        payload["raw_csm"] = np.asarray(raw_csm, dtype=np.complex64)
    np.savez_compressed(path, **payload)
