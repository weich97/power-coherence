#!/usr/bin/env python
"""Compare three PSD repairs on one frozen Hermitian pair-spectrum stack.

The committed protocol is deliberately marked ``draft_unexecuted``.  In that
state this program supports protocol and input preflight only; producing a
result requires a separately frozen protocol.  A completed run writes one
compact JSON containing all-stack and six-band summaries.  It never serializes
the input matrices, repaired matrices, or per-frequency records.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
PACKAGE_ROOT = ROOT.parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from aero_loc_ml.labview_pairwise import build_pairwise_csm  # noqa: E402


METHODS = (
    "current_eigenvalue_clipping",
    "fixed_diagonal_correlation_projection",
    "minimal_diagonal_loading",
)
METHOD_PAIRS = (
    ("current_eigenvalue_clipping", "fixed_diagonal_correlation_projection"),
    ("current_eigenvalue_clipping", "minimal_diagonal_loading"),
    ("fixed_diagonal_correlation_projection", "minimal_diagonal_loading"),
)
FORBIDDEN_COMPACT_KEYS = {
    "per_frequency",
    "raw_pair_spectra",
    "raw_csm",
    "projected_csm",
    "repaired_csm",
    "matrices",
    "absolute_local_paths",
    "downstream_localization",
    "method_ranking_robustness",
    "phase_transitivity",
}
EXPERIMENT = "labview_psd_projection_method_sensitivity_control"
CLAIM_SCOPE = "repair_sensitivity_only_not_downstream_localization_or_method_ranking_robustness"
OUTPUT_RELATIVE_PATH = "code/ai_damas_project_v2/outputs/labview_psd_projection_method_control/compact.json"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def text_lf_sha256(path: Path) -> str:
    """Hash UTF-8 source after canonical LF newline normalization."""
    text = Path(path).read_bytes().decode("utf-8")
    canonical = text.replace("\r\n", "\n").replace("\r", "\n").encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def pairwise_tree_sha256(root: Path) -> tuple[str, int]:
    """Hash pair files by POSIX relative path, byte count, and content digest."""
    root = Path(root)
    files = sorted(
        (path for path in root.rglob("*.txt") if path.is_file()),
        key=lambda path: path.relative_to(root).as_posix(),
    )
    digest = hashlib.sha256(b"labview-pairwise-tree-v1\0")
    for path in files:
        relative = path.relative_to(root).as_posix().encode("utf-8")
        size = path.stat().st_size
        digest.update(relative)
        digest.update(b"\0")
        digest.update(str(size).encode("ascii"))
        digest.update(b"\0")
        digest.update(bytes.fromhex(sha256_file(path)))
    return digest.hexdigest(), len(files)


def canonical_input_sha256(freqs: np.ndarray, raw_csm: np.ndarray) -> str:
    """Hash the exact frequency vector and Hermitian complex matrix stack."""
    frequency_array = np.ascontiguousarray(np.asarray(freqs, dtype="<f8"))
    matrix_array = np.ascontiguousarray(np.asarray(raw_csm, dtype="<c16"))
    digest = hashlib.sha256(b"labview-hermitian-pair-spectrum-v1\0")
    for name, array in (("freqs", frequency_array), ("raw_csm", matrix_array)):
        digest.update(name.encode("ascii"))
        digest.update(b"\0")
        digest.update(json.dumps(list(array.shape), separators=(",", ":")).encode("ascii"))
        digest.update(b"\0")
        digest.update(array.dtype.str.encode("ascii"))
        digest.update(b"\0")
        digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


def load_json_snapshot(path: Path) -> tuple[dict[str, Any], str]:
    def reject_constant(token: str) -> None:
        raise ValueError(f"non-finite JSON token: {token}")

    raw = Path(path).read_bytes()
    payload = json.loads(raw.decode("utf-8"), parse_constant=reject_constant)
    if not isinstance(payload, dict):
        raise ValueError("protocol must be a JSON object")
    return payload, hashlib.sha256(raw).hexdigest()


def recursive_finite(value: Any) -> bool:
    if isinstance(value, dict):
        return all(recursive_finite(item) for item in value.values())
    if isinstance(value, list):
        return all(recursive_finite(item) for item in value)
    if isinstance(value, float):
        return math.isfinite(value)
    return True


def _walk_keys(value: Any):
    if isinstance(value, dict):
        for key, item in value.items():
            yield str(key)
            yield from _walk_keys(item)
    elif isinstance(value, list):
        for item in value:
            yield from _walk_keys(item)


def _pair_key(first: str, second: str) -> str:
    return f"{first}__vs__{second}"


def _validate_summary_schema(summary: dict[str, Any], expected_rows: int) -> None:
    if set(summary) != {
        "n_frequency_rows",
        "raw",
        "methods",
        "repaired_csm_pairwise_distances",
    }:
        raise ValueError("compact endpoint summary schema changed")
    if int(summary["n_frequency_rows"]) != int(expected_rows):
        raise ValueError("compact endpoint frequency count changed")
    if set(summary["raw"]) != {
        "diagnostic_negative_threshold_relative",
        "minimum_eigenvalue",
        "negative_eigenvalue_count_total",
        "negative_eigenvalue_abs_sum",
    }:
        raise ValueError("raw diagnostic schema changed")
    if float(summary["raw"]["diagnostic_negative_threshold_relative"]) != 1e-12:
        raise ValueError("raw negative-eigenvalue diagnostic threshold changed")
    if list(summary["methods"]) != list(METHODS):
        raise ValueError("compact method ordering changed")
    expected_method_keys = {
        "relative_total_frobenius_correction",
        "relative_offdiagonal_frobenius_correction",
        "relative_diagonal_l2_correction",
        "diagnostic_negative_threshold_relative",
        "projected_minimum_eigenvalue",
        "projected_negative_eigenvalue_count_total",
        "psd_pass_gate_relative",
        "psd_passed",
        "maximum_diagonal_abs_change",
        "diagonal_loading_abs_sum",
        "diagonal_loading_relative_to_mean_diagonal_mean",
        "diagonal_loading_relative_to_mean_diagonal_maximum",
        "all_converged",
        "mean_iterations",
        "maximum_iterations",
    }
    for method in METHODS:
        row = summary["methods"][method]
        if set(row) != expected_method_keys:
            raise ValueError(f"compact method schema changed: {method}")
        if float(row["diagnostic_negative_threshold_relative"]) != 1e-12:
            raise ValueError("projected negative-eigenvalue diagnostic threshold changed")
        if float(row["psd_pass_gate_relative"]) != 5e-9:
            raise ValueError("PSD pass gate changed")
        if row["psd_passed"] is not True or row["all_converged"] is not True:
            raise ValueError("compact result contains a failed repair")
    expected_pairs = [_pair_key(*pair) for pair in METHOD_PAIRS]
    if list(summary["repaired_csm_pairwise_distances"]) != expected_pairs:
        raise ValueError("pairwise repaired-CSM distance schema changed")
    for pair in expected_pairs:
        if set(summary["repaired_csm_pairwise_distances"][pair]) != {
            "relative_frobenius_distance",
        }:
            raise ValueError("pairwise repaired-CSM metric schema changed")


def validate_compact_output(result: dict[str, Any], protocol: dict[str, Any]) -> None:
    if set(result) != {
        "schema_version",
        "experiment",
        "status",
        "paper_evidence_eligible",
        "output_mode",
        "claim_scope",
        "output_relative_path",
        "protocol_sha256",
        "input_identity",
        "endpoints",
        "runtime_seconds",
        "runtime_versions",
    }:
        raise ValueError("compact top-level schema changed")
    if int(result["schema_version"]) != 1 or result["experiment"] != EXPERIMENT:
        raise ValueError("compact experiment identity changed")
    if result["status"] != "completed" or result["paper_evidence_eligible"] is not True:
        raise ValueError("a published compact result must be completed and eligible")
    if result["output_mode"] != "compact_only" or result["claim_scope"] != CLAIM_SCOPE:
        raise ValueError("compact scope changed")
    if result["output_relative_path"] != OUTPUT_RELATIVE_PATH:
        raise ValueError("compact output path changed")
    protocol_hash = str(result["protocol_sha256"])
    if len(protocol_hash) != 64 or any(char not in "0123456789abcdef" for char in protocol_hash):
        raise ValueError("invalid protocol hash in compact result")

    identity = result["input_identity"]
    if set(identity) != {
        "pairwise_tree_sha256",
        "pair_file_count",
        "canonical_matrix_sha256",
        "frequency_count",
        "matrix_shape",
        "paper_artifact_sha256",
        "paper_artifact_storage_dtype",
        "current_arm_paper_artifact_parity",
    }:
        raise ValueError("compact input identity schema changed")
    input_spec = protocol["input"]
    artifact = protocol["paper_artifact"]
    if identity != {
        "pairwise_tree_sha256": input_spec["pairwise_tree_sha256"],
        "pair_file_count": int(input_spec["expected_file_count"]),
        "canonical_matrix_sha256": input_spec["canonical_matrix_sha256"],
        "frequency_count": int(input_spec["expected_frequency_count"]),
        "matrix_shape": [int(value) for value in input_spec["expected_matrix_shape"]],
        "paper_artifact_sha256": artifact["sha256"],
        "paper_artifact_storage_dtype": artifact["storage_dtype"],
        "current_arm_paper_artifact_parity": True,
    }:
        raise ValueError("compact input identity differs from the frozen protocol")

    endpoints = result["endpoints"]
    if set(endpoints) != {
        "primary_legacy_band_union",
        "secondary_legacy_bands",
        "full_stack_diagnostic",
    }:
        raise ValueError("compact endpoint schema changed")
    primary = endpoints["primary_legacy_band_union"]
    if set(primary) != {
        "endpoint_role",
        "selection",
        "inclusive_band_membership_count",
        "unique_frequency_count",
        "summary",
    }:
        raise ValueError("primary endpoint schema changed")
    if (
        primary["endpoint_role"] != "primary"
        or primary["selection"] != "unique_union_of_six_inclusive_legacy_bands"
        or int(primary["inclusive_band_membership_count"]) != 85
        or int(primary["unique_frequency_count"]) != 81
    ):
        raise ValueError("primary endpoint definition changed")
    _validate_summary_schema(primary["summary"], 81)

    bands = endpoints["secondary_legacy_bands"]
    if not isinstance(bands, list) or len(bands) != 6:
        raise ValueError("secondary endpoint must contain six bands")
    for actual, expected in zip(bands, protocol["bands"]):
        if set(actual) != {
            "endpoint_role",
            "label",
            "center_hz",
            "freq_min_hz",
            "freq_max_hz",
            "summary",
        }:
            raise ValueError("secondary band schema changed")
        if actual["endpoint_role"] != "secondary":
            raise ValueError("secondary endpoint role changed")
        for key in ("label", "center_hz", "freq_min_hz", "freq_max_hz"):
            if actual[key] != expected[key]:
                raise ValueError(f"secondary band definition changed: {key}")
        _validate_summary_schema(actual["summary"], int(expected["expected_row_count"]))

    diagnostic = endpoints["full_stack_diagnostic"]
    if set(diagnostic) != {"endpoint_role", "selection", "summary"}:
        raise ValueError("full-stack endpoint schema changed")
    if diagnostic["endpoint_role"] != "diagnostic" or diagnostic["selection"] != "all_1250_frequency_rows":
        raise ValueError("full-stack diagnostic definition changed")
    _validate_summary_schema(diagnostic["summary"], 1250)

    if set(result["runtime_versions"]) != {"python", "numpy"}:
        raise ValueError("runtime-version schema changed")
    forbidden = FORBIDDEN_COMPACT_KEYS.intersection(_walk_keys(result))
    if forbidden:
        raise ValueError(f"compact result contains forbidden fields: {sorted(forbidden)}")
    if not recursive_finite(result):
        raise FloatingPointError("compact result contains NaN or infinity")


def validate_protocol(protocol: dict[str, Any], *, allow_draft: bool) -> None:
    expected_top_level = {
        "schema_version",
        "experiment",
        "status",
        "paper_evidence_eligible_in_draft",
        "paper_evidence_eligible_after_successful_complete_run",
        "purpose",
        "execution_rule",
        "supported_claim_scope",
        "phase_transitivity_used_as_validity_condition",
        "input",
        "paper_artifact",
        "methods",
        "numerics",
        "endpoints",
        "bands",
        "reporting",
        "output",
        "implementation_hash_mode",
        "implementation_files",
    }
    if set(protocol) != expected_top_level:
        raise ValueError("protocol top-level schema changed")
    if int(protocol["schema_version"]) != 1 or protocol["experiment"] != EXPERIMENT:
        raise ValueError("protocol experiment identity changed")
    statuses = {"frozen_before_execution"}
    if allow_draft:
        statuses.add("draft_unexecuted")
    if str(protocol["status"]) not in statuses:
        raise ValueError(f"protocol status must be one of {sorted(statuses)}")
    if protocol["paper_evidence_eligible_in_draft"] is not False:
        raise ValueError("draft protocol cannot be paper evidence")
    if protocol["paper_evidence_eligible_after_successful_complete_run"] is not True:
        raise ValueError("successful complete-run eligibility must be declared")
    if protocol["supported_claim_scope"] != CLAIM_SCOPE:
        raise ValueError("supported claim scope changed")
    if protocol["phase_transitivity_used_as_validity_condition"] is not False:
        raise ValueError("phase transitivity cannot be a CSM validity condition")

    input_spec = protocol["input"]
    if set(input_spec) != {
        "relative_path",
        "source_description",
        "n_mics",
        "pressure_ref_pa",
        "phase_sign",
        "hermitianization",
        "expected_file_count",
        "expected_frequency_count",
        "expected_matrix_shape",
        "pairwise_tree_hash_specification",
        "pairwise_tree_sha256",
        "canonical_matrix_hash_specification",
        "canonical_matrix_sha256",
    }:
        raise ValueError("input schema changed")
    if (
        int(input_spec["n_mics"]) != 32
        or float(input_spec["pressure_ref_pa"]) != 2e-5
        or float(input_spec["phase_sign"]) != -1.0
        or int(input_spec["expected_file_count"]) != 528
        or int(input_spec["expected_frequency_count"]) != 1250
        or [int(value) for value in input_spec["expected_matrix_shape"]] != [1250, 32, 32]
    ):
        raise ValueError("frozen input dimensions or reconstruction settings changed")
    for name in ("pairwise_tree_sha256", "canonical_matrix_sha256"):
        digest = str(input_spec[name])
        if len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest):
            raise ValueError(f"invalid frozen input hash: {name}")

    artifact = protocol["paper_artifact"]
    if artifact != {
        "relative_path": "code/ai_damas_project_v2/outputs/labview_pairwise/wind_labview_psd_csm.npz",
        "sha256": "9be47265da39374249f34187fac6313f14f8941e17ece30fd4580621690f1bf1",
        "frequency_key": "freqs",
        "csm_key": "csm",
        "storage_dtype": "complex64",
        "parity_rule": "after complex64 storage conversion, require max_abs_difference <= 8*eps(float32)*max(max_abs(artifact_csm),tiny(float32)) and relative_frobenius_difference <= 8*eps(float32); this permits only eigensolver last-bit variation",
        "parity_epsilon_dtype": "float32",
        "parity_tolerance_multiplier": 8.0,
    }:
        raise ValueError("paper artifact binding changed")

    expected_methods = [
        {
            "name": "current_eigenvalue_clipping",
            "definition": "Reproduce the current conversion path: add 1e-8 times the nonnegative mean diagonal, eigendecompose the Hermitian matrix, and replace negative eigenvalues by zero.",
            "pre_clip_diagonal_loading_fraction": 1e-8,
            "eigenvalue_floor_fraction": 0.0,
        },
        {
            "name": "fixed_diagonal_correlation_projection",
            "definition": "Normalize by the square root of the original positive diagonal, minimize Frobenius distance in unit-correlation coordinates by Dykstra projection onto the PSD/unit-diagonal intersection, then restore the original diagonal scaling.",
            "distance_interpretation": "unweighted Frobenius distance in unit-correlation coordinates; a diagonally weighted distance in raw CSM coordinates; not a raw-CSM Frobenius-nearest claim",
            "normalization": "original_diagonal_to_unit_diagonal",
            "algorithm": "dykstra_alternating_projection",
            "convergence_tolerance": 1e-10,
            "maximum_iterations": 1000,
        },
        {
            "name": "minimal_diagonal_loading",
            "definition": "Add the smallest scalar multiple of the identity that moves the Hermitian matrix to the PSD boundary.",
            "loading_rule": "max(0,-lambda_min(Hermitian_input))",
        },
    ]
    if protocol["methods"] != expected_methods:
        raise ValueError("projection-method contract changed")

    expected_numerics = {
        "dtype": "complex128",
        "hermitian_tolerance_relative": 1e-12,
        "negative_eigenvalue_tolerance_relative": 1e-12,
        "psd_tolerance_relative": 5e-9,
        "fixed_diagonal_tolerance_relative": 5e-12,
        "denominator_floor": 1e-30,
        "finite_values_required": True,
        "fail_on_nonconvergence": True,
        "fail_on_psd_violation": True,
        "fail_on_fixed_diagonal_violation": True,
    }
    if protocol["numerics"] != expected_numerics:
        raise ValueError("numerical contract changed")
    if protocol["endpoints"] != {
        "primary": {
            "name": "legacy_band_unique_union",
            "role": "primary",
            "selection": "unique union of six inclusive legacy-band memberships",
            "inclusive_band_membership_count": 85,
            "expected_unique_frequency_count": 81,
        },
        "secondary": {"name": "six_legacy_bands", "role": "secondary", "expected_band_count": 6},
        "diagnostic": {"name": "full_frequency_stack", "role": "diagnostic", "expected_frequency_count": 1250},
    }:
        raise ValueError("endpoint contract changed")
    expected_bands = [
        {"label": "315 Hz", "center_hz": 315.0, "freq_min_hz": 280.0, "freq_max_hz": 355.0, "expected_row_count": 4},
        {"label": "800 Hz", "center_hz": 800.0, "freq_min_hz": 710.0, "freq_max_hz": 900.0, "expected_row_count": 10},
        {"label": "1000 Hz", "center_hz": 1000.0, "freq_min_hz": 900.0, "freq_max_hz": 1120.0, "expected_row_count": 12},
        {"label": "1250 Hz", "center_hz": 1250.0, "freq_min_hz": 1120.0, "freq_max_hz": 1400.0, "expected_row_count": 15},
        {"label": "1600 Hz", "center_hz": 1600.0, "freq_min_hz": 1400.0, "freq_max_hz": 1800.0, "expected_row_count": 21},
        {"label": "2000 Hz", "center_hz": 2000.0, "freq_min_hz": 1800.0, "freq_max_hz": 2240.0, "expected_row_count": 23},
    ]
    if protocol["bands"] != expected_bands:
        raise ValueError("legacy-band contract changed")

    reporting = protocol["reporting"]
    if reporting != {
        "output_mode": "compact_only",
        "output_file_count": 1,
        "include_per_frequency": False,
        "include_matrices": False,
        "method_metrics": [
            "relative_total_frobenius_correction",
            "relative_offdiagonal_frobenius_correction",
            "relative_diagonal_l2_correction",
        ],
        "pairwise_metric": "relative_repaired_csm_frobenius_distance",
        "forbidden_keys": sorted(FORBIDDEN_COMPACT_KEYS),
    }:
        raise ValueError("reporting contract changed")
    output = protocol["output"]
    if output != {
        "relative_path": OUTPUT_RELATIVE_PATH,
        "must_not_exist_during_draft_or_before_execution": True,
        "parent_must_preexist_for_execution": True,
        "publication": "same-directory exclusive temporary file, fsync, exclusive hardlink publish, reread strict validation, and SHA-256 receipt",
        "allow_path_override": False,
    }:
        raise ValueError("output-publication contract changed")
    output_path = PACKAGE_ROOT / output["relative_path"]
    if output_path.exists():
        raise FileExistsError(f"frozen output path must not exist before execution: {output_path}")

    if protocol["implementation_hash_mode"] != "text_lf_v1":
        raise ValueError("implementation hash mode changed")
    expected_paths = [
        "code/ai_damas_project_v2/scripts/run_labview_psd_projection_method_control.py",
        "code/ai_damas_project_v2/tests/test_labview_psd_projection_method_control.py",
        "code/ai_damas_project_v2/src/aero_loc_ml/labview_pairwise.py",
        "code/ai_damas_project_v2/scripts/convert_labview_pairwise_spectra.py",
    ]
    manifest = protocol["implementation_files"]
    if [str(row.get("path")) for row in manifest] != expected_paths:
        raise ValueError("implementation manifest paths or ordering changed")
    for row in manifest:
        if set(row) != {"path", "hash_mode", "sha256"} or row["hash_mode"] != "text_lf_v1":
            raise ValueError("implementation manifest schema changed")
        path = PACKAGE_ROOT / str(row["path"])
        if not path.is_file():
            raise FileNotFoundError(path)
        expected = str(row["sha256"])
        if len(expected) != 64 or text_lf_sha256(path) != expected:
            raise ValueError(f"implementation hash mismatch: {path}")


def _hermitian(matrix: np.ndarray) -> np.ndarray:
    array = np.asarray(matrix, dtype=np.complex128)
    return 0.5 * (array + array.conj().T)


def _matrix_scale(matrix: np.ndarray, floor: float) -> float:
    return max(float(np.linalg.norm(matrix, ord="fro")), float(floor))


def _psd_projection(matrix: np.ndarray) -> np.ndarray:
    eigenvalues, eigenvectors = np.linalg.eigh(_hermitian(matrix))
    clipped = np.maximum(eigenvalues, 0.0)
    return _hermitian((eigenvectors * clipped) @ eigenvectors.conj().T)


def project_current_eigenvalue_clipping(
    matrix: np.ndarray,
    *,
    pre_clip_diagonal_loading_fraction: float,
) -> tuple[np.ndarray, dict[str, Any]]:
    source = _hermitian(matrix)
    mean_diagonal = max(float(np.mean(np.real(np.diag(source)))), 0.0)
    loading = float(pre_clip_diagonal_loading_fraction) * mean_diagonal
    loaded = source + loading * np.eye(source.shape[0], dtype=np.complex128)
    return _psd_projection(loaded), {
        "converged": True,
        "iterations": 1,
        "diagonal_loading_abs": float(loading),
    }


def project_fixed_diagonal_correlation_projection(
    matrix: np.ndarray,
    *,
    convergence_tolerance: float,
    maximum_iterations: int,
    psd_tolerance_relative: float,
    denominator_floor: float,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Frobenius projection in unit-correlation, not raw-CSM, coordinates."""
    source = _hermitian(matrix)
    diagonal = np.real(np.diag(source)).astype(np.float64)
    if not np.isfinite(diagonal).all() or np.any(diagonal <= 0.0):
        raise ValueError("fixed-diagonal projection requires a finite, strictly positive original diagonal")
    root = np.sqrt(diagonal)
    correlation = _hermitian(source / (root[:, None] * root[None, :]))
    np.fill_diagonal(correlation, 1.0)

    y = correlation.copy()
    correction = np.zeros_like(y)
    x_previous = y.copy()
    residual = float("inf")
    converged = False
    iterations = 0
    for iterations in range(1, int(maximum_iterations) + 1):
        y_previous = y.copy()
        residual_matrix = y - correction
        x = _psd_projection(residual_matrix)
        correction = x - residual_matrix
        y = x.copy()
        np.fill_diagonal(y, 1.0)
        y = _hermitian(y)

        norm_x = max(float(np.linalg.norm(x, ord="fro")), float(denominator_floor))
        norm_y = max(float(np.linalg.norm(y, ord="fro")), float(denominator_floor))
        dx = float(np.linalg.norm(x - x_previous, ord="fro")) / norm_x
        dy = float(np.linalg.norm(y - y_previous, ord="fro")) / norm_y
        dxy = float(np.linalg.norm(y - x, ord="fro")) / norm_y
        residual = max(dx, dy, dxy)
        minimum = float(np.min(np.linalg.eigvalsh(y)))
        psd_tolerance = float(psd_tolerance_relative) * _matrix_scale(y, denominator_floor)
        if residual <= float(convergence_tolerance) and minimum >= -psd_tolerance:
            converged = True
            break
        x_previous = x

    repaired = _hermitian(root[:, None] * y * root[None, :])
    np.fill_diagonal(repaired, diagonal.astype(np.complex128))
    return repaired, {
        "converged": bool(converged),
        "iterations": int(iterations),
        "convergence_residual": float(residual),
        "diagonal_loading_abs": 0.0,
    }


def project_minimal_diagonal_loading(matrix: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    source = _hermitian(matrix)
    minimum = float(np.min(np.linalg.eigvalsh(source)))
    loading = max(0.0, -minimum)
    repaired = _hermitian(source + loading * np.eye(source.shape[0], dtype=np.complex128))
    return repaired, {
        "converged": True,
        "iterations": 1,
        "diagonal_loading_abs": float(loading),
    }


def _method_config(protocol: dict[str, Any], method: str) -> dict[str, Any]:
    return next(row for row in protocol["methods"] if row["name"] == method)


def project_by_method(
    matrix: np.ndarray,
    method: str,
    protocol: dict[str, Any],
) -> tuple[np.ndarray, dict[str, Any]]:
    config = _method_config(protocol, method)
    numerics = protocol["numerics"]
    if method == "current_eigenvalue_clipping":
        return project_current_eigenvalue_clipping(
            matrix,
            pre_clip_diagonal_loading_fraction=float(config["pre_clip_diagonal_loading_fraction"]),
        )
    if method == "fixed_diagonal_correlation_projection":
        return project_fixed_diagonal_correlation_projection(
            matrix,
            convergence_tolerance=float(config["convergence_tolerance"]),
            maximum_iterations=int(config["maximum_iterations"]),
            psd_tolerance_relative=float(numerics["psd_tolerance_relative"]),
            denominator_floor=float(numerics["denominator_floor"]),
        )
    if method == "minimal_diagonal_loading":
        return project_minimal_diagonal_loading(matrix)
    raise ValueError(f"unknown projection method: {method}")


def _offdiagonal(matrix: np.ndarray) -> np.ndarray:
    result = np.asarray(matrix).copy()
    np.fill_diagonal(result, 0.0)
    return result


def _validate_input_stack(
    freqs: np.ndarray,
    raw_csm: np.ndarray,
    protocol: dict[str, Any],
    *,
    enforce_expected_shape: bool,
) -> tuple[np.ndarray, np.ndarray]:
    frequency_array = np.asarray(freqs, dtype=np.float64)
    matrix_array = np.asarray(raw_csm, dtype=np.complex128)
    if frequency_array.ndim != 1:
        raise ValueError("frequencies must be one-dimensional")
    if matrix_array.ndim != 3 or matrix_array.shape[1] != matrix_array.shape[2]:
        raise ValueError("raw CSM must have shape (frequency, microphone, microphone)")
    if matrix_array.shape[0] != frequency_array.size:
        raise ValueError("frequency and CSM row counts differ")
    if not np.isfinite(frequency_array).all() or not np.isfinite(matrix_array.real).all() or not np.isfinite(matrix_array.imag).all():
        raise ValueError("input contains non-finite values")
    if np.any(np.diff(frequency_array) <= 0.0):
        raise ValueError("frequency vector must be strictly increasing")
    numerics = protocol["numerics"]
    residual = matrix_array - np.swapaxes(matrix_array.conj(), -1, -2)
    relative = np.linalg.norm(residual.reshape(matrix_array.shape[0], -1), axis=1) / np.maximum(
        np.linalg.norm(matrix_array.reshape(matrix_array.shape[0], -1), axis=1),
        float(numerics["denominator_floor"]),
    )
    if float(np.max(relative)) > float(numerics["hermitian_tolerance_relative"]):
        raise ValueError("input is not Hermitian within the frozen tolerance")
    if np.any(np.real(np.diagonal(matrix_array, axis1=-2, axis2=-1)) <= 0.0):
        raise ValueError("input diagonal must be strictly positive")
    if enforce_expected_shape:
        expected = tuple(int(value) for value in protocol["input"]["expected_matrix_shape"])
        if matrix_array.shape != expected:
            raise ValueError(f"input shape {matrix_array.shape} differs from frozen {expected}")
    return frequency_array, 0.5 * (matrix_array + np.swapaxes(matrix_array.conj(), -1, -2))


def compute_projection_records(
    freqs: np.ndarray,
    raw_csm: np.ndarray,
    protocol: dict[str, Any],
    *,
    enforce_expected_shape: bool = True,
) -> tuple[
    list[dict[str, Any]],
    dict[str, list[dict[str, Any]]],
    dict[str, list[dict[str, Any]]],
]:
    frequencies, matrices = _validate_input_stack(
        freqs, raw_csm, protocol, enforce_expected_shape=enforce_expected_shape
    )
    numerics = protocol["numerics"]
    denominator_floor = float(numerics["denominator_floor"])
    raw_rows: list[dict[str, Any]] = []
    method_rows: dict[str, list[dict[str, Any]]] = {method: [] for method in METHODS}
    pair_rows: dict[str, list[dict[str, Any]]] = {
        _pair_key(*pair): [] for pair in METHOD_PAIRS
    }
    for frequency, source in zip(frequencies, matrices):
        raw_eigenvalues = np.linalg.eigvalsh(source)
        raw_scale = _matrix_scale(source, denominator_floor)
        raw_negative_tolerance = float(numerics["negative_eigenvalue_tolerance_relative"]) * raw_scale
        raw_negative = raw_eigenvalues < -raw_negative_tolerance
        raw_offdiagonal = _offdiagonal(source)
        raw_diagonal = np.real(np.diag(source))
        mean_diagonal = max(float(np.mean(raw_diagonal)), denominator_floor)
        raw_rows.append(
            {
                "frequency_hz": float(frequency),
                "raw_fro_sq": float(np.linalg.norm(source, ord="fro") ** 2),
                "raw_offdiagonal_fro_sq": float(np.linalg.norm(raw_offdiagonal, ord="fro") ** 2),
                "raw_diagonal_l2_sq": float(np.linalg.norm(raw_diagonal) ** 2),
                "minimum_eigenvalue": float(np.min(raw_eigenvalues)),
                "negative_eigenvalue_count": int(np.sum(raw_negative)),
                "negative_eigenvalue_abs_sum": float(np.sum(np.abs(raw_eigenvalues[raw_negative]))),
            }
        )
        repaired_by_method: dict[str, np.ndarray] = {}
        for method in METHODS:
            repaired, diagnostics = project_by_method(source, method, protocol)
            repaired_by_method[method] = repaired
            if not np.isfinite(repaired.real).all() or not np.isfinite(repaired.imag).all():
                raise FloatingPointError(f"{method}: non-finite repaired matrix")
            hermitian_relative = float(np.linalg.norm(repaired - repaired.conj().T, ord="fro")) / _matrix_scale(
                repaired, denominator_floor
            )
            if hermitian_relative > float(numerics["hermitian_tolerance_relative"]):
                raise AssertionError(f"{method}: Hermitian constraint failed")
            repaired_eigenvalues = np.linalg.eigvalsh(_hermitian(repaired))
            repaired_scale = _matrix_scale(repaired, denominator_floor)
            diagnostic_tolerance = (
                float(numerics["negative_eigenvalue_tolerance_relative"]) * repaired_scale
            )
            repaired_negative_diagnostic = repaired_eigenvalues < -diagnostic_tolerance
            psd_pass_tolerance = float(numerics["psd_tolerance_relative"]) * repaired_scale
            if np.any(repaired_eigenvalues < -psd_pass_tolerance):
                raise AssertionError(f"{method}: PSD constraint failed")
            if not bool(diagnostics["converged"]):
                raise RuntimeError(f"{method}: alternating projection did not converge")

            difference = repaired - source
            offdiagonal_difference = _offdiagonal(difference)
            diagonal_difference = np.real(np.diag(difference))
            total_abs = float(np.linalg.norm(difference, ord="fro"))
            offdiagonal_abs = float(np.linalg.norm(offdiagonal_difference, ord="fro"))
            diagonal_abs = float(np.linalg.norm(diagonal_difference))
            maximum_diagonal_change = float(np.max(np.abs(diagonal_difference)))
            if method == "fixed_diagonal_correlation_projection":
                diagonal_tolerance = float(numerics["fixed_diagonal_tolerance_relative"]) * max(
                    float(np.max(np.abs(raw_diagonal))), denominator_floor
                )
                if maximum_diagonal_change > diagonal_tolerance:
                    raise AssertionError("fixed-diagonal constraint failed")
            loading_abs = float(diagnostics["diagonal_loading_abs"])
            method_rows[method].append(
                {
                    "frequency_hz": float(frequency),
                    "total_correction_fro_sq": total_abs**2,
                    "offdiagonal_correction_fro_sq": offdiagonal_abs**2,
                    "diagonal_correction_l2_sq": diagonal_abs**2,
                    "minimum_eigenvalue": float(np.min(repaired_eigenvalues)),
                    "negative_eigenvalue_count": int(np.sum(repaired_negative_diagnostic)),
                    "psd_passed": True,
                    "maximum_diagonal_abs_change": maximum_diagonal_change,
                    "diagonal_loading_abs": loading_abs,
                    "diagonal_loading_relative_to_mean_diagonal": loading_abs / mean_diagonal,
                    "iterations": int(diagnostics["iterations"]),
                    "converged": bool(diagnostics["converged"]),
                }
            )
        for first, second in METHOD_PAIRS:
            difference = repaired_by_method[first] - repaired_by_method[second]
            pair_rows[_pair_key(first, second)].append(
                {
                    "frequency_hz": float(frequency),
                    "distance_fro_sq": float(np.linalg.norm(difference, ord="fro") ** 2),
                }
            )
    return raw_rows, method_rows, pair_rows


def summarize_indices(
    indices: list[int],
    raw_rows: list[dict[str, Any]],
    method_rows: dict[str, list[dict[str, Any]]],
    pair_rows: dict[str, list[dict[str, Any]]],
    *,
    denominator_floor: float,
    negative_eigenvalue_tolerance_relative: float,
    psd_tolerance_relative: float,
) -> dict[str, Any]:
    if not indices:
        raise ValueError("cannot summarize an empty frequency selection")
    raw_fro = math.sqrt(sum(float(raw_rows[index]["raw_fro_sq"]) for index in indices))
    raw_offdiagonal = math.sqrt(sum(float(raw_rows[index]["raw_offdiagonal_fro_sq"]) for index in indices))
    raw_diagonal = math.sqrt(sum(float(raw_rows[index]["raw_diagonal_l2_sq"]) for index in indices))
    result: dict[str, Any] = {
        "n_frequency_rows": int(len(indices)),
        "raw": {
            "diagnostic_negative_threshold_relative": float(
                negative_eigenvalue_tolerance_relative
            ),
            "minimum_eigenvalue": float(min(float(raw_rows[index]["minimum_eigenvalue"]) for index in indices)),
            "negative_eigenvalue_count_total": int(sum(int(raw_rows[index]["negative_eigenvalue_count"]) for index in indices)),
            "negative_eigenvalue_abs_sum": float(sum(float(raw_rows[index]["negative_eigenvalue_abs_sum"]) for index in indices)),
        },
        "methods": {},
        "repaired_csm_pairwise_distances": {},
    }
    for method in METHODS:
        selected = [method_rows[method][index] for index in indices]
        total = math.sqrt(sum(float(row["total_correction_fro_sq"]) for row in selected))
        offdiagonal = math.sqrt(sum(float(row["offdiagonal_correction_fro_sq"]) for row in selected))
        diagonal = math.sqrt(sum(float(row["diagonal_correction_l2_sq"]) for row in selected))
        loading = [float(row["diagonal_loading_abs"]) for row in selected]
        loading_relative = [float(row["diagonal_loading_relative_to_mean_diagonal"]) for row in selected]
        iterations = [int(row["iterations"]) for row in selected]
        result["methods"][method] = {
            "relative_total_frobenius_correction": float(total / max(raw_fro, denominator_floor)),
            "relative_offdiagonal_frobenius_correction": float(offdiagonal / max(raw_offdiagonal, denominator_floor)),
            "relative_diagonal_l2_correction": float(diagonal / max(raw_diagonal, denominator_floor)),
            "diagnostic_negative_threshold_relative": float(
                negative_eigenvalue_tolerance_relative
            ),
            "projected_minimum_eigenvalue": float(min(float(row["minimum_eigenvalue"]) for row in selected)),
            "projected_negative_eigenvalue_count_total": int(sum(int(row["negative_eigenvalue_count"]) for row in selected)),
            "psd_pass_gate_relative": float(psd_tolerance_relative),
            "psd_passed": bool(all(bool(row["psd_passed"]) for row in selected)),
            "maximum_diagonal_abs_change": float(max(float(row["maximum_diagonal_abs_change"]) for row in selected)),
            "diagonal_loading_abs_sum": float(sum(loading)),
            "diagonal_loading_relative_to_mean_diagonal_mean": float(np.mean(loading_relative)),
            "diagonal_loading_relative_to_mean_diagonal_maximum": float(max(loading_relative)),
            "all_converged": bool(all(bool(row["converged"]) for row in selected)),
            "mean_iterations": float(np.mean(iterations)),
            "maximum_iterations": int(max(iterations)),
        }
    for first, second in METHOD_PAIRS:
        key = _pair_key(first, second)
        distance = math.sqrt(
            sum(float(pair_rows[key][index]["distance_fro_sq"]) for index in indices)
        )
        result["repaired_csm_pairwise_distances"][key] = {
            "relative_frobenius_distance": float(
                distance / max(raw_fro, denominator_floor)
            )
        }
    return result


def build_compact_report(
    protocol: dict[str, Any],
    freqs: np.ndarray,
    raw_csm: np.ndarray,
    *,
    protocol_sha256: str,
    input_identity: dict[str, Any],
    enforce_expected_shape: bool = True,
    strict_validation: bool = True,
) -> dict[str, Any]:
    started = time.perf_counter()
    raw_rows, method_rows, pair_rows = compute_projection_records(
        freqs,
        raw_csm,
        protocol,
        enforce_expected_shape=enforce_expected_shape,
    )
    frequency_array = np.asarray(freqs, dtype=np.float64)
    denominator_floor = float(protocol["numerics"]["denominator_floor"])
    negative_tolerance = float(
        protocol["numerics"]["negative_eigenvalue_tolerance_relative"]
    )
    psd_tolerance = float(protocol["numerics"]["psd_tolerance_relative"])
    all_indices = list(range(frequency_array.size))
    all_stack = summarize_indices(
        all_indices,
        raw_rows,
        method_rows,
        pair_rows,
        denominator_floor=denominator_floor,
        negative_eigenvalue_tolerance_relative=negative_tolerance,
        psd_tolerance_relative=psd_tolerance,
    )
    bands: list[dict[str, Any]] = []
    band_indices: list[list[int]] = []
    for band in protocol["bands"]:
        lo = float(band["freq_min_hz"])
        hi = float(band["freq_max_hz"])
        indices = [index for index, frequency in enumerate(frequency_array) if lo <= float(frequency) <= hi]
        if len(indices) != int(band["expected_row_count"]):
            raise ValueError(
                f"{band['label']}: selected {len(indices)} rows, expected {band['expected_row_count']}"
            )
        band_indices.append(indices)
        bands.append(
            {
                "endpoint_role": "secondary",
                "label": str(band["label"]),
                "center_hz": float(band["center_hz"]),
                "freq_min_hz": lo,
                "freq_max_hz": hi,
                "summary": summarize_indices(
                    indices,
                    raw_rows,
                    method_rows,
                    pair_rows,
                    denominator_floor=denominator_floor,
                    negative_eigenvalue_tolerance_relative=negative_tolerance,
                    psd_tolerance_relative=psd_tolerance,
                ),
            }
        )
    inclusive_membership_count = sum(len(indices) for indices in band_indices)
    union_indices = sorted({index for indices in band_indices for index in indices})
    expected_primary = int(protocol["endpoints"]["primary"]["expected_unique_frequency_count"])
    expected_membership = int(protocol["endpoints"]["primary"]["inclusive_band_membership_count"])
    if len(union_indices) != expected_primary or inclusive_membership_count != expected_membership:
        raise ValueError(
            "legacy-band union endpoint differs from the frozen 85-membership/81-unique contract"
        )
    result = {
        "schema_version": 1,
        "experiment": EXPERIMENT,
        "status": "completed",
        "paper_evidence_eligible": True,
        "output_mode": "compact_only",
        "claim_scope": CLAIM_SCOPE,
        "output_relative_path": OUTPUT_RELATIVE_PATH,
        "protocol_sha256": str(protocol_sha256),
        "input_identity": input_identity,
        "endpoints": {
            "primary_legacy_band_union": {
                "endpoint_role": "primary",
                "selection": "unique_union_of_six_inclusive_legacy_bands",
                "inclusive_band_membership_count": int(inclusive_membership_count),
                "unique_frequency_count": int(len(union_indices)),
                "summary": summarize_indices(
                    union_indices,
                    raw_rows,
                    method_rows,
                    pair_rows,
                    denominator_floor=denominator_floor,
                    negative_eigenvalue_tolerance_relative=negative_tolerance,
                    psd_tolerance_relative=psd_tolerance,
                ),
            },
            "secondary_legacy_bands": bands,
            "full_stack_diagnostic": {
                "endpoint_role": "diagnostic",
                "selection": "all_1250_frequency_rows",
                "summary": all_stack,
            },
        },
        "runtime_seconds": float(time.perf_counter() - started),
        "runtime_versions": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
        },
    }
    if strict_validation:
        validate_compact_output(result, protocol)
    return result


def _verify_paper_artifact_parity(
    protocol: dict[str, Any],
    freqs: np.ndarray,
    raw_csm: np.ndarray,
) -> dict[str, Any]:
    artifact_spec = protocol["paper_artifact"]
    artifact_path = PACKAGE_ROOT / str(artifact_spec["relative_path"])
    artifact_hash = sha256_file(artifact_path)
    if artifact_hash != str(artifact_spec["sha256"]):
        raise ValueError("paper CSM artifact hash differs from the frozen protocol")
    with np.load(artifact_path, allow_pickle=False) as payload:
        if artifact_spec["frequency_key"] not in payload.files or artifact_spec["csm_key"] not in payload.files:
            raise ValueError("paper CSM artifact is missing frozen array keys")
        artifact_freqs = np.asarray(payload[str(artifact_spec["frequency_key"])])
        artifact_csm = np.asarray(payload[str(artifact_spec["csm_key"])])
    if artifact_csm.dtype != np.dtype(np.complex64):
        raise ValueError("paper CSM artifact storage dtype differs from complex64")
    if artifact_csm.shape != raw_csm.shape or not np.array_equal(artifact_freqs, freqs):
        raise ValueError("paper CSM artifact coordinates differ from the frozen raw stack")

    current = np.empty(raw_csm.shape, dtype=np.complex64)
    config = _method_config(protocol, "current_eigenvalue_clipping")
    for index, matrix in enumerate(raw_csm):
        repaired, _ = project_current_eigenvalue_clipping(
            matrix,
            pre_clip_diagonal_loading_fraction=float(
                config["pre_clip_diagonal_loading_fraction"]
            ),
        )
        current[index] = repaired.astype(np.complex64)
    difference = current.astype(np.complex128) - artifact_csm.astype(np.complex128)
    epsilon = float(np.finfo(np.dtype(str(artifact_spec["parity_epsilon_dtype"]))).eps)
    tiny = float(np.finfo(np.dtype(str(artifact_spec["parity_epsilon_dtype"]))).tiny)
    multiplier = float(artifact_spec["parity_tolerance_multiplier"])
    artifact_scale = max(float(np.max(np.abs(artifact_csm))), tiny)
    artifact_frobenius = max(
        float(np.linalg.norm(artifact_csm.astype(np.complex128).ravel())), tiny
    )
    maximum = float(np.max(np.abs(difference)))
    relative_frobenius = float(np.linalg.norm(difference.ravel()) / artifact_frobenius)
    if (
        maximum > multiplier * epsilon * artifact_scale
        or relative_frobenius > multiplier * epsilon
    ):
        raise ValueError(
            "current clipping arm differs from the paper complex64 artifact beyond the "
            f"frozen eigensolver tolerance; max_abs={maximum}, "
            f"relative_frobenius={relative_frobenius}"
        )
    return {
        "paper_artifact_sha256": artifact_hash,
        "paper_artifact_storage_dtype": str(artifact_csm.dtype),
        "current_arm_paper_artifact_parity": True,
    }


def load_and_verify_input(
    protocol: dict[str, Any], input_root: Path
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    input_spec = protocol["input"]
    tree_hash, file_count = pairwise_tree_sha256(input_root)
    if file_count != int(input_spec["expected_file_count"]):
        raise ValueError(f"pair-file count {file_count} differs from frozen {input_spec['expected_file_count']}")
    if tree_hash != str(input_spec["pairwise_tree_sha256"]):
        raise ValueError("pairwise input tree hash differs from the frozen protocol")
    freqs, raw_csm = build_pairwise_csm(
        input_root,
        n_mics=int(input_spec["n_mics"]),
        pressure_ref=float(input_spec["pressure_ref_pa"]),
        phase_sign=float(input_spec["phase_sign"]),
    )
    freqs, raw_csm = _validate_input_stack(freqs, raw_csm, protocol, enforce_expected_shape=True)
    canonical_hash = canonical_input_sha256(freqs, raw_csm)
    if canonical_hash != str(input_spec["canonical_matrix_sha256"]):
        raise ValueError("canonical Hermitian matrix hash differs from the frozen protocol")
    artifact_identity = _verify_paper_artifact_parity(protocol, freqs, raw_csm)
    return freqs, raw_csm, {
        "pairwise_tree_sha256": tree_hash,
        "pair_file_count": int(file_count),
        "canonical_matrix_sha256": canonical_hash,
        "frequency_count": int(freqs.size),
        "matrix_shape": [int(value) for value in raw_csm.shape],
        **artifact_identity,
    }


def _strict_json_bytes(raw: bytes) -> dict[str, Any]:
    def reject_constant(token: str) -> None:
        raise ValueError(f"non-finite JSON token: {token}")

    payload = json.loads(raw.decode("utf-8"), parse_constant=reject_constant)
    if not isinstance(payload, dict):
        raise ValueError("compact output must be a JSON object")
    return payload


def publish_compact_result(
    result: dict[str, Any],
    protocol: dict[str, Any],
    output_path: Path,
) -> str:
    """Publish without overwrite using a same-directory temporary hardlink."""
    validate_compact_output(result, protocol)
    frozen_output_path = PACKAGE_ROOT / str(protocol["output"]["relative_path"])
    if Path(output_path) != frozen_output_path:
        raise ValueError("output path override is forbidden by the frozen protocol")
    if output_path.exists():
        raise FileExistsError(f"refusing to overwrite {output_path}")
    if not output_path.parent.is_dir():
        raise FileNotFoundError(
            f"output parent must be created explicitly after protocol freeze: {output_path.parent}"
        )
    serialized = (json.dumps(result, indent=2, allow_nan=False) + "\n").encode("utf-8")
    temporary = output_path.parent / (
        f".{output_path.name}.tmp-{os.getpid()}-{time.time_ns()}"
    )
    try:
        with temporary.open("xb") as handle:
            handle.write(serialized)
            handle.flush()
            os.fsync(handle.fileno())
        temporary_payload = _strict_json_bytes(temporary.read_bytes())
        validate_compact_output(temporary_payload, protocol)
        if temporary_payload != result:
            raise RuntimeError("temporary compact result changed during serialization")
        temporary_hash = sha256_file(temporary)
        os.link(temporary, output_path)
        published_payload = _strict_json_bytes(output_path.read_bytes())
        validate_compact_output(published_payload, protocol)
        if published_payload != result:
            raise RuntimeError("published compact result differs from the validated temporary file")
        published_hash = sha256_file(output_path)
        if published_hash != temporary_hash:
            raise RuntimeError("published compact result hash differs from temporary file")
        return published_hash
    finally:
        if temporary.exists():
            temporary.unlink()


def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--protocol",
        type=Path,
        default=PACKAGE_ROOT / "evidence" / "labview_psd_projection_method_control_protocol.json",
    )
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--verify-input", action="store_true")
    args = parser.parse_args(argv)

    protocol, protocol_sha = load_json_snapshot(args.protocol)
    validate_protocol(protocol, allow_draft=bool(args.preflight))
    input_root = PACKAGE_ROOT / str(protocol["input"]["relative_path"])
    output_path = PACKAGE_ROOT / str(protocol["output"]["relative_path"])

    if args.preflight:
        result: dict[str, Any] = {
            "preflight": "passed",
            "protocol_status": str(protocol["status"]),
            "protocol_sha256": protocol_sha,
            "input_verified": False,
        }
        if args.verify_input:
            _, _, identity = load_and_verify_input(protocol, input_root)
            result["input_verified"] = True
            result["input_identity"] = identity
        print(json.dumps(result, sort_keys=True))
        return result

    freqs, raw_csm, identity = load_and_verify_input(protocol, input_root)
    result = build_compact_report(
        protocol,
        freqs,
        raw_csm,
        protocol_sha256=protocol_sha,
        input_identity=identity,
        enforce_expected_shape=True,
    )
    if sha256_file(args.protocol) != protocol_sha:
        raise RuntimeError("protocol changed during execution")
    validate_protocol(protocol, allow_draft=False)
    final_tree_hash, final_file_count = pairwise_tree_sha256(input_root)
    if final_tree_hash != identity["pairwise_tree_sha256"] or final_file_count != identity["pair_file_count"]:
        raise RuntimeError("pairwise input changed during execution")
    artifact_path = PACKAGE_ROOT / str(protocol["paper_artifact"]["relative_path"])
    if sha256_file(artifact_path) != identity["paper_artifact_sha256"]:
        raise RuntimeError("paper CSM artifact changed during execution")
    published_sha256 = publish_compact_result(
        result,
        protocol,
        output_path,
    )
    reread = _strict_json_bytes(output_path.read_bytes())
    validate_compact_output(reread, protocol)
    if reread != result or sha256_file(output_path) != published_sha256:
        raise RuntimeError("post-publication reread verification failed")
    print(
        json.dumps(
            {
                "output_relative_path": protocol["output"]["relative_path"],
                "sha256": published_sha256,
                "status": "completed",
                "paper_evidence_eligible": True,
            },
            sort_keys=True,
        )
    )
    return result


if __name__ == "__main__":
    main()
