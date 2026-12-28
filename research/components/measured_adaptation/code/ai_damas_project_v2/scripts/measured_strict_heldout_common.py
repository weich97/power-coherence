"""Shared contracts for the strict held-out measured proxy-CSM chain.

This module contains no experiment execution.  It validates the frozen
union-22 split, bound artifacts, and result locations used by the independent
training and injection runners.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
PACKAGE_ROOT = SCRIPT_DIR.parents[2]


EXPECTED_SEEDS = (91, 92, 93)
EXPECTED_PRESENTATION_SEED = 91
EXPECTED_REPAIRS = (
    "current_eigenvalue_clipping",
    "fixed_diagonal_correlation_projection",
)
EXPECTED_RESIDUAL_INDICES = tuple(range(4, 80, 5))
EXPECTED_INJECTION_ROWS = (
    (315.0, 2, 16, 320.0),
    (800.0, 8, 40, 800.0),
    (1000.0, 18, 50, 1000.0),
    (1250.0, 30, 62, 1240.0),
    (1600.0, 48, 80, 1600.0),
    (2000.0, 68, 100, 2000.0),
)
EXPECTED_UNION_INDICES = tuple(
    sorted(set(EXPECTED_RESIDUAL_INDICES) | {row[1] for row in EXPECTED_INJECTION_ROWS})
)
EXPECTED_TRAIN_INDICES = tuple(
    index for index in range(81) if index not in EXPECTED_UNION_INDICES
)
EXPECTED_ROW_MANIFEST_SHA256 = (
    "cd888f1b32952dbfc2e89ac739e2548f554d6150b067100d93deafe729168c2e"
)
EXPECTED_SPLIT_INDEX_MANIFEST_SHA256 = (
    "2dd1cbb15278cd5537562ae7ded141368e6e824799e6e3276408d6951fe97d3f"
)
EXPECTED_PRIVATE_PROXY_SHA256 = (
    "9be47265da39374249f34187fac6313f14f8941e17ece30fd4580621690f1bf1"
)


def _reject_constant(value: str) -> None:
    raise ValueError(f"non-finite JSON constant is forbidden: {value}")


def load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject_constant)
    if not isinstance(value, dict):
        raise ValueError(f"JSON root must be an object: {path}")
    return value


def canonical_json_sha256(value: Any) -> str:
    payload = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path, mode: str = "raw_v1") -> str:
    if mode == "raw_v1":
        payload = path.read_bytes()
    elif mode == "text_lf_v1":
        payload = path.read_text(encoding="utf-8").replace("\r\n", "\n").replace("\r", "\n").encode("utf-8")
    else:
        raise ValueError(f"unsupported hash mode: {mode}")
    return hashlib.sha256(payload).hexdigest()


def resolve_package_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PACKAGE_ROOT / path


def _finite(value: Any) -> bool:
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return True
    if isinstance(value, (int, float)):
        return math.isfinite(float(value))
    if isinstance(value, dict):
        return all(_finite(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return all(_finite(item) for item in value)
    return False


def require_finite(value: Any, *, label: str = "value") -> None:
    if not _finite(value):
        raise ValueError(f"{label} contains a non-finite or unsupported value")


def atomic_write_json(path: Path, value: dict[str, Any]) -> str:
    require_finite(value, label="JSON output")
    payload = json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(payload, encoding="utf-8", newline="\n")
    temporary.replace(path)
    return sha256_file(path)


def validate_bound_file(row: dict[str, Any]) -> Path:
    path = resolve_package_path(row["path"])
    if not path.is_file():
        raise FileNotFoundError(f"bound file is absent: {path}")
    if "bytes" in row and int(row["bytes"]) != path.stat().st_size:
        raise ValueError(f"bound file size changed: {path}")
    actual = sha256_file(path, str(row.get("hash_mode", "raw_v1")))
    if actual.lower() != str(row["sha256"]).lower():
        raise ValueError(f"bound file hash changed: {path}")
    return path


def validate_protocol(protocol: dict[str, Any], *, validate_files: bool = True) -> None:
    if int(protocol.get("schema_version", -1)) != 1:
        raise ValueError("strict held-out protocol schema changed")
    if protocol.get("protocol_id") != "measured_proxy_strict_heldout_union22_v1":
        raise ValueError("strict held-out protocol id changed")
    if protocol.get("status") not in {
        "freeze_candidate_independent_review_required",
        "frozen_before_results",
    }:
        raise ValueError("protocol is neither a freeze candidate nor frozen")
    if protocol.get("result_state_at_freeze") != "not_run":
        raise ValueError("protocol must be frozen before results")
    if protocol.get("paper_evidence_eligible") is not False:
        raise ValueError("freeze candidate cannot yet be paper-evidence eligible")
    if tuple(int(v) for v in protocol.get("seeds", [])) != EXPECTED_SEEDS:
        raise ValueError("formal seed set must be exactly 91/92/93")
    if tuple(protocol.get("repair_methods", [])) != EXPECTED_REPAIRS:
        raise ValueError("repair method order changed")
    if int(protocol.get("presentation_seed", -1)) != EXPECTED_PRESENTATION_SEED:
        raise ValueError("presentation seed must be fixed to seed 91")
    private_input = protocol.get("private_proxy_input", {})
    if private_input.get("role") != "current_clipping_proxy_csm" or private_input.get(
        "sha256"
    ) != EXPECTED_PRIVATE_PROXY_SHA256:
        raise ValueError("strict current-clipping proxy identity changed")

    split = protocol["split"]
    if int(split["unique_row_count"]) != 81 or int(split["membership_count"]) != 85:
        raise ValueError("81-row/85-membership contract changed")
    if tuple(int(v) for v in split["residual_test_dataset_indices"]) != EXPECTED_RESIDUAL_INDICES:
        raise ValueError("16-row residual set changed")
    injection = tuple(
        (
            float(row["band_hz"]),
            int(row["dataset_index"]),
            int(row["raw_frequency_index"]),
            float(row["frequency_hz"]),
        )
        for row in split["injection_test_rows"]
    )
    if injection != EXPECTED_INJECTION_ROWS:
        raise ValueError("six-row injection set changed")
    if tuple(int(v) for v in split["test_union_dataset_indices"]) != EXPECTED_UNION_INDICES:
        raise ValueError("union-22 test set changed")
    if tuple(int(v) for v in split["train_dataset_indices"]) != EXPECTED_TRAIN_INDICES:
        raise ValueError("59-row training complement changed")
    if split.get("row_manifest_sha256") != EXPECTED_ROW_MANIFEST_SHA256:
        raise ValueError("frozen 81-row manifest hash changed")
    if split.get("split_index_manifest_sha256") != EXPECTED_SPLIT_INDEX_MANIFEST_SHA256:
        raise ValueError("frozen split-index manifest hash changed")
    if int(split["expected_train_count"]) != 59 or int(split["expected_test_union_count"]) != 22:
        raise ValueError("59/22 split counts changed")
    if set(EXPECTED_RESIDUAL_INDICES) & {row[1] for row in EXPECTED_INJECTION_ROWS}:
        raise AssertionError("internal residual/injection split overlap")

    training = protocol["training"]
    if training.get("unrolled_anchor_mode") != "none" or float(training.get("unrolled_anchor_weight", -1.0)) != 0.0:
        raise ValueError("strict held-out chain must be explicitly unanchored")
    expected_training = {
        "measured_finetune_steps": 300,
        "schedule_training_updates": 30,
        "schedule_batch_size": 4,
        "refinement_steps": 80,
        "rank": 16,
        "channels": 32,
        "nonlearned_seed": 91,
    }
    for key, expected in expected_training.items():
        if int(training.get(key, -1)) != expected:
            raise ValueError(f"training contract changed for {key}")
    if training.get("optimizer") != "adam":
        raise ValueError("strict held-out refiner must use Adam")

    baselines = protocol.get("measured_baselines", {})
    expected_baselines = {
        "bf_dr": {"diagonal_removed": True},
        "clean_sc": {"iterations": 12, "loop_gain": 0.6, "diagonal_removed": True},
        "sparse_cf": {"iterations": 80, "sparsity": 0.0, "offdiagonal_objective": True},
        "low_rank_cf": {
            "rank": 16,
            "steps": 80,
            "restarts": 8,
            "learning_rate": 0.05,
            "jitter": 0.2,
        },
    }
    for method, expected in expected_baselines.items():
        if baselines.get(method) != expected:
            raise ValueError(f"measured baseline contract changed for {method}")
    feature_contract = protocol.get("measured_feature_contract", {})
    expected_feature_contract = {
        "condition_mode": "frequency_xy",
        "frequency_transform": "log10_hz",
        "frequency_standardization_rows": "59_train_rows_only",
        "frequency_log10_mean": 3.1205823367621575,
        "frequency_log10_std": 0.19860831581314287,
        "xy_standardization": "fixed_scan_grid_only",
        "eigenmap_normalization": "within_observation_only",
        "global_csm_feature_normalization": "within_observation_only",
        "held_out_rows_contribute_to_feature_statistics": False,
        "injected_and_background_features_share_training_only_statistics": True,
    }
    if feature_contract != expected_feature_contract:
        raise ValueError("strict measured feature contract changed")

    if protocol.get("learned_refiner_contract") != {
        "anchor_mode": "none",
        "anchor_weight": 0.0,
        "rank": 16,
        "optimizer": "adam",
        "steps": 80,
    }:
        raise ValueError("strict learned-refiner headline contract changed")
    expected_refinement = {
        "covariance_parameterization": "S=L L* with rank 16",
        "csm_objective": (
            "relative Frobenius residual on the off-diagonal CSM after a per-observation "
            "nonnegative least-squares scale fit"
        ),
        "csm_weight": 1.0,
        "source_power": (
            "p_i=sum_r |L_ir|^2, normalized to unit sum inside each observation for spatial regularization"
        ),
        "rotor_outside_weight": 1.0,
        "sqrt_sparsity_weight": 0.03,
        "total_variation_weight": 0.02,
        "anchor_mode": "none",
        "anchor_weight": 0.0,
        "hard_support": (
            "multiply L by the rotor mask before refinement and after every update"
        ),
        "optimizer": {
            "name": "adam",
            "beta1": 0.9,
            "beta2": 0.999,
            "epsilon": 1e-8,
        },
        "learned_refiner": {
            "steps": 80,
            "initial_step_size": 0.05,
            "step_sizes": "80 positive seed-specific learned schedule values",
            "initialization": "one seed-specific real-adapted learned factor",
            "restarts": 1,
        },
        "low_rank_cf": {
            "steps": 80,
            "fixed_step_size": 0.05,
            "initialization": "BF-DR normalized power with deterministic random phases",
            "restarts": 8,
            "restart_jitter": 0.2,
            "restart_selection": (
                "minimum final best-scaled off-diagonal CSM residual"
            ),
        },
        "comparison_boundary": (
            "the two refiners share the covariance objective, spatial regularizers, hard support, "
            "Adam coefficients, rank, and step budget; they differ in initialization, fixed versus "
            "learned step schedule, and restart policy"
        ),
    }
    if protocol.get("shared_refinement_objective_contract") != expected_refinement:
        raise ValueError("strict shared-refinement objective contract changed")

    if int(protocol["execution_plan"]["records_per_seed"]) != 3240:
        raise ValueError("per-seed injection record count changed")
    if int(protocol["execution_plan"]["combined_records"]) != 9720:
        raise ValueError("three-seed injection record count changed")

    dependence = protocol.get("seed_dependence_contract", {})
    if dependence.get("fixed_label") != "fixed_nonlearned" or dependence.get(
        "learned_label"
    ) != "learned_seed_specific":
        raise ValueError("strict seed-dependence labels changed")
    if dependence.get("fixed_residual_methods") != [
        "BF-DR",
        "CLEAN-SC",
        "Sparse-CF",
        "LowRank-CF",
        "Synthetic-only ML",
    ]:
        raise ValueError("fixed residual seed-dependence panel changed")
    if dependence.get("fixed_injection_methods") != [
        "BF-DR residual-linear",
        "Sparse-CF absolute increment",
        "Innovation-BF (LowRank-CF bg)",
    ]:
        raise ValueError("fixed injection seed-dependence panel changed")
    if dependence.get("fixed_row_reporting") != {
        "n_unique_evaluations": 1,
        "n_repeated_identity_checks": 3,
        "forbidden_fields": ["n_seeds", "seed_mean", "seed_min", "seed_max"],
    }:
        raise ValueError("fixed-row reporting contract changed")
    if dependence.get("learned_row_reporting") != {
        "n_seeds": 3,
        "report_seed_mean_min_max": True,
    }:
        raise ValueError("learned-row reporting contract changed")

    expected_residual_reporting = {
        "primary_endpoint": {
            "subset": "residual_test",
            "role": "primary_row_weighted_proxy_csm_residual_endpoint",
            "aggregation": "row_weighted_micro_average_across_16_unique_frequency_rows",
            "frequency_range_hz": [720.0, 2220.0],
            "nominal_band_membership_counts": {
                "315": 0,
                "800": 2,
                "1000": 3,
                "1250": 3,
                "1600": 4,
                "2000": 5,
            },
            "nominal_band_membership_total": 17,
            "description_boundary": (
                "five_nonempty_nominal_bands; not a six-band or 315-Hz residual endpoint"
            ),
        },
        "secondary_endpoint": {
            "subset": "injection_test",
            "role": "secondary_band_balanced_proxy_csm_residual_endpoint",
            "aggregation": (
                "equal_weight_micro_average_across_one_predeclared_row_per_nominal_band"
            ),
            "frequency_range_hz": [320.0, 2000.0],
            "nominal_band_membership_counts": {
                "315": 1,
                "800": 1,
                "1000": 1,
                "1250": 1,
                "1600": 1,
                "2000": 1,
            },
            "nominal_band_membership_total": 6,
            "description_boundary": (
                "secondary descriptive endpoint; the same six rows are reserved for injection testing"
            ),
        },
        "dataset_indices_by_nominal_band": {
            "residual_test": {
                "315": [],
                "800": [4, 9],
                "1000": [14, 19, 24],
                "1250": [24, 29, 34],
                "1600": [39, 44, 49, 54],
                "2000": [59, 64, 69, 74, 79],
            },
            "injection_test": {
                "315": [2],
                "800": [8],
                "1000": [18],
                "1250": [30],
                "1600": [48],
                "2000": [68],
            },
        },
        "per_band_reporting": (
            "report the membership count and method mean for every nonempty nominal-band cell; "
            "a row in two bands contributes to both disclosed band means"
        ),
        "endpoint_selection": (
            "both endpoints and all nonempty per-band summaries are reported without post-result selection"
        ),
    }
    if protocol.get("residual_reporting_contract") != expected_residual_reporting:
        raise ValueError("strict residual reporting contract changed")

    if protocol.get("relationship_to_prior_exposure") != {
        "evaluation_kind": (
            "retrospective_leakage_controlled_rerun_with_strict_train_test_separation"
        ),
        "not_claimed": (
            "untouched, blind, independent, or fresh-case confirmatory test stream"
        ),
        "historically_observed_elements": [
            "the stride-5 residual-row family and related depth/learning-rate diagnostics",
            "the six nominal frequency bands and the known-position injection grid",
            "the nine positions, two propagation conditions, three relative levels, and two PSD-repair choices",
            "the 80-step, learning-rate-0.05 low-rank refinement budget",
            "the 1.5-diagonal-grid-pitch success threshold and the five absolute or innovation readouts",
        ],
        "fresh_elements": [
            "new measured-adaptation stochastic repeats for seeds 91, 92, and 93 under the frozen union-22 split",
            "new outputs produced only after this strict protocol is independently frozen",
        ],
        "claim_boundary": (
            "the rerun tests whether the current implementation prevents measured-row and feature-statistic "
            "transduction; it does not restore independent test-set selection validity"
        ),
    }:
        raise ValueError("strict prior-exposure boundary changed")
    if protocol.get("selection_provenance") != {
        "residual_rows": "historical stride-5 dataset indices 4,9,...,79, fixed before this rerun",
        "injection_rows": (
            "inherit the six previously frozen resolved rows without reselection: 315->320, "
            "800->800, 1000->1000, 1250->1240, 1600->1600, and 2000->2000 Hz"
        ),
        "solver_hyperparameters": (
            "inherited from the prior development chain and frozen without retuning on this rerun"
        ),
        "post_result_case_selection": False,
    }:
        raise ValueError("strict selection provenance changed")
    if protocol.get("repair_interpretation_contract") != {
        "measured_adaptation_training_repair": "current_eigenvalue_clipping",
        "measured_adaptation_training_rows": "the same 59 training rows only",
        "checkpoint_application": (
            "the identical seed-specific adapted-model and schedule checkpoints are applied unchanged "
            "to both repair arms"
        ),
        "fixed_diagonal_learned_arm_interpretation": (
            "zero-shot preprocessing-shift sensitivity of a clipping-trained pipeline"
        ),
        "not_claimed": (
            "a comparison of two separately adapted repair-specific learned pipelines or a causal "
            "effect attributable only to the repair operator"
        ),
    }:
        raise ValueError("strict repair interpretation changed")

    if protocol.get("primary_contrast_contract") != {
        "method_order": ["LowRank-CF", "Real-adapted ML+Unrolled"],
        "signed_estimand": "Real-adapted ML+Unrolled minus LowRank-CF",
        "metric": "offdiag_csm_error_mean",
        "lower_is_better": True,
        "primary_subset": "residual_test",
        "primary_role": "16-row row-weighted 720--2220 Hz endpoint",
        "secondary_subset": "injection_test",
        "secondary_role": "six-row band-balanced descriptive endpoint",
        "reporting": (
            "report all three seed-specific absolute differences, relative-percent differences, "
            "and directions for both endpoints"
        ),
        "inferential_statistics": (
            "none; do not report a confidence interval or p-value for three stochastic repeats"
        ),
    }:
        raise ValueError("strict primary contrast contract changed")
    if protocol.get("injection_band_reporting_contract") != {
        "pooled_cell": (
            "each repair-by-condition-by-method-by-level cell contains the fixed 6-band by "
            "9-position factorial panel (n=54)"
        ),
        "band_cell": (
            "each repair-by-condition-by-method-by-level-by-band cell contains the same nine "
            "predeclared positions (n=9)"
        ),
        "public_release": (
            "release all six band-stratified mean, median, p90, and success-rate summaries "
            "alongside the pooled summaries"
        ),
        "seed_semantics": (
            "fixed methods are one unique evaluation repeated for identity checks; learned methods "
            "have three measured-training seeds"
        ),
        "sampling_boundary": (
            "n=54 and n=9 are finite factorial panel sizes, not IID sample sizes"
        ),
        "inferential_statistics": (
            "none; do not report confidence intervals or p-values over positions or bands"
        ),
        "post_result_band_selection": False,
    }:
        raise ValueError("strict injection band reporting contract changed")

    parity = protocol.get("current_clipping_input_parity_contract")
    expected_parity = {
        "completed_compact": "evidence/labview_psd_projection_method_control_compact.json",
        "completed_compact_sha256": (
            "ef53384ee3443eac3be148d7eab1f0e9086c4ebff9ca42aa8d86c35345acde87"
        ),
        "psd_protocol_sha256": (
            "3b5dfbc219bc7b76b252c09d590567e531b732382ceddf79911d8eed2d99bb83"
        ),
        "paper_artifact_sha256": EXPECTED_PRIVATE_PROXY_SHA256,
        "current_arm_paper_artifact_parity": True,
        "verified_unique_band_union_rows": 81,
    }
    if parity != expected_parity:
        raise ValueError("strict current-clipping input parity contract changed")

    presentation = protocol.get("presentation", {})
    if presentation != {
        "seed": 91,
        "repair_method": "current_eigenvalue_clipping",
        "map_rows": "the six predeclared injection-test rows only",
        "column_aggregation": "one_predeclared_held_out_frequency_row_no_band_sum",
        "hard_rotor_mask_methods": ["LowRank-CF", "Real-adapted ML+Unrolled"],
        "unmasked_methods": ["BF-DR", "Synthetic-only ML", "Real-adapted ML"],
        "rotor_radius_m": 44.0,
        "hub_height_m": 75.0,
        "default_display_bands_hz": [315.0, 1000.0, 2000.0],
        "renderer_reads_private_input": False,
        "renderer_reads_checkpoint": False,
        "current_paper_figures_replaced_only_after_formal_completion": True,
    }:
        raise ValueError("strict presentation contract changed")

    if validate_files:
        bound_rows = [protocol["private_proxy_input"], protocol["synthetic_checkpoint"]]
        bound_rows.extend(protocol["upstream_protocols"])
        bound_rows.extend(protocol["implementation_files"])
        if any(Path(str(row["path"])).is_absolute() for row in bound_rows):
            raise ValueError("protocol may not publish an absolute local path")
        validate_bound_file(protocol["private_proxy_input"])
        validate_bound_file(protocol["synthetic_checkpoint"])
        for row in protocol["upstream_protocols"]:
            validate_bound_file(row)
        for row in protocol["implementation_files"]:
            validate_bound_file(row)
        absolute_rows = [
            row
            for row in protocol["upstream_protocols"]
            if row.get("role") == "absolute_difference_readout"
        ]
        if len(absolute_rows) != 1:
            raise ValueError("protocol must bind exactly one absolute-readout protocol")
        absolute_protocol = load_json(resolve_package_path(absolute_rows[0]["path"]))
        if protocol.get("readouts") != absolute_protocol.get("readouts"):
            raise ValueError("strict readouts differ from the bound absolute-readout contract")
        parity_rows = [
            row
            for row in protocol["upstream_protocols"]
            if row.get("role") == "psd_repair_completed_compact"
        ]
        if len(parity_rows) != 1:
            raise ValueError("protocol must bind exactly one completed PSD-repair compact")
        parity_path = resolve_package_path(parity_rows[0]["path"])
        parity_compact = load_json(parity_path)
        identity = parity_compact.get("input_identity", {})
        primary = parity_compact.get("endpoints", {}).get(
            "primary_legacy_band_union", {}
        )
        if (
            parity_compact.get("protocol_sha256") != parity["psd_protocol_sha256"]
            or identity.get("paper_artifact_sha256")
            != parity["paper_artifact_sha256"]
            or identity.get("current_arm_paper_artifact_parity") is not True
            or int(primary.get("summary", {}).get("n_frequency_rows", -1)) != 81
        ):
            raise ValueError("completed PSD-repair compact does not prove current-arm parity")


def load_protocol(path: Path, *, validate_files: bool = True) -> dict[str, Any]:
    protocol = load_json(path)
    validate_protocol(protocol, validate_files=validate_files)
    return protocol


def row_manifest(row_meta: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for dataset_index, row in enumerate(row_meta):
        centers = row.get("centers_hz")
        if centers:
            memberships = sorted({float(value) for value in centers})
        else:
            memberships = [float(row["center_hz"])]
        rows.append(
            {
                "dataset_index": int(dataset_index),
                "raw_frequency_index": int(row["freq_idx"]),
                "frequency_hz": float(row["frequency_hz"]),
                "primary_center_hz": float(row["center_hz"]),
                "centers_hz": memberships,
            }
        )
    return rows


def validate_dataset_and_split(
    row_meta: list[dict[str, Any]], protocol: dict[str, Any]
) -> dict[str, Any]:
    manifest = row_manifest(row_meta)
    split = protocol["split"]
    if len(manifest) != int(split["unique_row_count"]):
        raise ValueError("measured dataset no longer has 81 unique rows")
    if sum(len(row["centers_hz"]) for row in manifest) != int(split["membership_count"]):
        raise ValueError("measured dataset no longer has 85 band memberships")
    expected_counts = {float(key): int(value) for key, value in split["band_membership_counts"].items()}
    actual_counts = {
        center: sum(center in row["centers_hz"] for row in manifest)
        for center in expected_counts
    }
    if actual_counts != expected_counts:
        raise ValueError(f"band membership counts changed: {actual_counts}")
    for band, dataset_index, raw_index, frequency in EXPECTED_INJECTION_ROWS:
        row = manifest[dataset_index]
        if (
            int(row["raw_frequency_index"]) != raw_index
            or not math.isclose(float(row["frequency_hz"]), frequency, abs_tol=1e-12)
            or band not in row["centers_hz"]
        ):
            raise ValueError(f"frozen injection row changed for {band:g} Hz")

    manifest_sha256 = canonical_json_sha256(manifest)
    if manifest_sha256 != str(split["row_manifest_sha256"]):
        raise ValueError("measured row manifest differs from the frozen protocol")

    union = set(EXPECTED_UNION_INDICES)
    train = [index for index in range(len(manifest)) if index not in union]
    residual = list(EXPECTED_RESIDUAL_INDICES)
    injection = [row[1] for row in EXPECTED_INJECTION_ROWS]
    if len(train) != 59 or len(residual) != 16 or len(injection) != 6 or len(union) != 22:
        raise AssertionError("internal union-22 split count failure")
    if set(train) & union or set(residual) & set(injection):
        raise AssertionError("strict held-out split is not disjoint")
    if tuple(train) != EXPECTED_TRAIN_INDICES:
        raise AssertionError("training complement differs from the frozen 59 rows")
    return {
        "row_manifest": manifest,
        "row_manifest_sha256": manifest_sha256,
        "split_index_manifest_sha256": EXPECTED_SPLIT_INDEX_MANIFEST_SHA256,
        "train_indices": train,
        "residual_test_indices": residual,
        "injection_test_indices": injection,
        "test_union_indices": sorted(union),
    }


def training_root(protocol: dict[str, Any], seed: int) -> Path:
    return resolve_package_path(protocol["output_root"]) / "training" / f"seed_{int(seed)}"


def training_result_path(protocol: dict[str, Any], seed: int) -> Path:
    return training_root(protocol, seed) / "result.json"


def adapted_checkpoint_path(protocol: dict[str, Any], seed: int) -> Path:
    return training_root(protocol, seed) / "real_adapted.pt"


def schedule_checkpoint_path(protocol: dict[str, Any], seed: int) -> Path:
    return training_root(protocol, seed) / "unrolled_refine_schedule.pt"


def injection_result_path(protocol: dict[str, Any], seed: int, repair: str) -> Path:
    return (
        resolve_package_path(protocol["output_root"])
        / "injection"
        / f"seed_{int(seed)}"
        / repair
        / "result.json"
    )


def aggregate_path(protocol: dict[str, Any]) -> Path:
    return resolve_package_path(protocol["output_root"]) / "aggregate.json"


def public_compact_path(protocol: dict[str, Any]) -> Path:
    return resolve_package_path(protocol["public_release"]["compact_json"])


def public_table_path(protocol: dict[str, Any]) -> Path:
    return resolve_package_path(protocol["public_release"]["table_tex"])


def public_map_data_path(protocol: dict[str, Any]) -> Path:
    return resolve_package_path(protocol["public_release"]["map_data_npz"])
