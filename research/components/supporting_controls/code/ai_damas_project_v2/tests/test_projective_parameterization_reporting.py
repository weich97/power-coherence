from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

from aero_loc_ml.projective_covariance_control import projective_equivalence_metadata


ROOT = Path(__file__).resolve().parents[1]
PACKAGE_ROOT = ROOT.parents[1]
PROTOCOL_SOURCE = PACKAGE_ROOT / "evidence" / "projective_parameterization_control_protocol.json"
LOCK_SCRIPT = ROOT / "scripts" / "lock_projective_parameterization_tuning.py"
AGGREGATE_SCRIPT = ROOT / "scripts" / "aggregate_projective_parameterization_control.py"
RUNTIME_VERSIONS = {"python": "3.test", "numpy": "2.test", "torch": "2.test"}


def load_script(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def small_protocol(tmp_path: Path) -> tuple[Path, dict]:
    protocol = json.loads(PROTOCOL_SOURCE.read_text(encoding="utf-8"))
    protocol["status"] = "frozen_before_results"
    protocol["source_families"] = ["point", "line"]
    protocol["seeds"] = [17, 23, 41, 59, 83, 101, 131, 167]
    protocol["tuning"]["seeds"] = [7, 11, 13]
    assert set(protocol["seeds"]).isdisjoint(protocol["tuning"]["seeds"])
    protocol["comparison_contract"]["steps"] = 2
    protocol["comparison_contract"]["curvature_directions"] = 3
    protocol["comparison_contract"]["curvature_radius"] = 0.01
    protocol["comparison_contract"]["curvature_seed_offset"] = 7000
    protocol["tuning"]["streams"][0]["eval_per_case"] = 1
    for stream in protocol["confirmatory_streams"]:
        stream["eval_per_case"] = 1

    # Keep a real implementation manifest entry. The reporting scripts reject
    # empty manifests and verify this digest against the package filesystem.
    implementation = ROOT / "src" / "aero_loc_ml" / "power_coherence.py"
    protocol["implementation_files"] = [
        {
            "path": "code/ai_damas_project_v2/src/aero_loc_ml/power_coherence.py",
            "sha256": file_sha256(implementation),
        }
    ]
    path = tmp_path / "protocol.json"
    write_json(path, protocol)
    return path, protocol


def trajectory(steps: int, terminal_objective: float) -> list[dict]:
    return [
        {
            "step": float(step),
            "objective": float(terminal_objective + 0.01 * (steps - step)),
            "csm": float(terminal_objective + 0.005),
            "anchor": 0.01,
            "power_gradient_norm": float(0.2 / (step + 1)),
            "factor_gradient_norm": float(0.3 / (step + 1)),
        }
        for step in range(steps + 1)
    ]


def curvature(case: str, protocol: dict, seed: int) -> dict:
    center = float(protocol["comparison_contract"]["curvature_radius"])
    radii = [0.5 * center, center, 2.0 * center]
    radius_summaries = [
        {
            "radius": radius,
            "signed_min": -0.1,
            "signed_max": 0.4,
            "negative_fraction": 0.25,
            "absolute_p10": 0.1,
            "absolute_median": 0.2,
            "absolute_p90": 0.4,
            "absolute_p90_over_p10": 4.0,
        }
        for radius in radii
    ]
    central = radius_summaries[1]
    return {
        "label": (
            "radius-dependent directional curvature of the squared CSM residual plus KL "
            "anchor; not a Hessian condition number"
        ),
        "case": case,
        "directions": int(protocol["comparison_contract"]["curvature_directions"]),
        "radius": center,
        "radii": radii,
        "seed": int(seed),
        "signed_min": central["signed_min"],
        "signed_max": central["signed_max"],
        "negative_fraction": central["negative_fraction"],
        "absolute_p10": central["absolute_p10"],
        "absolute_median": central["absolute_median"],
        "absolute_p90": central["absolute_p90"],
        "absolute_p90_over_p10": central["absolute_p90_over_p10"],
        "median_relative_range_across_radii": 0.05,
        "radius_summaries": radius_summaries,
    }


def make_result(
    protocol: dict,
    protocol_sha: str,
    *,
    seed: int,
    phase: str,
    selected: dict[str, float] | None = None,
    tuning_lock_sha256: str | None = None,
    tuning_targets: dict[str, float] | None = None,
    confirm_relative_gain: float = 0.10,
) -> dict:
    origins = protocol["comparison_contract"]["origins"]
    representations = protocol["comparison_contract"]["representations"]
    families = protocol["source_families"]
    steps = int(protocol["comparison_contract"]["steps"])
    if phase == "tune":
        assert tuning_lock_sha256 is None
        step_sizes = {
            representation: list(protocol["tuning"]["step_size_candidates"])
            for representation in representations
        }
        streams = protocol["tuning"]["streams"]
        targets = tuning_targets or {"legacy": 0.02, "power_coherence": 0.05}
    else:
        assert selected is not None and tuning_lock_sha256 is not None
        step_sizes = {representation: [selected[representation]] for representation in representations}
        streams = protocol["confirmatory_streams"]
        targets = {}

    result_streams = {}
    for stream_index, stream in enumerate(streams):
        arms = {}
        curvature_rows = {}
        for origin_index, origin in enumerate(origins):
            arms[origin] = {}
            curvature_rows[origin] = {}
            for representation_index, representation in enumerate(representations):
                arm_candidates = {}
                for candidate in step_sizes[representation]:
                    if phase == "tune":
                        terminal = 0.1 + abs(float(candidate) - float(targets[representation]))
                    else:
                        legacy_terminal = (
                            0.30 + 0.002 * origin_index + 0.001 * stream_index + 1e-5 * seed
                        )
                        terminal = (
                            legacy_terminal
                            if representation == "legacy"
                            else legacy_terminal * (1.0 - float(confirm_relative_gain))
                        )
                    arm_candidates[f"{float(candidate):g}"] = [
                        {
                            "case": case,
                            "shape_l1": float(0.60 - 0.10 * representation_index + 1e-4 * seed),
                            "fp_m20": float(0.40 - 0.08 * representation_index + 1e-4 * seed),
                            "csm_error": float(0.08 - 0.01 * representation_index + 1e-5 * seed),
                            "runtime_seconds": float(1.0 + 0.1 * representation_index),
                            "trajectory": trajectory(steps, terminal),
                        }
                        for case in families
                    ]
                arms[origin][representation] = arm_candidates
                curvature_rows[origin][representation] = [
                    curvature(case, protocol, seed + case_index)
                    for case_index, case in enumerate(families)
                ]
        result_streams[str(stream["name"])] = {
            "geometry": str(stream["geometry"]),
            "eval_seed_shift": int(stream["eval_seed_shift"]),
            "eval_per_case": int(stream["eval_per_case"]),
            "maximum_initial_covariance_error": 1e-7,
            "maximum_initial_anchor_error": 1e-7,
            "maximum_initial_csm_error": 1e-7,
            "maximum_initial_objective_error": 1e-7,
            "arms": arms,
            "empirical_directional_curvature": curvature_rows,
        }
    return {
        "schema_version": 1,
        "experiment": "same_s0_projective_parameterization_control",
        "paper_evidence_eligible": False,
        "phase": phase,
        "seed": int(seed),
        "protocol_sha256": protocol_sha,
        "tuning_lock_sha256": tuning_lock_sha256,
        "source_family_oracle_used": False,
        "runtime_versions": dict(RUNTIME_VERSIONS),
        "projective_equivalence": projective_equivalence_metadata(),
        "shared_parameter_count": 100,
        "training": {
            origin: {
                "initial_state_sha256": "same",
                "parameter_count": 100,
                "runtime_seconds": 1.0,
            }
            for origin in origins
        },
        "step_sizes": step_sizes,
        "streams": result_streams,
    }


def selector_args(
    protocol_path: Path,
    tune_root: Path,
    confirm_root: Path,
    lock_path: Path,
) -> list[str]:
    return [
        "--protocol",
        str(protocol_path),
        "--tuning-results-root",
        str(tune_root),
        "--confirmatory-results-root",
        str(confirm_root),
        "--out",
        str(lock_path),
    ]


def write_tuning_results(
    selector,
    protocol_path: Path,
    protocol: dict,
    tune_root: Path,
    *,
    tuning_targets: dict[str, float] | None = None,
) -> None:
    protocol_sha = selector.sha256_file(protocol_path)
    for seed in protocol["tuning"]["seeds"]:
        write_json(
            tune_root / f"seed_{seed}" / "result.json",
            make_result(
                protocol,
                protocol_sha,
                seed=int(seed),
                phase="tune",
                tuning_targets=tuning_targets,
            ),
        )


def build_lock(tmp_path: Path) -> tuple[Path, dict, Path, Path, dict]:
    selector = load_script(LOCK_SCRIPT, "lock_projective_parameterization_tuning_test")
    protocol_path, protocol = small_protocol(tmp_path)
    tune_root = tmp_path / "tune"
    confirm_root = tmp_path / "confirm"
    write_tuning_results(selector, protocol_path, protocol, tune_root)
    lock_path = tmp_path / "tuning_lock.json"
    lock = selector.main(selector_args(protocol_path, tune_root, confirm_root, lock_path))
    return protocol_path, protocol, tune_root, lock_path, lock


def write_confirmatory_results(
    protocol_path: Path,
    protocol: dict,
    lock_path: Path,
    lock: dict,
    confirm_root: Path,
    *,
    confirm_relative_gain: float = 0.10,
    wrong_lock_seed: int | None = None,
) -> None:
    protocol_sha = file_sha256(protocol_path)
    lock_sha = file_sha256(lock_path)
    for seed in protocol["seeds"]:
        bound_lock_sha = "0" * 64 if int(seed) == wrong_lock_seed else lock_sha
        write_json(
            confirm_root / f"seed_{seed}" / "result.json",
            make_result(
                protocol,
                protocol_sha,
                seed=int(seed),
                phase="confirm",
                selected=lock["selected_step_size"],
                tuning_lock_sha256=bound_lock_sha,
                confirm_relative_gain=confirm_relative_gain,
            ),
        )


def aggregate_args(
    protocol_path: Path,
    lock_path: Path,
    tune_root: Path,
    confirm_root: Path,
    output: Path,
) -> list[str]:
    return [
        "--protocol",
        str(protocol_path),
        "--tuning-lock",
        str(lock_path),
        "--tuning-results-root",
        str(tune_root),
        "--results-root",
        str(confirm_root),
        "--out",
        str(output),
    ]


def test_tuning_selector_requires_complete_grid_and_writes_deterministic_lock(
    tmp_path: Path,
) -> None:
    _, _, _, lock_path, lock = build_lock(tmp_path)
    assert lock_path.is_file()
    assert lock["status"] == "locked_before_confirmatory_results"
    assert lock["selected_step_size"] == {"legacy": 0.02, "power_coherence": 0.05}
    assert lock["confirmatory_results_absent_when_locked"] is True
    assert lock["runtime_versions"] == RUNTIME_VERSIONS
    assert lock["projective_equivalence"] == projective_equivalence_metadata()


def test_tuning_selector_rejects_a_missing_candidate(tmp_path: Path) -> None:
    selector = load_script(LOCK_SCRIPT, "lock_projective_parameterization_tuning_missing_test")
    protocol_path, protocol = small_protocol(tmp_path)
    tune_root = tmp_path / "tune"
    write_tuning_results(selector, protocol_path, protocol, tune_root)
    seed = int(protocol["tuning"]["seeds"][0])
    path = tune_root / f"seed_{seed}" / "result.json"
    result = json.loads(path.read_text(encoding="utf-8"))
    del result["streams"]["step_size_development"]["arms"]["legacy_trained"]["legacy"]["0.2"]
    write_json(path, result)
    with pytest.raises(ValueError, match="candidate set mismatch"):
        selector.main(
            selector_args(protocol_path, tune_root, tmp_path / "confirm", tmp_path / "lock.json")
        )


def test_tuning_selector_rejects_boundary_winner(tmp_path: Path) -> None:
    selector = load_script(LOCK_SCRIPT, "lock_projective_parameterization_boundary_test")
    protocol_path, protocol = small_protocol(tmp_path)
    tune_root = tmp_path / "tune"
    minimum = float(protocol["tuning"]["step_size_candidates"][0])
    write_tuning_results(
        selector,
        protocol_path,
        protocol,
        tune_root,
        tuning_targets={"legacy": minimum, "power_coherence": 0.05},
    )
    with pytest.raises(ValueError, match="frozen grid boundary"):
        selector.main(
            selector_args(protocol_path, tune_root, tmp_path / "confirm", tmp_path / "lock.json")
        )


def test_tuning_selector_rejects_wrong_eval_per_case(tmp_path: Path) -> None:
    selector = load_script(LOCK_SCRIPT, "lock_projective_parameterization_sample_count_test")
    protocol_path, protocol = small_protocol(tmp_path)
    tune_root = tmp_path / "tune"
    write_tuning_results(selector, protocol_path, protocol, tune_root)
    seed = int(protocol["tuning"]["seeds"][0])
    path = tune_root / f"seed_{seed}" / "result.json"
    result = json.loads(path.read_text(encoding="utf-8"))
    result["streams"]["step_size_development"]["eval_per_case"] += 1
    write_json(path, result)
    with pytest.raises(ValueError, match="sample-count mismatch"):
        selector.main(
            selector_args(protocol_path, tune_root, tmp_path / "confirm", tmp_path / "lock.json")
        )


def test_tuning_selector_rejects_nonfinite_candidate_grid(tmp_path: Path) -> None:
    selector = load_script(LOCK_SCRIPT, "lock_projective_parameterization_nonfinite_grid_test")
    protocol_path, protocol = small_protocol(tmp_path)
    protocol["tuning"]["step_size_candidates"][0] = "nan"
    write_json(protocol_path, protocol)
    with pytest.raises(ValueError, match="step-size grid"):
        selector.main(
            selector_args(
                protocol_path,
                tmp_path / "tune",
                tmp_path / "confirm",
                tmp_path / "lock.json",
            )
        )


def test_strict_aggregate_global_primary_uses_five_percent_decision(tmp_path: Path) -> None:
    aggregator = load_script(AGGREGATE_SCRIPT, "aggregate_projective_parameterization_control_test")
    protocol_path, protocol, tune_root, lock_path, lock = build_lock(tmp_path)
    confirm_root = tmp_path / "confirm"
    write_confirmatory_results(protocol_path, protocol, lock_path, lock, confirm_root)
    output = tmp_path / "aggregate.json"
    aggregate = aggregator.main(
        aggregate_args(protocol_path, lock_path, tune_root, confirm_root, output)
    )
    assert aggregate["paper_evidence_eligible"] is True
    assert aggregate["strict_validation_passed"] is True
    assert aggregate["projective_equivalence"] == projective_equivalence_metadata()
    assert aggregate["tuning_lock_sha256"] == file_sha256(lock_path)
    primary = aggregate["primary"]
    assert primary["endpoint"] == "terminal_common_objective"
    assert primary["mean_relative_difference"] == pytest.approx(0.10)
    assert primary["per_seed_relative_difference"] == pytest.approx([0.10] * 8)
    assert primary["practical_equivalence_margin"] == pytest.approx(0.05)
    assert primary["decision"] == "power_coherence_advantage_exceeds_margin"
    summary = aggregate["streams"]["fresh_same_s0_circular"]["origins"]["legacy_trained"]
    assert summary["paired_statistics"]["terminal_shape_l1"]["seed_count"] == 8
    assert summary["paired_statistics"]["terminal_shape_l1"]["power_coherence_wins"] == 8
    curvature_summary = summary["empirical_directional_curvature"]["legacy"]
    assert len(curvature_summary["radii"]) == 3
    assert "not a Hessian condition number" in curvature_summary["label"]


@pytest.mark.parametrize(
    ("separated", "expected"),
    [
        ([0.94] * 8, "power_coherence_advantage_exceeds_margin"),
        ([0.96] * 8, "practical_equivalence"),
        ([1.06] * 8, "legacy_advantage_exceeds_margin"),
    ],
)
def test_primary_five_percent_rule(separated: list[float], expected: str) -> None:
    aggregator = load_script(
        AGGREGATE_SCRIPT, f"aggregate_projective_parameterization_primary_{expected}_test"
    )
    summary = aggregator.primary_relative_summary(
        [1.0] * 8, separated, equivalence_margin=0.05
    )
    assert summary["decision"] == expected


def test_strict_aggregate_rejects_nonfinite_metric(tmp_path: Path) -> None:
    aggregator = load_script(AGGREGATE_SCRIPT, "aggregate_projective_nonfinite_metric_test")
    protocol_path, protocol, tune_root, lock_path, lock = build_lock(tmp_path)
    confirm_root = tmp_path / "confirm"
    write_confirmatory_results(protocol_path, protocol, lock_path, lock, confirm_root)
    seed = int(protocol["seeds"][0])
    path = confirm_root / f"seed_{seed}" / "result.json"
    result = json.loads(path.read_text(encoding="utf-8"))
    result["streams"]["fresh_same_s0_circular"]["arms"]["legacy_trained"]["legacy"][
        "0.02"
    ][0]["shape_l1"] = "nan"
    write_json(path, result)
    with pytest.raises(ValueError, match="non-finite value"):
        aggregator.main(
            aggregate_args(
                protocol_path,
                lock_path,
                tune_root,
                confirm_root,
                tmp_path / "aggregate.json",
            )
        )


@pytest.mark.parametrize(
    ("tamper", "message"),
    [
        ("selected", "not the frozen argmin"),
        ("summary", "count summary mismatch"),
        ("input_hash", "tuning input hash differs from lock"),
    ],
)
def test_strict_aggregate_rejects_tampered_lock(
    tmp_path: Path, tamper: str, message: str
) -> None:
    aggregator = load_script(
        AGGREGATE_SCRIPT, f"aggregate_projective_tampered_{tamper}_test"
    )
    protocol_path, protocol, tune_root, original_lock_path, original_lock = build_lock(tmp_path)
    lock = copy.deepcopy(original_lock)
    if tamper == "selected":
        lock["selected_step_size"]["legacy"] = 0.01
    elif tamper == "summary":
        lock["selection_summary"]["legacy"]["observation_count_per_candidate"] += 1
    else:
        lock["input_results"][0]["sha256"] = "0" * 64
    lock_path = tmp_path / f"tampered_{tamper}_lock.json"
    write_json(lock_path, lock)
    confirm_root = tmp_path / "confirm"
    write_confirmatory_results(protocol_path, protocol, lock_path, lock, confirm_root)
    with pytest.raises(ValueError, match=message):
        aggregator.main(
            aggregate_args(
                protocol_path,
                lock_path,
                tune_root,
                confirm_root,
                tmp_path / "aggregate.json",
            )
        )


def test_strict_aggregate_rejects_confirmatory_lock_hash_mismatch(tmp_path: Path) -> None:
    aggregator = load_script(AGGREGATE_SCRIPT, "aggregate_projective_bad_confirm_lock_test")
    protocol_path, protocol, tune_root, lock_path, lock = build_lock(tmp_path)
    confirm_root = tmp_path / "confirm"
    bad_seed = int(protocol["seeds"][0])
    write_confirmatory_results(
        protocol_path,
        protocol,
        lock_path,
        lock,
        confirm_root,
        wrong_lock_seed=bad_seed,
    )
    with pytest.raises(ValueError, match="tuning-lock hash mismatch"):
        aggregator.main(
            aggregate_args(
                protocol_path,
                lock_path,
                tune_root,
                confirm_root,
                tmp_path / "aggregate.json",
            )
        )


def test_strict_aggregate_rejects_wrong_confirmatory_eval_per_case(tmp_path: Path) -> None:
    aggregator = load_script(AGGREGATE_SCRIPT, "aggregate_projective_bad_sample_count_test")
    protocol_path, protocol, tune_root, lock_path, lock = build_lock(tmp_path)
    confirm_root = tmp_path / "confirm"
    write_confirmatory_results(protocol_path, protocol, lock_path, lock, confirm_root)
    seed = int(protocol["seeds"][0])
    path = confirm_root / f"seed_{seed}" / "result.json"
    result = json.loads(path.read_text(encoding="utf-8"))
    result["streams"]["fresh_same_s0_spiral"]["eval_per_case"] += 1
    write_json(path, result)
    with pytest.raises(ValueError, match="sample-count mismatch"):
        aggregator.main(
            aggregate_args(
                protocol_path,
                lock_path,
                tune_root,
                confirm_root,
                tmp_path / "aggregate.json",
            )
        )


def test_strict_aggregate_rejects_same_s0_failure(tmp_path: Path) -> None:
    aggregator = load_script(AGGREGATE_SCRIPT, "aggregate_projective_bad_s0_test")
    protocol_path, protocol, tune_root, lock_path, lock = build_lock(tmp_path)
    confirm_root = tmp_path / "confirm"
    write_confirmatory_results(protocol_path, protocol, lock_path, lock, confirm_root)
    seed = int(protocol["seeds"][0])
    path = confirm_root / f"seed_{seed}" / "result.json"
    result = json.loads(path.read_text(encoding="utf-8"))
    result["streams"]["fresh_same_s0_circular"]["maximum_initial_covariance_error"] = 1e-2
    write_json(path, result)
    with pytest.raises(ValueError, match="same-S0"):
        aggregator.main(
            aggregate_args(
                protocol_path,
                lock_path,
                tune_root,
                confirm_root,
                tmp_path / "aggregate.json",
            )
        )
