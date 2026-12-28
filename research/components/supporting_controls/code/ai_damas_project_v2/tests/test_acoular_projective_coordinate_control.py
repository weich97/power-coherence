from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import math
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
PACKAGE_ROOT = ROOT.parents[1]


def load_script(name: str):
    path = ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_protocol_and_imported_tuning_are_bound():
    runner = load_script("run_acoular_projective_coordinate_control")
    protocol_path = (
        PACKAGE_ROOT / "evidence" / "acoular_projective_coordinate_control_protocol.json"
    )
    protocol, _ = runner.load_json_snapshot(protocol_path)
    runner.validate_protocol(protocol)
    selected, lock_sha = runner.validate_imported_tuning(protocol)
    assert selected == {"legacy": 0.002, "power_coherence": 0.05}
    assert lock_sha == protocol["imported_tuning"]["lock_sha256"]
    assert protocol["source_family_oracle_used"] is False
    assert protocol["acoular_stream"]["version"] == "26.04"


def _fake_result(protocol: dict, protocol_sha: str, seed: int, offset: float) -> dict:
    rows = []
    for origin_index, origin in enumerate(("legacy_trained", "power_coherence_trained")):
        for case_index, case in enumerate(("points3", "coherent_pair")):
            base = 0.20 + 0.01 * origin_index + 0.015 * case_index + offset
            for representation in ("legacy", "power_coherence"):
                factor = 1.0 if representation == "legacy" else 0.8
                rows.append(
                    {
                        "origin": origin,
                        "case": case,
                        "representation": representation,
                        "sample_count": int(protocol["acoular_stream"]["eval_per_case"]),
                        "step_size": float(
                            protocol["imported_tuning"]["selected_step_size"][representation]
                        ),
                        "initial_objective": base,
                        "terminal_objective": factor * base,
                        "terminal_csm_error": factor * (base + 0.01),
                        "terminal_shape_l1": factor * (base + 0.4),
                        "terminal_fp_m20": factor * (base + 0.2),
                        "runtime_seconds": 1.0,
                        "objective_by_step": [base]
                        * (int(protocol["comparison_contract"]["steps"]) + 1),
                    }
                )
    return {
        "schema_version": 1,
        "experiment": "acoular_same_s0_projective_coordinate_control",
        "completed": True,
        "seed": seed,
        "protocol_sha256": protocol_sha,
        "tuning_lock_sha256": protocol["imported_tuning"]["lock_sha256"],
        "source_family_oracle_used": False,
        "conditioning_contract": "observable_only_v1",
        "acoular_version": protocol["acoular_stream"]["version"],
        "shared_parameter_count": 10,
        "training": {},
        "step_sizes": protocol["imported_tuning"]["selected_step_size"],
        "stream": protocol["acoular_stream"],
        "maximum_same_s0_error": {
            name: 1e-7
            for name in protocol["comparison_contract"]["same_s0_tolerances"]
        },
        "rows": rows,
        "_file_sha256": hashlib.sha256(str(seed).encode()).hexdigest(),
    }


def test_strict_aggregation_and_table_are_complete():
    aggregator = load_script("aggregate_acoular_projective_coordinate_control")
    protocol_path = (
        PACKAGE_ROOT / "evidence" / "acoular_projective_coordinate_control_protocol.json"
    )
    protocol = aggregator.load_json(protocol_path)
    protocol_sha = aggregator.sha256_file(protocol_path)
    results = [
        _fake_result(protocol, protocol_sha, int(seed), 0.001 * index)
        for index, seed in enumerate(protocol["seeds"])
    ]
    for seed, result in zip(protocol["seeds"], results):
        aggregator.validate_result(result, protocol, protocol_sha, int(seed))
    compact = aggregator.aggregate(protocol, results, protocol_sha=protocol_sha)
    assert compact["paper_evidence_eligible"] is True
    assert compact["pooled"]["paired"]["terminal_objective"][
        "power_coherence_seed_wins"
    ] == 8
    assert math.isclose(
        compact["pooled"]["paired"]["terminal_objective"][
            "mean_relative_reduction"
        ],
        0.2,
    )
    assert set(compact["by_case"]) == {"points3", "coherent_pair"}
    table = aggregator.render_table(compact)
    assert "Common objective" in table
    assert "points3" in table
    assert "coherent pair" in table
    assert table.count("\\begin{tabular}") == 1


def test_full_pipeline_smoke_on_disjoint_development_stream(tmp_path: Path):
    pytest.importorskip("acoular")
    runner = load_script("run_acoular_projective_coordinate_control")
    source = PACKAGE_ROOT / "evidence" / "acoular_projective_coordinate_control_protocol.json"
    protocol = copy.deepcopy(json.loads(source.read_text(encoding="utf-8")))
    protocol["seeds"] = [17, 23, 41, 59, 83, 101, 131, 167]
    protocol["training_seed_shift"] = 2_310_000
    protocol["training_config"].update(
        {
            "steps": 2,
            "batch_size": 2,
            "grid_nx": 9,
            "grid_ny": 7,
            "n_mics": 8,
            "channels": 8,
            "head_channels": 4,
            "rank": 2,
        }
    )
    protocol["comparison_contract"]["rank"] = 2
    protocol["comparison_contract"]["steps"] = 2
    protocol["acoular_stream"]["eval_seed_shift"] = 2_311_000
    protocol["acoular_stream"]["eval_per_case"] = 1
    protocol_path = tmp_path / "smoke_protocol.json"
    protocol_path.write_text(json.dumps(protocol), encoding="utf-8")
    output = tmp_path / "smoke_result.json"
    result = runner.main(
        [
            "--protocol",
            str(protocol_path),
            "--seed",
            "17",
            "--out",
            str(output),
        ]
    )
    assert output.is_file()
    assert result["completed"] is True
    assert result["source_family_oracle_used"] is False
    assert len(result["rows"]) == 8
    assert all(
        math.isfinite(float(row[metric]))
        for row in result["rows"]
        for metric in (
            "terminal_objective",
            "terminal_csm_error",
            "terminal_shape_l1",
            "terminal_fp_m20",
        )
    )


def test_released_compact_and_tex_table_are_self_consistent():
    aggregator = load_script("aggregate_acoular_projective_coordinate_control")
    protocol_path = (
        PACKAGE_ROOT / "evidence" / "acoular_projective_coordinate_control_protocol.json"
    )
    compact_path = (
        PACKAGE_ROOT / "evidence" / "acoular_projective_coordinate_control_compact.json"
    )
    table_path = PACKAGE_ROOT / "paper" / "tables" / "acoular_projective_coordinate_control.tex"
    compact = aggregator.load_json(compact_path)
    assert compact.get("anonymous_execution_protocol_sha256", compact["protocol_sha256"]) == aggregator.sha256_file(protocol_path)
    assert compact["paper_evidence_eligible"] is True
    assert compact["source_family_oracle_used"] is False
    assert compact["contract"]["same_trace_normalized_s0"] is True
    assert compact["contract"]["same_physical_objective"] is True
    assert [row["seed"] for row in compact["input_results"]] == [
        17,
        23,
        41,
        59,
        83,
        101,
        131,
        167,
    ]
    primary = compact["pooled"]["paired"]["terminal_objective"]
    assert primary["power_coherence_seed_wins"] == 8
    assert primary["exact_two_sided_sign_flip_p"] == 0.0078125
    assert 0.20 < primary["mean_relative_reduction"] < 0.26
    assert primary["relative_reduction_ci95_student_t"][0] > 0.05
    assert compact["primary_decision"] == "power_coherence_advantage_exceeds_margin"
    assert max(compact["maximum_same_s0_error"].values()) < 2e-7
    assert table_path.read_text(encoding="utf-8") == aggregator.render_table(compact)
