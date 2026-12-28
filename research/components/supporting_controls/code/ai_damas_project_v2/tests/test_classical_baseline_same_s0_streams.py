from __future__ import annotations

import copy
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT.parents[1]
for p in (ROOT / "src", ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import run_classical_baseline_same_s0_streams as runner  # noqa: E402

CANDIDATE = PACKAGE / runner.CANDIDATE_PROTOCOL_PATH
FROZEN = PACKAGE / runner.FROZEN_PROTOCOL_PATH


def _protocol() -> dict:
    path = FROZEN if FROZEN.exists() else CANDIDATE
    if not path.exists():
        pytest.skip("classical-baseline protocol not present")
    return runner.load_json_snapshot(path)[0]


def test_protocol_binds_same_s0_streams() -> None:
    protocol = _protocol()
    runner.validate_protocol(protocol, allow_draft=True)
    shifts = sorted(int(s["eval_seed_shift"]) for s in protocol["confirmatory_streams"])
    assert shifts == [2220000, 2230000]
    assert protocol["baseline_budgets"]["Gridless-CF"]["sources"] == 6


def test_protocol_rejects_changed_budget_fields() -> None:
    protocol = copy.deepcopy(_protocol())
    protocol["baseline_budgets"]["CLEAN-SC"] = {"iterations": 20}
    with pytest.raises(ValueError):
        runner.validate_protocol(protocol, allow_draft=True)


def test_tiny_evaluation_produces_finite_metrics_for_every_method() -> None:
    protocol = copy.deepcopy(_protocol())
    protocol["baseline_budgets"]["DAMAS-PGD"]["iterations"] = 3
    protocol["baseline_budgets"]["CLEAN-SC"]["iterations"] = 2
    protocol["baseline_budgets"]["Sparse-CF"]["iterations"] = 3
    protocol["baseline_budgets"]["SBL-CF"]["iterations"] = 2
    protocol["baseline_budgets"]["SBL-CF"]["outer_iterations"] = 2
    protocol["baseline_budgets"]["LowRank-CF"]["steps"] = 2
    protocol["baseline_budgets"]["Gridless-CF"]["steps"] = 2
    protocol["baseline_budgets"]["Gridless-CF"]["sources"] = 2
    torch.set_num_threads(1)
    args = runner.base.build_args(protocol, 17, "cpu")
    args.eval_seed_shift = int(protocol["confirmatory_streams"][0]["eval_seed_shift"])
    args.eval_per_case = 1
    grid, circular_mics, grid_t = runner.base.engine.make_geometry(args)
    batches = runner.base.engine.fixed_eval_batches(args, grid, circular_mics, grid_t)
    case = protocol["source_families"][0]
    batch = runner.base.engine.move_batch(batches[case], "cpu")
    payload = runner.evaluate_batch(protocol, args, grid, 0, case, batch)
    assert payload["observation_count"] == 1
    assert set(payload["per_method"]) == set(runner.METHODS)
    for method in runner.METHODS:
        for metric in runner.METRICS:
            values = payload["per_method"][method][metric]
            assert len(values) == 1
            assert torch.isfinite(torch.tensor(values)).all()
    assert payload["per_method"]["BF"]["runtime_seconds"] == [0.0]
    assert len(payload["observation_sha256"]) == 64


def test_seed_ci_and_table_shape() -> None:
    protocol = _protocol()
    values = [0.5 + 0.01 * i for i in range(8)]
    ci = runner.seed_ci(values)
    assert ci["ci95_student_t"][0] < ci["mean"] < ci["ci95_student_t"][1]
    stream_names = [str(s["name"]) for s in protocol["confirmatory_streams"]]
    block = {metric: ci for metric in runner.METRICS}
    compact = {
        "protocol_sha256": "x",
        "summary": {
            "by_stream": {name: {m: block for m in runner.METHODS} for name in stream_names},
            "pooled": {m: block for m in runner.METHODS},
        },
        "learned_same_s0_reference": {
            "by_stream": {
                name: {rep: {"shape_l1": 0.5, "fp_m20": 0.3, "csm_rel_error": 0.01} for rep in ("legacy", "power_coherence")}
                for name in stream_names
            }
        },
    }
    table = runner.render_table(compact, protocol)
    assert table.count("\\\\") == len(runner.METHODS) + 2 + 2
    assert "Gridless-CF" in table and "Power--coherence" in table
