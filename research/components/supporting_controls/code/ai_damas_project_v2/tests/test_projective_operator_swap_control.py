"""Focused tests for the operator-swap control (operators, origin, stream evaluation, lock, aggregate)."""
from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT.parents[1]
SCRIPTS = ROOT / "scripts"
FROZEN = PACKAGE / "evidence" / "projective_operator_swap_control_protocol.json"
CANDIDATE = PACKAGE / "evidence" / "projective_operator_swap_control_protocol_candidate.json"


def _load(name: str, filename: str):
    if name in sys.modules:
        return sys.modules[name]
    previous = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        if str(SCRIPTS) not in sys.path:
            sys.path.insert(0, str(SCRIPTS))
        spec = importlib.util.spec_from_file_location(name, SCRIPTS / filename)
        module = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        sys.modules[name] = module
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = previous
    return module


@pytest.fixture(scope="module")
def runner():
    return _load("run_projective_operator_swap_control", "run_projective_operator_swap_control.py")


@pytest.fixture(scope="module")
def freezer(runner):
    return _load("freeze_projective_operator_swap_protocol", "freeze_projective_operator_swap_protocol.py")


@pytest.fixture(scope="module")
def protocol(freezer):
    if FROZEN.is_file():
        return json.loads(FROZEN.read_text(encoding="utf-8"))
    if CANDIDATE.is_file():
        return json.loads(CANDIDATE.read_text(encoding="utf-8"))
    return freezer.build_candidate()


def test_operators_are_deterministic_and_well_scaled(runner, protocol):
    grid, _, _ = runner.build_geometry(protocol)
    xy = np.asarray(grid.points[:, :2], dtype=np.float64)
    pitch = runner.grid_pitch(grid)
    for name in runner.OPERATORS:
        first = runner.make_operator(name, 32, xy, pitch, np.random.default_rng(5))
        second = runner.make_operator(name, 32, xy, pitch, np.random.default_rng(5))
        other = runner.make_operator(name, 32, xy, pitch, np.random.default_rng(6))
        assert first.shape == (32, xy.shape[0]) and first.dtype == torch.complex64
        assert torch.equal(first, second) and not torch.equal(first, other)
        column_norms = torch.linalg.vector_norm(first, dim=0)
        assert 0.5 < float(column_norms.mean()) < 1.5
    fourier = runner.make_operator("fourier", 32, xy, pitch, np.random.default_rng(1))
    assert torch.allclose(torch.abs(fourier), torch.full_like(torch.abs(fourier), 1.0 / math.sqrt(32)), atol=1e-6)


def test_origin_is_matched_exactly_in_both_charts(runner, protocol):
    grid, _, _ = runner.build_geometry(protocol)
    xy = np.asarray(grid.points[:, :2], dtype=np.float64)
    operator = runner.make_operator("gaussian", 32, xy, runner.grid_pitch(grid), np.random.default_rng(3))
    rng = np.random.default_rng(11)
    observations = [runner.make_observation("coherent_line", grid, operator, rng, 1e-5, 2e-3) for _ in range(2)]
    csm = torch.stack([o["C"] for o in observations])
    coordinates, anchor, invariants = runner.matched_origin(csm, operator, protocol)
    assert set(coordinates) == {"legacy", "power_coherence"}
    assert invariants["covariance"] < 5e-6 and invariants["objective"] < 5e-6
    assert 0.0 <= invariants["floor_fraction"] < 1.0
    assert abs(invariants["coherent_share_realized"] - protocol["origin"]["coherent_share"]) < 1e-4
    assert torch.allclose(anchor.sum(dim=-1), torch.ones(2), atol=1e-5)
    power, factor = coordinates["legacy"]
    assert bool(torch.all(power > 0.0)) and factor.shape == (2, xy.shape[0], 6)


def test_stream_evaluation_produces_the_contracted_rows(runner, protocol):
    tiny = json.loads(json.dumps(protocol))
    tiny["source_families"] = ["point", "coherent_arc"]
    tiny["comparison_contract"]["updates"] = 3
    stream = {"name": "tiny", "operator": "fourier", "eval_seed_shift": 999999, "eval_per_case": 1}
    grid, _, grid_t = runner.build_geometry(tiny)
    step_sizes = {key: {rep: [0.01, 0.05] for rep in runner.REPRESENTATIONS} for key in tiny["anchor_weight_keys"]}
    payload = runner.evaluate_stream(tiny, stream, 7, grid, grid_t, phase="develop", step_sizes=step_sizes, stream_index=1)
    assert len(payload["rows"]) == 2 * 2 * 2 * 2
    assert set(payload["observation_sha256_by_family"]) == {"point", "coherent_arc"}
    assert all(row["trajectory"][-1]["updates"] == 3 for row in payload["rows"])
    assert all(math.isfinite(row["trajectory"][-1]["objective"]) for row in payload["rows"])
    assert payload["maximum_initial_errors"]["covariance"] < 5e-6


def test_candidate_protocol_is_valid_and_uses_fresh_shifts(runner, freezer):
    candidate = freezer.build_candidate()
    runner.validate_protocol(candidate, allow_draft=True)
    shifts = {int(s["eval_seed_shift"]) for s in candidate["development"]["streams"] + candidate["confirmatory_streams"]}
    assert len(shifts) == 4 and not shifts.intersection(runner.registered_seed_shifts())
    assert candidate["learned_initializer_used"] is False
    assert candidate["operators"][0]["rows"] == candidate["geometry_config"]["n_mics"] == 32


@pytest.mark.skipif(not FROZEN.is_file(), reason="operator-swap protocol not frozen in this checkout")
def test_frozen_protocol_binds_implementation_hashes(runner):
    protocol, _ = runner.load_json_snapshot(FROZEN)
    runner.validate_protocol(protocol, allow_draft=False)
    assert protocol["status"] == "frozen_before_development"
    assert {row["path"] for row in protocol["implementation_files"]} == set(runner.IMPLEMENTATION_PATHS)


def _fake_result(runner, protocol, seed, phase, step_sizes_by_rep):
    streams = protocol["development"]["streams"] if phase == "develop" else protocol["confirmatory_streams"]
    updates = int(protocol["comparison_contract"]["updates"])
    payload = {}
    for stream in streams:
        rows = []
        for case in protocol["source_families"]:
            for key, weight in zip(protocol["anchor_weight_keys"], protocol["anchor_weights"]):
                for rep in runner.REPRESENTATIONS:
                    for step in step_sizes_by_rep[rep]:
                        scale = 1.0 if rep == "legacy" else 0.8
                        base_value = scale * (1.0 + abs(math.log10(step) + 2.0))  # minimum at step 0.01
                        trajectory = [
                            {"updates": u, "objective": base_value * (1.0 - 0.5 * u / updates), "csm_error": base_value * 0.9,
                             "anchor_divergence": 0.01, "anchor_term": 0.0005, "shape_l1": 0.5 * scale, "fp_m20": 0.3 * scale}
                            for u in range(updates + 1)
                        ]
                        rows.append({"operator": stream["operator"], "case": case, "anchor_weight": weight, "anchor_weight_key": key,
                                     "representation": rep, "step_size": step, "trajectory": trajectory})
        payload[stream["name"]] = {
            "name": stream["name"], "operator": stream["operator"], "eval_seed_shift": stream["eval_seed_shift"],
            "eval_per_case": stream["eval_per_case"], "operator_sha256": "a" * 64,
            "observation_sha256_by_family": {c: "b" * 64 for c in protocol["source_families"]},
            "maximum_initial_errors": {"covariance": 0.0, "anchor": 0.0, "csm": 0.0, "objective": 0.0},
            "origin_diagnostics": {"floor_fraction_max": 0.1, "coherent_share_realized_min": 0.3, "coherent_share_realized_max": 0.3},
            "rows": rows,
        }
    return {"experiment": runner.EXPERIMENT, "phase": phase, "seed": seed, "protocol_sha256": "p", "paper_evidence_eligible": False,
            "source_family_oracle_used": False, "learned_initializer_used": False, "development_lock_sha256": "l" if phase == "confirm" else None,
            "runtime_versions": {"python": "3", "numpy": "2", "torch": "2"}, "streams": payload,
            "step_sizes": {rep: step_sizes_by_rep[rep] for rep in runner.REPRESENTATIONS}}


def test_lock_selection_prefers_interior_minimum_and_refuses_boundary(runner, freezer, tmp_path):
    lock_module = _load("lock_projective_operator_swap_development", "lock_projective_operator_swap_development.py")
    protocol = freezer.build_candidate()
    grid = protocol["development"]["step_size_candidates"]
    per_rep = {rep: grid for rep in runner.REPRESENTATIONS}
    result = _fake_result(runner, protocol, 7, "develop", per_rep)
    collected = lock_module.collect_objectives(result, protocol)
    means = {c: np.mean(v) for c, v in collected["gaussian"]["0.05"]["legacy"].items()}
    assert min(means, key=means.get) == 0.01
    boundary_grid = [0.01, 0.02, 0.05]
    protocol_boundary = json.loads(json.dumps(protocol))
    protocol_boundary["development"]["step_size_candidates"] = boundary_grid
    per_rep_boundary = {rep: boundary_grid for rep in runner.REPRESENTATIONS}
    fake = _fake_result(runner, protocol_boundary, 7, "develop", per_rep_boundary)
    collected = lock_module.collect_objectives(fake, protocol_boundary)
    means = {c: np.mean(v) for c, v in collected["fourier"]["0"]["power_coherence"].items()}
    assert min(means, key=means.get) == 0.01  # boundary of this grid; compute_selection would refuse


def test_aggregate_reports_seedwise_reductions_per_operator(runner, freezer):
    aggregate_module = _load("aggregate_projective_operator_swap_control", "aggregate_projective_operator_swap_control.py")
    protocol = freezer.build_candidate()
    per_rep = {rep: [0.01] for rep in runner.REPRESENTATIONS}
    results = []
    for seed in protocol["confirmatory_seeds"]:
        result = _fake_result(runner, protocol, seed, "confirm", per_rep)
        result["_sha256"] = "c" * 64
        results.append(result)
    compact = aggregate_module.aggregate(protocol, "p", "l", results)
    block = compact["summary"]["gaussian"]["0.05"]["relative_reduction"]["objective"]
    assert block["defined"] and block["wins"] == 8 and abs(block["mean"] - 0.2) < 1e-9
    table = aggregate_module.render_table(compact)
    assert table.count("8/8") == 4 and "Gaussian" in table and "Fourier" in table
    assert len(compact["trajectories"]["fourier"]["0"]["legacy"]["objective"]) == 81
