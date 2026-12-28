from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
SRC = ROOT / "src"
for path in (SCRIPTS, SRC):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import aggregate_projective_optimizer_budget_control as aggregate  # noqa: E402
import render_projective_optimizer_budget_control as renderer  # noqa: E402
import run_projective_optimizer_budget_control as control  # noqa: E402
from aero_loc_ml.projective_covariance_control import (  # noqa: E402
    covariance_diagonal_map,
    legacy_to_power_coherence_coordinates,
    refine_projective_coordinates,
    trace_normalized_csm,
)


def make_problem():
    torch.manual_seed(20260808)
    batch, microphones, sources, rank = 2, 5, 7, 2
    power = torch.rand(batch, sources) + 0.2
    power = power / power.sum(dim=-1, keepdim=True)
    factor = 0.08 * torch.complex(
        torch.randn(batch, sources, rank), torch.randn(batch, sources, rank)
    )
    steering = torch.complex(
        torch.randn(batch, microphones, sources),
        torch.randn(batch, microphones, sources),
    )
    observed = trace_normalized_csm(steering, power, factor, "legacy")
    observed = observed + 0.01 * torch.eye(microphones, dtype=observed.dtype).unsqueeze(0)
    anchor = covariance_diagonal_map(power, factor, "legacy")
    target = anchor.clone()
    return observed, steering, power, factor, anchor, target


def test_adam_trajectory_matches_original_updates():
    observed, steering, power, factor, anchor, target = make_problem()
    _, _, original = refine_projective_coordinates(
        observed,
        steering,
        power,
        factor,
        representation="legacy",
        anchor_map=anchor,
        steps=5,
        step_size=0.002,
        anchor_weight=0.05,
    )
    extended = control.refine_optimizer_trajectory(
        observed,
        steering,
        power,
        factor,
        representation="legacy",
        optimizer="adam",
        target=target,
        anchor_map=anchor,
        updates=5,
        step_size=0.002,
        anchor_weight=0.05,
    )
    assert [row["updates"] for row in extended] == list(range(6))
    assert [row["gradient_evaluations"] for row in extended] == list(range(6))
    for old, new in zip(original, extended, strict=True):
        assert math.isclose(old["objective"], new["objective"], rel_tol=2e-6, abs_tol=2e-7)
        assert math.isclose(old["csm"], new["csm_error"], rel_tol=2e-6, abs_tol=2e-7)
        assert math.isclose(old["anchor"], new["anchor"], rel_tol=2e-6, abs_tol=2e-7)
    assert all(
        later["elapsed_seconds"] > earlier["elapsed_seconds"]
        for earlier, later in zip(extended, extended[1:])
    )


def test_same_s0_step_zero_and_sgd_are_finite():
    observed, steering, power, factor, anchor, target = make_problem()
    separated_power, separated_factor = legacy_to_power_coherence_coordinates(power, factor)
    starts = {}
    for representation, initial_power, initial_factor in (
        ("legacy", power, factor),
        ("power_coherence", separated_power, separated_factor),
    ):
        trajectory = control.refine_optimizer_trajectory(
            observed,
            steering,
            initial_power,
            initial_factor,
            representation=representation,
            optimizer="sgd",
            target=target,
            anchor_map=anchor,
            updates=4,
            step_size=0.01,
            anchor_weight=0.05,
        )
        starts[representation] = trajectory[0]["objective"]
        assert trajectory[-1]["gradient_evaluations"] == 4
        assert control.recursive_finite(trajectory)
    assert math.isclose(
        starts["legacy"], starts["power_coherence"], rel_tol=2e-6, abs_tol=2e-7
    )


def test_equal_time_endpoint_selection_is_label_symmetric():
    indexed = {
        0: {"updates": 0, "elapsed_seconds": 0.01},
        1: {"updates": 1, "elapsed_seconds": 0.10},
        2: {"updates": 2, "elapsed_seconds": 0.20},
        3: {"updates": 3, "elapsed_seconds": 0.30},
    }
    assert aggregate._closest_endpoint(indexed, 0.19)["updates"] == 2
    assert aggregate._closest_endpoint(indexed, 0.26)["updates"] == 3


def test_timing_arm_order_is_exactly_counterbalanced_by_family():
    arms = {("adam", "legacy"), ("adam", "power_coherence")}
    first = [
        control._arm_order(arms, 17, 0, 0, case_index)[0][1]
        for case_index in range(6)
    ]
    assert first.count("legacy") == 3
    assert first.count("power_coherence") == 3


def test_table_renderer_is_compact_and_input_ready():
    inference = {"mean": 0.1, "ci95": [0.02, 0.18]}
    aggregate_payload = {
        "fixed_update_summary": [
            {
                "optimizer": optimizer,
                "updates": budget,
                "legacy_objective_mean": 0.03,
                "power_coherence_objective_mean": 0.027,
                "relative_objective_reduction": inference,
            }
            for optimizer in ("adam", "sgd")
            for budget in (20, 40, 80, 160, 320)
        ],
        "equal_wall_clock_summary": {
            "legacy_objective_mean": 0.03,
            "power_coherence_objective_mean": 0.027,
            "relative_objective_reduction": inference,
        },
    }
    rendered = aggregate.render_table(aggregate_payload)
    assert rendered.startswith(r"\begin{tabular}")
    assert "Adam & equal time" in rendered
    assert rendered.count(r"\\") >= 12
    assert rendered.endswith("\n")


def test_frozen_protocol_has_matched_compute_contract():
    protocol_path = ROOT.parents[1] / "evidence" / "projective_optimizer_budget_protocol.json"
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    control.validate_protocol(protocol, allow_draft=False)
    contract = protocol["comparison_contract"]
    assert contract["update_budgets"] == [20, 40, 80, 160, 320]
    assert contract["gradient_evaluations_per_budget"] == {
        "20": 20,
        "40": 40,
        "80": 80,
        "160": 160,
        "320": 320,
    }
    assert protocol["timing_replay"]["maximum_concurrent_processes"] == 1
    assert protocol["development"]["seeds"] == [7, 11, 13]
    assert protocol["confirmatory_seeds"] == [17, 23, 41, 59, 83, 101, 131, 167]


def _fake_endpoint(update: int, representation: str, *, timing_scale: float) -> dict:
    conventional = 0.2 / (1.0 + 0.01 * update)
    objective = conventional * (0.8 if representation == "power_coherence" else 1.0)
    return {
        "updates": update,
        "gradient_evaluations": update,
        "elapsed_seconds": 0.001 + timing_scale * update,
        "objective": objective,
        "csm_error": 0.8 * objective,
        "anchor": 0.2 * objective,
        "shape_l1": 0.5 + 0.0001 * update,
        "fp_m20": 0.25 + 0.0001 * update,
        "power_gradient_norm": None if update == 0 else 0.1,
        "factor_gradient_norm": None if update == 0 else 0.2,
    }


def _fake_confirm_result(protocol: dict, protocol_sha: str, lock_sha: str, seed: int, phase: str):
    maximum = 320 if phase == "confirm" else 160
    optimizers = ("adam", "sgd") if phase == "confirm" else ("adam",)
    streams = {}
    for stream in protocol["confirmatory_streams"]:
        rows = []
        for origin in protocol["comparison_contract"]["origins"]:
            for case in protocol["source_families"]:
                for optimizer in optimizers:
                    for representation in control.REPRESENTATIONS:
                        scale = 0.010 if representation == "legacy" else 0.012
                        rows.append(
                            {
                                "origin": origin,
                                "case": case,
                                "optimizer": optimizer,
                                "representation": representation,
                                "step_size": 0.01,
                                "trajectory": [
                                    _fake_endpoint(update, representation, timing_scale=scale)
                                    for update in range(maximum + 1)
                                ],
                            }
                        )
        streams[stream["name"]] = {
            "geometry": stream["geometry"],
            "eval_seed_shift": stream["eval_seed_shift"],
            "eval_per_case": stream["eval_per_case"],
            "maximum_initial_errors": {
                "covariance": 1e-7,
                "anchor": 1e-7,
                "csm": 1e-7,
                "objective": 1e-7,
            },
            "rows": rows,
        }
    return {
        "experiment": "projective_optimizer_budget_control",
        "phase": phase,
        "seed": seed,
        "protocol_sha256": protocol_sha,
        "development_lock_sha256": lock_sha,
        "trained_state_cache_sha256": f"cache-{seed}",
        "source_family_oracle_used": False,
        "shared_parameter_count": 43397,
        "streams": streams,
    }


def test_strict_aggregate_uses_serial_timing_replay(tmp_path):
    protocol_path = ROOT.parents[1] / "evidence" / "projective_optimizer_budget_protocol.json"
    protocol, protocol_sha = control.load_json_snapshot(protocol_path)
    lock = {
        "protocol_sha256": protocol_sha,
        "selected_sgd_step_size": {"legacy": 0.03, "power_coherence": 0.3},
    }
    lock_sha = "1" * 64
    confirm_paths = []
    timing_paths = []
    for seed in protocol["confirmatory_seeds"]:
        for phase, paths in (("confirm", confirm_paths), ("timing", timing_paths)):
            path = tmp_path / f"{phase}_{seed}.json"
            path.write_text(
                json.dumps(
                    _fake_confirm_result(protocol, protocol_sha, lock_sha, seed, phase),
                    allow_nan=False,
                ),
                encoding="utf-8",
            )
            paths.append(path)
    result = aggregate.aggregate_confirmatory(
        protocol,
        protocol_sha,
        lock,
        lock_sha,
        confirm_paths,
        timing_paths,
    )
    assert len(result["fixed_update_summary"]) == 10
    assert result["equal_wall_clock_summary"]["relative_objective_reduction"]["wins"] == 8
    assert result["equal_wall_clock_summary"]["maximum_relative_timing_slack"] < 0.025
    assert len(result["timing_replay_results"]) == 8
    renderer.validate_compact(result)


def test_trained_state_cache_round_trip(tmp_path):
    protocol_path = ROOT.parents[1] / "evidence" / "projective_optimizer_budget_protocol.json"
    protocol, protocol_sha = control.load_json_snapshot(protocol_path)
    args = control.base.build_args(protocol, 17, "cpu")
    grid, _, _ = control.base.engine.make_geometry(args)
    trained = {}
    records = {}
    for origin, (_, representation) in control.base.ORIGINS.items():
        prior, head = control.base.engine.make_models(args, grid)
        adapter = "power_gated_initial"
        trained[origin] = (prior.eval(), head.eval(), representation, adapter)
        records[origin] = {
            "parameter_count": 43397,
            "initial_state_sha256": control.base.engine.state_digest(prior, head),
        }
    cache = tmp_path / "state.pt"
    digest = control.save_trained_state_cache(
        cache,
        protocol_sha=protocol_sha,
        seed=17,
        trained=trained,
        training_records=records,
    )
    loaded, loaded_records, loaded_digest = control.load_trained_state_cache(
        cache,
        protocol_sha=protocol_sha,
        seed=17,
        args=args,
        grid=grid,
    )
    assert digest == loaded_digest
    assert loaded_records == records
    assert set(loaded) == set(control.base.ORIGINS)
