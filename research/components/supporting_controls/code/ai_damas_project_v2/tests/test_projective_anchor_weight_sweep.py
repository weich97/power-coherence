from __future__ import annotations

import copy
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT.parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import run_projective_anchor_weight_sweep as runner  # noqa: E402
import aggregate_projective_anchor_weight_sweep as aggregator  # noqa: E402
import lock_projective_anchor_weight_sweep_development as locker  # noqa: E402

CANDIDATE = PACKAGE / runner.CANDIDATE_PROTOCOL_PATH
FROZEN = PACKAGE / runner.FROZEN_PROTOCOL_PATH


def _protocol() -> dict:
    path = FROZEN if FROZEN.exists() else CANDIDATE
    if not path.exists():
        pytest.skip("anchor-weight sweep protocol not present")
    return runner.load_json_snapshot(path)[0]


def test_candidate_or_frozen_protocol_validates() -> None:
    protocol = _protocol()
    runner.validate_protocol(protocol, allow_draft=True)
    assert 0.0 in [float(v) for v in protocol["anchor_weight_sweep"]]
    assert 0.05 in [float(v) for v in protocol["anchor_weight_sweep"]]
    dev_shift = int(protocol["development"]["stream"]["eval_seed_shift"])
    confirm_shifts = [int(s["eval_seed_shift"]) for s in protocol["confirmatory_streams"]]
    used = runner.registered_seed_shifts()
    assert {2220000, 2410000, 4430000}.issubset(used)
    assert not used.intersection({dev_shift, *confirm_shifts})
    assert "previously_used_eval_seed_shifts" not in protocol["freshness_contract"]


def test_protocol_rejects_missing_lambda_zero() -> None:
    protocol = copy.deepcopy(_protocol())
    protocol["anchor_weight_sweep"] = [0.0125, 0.05, 0.2]
    protocol["anchor_weight_keys"] = ["0.0125", "0.05", "0.2"]
    with pytest.raises(ValueError):
        runner.validate_protocol(protocol, allow_draft=True)


def _tiny_state(seed: int = 0):
    generator = torch.Generator().manual_seed(seed)
    batch, mics, points, rank = 2, 4, 6, 2
    steering = torch.randn(batch, mics, points, generator=generator, dtype=torch.complex64)
    steering = steering / torch.linalg.vector_norm(steering, dim=1, keepdim=True)
    power = torch.rand(batch, points, generator=generator) + 0.1
    power = power / power.sum(dim=-1, keepdim=True)
    factor = 0.2 * torch.randn(batch, points, rank, generator=generator, dtype=torch.complex64)
    truth = torch.rand(batch, points, generator=generator)
    truth = truth / truth.sum(dim=-1, keepdim=True)
    source = torch.diag_embed(truth.to(torch.complex64))
    observed = steering @ source @ steering.conj().transpose(-1, -2)
    observed = observed + 1e-3 * torch.eye(mics, dtype=torch.complex64)
    return observed, steering, power, factor, truth


@pytest.mark.parametrize("anchor_weight", [0.0, 0.05])
def test_refine_anchor_trajectory_records_decomposition_and_displacement(anchor_weight: float) -> None:
    observed, steering, power, factor, truth = _tiny_state()
    trajectory = runner.refine_anchor_trajectory(
        observed,
        steering,
        power,
        factor,
        representation="power_coherence",
        target=truth,
        anchor_map=power,
        updates=5,
        step_size=0.01,
        anchor_weight=anchor_weight,
        record_every_update=True,
    )
    assert [row["updates"] for row in trajectory] == [0, 1, 2, 3, 4, 5]
    first = trajectory[0]
    assert first["covariance_displacement_fro"] == 0.0 and first["map_displacement_l1"] == 0.0
    assert first["anchor_term"] == pytest.approx(anchor_weight * first["anchor_divergence"])
    assert first["objective"] == pytest.approx(first["csm_error"] + first["anchor_term"], rel=1e-5)
    for row in trajectory[1:]:
        assert np.isfinite(row["objective"])
        if row["updates"] in runner.DISPLACEMENT_UPDATES:
            assert row["covariance_displacement_fro"] > 0.0
            assert row["map_displacement_l1"] >= 0.0
        else:
            assert "covariance_displacement_fro" not in row
    assert trajectory[5]["covariance_displacement_fro"] > 0.0
    if anchor_weight == 0.0:
        assert all(row["anchor_term"] == 0.0 for row in trajectory)


def test_refine_rejects_invalid_arguments() -> None:
    observed, steering, power, factor, truth = _tiny_state()
    with pytest.raises(ValueError):
        runner.refine_anchor_trajectory(
            observed, steering, power, factor, representation="legacy", target=truth,
            anchor_map=power, updates=2, step_size=0.01, anchor_weight=-0.1,
        )


def _synthetic_dev_result(protocol: dict, seed: int, best: dict[str, dict[str, float]]) -> dict:
    stream = protocol["development"]["stream"]
    rows = []
    for origin in runner.ORIGINS:
        for family in protocol["source_families"]:
            for key in protocol["anchor_weight_keys"]:
                for rep in runner.REPRESENTATIONS:
                    for candidate in protocol["development"]["step_size_candidates"]:
                        value = 1.0 + abs(np.log10(candidate) - np.log10(best[key][rep]))
                        rows.append(
                            {
                                "origin": origin,
                                "case": family,
                                "anchor_weight": float(key),
                                "anchor_weight_key": key,
                                "representation": rep,
                                "step_size": float(candidate),
                                "trajectory": [{"updates": 0, "objective": 2.0}, {"updates": 80, "objective": float(value)}],
                            }
                        )
    return {
        "experiment": runner.EXPERIMENT,
        "phase": "develop",
        "seed": seed,
        "protocol_sha256": "p",
        "paper_evidence_eligible": False,
        "source_family_oracle_used": False,
        "runtime_versions": {"python": "3", "numpy": "1", "torch": "2"},
        "training": {origin: {"trained_state_sha256": "a" * 64} for origin in runner.ORIGINS},
        "streams": {
            stream["name"]: {
                "eval_seed_shift": int(stream["eval_seed_shift"]),
                "observation_sha256_by_family": {family: "b" * 64 for family in protocol["source_families"]},
                "rows": rows,
            }
        },
    }


def test_lock_selection_picks_interior_argmin_and_rejects_boundary() -> None:
    protocol = _protocol()
    best = {key: {"legacy": 0.002, "power_coherence": 0.05} for key in protocol["anchor_weight_keys"]}
    result = _synthetic_dev_result(protocol, 7, best)
    collected = locker.collect_objectives(result, protocol)
    for key in protocol["anchor_weight_keys"]:
        for rep in runner.REPRESENTATIONS:
            means = {c: np.mean(v) for c, v in collected[key][rep].items()}
            assert min(means, key=lambda c: (means[c], c)) == best[key][rep]
    boundary = {key: {"legacy": 0.0001, "power_coherence": 0.05} for key in protocol["anchor_weight_keys"]}
    result_boundary = _synthetic_dev_result(protocol, 7, boundary)
    collected = locker.collect_objectives(result_boundary, protocol)
    candidates = [float(v) for v in protocol["development"]["step_size_candidates"]]
    means = {c: np.mean(v) for c, v in collected["0"]["legacy"].items()}
    assert min(means, key=lambda c: (means[c], c)) == min(candidates)


def test_seed_summary_and_sign_flip() -> None:
    values = [0.2, 0.25, 0.3, 0.22, 0.28, 0.24, 0.26, 0.21]
    summary = aggregator.seed_summary(values)
    assert summary["wins"] == 8
    assert summary["exact_two_sided_sign_flip_p"] == pytest.approx(2 / 256)
    assert summary["ci95_student_t"][0] < summary["mean"] < summary["ci95_student_t"][1]
    mixed = [0.1, -0.1, 0.1, -0.1, 0.1, -0.1, 0.1, -0.1]
    assert aggregator.seed_summary(mixed)["exact_two_sided_sign_flip_p"] == pytest.approx(1.0)


def test_render_table_lists_every_anchor_weight() -> None:
    protocol = _protocol()
    keys = list(protocol["anchor_weight_keys"])
    summary = {}
    for key in keys:
        block = aggregator.seed_summary([0.2 + 0.01 * i for i in range(8)])
        summary[key] = {
            "anchor_weight": float(key),
            "arm_means": {rep: {"objective": {"mean": 0.02, "per_seed": [0.02] * 8}} for rep in runner.REPRESENTATIONS},
            "relative_reduction": {metric: {"defined": True, **block} for metric in aggregator.RELATIVE_METRICS},
        }
    compact = {"protocol_sha256": "x", "anchor_weight_keys": keys, "summary": summary}
    table = aggregator.render_table(compact)
    assert table.count("\\\\") == len(keys) + 1
    for key in keys:
        assert f"\n{key} & " in table
