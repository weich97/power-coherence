"""Tests for the compute-to-quality restatement of the optimizer-budget trajectories."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT.parents[1]
SCRIPT = ROOT / "scripts" / "aggregate_projective_budget_compute_to_quality.py"
COMPACT = PACKAGE / "evidence" / "projective_budget_compute_to_quality_compact.json"
SOURCE_COMPACT = PACKAGE / "evidence" / "projective_optimizer_budget_compact.json"


@pytest.fixture(scope="module")
def module():
    spec = importlib.util.spec_from_file_location("budget_ctq", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _fake_result(seed: int, pc_scale: float) -> dict:
    """24 rows per (optimizer, representation) with geometric decay; PC decays faster."""
    updates = np.arange(321)
    streams = {}
    for geometry in ("circ", "spir"):
        rows = []
        for optimizer in ("adam", "sgd"):
            for representation, rate in (("legacy", 0.01), ("power_coherence", 0.01 * pc_scale)):
                for origin in ("legacy_trained", "power_coherence_trained"):
                    for case in ("point", "line", "arc", "coherent_line", "coherent_arc", "turbine_blade"):
                        base = 0.2 * np.exp(-rate * updates) + 0.01
                        rows.append({
                            "origin": origin, "case": case, "optimizer": optimizer,
                            "representation": representation, "step_size": 0.1,
                            "trajectory": [
                                {"updates": int(t), "objective": float(base[t]), "csm_error": float(0.9 * base[t])}
                                for t in updates
                            ],
                        })
        streams[geometry] = {"rows": rows}
    return {"seed": seed, "protocol_sha256": "p", "streams": streams}


def test_panel_mean_and_crossing_follow_the_stated_rule(module):
    result = _fake_result(17, pc_scale=2.0)
    analysis = module.analyze_seed(result)
    block = analysis["optimizers"]["adam"]["objective"]
    conventional = 0.2 * np.exp(-0.01 * 320) + 0.01
    assert block["conventional_at_320"] == pytest.approx(conventional)
    # PC decays at twice the rate, so it reaches the 320-update value at update 160.
    assert block["power_coherence_crossing_update"] == 160
    assert block["speedup_320_over_crossing"] == pytest.approx(2.0)
    assert block["conventional_reverse_crossing_update"] is None
    assert module.crossing_update(np.asarray([3.0, 2.0, 1.0]), 2.0) == 1
    assert module.crossing_update(np.asarray([3.0, 2.5]), 2.0) is None


def test_panel_requires_the_complete_24_row_arm(module):
    result = _fake_result(17, pc_scale=2.0)
    result["streams"]["circ"]["rows"].pop()
    with pytest.raises(ValueError, match="expected 24 rows"):
        module.panel_mean_curves(result)


def test_summary_and_table_report_every_seed(module):
    per_seed = [module.analyze_seed(_fake_result(seed, pc_scale=2.0)) for seed in range(8)]
    summary = module.summarize(per_seed)
    entry = summary["sgd"]["csm_error"]
    assert entry["seeds_reaching_target"] == 8
    assert entry["crossing_update_median"] == 160
    assert entry["speedup_320_over_crossing"]["mean"] == pytest.approx(2.0)
    assert entry["seeds_where_conventional_reaches_power_coherence_320"] == 0
    table = module.render_table(summary)
    assert table.count("8/8") == 4
    assert "160 [160, 160]" in table


def test_released_compact_is_consistent_with_the_audited_budget_compact(module):
    if not COMPACT.is_file() or not SOURCE_COMPACT.is_file():
        pytest.skip("compute-to-quality compact not present")
    compact = json.loads(COMPACT.read_text(encoding="utf-8"))
    source = json.loads(SOURCE_COMPACT.read_text(encoding="utf-8"))
    assert compact["source_protocol_sha256"] == source["protocol_sha256"]
    assert compact["source_compact"]["sha256"] == module.sha256_file(SOURCE_COMPACT)
    assert compact["maximum_panel_mean_discrepancy_vs_compact"] <= 1e-9
    assert [e["seed"] for e in compact["input_results"]] == sorted(int(s) for s in source["confirmatory_seeds"])
    for optimizer in ("adam", "sgd"):
        for metric in ("objective", "csm_error"):
            entry = compact["summary"][optimizer][metric]
            assert entry["seeds_reaching_target"] == 8
            assert entry["seeds_where_conventional_reaches_power_coherence_320"] == 0
    rendered = module.render_table(compact["summary"])
    for path in module.DEFAULT_TABLES:
        if path.is_file():
            assert path.read_text(encoding="utf-8") == rendered
