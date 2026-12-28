from __future__ import annotations

import importlib.util
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "run_power_coherence_smoke.py"


def load_runner():
    spec = importlib.util.spec_from_file_location("run_power_coherence_smoke", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_tiny_2x2_smoke_is_finite_matched_and_oracle_free(tmp_path: Path) -> None:
    runner = load_runner()
    output = tmp_path / "smoke.json"
    result = runner.main(
        [
            "--out", str(output),
            "--steps", "1",
            "--batch-size", "1",
            "--eval-per-case", "1",
            "--train-refine-steps", "1",
            "--eval-refine-steps", "1",
            "--grid-nx", "9",
            "--grid-ny", "7",
            "--n-mics", "8",
            "--channels", "4",
            "--head-channels", "4",
            "--rank", "2",
        ]
    )
    loaded = json.loads(output.read_text(encoding="utf-8"))
    assert loaded["paper_evidence_eligible"] is False
    assert loaded["source_family_oracle_used"] is False
    assert set(loaded["arms"]) == {name for name, _, _, _ in runner.ARMS}
    assert len({arm["training"]["initial_state_sha256"] for arm in result["arms"].values()}) == 1
    assert len({arm["training"]["parameter_count"] for arm in result["arms"].values()}) == 1
    for name in ("separated_raw", "separated_terminal", "native_raw", "native_terminal"):
        assert result["arms"][name]["evaluation"]["max_covariance_diagonal_error"] <= 3e-6
    # Evaluation refinement is shared: even raw-trained arms must normally
    # change their CSM at one nonzero refinement step.
    for name in ("legacy_raw", "separated_raw", "native_raw"):
        metrics = result["arms"][name]["evaluation"]["aggregate"]
        assert abs(metrics["terminal_csm_error"] - metrics["raw_csm_error"]) > 1e-7


def test_arm_subset_keeps_matched_initialization(tmp_path: Path) -> None:
    runner = load_runner()
    result = runner.main(
        [
            "--out", str(tmp_path / "subset.json"),
            "--arms", "legacy_raw,separated_raw,native_raw",
            "--steps", "1",
            "--batch-size", "1",
            "--eval-per-case", "1",
            "--eval-refine-steps", "1",
            "--eval-anchor-sweep", "0.2",
            "--grid-nx", "9",
            "--grid-ny", "7",
            "--n-mics", "8",
            "--channels", "4",
            "--head-channels", "4",
            "--rank", "2",
        ]
    )
    assert set(result["arms"]) == {"legacy_raw", "separated_raw", "native_raw"}
    assert "separated_raw_minus_legacy_raw" in result["paired_differences"]
