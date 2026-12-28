from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import run_projective_optimizer_budget_control as runner  # noqa: E402


PACKAGE_ROOT = ROOT.parents[1]
V1 = PACKAGE_ROOT / "evidence" / "projective_optimizer_budget_protocol.json"
V2 = PACKAGE_ROOT / "evidence" / "projective_optimizer_budget_protocol_v2.json"


def test_revision_two_is_a_symmetric_boundary_extension():
    v1 = json.loads(V1.read_text(encoding="utf-8"))
    v2 = json.loads(V2.read_text(encoding="utf-8"))
    runner.validate_protocol(v1, allow_draft=False)
    runner.validate_protocol(v2, allow_draft=False)
    assert v2["frozen_revision"] == 2
    assert v2["revision_of"]["protocol_sha256"] == hashlib.sha256(V1.read_bytes()).hexdigest()
    original = v1["development"]["sgd_step_size_candidates"]
    extended = v2["development"]["sgd_step_size_candidates"]
    assert extended == original + [10.0, 30.0, 100.0]
    assert v2["development"]["seeds"] == v1["development"]["seeds"]
    assert v2["development"]["stream"]["eval_seed_shift"] == v1["development"]["stream"][
        "eval_seed_shift"
    ]
    assert v2["comparison_contract"] == v1["comparison_contract"]
    assert v2["training_config"] == v1["training_config"]
    assert v2["confirmatory_streams"] == v1["confirmatory_streams"]
    assert v2["implementation_files"] == v1["implementation_files"]
    assert v2["results_absent_at_freeze"]["checked_path"].endswith(
        "projective_optimizer_budget_control_v2"
    )
