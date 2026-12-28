from __future__ import annotations

import importlib.util
import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


def _load_module(monkeypatch):
    monkeypatch.setitem(sys.modules, "acoular", types.ModuleType("acoular"))
    script = Path(__file__).resolve().parents[1] / "scripts" / "run_crosssim_acoular.py"
    spec = importlib.util.spec_from_file_location("run_crosssim_acoular", script)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_crosssim_never_selects_conditioning_from_true_source_kind(monkeypatch):
    module = _load_module(monkeypatch)
    observable_args = SimpleNamespace(case_conditioned=False)
    assert module.crosssim_conditioning_indices(observable_args, 4, None) is None
    oracle_args = SimpleNamespace(case_conditioned=True)
    with pytest.raises(ValueError, match="source kind is never used"):
        module.crosssim_conditioning_indices(oracle_args, 4, None)
    fixed = module.crosssim_conditioning_indices(oracle_args, 4, "point")
    assert torch.equal(fixed, torch.zeros(4, dtype=torch.long))
    source = (
        Path(__file__).resolve().parents[1] / "scripts" / "run_crosssim_acoular.py"
    ).read_text(encoding="utf-8")
    assert "pick_case_name" not in source


def _write_round7_contract(module, tmp_path: Path) -> tuple[Path, Path]:
    protocol = {
        "protocol_id": "round7-test",
        "amendments": [{"amendment_id": "test-amendment"}],
        "policy_lock_lineage": {"prior_policy_lock_sha256": "b" * 64},
        "training": {"seeds": [17, 23, 41, 59, 83], "case_conditioned": False, "refine_steps": 80},
        "policy_selection": {
            "development_refine_steps": 80,
            "map_candidates": ["Learned-Unrolled+Sharpen1.35"],
            "csm_candidates": ["Learned-Prior+CSMRefine", "Learned-Unrolled+CSMRefine"],
        },
        "fresh_test_streams": {
            "acoular_crosssim": {
                "eval_seed_shift": 900000,
                "eval_per_case": 8,
                "refine_steps": 80,
                "model_receives_source_kind": False,
            }
        },
        "causal_comparison": {
            "matched_pair": ["Learned-Prior+CSMRefine", "Learned-Unrolled+CSMRefine"]
        },
    }
    protocol_path = tmp_path / "protocol.json"
    protocol_path.write_text(json.dumps(protocol), encoding="utf-8")
    lock = {
        "lock_type": "round7_oracle_free_policy_lock",
        "created_at": "2026-07-18T23:59:00+09:00",
        "generator_sha256": "c" * 64,
        "implementation_commit": "a" * 40,
        "prior_policy_lock_sha256": "b" * 64,
        "protocol_id": "round7-test",
        "protocol_sha256": module.sha256_file(protocol_path),
        "conditioning_contract": "observable_only_v1",
        "development_refine_steps": 80,
        "protocol_amendment_ids": ["test-amendment"],
        "selected_source_map_method": "Learned-Unrolled+Sharpen1.35",
        "selected_csm_method": "Learned-Prior+CSMRefine",
        "test_results_read_before_lock": False,
    }
    lock_path = tmp_path / "policy_lock.json"
    lock_path.write_text(json.dumps(lock), encoding="utf-8")
    return protocol_path, lock_path


def test_crosssim_consumes_matching_observable_only_policy_lock(monkeypatch, tmp_path):
    module = _load_module(monkeypatch)
    protocol_path, lock_path = _write_round7_contract(module, tmp_path)
    policy = module.load_round7_policy(protocol_path, lock_path)
    assert policy["selected_source_map_method"] == "Learned-Unrolled+Sharpen1.35"
    assert policy["selected_csm_method"] == "Learned-Prior+CSMRefine"
    assert policy["eval_seed_shift"] == 900000
    assert policy["refine_steps"] == 80
    prior = torch.tensor([[0.8, 0.2]])
    unrolled = torch.tensor([[0.6, 0.4]])
    selected = module.locked_source_map(policy["selected_source_map_method"], prior, unrolled)
    assert torch.allclose(selected, module.tb.sharpen_source_maps(unrolled, 1.35))


def test_crosssim_rejects_stale_policy_lock_hash(monkeypatch, tmp_path):
    module = _load_module(monkeypatch)
    protocol_path, lock_path = _write_round7_contract(module, tmp_path)
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    lock["protocol_sha256"] = "0" * 64
    lock_path.write_text(json.dumps(lock), encoding="utf-8")
    with pytest.raises(ValueError, match="protocol_sha256"):
        module.load_round7_policy(protocol_path, lock_path)
