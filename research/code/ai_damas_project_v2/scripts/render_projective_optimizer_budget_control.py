#!/usr/bin/env python
"""Regenerate the optimizer-budget TeX table from compact evidence only."""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
PACKAGE_ROOT = ROOT.parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import aggregate_projective_optimizer_budget_control as aggregate  # noqa: E402


def finite(value: Any) -> bool:
    if isinstance(value, dict):
        return all(finite(item) for item in value.values())
    if isinstance(value, list):
        return all(finite(item) for item in value)
    if isinstance(value, float):
        return math.isfinite(value)
    return True


def validate_compact(payload: dict[str, Any]) -> None:
    if payload.get("experiment") != "projective_optimizer_budget_control_aggregate":
        raise ValueError("unexpected compact experiment")
    if payload.get("paper_evidence_eligible") is not True:
        raise ValueError("compact evidence is not release eligible")
    if payload.get("source_family_oracle_used") is not False:
        raise ValueError("source-family oracle flag changed")
    if payload.get("same_s0_and_anchor_tolerances_enforced") is not True:
        raise ValueError("same-S0 invariant flag is missing")
    if len(payload.get("confirmatory_seeds", [])) != 8:
        raise ValueError("compact evidence must contain eight seeds")
    expected = [(optimizer, budget) for optimizer in ("adam", "sgd") for budget in (20, 40, 80, 160, 320)]
    observed = [
        (str(row["optimizer"]), int(row["updates"]))
        for row in payload.get("fixed_update_summary", [])
    ]
    if observed != expected:
        raise ValueError("fixed-update table rows are incomplete or reordered")
    if payload.get("equal_wall_clock_summary", {}).get("optimizer") != "adam":
        raise ValueError("the secondary equal-time optimizer must be Adam")
    if not finite(payload):
        raise FloatingPointError("compact evidence contains NaN or infinity")


def main(argv: list[str] | None = None) -> str:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--compact",
        type=Path,
        default=PACKAGE_ROOT / "evidence" / "projective_optimizer_budget_compact.json",
    )
    parser.add_argument(
        "--table-out",
        type=Path,
        default=PACKAGE_ROOT / "paper" / "tables" / "projective_optimizer_budget.tex",
    )
    cli = parser.parse_args(argv)
    payload = json.loads(cli.compact.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("compact evidence must be a JSON object")
    validate_compact(payload)
    rendered = aggregate.render_table(payload)
    cli.table_out.parent.mkdir(parents=True, exist_ok=True)
    cli.table_out.write_text(rendered, encoding="utf-8", newline="\n")
    print(cli.table_out)
    return rendered


if __name__ == "__main__":
    main()
