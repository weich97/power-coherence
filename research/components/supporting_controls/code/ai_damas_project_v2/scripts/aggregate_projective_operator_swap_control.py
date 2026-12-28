#!/usr/bin/env python
"""Aggregate the operator-swap confirmatory seeds into a compact and a table (both manuscript dirs).

For each operator and anchor weight, the terminal metrics are averaged equally over
the six source families per seed; relative reductions (legacy - PC)/legacy are
summarized seed-wise with a Student-t interval, wins, and the exact sign-flip p.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PACKAGE_ROOT = ROOT.parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import aggregate_projective_anchor_weight_sweep as sweep_aggregate  # noqa: E402
import run_projective_operator_swap_control as runner  # noqa: E402

METRICS = ("objective", "csm_error", "anchor_divergence", "shape_l1", "fp_m20")
RELATIVE_METRICS = ("objective", "csm_error", "shape_l1", "fp_m20")
OPERATOR_LABELS = {"gaussian": "Gaussian", "fourier": "Fourier"}


def terminal_cell_means(result: dict[str, Any], protocol: dict[str, Any]) -> dict[str, dict[str, dict[str, dict[str, float]]]]:
    keys = list(protocol["anchor_weight_keys"])
    sums = {op: {key: {rep: {m: [] for m in METRICS} for rep in runner.REPRESENTATIONS} for key in keys} for op in runner.OPERATORS}
    for stream in result["streams"].values():
        for row in stream["rows"]:
            terminal = row["trajectory"][-1]
            for metric in METRICS:
                sums[str(row["operator"])][row["anchor_weight_key"]][row["representation"]][metric].append(float(terminal[metric]))
    expected = len(protocol["source_families"])
    out: dict[str, Any] = {}
    for op in runner.OPERATORS:
        out[op] = {}
        for key in keys:
            out[op][key] = {}
            for rep in runner.REPRESENTATIONS:
                out[op][key][rep] = {}
                for metric in METRICS:
                    values = sums[op][key][rep][metric]
                    if len(values) != expected:
                        raise ValueError(f"{op}/lambda {key}/{rep}/{metric}: expected {expected} cells, found {len(values)}")
                    out[op][key][rep][metric] = float(np.mean(values))
    return out


def trajectory_means(results: list[dict[str, Any]], protocol: dict[str, Any]) -> dict[str, Any]:
    keys = list(protocol["anchor_weight_keys"])
    updates = int(protocol["comparison_contract"]["updates"])
    curves: dict[str, Any] = {}
    for op in runner.OPERATORS:
        curves[op] = {}
        for key in keys:
            curves[op][key] = {}
            for rep in runner.REPRESENTATIONS:
                collected = {metric: [] for metric in ("objective", "csm_error")}
                for result in results:
                    for stream in result["streams"].values():
                        for row in stream["rows"]:
                            if row["operator"] != op or row["anchor_weight_key"] != key or row["representation"] != rep:
                                continue
                            if len(row["trajectory"]) != updates + 1:
                                raise ValueError("confirmatory rows must record every update")
                            for metric in collected:
                                collected[metric].append([float(p[metric]) for p in row["trajectory"]])
                curves[op][key][rep] = {metric: np.mean(np.asarray(values), axis=0).tolist() for metric, values in collected.items()}
    return curves


def aggregate(protocol: dict[str, Any], protocol_sha: str, lock_sha: str, results: list[dict[str, Any]]) -> dict[str, Any]:
    keys = list(protocol["anchor_weight_keys"])
    per_seed = {op: {key: {rep: {m: [] for m in METRICS} for rep in runner.REPRESENTATIONS} for key in keys} for op in runner.OPERATORS}
    for result in results:
        cells = terminal_cell_means(result, protocol)
        for op in runner.OPERATORS:
            for key in keys:
                for rep in runner.REPRESENTATIONS:
                    for metric in METRICS:
                        per_seed[op][key][rep][metric].append(cells[op][key][rep][metric])
    summary: dict[str, Any] = {}
    for op in runner.OPERATORS:
        summary[op] = {}
        for key in keys:
            block = {"anchor_weight": float(key), "arm_means": {}, "relative_reduction": {}}
            for rep in runner.REPRESENTATIONS:
                block["arm_means"][rep] = {
                    metric: {"mean": float(np.mean(per_seed[op][key][rep][metric])), "per_seed": [float(v) for v in per_seed[op][key][rep][metric]]}
                    for metric in METRICS
                }
            for metric in RELATIVE_METRICS:
                legacy = per_seed[op][key]["legacy"][metric]
                proposed = per_seed[op][key]["power_coherence"][metric]
                if any(value <= 0.0 for value in legacy):
                    block["relative_reduction"][metric] = {"defined": False}
                    continue
                reductions = [(l - p) / l for l, p in zip(legacy, proposed)]
                block["relative_reduction"][metric] = {"defined": True, **sweep_aggregate.seed_summary(reductions)}
            summary[op][key] = block
    origin_diagnostics = {}
    for result in results:
        for name, stream in result["streams"].items():
            origin_diagnostics.setdefault(stream["operator"], []).append(stream["origin_diagnostics"])
    return {
        "schema_version": 1,
        "experiment": runner.EXPERIMENT,
        "paper_evidence_eligible": False,
        "audit_status": "aggregated; independent raw-to-compact audit pending",
        "protocol_sha256": protocol_sha,
        "development_lock_sha256": lock_sha,
        "confirmatory_seeds": [int(result["seed"]) for result in results],
        "operators": list(runner.OPERATORS),
        "anchor_weight_keys": keys,
        "origin": protocol["origin"],
        "estimand": "seed-wise (legacy - power_coherence)/legacy after equal averaging over six families, per operator and anchor weight",
        "summary": summary,
        "origin_diagnostics": {
            op: {
                "floor_fraction_max": max(d["floor_fraction_max"] for d in rows),
                "coherent_share_realized_min": min(d["coherent_share_realized_min"] for d in rows),
                "coherent_share_realized_max": max(d["coherent_share_realized_max"] for d in rows),
            }
            for op, rows in origin_diagnostics.items()
        },
        "trajectories": trajectory_means(results, protocol),
        "input_results": [
            {
                "seed": int(result["seed"]),
                "sha256": result["_sha256"],
                "operator_sha256_by_stream": {name: str(stream["operator_sha256"]) for name, stream in result["streams"].items()},
            }
            for result in results
        ],
    }


def render_table(compact: dict[str, Any]) -> str:
    def fmt_red(block: dict[str, Any]) -> str:
        if not block.get("defined", False):
            return "--"
        low, high = block["ci95_student_t"]
        return f"{100 * block['mean']:+.1f} [{100 * low:+.1f}, {100 * high:+.1f}]"

    lines = [
        f"% protocol {compact['protocol_sha256']}",
        r"\begin{tabular}{llrrrrrrr}",
        r"\toprule",
        r"Operator & $\lambda$ & Conv. & PC & Objective red. [95\% CI] & Wins & CSM red. & Shape-L1 red. & FP-pix red. \\",
        r"\midrule",
    ]
    for op in compact["operators"]:
        for key in compact["anchor_weight_keys"]:
            block = compact["summary"][op][key]
            obj = block["relative_reduction"]["objective"]
            lines.append(
                " & ".join([
                    OPERATOR_LABELS.get(op, op),
                    key,
                    f"{block['arm_means']['legacy']['objective']['mean']:.4f}",
                    f"{block['arm_means']['power_coherence']['objective']['mean']:.4f}",
                    fmt_red(obj),
                    f"{obj['wins']}/8" if obj.get("defined") else "--",
                    fmt_red(block["relative_reduction"]["csm_error"]),
                    fmt_red(block["relative_reduction"]["shape_l1"]),
                    fmt_red(block["relative_reduction"]["fp_m20"]),
                ]) + r" \\"
            )
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=PACKAGE_ROOT / runner.FROZEN_PROTOCOL_PATH)
    cli = parser.parse_args(argv)
    protocol, protocol_sha = runner.load_json_snapshot(cli.protocol)
    runner.validate_protocol(protocol, allow_draft=False)
    paths = runner.canonical_paths(protocol)
    lock, lock_sha = runner.load_json_snapshot(paths["development_lock"])
    if lock.get("protocol_sha256") != protocol_sha or lock.get("status") != "locked_before_confirmatory_results":
        raise ValueError("development lock does not match the protocol")
    results = []
    for seed in protocol["confirmatory_seeds"]:
        path = runner.result_path(protocol, phase="confirm", seed=int(seed))
        result, result_sha = runner.load_json_snapshot(path)
        runner.validate_result(result, protocol, protocol_sha, phase="confirm", seed=int(seed))
        if result["development_lock_sha256"] != lock_sha:
            raise ValueError(f"seed {seed}: confirmatory result used another development lock")
        if result["step_sizes"] != lock["selected_step_size"]:
            raise ValueError(f"seed {seed}: step sizes differ from the lock")
        result["_sha256"] = result_sha
        results.append(result)
    compact = aggregate(protocol, protocol_sha, lock_sha, results)
    if paths["strict_compact"].exists():
        raise FileExistsError(f"refusing to overwrite {paths['strict_compact']}")
    text = json.dumps(compact, indent=2, allow_nan=False) + "\n"
    if any(token in text for token in (":\\", "Users\\")):
        raise ValueError("compact would contain a local path")
    paths["strict_compact"].write_text(text, encoding="utf-8", newline="\n")
    table = render_table(compact)
    for table_path in paths["rendered_tables"]:
        if table_path.exists():
            raise FileExistsError(f"refusing to overwrite {table_path}")
        table_path.parent.mkdir(parents=True, exist_ok=True)
        table_path.write_text(table, encoding="utf-8", newline="\n")
    print(table)
    print(paths["strict_compact"])
    return compact


if __name__ == "__main__":
    main()
