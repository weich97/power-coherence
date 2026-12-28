#!/usr/bin/env python
"""Aggregate the anchor-weight sweep into a strict compact, a LaTeX table, and curves.

Inference is seed-wise: for each anchor weight, every confirmatory seed contributes one
value per metric after equal averaging over initializer origins, geometries, and source
families.  Relative reductions are (legacy - power_coherence)/legacy with two-sided
Student-t intervals and exact sign-flip p values over the eight seeds.  Trajectory means
and displacement diagnostics are descriptive.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
PACKAGE_ROOT = ROOT.parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import run_projective_anchor_weight_sweep as runner  # noqa: E402


METRICS = ("objective", "csm_error", "anchor_divergence", "anchor_term", "shape_l1", "fp_m20")
RELATIVE_METRICS = ("objective", "csm_error", "anchor_divergence", "shape_l1", "fp_m20")
T_CRITICAL_8 = 2.364624251592785  # two-sided 95%, seven degrees of freedom
PUBLISHED_PRIMARY = {"mean": 0.2582583052957153, "ci95": [0.23307456831876097, 0.28344204227266967]}
PUBLISHED_BUDGET_REPLAY = {"mean": 0.258, "ci95": [0.234, 0.282]}


def exact_sign_flip_p(differences: list[float]) -> float:
    values = np.asarray(differences, dtype=float)
    n = values.size
    observed = abs(float(values.sum()))
    count = 0
    for signs in product((-1.0, 1.0), repeat=n):
        if abs(float(np.dot(values, signs))) >= observed - 1e-15:
            count += 1
    return count / float(2**n)


def seed_summary(values: list[float]) -> dict[str, Any]:
    if len(values) != 8:
        raise ValueError("seed-level inference requires eight seeds")
    mean = statistics.fmean(values)
    sd = statistics.stdev(values)
    half = T_CRITICAL_8 * sd / math.sqrt(len(values))
    return {
        "per_seed": [float(value) for value in values],
        "mean": float(mean),
        "ci95_student_t": [float(mean - half), float(mean + half)],
        "wins": int(sum(1 for value in values if value > 0.0)),
        "exact_two_sided_sign_flip_p": float(exact_sign_flip_p(values)),
    }


def terminal_cell_means(result: dict[str, Any], protocol: dict[str, Any]) -> dict[str, dict[str, dict[str, float]]]:
    """Mean terminal metrics per anchor key and representation, equal over origin/stream/family."""
    keys = list(protocol["anchor_weight_keys"])
    sums = {key: {rep: {metric: [] for metric in METRICS} for rep in runner.REPRESENTATIONS} for key in keys}
    for stream in result["streams"].values():
        for row in stream["rows"]:
            terminal = row["trajectory"][-1]
            for metric in METRICS:
                sums[row["anchor_weight_key"]][row["representation"]][metric].append(float(terminal[metric]))
    expected = len(protocol["confirmatory_streams"]) * len(runner.ORIGINS) * len(protocol["source_families"])
    out: dict[str, dict[str, dict[str, float]]] = {}
    for key in keys:
        out[key] = {}
        for rep in runner.REPRESENTATIONS:
            out[key][rep] = {}
            for metric in METRICS:
                values = sums[key][rep][metric]
                if len(values) != expected:
                    raise ValueError(f"lambda {key}/{rep}/{metric}: expected {expected} cells, found {len(values)}")
                out[key][rep][metric] = float(np.mean(values))
    return out


def trajectory_means(results: list[dict[str, Any]], protocol: dict[str, Any]) -> dict[str, Any]:
    keys = list(protocol["anchor_weight_keys"])
    updates = int(protocol["comparison_contract"]["updates"])
    curves = {
        key: {
            rep: {metric: np.zeros(updates + 1) for metric in ("objective", "csm_error", "anchor_divergence")}
            for rep in runner.REPRESENTATIONS
        }
        for key in keys
    }
    counts = {key: {rep: 0 for rep in runner.REPRESENTATIONS} for key in keys}
    displacement = {
        key: {
            rep: {str(update): {"covariance_displacement_fro": [], "map_displacement_l1": []} for update in runner.DISPLACEMENT_UPDATES}
            for rep in runner.REPRESENTATIONS
        }
        for key in keys
    }
    one_step = {key: {rep: {"delta_csm_error": [], "delta_anchor_divergence": []} for rep in runner.REPRESENTATIONS} for key in keys}
    for result in results:
        for stream in result["streams"].values():
            for row in stream["rows"]:
                key, rep = row["anchor_weight_key"], row["representation"]
                trajectory = row["trajectory"]
                if len(trajectory) != updates + 1:
                    raise ValueError("confirmatory trajectory is not recorded at every update")
                for endpoint in trajectory:
                    step = int(endpoint["updates"])
                    for metric in ("objective", "csm_error", "anchor_divergence"):
                        curves[key][rep][metric][step] += float(endpoint[metric])
                    if step in runner.DISPLACEMENT_UPDATES:
                        for field in ("covariance_displacement_fro", "map_displacement_l1"):
                            displacement[key][rep][str(step)][field].append(float(endpoint[field]))
                counts[key][rep] += 1
                one_step[key][rep]["delta_csm_error"].append(float(trajectory[1]["csm_error"]) - float(trajectory[0]["csm_error"]))
                one_step[key][rep]["delta_anchor_divergence"].append(
                    float(trajectory[1]["anchor_divergence"]) - float(trajectory[0]["anchor_divergence"])
                )
    payload: dict[str, Any] = {}
    for key in keys:
        payload[key] = {}
        for rep in runner.REPRESENTATIONS:
            count = counts[key][rep]
            if count == 0:
                raise ValueError(f"no trajectories for lambda {key}/{rep}")
            payload[key][rep] = {
                "trajectory_count": count,
                "mean_curves": {metric: (curves[key][rep][metric] / count).tolist() for metric in curves[key][rep]},
                "mean_displacement": {
                    step: {field: float(np.mean(values)) for field, values in fields.items()}
                    for step, fields in displacement[key][rep].items()
                },
                "one_step_mean": {field: float(np.mean(values)) for field, values in one_step[key][rep].items()},
            }
    return payload


def aggregate(protocol: dict[str, Any], protocol_sha: str, lock_sha: str, results: list[dict[str, Any]]) -> dict[str, Any]:
    keys = list(protocol["anchor_weight_keys"])
    per_seed = {key: {rep: {metric: [] for metric in METRICS} for rep in runner.REPRESENTATIONS} for key in keys}
    for result in results:
        cells = terminal_cell_means(result, protocol)
        for key in keys:
            for rep in runner.REPRESENTATIONS:
                for metric in METRICS:
                    per_seed[key][rep][metric].append(cells[key][rep][metric])
    summary: dict[str, Any] = {}
    for key in keys:
        summary[key] = {"anchor_weight": float(key), "arm_means": {}, "relative_reduction": {}}
        for rep in runner.REPRESENTATIONS:
            summary[key]["arm_means"][rep] = {
                metric: {"mean": float(np.mean(per_seed[key][rep][metric])), "per_seed": [float(v) for v in per_seed[key][rep][metric]]}
                for metric in METRICS
            }
        for metric in RELATIVE_METRICS:
            legacy = per_seed[key]["legacy"][metric]
            proposed = per_seed[key]["power_coherence"][metric]
            if any(value <= 0.0 for value in legacy):
                summary[key]["relative_reduction"][metric] = {"defined": False}
                continue
            reductions = [(l - p) / l for l, p in zip(legacy, proposed)]
            summary[key]["relative_reduction"][metric] = {"defined": True, **seed_summary(reductions)}
    replication = summary["0.05"]["relative_reduction"]["objective"]
    return {
        "schema_version": 1,
        "experiment": runner.EXPERIMENT,
        "paper_evidence_eligible": False,
        "audit_status": "aggregated; independent raw-to-compact audit pending",
        "protocol_sha256": protocol_sha,
        "development_lock_sha256": lock_sha,
        "confirmatory_seeds": [int(result["seed"]) for result in results],
        "anchor_weight_keys": keys,
        "estimand": (
            "seed-wise (legacy - power_coherence)/legacy after equal averaging over two origins, "
            "two geometries and six families, per anchor weight"
        ),
        "summary": summary,
        "replication_of_published_lambda_0_05": {
            "fresh_stream_estimate": {"mean": replication["mean"], "ci95_student_t": replication["ci95_student_t"]},
            "published_primary": PUBLISHED_PRIMARY,
            "published_budget_replay": PUBLISHED_BUDGET_REPLAY,
            "interpretation": "descriptive fresh-stream replication; not pooled",
        },
        "trajectories": trajectory_means(results, protocol),
        "input_results": [
            {
                "seed": int(result["seed"]),
                "sha256": result["_sha256"],
                "trained_state_cache_sha256": result["trained_state_cache"]["sha256"],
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
        f"% source_compact_sha256 filled by the release step; protocol {compact['protocol_sha256']}",
        r"\begin{tabular}{rrrrrrrr}",
        r"\toprule",
        r"$\lambda$ & Conv. & PC & Objective red. [95\% CI] & Wins & CSM red. & Shape-L1 red. & FP-pix red. \\",
        r"\midrule",
    ]
    for key in compact["anchor_weight_keys"]:
        block = compact["summary"][key]
        obj = block["relative_reduction"]["objective"]
        lines.append(
            " & ".join(
                [
                    key,
                    f"{block['arm_means']['legacy']['objective']['mean']:.5f}",
                    f"{block['arm_means']['power_coherence']['objective']['mean']:.5f}",
                    fmt_red(obj),
                    f"{obj['wins']}/8" if obj.get("defined") else "--",
                    fmt_red(block["relative_reduction"]["csm_error"]),
                    fmt_red(block["relative_reduction"]["shape_l1"]),
                    fmt_red(block["relative_reduction"]["fp_m20"]),
                ]
            )
            + r" \\"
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
        for key in protocol["anchor_weight_keys"]:
            for rep in runner.REPRESENTATIONS:
                if result["step_sizes"][key][rep] != [float(lock["selected_step_size"][key][rep])]:
                    raise ValueError(f"seed {seed}: step size differs from the lock")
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
        table_path.write_text(table, encoding="utf-8", newline="\n")
    print(table)
    print(paths["strict_compact"])
    return compact


if __name__ == "__main__":
    main()
