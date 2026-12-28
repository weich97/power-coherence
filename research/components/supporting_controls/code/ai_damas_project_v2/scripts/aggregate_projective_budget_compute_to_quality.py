#!/usr/bin/env python
"""Compute-to-quality restatement of the frozen optimizer-budget trajectories.

The optimizer-budget control stores, for every confirmatory seed, the complete
per-update trajectory of both coordinate systems under Adam and vanilla SGD.
This script re-reads those frozen raw results (hash-bound by the audited compact)
and asks a question the fixed-update table cannot answer directly: how many
updates does the power--coherence trajectory need to reach the common-objective
value that the conventional trajectory attains after the full 320-update budget?

Rule (stated before any number was read): for each seed and optimizer, average
the trajectory over the fixed panel of 24 rows per coordinate system (two
geometries, two initializer origins, six source families); the target is the
conventional panel mean at 320 updates; the crossing update is the smallest
update at which the power--coherence panel mean is at or below the target.  The
reverse crossing (conventional reaching the power--coherence 320-update value)
is reported with the same rule.  The CSM term is treated identically as a
secondary quantity.  Nothing is recomputed from observations, no learning rate
changes, and no seed is excluded; the analysis is descriptive and post hoc.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT.parents[1]
DEFAULT_COMPACT = PACKAGE / "evidence" / "projective_optimizer_budget_compact.json"
DEFAULT_RESULTS_ROOT = ROOT / "outputs" / "projective_optimizer_budget_control_v2" / "confirmatory"
DEFAULT_OUTPUT = PACKAGE / "evidence" / "projective_budget_compute_to_quality_compact.json"
DEFAULT_TABLES = (
    PACKAGE / "paper" / "tables" / "projective_budget_compute_to_quality.tex",
    PACKAGE / "arxiv_report" / "tables" / "projective_budget_compute_to_quality.tex",
)
OPTIMIZERS = ("adam", "sgd")
REPRESENTATIONS = ("legacy", "power_coherence")
METRICS = ("objective", "csm_error")
HORIZON = 320
ROWS_PER_ARM = 24
COMPACT_BUDGETS = (20, 40, 80, 160, 320)
STUDENT_T_975_DF7 = 2.364624251592785


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def panel_mean_curves(result: dict[str, Any]) -> dict[str, dict[str, dict[str, np.ndarray]]]:
    """Average every trajectory metric over the fixed 24-row panel per optimizer and coordinate."""
    collected: dict[tuple[str, str], list[dict[str, np.ndarray]]] = {}
    for stream in result["streams"].values():
        for row in stream["rows"]:
            trajectory = row["trajectory"]
            if len(trajectory) != HORIZON + 1 or [int(p["updates"]) for p in trajectory] != list(range(HORIZON + 1)):
                raise ValueError("trajectory does not cover updates 0..320 exactly once")
            curves = {metric: np.asarray([float(p[metric]) for p in trajectory], dtype=float) for metric in METRICS}
            if not all(np.all(np.isfinite(c)) for c in curves.values()):
                raise ValueError("non-finite trajectory value")
            collected.setdefault((str(row["optimizer"]), str(row["representation"])), []).append(curves)
    output: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    for optimizer in OPTIMIZERS:
        output[optimizer] = {}
        for representation in REPRESENTATIONS:
            rows = collected.get((optimizer, representation), [])
            if len(rows) != ROWS_PER_ARM:
                raise ValueError(f"expected {ROWS_PER_ARM} rows for {optimizer}/{representation}, found {len(rows)}")
            output[optimizer][representation] = {
                metric: np.mean(np.stack([r[metric] for r in rows]), axis=0) for metric in METRICS
            }
    return output


def crossing_update(curve: np.ndarray, target: float) -> int | None:
    hits = np.nonzero(curve <= target)[0]
    return int(hits[0]) if hits.size else None


def analyze_seed(result: dict[str, Any]) -> dict[str, Any]:
    curves = panel_mean_curves(result)
    analysis: dict[str, Any] = {"seed": int(result["seed"]), "optimizers": {}}
    for optimizer in OPTIMIZERS:
        block: dict[str, Any] = {}
        for metric in METRICS:
            conventional = curves[optimizer]["legacy"][metric]
            power_coherence = curves[optimizer]["power_coherence"][metric]
            target = float(conventional[HORIZON])
            forward = crossing_update(power_coherence, target)
            reverse = crossing_update(conventional, float(power_coherence[HORIZON]))
            block[metric] = {
                "conventional_at_320": target,
                "power_coherence_at_320": float(power_coherence[HORIZON]),
                "power_coherence_crossing_update": forward,
                "speedup_320_over_crossing": (HORIZON / forward) if forward else None,
                "conventional_reverse_crossing_update": reverse,
                "panel_mean_at_compact_budgets": {
                    str(b): {"legacy": float(conventional[b]), "power_coherence": float(power_coherence[b])}
                    for b in COMPACT_BUDGETS
                },
            }
        analysis["optimizers"][optimizer] = block
    return analysis


def check_against_compact(per_seed: list[dict[str, Any]], compact: dict[str, Any], tolerance: float = 1e-9) -> float:
    """The panel means at the compact budgets must reproduce the audited per-seed objectives."""
    lookup = {
        (int(e["seed"]), str(e["optimizer"]), int(e["updates"])): e for e in compact["fixed_update_per_seed"]
    }
    worst = 0.0
    for analysis in per_seed:
        for optimizer in OPTIMIZERS:
            for budget in COMPACT_BUDGETS:
                entry = lookup[(analysis["seed"], optimizer, budget)]
                mine = analysis["optimizers"][optimizer]["objective"]["panel_mean_at_compact_budgets"][str(budget)]
                worst = max(
                    worst,
                    abs(mine["legacy"] - float(entry["legacy_objective"])),
                    abs(mine["power_coherence"] - float(entry["power_coherence_objective"])),
                )
    if worst > tolerance:
        raise ValueError(f"panel means disagree with the audited compact by {worst:.3e}")
    return worst


def _mean_ci(values: list[float]) -> dict[str, Any]:
    n = len(values)
    mean = statistics.fmean(values)
    if n < 2:
        return {"mean": mean, "ci95_student_t": [mean, mean], "n": n}
    half = STUDENT_T_975_DF7 * statistics.stdev(values) / math.sqrt(n) if n == 8 else float("nan")
    return {"mean": mean, "ci95_student_t": [mean - half, mean + half], "n": n}


def summarize(per_seed: list[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for optimizer in OPTIMIZERS:
        summary[optimizer] = {}
        for metric in METRICS:
            blocks = [a["optimizers"][optimizer][metric] for a in per_seed]
            crossings = [b["power_coherence_crossing_update"] for b in blocks]
            reached = [c for c in crossings if c is not None]
            reverse = [b["conventional_reverse_crossing_update"] for b in blocks]
            entry: dict[str, Any] = {
                "seeds": [a["seed"] for a in per_seed],
                "power_coherence_crossing_update_by_seed": crossings,
                "seeds_reaching_target": len(reached),
                "reverse_crossing_update_by_seed": reverse,
                "seeds_where_conventional_reaches_power_coherence_320": sum(r is not None for r in reverse),
                "conventional_at_320_mean": statistics.fmean(b["conventional_at_320"] for b in blocks),
                "power_coherence_at_320_mean": statistics.fmean(b["power_coherence_at_320"] for b in blocks),
            }
            if reached:
                entry["crossing_update_median"] = statistics.median(reached)
                entry["crossing_update_min"] = min(reached)
                entry["crossing_update_max"] = max(reached)
            if len(reached) == len(blocks):
                entry["speedup_320_over_crossing"] = _mean_ci([HORIZON / c for c in reached])
                entry["largest_budget_at_which_every_seed_has_crossed"] = max(reached)
            summary[optimizer][metric] = entry
    return summary


def _fmt_crossing(entry: dict[str, Any]) -> str:
    if entry["seeds_reaching_target"] == 0:
        return "not reached"
    text = f"{entry['crossing_update_median']:g} [{entry['crossing_update_min']}, {entry['crossing_update_max']}]"
    return text


def render_table(summary: dict[str, Any]) -> str:
    labels = {"objective": "Common objective", "csm_error": "CSM term"}
    optimizer_labels = {"adam": "Adam", "sgd": "SGD"}
    lines = [
        r"\begin{tabular}{llrrrr}",
        r"\toprule",
        r"Optimizer & Quantity & Conv.\ at 320 & PC update reaching it & Seeds & Speed-up $320/t^\star$ \\",
        r" & & (mean) & median [min, max] & reaching & mean (95\% CI) \\",
        r"\midrule",
    ]
    for optimizer in OPTIMIZERS:
        for metric in METRICS:
            entry = summary[optimizer][metric]
            speed = entry.get("speedup_320_over_crossing")
            speed_text = (
                f"{speed['mean']:.2f} ({speed['ci95_student_t'][0]:.2f}--{speed['ci95_student_t'][1]:.2f})"
                if speed
                else "--"
            )
            lines.append(
                f"{optimizer_labels[optimizer]} & {labels[metric]} & {entry['conventional_at_320_mean']:.4f} & "
                f"{_fmt_crossing(entry)} & {entry['seeds_reaching_target']}/{len(entry['seeds'])} & {speed_text} \\\\"
            )
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compact", type=Path, default=DEFAULT_COMPACT)
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--tables", type=Path, nargs="*", default=list(DEFAULT_TABLES))
    args = parser.parse_args(argv)

    compact = json.loads(args.compact.read_text(encoding="utf-8"))
    bound = {int(e["seed"]): e for e in compact["input_results"]}
    if sorted(bound) != sorted(int(s) for s in compact["confirmatory_seeds"]):
        raise ValueError("compact input_results do not cover the confirmatory seeds")
    per_seed = []
    inputs = []
    for seed in sorted(bound):
        path = args.results_root / f"seed_{seed}" / "result.json"
        digest = sha256_file(path)
        if digest != bound[seed]["sha256"]:
            raise ValueError(f"raw result for seed {seed} does not match the audited compact")
        result = json.loads(path.read_text(encoding="utf-8"))
        if int(result["seed"]) != seed or result.get("protocol_sha256") != compact["protocol_sha256"]:
            raise ValueError(f"raw result for seed {seed} is not bound to the compact protocol")
        per_seed.append(analyze_seed(result))
        inputs.append({"seed": seed, "sha256": digest, "bytes": path.stat().st_size})
    worst = check_against_compact(per_seed, compact)
    summary = summarize(per_seed)
    payload = {
        "schema_version": 1,
        "experiment": "projective_optimizer_budget_compute_to_quality",
        "role": "descriptive post-hoc restatement of the frozen optimizer-budget trajectories; not a predeclared endpoint",
        "rule": (
            "per seed and optimizer, average each trajectory metric over the 24-row panel per coordinate system; "
            "target = conventional panel mean at 320 updates; crossing update = smallest update at which the "
            "power--coherence panel mean is at or below the target; reverse crossing uses the same rule with the "
            "roles exchanged; no learning-rate change, no recomputation from observations, no seed excluded"
        ),
        "source_compact": {"path": args.compact.relative_to(PACKAGE).as_posix(), "sha256": sha256_file(args.compact)},
        "source_protocol_sha256": compact["protocol_sha256"],
        "optimizer_step_sizes": compact["optimizer_step_sizes"],
        "input_results": inputs,
        "panel_rows_per_arm": ROWS_PER_ARM,
        "horizon_updates": HORIZON,
        "maximum_panel_mean_discrepancy_vs_compact": worst,
        "per_seed": per_seed,
        "summary": summary,
    }
    args.output.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    table = render_table(summary)
    for path in args.tables:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(table, encoding="utf-8")
    for optimizer in OPTIMIZERS:
        for metric in METRICS:
            e = summary[optimizer][metric]
            print(optimizer, metric, "crossings", e["power_coherence_crossing_update_by_seed"], "reverse", e["reverse_crossing_update_by_seed"])
    return payload


if __name__ == "__main__":
    main()
