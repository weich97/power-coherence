#!/usr/bin/env python
"""Per-family breakdown of the classical-baseline results (aggregate-only post-processing).

Reads the eight frozen ``result.json`` files of the classical-baseline run, verifies their
protocol binding, and reports eight-seed means per source family (pooled over the circular
and spiral streams) for shape-L1, FP-pix, and the best-scaled CSM residual.  When the
frozen same-S0 compact carries per-family terminal means for the learned arms, they are
quoted for reference.  Writes one compact JSON and one LaTeX table into both manuscripts.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
PACKAGE_ROOT = ROOT.parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import run_classical_baseline_same_s0_streams as runner  # noqa: E402

FAMILY_LABELS = {
    "point": "Point",
    "line": "Line",
    "arc": "Arc",
    "coherent_line": "Coh. line",
    "coherent_arc": "Coh. arc",
    "turbine_blade": "Blade mix",
}
METRICS = ("shape_l1", "fp_m20", "csm_rel_error")
OUTPUT_COMPACT = PACKAGE_ROOT / "evidence" / "classical_baselines_same_s0_streams_by_family.json"
OUTPUT_TABLES = (
    PACKAGE_ROOT / "paper" / "tables" / "classical_baselines_same_s0_by_family.tex",
    PACKAGE_ROOT / "arxiv_report" / "tables" / "classical_baselines_same_s0_by_family.tex",
)


SAME_S0_RESULTS_ROOT = ROOT / "outputs" / "projective_parameterization_control" / "confirmatory"
LEARNED_METRIC_MAP = {"shape_l1": "shape_l1", "fp_m20": "fp_m20", "csm_rel_error": "csm_error"}


def learned_by_family(protocol: dict[str, Any]) -> dict[str, Any] | None:
    """Per-family terminal means of the two same-S0 arms from their frozen raw results.

    Each raw result stores one row per (origin, representation, locked step size, family)
    with batch-mean terminal metrics; the rows are averaged equally over the two origins and
    two streams within a seed and then over the eight seeds.  Returns None when the raw
    results are not present locally.
    """
    binding = protocol["same_s0_stream_binding"]
    expected_sha = str(binding["protocol_sha256"])
    seeds = [int(value) for value in protocol["confirmatory_seeds"]]
    paths = [SAME_S0_RESULTS_ROOT / f"seed_{seed}" / "result.json" for seed in seeds]
    if not all(path.is_file() for path in paths):
        return None
    per_seed: dict[str, dict[str, dict[str, list[float]]]] = {"legacy": {}, "power_coherence": {}}
    for seed, path in zip(seeds, paths):
        result = runner.load_json_snapshot(path)[0]
        if result.get("protocol_sha256") != expected_sha or int(result.get("seed", -1)) != seed:
            raise ValueError(f"same-S0 raw result {path.name} is not bound to the frozen same-S0 protocol")
        collected: dict[str, dict[str, dict[str, list[float]]]] = {"legacy": {}, "power_coherence": {}}
        for stream in result["streams"].values():
            for origin in stream["arms"].values():
                for representation in ("legacy", "power_coherence"):
                    by_step = origin[representation]
                    if len(by_step) != 1:
                        raise ValueError("confirmatory arm must carry exactly one locked step size")
                    for row in next(iter(by_step.values())):
                        family = str(row["case"])
                        for metric, source in LEARNED_METRIC_MAP.items():
                            collected[representation].setdefault(family, {}).setdefault(metric, []).append(float(row[source]))
        for representation, families in collected.items():
            for family, metrics in families.items():
                for metric, values in metrics.items():
                    if len(values) != 4:
                        raise ValueError("expected two origins times two streams per family")
                    per_seed[representation].setdefault(family, {}).setdefault(metric, []).append(statistics.fmean(values))
    out: dict[str, Any] = {}
    for representation, families in per_seed.items():
        out[representation] = {}
        for family, metrics in families.items():
            out[representation][family] = {}
            for metric, values in metrics.items():
                if len(values) != len(seeds):
                    raise ValueError("learned per-family seed count mismatch")
                out[representation][family][metric] = statistics.fmean(values)
    out["source"] = {
        "results_root": "code/ai_damas_project_v2/outputs/projective_parameterization_control/confirmatory",
        "protocol_sha256": expected_sha,
        "note": "eight-seed means over both origins and both streams of the frozen same-S0 raw results; identical observations by construction",
    }
    return out


def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=PACKAGE_ROOT / runner.FROZEN_PROTOCOL_PATH)
    cli = parser.parse_args(argv)
    protocol, protocol_sha = runner.load_json_snapshot(cli.protocol)
    runner.validate_protocol(protocol, allow_draft=False)
    families = list(protocol["source_families"])
    per_seed = {family: {method: {metric: [] for metric in METRICS} for method in runner.METHODS} for family in families}
    inputs = []
    for seed in protocol["confirmatory_seeds"]:
        path = runner.result_path(protocol, int(seed))
        result, result_sha = runner.load_json_snapshot(path)
        runner.validate_result(result, protocol, protocol_sha, int(seed))
        inputs.append({"seed": int(seed), "sha256": result_sha})
        for family_index, family in enumerate(families):
            for method in runner.METHODS:
                for metric in METRICS:
                    stream_means = []
                    for stream in result["streams"].values():
                        block = stream["families"][family_index]
                        if block["case"] != family:
                            raise ValueError("family order mismatch")
                        stream_means.append(statistics.fmean(block["per_method"][method][metric]))
                    per_seed[family][method][metric].append(statistics.fmean(stream_means))
    summary = {
        family: {
            method: {metric: runner.seed_ci(per_seed[family][method][metric]) for metric in METRICS}
            for method in runner.METHODS
        }
        for family in families
    }
    learned = learned_by_family(protocol)
    compact = {
        "schema_version": 1,
        "experiment": runner.EXPERIMENT + "_by_family",
        "paper_evidence_eligible": False,
        "audit_status": "aggregated; independent raw-to-compact audit pending",
        "protocol_sha256": protocol_sha,
        "estimand": "eight-seed means per source family after equal averaging over the circular and spiral streams; 95% Student-t intervals over seeds",
        "summary": summary,
        "learned_same_s0_reference_by_family": learned,
        "input_results": inputs,
    }
    text = json.dumps(compact, indent=2, allow_nan=False) + "\n"
    if any(token in text for token in (":\\", "Users\\")):
        raise ValueError("compact would contain a local path")
    if OUTPUT_COMPACT.exists():
        raise FileExistsError(OUTPUT_COMPACT)
    OUTPUT_COMPACT.write_text(text, encoding="utf-8", newline="\n")
    lines = [
        f"% protocol_sha256 {protocol_sha}",
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{l" + "rr" * len(families) + "}",
        r"\toprule",
        "Method & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{FAMILY_LABELS[f]}}}" for f in families) + r" \\",
        " ".join(f"\\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(families))),
        " & " + " & ".join("Shape & CSM" for _ in families) + r" \\",
        r"\midrule",
    ]
    for method in runner.METHODS:
        cells = []
        for family in families:
            block = summary[family][method]
            cells += [f"{block['shape_l1']['mean']:.3f}", f"{block['csm_rel_error']['mean']:.3f}"]
        lines.append(f"{method} & " + " & ".join(cells) + r" \\")
    if learned:
        lines.append(r"\midrule")
        for representation, label in (("legacy", "Conventional, learned init."), ("power_coherence", "Power--coherence, learned init.")):
            cells = []
            for family in families:
                block = learned[representation].get(family) if isinstance(learned.get(representation), dict) else None
                cells += [f"{block['shape_l1']:.3f}" if block else "--", f"{block['csm_rel_error']:.3f}" if block else "--"]
            lines.append(f"{label} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    table = "\n".join(lines) + "\n"
    for path in OUTPUT_TABLES:
        if path.exists():
            raise FileExistsError(path)
        path.write_text(table, encoding="utf-8", newline="\n")
    print(table)
    print(OUTPUT_COMPACT)
    return compact


if __name__ == "__main__":
    main()
