#!/usr/bin/env python
"""Classical baselines on the exact same-S0 confirmatory observation streams.

The frozen same-S0 coordinate comparison (Table 1) evaluated two learned-initialized
covariance refiners on fresh circular and spiral streams but never reported the
classical methods whose budgets Appendix E already fixes.  This runner regenerates
those observations with the identical generator (``fixed_eval_batches`` with the same
seed, shift, and per-case count) and evaluates BF, BF-DR, DAMAS-PGD, CLEAN-SC,
Sparse-CF, SBL-CF, LowRank-CF, and Gridless-CF with the stated budgets, recording
shape-L1, FP-pix at -20 dB, best-scaled CSM residual, and single-thread runtime for
every observation.  Model assumptions, capacities, and budgets are stored with the
results so the table can disclose them.

Subcommands: ``freeze`` (candidate -> frozen protocol, refusing when results exist),
``run --seed N`` (one confirmatory seed), and ``aggregate`` (seed-wise summary, compact,
LaTeX table).  No learned model is trained or evaluated here; the learned same-S0 arms
are quoted from their frozen compact by the aggregator for reference only.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
PACKAGE_ROOT = ROOT.parents[1]
SRC = ROOT / "src"
SCRIPTS = ROOT / "scripts"
for search_path in (SRC, SCRIPTS):
    if str(search_path) not in sys.path:
        sys.path.insert(0, str(search_path))

import run_projective_parameterization_control as base  # noqa: E402
import train_submission_synthetic_benchmark as benchmark  # noqa: E402
from aero_loc_ml.forward import (  # noqa: E402
    ForwardModelConfig,
    clean_sc,
    damas_projected_gradient,
    gridless_covariance_fit,
    sparse_bayesian_covariance_fit,
    sparse_covariance_fit,
)
from aero_loc_ml.measured_csm_fit import csm_from_low_rank, fit_low_rank_csm  # noqa: E402
from aero_loc_ml.training import dynamic_range_false_positive_rate  # noqa: E402


EXPERIMENT = "classical_baselines_same_s0_streams_v1"
CANDIDATE_PROTOCOL_PATH = "evidence/classical_baseline_same_s0_streams_protocol_candidate.json"
FROZEN_PROTOCOL_PATH = "evidence/classical_baseline_same_s0_streams_protocol.json"
METHODS = ("BF", "BF-DR", "DAMAS-PGD", "CLEAN-SC", "Sparse-CF", "SBL-CF", "LowRank-CF", "Gridless-CF")
METRICS = ("shape_l1", "fp_m20", "csm_rel_error", "runtime_seconds")
IMPLEMENTATION_PATHS = (
    "code/ai_damas_project_v2/scripts/run_classical_baseline_same_s0_streams.py",
    "code/ai_damas_project_v2/scripts/run_projective_parameterization_control.py",
    "code/ai_damas_project_v2/scripts/run_power_coherence_smoke.py",
    "code/ai_damas_project_v2/scripts/train_submission_synthetic_benchmark.py",
    "code/ai_damas_project_v2/src/aero_loc_ml/forward.py",
    "code/ai_damas_project_v2/src/aero_loc_ml/measured_csm_fit.py",
    "code/ai_damas_project_v2/src/aero_loc_ml/geometry.py",
    "code/ai_damas_project_v2/src/aero_loc_ml/sources.py",
    "code/ai_damas_project_v2/src/aero_loc_ml/training.py",
    "code/ai_damas_project_v2/tests/test_classical_baseline_same_s0_streams.py",
)
T_CRITICAL_8 = 2.364624251592785


def sha256_file(path: Path, hash_mode: str = "raw_v1") -> str:
    return base.sha256_file(path, hash_mode)


def load_json_snapshot(path: Path) -> tuple[dict[str, Any], str]:
    return base.load_json_snapshot(path)


def _package_relative(value: Any, label: str) -> Path:
    relative = Path(str(value))
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"{label} must be package-relative")
    return PACKAGE_ROOT / relative


def canonical_paths(protocol: dict[str, Any]) -> dict[str, Any]:
    contract = protocol["output_contract"]
    root = _package_relative(contract["root"], "output root")
    return {
        "root": root,
        "results_root": root / "confirmatory",
        "strict_compact": _package_relative(contract["strict_compact"], "strict compact"),
        "rendered_tables": [_package_relative(item, "rendered table") for item in contract["rendered_tables"]],
    }


def result_path(protocol: dict[str, Any], seed: int) -> Path:
    return canonical_paths(protocol)["results_root"] / f"seed_{int(seed)}" / "result.json"


def implementation_manifest() -> list[dict[str, str]]:
    return [
        {"path": relative, "hash_mode": "text_lf_v1", "sha256": sha256_file(PACKAGE_ROOT / relative, "text_lf_v1")}
        for relative in IMPLEMENTATION_PATHS
    ]


def validate_protocol(protocol: dict[str, Any], *, allow_draft: bool) -> None:
    statuses = {"draft_unexecuted", "frozen_before_results"} if allow_draft else {"frozen_before_results"}
    if protocol.get("status") not in statuses:
        raise ValueError(f"invalid protocol status: {protocol.get('status')}")
    if protocol.get("experiment") != EXPERIMENT:
        raise ValueError("protocol experiment mismatch")
    if protocol.get("paper_evidence_eligible") is not False:
        raise ValueError("results remain ineligible until aggregation and audit complete")
    if protocol.get("source_family_oracle_used") is not False:
        raise ValueError("source-family conditioning is forbidden")
    if list(protocol["methods"]) != list(METHODS):
        raise ValueError("method list changed")
    if protocol["source_families"] != list(base.engine.benchmark.CASES):
        raise ValueError("source-family set changed")
    seeds = [int(value) for value in protocol["confirmatory_seeds"]]
    if len(seeds) != 8 or len(set(seeds)) != 8:
        raise ValueError("eight unique confirmatory seeds are required")
    streams = list(protocol["confirmatory_streams"])
    if len(streams) != 2 or {s["geometry"] for s in streams} != {"circular", "spiral"}:
        raise ValueError("streams must be one circular and one spiral stream")
    binding = protocol["same_s0_stream_binding"]
    source_protocol = load_json_snapshot(_package_relative(binding["protocol_path"], "same-S0 protocol"))[0]
    if sha256_file(_package_relative(binding["protocol_path"], "same-S0 protocol")) != binding["protocol_sha256"]:
        raise ValueError("bound same-S0 protocol changed")
    expected = {
        (str(s["name"]), str(s["geometry"]), int(s["eval_seed_shift"]), int(s["eval_per_case"]))
        for s in source_protocol["confirmatory_streams"]
    }
    observed = {
        (str(s["name"]), str(s["geometry"]), int(s["eval_seed_shift"]), int(s["eval_per_case"]))
        for s in streams
    }
    if expected != observed:
        raise ValueError("streams do not reproduce the same-S0 confirmatory streams")
    if seeds != [int(v) for v in source_protocol["seeds"]]:
        raise ValueError("seeds do not reproduce the same-S0 confirmatory seeds")
    if protocol["training_config"] != source_protocol["training_config"]:
        raise ValueError("geometry/simulator configuration differs from the same-S0 protocol")
    budgets = protocol["baseline_budgets"]
    required = {
        "DAMAS-PGD": {"iterations", "fista"},
        "CLEAN-SC": {"iterations", "loop_gain"},
        "Sparse-CF": {"iterations", "sparsity", "off_diagonal"},
        "SBL-CF": {"iterations", "outer_iterations", "sparsity", "reweight_eps", "off_diagonal"},
        "LowRank-CF": {"rank", "steps", "learning_rate", "sparsity", "tv"},
        "Gridless-CF": {"sources", "steps", "learning_rate", "splat_sigma", "off_diagonal", "sparsity"},
    }
    for method, keys in required.items():
        if set(budgets[method]) != keys:
            raise ValueError(f"budget fields for {method} changed")
    if set(protocol["model_assumptions"]) != set(METHODS):
        raise ValueError("model assumptions must cover every method")
    if int(protocol["torch_num_threads"]) < 1:
        raise ValueError("torch_num_threads must be positive")
    canonical_paths(protocol)
    manifest = protocol.get("implementation_files", [])
    if protocol["status"] == "frozen_before_results":
        if {str(item["path"]) for item in manifest} != set(IMPLEMENTATION_PATHS):
            raise ValueError("implementation manifest path set changed")
    for item in manifest:
        path = _package_relative(item["path"], "implementation path")
        if not path.is_file():
            raise FileNotFoundError(path)
        if sha256_file(path, str(item.get("hash_mode", "raw_v1"))) != str(item["sha256"]):
            raise ValueError(f"implementation hash mismatch: {path}")


def _tensor_digest(*tensors: torch.Tensor) -> str:
    digest = hashlib.sha256()
    for tensor in tensors:
        value = tensor.detach().cpu().contiguous()
        digest.update(str(value.dtype).encode("ascii"))
        digest.update(json.dumps(list(value.shape), separators=(",", ":")).encode("ascii"))
        digest.update(value.numpy().tobytes(order="C"))
    return digest.hexdigest()


def _per_observation_metrics(maps: torch.Tensor, targets: torch.Tensor) -> tuple[list[float], list[float]]:
    maps_n = benchmark.positive_sum_normalize(maps)
    targets_n = benchmark.positive_sum_normalize(targets)
    shape = torch.sum(torch.abs(maps_n - targets_n), dim=-1)
    fp = [
        float(dynamic_range_false_positive_rate(maps_n[i : i + 1], targets_n[i : i + 1], threshold_db=-20.0))
        for i in range(maps_n.shape[0])
    ]
    return [float(value) for value in shape], fp


def evaluate_batch(
    protocol: dict[str, Any], args, grid, case_index: int, case: str, batch: dict[str, Any]
) -> dict[str, Any]:
    budgets = protocol["baseline_budgets"]
    Cs, Hs = batch["Cs"], batch["Hs"]
    count = int(Cs.shape[0])
    maps: dict[str, torch.Tensor] = {}
    runtime: dict[str, list[float]] = {}
    csm: dict[str, list[float]] = {}

    def timed(method: str, function, per_observation: bool = True):
        values = []
        times = []
        for i in range(count):
            started = time.perf_counter()
            values.append(function(i))
            times.append(time.perf_counter() - started)
        runtime[method] = times
        return values

    maps["BF"] = batch["bf"].clone()
    runtime["BF"] = [0.0] * count
    maps["BF-DR"] = batch["bf_dr"].clone()
    runtime["BF-DR"] = [0.0] * count
    damas = budgets["DAMAS-PGD"]
    maps["DAMAS-PGD"] = torch.stack(
        timed(
            "DAMAS-PGD",
            lambda i: damas_projected_gradient(
                batch["bf"][i], batch["Ps"][i], n_iter=int(damas["iterations"]), use_fista=bool(damas["fista"])
            ),
        )
    )
    clean = budgets["CLEAN-SC"]
    maps["CLEAN-SC"] = torch.stack(
        timed(
            "CLEAN-SC",
            lambda i: clean_sc(Cs[i], Hs[i], n_iter=int(clean["iterations"]), loop_gain=float(clean["loop_gain"])),
        )
    )
    sparse = budgets["Sparse-CF"]
    maps["Sparse-CF"] = torch.stack(
        timed(
            "Sparse-CF",
            lambda i: sparse_covariance_fit(
                Cs[i],
                Hs[i],
                n_iter=int(sparse["iterations"]),
                sparsity=float(sparse["sparsity"]),
                off_diagonal=bool(sparse["off_diagonal"]),
            ),
        )
    )
    sbl = budgets["SBL-CF"]
    maps["SBL-CF"] = torch.stack(
        timed(
            "SBL-CF",
            lambda i: sparse_bayesian_covariance_fit(
                Cs[i],
                Hs[i],
                n_iter=int(sbl["iterations"]),
                outer_iter=int(sbl["outer_iterations"]),
                sparsity=float(sbl["sparsity"]),
                reweight_eps=float(sbl["reweight_eps"]),
                off_diagonal=bool(sbl["off_diagonal"]),
            ),
        )
    )
    lowrank = budgets["LowRank-CF"]
    lowrank_fits = timed(
        "LowRank-CF",
        lambda i: fit_low_rank_csm(
            Cs[i],
            Hs[i],
            rank=int(lowrank["rank"]),
            steps=int(lowrank["steps"]),
            lr=float(lowrank["learning_rate"]),
            seed=int(args.seed) + int(args.eval_seed_shift) + 1009 * int(case_index) + 80_000 + int(i),
            sparsity_weight=float(lowrank["sparsity"]),
            tv_weight=float(lowrank["tv"]),
            grid_shape=grid.shape,
        ),
    )
    maps["LowRank-CF"] = torch.stack([fit.source_power for fit in lowrank_fits])
    gridless = budgets["Gridless-CF"]
    grid_points_t = torch.as_tensor(grid.points, dtype=torch.float32)
    gridless_results = timed(
        "Gridless-CF",
        lambda i: gridless_covariance_fit(
            Cs[i],
            batch["mics"][i],
            grid_points_t,
            ForwardModelConfig(
                frequency_hz=float(batch["frequency_hz"][i]),
                speed_of_sound=float(args.speed_of_sound),
                normalize_columns=True,
                include_spherical_spreading=True,
            ),
            initial_map=maps["Sparse-CF"][i],
            n_sources=int(gridless["sources"]),
            steps=int(gridless["steps"]),
            lr=float(gridless["learning_rate"]),
            splat_sigma_m=None if float(gridless["splat_sigma"]) <= 0.0 else float(gridless["splat_sigma"]),
            off_diagonal=bool(gridless["off_diagonal"]),
            sparsity_weight=float(gridless["sparsity"]),
        ),
    )
    maps["Gridless-CF"] = torch.stack([result.source_map for result in gridless_results])
    with torch.no_grad():
        for method in METHODS:
            if method == "LowRank-CF":
                csm[method] = [
                    float(benchmark.best_scaled_rel_error(Cs[i], csm_from_low_rank(Hs[i], lowrank_fits[i].L)))
                    for i in range(count)
                ]
            elif method == "Gridless-CF":
                csm[method] = [float(result.final_error) for result in gridless_results]
            else:
                csm[method] = [
                    float(benchmark.best_scaled_rel_error(Cs[i], benchmark.csm_from_power(Hs[i], maps[method][i])))
                    for i in range(count)
                ]
    per_method: dict[str, Any] = {}
    for method in METHODS:
        shape, fp = _per_observation_metrics(maps[method], batch["target_power"])
        per_method[method] = {
            "shape_l1": shape,
            "fp_m20": fp,
            "csm_rel_error": csm[method],
            "runtime_seconds": runtime[method],
        }
        if not base.recursive_finite(per_method[method]):
            raise FloatingPointError(f"non-finite metric for {method} / {case}")
    native = {
        "LowRank-CF": [float(fit.final_error) for fit in lowrank_fits],
        "Gridless-CF": [float(result.final_error) for result in gridless_results],
    }
    return {
        "case": case,
        "observation_count": count,
        "observation_sha256": _tensor_digest(Cs, Hs, batch["target_power"]),
        "per_method": per_method,
        "native_final_error": native,
    }


def run_seed(protocol: dict[str, Any], protocol_sha: str, seed: int, out: Path) -> dict[str, Any]:
    torch.set_num_threads(int(protocol["torch_num_threads"]))
    args = base.build_args(protocol, int(seed), "cpu")
    grid, circular_mics, grid_t = base.engine.make_geometry(args)
    streams: dict[str, Any] = {}
    for stream in protocol["confirmatory_streams"]:
        stream_args = copy.deepcopy(args)
        stream_args.eval_seed_shift = int(stream["eval_seed_shift"])
        stream_args.eval_per_case = int(stream["eval_per_case"])
        microphones, stream_grid_t = base.geometry_for_stream(stream, stream_args, grid, circular_mics, grid_t)
        batches = base.engine.fixed_eval_batches(stream_args, grid, microphones, stream_grid_t)
        families = []
        for case_index, (case, raw_batch) in enumerate(batches.items()):
            batch = base.engine.move_batch(raw_batch, "cpu")
            families.append(evaluate_batch(protocol, stream_args, grid, case_index, str(case), batch))
        streams[str(stream["name"])] = {
            "geometry": str(stream["geometry"]),
            "eval_seed_shift": int(stream["eval_seed_shift"]),
            "eval_per_case": int(stream["eval_per_case"]),
            "families": families,
        }
    result = {
        "schema_version": 1,
        "experiment": EXPERIMENT,
        "paper_evidence_eligible": False,
        "seed": int(seed),
        "protocol_sha256": protocol_sha,
        "source_family_oracle_used": False,
        "runtime_versions": {"python": sys.version.split()[0], "numpy": np.__version__, "torch": torch.__version__},
        "torch_num_threads": int(protocol["torch_num_threads"]),
        "methods": list(METHODS),
        "streams": streams,
    }
    if not base.recursive_finite(result):
        raise FloatingPointError("result contains non-finite values")
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise FileExistsError(out)
    out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    return result


def validate_result(result: dict[str, Any], protocol: dict[str, Any], protocol_sha: str, seed: int) -> None:
    if result.get("experiment") != EXPERIMENT or int(result.get("seed", -1)) != int(seed):
        raise ValueError("result identity mismatch")
    if result.get("protocol_sha256") != protocol_sha:
        raise ValueError("result belongs to another protocol")
    if set(result["streams"]) != {str(s["name"]) for s in protocol["confirmatory_streams"]}:
        raise ValueError("result stream set mismatch")
    for stream in protocol["confirmatory_streams"]:
        payload = result["streams"][str(stream["name"])]
        cases = [family["case"] for family in payload["families"]]
        if cases != list(protocol["source_families"]):
            raise ValueError("family order changed")
        for family in payload["families"]:
            if family["observation_count"] != int(stream["eval_per_case"]):
                raise ValueError("observation count mismatch")
            if set(family["per_method"]) != set(METHODS):
                raise ValueError("method set mismatch")
            for method in METHODS:
                for metric in METRICS:
                    if len(family["per_method"][method][metric]) != int(stream["eval_per_case"]):
                        raise ValueError("per-observation metric length mismatch")


def seed_ci(values: list[float]) -> dict[str, Any]:
    mean = statistics.fmean(values)
    half = T_CRITICAL_8 * statistics.stdev(values) / math.sqrt(len(values)) if len(values) > 1 else float("nan")
    return {"mean": float(mean), "ci95_student_t": [float(mean - half), float(mean + half)], "per_seed": [float(v) for v in values]}


def aggregate(protocol: dict[str, Any], protocol_sha: str, results: list[dict[str, Any]]) -> dict[str, Any]:
    stream_names = [str(s["name"]) for s in protocol["confirmatory_streams"]]
    summary: dict[str, Any] = {"by_stream": {}, "pooled": {}}
    seed_values = {name: {m: {metric: [] for metric in METRICS} for m in METHODS} for name in stream_names}
    pooled = {m: {metric: [] for metric in METRICS} for m in METHODS}
    for result in results:
        for name in stream_names:
            families = result["streams"][name]["families"]
            for method in METHODS:
                for metric in METRICS:
                    family_means = [statistics.fmean(f["per_method"][method][metric]) for f in families]
                    seed_values[name][method][metric].append(statistics.fmean(family_means))
        for method in METHODS:
            for metric in METRICS:
                pooled[method][metric].append(
                    statistics.fmean(seed_values[name][method][metric][-1] for name in stream_names)
                )
    for name in stream_names:
        summary["by_stream"][name] = {
            method: {metric: seed_ci(seed_values[name][method][metric]) for metric in METRICS} for method in METHODS
        }
    summary["pooled"] = {method: {metric: seed_ci(pooled[method][metric]) for metric in METRICS} for method in METHODS}
    reference = quote_learned_reference(protocol)
    return {
        "schema_version": 1,
        "experiment": EXPERIMENT,
        "paper_evidence_eligible": False,
        "audit_status": "aggregated; independent raw-to-compact audit pending",
        "protocol_sha256": protocol_sha,
        "confirmatory_seeds": [int(r["seed"]) for r in results],
        "estimand": "seed-wise means after equal averaging over six families (and two geometries when pooled); 95% Student-t intervals over eight seeds",
        "methods": list(METHODS),
        "model_assumptions": protocol["model_assumptions"],
        "baseline_budgets": protocol["baseline_budgets"],
        "csm_metric_note": (
            "best-scaled relative full-CSM residual of H S H*; S is a diagonal covariance for the map methods, "
            "the fitted rank-4 factor covariance for LowRank-CF, and the native continuous-source model for Gridless-CF"
        ),
        "summary": summary,
        "learned_same_s0_reference": reference,
        "observation_identity": {
            str(r["seed"]): {name: [f["observation_sha256"] for f in r["streams"][name]["families"]] for name in stream_names}
            for r in results
        },
        "input_results": [{"seed": int(r["seed"]), "sha256": r["_sha256"]} for r in results],
    }


def quote_learned_reference(protocol: dict[str, Any]) -> dict[str, Any]:
    binding = protocol["same_s0_stream_binding"]
    compact_path = _package_relative(binding["compact_path"], "same-S0 compact")
    compact, compact_sha = load_json_snapshot(compact_path)
    if compact_sha != binding["compact_sha256"]:
        raise ValueError("bound same-S0 compact changed")
    metric_map = {"shape_l1": "terminal_shape_l1", "fp_m20": "terminal_fp_m20", "csm_rel_error": "terminal_best_scaled_csm_error"}
    quoted: dict[str, Any] = {"compact_sha256": compact_sha, "by_stream": {}}
    for stream_name, stream in compact["streams"].items():
        quoted["by_stream"][stream_name] = {}
        for representation, key in (("legacy", "legacy_mean"), ("power_coherence", "power_coherence_mean")):
            quoted["by_stream"][stream_name][representation] = {
                metric: float(np.mean([stream["origins"][origin]["paired_statistics"][source][key] for origin in stream["origins"]]))
                for metric, source in metric_map.items()
            }
    quoted["note"] = (
        "eight-seed means over both initializer origins from the frozen same-S0 compact; identical observations "
        "by construction of the shared generator, quoted for reference without new inference"
    )
    return quoted


def render_table(compact: dict[str, Any], protocol: dict[str, Any]) -> str:
    stream_names = [str(s["name"]) for s in protocol["confirmatory_streams"]]
    labels = {name: str(s["geometry"]).capitalize() for name, s in zip(stream_names, protocol["confirmatory_streams"])}
    lines = [
        f"% protocol_sha256 {compact['protocol_sha256']}",
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{llrrrrrrr}",
        r"\toprule",
        "Method & Model / budget & " + " & ".join(f"\\multicolumn{{3}}{{c}}{{{labels[n]}}}" for n in stream_names) + r" & ms/obs \\",
        r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}",
        " & & " + " & ".join("Shape-L1 & FP-pix & CSM" for _ in stream_names) + r" & \\",
        r"\midrule",
    ]
    short = protocol["model_assumptions_short"]
    for method in METHODS:
        cells = []
        for name in stream_names:
            block = compact["summary"]["by_stream"][name][method]
            cells += [f"{block['shape_l1']['mean']:.3f}", f"{block['fp_m20']['mean']:.3f}", f"{block['csm_rel_error']['mean']:.4f}"]
        runtime = 1000.0 * compact["summary"]["pooled"][method]["runtime_seconds"]["mean"]
        lines.append(f"{method} & {short[method]} & " + " & ".join(cells) + f" & {runtime:.0f} \\\\")
    lines.append(r"\midrule")
    ref = compact["learned_same_s0_reference"]["by_stream"]
    for representation, label in (("legacy", "Conventional coordinates, learned init., 80 Adam"), ("power_coherence", "Power--coherence coordinates, learned init., 80 Adam")):
        cells = []
        for name in stream_names:
            block = ref[name][representation]
            cells += [f"{block['shape_l1']:.3f}", f"{block['fp_m20']:.3f}", f"{block['csm_rel_error']:.4f}"]
        lines.append(f"{label} & rank-6 diag.+low-rank & " + " & ".join(cells) + r" & -- \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["freeze", "run", "aggregate", "preflight"])
    parser.add_argument("--protocol", type=Path)
    parser.add_argument("--seed", type=int)
    cli = parser.parse_args(argv)
    if cli.command == "freeze":
        candidate_path = cli.protocol or PACKAGE_ROOT / CANDIDATE_PROTOCOL_PATH
        out = PACKAGE_ROOT / FROZEN_PROTOCOL_PATH
        if out.exists():
            raise FileExistsError(out)
        candidate, candidate_sha = load_json_snapshot(candidate_path)
        validate_protocol(candidate, allow_draft=True)
        if candidate["status"] != "draft_unexecuted":
            raise ValueError("freeze requires the draft candidate")
        frozen = copy.deepcopy(candidate)
        frozen["status"] = "frozen_before_results"
        frozen["reviewed_candidate"] = {"path": CANDIDATE_PROTOCOL_PATH, "sha256": candidate_sha, "bytes": candidate_path.stat().st_size}
        frozen["implementation_files"] = implementation_manifest()
        paths = canonical_paths(frozen)
        frozen["results_absent_at_freeze"] = {"root_existed": paths["root"].exists(), "compact_existed": paths["strict_compact"].exists()}
        if paths["root"].exists() or paths["strict_compact"].exists():
            raise FileExistsError("results already exist; refusing to freeze")
        validate_protocol(frozen, allow_draft=False)
        out.write_text(json.dumps(frozen, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
        print(out)
        print(sha256_file(out))
        return frozen
    protocol_path = cli.protocol or PACKAGE_ROOT / FROZEN_PROTOCOL_PATH
    protocol, protocol_sha = load_json_snapshot(protocol_path)
    validate_protocol(protocol, allow_draft=(cli.command == "preflight"))
    if cli.command == "preflight":
        result = {"preflight": "passed", "protocol_sha256": protocol_sha, "status": protocol["status"]}
        print(json.dumps(result, sort_keys=True))
        return result
    if cli.command == "run":
        if cli.seed is None or int(cli.seed) not in [int(v) for v in protocol["confirmatory_seeds"]]:
            raise ValueError("run requires a confirmatory --seed")
        out = result_path(protocol, int(cli.seed))
        result = run_seed(protocol, protocol_sha, int(cli.seed), out)
        if sha256_file(protocol_path) != protocol_sha:
            raise RuntimeError("protocol changed during execution")
        print(out)
        return result
    results = []
    for seed in protocol["confirmatory_seeds"]:
        path = result_path(protocol, int(seed))
        result, result_sha = load_json_snapshot(path)
        validate_result(result, protocol, protocol_sha, int(seed))
        result["_sha256"] = result_sha
        results.append(result)
    compact = aggregate(protocol, protocol_sha, results)
    paths = canonical_paths(protocol)
    if paths["strict_compact"].exists():
        raise FileExistsError(paths["strict_compact"])
    text = json.dumps(compact, indent=2, allow_nan=False) + "\n"
    if any(token in text for token in (":\\", "Users\\")):
        raise ValueError("compact would contain a local path")
    paths["strict_compact"].write_text(text, encoding="utf-8", newline="\n")
    table = render_table(compact, protocol)
    for table_path in paths["rendered_tables"]:
        if table_path.exists():
            raise FileExistsError(table_path)
        table_path.write_text(table, encoding="utf-8", newline="\n")
    print(table)
    print(paths["strict_compact"])
    return compact


if __name__ == "__main__":
    main()
