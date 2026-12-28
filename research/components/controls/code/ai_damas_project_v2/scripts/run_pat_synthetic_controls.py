"""Run the reviewed initialization, block-rate, and LowRank-CF controls."""
from __future__ import annotations

import argparse
import copy
import itertools
import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT.parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
import run_projective_optimizer_budget_control as budget
import run_projective_operator_swap_control as swap
from aero_loc_ml.measured_csm_fit import csm_from_low_rank, fit_low_rank_csm
from aero_loc_ml.pat_refinement_controls import map_metrics, refine
from aero_loc_ml.refiner_aware import best_scaled_relative_error

CANDIDATE = PACKAGE / "evidence/pat_synthetic_controls_candidate_v1.json"
FROZEN = PACKAGE / "evidence/pat_synthetic_controls_protocol_v1.json"
REPRESENTATIONS = ("legacy", "power_coherence")


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_new(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write("\n")


def file_binding(path: Path) -> dict:
    return dict(path=path.relative_to(PACKAGE).as_posix(), sha256=budget.sha256_file(path))


def validate_design(protocol: dict) -> None:
    if protocol["rank"] != 6 or protocol["updates"] != [0, 20, 80]:
        raise ValueError("The reviewed rank/update contract changed")
    if set(protocol["studies"]) != {"initialization", "block_rates", "lowrank"}:
        raise ValueError("Unexpected study scope")
    if protocol["studies"]["initialization"]["anchor_weight"] != 0.0:
        raise ValueError("Initialization comparison must use lambda=0")
    grid = protocol["learning_rate_grid"]
    if len(grid) != 9 or grid != sorted(set(grid)) or any(not math.isfinite(v) or v <= 0 for v in grid):
        raise ValueError("Invalid equal-search grid")
    if not {0.002, 0.02, 0.05}.issubset(grid):
        raise ValueError("Previous selected settings must be included")
    if set(protocol["development_seeds"]) & set(protocol["evaluation_seeds"]):
        raise ValueError("Development/evaluation seeds overlap")
    if protocol["source_families"] != list(budget.base.engine.benchmark.CASES):
        raise ValueError("Source families changed")


def freeze() -> dict:
    protocol = read(CANDIDATE)
    validate_design(protocol)
    if (PACKAGE / protocol["output_root"]).exists():
        raise FileExistsError("Cannot freeze after this experiment's outputs exist")
    shifts = {protocol["development_stream"]["eval_seed_shift"],
              *(stream["eval_seed_shift"] for stream in protocol["evaluation_streams"])}
    def walk(value):
        if isinstance(value, dict):
            for key, child in value.items():
                if key in ("eval_seed_shift", "train_seed_shift", "training_seed_shift") and isinstance(child, int):
                    yield child
                yield from walk(child)
        elif isinstance(value, list):
            for child in value:
                yield from walk(child)
    for path in (PACKAGE / "evidence").glob("*.json"):
        if path not in (CANDIDATE, FROZEN) and shifts & set(walk(read(path))):
            raise ValueError(f"Registered stream collision: {path.name}")
    manifest_path = PACKAGE / protocol["trained_evaluation_manifest"]
    manifest = read(manifest_path)
    source_path = PACKAGE / protocol["source_protocol_path"]
    assert budget.sha256_file(source_path) == manifest["source_protocol"]["sha256"]
    source = read(source_path)
    bindings = [file_binding(source_path), file_binding(manifest_path), file_binding(CANDIDATE)]
    caches = {}
    for cached in manifest["caches"]:
        assert budget.sha256_file(PACKAGE / cached["path"]) == cached["sha256"]
        caches[str(cached["seed"])] = dict(path=cached["path"], sha256=cached["sha256"], role="evaluation")
    for seed in protocol["development_seeds"]:
        receipt_path = PACKAGE / protocol["development_model_root"] / f"seed_{seed}/receipt.json"
        receipt = read(receipt_path)
        if not receipt["completed"] or receipt["seed"] != seed or receipt["source_protocol_sha256"] != manifest["source_protocol"]["sha256"]:
            raise ValueError("Invalid development-model receipt")
        assert budget.sha256_file(PACKAGE / receipt["cache_path"]) == receipt["cache_sha256"]
        caches[str(seed)] = dict(path=receipt["cache_path"], sha256=receipt["cache_sha256"], role="development")
        bindings.append(file_binding(receipt_path))
    for item in source["implementation_files"]:
        assert budget.sha256_file(PACKAGE / item["path"], item["hash_mode"]) == item["sha256"]
        bindings.append(file_binding(PACKAGE / item["path"]))
    for relative in ("scripts/run_pat_synthetic_controls.py", "scripts/run_projective_operator_swap_control.py",
                     "src/aero_loc_ml/pat_refinement_controls.py", "src/aero_loc_ml/measured_csm_fit.py"):
        bindings.append(file_binding(ROOT / relative))
    protocol.update(status="frozen_before_development", frozen_at=datetime.now(timezone.utc).isoformat(),
                    bindings=bindings, caches=caches,
                    source_protocol_sha256=manifest["source_protocol"]["sha256"])
    write_new(FROZEN, protocol)
    print(json.dumps(dict(frozen=str(FROZEN), sha256=budget.sha256_file(FROZEN))), flush=True)
    return protocol


def load_protocol() -> dict:
    protocol = read(FROZEN)
    validate_design(protocol)
    if protocol["status"] != "frozen_before_development":
        raise ValueError("Protocol is not frozen")
    for binding in protocol["bindings"]:
        if budget.sha256_file(PACKAGE / binding["path"]) != binding["sha256"]:
            raise ValueError(f"Frozen input changed: {binding['path']}")
    return protocol


def matched_state(C, H, q, factor, native, weight, tolerance):
    states = budget.matched_initial_coordinates(q, factor, origin=native)
    states = {name: (torch.softmax(torch.log(values[0]), -1), values[1]) for name, values in states.items()}
    anchor = budget.covariance_diagonal_map(*states["power_coherence"], "power_coherence")
    covariance = {name: budget.trace_normalized_covariance(*values, name) for name, values in states.items()}
    prediction = {name: budget.trace_normalized_csm(H, *values, name) for name, values in states.items()}
    objective = {name: budget.projective_objective(C, H, *values, representation=name,
                anchor_map=anchor, anchor_weight=weight)[0] for name, values in states.items()}
    checks = dict(covariance=float((covariance["legacy"]-covariance["power_coherence"]).abs().max()),
                  csm=float((prediction["legacy"]-prediction["power_coherence"]).abs().max()),
                  objective=float((objective["legacy"]-objective["power_coherence"]).abs()),
                  diagonal=float((budget.covariance_diagonal_map(*states["legacy"], "legacy")-anchor).abs().max()))
    if not all(math.isfinite(value) and value <= tolerance for value in checks.values()):
        raise ValueError(f"Initial states do not match: {checks}")
    return states, anchor, checks


def candidates(protocol: dict, study: str):
    grid = protocol["learning_rate_grid"]
    return list(itertools.product(grid, grid)) if study == "block_rates" else [(rate, rate) for rate in grid]


def run_development(seed: int, study: str) -> dict:
    protocol = load_protocol()
    if seed not in protocol["development_seeds"] or study not in protocol["studies"]:
        raise ValueError("Development seed or study is outside the frozen design")
    output = PACKAGE / protocol["output_root"] / "development" / study / f"seed_{seed}"
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    source = read(PACKAGE / protocol["source_protocol_path"])
    args = budget.base.build_args(source, seed, "cpu")
    args.eval_seed_shift = protocol["development_stream"]["eval_seed_shift"]
    args.eval_per_case = protocol["development_stream"]["eval_per_case"]
    grid, microphones, grid_t = budget.base.engine.make_geometry(args)
    cached = protocol["caches"][str(seed)]
    if budget.sha256_file(PACKAGE / cached["path"]) != cached["sha256"]:
        raise ValueError("Development cache changed")
    trained = None
    if study != "lowrank":
        trained, _, _ = budget.load_trained_state_cache(PACKAGE / cached["path"],
            protocol_sha=protocol["source_protocol_sha256"], seed=seed, args=args, grid=grid)
    batches = budget.base.engine.fixed_eval_batches(args, grid, microphones, grid_t)
    trials, origin_records, observation_hashes = [], [], {}
    progress = (output / "trials.jsonl").open("x", encoding="utf-8")
    started = time.perf_counter()
    def append(row):
        trials.append(row)
        progress.write(json.dumps(row, allow_nan=False)+"\n")
        progress.flush()
    for family_index, (family, batch) in enumerate(batches.items()):
        observation_hashes[family] = swap.sweep._tensor_digest(batch["Cs"], batch["Hs"], batch["target_power"])
        target = budget.base.engine.normalize_nonnegative_power(batch["target_power"])
        if study == "lowrank":
            for rate in protocol["learning_rate_grid"]:
                row = dict(seed=seed, family=family, origin="random", representation="lowrank", power_lr=rate, factor_lr=rate)
                try:
                    fits = [fit_low_rank_csm(batch["Cs"][i], batch["Hs"][i], rank=6, steps=80, lr=rate,
                            seed=seed+args.eval_seed_shift+1009*family_index+80000+i,
                            sparsity_weight=0., tv_weight=0., grid_shape=grid.shape) for i in range(len(target))]
                    maps = torch.stack([fit.source_power for fit in fits])
                    metrics = {key: value.tolist() for key, value in map_metrics(maps, target).items()}
                    metrics["csm_error"] = [float(best_scaled_relative_error(batch["Cs"][i],
                        csm_from_low_rank(batch["Hs"][i], fit.L))) for i, fit in enumerate(fits)]
                    metrics["objective"] = metrics["csm_error"]
                    if not all(math.isfinite(v) for values in metrics.values() for v in values):
                        raise FloatingPointError("Nonfinite LowRank-CF result")
                    row.update(status="finite", records=[dict(updates=80, metrics=metrics)])
                except FloatingPointError as error:
                    row.update(status="failed", reason=str(error))
                append(row)
        else:
            config = protocol["studies"][study]
            for origin_index, origin in enumerate(config["origins"]):
                with torch.no_grad():
                    init_start = time.perf_counter()
                    if origin == "deterministic":
                        init_config = protocol["deterministic_initialization"]
                        pairs = [swap.beamform_then_factor_origin(batch["Cs"][i:i+1], batch["Hs"][i], **init_config)
                                 for i in range(len(target))]
                        q, factor = torch.cat([p[0] for p in pairs]), torch.cat([p[1] for p in pairs])
                        native, direct = "legacy", None
                    else:
                        prior, head, native, adapter = trained[origin]
                        q, factor = budget.base.engine.initializer_outputs(prior, head, batch, adapter)
                        direct = q.clone()
                    init_seconds = time.perf_counter()-init_start
                    states, anchor, checks = matched_state(batch["Cs"], batch["Hs"], q, factor, native,
                        config["anchor_weight"], protocol["same_s0_tolerance"])
                    origin_records.append(dict(family=family, origin=origin, same_s0=checks,
                        initialization_seconds=init_seconds,
                        direct_cnn_map_metrics=None if direct is None else {k: v.tolist() for k,v in map_metrics(direct, target).items()},
                        direct_cnn_csm_error=None))
                order = REPRESENTATIONS if (seed+family_index+origin_index) % 2 == 0 else tuple(reversed(REPRESENTATIONS))
                for representation in order:
                    for power_lr, factor_lr in candidates(protocol, study):
                        row = dict(seed=seed, family=family, origin=origin, representation=representation,
                                   power_lr=power_lr, factor_lr=factor_lr)
                        try:
                            fitted = refine(batch["Cs"], batch["Hs"], *states[representation],
                                representation=representation, target=target, anchor=anchor,
                                anchor_weight=config["anchor_weight"], power_lr=power_lr, factor_lr=factor_lr,
                                updates=tuple(protocol["updates"]))
                            row.update(status="finite", records=fitted["records"])
                        except FloatingPointError as error:
                            row.update(status="failed", reason=str(error))
                        append(row)
        print(json.dumps(dict(event="family_complete", seed=seed, study=study, family=family,
                              trials=len(trials), seconds=time.perf_counter()-started)), flush=True)
    progress.close()
    result = dict(completed=True, phase="development", seed=seed, study=study,
        protocol_sha256=budget.sha256_file(FROZEN), cache_sha256=cached["sha256"],
        observation_hashes=observation_hashes, origins=origin_records, trials=trials,
        wall_seconds=time.perf_counter()-started,
        timing_status="Parallel-load diagnostic. Not eligible for runtime comparisons.")
    write_new(output / "result.json", result)
    return result


def select(protocol: dict, study: str, results: list[dict]) -> dict:
    """Require a complete Cartesian development panel before choosing rates."""
    seeds = protocol["development_seeds"]
    if sorted(item["seed"] for item in results) != sorted(seeds):
        raise ValueError("Missing or duplicate development seeds")
    origins = ["random"] if study == "lowrank" else protocol["studies"][study]["origins"]
    reps = ["lowrank"] if study == "lowrank" else REPRESENTATIONS
    pairs = candidates(protocol, study)
    by_key = {}
    for result in results:
        if result["study"] != study or not result["completed"]:
            raise ValueError("Unexpected or incomplete development result")
        for row in result["trials"]:
            key = (result["seed"], row["family"], row["origin"], row["representation"], row["power_lr"], row["factor_lr"])
            if row["seed"] != result["seed"] or key in by_key:
                raise ValueError("Mislabeled or duplicate trial")
            by_key[key] = row
    expected = {(seed, family, origin, rep, *pair) for seed in seeds for family in protocol["source_families"]
                for origin in origins for rep in reps for pair in pairs}
    if set(by_key) != expected:
        raise ValueError("Development panel is incomplete or contains extra cells")
    weights = {origin: (0.5 if origin == "deterministic" else 0.25) for origin in origins} if study == "initialization" else {origin: 1/len(origins) for origin in origins}
    scores, selections, boundaries = [], {}, []
    for rep in reps:
        for pair in pairs:
            total = 0.
            finite = True
            for seed in seeds:
                for family in protocol["source_families"]:
                    for origin in origins:
                        row = by_key[(seed, family, origin, rep, *pair)]
                        if row["status"] != "finite":
                            finite = False
                            continue
                        terminal = row["records"][-1]
                        values = terminal["metrics"]["objective"]
                        if terminal["updates"] != 80 or len(values) != protocol["development_stream"]["eval_per_case"] or not all(math.isfinite(v) for v in values):
                            raise ValueError("Malformed terminal objective")
                        total += weights[origin] * float(np.mean(values)) / (len(seeds)*len(protocol["source_families"]))
            scores.append(dict(representation=rep, power_lr=pair[0], factor_lr=pair[1], score=total if finite else None))
        strategies = ["scalar", "two_block"] if study == "block_rates" else ["scalar"]
        selections[rep] = {}
        for strategy in strategies:
            eligible = [r for r in scores if r["representation"] == rep and r["score"] is not None
                        and (strategy == "two_block" or r["power_lr"] == r["factor_lr"])]
            if not eligible:
                raise ValueError(f"No finite complete candidates for {rep}/{strategy}")
            best = min(eligible, key=lambda row: (row["score"], row["power_lr"], row["factor_lr"]))
            selections[rep][strategy] = best
            edge = (protocol["learning_rate_grid"][0], protocol["learning_rate_grid"][-1])
            if best["power_lr"] in edge or best["factor_lr"] in edge:
                boundaries.append(dict(representation=rep, strategy=strategy))
    return dict(status="boundary_requires_protocol_amendment" if boundaries else "locked_before_evaluation",
                study=study, selected=selections, scores=scores, boundaries=boundaries)


def lock(study: str) -> dict:
    protocol = load_protocol()
    root = PACKAGE / protocol["output_root"]
    paths = [root / "development" / study / f"seed_{seed}/result.json" for seed in protocol["development_seeds"]]
    results = [read(path) for path in paths]
    for result in results:
        if result["protocol_sha256"] != budget.sha256_file(FROZEN):
            raise ValueError("Development result belongs to a different protocol")
    decision = select(protocol, study, results)
    decision.update(protocol_sha256=budget.sha256_file(FROZEN),
                    development_results=[file_binding(path) for path in paths],
                    created_at=datetime.now(timezone.utc).isoformat())
    write_new(root / f"{study}_lock.json", decision)
    print(json.dumps(dict(study=study, status=decision["status"], selected=decision["selected"])), flush=True)
    return decision


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("freeze", "develop", "lock"))
    parser.add_argument("--seed", type=int)
    parser.add_argument("--study", choices=("initialization", "block_rates", "lowrank"))
    cli = parser.parse_args()
    if cli.command == "freeze":
        freeze()
    elif cli.command == "develop":
        run_development(cli.seed, cli.study)
    else:
        lock(cli.study)
