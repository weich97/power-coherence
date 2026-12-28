"""Evaluate only development-locked policies on the two frozen synthetic streams."""
from __future__ import annotations

import argparse
import copy
import json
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
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
import run_pat_synthetic_controls as dev


def root_path(protocol):
    return dev.PACKAGE / protocol["output_root"]


def verified_locks(protocol):
    locks = {}
    for study in protocol["studies"]:
        path = root_path(protocol) / f"{study}_lock.json"
        lock = dev.read(path)
        if lock["protocol_sha256"] != dev.budget.sha256_file(dev.FROZEN):
            raise ValueError("Selection belongs to a different protocol")
        results = []
        for bound in lock["development_results"]:
            result_path = dev.PACKAGE / bound["path"]
            if dev.budget.sha256_file(result_path) != bound["sha256"]:
                raise ValueError("Development result changed after selection")
            results.append(dev.read(result_path))
        reconstructed = dev.select(protocol, study, results)
        for key in ("status", "selected", "scores", "boundaries", "study"):
            if lock[key] != reconstructed[key]:
                raise ValueError(f"Cannot reconstruct selection: {study}/{key}")
        locks[study] = lock
    return locks


def freeze_evaluation():
    protocol = dev.load_protocol()
    locks = verified_locks(protocol)
    if (root_path(protocol) / "evaluation").exists():
        raise FileExistsError("Evaluation already exists")
    bindings = [dev.file_binding(Path(__file__)), dev.file_binding(dev.FROZEN),
                dev.file_binding(ROOT / "scripts/aggregate_pat_synthetic_controls.py")]
    for study in locks:
        bindings.append(dev.file_binding(root_path(protocol) / f"{study}_lock.json"))
    receipt = dict(status="frozen_before_evaluation", created_at=datetime.now(timezone.utc).isoformat(),
        bindings=bindings, eligible_studies=[study for study, lock in locks.items()
                                           if lock["status"] == "locked_before_evaluation"],
        blocked_studies=[study for study, lock in locks.items()
                         if lock["status"] != "locked_before_evaluation"])
    dev.write_new(root_path(protocol) / "evaluation_manifest.json", receipt)
    print(json.dumps(receipt), flush=True)
    return receipt


def load_evaluation(study):
    protocol = dev.load_protocol()
    manifest = dev.read(root_path(protocol) / "evaluation_manifest.json")
    if manifest["status"] != "frozen_before_evaluation" or study not in manifest["eligible_studies"]:
        raise ValueError("This study has not passed the development gate")
    for item in manifest["bindings"]:
        if dev.budget.sha256_file(dev.PACKAGE / item["path"]) != item["sha256"]:
            raise ValueError("Evaluation binding changed")
    lock = verified_locks(protocol)[study]
    if lock["status"] != "locked_before_evaluation":
        raise ValueError("Boundary or invalid policy cannot enter evaluation")
    return protocol, lock, manifest


def evaluate(seed, study):
    protocol, lock, manifest = load_evaluation(study)
    if seed not in protocol["evaluation_seeds"]:
        raise ValueError("Not an evaluation seed")
    output = root_path(protocol) / "evaluation" / study / f"seed_{seed}"
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    cached = protocol["caches"][str(seed)]
    if cached["role"] != "evaluation" or dev.budget.sha256_file(dev.PACKAGE / cached["path"]) != cached["sha256"]:
        raise ValueError("Invalid evaluation cache")
    source = dev.read(dev.PACKAGE / protocol["source_protocol_path"])
    args = dev.budget.base.build_args(source, seed, "cpu")
    grid, circular_mics, grid_t = dev.budget.base.engine.make_geometry(args)
    trained = None
    if study != "lowrank":
        trained, _, _ = dev.budget.load_trained_state_cache(dev.PACKAGE / cached["path"],
            protocol_sha=protocol["source_protocol_sha256"], seed=seed, args=args, grid=grid)
    rows, origins, arrays, hashes = [], [], {}, {}
    started = time.perf_counter()
    with (output / "rows.jsonl").open("x", encoding="utf-8") as partial:
        def append(row):
            rows.append(row)
            partial.write(json.dumps(row, allow_nan=False)+"\n")
            partial.flush()
        for stream_index, stream in enumerate(protocol["evaluation_streams"]):
            stream_args = copy.deepcopy(args)
            stream_args.eval_seed_shift = stream["eval_seed_shift"]
            stream_args.eval_per_case = stream["eval_per_case"]
            microphones, points = dev.budget.base.geometry_for_stream(stream, stream_args, grid, circular_mics, grid_t)
            batches = dev.budget.base.engine.fixed_eval_batches(stream_args, grid, microphones, points)
            for family_index, (family, batch) in enumerate(batches.items()):
                prefix = f"{stream['geometry']}_{family}"
                hashes[prefix] = dev.swap.sweep._tensor_digest(batch["Cs"], batch["Hs"], batch["target_power"])
                target = dev.budget.base.engine.normalize_nonnegative_power(batch["target_power"])
                arrays[f"{prefix}_truth"] = target.numpy()
                if study == "lowrank":
                    rate = lock["selected"]["lowrank"]["scalar"]["power_lr"]
                    row = dict(seed=seed, geometry=stream["geometry"], family=family, origin="random",
                               representation="lowrank", strategy="scalar", power_lr=rate, factor_lr=rate)
                    try:
                        fitted = [dev.fit_low_rank_csm(batch["Cs"][i], batch["Hs"][i], rank=6, steps=80,
                            lr=rate, seed=seed+stream_args.eval_seed_shift+1009*family_index+80000+i,
                            sparsity_weight=0., tv_weight=0., grid_shape=grid.shape) for i in range(len(target))]
                        maps = torch.stack([fit.source_power for fit in fitted])
                        metrics = {k: v.tolist() for k,v in dev.map_metrics(maps, target).items()}
                        metrics["csm_error"] = [float(dev.best_scaled_relative_error(batch["Cs"][i],
                            dev.csm_from_low_rank(batch["Hs"][i], fit.L))) for i,fit in enumerate(fitted)]
                        metrics["objective"] = metrics["csm_error"]
                        if not all(np.isfinite(value).all() for value in metrics.values()):
                            raise FloatingPointError("Nonfinite LowRank-CF result")
                        row.update(status="finite", records=[dict(updates=80, metrics=metrics)])
                        arrays[f"{prefix}_lowrank_80"] = maps.numpy()
                    except FloatingPointError as error:
                        row.update(status="failed", reason=str(error))
                    append(row)
                else:
                    config = protocol["studies"][study]
                    for origin_index, origin in enumerate(config["origins"]):
                        with torch.no_grad():
                            init_started = time.perf_counter()
                            if origin == "deterministic":
                                parts = [dev.swap.beamform_then_factor_origin(batch["Cs"][i:i+1], batch["Hs"][i],
                                         **protocol["deterministic_initialization"]) for i in range(len(target))]
                                q, factor = torch.cat([p[0] for p in parts]), torch.cat([p[1] for p in parts])
                                native, direct = "legacy", None
                            else:
                                prior, head, native, adapter = trained[origin]
                                q, factor = dev.budget.base.engine.initializer_outputs(prior, head, batch, adapter)
                                direct = q.clone()
                            init_seconds = time.perf_counter()-init_started
                            states, anchor, checks = dev.matched_state(batch["Cs"], batch["Hs"], q, factor, native,
                                config["anchor_weight"], protocol["same_s0_tolerance"])
                            origins.append(dict(geometry=stream["geometry"], family=family, origin=origin,
                                initialization_seconds=init_seconds, same_s0=checks,
                                direct_cnn_map_metrics=None if direct is None else {k:v.tolist() for k,v in dev.map_metrics(direct,target).items()},
                                direct_cnn_csm_error=None))
                            if direct is not None:
                                arrays[f"{prefix}_{origin}_cnn_direct"] = direct.numpy()
                        order = dev.REPRESENTATIONS if (seed+stream_index+family_index+origin_index)%2 == 0 else tuple(reversed(dev.REPRESENTATIONS))
                        for representation in order:
                            reused = {}
                            for strategy, selected in lock["selected"][representation].items():
                                pair = selected["power_lr"], selected["factor_lr"]
                                if pair not in reused:
                                    try:
                                        fitted = dev.refine(batch["Cs"], batch["Hs"], *states[representation],
                                            representation=representation, target=target, anchor=anchor,
                                            anchor_weight=config["anchor_weight"], power_lr=pair[0], factor_lr=pair[1],
                                            updates=tuple(protocol["updates"]))
                                        reused[pair] = dict(status="finite", records=fitted["records"], maps=fitted["maps"])
                                    except FloatingPointError as error:
                                        reused[pair] = dict(status="failed", reason=str(error))
                                fitted = reused[pair]
                                row = dict(seed=seed, geometry=stream["geometry"], family=family, origin=origin,
                                           representation=representation, strategy=strategy, power_lr=pair[0], factor_lr=pair[1],
                                           **{k:v for k,v in fitted.items() if k != "maps"})
                                append(row)
                                for update, source_map in zip(protocol["updates"], fitted.get("maps", [])):
                                    arrays[f"{prefix}_{origin}_{representation}_{strategy}_{update}"] = source_map.numpy()
                print(json.dumps(dict(event="evaluation_family", study=study, seed=seed,
                    geometry=stream["geometry"], family=family, seconds=time.perf_counter()-started)), flush=True)
    np.savez_compressed(output / "maps.npz", **arrays)
    result = dict(completed=True, phase="evaluation", seed=seed, study=study, rows=rows, origins=origins,
        protocol_sha256=dev.budget.sha256_file(dev.FROZEN),
        evaluation_manifest_sha256=dev.budget.sha256_file(root_path(protocol)/"evaluation_manifest.json"),
        lock_sha256=dev.budget.sha256_file(root_path(protocol)/f"{study}_lock.json"),
        maps_sha256=dev.budget.sha256_file(output / "maps.npz"), observation_hashes=hashes,
        cache_sha256=cached["sha256"], wall_seconds=time.perf_counter()-started,
        timing_status="Not a controlled serial timing replay. No runtime comparison authorized.")
    dev.write_new(output / "result.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("freeze", "run"))
    parser.add_argument("--seed", type=int)
    parser.add_argument("--study", choices=("initialization", "block_rates", "lowrank"))
    cli = parser.parse_args()
    freeze_evaluation() if cli.command == "freeze" else evaluate(cli.seed, cli.study)
