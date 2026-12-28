"""Recover the frozen continuous-source fits and correct only their CSM score.

The original protocol, implementation and result files are immutable inputs.
No hyperparameter is selected here. Every replay must match the original
observation digest, map scores and off-diagonal fit residual before its
full-matrix score can enter the correction.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import platform
import statistics
import sys
from pathlib import Path

import numpy as np
import torch

import run_classical_baseline_same_s0_streams as old
from aero_loc_ml.forward import ForwardModelConfig, gridless_covariance_fit, sparse_covariance_fit, steering_matrix

PACKAGE = old.PACKAGE_ROOT
PLAN = PACKAGE / "evidence/gridless_full_csm_correction_protocol.json"
OUT = PACKAGE / "code/ai_damas_project_v2/outputs/gridless_full_csm_correction_v1"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_new(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def inputs():
    path = PACKAGE / old.FROZEN_PROTOCOL_PATH
    protocol = load(path)
    old.validate_protocol(protocol, allow_draft=False)
    return protocol, digest(path)


def freeze():
    protocol, sha = inputs()
    write_new(PLAN, {
        "schema_version": 1, "purpose": "evaluation-mask correction, not retuning",
        "original_protocol_sha256": sha,
        "script_sha256": digest(Path(__file__)),
        "seeds": protocol["confirmatory_seeds"],
        "original_results": {str(s): digest(old.result_path(protocol, s)) for s in protocol["confirmatory_seeds"]},
        "observation_check": "exact tensor digest",
        "replay_absolute_tolerance": 1e-7,
        "independent_residual_absolute_tolerance": 1e-6,
        "change": "Gridless-CF csm_rel_error only, from off-diagonal to full-matrix best-scaled residual",
        "unchanged": "all fitting settings, all observations, all source maps, all other method scores, original runtimes",
    })


def checked_plan():
    plan = load(PLAN)
    protocol, sha = inputs()
    if sha != plan["original_protocol_sha256"] or digest(Path(__file__)) != plan["script_sha256"]:
        raise ValueError("correction implementation or original protocol changed")
    if plan["seeds"] != protocol["confirmatory_seeds"]:
        raise ValueError("seed panel changed")
    for seed in plan["seeds"]:
        if digest(old.result_path(protocol, seed)) != plan["original_results"][str(seed)]:
            raise ValueError("original result changed")
    return plan, protocol, sha


def full_residual_numpy(target, prediction):
    """Independent complex128 evaluation, with a nonnegative fitted scale."""
    target = np.asarray(target, dtype=np.complex128)
    prediction = np.asarray(prediction, dtype=np.complex128)
    scale = max(0.0, float(np.vdot(prediction, target).real) / max(float(np.vdot(prediction, prediction).real), 1e-20))
    return float(np.linalg.norm(target - scale * prediction) / max(np.linalg.norm(target), 1e-20))


def compare(values, reference, tolerance, label):
    if len(values) != len(reference):
        raise ValueError(f"length mismatch: {label}")
    delta = max(abs(float(a) - float(b)) for a, b in zip(values, reference))
    if not np.isfinite(delta) or delta > tolerance:
        raise ValueError(f"replay mismatch {label}: {delta}")
    return delta


def run_seed(seed):
    plan, protocol, protocol_sha = checked_plan()
    if seed not in plan["seeds"]:
        raise ValueError("seed not in original panel")
    output = OUT / f"seed_{seed}.json"
    if output.exists():
        raise FileExistsError(output)
    original = load(old.result_path(protocol, seed))
    torch.set_num_threads(int(protocol["torch_num_threads"]))
    args = old.base.build_args(protocol, seed, "cpu")
    grid, circular_mics, grid_t = old.base.engine.make_geometry(args)
    sparse = protocol["baseline_budgets"]["Sparse-CF"]
    continuous = protocol["baseline_budgets"]["Gridless-CF"]
    streams = {}
    for stream in protocol["confirmatory_streams"]:
        current = copy.deepcopy(args)
        current.eval_seed_shift = int(stream["eval_seed_shift"])
        current.eval_per_case = int(stream["eval_per_case"])
        microphones, stream_grid = old.base.geometry_for_stream(stream, current, grid, circular_mics, grid_t)
        batches = old.base.engine.fixed_eval_batches(current, grid, microphones, stream_grid)
        families = []
        for family_index, (case, raw_batch) in enumerate(batches.items()):
            batch = old.base.engine.move_batch(raw_batch, "cpu")
            target, operators = batch["Cs"], batch["Hs"]
            reference = original["streams"][stream["name"]]["families"][family_index]
            tensor_sha = old._tensor_digest(target, operators, batch["target_power"])
            if reference["case"] != case or reference["observation_sha256"] != tensor_sha:
                raise ValueError("original observations not reproduced exactly")
            fits, sparse_maps, scores, numpy_scores, saved_fits = [], [], [], [], []
            for i in range(target.shape[0]):
                initial = sparse_covariance_fit(target[i], operators[i], n_iter=int(sparse["iterations"]),
                    sparsity=float(sparse["sparsity"]), off_diagonal=bool(sparse["off_diagonal"]))
                sparse_maps.append(initial)
                cfg = ForwardModelConfig(frequency_hz=float(batch["frequency_hz"][i]),
                    speed_of_sound=float(current.speed_of_sound), normalize_columns=True, include_spherical_spreading=True)
                result = gridless_covariance_fit(target[i], batch["mics"][i], grid.points, cfg,
                    initial_map=initial, n_sources=int(continuous["sources"]), steps=int(continuous["steps"]),
                    lr=float(continuous["learning_rate"]),
                    splat_sigma_m=None if float(continuous["splat_sigma"]) <= 0 else float(continuous["splat_sigma"]),
                    off_diagonal=bool(continuous["off_diagonal"]), sparsity_weight=float(continuous["sparsity"]))
                fits.append(result)
                with torch.no_grad():
                    H = steering_matrix(batch["mics"][i], result.positions, cfg)
                    prediction = (H * result.powers.to(H.dtype).unsqueeze(0)) @ H.conj().T
                    scores.append(float(old.benchmark.best_scaled_rel_error(target[i], prediction)))
                    numpy_scores.append(full_residual_numpy(target[i].numpy(), prediction.numpy()))
                saved_fits.append({"positions": result.positions.tolist(), "powers": result.powers.tolist()})
            shape, fp = old._per_observation_metrics(torch.stack([r.source_map for r in fits]), batch["target_power"])
            sparse_shape, sparse_fp = old._per_observation_metrics(torch.stack(sparse_maps), batch["target_power"])
            old_values = reference["per_method"]["Gridless-CF"]
            off_diagonal = [r.final_error for r in fits]
            discrepancies = {}
            for name, actual, expected in (
                ("shape_l1", shape, old_values["shape_l1"]), ("fp_m20", fp, old_values["fp_m20"]),
                ("off_diagonal_csm", off_diagonal, old_values["csm_rel_error"]),
                ("sparse_shape_l1", sparse_shape, reference["per_method"]["Sparse-CF"]["shape_l1"]),
                ("sparse_fp_m20", sparse_fp, reference["per_method"]["Sparse-CF"]["fp_m20"]),
            ):
                discrepancies[name] = compare(actual, expected, plan["replay_absolute_tolerance"], name)
            discrepancies["independent_full_residual"] = compare(scores, numpy_scores,
                plan["independent_residual_absolute_tolerance"], "full residual")
            families.append({"case": case, "observation_sha256": tensor_sha, "shape_l1": shape, "fp_m20": fp,
                "old_off_diagonal_residual": off_diagonal, "full_csm_residual": scores,
                "independent_full_csm_residual": numpy_scores, "max_discrepancies": discrepancies,
                "continuous_source_fits": saved_fits})
            print(f"seed={seed} stream={stream['name']} family={case} checked={len(scores)}", flush=True)
        streams[stream["name"]] = {"families": families}
    write_new(output, {"schema_version": 1, "seed": seed, "original_protocol_sha256": protocol_sha,
        "correction_protocol_sha256": digest(PLAN), "original_result_sha256": plan["original_results"][str(seed)],
        "versions": {"python": platform.python_version(), "numpy": np.__version__, "torch": torch.__version__},
        "streams": streams})


def aggregate():
    plan, protocol, _ = checked_plan()
    summary = {f: {} for f in protocol["source_families"]}
    inputs_used = []
    per_family = {f: [] for f in summary}
    per_stream = {s["name"]: [] for s in protocol["confirmatory_streams"]}
    max_delta = 0.0
    for seed in plan["seeds"]:
        path = OUT / f"seed_{seed}.json"
        result = load(path)
        if result["correction_protocol_sha256"] != digest(PLAN) or result["seed"] != seed:
            raise ValueError("correction receipt mismatch")
        inputs_used.append({"seed": seed, "path": path.relative_to(PACKAGE).as_posix(), "sha256": digest(path)})
        family_means = {f: [] for f in summary}
        for stream, data in result["streams"].items():
            all_scores = []
            for block in data["families"]:
                family_means[block["case"]].append(statistics.fmean(block["full_csm_residual"]))
                all_scores.extend(block["full_csm_residual"])
                max_delta = max(max_delta, *block["max_discrepancies"].values())
            per_stream[stream].append(statistics.fmean(all_scores))
        for family, values in family_means.items():
            per_family[family].append(statistics.fmean(values))
    summary = {f: old.seed_ci(values) for f, values in per_family.items()}
    write_new(PACKAGE / "evidence/gridless_full_csm_correction_compact.json", {
        "schema_version": 1, "scope": "evaluation-only correction of Gridless-CF, same fits and observations",
        "correction_protocol_sha256": digest(PLAN), "input_results": inputs_used,
        "summary_by_family": summary, "summary_by_stream": {s: old.seed_ci(v) for s, v in per_stream.items()},
        "max_verification_difference": max_delta, "observation_count": 1536,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("freeze", "run", "aggregate"))
    parser.add_argument("--seed", type=int)
    cli = parser.parse_args()
    if cli.command == "freeze":
        freeze()
    elif cli.command == "run":
        run_seed(cli.seed)
    else:
        aggregate()
