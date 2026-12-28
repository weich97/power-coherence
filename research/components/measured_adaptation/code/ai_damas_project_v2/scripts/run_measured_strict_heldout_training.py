"""Train and evaluate the union-22 strict held-out measured pipeline.

The runner reuses one frozen synthetic-only checkpoint, fine-tunes only on the
59-row training complement, learns an explicitly unanchored Adam schedule, and
evaluates the disjoint 16-row residual and six-row injection-background sets.
"""
from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import measured_strict_heldout_common as common  # noqa: E402


def _import_script(module_name: str, filename: str):
    spec = importlib.util.spec_from_file_location(module_name, SCRIPT_DIR / filename)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot import {filename}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


t2r = _import_script("strict_heldout_t2r", "train_turbine_synthetic_to_real.py")


RESIDUAL_METHODS = (
    "BF-DR",
    t2r.CLEAN_SC_COLUMN,
    t2r.SPARSE_CF_COLUMN,
    t2r.LOW_RANK_CF_COLUMN,
    "Synthetic-only ML",
    "Real-adapted ML",
    t2r.UNROLLED_COLUMN,
)


def _validate_runtime_refinement_contract(args, protocol: dict[str, Any]) -> None:
    expected = {
        "loss_matrix": "offdiag",
        "train_scale_mode": "nonnegative",
        "refine_csm_weight": 1.0,
        "refine_rotor_weight": 1.0,
        "refine_sparsity_weight": 0.03,
        "refine_tv_weight": 0.02,
        "refine_anchor_weight": 0.0,
        "unrolled_csm_weight": 1.0,
        "unrolled_rotor_weight": 1.0,
        "unrolled_sparsity_weight": 0.03,
        "unrolled_tv_weight": 0.02,
        "unrolled_adam_beta1": 0.9,
        "unrolled_adam_beta2": 0.999,
        "unrolled_adam_eps": 1e-8,
        "unrolled_refine_steps": 80,
        "unrolled_refine_lr": 0.05,
        "unrolled_optimizer": "adam",
        "low_rank_cf_steps": 80,
        "low_rank_cf_restarts": 8,
        "low_rank_cf_jitter": 0.2,
        "low_rank_cf_lr": 0.05,
        "rank": 16,
    }
    actual = {key: getattr(args, key, None) for key in expected}
    if actual != expected:
        raise ValueError(f"runtime refinement objective differs from the frozen contract: {actual}")
    shared = protocol["shared_refinement_objective_contract"]
    if shared["anchor_mode"] != "none" or float(shared["anchor_weight"]) != 0.0:
        raise ValueError("frozen shared refinement unexpectedly activates an anchor")


def _protocol_sha(path: Path) -> str:
    return common.sha256_file(path)


def _configured_args(protocol: dict[str, Any], synthetic_checkpoint: dict[str, Any], seed: int, device: str):
    saved = dict(synthetic_checkpoint["args"])
    expected = protocol["training"]["synthetic_checkpoint_args"]
    for key, value in expected.items():
        if saved.get(key) != value:
            raise ValueError(
                f"synthetic checkpoint argument {key}={saved.get(key)!r}; expected {value!r}"
            )
    training = protocol["training"]
    baselines = protocol["measured_baselines"]
    saved.update(
        {
            "input": str(common.resolve_package_path(protocol["private_proxy_input"]["path"])),
            "out": str(common.training_root(protocol, seed)),
            "synthetic_checkpoint": str(
                common.resolve_package_path(protocol["synthetic_checkpoint"]["path"])
            ),
            "real_adapted_checkpoint": None,
            "synthetic_steps": 0,
            "finetune_steps": int(training["measured_finetune_steps"]),
            "unrolled_refine_steps": int(training["refinement_steps"]),
            "unrolled_train_steps": int(training["schedule_training_updates"]),
            "unrolled_batch_size": int(training["schedule_batch_size"]),
            "unrolled_refine_lr": float(training["initial_step_size"]),
            "unrolled_train_lr": float(training["schedule_training_lr"]),
            "unrolled_optimizer": str(training["optimizer"]),
            "unrolled_anchor_mode": str(training["unrolled_anchor_mode"]),
            "unrolled_anchor_weight": float(training["unrolled_anchor_weight"]),
            "rank": int(training["rank"]),
            "channels": int(training["channels"]),
            "clean_sc_iter": int(baselines["clean_sc"]["iterations"]),
            "clean_sc_loop_gain": float(baselines["clean_sc"]["loop_gain"]),
            "clean_sc_remove_diagonal": bool(baselines["clean_sc"]["diagonal_removed"]),
            "sparse_cf_iter": int(baselines["sparse_cf"]["iterations"]),
            "sparse_cf_sparsity": float(baselines["sparse_cf"]["sparsity"]),
            "sparse_cf_offdiag": bool(baselines["sparse_cf"]["offdiagonal_objective"]),
            "low_rank_cf_steps": int(baselines["low_rank_cf"]["steps"]),
            "low_rank_cf_restarts": int(baselines["low_rank_cf"]["restarts"]),
            "low_rank_cf_lr": float(baselines["low_rank_cf"]["learning_rate"]),
            "low_rank_cf_jitter": float(baselines["low_rank_cf"]["jitter"]),
            "metrics_only": True,
            "eval_train_metrics": False,
            "val_stride": 5,
            "val_band_center": None,
            "seed": int(seed),
            "device": str(device),
        }
    )
    args = argparse.Namespace(**saved)
    if t2r.unrolled_anchor_mode(args) != "none" or float(args.unrolled_anchor_weight) != 0.0:
        raise ValueError("strict held-out training must be explicitly unanchored")
    if int(args.rank) != 16 or int(args.unrolled_refine_steps) != 80:
        raise ValueError("strict held-out rank/refinement contract changed")
    _validate_runtime_refinement_contract(args, protocol)
    return args


def apply_strict_feature_contract(
    dataset: dict[str, Any], protocol: dict[str, Any]
) -> dict[str, Any]:
    """Use only the 59 measured training rows for frequency standardization."""
    split = common.validate_dataset_and_split(dataset["row_meta"], protocol)
    contract = protocol["measured_feature_contract"]
    if str(protocol["training"]["synthetic_checkpoint_args"]["condition_mode"]) != "frequency_xy":
        raise ValueError("strict feature rewrite requires frequency_xy conditioning")
    condition_maps = dataset.get("condition_maps")
    if not isinstance(condition_maps, torch.Tensor) or condition_maps.ndim != 3:
        raise ValueError("strict measured dataset lacks condition-map channels")
    train_log_frequency = np.log10(
        np.asarray(
            [
                float(dataset["row_meta"][index]["frequency_hz"])
                for index in split["train_indices"]
            ],
            dtype=np.float64,
        )
    )
    mean = float(np.mean(train_log_frequency))
    std = float(np.std(train_log_frequency))
    if not np.isclose(mean, float(contract["frequency_log10_mean"]), rtol=0.0, atol=1e-12):
        raise ValueError("strict train-only frequency mean changed")
    if not np.isclose(std, float(contract["frequency_log10_std"]), rtol=0.0, atol=1e-12):
        raise ValueError("strict train-only frequency standard deviation changed")
    all_log_frequency = np.log10(
        np.maximum(
            np.asarray(
                [float(row["frequency_hz"]) for row in dataset["row_meta"]],
                dtype=np.float64,
            ),
            1e-6,
        )
    )
    standardized = torch.as_tensor(
        (all_log_frequency - mean) / max(std, 1e-6),
        dtype=condition_maps.dtype,
        device=condition_maps.device,
    )
    rewritten = condition_maps.clone()
    rewritten[:, 0, :] = standardized[:, None]
    dataset["condition_maps"] = rewritten
    identity = {
        "condition_mode": "frequency_xy",
        "frequency_transform": "log10_hz",
        "standardization_train_indices": split["train_indices"],
        "frequency_log10_mean": mean,
        "frequency_log10_std": std,
        "held_out_rows_contribute_to_feature_statistics": False,
    }
    dataset["strict_feature_contract"] = identity
    return identity


def _build_dataset(args, device: torch.device, protocol: dict[str, Any]):
    real_args = SimpleNamespace(
        input=args.input,
        grid_nx=args.grid_nx,
        grid_ny=args.grid_ny,
        speed_of_sound=args.speed_of_sound,
        steering_mode=args.steering_mode,
        sample_mode="legacy",
        centers=args.centers,
        max_samples=None,
        condition_mode=args.condition_mode,
        global_feature_mode=args.global_feature_mode,
        eigenmap_channels=args.eigenmap_channels,
        eigenmap_mode=args.eigenmap_mode,
    )
    dataset = t2r.build_dataset(real_args, device)
    apply_strict_feature_contract(dataset, protocol)
    return dataset


def preflight(
    protocol_path: Path,
    seed: int,
    *,
    device_name: str = "cpu",
    require_output_absent: bool = True,
) -> dict[str, Any]:
    protocol = common.load_protocol(protocol_path)
    if int(seed) not in common.EXPECTED_SEEDS:
        raise ValueError(f"seed {seed} is outside the frozen 91/92/93 set")
    if str(device_name) != "cpu":
        raise ValueError("private measured training is frozen to the local CPU")
    root = common.training_root(protocol, seed)
    incomplete_root = root.with_name(f".{root.name}.incomplete")
    if require_output_absent and root.exists():
        raise FileExistsError(f"formal seed output already exists: {root}")
    if require_output_absent and incomplete_root.exists():
        raise FileExistsError(
            f"an incomplete seed directory must be inspected before retry: {incomplete_root}"
        )

    synthetic_path = common.resolve_package_path(protocol["synthetic_checkpoint"]["path"])
    synthetic = t2r.load_experiment_checkpoint(synthetic_path)
    args = _configured_args(protocol, synthetic, seed, device_name)
    dataset = _build_dataset(args, torch.device(device_name), protocol)
    split = common.validate_dataset_and_split(dataset["row_meta"], protocol)
    if len(split["train_indices"]) != 59:
        raise AssertionError("strict held-out training set is not 59 rows")
    return {
        "protocol_id": protocol["protocol_id"],
        "protocol_sha256": _protocol_sha(protocol_path),
        "seed": int(seed),
        "device": str(device_name),
        "split_counts": {"train": 59, "residual_test": 16, "injection_test": 6, "union_test": 22},
        "row_manifest_sha256": split["row_manifest_sha256"],
        "split_index_manifest_sha256": split["split_index_manifest_sha256"],
        "feature_contract": dataset["strict_feature_contract"],
        "output_absent": not root.exists(),
    }


def _evaluate_subset(
    name: str,
    indices: list[int],
    synthetic_model,
    adapted_model,
    schedule,
    dataset: dict[str, Any],
    args,
    cfg,
    grid,
    *,
    nonlearned_seed: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    eval_args = copy.copy(args)
    eval_args.seed = int(nonlearned_seed)
    rows: list[dict[str, Any]] = []
    rows.extend(t2r.evaluate_real_csm(synthetic_model, dataset, indices, "BF-DR", eval_args, cfg, grid, split=name))
    rows.extend(
        t2r.evaluate_real_csm(
            synthetic_model, dataset, indices, t2r.CLEAN_SC_COLUMN, eval_args, cfg, grid, split=name
        )
    )
    rows.extend(
        t2r.evaluate_real_csm(
            synthetic_model, dataset, indices, t2r.SPARSE_CF_COLUMN, eval_args, cfg, grid, split=name
        )
    )
    rows.extend(
        t2r.evaluate_real_csm(
            synthetic_model, dataset, indices, t2r.LOW_RANK_CF_COLUMN, eval_args, cfg, grid, split=name
        )
    )
    rows.extend(
        t2r.evaluate_real_csm(
            synthetic_model, dataset, indices, "Synthetic-only ML", eval_args, cfg, grid, split=name
        )
    )
    rows.extend(
        t2r.evaluate_real_csm(
            adapted_model, dataset, indices, "Real-adapted ML", eval_args, cfg, grid, split=name
        )
    )
    rows.extend(
        t2r.evaluate_real_csm(
            adapted_model,
            dataset,
            indices,
            t2r.UNROLLED_COLUMN,
            eval_args,
            cfg,
            grid,
            split=name,
            unrolled_schedule=schedule,
        )
    )
    expected = len(indices) * len(RESIDUAL_METHODS)
    if len(rows) != expected:
        raise ValueError(f"{name} produced {len(rows)} rows; expected {expected}")
    if {row["method"] for row in rows} != set(RESIDUAL_METHODS):
        raise ValueError(f"{name} method panel changed")
    if {int(row["sample_index"]) for row in rows} != set(indices):
        raise ValueError(f"{name} sample panel changed")
    return rows, t2r.summarize_metric_rows(rows, split=name)


def _checkpoint_metadata(
    protocol: dict[str, Any], protocol_path: Path, seed: int, split: dict[str, Any]
) -> dict[str, Any]:
    return {
        "protocol_id": "measured_proxy_strict_heldout_union22_v1",
        "protocol_sha256": _protocol_sha(protocol_path),
        "training_seed": int(seed),
        "row_manifest_sha256": split["row_manifest_sha256"],
        "split_index_manifest_sha256": split["split_index_manifest_sha256"],
        "train_indices": split["train_indices"],
        "residual_test_indices": split["residual_test_indices"],
        "injection_test_indices": split["injection_test_indices"],
        "test_union_indices": split["test_union_indices"],
        "counts": {"train": 59, "residual_test": 16, "injection_test": 6, "test_union": 22},
        "unrolled_anchor_mode": "none",
        "unrolled_anchor_weight": 0.0,
        "measured_baselines": protocol["measured_baselines"],
        "measured_feature_contract": protocol["measured_feature_contract"],
        "learned_refiner_contract": protocol["learned_refiner_contract"],
        "shared_refinement_objective_contract": protocol[
            "shared_refinement_objective_contract"
        ],
    }


def validate_result(
    result: dict[str, Any], protocol: dict[str, Any], protocol_path: Path, *, validate_checkpoints: bool
) -> None:
    common.require_finite(result, label="training result")
    if result.get("experiment") != "measured_strict_heldout_training_seed":
        raise ValueError("training result experiment id changed")
    if result.get("protocol_id") != protocol["protocol_id"]:
        raise ValueError("training result protocol id changed")
    if result.get("protocol_sha256") != _protocol_sha(protocol_path):
        raise ValueError("training result protocol hash changed")
    if result.get("source_family_oracle_used") is not False:
        raise ValueError("training result used or ambiguously reports a source-family oracle")
    seed = int(result["seed"])
    if seed not in common.EXPECTED_SEEDS:
        raise ValueError("training result seed is outside the frozen set")
    expected_synthetic = {
        "path": protocol["synthetic_checkpoint"]["path"],
        "bytes": int(protocol["synthetic_checkpoint"]["bytes"]),
        "sha256": protocol["synthetic_checkpoint"]["sha256"],
    }
    if result.get("synthetic_checkpoint") != expected_synthetic:
        raise ValueError("training result synthetic-checkpoint identity changed")
    split = result["split"]
    expected_split_arrays = {
        "train_indices": list(common.EXPECTED_TRAIN_INDICES),
        "residual_test_indices": list(common.EXPECTED_RESIDUAL_INDICES),
        "injection_test_indices": [row[1] for row in common.EXPECTED_INJECTION_ROWS],
        "test_union_indices": list(common.EXPECTED_UNION_INDICES),
    }
    for key, expected in expected_split_arrays.items():
        if split.get(key) != expected:
            raise ValueError(f"training result exact split changed for {key}")
    if split.get("row_manifest_sha256") != common.EXPECTED_ROW_MANIFEST_SHA256:
        raise ValueError("training result row-manifest hash changed")
    if split.get("split_index_manifest_sha256") != common.EXPECTED_SPLIT_INDEX_MANIFEST_SHA256:
        raise ValueError("training result split-index manifest hash changed")
    if common.canonical_json_sha256(split.get("row_manifest")) != common.EXPECTED_ROW_MANIFEST_SHA256:
        raise ValueError("training result embedded row manifest changed")
    if set(split["train_indices"]) & set(split["test_union_indices"]):
        raise ValueError("training result leaks test rows into training")
    expected_training_contract = {
        "measured_finetune_steps": int(protocol["training"]["measured_finetune_steps"]),
        "schedule_training_updates": int(protocol["training"]["schedule_training_updates"]),
        "schedule_batch_size": int(protocol["training"]["schedule_batch_size"]),
        "refinement_steps": int(protocol["training"]["refinement_steps"]),
        "optimizer": str(protocol["training"]["optimizer"]),
        "initial_step_size": float(protocol["training"]["initial_step_size"]),
        "schedule_training_lr": float(protocol["training"]["schedule_training_lr"]),
        "rank": int(protocol["training"]["rank"]),
        "unrolled_anchor_mode": "none",
        "unrolled_anchor_weight": 0.0,
        "measured_baselines": protocol["measured_baselines"],
        "measured_feature_contract": protocol["measured_feature_contract"],
        "learned_refiner_contract": protocol["learned_refiner_contract"],
        "shared_refinement_objective_contract": protocol[
            "shared_refinement_objective_contract"
        ],
    }
    if result.get("training_contract") != expected_training_contract:
        raise ValueError("training result does not match the exact frozen training contract")
    expected_counts = {"residual_test": 16 * len(RESIDUAL_METHODS), "injection_test": 6 * len(RESIDUAL_METHODS)}
    for name, expected in expected_counts.items():
        rows = result["metric_records"][name]
        if len(rows) != expected:
            raise ValueError(f"training result {name} record count changed")
        if {row["method"] for row in rows} != set(RESIDUAL_METHODS):
            raise ValueError(f"training result {name} method panel changed")
        expected_indices = set(expected_split_arrays[f"{name}_indices"])
        actual_keys = [(row["method"], int(row["sample_index"])) for row in rows]
        expected_keys = {
            (method, sample_index)
            for method in RESIDUAL_METHODS
            for sample_index in expected_indices
        }
        if len(actual_keys) != len(set(actual_keys)) or set(actual_keys) != expected_keys:
            raise ValueError(f"training result {name} is not the complete method-by-row panel")
        if any(row.get("split") != name for row in rows):
            raise ValueError(f"training result {name} has a mislabeled record")
        frequencies = {
            int(row["dataset_index"]): float(row["frequency_hz"])
            for row in split["row_manifest"]
        }
        if any(
            not np.isclose(
                float(row["frequency_hz"]),
                frequencies[int(row["sample_index"])],
                rtol=0.0,
                atol=1e-12,
            )
            for row in rows
        ):
            raise ValueError(f"training result {name} frequency differs from the bound row manifest")
        recomputed = t2r.summarize_metric_rows(rows, split=name)
        if recomputed != result["metric_summaries"][name]:
            raise ValueError(f"training result {name} summary is not record-derived")
    if validate_checkpoints:
        for role, path_fn in (
            ("adapted", common.adapted_checkpoint_path),
            ("schedule", common.schedule_checkpoint_path),
        ):
            path = path_fn(protocol, seed)
            if not path.is_file():
                raise FileNotFoundError(f"formal {role} checkpoint is absent: {path}")
            identity = result["checkpoints"][role]
            if int(identity["bytes"]) != path.stat().st_size or identity["sha256"] != common.sha256_file(path):
                raise ValueError(f"formal {role} checkpoint identity changed")
            checkpoint = t2r.load_experiment_checkpoint(path)
            metadata = checkpoint.get("strict_heldout")
            if not isinstance(metadata, dict):
                raise ValueError(f"formal {role} checkpoint lacks strict split metadata")
            expected_metadata = _checkpoint_metadata(protocol, protocol_path, seed, split)
            if metadata != expected_metadata:
                raise ValueError(f"formal {role} checkpoint strict metadata changed")
            if checkpoint.get("args", {}).get("strict_heldout_union22") != expected_metadata:
                raise ValueError(f"formal {role} checkpoint args lack the union-22 manifest")


def run(protocol_path: Path, seed: int, *, device_name: str = "cpu") -> dict[str, Any]:
    preflight(protocol_path, seed, device_name=device_name, require_output_absent=True)
    protocol = common.load_protocol(protocol_path)
    if protocol.get("status") != "frozen_before_results":
        raise RuntimeError(
            "formal training is disabled until independent review changes the protocol "
            "status to frozen_before_results; use --preflight meanwhile"
        )
    device = torch.device(device_name)
    torch.set_num_threads(int(protocol["execution_plan"]["cpu_threads_per_process"]))
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    started = time.perf_counter()

    synthetic_path = common.resolve_package_path(protocol["synthetic_checkpoint"]["path"])
    synthetic_checkpoint = t2r.load_experiment_checkpoint(synthetic_path)
    args = _configured_args(protocol, synthetic_checkpoint, seed, device_name)
    dataset = _build_dataset(args, device, protocol)
    split = common.validate_dataset_and_split(dataset["row_meta"], protocol)
    union = set(split["test_union_indices"])
    if any(index in union for index in split["train_indices"]):
        raise AssertionError("test row reached the measured training index list")

    cfg = t2r.WindTurbineExperimentConfig(
        scan_nx=int(args.grid_nx),
        scan_ny=int(args.grid_ny),
        speed_of_sound_m_s=float(args.speed_of_sound),
    )
    _, grid = t2r.build_wind_turbine_geometry(cfg)
    synthetic_model = t2r.load_adapter_from_checkpoint(
        synthetic_checkpoint, args, cfg, grid, device
    )
    adapted_model = t2r.make_adapter(args, cfg, grid, device)
    adapted_model.load_state_dict(synthetic_model.state_dict())
    finetune_history = t2r.finetune_real_model(
        adapted_model, dataset, split["train_indices"], args, cfg, grid, device
    )
    schedule, schedule_history = t2r.train_unrolled_refine_schedule(
        adapted_model, dataset, split["train_indices"], args, cfg, grid, device
    )
    metadata = _checkpoint_metadata(protocol, protocol_path, seed, split)
    args.strict_heldout_union22 = metadata
    root = common.training_root(protocol, seed)
    incomplete_root = root.with_name(f".{root.name}.incomplete")
    incomplete_root.mkdir(parents=True, exist_ok=False)
    adapted_path = incomplete_root / "real_adapted.pt"
    schedule_path = incomplete_root / "unrolled_refine_schedule.pt"
    torch.save(
        {"model_state": adapted_model.state_dict(), "args": vars(args), "strict_heldout": metadata},
        adapted_path,
    )
    torch.save(
        {"schedule_state": schedule.state_dict(), "args": vars(args), "strict_heldout": metadata},
        schedule_path,
    )

    residual_rows, residual_summary = _evaluate_subset(
        "residual_test",
        split["residual_test_indices"],
        synthetic_model,
        adapted_model,
        schedule,
        dataset,
        args,
        cfg,
        grid,
        nonlearned_seed=int(protocol["training"]["nonlearned_seed"]),
    )
    injection_rows, injection_summary = _evaluate_subset(
        "injection_test",
        split["injection_test_indices"],
        synthetic_model,
        adapted_model,
        schedule,
        dataset,
        args,
        cfg,
        grid,
        nonlearned_seed=int(protocol["training"]["nonlearned_seed"]),
    )
    result = {
        "schema_version": 1,
        "experiment": "measured_strict_heldout_training_seed",
        "protocol_id": protocol["protocol_id"],
        "protocol_sha256": _protocol_sha(protocol_path),
        "seed": int(seed),
        "source_family_oracle_used": False,
        "synthetic_checkpoint": {
            "path": protocol["synthetic_checkpoint"]["path"],
            "bytes": synthetic_path.stat().st_size,
            "sha256": common.sha256_file(synthetic_path),
        },
        "split": split,
        "training_contract": {
            "measured_finetune_steps": int(args.finetune_steps),
            "schedule_training_updates": int(args.unrolled_train_steps),
            "schedule_batch_size": int(args.unrolled_batch_size),
            "refinement_steps": int(args.unrolled_refine_steps),
            "optimizer": str(args.unrolled_optimizer),
            "initial_step_size": float(args.unrolled_refine_lr),
            "schedule_training_lr": float(args.unrolled_train_lr),
            "rank": int(args.rank),
            "unrolled_anchor_mode": t2r.unrolled_anchor_mode(args),
            "unrolled_anchor_weight": float(args.unrolled_anchor_weight),
            "measured_baselines": protocol["measured_baselines"],
            "measured_feature_contract": protocol["measured_feature_contract"],
            "learned_refiner_contract": protocol["learned_refiner_contract"],
            "shared_refinement_objective_contract": protocol[
                "shared_refinement_objective_contract"
            ],
        },
        "histories": {"measured_finetune": finetune_history, "schedule": schedule_history},
        "metric_records": {
            "residual_test": residual_rows,
            "injection_test": injection_rows,
        },
        "metric_summaries": {
            "residual_test": residual_summary,
            "injection_test": injection_summary,
        },
        "checkpoints": {
            "adapted": {
                "relative_path": common.adapted_checkpoint_path(protocol, seed).relative_to(common.PACKAGE_ROOT).as_posix(),
                "bytes": adapted_path.stat().st_size,
                "sha256": common.sha256_file(adapted_path),
            },
            "schedule": {
                "relative_path": common.schedule_checkpoint_path(protocol, seed).relative_to(common.PACKAGE_ROOT).as_posix(),
                "bytes": schedule_path.stat().st_size,
                "sha256": common.sha256_file(schedule_path),
            },
        },
        "runtime_seconds": float(time.perf_counter() - started),
    }
    validate_result(result, protocol, protocol_path, validate_checkpoints=False)
    for role, checkpoint_path in (("adapted", adapted_path), ("schedule", schedule_path)):
        checkpoint = t2r.load_experiment_checkpoint(checkpoint_path)
        if checkpoint.get("strict_heldout") != metadata:
            raise ValueError(f"temporary {role} checkpoint strict metadata changed")
        if checkpoint.get("args", {}).get("strict_heldout_union22") != metadata:
            raise ValueError(f"temporary {role} checkpoint args lack the union-22 manifest")
    temporary_output = incomplete_root / "result.json"
    digest = common.atomic_write_json(temporary_output, result)
    incomplete_root.replace(root)
    output = common.training_result_path(protocol, seed)
    validate_result(result, protocol, protocol_path, validate_checkpoints=True)
    print(json.dumps({"result": str(output), "sha256": digest}, sort_keys=True))
    return result


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args(argv)
    if args.preflight:
        print(json.dumps(preflight(args.protocol, args.seed, device_name=args.device), indent=2, sort_keys=True))
    else:
        run(args.protocol, args.seed, device_name=args.device)


if __name__ == "__main__":
    main()
