"""Reproduce measured adaptation locally from licensed pairwise spectra.

This additive entry point calls the historical preprocessing and training code.
It never changes historical outputs or runs the unused learned-step schedule.
The output contains private data and adapted weights and must not be published.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT.parents[1]
sys.path.insert(0, str(ROOT / "src"))
import run_measured_strict_heldout_training as strict
import run_labview_psd_projection_method_control as psd
from aero_loc_ml.labview_pairwise import build_pairwise_csm, project_csm_stack_to_psd


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def state_digest(state):
    value = hashlib.sha256(b"synthetic-adapter-state-v1\0")
    for key, tensor in sorted(state.items()):
        array = tensor.detach().cpu().contiguous().numpy()
        value.update(key.encode() + b"\0" + str(array.dtype).encode() + b"\0")
        value.update(json.dumps(list(array.shape)).encode() + b"\0" + array.tobytes())
    return value.hexdigest()


def write_new(path, value):
    with Path(path).open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write("\n")


def compare_states(actual, expected):
    if actual.keys() != expected.keys():
        raise ValueError("Model state keys differ")
    maximum = 0.0
    exact = True
    for key in actual:
        first, second = actual[key].cpu(), expected[key].cpu()
        if not torch.isfinite(first).all() or not torch.isfinite(second).all():
            raise ValueError("Non-finite model state")
        torch.testing.assert_close(first, second, rtol=1e-5, atol=1e-6)
        maximum = max(maximum, float((first - second).abs().max()))
        exact = exact and torch.equal(first, second)
    return {"maximum_absolute_difference": maximum, "bitwise_equal": exact,
            "rtol": 1e-5, "atol": 1e-6}


def run(cli):
    started = time.perf_counter()
    protocol_path = cli.protocol.resolve()
    psd_path = cli.psd_protocol.resolve()
    protocol = strict.common.load_json(protocol_path)
    psd_protocol = strict.common.load_json(psd_path)
    if cli.seed not in (91, 92, 93):
        raise ValueError("Use one of the original adaptation seeds")
    if protocol["training"]["measured_finetune_steps"] != 300:
        raise ValueError("Historical adaptation budget changed")
    output = cli.output.resolve()
    if output.exists() and not cli.verify_existing:
        raise FileExistsError("Choose a fresh local replay directory")
    if cli.verify_existing:
        for name in ("clipping_proxy_csm.npz", "adapted.pt", "private_adapted_factors.npz"):
            if not (output / name).is_file():
                raise ValueError("Verification requires a completed local adaptation and factor export")
        if (output / "receipt.json").exists():
            raise FileExistsError("Existing verification receipt must not be overwritten")
    pair_root = cli.pair_root.resolve()
    tree_sha, count = psd.pairwise_tree_sha256(pair_root)
    if count != 528 or tree_sha != psd_protocol["input"]["pairwise_tree_sha256"]:
        raise ValueError("Pair files do not match the pinned input version")
    synthetic = strict.t2r.load_experiment_checkpoint(cli.synthetic_checkpoint)
    if cli.synthetic_state_manifest is None:
        if digest(cli.synthetic_checkpoint) != protocol["synthetic_checkpoint"]["sha256"]:
            raise ValueError("Synthetic initialization checkpoint differs")
    else:
        manifest = strict.common.load_json(cli.synthetic_state_manifest)
        if (manifest["source_checkpoint_sha256"] != protocol["synthetic_checkpoint"]["sha256"]
                or manifest["packaged_checkpoint_sha256"] != digest(cli.synthetic_checkpoint)
                or manifest["model_state_sha256"] != state_digest(synthetic["model_state"])):
            raise ValueError("Sanitized synthetic initialization does not match its state manifest")
    if not cli.verify_existing:
        output.mkdir(parents=True, exist_ok=False)
    print(json.dumps({"stage": "input_verified", "pair_files": count}), flush=True)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(cli.seed)
    np.random.seed(cli.seed)
    frequencies, raw = build_pairwise_csm(pair_root, n_mics=32,
        pressure_ref=2e-5, phase_sign=-1.0)
    raw_sha = psd.canonical_input_sha256(frequencies, raw)
    if raw_sha != psd_protocol["input"]["canonical_matrix_sha256"]:
        raise ValueError("Reassembled Hermitian matrices differ from the pinned source")
    corrected, diagnostics = project_csm_stack_to_psd(raw,
        eigenvalue_floor_fraction=0.0, diagonal_loading_fraction=1e-8)
    corrected = np.asarray(corrected, dtype=np.complex64)
    proxy_path = output / "clipping_proxy_csm.npz"
    if cli.verify_existing:
        existing = np.load(proxy_path, allow_pickle=False)
        np.testing.assert_array_equal(existing["freqs"], frequencies)
        np.testing.assert_array_equal(existing["csm"], corrected)
    else:
        np.savez_compressed(proxy_path, freqs=frequencies, csm=corrected)
    parity = None
    if cli.reference_csm is not None:
        reference = np.load(cli.reference_csm, allow_pickle=False)
        np.testing.assert_array_equal(frequencies, reference["freqs"])
        expected = reference["csm"]
        maximum = float(np.max(np.abs(corrected - expected)))
        relative = float(np.linalg.norm(corrected - expected) / np.linalg.norm(expected))
        tolerance = 8 * np.finfo(np.float32).eps
        if relative > tolerance or maximum > tolerance * float(np.abs(expected).max()):
            raise ValueError("Regenerated proxy CSM exceeds historical eigensolver tolerance")
        parity = {"maximum_absolute_difference": maximum,
                  "relative_frobenius_difference": relative,
                  "relative_tolerance": float(tolerance)}
    args = strict._configured_args(protocol, synthetic, cli.seed, "cpu")
    args.input, args.out = str(proxy_path), str(output)
    device = torch.device("cpu")
    dataset = strict._build_dataset(args, device, protocol)
    split = strict.common.validate_dataset_and_split(dataset["row_meta"], protocol)
    cfg = strict.t2r.WindTurbineExperimentConfig(scan_nx=args.grid_nx,
        scan_ny=args.grid_ny, speed_of_sound_m_s=args.speed_of_sound)
    _, grid = strict.t2r.build_wind_turbine_geometry(cfg)
    synthetic_model = strict.t2r.load_adapter_from_checkpoint(synthetic, args, cfg, grid, device)
    adapted = strict.t2r.make_adapter(args, cfg, grid, device)
    adapted.load_state_dict(synthetic_model.state_dict())
    if cli.verify_existing:
        saved = torch.load(output / "adapted.pt", map_location="cpu", weights_only=True)
        if saved["seed"] != cli.seed:
            raise ValueError("Existing replay seed differs")
        adapted.load_state_dict(saved["model_state"])
        history = None
    else:
        print(json.dumps({"stage": "adaptation_started", "steps": args.finetune_steps,
                          "train_rows": len(split["train_indices"])}), flush=True)
        history = strict.t2r.finetune_real_model(adapted, dataset,
            split["train_indices"], args, cfg, grid, device)
        torch.save({"model_state": adapted.state_dict(), "seed": cli.seed,
                    "scope": "private local replay, not for redistribution"}, output / "adapted.pt")
    state_parity = None
    if cli.reference_checkpoint is not None:
        reference = strict.t2r.load_experiment_checkpoint(cli.reference_checkpoint)
        state_parity = compare_states(adapted.state_dict(), reference["model_state"])
    adapted.eval()
    factors = []
    with torch.no_grad():
        for index in range(len(dataset["row_meta"])):
            batch = strict.t2r.real_batch(dataset, np.asarray([index]), device)
            factor = strict.t2r.predict_factors(adapted, batch)[0]
            if not torch.isfinite(factor).all():
                raise ValueError("Adapted factor is non-finite")
            factors.append(factor.cpu().numpy())
    factor_path = output / "private_adapted_factors.npz"
    if cli.verify_existing:
        np.testing.assert_array_equal(np.load(factor_path)["factors"], np.stack(factors))
    else:
        np.savez_compressed(factor_path, factors=np.stack(factors))
    code = {}
    for module in tuple(sys.modules.values()):
        filename = getattr(module, "__file__", None)
        if filename:
            path = Path(filename).resolve()
            if path.is_relative_to(ROOT) and path.suffix == ".py" and path.is_file():
                code[path.relative_to(ROOT).as_posix()] = digest(path)
    result = {"status": "complete", "purpose": "local adaptation reproduction",
        "not_new_experiment": True, "seed": cli.seed,
        "protocol_sha256": digest(protocol_path), "psd_protocol_sha256": digest(psd_path),
        "pair_tree_sha256": tree_sha, "raw_matrix_sha256": raw_sha,
        "synthetic_checkpoint_sha256": digest(cli.synthetic_checkpoint),
        "synthetic_state_sha256": state_digest(synthetic["model_state"]),
        "adapted_state_sha256": state_digest(adapted.state_dict()),
        "split": split, "feature_contract": dataset["strict_feature_contract"],
        "history": history, "verification_of_existing_replay": cli.verify_existing,
        "proxy_parity": parity, "adapted_state_parity": state_parity,
        "adaptation_updates": args.finetune_steps, "factor_rows": len(factors),
        "source_bindings": code, "runtime_seconds": time.perf_counter() - started,
        "omitted_stage": "Learned step-size schedule is not used by the PC/Conventional comparison.",
        "preprocessing_diagnostics": diagnostics}
    write_new(output / "receipt.json", result)
    print(json.dumps({"status": "complete", "seconds": result["runtime_seconds"],
                      "state_parity": state_parity}), flush=True)
    return result


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--pair-root", type=Path, required=True)
    cli.add_argument("--synthetic-checkpoint", type=Path, required=True)
    cli.add_argument("--synthetic-state-manifest", type=Path,
        help="State-identity manifest for the path-sanitized synthetic checkpoint.")
    cli.add_argument("--protocol", type=Path, default=PACKAGE / "evidence/measured_strict_heldout_protocol.json")
    cli.add_argument("--psd-protocol", type=Path, default=PACKAGE / "evidence/labview_psd_projection_method_control_protocol.json")
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--seed", type=int, required=True)
    cli.add_argument("--reference-csm", type=Path)
    cli.add_argument("--reference-checkpoint", type=Path)
    cli.add_argument("--verify-existing", action="store_true",
        help="Verify completed local weights/factors after a bookkeeping interruption. No retraining.")
    return cli


if __name__ == "__main__":
    run(parser().parse_args())
