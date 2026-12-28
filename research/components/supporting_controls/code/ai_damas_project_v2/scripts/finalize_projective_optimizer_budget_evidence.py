#!/usr/bin/env python
"""Attach strictly verified serial-timing descriptives to optimizer evidence."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any, Iterable

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
PACKAGE_ROOT = ROOT.parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import aggregate_projective_optimizer_budget_control as aggregate  # noqa: E402
import render_projective_optimizer_budget_control as renderer  # noqa: E402
import run_projective_optimizer_budget_control as runner  # noqa: E402


T_CRITICAL_95_DF7 = 2.3646242510102993


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def descriptive_ci(values: Iterable[float]) -> dict[str, Any]:
    array = np.asarray(list(values), dtype=np.float64)
    if array.shape != (8,) or not np.all(np.isfinite(array)):
        raise ValueError("serial-timing descriptives require eight finite seed means")
    mean = float(np.mean(array))
    half = T_CRITICAL_95_DF7 * float(np.std(array, ddof=1) / math.sqrt(array.size))
    return {
        "values": [float(value) for value in array],
        "mean": mean,
        "ci95": [mean - half, mean + half],
    }


def _check_close(observed: float, expected: float, label: str) -> None:
    if not math.isclose(float(observed), float(expected), rel_tol=2e-12, abs_tol=2e-12):
        raise ValueError(f"{label} does not reproduce the frozen aggregate")


def attach_serial_timing_descriptives(
    compact: dict[str, Any],
    protocol: dict[str, Any],
    protocol_sha: str,
    lock: dict[str, Any],
    lock_sha: str,
    timing_paths: list[Path],
) -> dict[str, Any]:
    renderer.validate_compact(compact)
    if compact.get("protocol_sha256") != protocol_sha:
        raise ValueError("compact/protocol hash mismatch")
    if compact.get("development_lock_sha256") != lock_sha:
        raise ValueError("compact/development-lock hash mismatch")
    if lock.get("protocol_sha256") != protocol_sha:
        raise ValueError("development lock belongs to another protocol")
    if "serial_timing_descriptives" in compact:
        raise ValueError("compact is already finalized")

    seeds = [int(seed) for seed in compact["confirmatory_seeds"]]
    if seeds != [int(seed) for seed in protocol["confirmatory_seeds"]]:
        raise ValueError("confirmatory seed order changed")
    listed = {int(row["seed"]): row for row in compact["timing_replay_results"]}
    if sorted(listed) != sorted(seeds) or len(listed) != len(seeds):
        raise ValueError("compact timing manifest is incomplete")
    paths_by_seed: dict[int, Path] = {}
    results_by_seed: dict[int, dict[str, Any]] = {}
    for path in timing_paths:
        payload = json.loads(path.read_text(encoding="utf-8"))
        seed = int(payload.get("seed", -1))
        if seed in paths_by_seed:
            raise ValueError(f"duplicate timing seed: {seed}")
        if seed not in listed:
            raise ValueError(f"unexpected timing seed: {seed}")
        record = listed[seed]
        if path.stat().st_size != int(record["bytes"]):
            raise ValueError(f"timing byte count changed for seed {seed}")
        if sha256_file(path) != str(record["sha256"]):
            raise ValueError(f"timing SHA-256 changed for seed {seed}")
        aggregate._validate_result(
            payload,
            phase="timing",
            seed=seed,
            protocol_sha=protocol_sha,
            lock_sha=lock_sha,
        )
        if payload.get("development_lock_sha256") != lock_sha:
            raise ValueError(f"timing development-lock binding changed for seed {seed}")
        if payload.get("trained_state_cache_sha256") != record.get(
            "trained_state_cache_sha256"
        ):
            raise ValueError(f"timing trained-state binding changed for seed {seed}")
        paths_by_seed[seed] = path
        results_by_seed[seed] = payload
    if sorted(paths_by_seed) != sorted(seeds):
        raise ValueError("timing result set is incomplete")

    representations = tuple(runner.REPRESENTATIONS)
    time80_seed_means = {representation: [] for representation in representations}
    target_seed_means: list[float] = []
    selected_elapsed_seed_means = {representation: [] for representation in representations}
    selected_updates_seed_means = {representation: [] for representation in representations}
    maximum_slack = 0.0
    per_seed: list[dict[str, Any]] = []
    frozen_per_seed = {
        int(row["seed"]): row for row in compact["equal_wall_clock_per_seed"]
    }

    for seed in seeds:
        rows = aggregate._paired_rows(results_by_seed[seed])
        expected_keys = {
            (stream, origin, case, "adam", representation)
            for stream in [str(item["name"]) for item in protocol["confirmatory_streams"]]
            for origin in aggregate.base_origins(protocol)
            for case in protocol["source_families"]
            for representation in representations
        }
        if set(rows) != expected_keys:
            raise ValueError(f"timing arm manifest changed for seed {seed}")
        time80 = {representation: [] for representation in representations}
        targets: list[float] = []
        selected_elapsed = {representation: [] for representation in representations}
        selected_updates = {representation: [] for representation in representations}
        slacks: list[float] = []
        selected_objective = {representation: [] for representation in representations}
        for stream in [str(item["name"]) for item in protocol["confirmatory_streams"]]:
            for origin in aggregate.base_origins(protocol):
                for case in protocol["source_families"]:
                    indexed = {
                        representation: aggregate._trajectory_index(
                            rows[(stream, origin, case, "adam", representation)]
                        )
                        for representation in representations
                    }
                    pair_time80 = {
                        representation: float(indexed[representation][80]["elapsed_seconds"])
                        for representation in representations
                    }
                    target = math.sqrt(
                        pair_time80["legacy"] * pair_time80["power_coherence"]
                    )
                    targets.append(target)
                    for representation in representations:
                        time80[representation].append(pair_time80[representation])
                        endpoint = aggregate._closest_endpoint(indexed[representation], target)
                        elapsed = float(endpoint["elapsed_seconds"])
                        updates = int(endpoint["gradient_evaluations"])
                        selected_elapsed[representation].append(elapsed)
                        selected_updates[representation].append(updates)
                        selected_objective[representation].append(float(endpoint["objective"]))
                        slacks.append(abs(elapsed - target) / target)

        expected_pairs = (
            len(protocol["confirmatory_streams"])
            * len(aggregate.base_origins(protocol))
            * len(protocol["source_families"])
        )
        if len(targets) != expected_pairs:
            raise ValueError(f"timing pair count changed for seed {seed}")
        row = {
            "seed": seed,
            "time_to_80_seconds_mean": {
                representation: float(np.mean(time80[representation]))
                for representation in representations
            },
            "equal_time_target_seconds_mean": float(np.mean(targets)),
            "selected_elapsed_seconds_mean": {
                representation: float(np.mean(selected_elapsed[representation]))
                for representation in representations
            },
            "selected_gradient_evaluations_mean": {
                representation: float(np.mean(selected_updates[representation]))
                for representation in representations
            },
            "maximum_relative_endpoint_slack": float(max(slacks)),
        }
        frozen = frozen_per_seed[seed]
        _check_close(
            row["equal_time_target_seconds_mean"],
            frozen["target_seconds_mean"],
            f"seed {seed} target",
        )
        for representation in representations:
            _check_close(
                row["selected_elapsed_seconds_mean"][representation],
                frozen[f"{representation}_elapsed_seconds_mean"],
                f"seed {seed} {representation} elapsed",
            )
            _check_close(
                row["selected_gradient_evaluations_mean"][representation],
                frozen[f"{representation}_gradient_evaluations_mean"],
                f"seed {seed} {representation} updates",
            )
            _check_close(
                float(np.mean(selected_objective[representation])),
                frozen[f"{representation}_objective"],
                f"seed {seed} {representation} objective",
            )
            time80_seed_means[representation].append(
                row["time_to_80_seconds_mean"][representation]
            )
            selected_elapsed_seed_means[representation].append(
                row["selected_elapsed_seconds_mean"][representation]
            )
            selected_updates_seed_means[representation].append(
                row["selected_gradient_evaluations_mean"][representation]
            )
        _check_close(
            row["maximum_relative_endpoint_slack"],
            frozen["maximum_relative_timing_slack"],
            f"seed {seed} maximum slack",
        )
        target_seed_means.append(row["equal_time_target_seconds_mean"])
        maximum_slack = max(maximum_slack, row["maximum_relative_endpoint_slack"])
        per_seed.append(row)

    tolerance = float(protocol["timing_replay"]["maximum_relative_endpoint_slack"])
    if maximum_slack > tolerance:
        raise RuntimeError("serial timing endpoint slack exceeds the frozen tolerance")
    frozen_summary = compact["equal_wall_clock_summary"]
    _check_close(
        float(np.mean(target_seed_means)),
        frozen_summary["target_seconds_mean"],
        "pooled target",
    )
    for representation in representations:
        _check_close(
            float(np.mean(selected_updates_seed_means[representation])),
            frozen_summary[f"{representation}_gradient_evaluations_mean"],
            f"pooled {representation} updates",
        )
    _check_close(
        maximum_slack,
        frozen_summary["maximum_relative_timing_slack"],
        "pooled maximum slack",
    )

    finalized = dict(compact)
    finalized["serial_timing_descriptives"] = {
        "scope": "single-process single-thread paired replay with counterbalanced arm order",
        "inference_unit": "confirmatory seed",
        "seed_count": len(seeds),
        "matched_pairs_per_seed": expected_pairs,
        "time_to_80_seconds": {
            representation: descriptive_ci(time80_seed_means[representation])
            for representation in representations
        },
        "equal_time_target_seconds": descriptive_ci(target_seed_means),
        "selected_at_equal_time": {
            representation: {
                "elapsed_seconds": descriptive_ci(
                    selected_elapsed_seed_means[representation]
                ),
                "gradient_evaluations": descriptive_ci(
                    selected_updates_seed_means[representation]
                ),
            }
            for representation in representations
        },
        "maximum_relative_endpoint_slack": maximum_slack,
        "maximum_allowed_relative_endpoint_slack": tolerance,
        "per_seed": per_seed,
    }
    if not runner.recursive_finite(finalized):
        raise FloatingPointError("finalized compact contains NaN or infinity")
    return finalized


def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-compact", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--development-lock", type=Path, required=True)
    parser.add_argument("--timing-results", nargs="+", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    cli = parser.parse_args(argv)
    if cli.out.exists():
        raise FileExistsError(f"refusing to overwrite {cli.out}")
    compact = json.loads(cli.base_compact.read_text(encoding="utf-8"))
    protocol, protocol_sha = runner.load_json_snapshot(cli.protocol)
    runner.validate_protocol(protocol, allow_draft=False)
    lock, lock_sha = runner.load_json_snapshot(cli.development_lock)
    finalized = attach_serial_timing_descriptives(
        compact,
        protocol,
        protocol_sha,
        lock,
        lock_sha,
        cli.timing_results,
    )
    finalized["release_finalization"] = {
        "base_compact_sha256": sha256_file(cli.base_compact),
        "base_compact_bytes": cli.base_compact.stat().st_size,
        "finalizer_hash_mode": "text_lf_v1",
        "finalizer_sha256": runner.sha256_file(
            Path(__file__).resolve(), hash_mode="text_lf_v1"
        ),
    }
    if not runner.recursive_finite(finalized):
        raise FloatingPointError("release-finalized compact contains NaN or infinity")
    cli.out.parent.mkdir(parents=True, exist_ok=True)
    cli.out.write_text(
        json.dumps(finalized, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(cli.out)
    return finalized


if __name__ == "__main__":
    main()
