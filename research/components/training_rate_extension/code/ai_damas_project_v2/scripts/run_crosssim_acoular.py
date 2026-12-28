"""Independent-simulator cross-check: evaluate the locked policies on Acoular data.

Observations are synthesized by Acoular's time-domain pipeline (fractional-delay
point-source propagation, finite snapshots, Welch CSM, uncorrelated mic noise)
for the same array geometry, scan grid, and frequency band as the Stage-1
benchmark; every method then inverts with the *benchmark's* steering model, so
any forward-convention mismatch is shared model error, which is exactly what an
independent-simulator test should expose.

Source class is restricted to what both simulators express exactly: sparse
monopole sets, including an in-phase fully coherent pair (rank-1 sub-block).
Models are loaded from the five-seed benchmark checkpoints; nothing is
retrained or re-selected. Round-7 evaluation uses eval_seed_shift=900000,
disjoint from every stream used for selection or prior audits.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

spec = importlib.util.spec_from_file_location(
    "tb", REPO / "scripts" / "train_submission_synthetic_benchmark.py"
)
tb = importlib.util.module_from_spec(spec)
sys.modules["tb"] = tb
spec.loader.exec_module(tb)

import acoular  # noqa: E402

CROSS_EVAL_SEED_SHIFT = 900_000
EXPECTED_CONDITIONING_CONTRACT = "observable_only_v1"
EXPECTED_CSM_PAIR = ("Learned-Prior+CSMRefine", "Learned-Unrolled+CSMRefine")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_round7_policy(protocol_path: Path, policy_lock_path: Path) -> dict[str, Any]:
    """Bind Acoular evaluation to the amended protocol and pre-test policy lock."""
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    lock = json.loads(policy_lock_path.read_text(encoding="utf-8"))
    if not isinstance(protocol, dict) or not isinstance(lock, dict):
        raise ValueError("protocol and policy lock must be JSON objects")

    protocol_sha256 = sha256_file(protocol_path)
    if lock.get("lock_type") != "round7_oracle_free_policy_lock":
        raise ValueError("not a Round-7 oracle-free policy lock")
    if lock.get("protocol_id") != protocol.get("protocol_id"):
        raise ValueError("policy lock protocol_id does not match the protocol")
    if lock.get("protocol_sha256") != protocol_sha256:
        raise ValueError("policy lock protocol_sha256 does not match the supplied protocol")
    if lock.get("conditioning_contract") != EXPECTED_CONDITIONING_CONTRACT:
        raise ValueError("policy lock is not observable-only")
    if lock.get("test_results_read_before_lock") is not False:
        raise ValueError("policy lock does not attest pre-test selection")
    amendment_ids = [
        str(item["amendment_id"])
        for item in protocol.get("amendments", [])
        if isinstance(item, dict) and item.get("amendment_id")
    ]
    if list(map(str, lock.get("protocol_amendment_ids", []))) != amendment_ids:
        raise ValueError("policy lock protocol amendment chain mismatch")
    if not str(lock.get("created_at", "")).strip():
        raise ValueError("policy lock is missing created_at")
    if re.fullmatch(r"[0-9a-f]{64}", str(lock.get("generator_sha256", ""))) is None:
        raise ValueError("policy lock is missing generator_sha256")
    if re.fullmatch(r"[0-9a-f]{7,40}", str(lock.get("implementation_commit", ""))) is None:
        raise ValueError("policy lock is missing implementation_commit")
    prior_lock = str(protocol.get("policy_lock_lineage", {}).get("prior_policy_lock_sha256", ""))
    if str(lock.get("prior_policy_lock_sha256", "")) != prior_lock:
        raise ValueError("policy lock lineage mismatch")

    training = protocol.get("training", {})
    selection = protocol.get("policy_selection", {})
    crosssim = protocol.get("fresh_test_streams", {}).get("acoular_crosssim", {})
    if bool(training.get("case_conditioned", True)):
        raise ValueError("Round-7 protocol training contract must be observable-only")
    if bool(crosssim.get("model_receives_source_kind", True)):
        raise ValueError("Round-7 Acoular protocol must forbid source-kind input")
    shift = int(crosssim.get("eval_seed_shift", -1))
    if shift != CROSS_EVAL_SEED_SHIFT:
        raise ValueError(f"Acoular eval_seed_shift must be {CROSS_EVAL_SEED_SHIFT}")

    refine_steps = int(training.get("refine_steps", -1))
    if refine_steps <= 0 or int(selection.get("development_refine_steps", -1)) != refine_steps:
        raise ValueError("development refinement steps are not bound to the training policy")
    if int(lock.get("development_refine_steps", -1)) != refine_steps:
        raise ValueError("policy lock refinement steps do not match the protocol")
    if int(crosssim.get("refine_steps", -1)) != refine_steps:
        raise ValueError("Acoular refinement steps do not match the locked policy")
    eval_per_case = int(crosssim.get("eval_per_case", -1))
    if eval_per_case <= 0:
        raise ValueError("Acoular eval_per_case must be positive and protocol-bound")

    selected_map = str(lock.get("selected_source_map_method", ""))
    selected_csm = str(lock.get("selected_csm_method", ""))
    if selected_map not in {str(item) for item in selection.get("map_candidates", [])}:
        raise ValueError("policy lock selected_source_map_method is not a declared candidate")
    if selected_csm not in {str(item) for item in selection.get("csm_candidates", [])}:
        raise ValueError("policy lock selected_csm_method is not a declared candidate")
    if tuple(map(str, protocol.get("causal_comparison", {}).get("matched_pair", []))) != EXPECTED_CSM_PAIR:
        raise ValueError("protocol matched CSM pair is not the required Prior/Unrolled comparison")

    seeds = [int(seed) for seed in training.get("seeds", [])]
    if len(seeds) != 5 or len(set(seeds)) != 5:
        raise ValueError("Round-7 Acoular evidence requires five unique protocol seeds")
    return {
        "protocol": protocol,
        "lock": lock,
        "protocol_sha256": protocol_sha256,
        "policy_lock_sha256": sha256_file(policy_lock_path),
        "selected_source_map_method": selected_map,
        "selected_csm_method": selected_csm,
        "seeds": seeds,
        "eval_seed_shift": shift,
        "refine_steps": refine_steps,
        "eval_per_case": eval_per_case,
    }


def locked_source_map(
    method: str,
    prior_maps: torch.Tensor,
    unrolled_maps: torch.Tensor,
) -> torch.Tensor:
    """Materialize exactly the source-map branch named in the policy lock."""
    if method == "Learned-Prior-Net":
        return prior_maps
    if method == "Learned-Unrolled-Net":
        return unrolled_maps
    match = re.fullmatch(r"Learned-(Prior|Unrolled)\+Sharpen([0-9]+(?:\.[0-9]+)?)", method)
    if match is None:
        raise ValueError(f"unsupported locked source-map method {method!r}")
    base = prior_maps if match.group(1) == "Prior" else unrolled_maps
    return tb.sharpen_source_maps(base, float(match.group(2)))


def crosssim_conditioning_indices(args, batch_size: int, diagnostic_fixed_family: str | None) -> torch.Tensor | None:
    """Return no family input for deployment, or one fixed label for a diagnostic.

    The cross-simulator source kind is ground truth and must never select the
    model's conditioning channel.  A legacy oracle checkpoint can only be
    probed with one explicitly chosen label shared by *all* cross-sim samples.
    """
    if not bool(getattr(args, "case_conditioned", False)):
        return None
    if diagnostic_fixed_family is None:
        raise ValueError(
            "Legacy oracle checkpoint requires --oracle-diagnostic-fixed-family; "
            "the Acoular source kind is never used to choose conditioning."
        )
    if diagnostic_fixed_family not in tb.CASES:
        raise ValueError(f"unknown diagnostic family {diagnostic_fixed_family!r}")
    fixed_index = list(tb.CASES).index(diagnostic_fixed_family)
    return torch.full((int(batch_size),), fixed_index, dtype=torch.long)


def synth_acoular_csm(
    mic_xyz: np.ndarray,
    src_xyz: np.ndarray,
    mix: np.ndarray,
    freq_hz: float,
    fs: float,
    block: int,
    duration_s: float,
    noise_rms: float,
    c_sound: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, float]:
    """Return (M x M CSM at the FFT bin nearest freq_hz, bin frequency)."""
    n_src, n_base = mix.shape
    n_samples = int(round(fs * duration_s))
    white = rng.standard_normal((n_base, n_samples))
    signals = mix @ white  # (n_src, T), covariance mix @ mix.T per sample

    mg = acoular.MicGeom(pos_total=mic_xyz.T.astype(float))
    env = acoular.Environment(c=float(c_sound))
    sources = []
    for i in range(n_src):
        ts = acoular.TimeSamples(data=signals[i][:, None], sample_freq=float(fs))
        gen = acoular.GenericSignalGenerator(source=ts)
        sources.append(
            acoular.PointSource(
                signal=gen,
                mics=mg,
                env=env,
                loc=(float(src_xyz[i, 0]), float(src_xyz[i, 1]), float(src_xyz[i, 2])),
            )
        )
    if noise_rms > 0.0:
        noise = acoular.UncorrelatedNoiseSource(
            signal=acoular.WNoiseGenerator(
                sample_freq=float(fs), num_samples=n_samples, rms=float(noise_rms), seed=int(rng.integers(1, 2**31))
            ),
            mics=mg,
        )
        sources.append(noise)
    mixed = acoular.SourceMixer(sources=sources)
    ps = acoular.PowerSpectra(source=mixed, block_size=int(block), window="Hanning", overlap="50%", cached=False)
    freqs = ps.fftfreq()
    k = int(np.argmin(np.abs(freqs - freq_hz)))
    csm = np.array(ps.csm[k], dtype=np.complex128)
    return csm, float(freqs[k])


def draw_sources(kind: str, grid, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pick grid-snapped source pixels and a real mixing matrix; return (pixels, xyz, mix)."""
    pts = grid.points
    n_pix = pts.shape[0]
    min_sep = 0.28  # meters, keeps sources resolvable on the coarse grid

    def sample_pixels(k: int) -> list[int]:
        chosen: list[int] = []
        for _ in range(500):
            cand = int(rng.integers(0, n_pix))
            if all(np.linalg.norm(pts[cand, :2] - pts[c, :2]) >= min_sep for c in chosen):
                chosen.append(cand)
            if len(chosen) == k:
                return chosen
        raise RuntimeError("could not place sources with min separation")

    if kind == "points3":
        px = sample_pixels(3)
        amps = 10.0 ** (rng.uniform(-4.5, 0.0, size=3) / 20.0)
        mix = np.diag(amps)
    elif kind == "coherent_pair":
        px = sample_pixels(3)
        a1 = 10.0 ** (rng.uniform(-3.0, 0.0) / 20.0)
        a2 = a1 * 10.0 ** (rng.uniform(-4.0, 0.0) / 20.0)
        a3 = 10.0 ** (rng.uniform(-6.0, -1.0) / 20.0)
        mix = np.zeros((3, 2))
        mix[0, 0] = a1
        mix[1, 0] = a2  # shares the first base signal: fully coherent, in phase
        mix[2, 1] = a3
    else:
        raise ValueError(kind)
    return np.asarray(px, dtype=int), pts[px].copy(), mix


def make_cross_observation(kind: str, grid, mic_t, grid_t, args, aco_cfg, rng) -> dict:
    px, src_xyz, mix = draw_sources(kind, grid, rng)
    n_pix = grid.points.shape[0]
    powers = np.sum(mix**2, axis=1)
    target_power = torch.zeros(n_pix, dtype=torch.float32)
    for p, w in zip(px, powers):
        target_power[int(p)] += float(w)
    S_sub = mix @ mix.T
    target_cov = torch.zeros((n_pix, n_pix), dtype=torch.complex64)
    for i, pi in enumerate(px):
        for j, pj in enumerate(px):
            target_cov[int(pi), int(pj)] = complex(S_sub[i, j])

    freq_choices = tb.parse_floats(args.frequencies)
    center = float(rng.choice(freq_choices))
    freq_want = center * float(rng.uniform(1.0 - float(args.frequency_jitter), 1.0 + float(args.frequency_jitter)))
    noise_rms = float(aco_cfg.noise_frac) * float(np.sum(np.sqrt(powers)))
    C_np, freq_bin = synth_acoular_csm(
        mic_t.numpy().astype(float),
        src_xyz,
        mix,
        freq_want,
        aco_cfg.fs,
        aco_cfg.block,
        aco_cfg.duration_s,
        noise_rms,
        float(args.speed_of_sound),
        rng,
    )
    m = C_np.shape[0]
    tr = float(np.real(np.trace(C_np))) / max(m, 1)
    C = torch.as_tensor(C_np / max(tr, 1e-30), dtype=torch.complex64)

    H = tb.make_steering(mic_t, grid_t, freq_bin, args)
    P = tb.psf_matrix(H)
    bf = tb.positive_sum_normalize(tb.beamform(C, H, remove_diagonal=False).float()[None, :])[0]
    bf_dr = tb.positive_sum_normalize(tb.beamform(C, H, remove_diagonal=True).float()[None, :])[0]
    return {
        "case": kind,
        "kind": kind,
        "frequency_hz": float(freq_bin),
        "frequency_norm": float((freq_bin - min(freq_choices)) / max(max(freq_choices) - min(freq_choices), 1.0)),
        "noise_power": float(noise_rms),
        "H": H,
        "P": P,
        "C": C,
        "mic_positions": mic_t,
        "bf": bf,
        "bf_dr": bf_dr,
        "target_power": target_power,
        "target_covariance": target_cov,
    }


def eval_seed(
    ckpt_path: Path,
    aco_cfg,
    per_case: int,
    device: str,
    policy: dict[str, Any],
    expected_seed: int,
    *,
    allow_oracle_family_diagnostic: bool = False,
    oracle_diagnostic_fixed_family: str | None = None,
) -> list[dict]:
    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    contract = tb.validate_checkpoint_conditioning(
        checkpoint,
        allow_oracle_family_diagnostic=bool(allow_oracle_family_diagnostic),
    )
    args = SimpleNamespace(**checkpoint["args"])
    args.allow_oracle_family_diagnostic = bool(allow_oracle_family_diagnostic)
    if int(args.seed) != int(expected_seed):
        raise ValueError(
            f"{ckpt_path}: checkpoint seed {int(args.seed)} does not match requested seed {int(expected_seed)}"
        )
    if str(contract["mode"]) != EXPECTED_CONDITIONING_CONTRACT:
        raise ValueError(f"{ckpt_path}: checkpoint is not observable-only Round-7 evidence")
    if bool(args.case_conditioned):
        raise ValueError(f"{ckpt_path}: checkpoint consumes a source-family oracle")
    if int(args.refine_steps) != int(policy["refine_steps"]):
        raise ValueError(
            f"{ckpt_path}: checkpoint refine_steps={int(args.refine_steps)} does not match "
            f"locked policy value {int(policy['refine_steps'])}"
        )
    grid = tb.rectangular_scan_grid(
        width_m=float(args.scan_width),
        height_m=float(args.scan_height),
        nx=int(args.grid_nx),
        ny=int(args.grid_ny),
        distance_m=float(args.scan_distance),
    )
    mics = tb.circular_array(radius_m=float(args.array_radius), n_mics=int(args.n_mics))
    mic_t = torch.as_tensor(mics, dtype=torch.float32)
    grid_t = torch.as_tensor(grid.points, dtype=torch.float32)

    prior, head = tb.load_models_from_checkpoint(
        args,
        grid,
        checkpoint,
        allow_oracle_family_diagnostic=bool(allow_oracle_family_diagnostic),
    )
    blackboxes = {}
    all_factories = tb.blackbox_factories(args, grid, gate_by_flags=False)
    for name, state in (checkpoint.get("blackbox_states") or {}).items():
        if state is None or name not in all_factories:
            continue
        model = all_factories[name][0]()
        model.load_state_dict(state)
        model.eval()
        blackboxes[name] = model
    unrolled = tb.ConditionedUnrolledNet(
        grid.shape,
        n_layers=int(args.unrolled_layers),
        channels=int(args.unrolled_prox_channels),
        case_conditioned=bool(args.case_conditioned),
    )
    unrolled.load_state_dict(checkpoint["unrolled_state"])
    unrolled.eval()
    unrolled_head = tb.LowRankCoherentHead(grid.shape, rank=int(args.rank), channels=int(args.head_channels))
    unrolled_head.load_state_dict(checkpoint["unrolled_head_state"])
    unrolled_head.eval()

    rng = np.random.default_rng(int(args.seed) + int(policy["eval_seed_shift"]))
    rows_out: list[dict] = []
    for kind in ("points3", "coherent_pair"):
        obs_rows = [
            make_cross_observation(kind, grid, mic_t, grid_t, args, aco_cfg, rng) for _ in range(per_case)
        ]
        batch = tb.stack_rows(obs_rows)
        case_idx = crosssim_conditioning_indices(args, len(obs_rows), oracle_diagnostic_fixed_family)

        damas = torch.stack(
            [tb.damas_projected_gradient(y, P, n_iter=int(args.damas_iter), use_fista=True) for y, P in zip(batch["bf"], batch["Ps"])]
        )
        cleansc = torch.stack(
            [tb.clean_sc(C, H, n_iter=int(args.clean_sc_iter), loop_gain=float(args.clean_sc_loop_gain)) for C, H in zip(batch["Cs"], batch["Hs"])]
        )
        sparse = torch.stack(
            [
                tb.sparse_covariance_fit(C, H, n_iter=int(args.sparse_cf_iter), sparsity=float(args.sparse_cf_sparsity), off_diagonal=bool(args.sparse_cf_offdiag))
                for C, H in zip(batch["Cs"], batch["Hs"])
            ]
        )
        sbl = torch.stack(
            [
                tb.sparse_bayesian_covariance_fit(
                    C, H, n_iter=int(args.sbl_cf_iter), outer_iter=int(args.sbl_cf_outer_iter), sparsity=float(args.sbl_cf_sparsity),
                    reweight_eps=float(args.sbl_cf_reweight_eps), off_diagonal=bool(args.sbl_cf_offdiag),
                )
                for C, H in zip(batch["Cs"], batch["Hs"])
            ]
        )
        lrcf_maps, lrcf_err = [], []
        for i, (C, H) in enumerate(zip(batch["Cs"], batch["Hs"])):
            fit = tb.fit_low_rank_csm(
                C, H, rank=int(args.low_rank_cf_rank), steps=int(args.low_rank_cf_steps), lr=float(args.low_rank_cf_lr),
                seed=int(args.seed) + CROSS_EVAL_SEED_SHIFT + 80_000 + i,
                sparsity_weight=float(args.low_rank_cf_sparsity), tv_weight=float(args.low_rank_cf_tv), grid_shape=grid.shape,
            )
            lrcf_maps.append(fit.source_power)
            lrcf_err.append(float(fit.final_error))
        lrcf_t = torch.stack(lrcf_maps)
        gcf_maps, gcf_err = [], []
        for i, (C, mpos, init_map) in enumerate(zip(batch["Cs"], batch["mics"], sparse)):
            res = tb.gridless_covariance_fit(
                C, mpos, grid_t,
                tb.ForwardModelConfig(
                    frequency_hz=float(batch["frequency_hz"][i]), speed_of_sound=float(args.speed_of_sound),
                    normalize_columns=True, include_spherical_spreading=True,
                ),
                initial_map=init_map, n_sources=int(args.gridless_cf_sources), steps=int(args.gridless_cf_steps),
                lr=float(args.gridless_cf_lr),
                splat_sigma_m=None if float(args.gridless_cf_splat_sigma) <= 0.0 else float(args.gridless_cf_splat_sigma),
                off_diagonal=bool(args.gridless_cf_offdiag), sparsity_weight=float(args.gridless_cf_sparsity),
            )
            gcf_maps.append(res.source_map)
            gcf_err.append(float(res.final_error))
        gcf_t = torch.stack(gcf_maps)

        with torch.no_grad():
            prior_maps = prior(tb.prior_inputs(batch, args.prior_input), batch["frequency_norm"], case_idx)
            prior_Ls = head(tb.positive_sum_normalize(prior_maps))
            unr_maps = unrolled(batch["bf"], batch["Ps"], batch["frequency_norm"], case_idx)
            unr_Ls = unrolled_head(tb.positive_sum_normalize(unr_maps))
            policy_map = locked_source_map(
                str(policy["selected_source_map_method"]), prior_maps, unr_maps
            )
        prior_refined_maps, prior_refined_err = [], []
        unrolled_refined_maps, unrolled_refined_err = [], []
        for i, (H, C) in enumerate(zip(batch["Hs"], batch["Cs"])):
            prior_map, prior_C_ref = tb.refine_with_csm_prior(C, H, prior_maps[i], prior_Ls[i], args)
            unrolled_map, unrolled_C_ref = tb.refine_with_csm_prior(C, H, unr_maps[i], unr_Ls[i], args)
            prior_refined_maps.append(prior_map)
            unrolled_refined_maps.append(unrolled_map)
            prior_refined_err.append(float(tb.best_scaled_rel_error(C, prior_C_ref).detach()))
            unrolled_refined_err.append(float(tb.best_scaled_rel_error(C, unrolled_C_ref).detach()))
        prior_refined_t = torch.stack(prior_refined_maps)
        unrolled_refined_t = torch.stack(unrolled_refined_maps)

        method_maps = {
            "BF": batch["bf"],
            "BF-DR": batch["bf_dr"],
            "DAMAS-PGD": damas,
            "CLEAN-SC": cleansc,
            "Sparse-CF": sparse,
            "SBL-CF": sbl,
            "LowRank-CF": lrcf_t,
            "Gridless-CF": gcf_t,
            str(policy["selected_source_map_method"]): policy_map,
            "Learned-Prior+CSMRefine": prior_refined_t,
            "Learned-Unrolled+CSMRefine": unrolled_refined_t,
        }
        refined_errors = {
            "Learned-Prior+CSMRefine": prior_refined_err,
            "Learned-Unrolled+CSMRefine": unrolled_refined_err,
        }
        csm_errors: dict[str, list[float]] = {m: [] for m in method_maps}
        for i, (H, C) in enumerate(zip(batch["Hs"], batch["Cs"])):
            for m, maps in method_maps.items():
                if m == "LowRank-CF":
                    csm_errors[m].append(lrcf_err[i])
                elif m == "Gridless-CF":
                    csm_errors[m].append(gcf_err[i])
                elif m in refined_errors:
                    csm_errors[m].append(refined_errors[m][i])
                else:
                    csm_errors[m].append(float(tb.best_scaled_rel_error(C, tb.csm_from_power(H, maps[i])).detach()))
        for m, maps in method_maps.items():
            row = tb.map_metrics(kind, m, maps, batch["target_power"], csm_errors[m], grid)
            row["seed"] = int(args.seed)
            row["conditioning_mode"] = str(contract["mode"])
            row["deployment_evidence_eligible"] = bool(contract["deployment_evidence_eligible"])
            row["oracle_diagnostic_fixed_family"] = oracle_diagnostic_fixed_family
            row["locked_policy_map"] = m == str(policy["selected_source_map_method"])
            row["locked_policy_csm"] = m == str(policy["selected_csm_method"])
            rows_out.append(row)
    return rows_out


TRADITIONAL = ("BF", "BF-DR", "DAMAS-PGD", "CLEAN-SC", "Sparse-CF", "SBL-CF", "LowRank-CF", "Gridless-CF")


def main() -> None:
    ap = argparse.ArgumentParser()
    evidence_root = REPO.parents[1] / "evidence"
    ap.add_argument("--protocol", type=Path, default=evidence_root / "round7_protocol.json")
    ap.add_argument("--policy-lock", type=Path, default=evidence_root / "round7_policy_lock.json")
    ap.add_argument("--checkpoint-root", type=Path, default=Path("outputs/submission_synthetic_v7"))
    ap.add_argument("--seeds", default="17,23,41,59,83")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--per-case", type=int, default=8)
    ap.add_argument("--fs", type=float, default=12800.0)
    ap.add_argument("--block", type=int, default=1024)
    ap.add_argument("--duration-s", type=float, default=10.0)
    ap.add_argument("--noise-frac", type=float, default=0.05)
    ap.add_argument("--device", default="cpu")
    ap.add_argument(
        "--allow-oracle-family-diagnostic",
        action="store_true",
        help="Permit a legacy family-conditioned checkpoint as diagnostic-only evidence.",
    )
    ap.add_argument(
        "--oracle-diagnostic-fixed-family",
        choices=list(tb.CASES),
        default=None,
        help="One fixed label for all samples in an explicitly allowed legacy oracle diagnostic.",
    )
    cli = ap.parse_args()

    if bool(cli.allow_oracle_family_diagnostic) or cli.oracle_diagnostic_fixed_family is not None:
        raise ValueError("Round-7 locked Acoular evidence must use observable-only checkpoints")
    policy = load_round7_policy(cli.protocol, cli.policy_lock)
    requested_seeds = [int(s) for s in str(cli.seeds).split(",") if s]
    if requested_seeds != list(policy["seeds"]):
        raise ValueError(
            f"Acoular evidence seeds must exactly match protocol order {policy['seeds']}; got {requested_seeds}"
        )
    if int(cli.per_case) != int(policy["eval_per_case"]):
        raise ValueError(
            f"Acoular per-case budget must be {policy['eval_per_case']}; got {int(cli.per_case)}"
        )

    aco_cfg = SimpleNamespace(fs=cli.fs, block=cli.block, duration_s=cli.duration_s, noise_frac=cli.noise_frac)
    cli.out.mkdir(parents=True, exist_ok=True)

    all_rows: list[dict] = []
    checkpoint_inputs = []
    for seed in requested_seeds:
        ckpt = cli.checkpoint_root / f"seed_{seed}" / "learned_prior.pt"
        print(f"=== seed {seed}: {ckpt}")
        checkpoint_inputs.append({"seed": seed, "file": ckpt.name, "sha256": sha256_file(ckpt)})
        rows = eval_seed(
            ckpt,
            aco_cfg,
            int(cli.per_case),
            cli.device,
            policy,
            seed,
            allow_oracle_family_diagnostic=bool(cli.allow_oracle_family_diagnostic),
            oracle_diagnostic_fixed_family=cli.oracle_diagnostic_fixed_family,
        )
        all_rows.extend(rows)
        for r in rows:
            print(
                f"  {r['case']:14s} {r['method']:44s} shape {r['shape_l1']:.3f}  fp {r['fp_m20']:.3f}  csm {r['csm_rel_error']:.3f}"
            )

    with (cli.out / "rows.json").open("w") as f:
        json.dump(all_rows, f, indent=1)
    with (cli.out / "rows.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)

    # Per-seed relative gains of the pre-test locked policy outputs over the
    # per-metric best traditional method.
    policy_metric = {
        "shape_l1": str(policy["selected_source_map_method"]),
        "fp_m20": str(policy["selected_source_map_method"]),
        "csm_rel_error": str(policy["selected_csm_method"]),
    }
    summary = {}
    for kind in ("points3", "coherent_pair", "pooled"):
        summary[kind] = {}
        for metric in ("shape_l1", "fp_m20", "csm_rel_error"):
            per_seed_gain = []
            seeds = sorted({r["seed"] for r in all_rows})
            for seed in seeds:
                sel = [
                    r
                    for r in all_rows
                    if r["seed"] == seed and (kind == "pooled" or r["case"] == kind)
                ]
                best_trad = min(np.mean([r[metric] for r in sel if r["method"] == m]) for m in TRADITIONAL)
                pol = np.mean([r[metric] for r in sel if r["method"] == policy_metric[metric]])
                per_seed_gain.append(float(1.0 - pol / max(best_trad, 1e-12)))
            summary[kind][metric] = {
                "mean_gain": float(np.mean(per_seed_gain)),
                "worst_seed_gain": float(np.min(per_seed_gain)),
                "per_seed": per_seed_gain,
            }
    deployment_eligible = all(bool(r["deployment_evidence_eligible"]) for r in all_rows)
    conditioning_modes = sorted({str(r["conditioning_mode"]) for r in all_rows})
    summary["conditioning_contract"] = conditioning_modes[0] if len(conditioning_modes) == 1 else "mixed"
    summary["eval_seed_shift"] = int(policy["eval_seed_shift"])
    summary["per_case"] = int(cli.per_case)
    summary["refine_steps"] = int(policy["refine_steps"])
    summary["selected_source_map_method"] = str(policy["selected_source_map_method"])
    summary["selected_csm_method"] = str(policy["selected_csm_method"])
    summary["matched_csm_methods"] = list(EXPECTED_CSM_PAIR)
    summary["deployment_evidence_eligible"] = deployment_eligible
    summary["deployment_claims_allowed"] = deployment_eligible
    summary["evidence_scope"] = "deployment" if deployment_eligible else "oracle_diagnostic_only"
    summary["evidence_manifest"] = {
        "conditioning_modes": conditioning_modes,
        "uses_crosssim_source_kind_for_conditioning": False,
        "oracle_diagnostic_fixed_family": cli.oracle_diagnostic_fixed_family,
        "protocol_id": policy["protocol"].get("protocol_id"),
        "protocol_sha256": policy["protocol_sha256"],
        "policy_lock_sha256": policy["policy_lock_sha256"],
        "policy_lock_created_at": policy["lock"]["created_at"],
        "policy_lock_generator_sha256": policy["lock"]["generator_sha256"],
        "implementation_commit": policy["lock"]["implementation_commit"],
        "prior_policy_lock_sha256": policy["lock"]["prior_policy_lock_sha256"],
        "protocol_amendment_ids": policy["lock"]["protocol_amendment_ids"],
        "selected_source_map_method": policy["selected_source_map_method"],
        "selected_csm_method": policy["selected_csm_method"],
        "checkpoint_inputs": checkpoint_inputs,
        "acoular_version": str(getattr(acoular, "__version__", "unknown")),
        "per_case": int(cli.per_case),
        "fs": float(cli.fs),
        "block": int(cli.block),
        "duration_s": float(cli.duration_s),
        "noise_frac": float(cli.noise_frac),
        "refine_steps": int(policy["refine_steps"]),
        "deployment_evidence_eligible": deployment_eligible,
        "deployment_claims_allowed": deployment_eligible,
        "evidence_scope": "deployment" if deployment_eligible else "oracle_diagnostic_only",
    }
    with (cli.out / "summary.json").open("w") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
