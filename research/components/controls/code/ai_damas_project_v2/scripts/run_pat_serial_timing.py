"""Serial CPU replay of the fixed synthetic revision policies, with map checks."""
from __future__ import annotations

import argparse
import copy
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts')]
import run_pat_synthetic_evaluation as evaluation
dev = evaluation.dev
PROTOCOL = dev.PACKAGE / 'evidence/pat_serial_timing_protocol_v1.json'
OUTPUT = ROOT / 'outputs/pat_serial_timing_v1'


def freeze():
    protocol = dev.load_protocol()
    evaluation.verified_locks(protocol)
    paths = [Path(__file__), dev.FROZEN,
             evaluation.root_path(protocol) / 'evaluation_manifest.json',
             evaluation.root_path(protocol) / 'evaluation_compact.json']
    seed = protocol['evaluation_seeds'][0]
    for study in protocol['studies']:
        paths += [evaluation.root_path(protocol) / f'{study}_lock.json',
                  evaluation.root_path(protocol) / 'evaluation' / study / f'seed_{seed}' / 'result.json',
                  evaluation.root_path(protocol) / 'evaluation' / study / f'seed_{seed}' / 'maps.npz']
    result = dict(status='frozen_before_serial_timing', seed=seed, repetitions=3,
        warmups_per_configuration=1, batch_size=16, threads=1,
        geometries='Both registered evaluation geometries', families='All six registered families',
        scope='One fixed seed for host-dependent latency. No timing confidence interval across research seeds.',
        refinement_timing='Internal elapsed times at 0,20,80 include endpoint diagnostics, exclude CNN initialization and training. Whole-call time also retained.',
        lowrank_timing='Sequential per-observation pure-low-rank baseline, including its existing output construction. No batching-equivalence claim.',
        creation_time=datetime.now(timezone.utc).isoformat(), bindings=[dev.file_binding(p) for p in paths])
    dev.write_new(PROTOCOL, result)
    return result


def other_experiment_workers():
    if os.name != 'nt':
        raise RuntimeError('This registered timing check is for the Windows execution host')
    query = "Get-CimInstance Win32_Process | Where-Object { $_.Name -match '^python' -and $_.CommandLine -match 'run_pat_(measured|synthetic|acoular)' } | Select-Object ProcessId,CommandLine | ConvertTo-Json -Compress"
    output = subprocess.check_output(['powershell', '-NoProfile', '-Command', query], text=True).strip()
    values = json.loads(output) if output else []
    return values if isinstance(values, list) else [values]


def check_binding(item):
    if dev.budget.sha256_file(dev.PACKAGE / item['path']) != item['sha256']:
        raise ValueError('Timing input changed: ' + item['path'])


def verify_map(actual, expected):
    array = actual.detach().cpu().numpy() if isinstance(actual, torch.Tensor) else actual
    np.testing.assert_allclose(array, expected, rtol=1e-5, atol=1e-7)


def run(wait_for_measured=False):
    if wait_for_measured:
        measured = ROOT / 'outputs/pat_measured_controls_v1/evaluation_compact.json'
        while not measured.is_file() or other_experiment_workers():
            time.sleep(30)
    if other_experiment_workers():
        raise RuntimeError('Research workers still active. Serial timing is blocked.')
    timing = dev.read(PROTOCOL)
    for item in timing['bindings']:
        check_binding(item)
    OUTPUT.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    protocol = dev.load_protocol()
    locks = evaluation.verified_locks(protocol)
    seed = timing['seed']
    source = dev.read(dev.PACKAGE / protocol['source_protocol_path'])
    args = dev.budget.base.build_args(source, seed, 'cpu')
    grid, circular_mics, grid_t = dev.budget.base.engine.make_geometry(args)
    cache = protocol['caches'][str(seed)]
    check_binding(cache)
    trained, _, _ = dev.budget.load_trained_state_cache(dev.PACKAGE / cache['path'],
        protocol_sha=protocol['source_protocol_sha256'], seed=seed, args=args, grid=grid)
    rows = []
    historical = {study: np.load(evaluation.root_path(protocol) / 'evaluation' / study / f'seed_{seed}' / 'maps.npz')
                  for study in protocol['studies']}
    with (OUTPUT / 'timings.jsonl').open('x', encoding='utf-8') as log:
        def append(row):
            rows.append(row)
            log.write(json.dumps(row, allow_nan=False) + '\n')
            log.flush()
        for stream_index, stream in enumerate(protocol['evaluation_streams']):
            stream_args = copy.deepcopy(args)
            stream_args.eval_seed_shift = stream['eval_seed_shift']
            stream_args.eval_per_case = stream['eval_per_case']
            microphones, points = dev.budget.base.geometry_for_stream(stream, stream_args, grid, circular_mics, grid_t)
            batches = dev.budget.base.engine.fixed_eval_batches(stream_args, grid, microphones, points)
            for family_index, (family, batch) in enumerate(batches.items()):
                if other_experiment_workers():
                    raise RuntimeError('Another research worker started during timing')
                prefix = f"{stream['geometry']}_{family}"
                target = dev.budget.base.engine.normalize_nonnegative_power(batch['target_power'])
                for study in ('initialization', 'block_rates'):
                    config = protocol['studies'][study]
                    for origin_index, origin in enumerate(config['origins']):
                        for repetition in range(-1, timing['repetitions']):
                            with torch.no_grad():
                                started = time.perf_counter()
                                if origin == 'deterministic':
                                    parts = [dev.swap.beamform_then_factor_origin(batch['Cs'][i:i+1], batch['Hs'][i],
                                             **protocol['deterministic_initialization']) for i in range(len(target))]
                                    q, factor = torch.cat([p[0] for p in parts]), torch.cat([p[1] for p in parts])
                                    native = 'legacy'
                                else:
                                    prior, head, native, adapter = trained[origin]
                                    q, factor = dev.budget.base.engine.initializer_outputs(prior, head, batch, adapter)
                                init_seconds = time.perf_counter() - started
                                started = time.perf_counter()
                                states, anchor, checks = dev.matched_state(batch['Cs'], batch['Hs'], q, factor, native,
                                    config['anchor_weight'], protocol['same_s0_tolerance'])
                                conversion_seconds = time.perf_counter() - started
                            order = list(dev.REPRESENTATIONS)
                            if (repetition + stream_index + family_index + origin_index) % 2:
                                order.reverse()
                            for representation in order:
                                for strategy, selected in locks[study]['selected'][representation].items():
                                    started = time.perf_counter()
                                    fit = dev.refine(batch['Cs'], batch['Hs'], *states[representation],
                                        representation=representation, target=target, anchor=anchor,
                                        anchor_weight=config['anchor_weight'], power_lr=selected['power_lr'],
                                        factor_lr=selected['factor_lr'], updates=tuple(protocol['updates']))
                                    total = time.perf_counter() - started
                                    for update, source_map in zip(protocol['updates'], fit['maps']):
                                        verify_map(source_map, historical[study][f'{prefix}_{origin}_{representation}_{strategy}_{update}'])
                                    if repetition >= 0:
                                        append(dict(study=study, geometry=stream['geometry'], family=family, origin=origin,
                                            representation=representation, strategy=strategy, repetition=repetition,
                                            initialization_seconds=init_seconds, conversion_seconds=conversion_seconds,
                                            whole_call_seconds=total,
                                            endpoint_seconds={str(r['updates']): r['elapsed_seconds'] for r in fit['records']}))
                rate = locks['lowrank']['selected']['lowrank']['scalar']['power_lr']
                for repetition in range(-1, timing['repetitions']):
                    started = time.perf_counter()
                    fits = [dev.fit_low_rank_csm(batch['Cs'][i], batch['Hs'][i], rank=6, steps=80, lr=rate,
                        seed=seed+stream_args.eval_seed_shift+1009*family_index+80000+i,
                        sparsity_weight=0., tv_weight=0., grid_shape=grid.shape) for i in range(len(target))]
                    total = time.perf_counter()-started
                    verify_map(torch.stack([f.source_power for f in fits]), historical['lowrank'][f'{prefix}_lowrank_80'])
                    if repetition >= 0:
                        append(dict(study='lowrank', geometry=stream['geometry'], family=family, origin='random',
                            representation='lowrank', strategy='scalar', repetition=repetition, whole_call_seconds=total))
                print(json.dumps(dict(event='timed_family', geometry=stream['geometry'], family=family)), flush=True)
    expected = len(protocol['evaluation_streams']) * 6 * timing['repetitions'] * (3*2 + 2*4 + 1)
    if len(rows) != expected:
        raise ValueError(f'Incomplete timing panel: {len(rows)} != {expected}')
    summaries = []
    for key in sorted({(r['study'],r['origin'],r['representation'],r['strategy']) for r in rows}):
        selected = [r for r in rows if (r['study'],r['origin'],r['representation'],r['strategy']) == key]
        values = dict(whole_call_seconds=[r['whole_call_seconds'] for r in selected])
        if key[0] != 'lowrank':
            values.update({f'refinement_{u}_seconds':[r['endpoint_seconds'][str(u)] for r in selected] for u in (0,20,80)})
            values['initialization_seconds'] = [r['initialization_seconds'] for r in selected]
            values['conversion_seconds'] = [r['conversion_seconds'] for r in selected]
        summaries.append(dict(zip(('study','origin','representation','strategy'),key)) |
            dict(medians={name:float(np.median(v)) for name,v in values.items()}, n_batches=len(selected)))
    result = dict(status='complete', protocol_sha256=dev.budget.sha256_file(PROTOCOL),
        platform=platform.platform(), processor=platform.processor(), python=platform.python_version(),
        torch=torch.__version__, numpy=np.__version__, threads=torch.get_num_threads(), seed=seed,
        raw_sha256=dev.budget.sha256_file(OUTPUT/'timings.jsonl'), summaries=summaries,
        scope=timing['scope'], refinement_timing=timing['refinement_timing'], lowrank_timing=timing['lowrank_timing'])
    dev.write_new(OUTPUT/'result.json', result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('freeze','run'))
    parser.add_argument('--wait-for-measured', action='store_true')
    cli = parser.parse_args()
    freeze() if cli.command == 'freeze' else run(cli.wait_for_measured)
