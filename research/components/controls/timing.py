"""Rerun the serial timing loop using checked synthetic replay maps."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import reproduce

ROOT = Path(__file__).resolve().parent


def run(name, references, preflight=False):
    reproduce.verify()
    if not name or not all(c.isalnum() or c in '-_' for c in name):
        raise ValueError('Use a simple new output name')
    output = ROOT / 'runs' / name
    if output.exists():
        raise FileExistsError(output)
    evaluation, protocol, _ = reproduce.configure(output)
    import run_pat_serial_timing as timing
    # Only paths, protocol lookup and public artifact bindings differ from the
    # registered numerical/timing loop. No optimizer update is replaced.
    timing.PROTOCOL = ROOT / 'config/serial_timing.json'
    timing.OUTPUT = output
    original_load = timing.np.load
    map_paths = {}
    for study, directory in references.items():
        receipt = reproduce.read(directory / 'verification.json')
        result_path = directory / 'evaluation' / study / 'seed_17' / 'result.json'
        maps = result_path.with_name('maps.npz')
        if receipt['status'] != 'all_observations_and_metrics_reproduced' or receipt['study'] != study or receipt['seed'] != 17:
            raise ValueError('A verified seed-17 replay is required for ' + study)
        result = reproduce.read(result_path)
        reproduce.compare_records(result, reproduce.read(ROOT / 'results/synthetic' / study / 'seed_17.json'))
        if hashlib.sha256(maps.read_bytes()).hexdigest() != result['maps_sha256']:
            raise ValueError('Reference replay maps changed')
        key = output / 'evaluation' / study / 'seed_17/maps.npz'
        map_paths[str(key)] = maps
    timing.np.load = lambda path, *args, **kwargs: original_load(map_paths.get(str(path), path), *args, **kwargs)
    if os.name != 'nt':
        raise RuntimeError('The supplied serial host guard requires Windows. Numerical replay is platform-independent.')
    if preflight:
        for path in map_paths.values():
            with original_load(path, allow_pickle=False) as arrays:
                if not arrays.files:
                    raise ValueError('Empty replay maps')
        print('Timing adapter paths, source manifest and all three replay references verified. No timing experiment started.')
        return
    timing.run()
    print('Serial timing complete. Latencies describe this host, not the paper host.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--name', required=True)
    parser.add_argument('--preflight', action='store_true')
    for study in ('initialization', 'block_rates', 'lowrank'):
        parser.add_argument('--' + study.replace('_', '-') + '-run', required=True, type=Path)
    args = parser.parse_args()
    run(args.name, {study: getattr(args, study + '_run').resolve()
                    for study in ('initialization', 'block_rates', 'lowrank')}, args.preflight)
