"""Recompute released synthetic summaries and paired statistics from sample metrics."""
from __future__ import annotations

import itertools
import gzip
import json
import math
from pathlib import Path

import numpy as np

FIELDS = ('study', 'geometry', 'family', 'origin', 'representation', 'strategy', 'updates')


def read(path):
    if not path.exists() and path.with_suffix(path.suffix+'.gz').exists():
        with gzip.open(path.with_suffix(path.suffix+'.gz'),'rt',encoding='utf-8') as handle:
            return json.load(handle)
    return json.loads(path.read_text(encoding='utf-8'))


def statistics(reference, candidate, higher_better):
    reference, candidate = np.asarray(reference), np.asarray(candidate)
    if reference.shape != (8,) or candidate.shape != (8,):
        raise ValueError('Eight complete paired seeds are required')
    if not np.isfinite([reference, candidate]).all():
        raise ValueError('Nonfinite paired metrics')
    delta = (candidate-reference) if higher_better else (reference-candidate)

    def summarize(values):
        mean = float(values.mean())
        half = 2.364624251 * float(values.std(ddof=1)) / math.sqrt(8)
        signs = np.asarray(list(itertools.product((-1., 1.), repeat=8)))
        return dict(mean=mean, ci95=[mean-half, mean+half],
                    exact_sign_flip_p=float(np.mean(np.abs(signs@values/8) >= abs(mean)-1e-14)),
                    favorable_seeds=int(np.sum(values > 0)), seed_values=values.tolist())

    return dict(n_seeds=8, reference=reference.tolist(), candidate=candidate.tolist(),
                reference_mean=float(reference.mean()), candidate_mean=float(candidate.mean()),
                absolute_improvement=summarize(delta),
                relative_improvement_percent=None if np.any(reference <= 0) else summarize(100*delta/reference),
                relative_status='undefined_nonpositive_reference' if np.any(reference <= 0) else 'all_eight_pairs')


def equal(actual, expected, location='result'):
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or set(actual) != set(expected):
            raise ValueError('Changed fields at '+location)
        for key in expected:
            equal(actual[key], expected[key], location+'/'+key)
    elif isinstance(expected, str) or expected is None:
        if actual != expected:
            raise ValueError('Changed value at '+location)
    else:
        np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=1e-12, err_msg=location)


def recompute(root):
    config = read(root/'config/synthetic_controls.json')['protocol']
    seeds = config['evaluation_seeds']
    stored = read(root/'results/synthetic/summary.json')
    if stored['status'] != 'complete' or stored['seed_order'] != seeds or len(set(seeds)) != 8:
        raise ValueError('Invalid result identity or seed panel')
    groups = {}

    def add(study, seed, identity, update, metrics):
        for geometry, family in itertools.product((identity['geometry'], 'pooled'), (identity['family'], 'pooled')):
            key = (study, geometry, family, identity['origin'], identity['representation'], identity['strategy'], update)
            groups.setdefault(key, {s: [] for s in seeds})[seed].append(metrics)

    for study in config['studies']:
        for seed in seeds:
            record = read(root/f'results/synthetic/{study}/seed_{seed}.json')
            if record['seed'] != seed or record['study'] != study or not record['completed']:
                raise ValueError('Wrong per-seed result')
            seen = set()
            for row in record['rows']:
                identity = tuple(row[k] for k in FIELDS[1:-1])
                if identity in seen or row['status'] != 'finite':
                    raise ValueError('Duplicate or failed numerical row')
                seen.add(identity)
                updates = [80] if study == 'lowrank' else config['updates']
                if [r['updates'] for r in row['records']] != updates:
                    raise ValueError('Missing update checkpoint')
                for point in row['records']:
                    add(study, seed, row, point['updates'], point['metrics'])
            for row in record['origins']:
                if row['direct_cnn_map_metrics'] is not None:
                    add(study, seed, dict(row, representation='cnn_direct', strategy='none'), 0, row['direct_cnn_map_metrics'])

    actual = {}
    for key, panel in groups.items():
        sizes = [len(panel[seed]) for seed in seeds]
        if min(sizes) == 0 or len(set(sizes)) != 1:
            raise ValueError('Incomplete or unequal seed panel')
        metrics = set(panel[seeds[0]][0])
        if any(set(row) != metrics for rows in panel.values() for row in rows):
            raise ValueError('Inconsistent metric panel')
        values = {metric: [float(np.mean([np.mean(r[metric]) for r in panel[seed]])) for seed in seeds] for metric in metrics}
        actual[key] = dict(zip(FIELDS, key), status='complete', seed_values=values,
                           means={metric: float(np.mean(v)) for metric, v in values.items()})
    expected = {tuple(row[k] for k in FIELDS): row for row in stored['summaries']}
    if len(expected) != len(stored['summaries']) or set(actual) != set(expected):
        raise ValueError('Missing, duplicate or additional summary')
    for key in actual:
        equal(actual[key], expected[key])
    for pair in stored['comparisons']:
        reference = actual[tuple(pair['reference'][k] for k in FIELDS)]['seed_values']
        candidate = actual[tuple(pair['candidate'][k] for k in FIELDS)]['seed_values']
        for metric, expected_stats in pair['statistics'].items():
            equal(statistics(reference[metric], candidate[metric], metric in ('recall_m20', 'iou_m20')), expected_stats)
    return dict(status='all_summaries_and_statistics_reproduced',
                summaries=len(actual), comparisons=len(stored['comparisons']), seeds=len(seeds))


def recompute_acoular(root):
    import hashlib
    import sys
    sys.path.insert(0, str(root/'code/ai_damas_project_v2/src'))
    import torch
    from aero_loc_ml.pat_refinement_controls import map_metrics
    compact = read(root/'results/acoular/summary.json')
    seeds = compact['seeds']
    if compact['status'] != 'complete' or len(set(seeds)) != 8:
        raise ValueError('Incomplete Acoular seeds')
    origins = ('legacy_trained', 'power_coherence_trained')
    cases = ('points3', 'coherent_pair')
    expected = set(itertools.product(origins, cases, ('legacy', 'power_coherence'), (0, 80)))
    expected |= {(origin, case, 'cnn_direct', 0) for origin, case in itertools.product(origins, cases)}
    grouped = {}
    for seed in seeds:
        record = read(root/f'results/acoular/seed_{seed}.json')
        maps_path = root/f'results/acoular/seed_{seed}_maps.npz'
        if record['seed'] != seed or record['status'] != 'verified' or hashlib.sha256(maps_path.read_bytes()).hexdigest() != record['maps_sha256']:
            raise ValueError('Acoular map identity changed')
        seen = set()
        with np.load(maps_path, allow_pickle=False) as maps:
            for row in record['rows']:
                key = row['origin'], row['case'], row['representation'], row['updates']
                if key in seen or key not in expected:
                    raise ValueError('Duplicate or unexpected Acoular row')
                seen.add(key)
                prefix = '__'.join(key[:3])
                name = prefix if key[2] == 'cnn_direct' else f'{prefix}__map_{key[3]}'
                metrics = map_metrics(torch.from_numpy(maps[name]), torch.from_numpy(maps[f'{key[1]}__target_power']))
                if set(metrics) != set(row['metrics']):
                    raise ValueError('Changed Acoular metrics')
                for metric, values in metrics.items():
                    if values.shape != (8,):
                        raise ValueError('Incomplete Acoular observations')
                    np.testing.assert_allclose(values.numpy(), row['metrics'][metric], rtol=1e-6, atol=1e-7)
                grouped.setdefault(key, {})[seed] = {name:float(np.mean(values)) for name,values in row['metrics'].items()}
        if seen != expected:
            raise ValueError('Missing Acoular output')
    seen = set()
    for row in compact['summaries']:
        key = row['origin'], row['case'], row['representation'], row['updates']
        if key in seen or key not in expected:
            raise ValueError('Duplicate or unexpected Acoular summary')
        seen.add(key)
        values = {metric:[grouped[key][seed][metric] for seed in seeds] for metric in row['means']}
        equal(values, row['seed_values'])
        equal({metric:float(np.mean(v)) for metric,v in values.items()}, row['means'])
    if seen != expected:
        raise ValueError('Missing Acoular summary')
    return dict(status='all_acoular_map_metrics_reproduced', seeds=8, rows=len(expected)*8)


if __name__ == '__main__':
    import argparse
    from reproduce import verify
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--acoular', action='store_true')
    options = parser.parse_args()
    verify()
    root = Path(__file__).resolve().parent
    print(json.dumps(recompute_acoular(root) if options.acoular else recompute(root)))
