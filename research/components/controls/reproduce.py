"""Verify the revision artifact or replay a development-locked synthetic policy."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import sys
from pathlib import Path

os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
ROOT=Path(__file__).resolve().parent
CODE=ROOT/'code/ai_damas_project_v2'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x',encoding='utf-8') as handle:
        json.dump(value,handle,indent=2,allow_nan=False)
        handle.write('\n')


def verify():
    expected={}
    for line in (ROOT/'MANIFEST.sha256').read_text(encoding='utf-8').splitlines():
        digest,name=line.split('  ',1)
        path=Path(name)
        if path.is_absolute() or '..' in path.parts or name in expected:
            raise ValueError('Unsafe or duplicate manifest member')
        expected[name]=digest
        if hashlib.sha256((ROOT/path).read_bytes()).hexdigest()!=digest:
            raise ValueError('Artifact member changed: '+name)
    print(f'Verified {len(expected)} immutable artifact files.',flush=True)
    return expected


def configure(output):
    sys.path[:0]=[str(CODE/'scripts'),str(CODE/'src')]
    import run_pat_synthetic_evaluation as evaluation
    public=read(ROOT/'config/synthetic_controls.json')
    protocol=copy.deepcopy(public['protocol'])
    protocol['output_root']=output.relative_to(ROOT).as_posix()
    locks=public['locks']
    evaluation.dev.FROZEN=ROOT/'config/synthetic_controls.json'
    evaluation.dev.load_protocol=lambda:protocol
    evaluation.verified_locks=lambda _:locks
    evaluation.load_evaluation=lambda study:(protocol,locks[study],dict(eligible_studies=list(locks)))
    return evaluation,protocol,locks


def compare_records(actual,reference):
    import numpy as np
    if actual['observation_hashes']!=reference['observation_hashes']:
        raise ValueError('Generated observations differ from recorded observations')
    if len(actual['rows'])!=len(reference['rows']):
        raise ValueError('Incomplete result panel')
    for row,expected in zip(actual['rows'],reference['rows']):
        for name in ('seed','geometry','family','origin','representation','strategy','power_lr','factor_lr','status'):
            if row[name]!=expected[name]:
                raise ValueError('Policy or row identity changed: '+name)
        if row['status']!='finite':
            raise ValueError('Replay failed numerically')
        if len(row['records'])!=len(expected['records']):
            raise ValueError('Missing endpoint')
        for point,old in zip(row['records'],expected['records']):
            if point['updates']!=old['updates'] or set(point['metrics'])!=set(old['metrics']):
                raise ValueError('Metric panel changed')
            for metric,value in point['metrics'].items():
                np.testing.assert_allclose(value,old['metrics'][metric],rtol=1e-5,atol=1e-7,
                    err_msg=f"{row['family']}/{row['origin']}/{metric}/{point['updates']}")
    if len(actual['origins'])!=len(reference['origins']):
        raise ValueError('Initializer panel changed')
    for row,old in zip(actual['origins'],reference['origins']):
        for name in ('geometry','family','origin'):
            if row[name]!=old[name]:raise ValueError('Initializer order changed')
        if row['direct_cnn_map_metrics'] is not None:
            for metric,value in row['direct_cnn_map_metrics'].items():
                np.testing.assert_allclose(value,old['direct_cnn_map_metrics'][metric],rtol=1e-5,atol=1e-7)


def run(seed,study,name):
    verify()
    if not name or not all(c.isalnum() or c in '-_' for c in name):
        raise ValueError('Output name must contain only letters, digits, hyphens or underscores')
    output=ROOT/'runs'/name
    if output.exists():raise FileExistsError('Output exists. Choose a new run name.')
    evaluation,protocol,locks=configure(output)
    if seed not in protocol['evaluation_seeds'] or study not in locks:
        raise ValueError('Choose a registered seed and study')
    output.mkdir(parents=True)
    for label,lock in locks.items():write(output/f'{label}_lock.json',lock)
    write(output/'evaluation_manifest.json',dict(status='public_fixed_policy_replay',
        configuration_sha256=hashlib.sha256((ROOT/'config/synthetic_controls.json').read_bytes()).hexdigest(),
        selected_seed=seed,study=study))
    result=evaluation.evaluate(seed,study)
    reference=read(ROOT/'results/synthetic'/study/f'seed_{seed}.json')
    compare_records(result,reference)
    write(output/'verification.json',dict(status='all_observations_and_metrics_reproduced',seed=seed,study=study,
        tolerance=dict(rtol=1e-5,atol=1e-7),scope='Fixed-update numerical replay. Runtime is host dependent.'))
    print('Replay matches every recorded observation and endpoint metric.',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=('verify','run'))
    parser.add_argument('--seed',type=int,default=17)
    parser.add_argument('--study',choices=('initialization','block_rates','lowrank'),default='initialization')
    parser.add_argument('--name',default='replay-17')
    cli=parser.parse_args()
    verify() if cli.command=='verify' else run(cli.seed,cli.study,cli.name)
