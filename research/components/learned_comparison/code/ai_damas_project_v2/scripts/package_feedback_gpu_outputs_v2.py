"""Verify the complete registered GPU outputs and build a private return archive."""
import itertools
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import shutil
import numpy as np
import feedback_gpu_common as c


def verify():
    p=c.load_protocol()
    root=c.PACKAGE/p['output_root']
    psha=c.sha(c.PROTOCOL)
    scores={}
    for phase,seeds in [('development',p['development_seeds']),('evaluation',p['evaluation_seeds'])]:
        for seed in seeds:
            directory=root/phase/f'seed_{seed}'
            r=json.loads((directory/'result.json').read_text())
            if not r['complete'] or r['protocol_sha256']!=psha or r['seed']!=seed or r['phase']!=phase:
                raise ValueError('Training identity mismatch')
            if r['steps']!=p['training_config']['steps'] or c.sha(directory/'models.pt')!=r['checkpoint_sha256']:
                raise ValueError('Wrong training budget/checkpoint')
            last=json.loads((directory/'progress.jsonl').read_text().splitlines()[-1])
            if last['step']!=r['steps'] or not all(np.isfinite(x) for x in last['losses'].values()):
                raise ValueError('Training incomplete/nonfinite')
            if phase=='development':
                expected={(f'{kind}/{domain}/{rate:g}',family) for kind,domain,rate,family in
                          itertools.product(c.KINDS,c.DOMAINS,p['training_rates'],c.engine.benchmark.CASES)}
                actual={(x['model'],x['family']) for x in r['validation']}
                if actual!=expected or len(actual)!=len(r['validation']):raise ValueError('Development coverage')
                for row in r['validation']:
                    for value in row['metrics'].values():
                        if len(value)!=p['development_per_family'] or not np.isfinite(value).all():
                            raise ValueError('Development metric coverage')
                    scores.setdefault(row['model'],[]).append(float(np.mean(row['metrics']['shape_l1'])))
    lock=json.loads((root/'training_selection.json').read_text())
    if lock['protocol_sha256']!=psha or lock['evaluation_used']:raise ValueError('Invalid selection lock')
    for kind,domain in itertools.product(c.KINDS,c.DOMAINS):
        selected=min(p['training_rates'],key=lambda r:(np.mean(scores[f'{kind}/{domain}/{r:g}']),r))
        if lock['selected_rates'][f'{kind}/{domain}']!=selected:raise ValueError('Selection not reproducible')
    endpoint_count=0
    for seed,dataset in itertools.product(p['evaluation_seeds'],p['evaluation']['datasets']):
        directory=root/'endpoints'/f'seed_{seed}'/dataset
        r=json.loads((directory/'result.json').read_text())
        expected=set(p['acoular']['cases'] if dataset=='acoular' else c.engine.benchmark.CASES)
        size=p['acoular']['per_case'] if dataset=='acoular' else p['evaluation_per_family']
        if not r['complete'] or r['protocol_sha256']!=psha or r['seed']!=seed or r['dataset']!=dataset:
            raise ValueError('Endpoint identity mismatch')
        if set(x['family'] for x in r['results'])!=expected or len(r['results'])!=len(expected):
            raise ValueError('Endpoint family coverage')
        train=json.loads((root/'evaluation'/f'seed_{seed}'/'result.json').read_text())
        if r['checkpoint_sha256']!=train['checkpoint_sha256']:raise ValueError('Endpoint checkpoint mismatch')
        identities=set()
        for model in train['models']:
            identities.add((model,'initial',0))
            if not model.startswith('damas_fista/'):
                identities.update((model,kind,step) for kind,step in itertools.product(c.KINDS[:2],p['refinement']['updates']))
        for family in r['results']:
            if c.sha(directory/(family['family']+'.pt'))!=family['maps_sha256']:raise ValueError('Map binding')
            actual={(x['model'],x['method'],x['updates']) for x in family['rows']}
            if actual!=identities or len(actual)!=len(family['rows']):raise ValueError('Endpoint method coverage')
            for row in family['rows']:
                for values in row['metrics'].values():
                    if len(values)!=size or not np.isfinite(values).all():raise ValueError('Endpoint finite coverage')
                if any(x>p['evaluation']['same_initial_tolerance'] for x in row.get('initial_checks',{}).values()):
                    raise ValueError('Initial covariance mismatch')
                endpoint_count+=size
    timing=json.loads((root/'timing_v2/result.json').read_text())
    if not timing['complete'] or timing['protocol_sha256']!=psha or timing['rows']!=336:
        raise ValueError('Timing incomplete')
    if c.sha(root/'timing_v2/timings.jsonl')!=timing['timings_sha256']:raise ValueError('Timing binding')
    ledger=[json.loads(line) for line in (root/'timing_v2/timings.jsonl').read_text().splitlines()]
    expected=set()
    for seed in p['evaluation_seeds']:
        trained=json.loads((root/'evaluation'/f'seed_{seed}'/'result.json').read_text())
        for model in trained['models']:
            methods=['initial'] if model.startswith('damas_fista/') else ['initial','legacy','power_coherence']
            expected.update((seed,model,method,repeat) for method,repeat in itertools.product(methods,range(3)))
    actual={(row['seed'],row['model'],row['method'],row['repeat']) for row in ledger}
    if actual!=expected or len(ledger)!=len(expected):raise ValueError('Timing coverage/duplicates')
    for row in ledger:
        if row['batch_size']!=16 or row['seconds']<=0 or not np.isfinite(row['seconds']) or row['incremental_peak_bytes']<0:
            raise ValueError('Invalid timing observation')
    timing_protocol=c.PACKAGE/'evidence/feedback_gpu_timing_protocol_v2.json'
    tp=json.loads(timing_protocol.read_text())
    if timing['timing_protocol_sha256']!=c.sha(timing_protocol) or tp['source_sha256']!=c.sha(c.ROOT/'scripts/time_feedback_gpu_v2.py'):
        raise ValueError('Timing protocol/source binding')
    return dict(passed=True,protocol_sha256=psha,training_seed_jobs=11,trained_models=120,
                evaluation_seed_dataset_jobs=16,individual_endpoint_rows=endpoint_count,timing_rows=timing['rows'])


def main():
    p=c.load_protocol()
    root=c.PACKAGE/p['output_root']
    receipt=verify()
    c.new_json(root/'verification.json',receipt)
    operational=root/'operational'
    operational.mkdir(exist_ok=False)
    for name in ['dispatcher.log','finish.log','timing_v2.log','environment_https.log','environment_offline.log',
                 'timing_diagnosis.json','diagnose_timing.py','finish_after_evaluation.py','check_acoular_environment.py']:
        source=c.PACKAGE.parent/name
        if source.is_file():shutil.copy2(source,operational/name)
    subprocess.run([sys.executable,'-m','pip','freeze'],stdout=(root/'environment.txt').open('x'),check=True)
    files={c.PACKAGE/x['path'] for x in p['bindings']}
    files.update(x for x in root.rglob('*') if x.is_file())
    files.update([c.PROTOCOL,c.PACKAGE/'evidence/feedback_gpu_preflight_v1.json',
                  c.PACKAGE/'evidence/feedback_gpu_timing_protocol_v1.json',
                  c.ROOT/'scripts/time_feedback_gpu.py',
                  c.ROOT/'scripts/time_feedback_gpu_v2.py',
                  c.ROOT/'scripts/package_feedback_gpu_outputs.py',
                  c.PACKAGE/'evidence/feedback_gpu_timing_protocol_v2.json',
                  c.PACKAGE/'evidence/feedback_acoular_environment_check.json',Path(__file__)])
    manifest=[dict(path=x.relative_to(c.PACKAGE).as_posix(),sha256=c.sha(x),bytes=x.stat().st_size)
              for x in sorted(files)]
    c.new_json(root/'return_manifest.json',dict(verification=receipt,files=manifest))
    files.add(root/'return_manifest.json')
    archive=c.PACKAGE.parent/'feedback_gpu_return_v2.tar.gz'
    with tarfile.open(archive,'x:gz') as stream:
        for file in sorted(files):stream.add(file,arcname=file.relative_to(c.PACKAGE).as_posix(),recursive=False)
    c.new_json(c.PACKAGE.parent/'feedback_gpu_return_v2.json',dict(archive=archive.name,sha256=c.sha(archive),
               bytes=archive.stat().st_size,members=len(files),verification=receipt))
    print(json.dumps(dict(archive=str(archive),sha256=c.sha(archive),verified=True)),flush=True)


if __name__=='__main__':main()
