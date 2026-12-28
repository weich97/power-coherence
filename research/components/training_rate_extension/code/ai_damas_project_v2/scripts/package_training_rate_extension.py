"""Verify the bounded extension and archive its reproducible synthetic outputs."""
import itertools
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import numpy as np
import torch
import feedback_gpu_common as c
import extend_feedback_training_rates as extension


def verify_development():
    p=c.load_protocol();extension.validate_old(p);root=c.PACKAGE/p['output_root']
    old=[];new=[];trained=0;failed=0
    for seed in p['development_seeds']:
        directory=root/'development'/f'seed_{seed}'
        r=extension.read(directory/'result.json')
        assert r['complete'] and r['protocol_sha256']==c.sha(c.PROTOCOL)
        assert r['seed']==seed and r['phase']=='development' and r['steps']==2400
        assert c.sha(directory/'models.pt')==r['checkpoint_sha256']
        expected={f'{k}/{d}/{rate:g}' for k,d,rate in itertools.product(c.KINDS,c.DOMAINS,p['extension']['new_rates'])}
        assert set(r['models'])==expected
        assert set(r['failures'])<=expected
        ledger=extension.records(directory/'progress.jsonl')
        prior=extension.records(extension.old_root(p)/'development'/f'seed_{seed}'/'progress.jsonl')
        assert [x['step'] for x in ledger]==[x['step'] for x in prior]==r['training_stream_checkpoints']
        assert all(x['observation_sha256']==y['observation_sha256'] for x,y in zip(ledger,prior))
        assert ledger[-1]['step']==2400
        for row in ledger:
            assert all(np.isfinite(v) for v in row['losses'].values())
        expected_cells={(key,family) for key,family in itertools.product(expected-set(r['failures']),c.engine.benchmark.CASES)}
        observed=[(x['model'],x['family']) for x in r['validation'] if x['model'] not in r['failures']]
        assert set(observed)==expected_cells and len(observed)==len(expected_cells)
        for row in r['validation']:
            for values in row['metrics'].values():
                assert len(values)==p['development_per_family'] and np.isfinite(values).all()
        old.append(extension.read(extension.old_root(p)/'development'/f'seed_{seed}'/'result.json'));new.append(r)
        trained+=len(expected);failed+=len(r['failures'])
    reconstructed=extension.select_scores(p,old,new)
    lock=extension.read(root/'training_selection.json')
    assert lock['protocol_sha256']==c.sha(c.PROTOCOL)
    for key,value in reconstructed.items():assert lock[key]==value,key
    for binding in lock['development_results']:
        assert c.sha(c.PACKAGE/binding['path'])==binding['sha256']
    return dict(development_fits=trained,failed_development_fits=failed,selection_reconstructed=True,
                selected_rates=lock['selected_rates'],excluded_candidates=lock['excluded_failed_candidates'])


def verify_all():
    p=c.load_protocol();root=c.PACKAGE/p['output_root'];psha=c.sha(c.PROTOCOL)
    result=verify_development()
    lock=extension.read(root/'training_selection.json');endpoints=0;trained=0;reused=0
    for seed in p['evaluation_seeds']:
        directory=root/'evaluation'/f'seed_{seed}';r=extension.read(directory/'result.json')
        assert r['complete'] and r['protocol_sha256']==psha and r['seed']==seed and r['steps']==2400
        assert c.sha(directory/'models.pt')==r['checkpoint_sha256'] and not r['failures']
        keys={f'{kind}/{domain}/{lock["selected_rates"][f"{kind}/{domain}"]:g}' for kind,domain in itertools.product(c.KINDS,c.DOMAINS)}
        assert set(r['models'])==keys
        checkpoint=torch.load(directory/'models.pt',map_location='cpu',weights_only=False)
        assert set(checkpoint['models'])==keys
        original=torch.load(extension.old_root(p)/'evaluation'/f'seed_{seed}'/'models.pt',map_location='cpu',weights_only=False)
        for key in r['reused_models']:
            assert key in original['models']
            assert all(torch.equal(v,original['models'][key][name]) for name,v in checkpoint['models'][key].items())
        trained+=len(keys)-len(r['reused_models']);reused+=len(r['reused_models'])
        if len(keys)>len(r['reused_models']):
            ledger=extension.records(directory/'progress.jsonl')
            prior=extension.records(extension.old_root(p)/'evaluation'/f'seed_{seed}'/'progress.jsonl')
            assert [x['step'] for x in ledger]==[x['step'] for x in prior]==r['training_stream_checkpoints']
            assert all(x['observation_sha256']==y['observation_sha256'] for x,y in zip(ledger,prior))
            assert ledger[-1]['step']==2400
        for dataset in p['evaluation']['datasets']:
            ep=root/'endpoints'/f'seed_{seed}'/dataset
            record=extension.read(ep/'result.json')
            assert record['complete'] and record['protocol_sha256']==psha and record['checkpoint_sha256']==r['checkpoint_sha256']
            families=set(p['acoular']['cases'] if dataset=='acoular' else c.engine.benchmark.CASES)
            size=p['acoular']['per_case'] if dataset=='acoular' else p['evaluation_per_family']
            assert {x['family'] for x in record['results']}==families and len(record['results'])==len(families)
            identities={(key,'initial',0) for key in keys}
            identities.update((key,method,step) for key,method,step in itertools.product(keys,('legacy','power_coherence'),(0,80)) if not key.startswith('damas_fista/'))
            for family in record['results']:
                assert c.sha(ep/(family['family']+'.pt'))==family['maps_sha256']
                actual=[(x['model'],x['method'],x['updates']) for x in family['rows']]
                assert set(actual)==identities and len(actual)==len(identities)
                for row in family['rows']:
                    assert all(len(v)==size and np.isfinite(v).all() for v in row['metrics'].values())
                    assert all(v<=p['evaluation']['same_initial_tolerance'] for v in row.get('initial_checks',{}).values())
                    endpoints+=size
    timing=extension.read(root/'timing_v2/result.json')
    assert timing['complete'] and timing['protocol_sha256']==psha and timing['rows']==336
    assert timing['timings_sha256']==c.sha(root/'timing_v2/timings.jsonl')
    ledger=extension.records(root/'timing_v2/timings.jsonl')
    actual={(x['seed'],x['model'],x['method'],x['repeat']) for x in ledger}
    expected={(seed,key,method,rep) for seed,key,rep in itertools.product(p['evaluation_seeds'],keys,range(3)) for method in (['initial'] if key.startswith('damas_fista/') else ['initial','legacy','power_coherence'])}
    assert actual==expected and len(actual)==len(ledger)==336
    assert all(x['batch_size']==16 and x['seconds']>0 and np.isfinite(x['seconds']) for x in ledger)
    tp=extension.read(c.PACKAGE/'evidence/feedback_training_rate_timing_v1.json')
    assert tp['source_sha256']==c.sha(c.ROOT/'scripts/time_feedback_gpu_v2.py')
    assert timing['timing_protocol_sha256']==c.sha(c.PACKAGE/'evidence/feedback_training_rate_timing_v1.json')
    analysis=extension.read(root/'analysis.json')
    assert analysis['protocol_sha256']==psha and analysis['spatial_observations_checked']==endpoints
    return dict(**result,passed=True,evaluation_models_trained=trained,evaluation_models_reused=reused,
                endpoint_observation_rows=endpoints,timing_rows=336,protocol_sha256=psha)


def archive():
    p=c.load_protocol();root=c.PACKAGE/p['output_root'];receipt=verify_all()
    if (root/'verification.json').exists():
        assert extension.read(root/'verification.json')==receipt
    else:
        c.new_json(root/'verification.json',receipt)
    if not (root/'environment.txt').exists():
        with (root/'environment.txt').open('x') as stream:
            subprocess.run([sys.executable,'-m','pip','freeze'],stdout=stream,check=True)
    files={c.PACKAGE/b['path'] for b in p['bindings']}
    files.update(c.PACKAGE/b['path'] for b in p['extension']['reuse_bindings'])
    files.update(x for x in root.rglob('*') if x.is_file())
    files.update([c.PROTOCOL.resolve(),c.PACKAGE/'evidence/feedback_training_rate_timing_v1.json',Path(__file__),
                  c.ROOT/'scripts/dispatch_training_rate_extension.py'])
    for name in ('continue_extension.py','continue_extension_v2.py','development.log',
                 'continuation.log','continuation_v2.log','environment_install.log',
                 'environment_install_v2.log','install_environment.py','install_environment_v2.py',
                 'environment_failure.json','environment_v2_ready.json','continuation_v2_pid.json'):
        source=c.PACKAGE.parent/name
        if source.is_file():
            destination=root/'operational'/name
            destination.parent.mkdir(exist_ok=True)
            import shutil
            if destination.exists() and c.sha(source)!=c.sha(destination):
                destination=destination.with_name(destination.name+'.'+c.sha(source)[:12])
            if not destination.exists():shutil.copyfile(source,destination)
            files.add(destination)
    entries=[dict(path=x.relative_to(c.PACKAGE).as_posix(),sha256=c.sha(x),bytes=x.stat().st_size) for x in sorted(files)]
    manifest=root/'return_manifest.json';c.new_json(manifest,dict(verification=receipt,files=entries));files.add(manifest)
    target=c.PACKAGE.parent/'training_rate_extension_return_v1.tar.gz'
    with tarfile.open(target,'x:gz') as stream:
        for path in sorted(files):stream.add(path,arcname=path.relative_to(c.PACKAGE).as_posix(),recursive=False)
    c.new_json(c.PACKAGE.parent/'training_rate_extension_return_v1.json',dict(archive=target.name,sha256=c.sha(target),bytes=target.stat().st_size,members=len(files),verification=receipt))
    print(json.dumps(dict(archive=str(target),sha256=c.sha(target),verification=receipt)),flush=True)


if __name__=='__main__':
    if '--development-only' in sys.argv: print(json.dumps(verify_development()),flush=True)
    else: archive()
