"""Add a bounded training-rate extension without changing the original study."""
from __future__ import annotations
import argparse
import copy
import itertools
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
import feedback_gpu_common as c


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def old_root(p):
    return c.PACKAGE / p['extension']['original_output_root']


def records(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def validate_old(p):
    e = p['extension']
    for binding in e['reuse_bindings']:
        if c.sha(c.PACKAGE / binding['path']) != binding['sha256']:
            raise ValueError('Changed predecessor: ' + binding['path'])
    original = read(c.PACKAGE / e['original_protocol'])
    for name in ('training_config', 'development_seeds', 'evaluation_seeds', 'streams',
                 'refinement', 'snapshot_count', 'development_per_family', 'evaluation_per_family'):
        if p[name] != original[name]:
            raise ValueError('Unapproved protocol change: ' + name)
    return original


def optimizer(kind, model, rate):
    cls = torch.optim.Adam if kind == 'damas_fista' else torch.optim.AdamW
    return cls(model.parameters(), lr=rate, weight_decay=.01 if kind == 'damas_fista' else 1e-5)


def numerical_failure(error):
    if isinstance(error, FloatingPointError):
        return True
    return isinstance(error, RuntimeError) and 'non-finite' in str(error).lower() and 'norm' in str(error).lower()


def updated_model_step(model, kind, batch, inputs, opt):
    model.train()
    opt.zero_grad(set_to_none=True)
    loss = c.loss_for(model, kind, batch, inputs)
    if not bool(torch.isfinite(loss)):
        raise FloatingPointError('Nonfinite training loss')
    loss.backward()
    if kind != 'damas_fista':
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
    if not all(bool(torch.isfinite(x.grad).all()) for x in model.parameters() if x.grad is not None):
        raise FloatingPointError('Nonfinite training gradient')
    opt.step()
    if not all(bool(torch.isfinite(x).all()) for x in model.parameters()):
        raise FloatingPointError('Nonfinite model parameters')
    return float(loss.detach())


def training_batches(p, args, grid, mic, points, seed):
    rng = np.random.default_rng(seed + p['streams']['training'])
    generator = torch.Generator(device=args.device).manual_seed(seed + p['streams']['snapshots'])
    for step in range(p['training_config']['steps']):
        source = c.basic_batch(args, grid, mic, points, rng, args.batch_size)
        analytic = c.features(source, args.device)
        finite = c.features(source, args.device, p['snapshot_count'], generator)
        inputs = c.fista_inputs(analytic)
        finite_inputs = (finite['Cs'].to(torch.complex128), *inputs[1:])
        yield step, source, analytic, finite, inputs, finite_inputs


def preflight():
    p = c.load_protocol()
    validate_old(p)
    c.setup('cuda')
    if torch.__version__ != p['extension']['required_torch'] or np.__version__ != p['extension']['required_numpy']:
        raise ValueError('Different numerical dependency version')
    checks = []
    # Check all development starts and one exposed evaluation start before reuse.
    for phase, seed in [('development', s) for s in p['development_seeds']] + [('evaluation', p['evaluation_seeds'][0])]:
        args = c.args_for(p, seed, 'cuda')
        grid, mic, points = c.engine.make_geometry(args)
        previous = records(old_root(p) / phase / f'seed_{seed}' / 'progress.jsonl')[0]
        first = next(training_batches(p, args, grid, mic, points, seed))
        _, source, analytic, finite, inputs, finite_inputs = first
        digest = c.tensor_digest(analytic['Cs'], finite['Cs'], source['target_power'])
        if digest != previous['observation_sha256']:
            raise ValueError('Different old/new training observations')
        errors = {}
        for key, expected in previous['losses'].items():
            kind, domain, _ = key.split('/')
            model = c.make_model(kind, args, grid, seed)
            with torch.no_grad():
                actual = float(c.loss_for(model, kind, analytic if domain == 'analytic' else finite,
                                         inputs if domain == 'analytic' else finite_inputs))
            if not math.isclose(actual, expected, rel_tol=2e-5, abs_tol=2e-6):
                raise ValueError('Different initial model/loss: ' + key)
            errors[key] = abs(actual - expected)
            del model
        checks.append(dict(phase=phase, seed=seed, observation_sha256=digest, initial_loss_errors=errors))
    c.new_json(c.PACKAGE / p['output_root'] / 'preflight.json', dict(passed=True,
        protocol_sha256=c.sha(c.PROTOCOL), checks=checks, torch=torch.__version__, numpy=np.__version__,
        device=torch.cuda.get_device_name(), scope='Input and initial-loss replay. Full training stream checked at every saved predecessor checkpoint.'))


def train(seed, phase):
    p = c.load_protocol()
    validate_old(p)
    check = read(c.PACKAGE / p['output_root'] / 'preflight.json')
    if not check['passed'] or check['protocol_sha256'] != c.sha(c.PROTOCOL):
        raise ValueError('Missing bound preflight')
    if phase not in ('development', 'evaluation') or seed not in p[phase + '_seeds']:
        raise ValueError('Unregistered training job')
    c.setup('cuda')
    args = c.args_for(p, seed, 'cuda')
    grid, mic, points = c.engine.make_geometry(args)
    root = c.PACKAGE / p['output_root']
    out = root / phase / f'seed_{seed}'
    out.mkdir(parents=True, exist_ok=False)
    models, opts, reused, failures = {}, {}, [], {}
    original_result = read(old_root(p) / phase / f'seed_{seed}' / 'result.json')
    if phase == 'evaluation':
        selection = read(root / 'training_selection.json')
        if selection['protocol_sha256'] != c.sha(c.PROTOCOL) or selection['evaluation_used']:
            raise ValueError('Wrong selection lock')
        checkpoint = torch.load(old_root(p) / phase / f'seed_{seed}' / 'models.pt', map_location='cpu', weights_only=False)
    else:
        selection = None
    for kind, domain in itertools.product(c.KINDS, c.DOMAINS):
        rates = p['extension']['new_rates'] if selection is None else [selection['selected_rates'][f'{kind}/{domain}']]
        for rate in rates:
            key = f'{kind}/{domain}/{rate:g}'
            models[key] = c.make_model(kind, args, grid, seed)
            if phase == 'evaluation' and key in checkpoint['models']:
                models[key].load_state_dict(checkpoint['models'][key], strict=True)
                reused.append(key)
            else:
                opts[key] = optimizer(kind, models[key], rate)
    manifest = dict(phase=phase, seed=seed, steps=p['training_config']['steps'], device='cuda',
        protocol_sha256=c.sha(c.PROTOCOL), models={k:sum(x.numel() for x in v.parameters()) for k,v in models.items()},
        reused_models=reused, original_checkpoint_sha256=original_result['checkpoint_sha256'], torch=torch.__version__, cuda=torch.version.cuda)
    c.new_json(out / 'manifest.json', manifest)
    old_progress = {r['step']:r for r in records(old_root(p) / phase / f'seed_{seed}' / 'progress.jsonl')}
    started = time.perf_counter()
    checks = []
    with (out / 'progress.jsonl').open('x') as ledger:
        if opts:
            for step, source, analytic, finite, inputs, finite_inputs in training_batches(p,args,grid,mic,points,seed):
                losses = {}
                for key in list(opts):
                    kind, domain, _ = key.split('/')
                    try:
                        losses[key] = updated_model_step(models[key], kind, analytic if domain=='analytic' else finite,
                            inputs if domain=='analytic' else finite_inputs, opts[key])
                    except Exception as error:
                        if not numerical_failure(error) or phase == 'evaluation':
                            raise
                        failures[key] = dict(step=step+1, reason=str(error))
                        del opts[key]
                        # Preserve failed candidates in the ledger, never average successful subsets.
                if step+1 in old_progress:
                    digest = c.tensor_digest(analytic['Cs'], finite['Cs'], source['target_power'])
                    if digest != old_progress[step+1]['observation_sha256']:
                        raise ValueError(f'Training stream mismatch at step {step+1}')
                    checks.append(step+1)
                    torch.cuda.synchronize()
                    row = dict(step=step+1, elapsed=time.perf_counter()-started, losses=losses,
                               failed_models=failures, observation_sha256=digest)
                    ledger.write(json.dumps(row, allow_nan=False)+'\n'); ledger.flush()
                    print(json.dumps(row, allow_nan=False), flush=True)
        else:
            ledger.write(json.dumps(dict(step=p['training_config']['steps'], reused_all=True,
                                         source_checkpoint_sha256=original_result['checkpoint_sha256']))+'\n')
    validations = []
    if phase == 'development':
        for family_index, family in enumerate(c.engine.benchmark.CASES):
            rng = np.random.default_rng(seed+p['streams']['development']+1009*family_index)
            rows = [c.engine.benchmark.make_observation(family, grid, mic, points, c.engine.data_args(args), rng)
                    for _ in range(p['development_per_family'])]
            batch = c.features(c.engine.benchmark.stack_rows(rows),'cuda'); inputs=c.fista_inputs(batch)
            with torch.no_grad():
                for key, model in models.items():
                    if key in failures: continue
                    model.eval()
                    raw,_,_=c.output(model,key.split('/')[0],batch,inputs)
                    metrics=c.metrics_for(raw,batch)
                    if any(not np.isfinite(v).all() for v in metrics.values()):
                        failures[key]=dict(step=p['training_config']['steps'],reason='Nonfinite validation metric')
                        continue
                    validations.append(dict(model=key,family=family,metrics=metrics))
    successful={k:v for k,v in models.items() if k not in failures}
    c.save_models(out/'models.pt',successful,manifest)
    c.new_json(out/'result.json',dict(**manifest,complete=True,failures=failures,validation=validations,
        training_stream_checkpoints=checks,elapsed_seconds=time.perf_counter()-started,
        checkpoint_sha256=c.sha(out/'models.pt')))


def select_scores(p, old_results, new_results):
    scores, failed = {}, set()
    for original, new in zip(old_results, new_results):
        failed.update(new['failures'])
        for row in original['validation']+new['validation']:
            scores.setdefault(row['model'],[]).append(float(np.mean(row['metrics']['shape_l1'])))
    means={}
    expected=len(p['development_seeds'])*len(c.engine.benchmark.CASES)
    for kind,domain,rate in itertools.product(c.KINDS,c.DOMAINS,p['training_rates']):
        key=f'{kind}/{domain}/{rate:g}'
        if key in failed:
            means[key]=None
        elif len(scores.get(key,[]))!=expected or not np.isfinite(scores[key]).all():
            raise ValueError('Missing development coverage: '+key)
        else:
            means[key]=float(np.mean(scores[key]))
    selected={}
    for kind,domain in itertools.product(c.KINDS,c.DOMAINS):
        eligible=[r for r in p['training_rates'] if means[f'{kind}/{domain}/{r:g}'] is not None]
        if not eligible: raise ValueError('No eligible rate')
        selected[f'{kind}/{domain}']=min(eligible,key=lambda r:(means[f'{kind}/{domain}/{r:g}'],r))
    return dict(selected_rates=selected,mean_shape_l1=means,excluded_failed_candidates=sorted(failed),evaluation_used=False)


def select():
    p=c.load_protocol();validate_old(p);root=c.PACKAGE/p['output_root']
    original=[];new=[];bindings=[]
    for seed in p['development_seeds']:
        oldpath=old_root(p)/'development'/f'seed_{seed}'/'result.json'
        newpath=root/'development'/f'seed_{seed}'/'result.json'
        row=read(newpath)
        if not row['complete'] or row['protocol_sha256']!=c.sha(c.PROTOCOL):raise ValueError('Incomplete extension')
        original.append(read(oldpath));new.append(row)
        bindings.append(dict(path=newpath.relative_to(c.PACKAGE).as_posix(),sha256=c.sha(newpath)))
    result=select_scores(p,original,new)
    result.update(protocol_sha256=c.sha(c.PROTOCOL),development_results=bindings,
                  scope='One bounded development-only extension. Original evaluation observations are exposed descriptive follow-up data, not independent confirmation.')
    c.new_json(root/'training_selection.json',result)
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('command',choices=['preflight','train','select'])
    parser.add_argument('--seed',type=int)
    parser.add_argument('--phase',choices=['development','evaluation'])
    cli=parser.parse_args()
    if cli.command=='preflight': preflight()
    elif cli.command=='select': select()
    else: train(cli.seed,cli.phase)
