"""Evaluate fixed trained models on paired observations without selecting settings."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
import feedback_gpu_common as c
from aero_loc_ml.pat_refinement_controls import refine
from aero_loc_ml.projective_covariance_control import projective_objective, trace_normalized_csm


def batches(p, args, grid, mic, points, seed, dataset, per_case=None):
    if dataset == 'acoular':
        import run_crosssim_acoular as ac
        import acoular
        if acoular.__version__ != p['acoular']['version']:
            raise ValueError('Wrong Acoular version')
        cases = p['acoular']['cases']
        count = per_case or p['acoular']['per_case']
        cfg = SimpleNamespace(**p['acoular'])
        factory = lambda kind, rng: ac.make_cross_observation(kind, grid, mic, points, args, cfg, rng)
        shift = p['streams']['acoular']
    elif dataset == 'circular':
        cases = c.engine.benchmark.CASES
        count = per_case or p['evaluation_per_family']
        factory = lambda kind, rng: c.engine.benchmark.make_observation(kind, grid, mic, points, c.engine.data_args(args), rng)
        shift = p['streams']['evaluation_circular']
    else:
        raise ValueError(dataset)
    for index, family in enumerate(cases):
        rng = np.random.default_rng(seed+shift+1009*index)
        rows = [factory(family, rng) for _ in range(count)]
        yield family, c.features(c.engine.benchmark.stack_rows(rows), args.device)


def matched(q, factor, kind, batch, weight, tolerance):
    states = c.matched_initial_coordinates(q, factor, origin=kind)
    states = {name: (torch.softmax(torch.log(x), -1), z) for name, (x,z) in states.items()}
    anchor = c.covariance_diagonal_map(*states['power_coherence'], 'power_coherence')
    covariance = {k:c.trace_normalized_covariance(*v,k) for k,v in states.items()}
    predictions = {k:trace_normalized_csm(batch['Hs'],*v,k) for k,v in states.items()}
    objectives = {k:projective_objective(batch['Cs'],batch['Hs'],*v,representation=k,
                  anchor_map=anchor,anchor_weight=weight)[0] for k,v in states.items()}
    checks = dict(covariance=float((covariance['legacy']-covariance['power_coherence']).abs().max()),
                  prediction=float((predictions['legacy']-predictions['power_coherence']).abs().max()),
                  objective=float((objectives['legacy']-objectives['power_coherence']).abs()))
    if any(not np.isfinite(x) or x>tolerance for x in checks.values()):
        raise ValueError(f'Initial covariance mismatch: {checks}')
    return states, anchor.detach(), checks


def scaled_errors(observed, predicted):
    with torch.no_grad():
        return [float(c.best_scaled_relative_error(x[None],y[None])) for x,y in zip(observed,predicted)]


def assess(models, batch, p):
    rows, maps = [], {}
    fi = c.fista_inputs(batch)
    weight = p['refinement']['anchor_weight']
    for key, model in models.items():
        kind, domain, _ = key.split('/')
        model.eval()
        with torch.no_grad():
            raw, predicted, initial = c.output(model,kind,batch,fi)
            metrics = c.metrics_for(raw,batch)
            if predicted is None:
                predicted = c.diagonal_csm(raw,batch['Hs'])
            metrics['csm_error'] = scaled_errors(batch['Cs'],predicted)
        rows.append(dict(model=key,method='initial',updates=0,metrics=metrics,
                         csm_type='diagonal_map_induced' if kind=='damas_fista' else 'coherent_covariance'))
        maps[key+'/initial'] = raw.detach().cpu()
        if initial is None:
            continue
        states, anchor, checks = matched(*initial,kind,batch,weight,p['evaluation']['same_initial_tolerance'])
        for representation,(q,z) in states.items():
            rate = p['refinement']['step_sizes'][representation]
            result = refine(batch['Cs'],batch['Hs'],q.detach(),z.detach(),representation=representation,
                            anchor=anchor,target=batch['target_power'],anchor_weight=weight,
                            power_lr=rate,factor_lr=rate,updates=tuple(p['refinement']['updates']))
            for endpoint, output in zip(result['records'],result['maps']):
                step = endpoint['updates']
                rows.append(dict(model=key,method=representation,updates=step,
                                 metrics=endpoint['metrics'],initial_checks=checks))
                maps[f'{key}/{representation}/{step}'] = output
    return rows,maps


def evaluate(seed, dataset, device):
    p=c.load_protocol()
    if seed not in p['evaluation_seeds'] or dataset not in p['evaluation']['datasets']:
        raise ValueError('Unregistered evaluation')
    c.setup(device)
    args=c.args_for(p,seed,device)
    grid,mic,points=c.engine.make_geometry(args)
    root=c.PACKAGE/p['output_root']
    train=root/'evaluation'/f'seed_{seed}'
    trained=json.loads((train/'result.json').read_text())
    if not trained['complete'] or c.sha(train/'models.pt') != trained['checkpoint_sha256']:
        raise ValueError('Checkpoint not completed/bound')
    checkpoint=torch.load(train/'models.pt',map_location='cpu',weights_only=False)
    if checkpoint['metadata']['protocol_sha256'] != c.sha(c.PROTOCOL):
        raise ValueError('Wrong training protocol')
    out=root/'endpoints'/f'seed_{seed}'/dataset
    out.mkdir(parents=True,exist_ok=False)
    models={}
    for key,state in checkpoint['models'].items():
        model=c.make_model(key.split('/')[0],args,grid,seed)
        model.load_state_dict(state,strict=True)
        models[key]=model
    results=[]
    for family,batch in batches(p,args,grid,mic,points,seed,dataset):
        rows,maps=assess(models,batch,p)
        observations=c.tensor_digest(batch['Cs'],batch['Hs'],batch['target_power'])
        maps.update(truth=batch['target_power'].cpu(),bf_dr=batch['bf_dr'].cpu(),
                    observed_csm=batch['Cs'].cpu(),steering=batch['Hs'].cpu(),frequency_hz=batch['frequency_hz'].cpu())
        file=out/f'{family}.pt'
        torch.save(maps,file)
        results.append(dict(family=family,rows=rows,observations_sha256=observations,maps_sha256=c.sha(file)))
        print(json.dumps(dict(seed=seed,dataset=dataset,family=family,complete=True)),flush=True)
    c.new_json(out/'result.json',dict(seed=seed,dataset=dataset,complete=True,
               protocol_sha256=c.sha(c.PROTOCOL),checkpoint_sha256=trained['checkpoint_sha256'],results=results))


if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--seed',type=int,required=True)
    a.add_argument('--dataset',choices=['circular','acoular'],required=True)
    a.add_argument('--device',default='cuda')
    args=a.parse_args()
    evaluate(args.seed,args.dataset,args.device)
