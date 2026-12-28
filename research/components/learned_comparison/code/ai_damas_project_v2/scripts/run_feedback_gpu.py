"""Train the registered external-baseline and finite-snapshot controls."""
from __future__ import annotations
import argparse
import json
import os
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import time
from pathlib import Path
import numpy as np
import torch
import feedback_gpu_common as c

def train(seed, phase, device, steps_override=None, out_override=None):
    p = c.load_protocol()
    if phase!='pilot' and p['status']!='frozen_before_development':
        raise ValueError('Formal training requires frozen protocol')
    seeds = p['development_seeds'] if phase in ('development','pilot') else p['evaluation_seeds']
    if phase != 'pilot' and seed not in seeds:
        raise ValueError('Seed outside protocol')
    c.setup(device)
    args = c.args_for(p,seed,device)
    grid,mic,points = c.engine.make_geometry(args)
    out = Path(out_override) if out_override else c.PACKAGE / p['output_root'] / phase / f'seed_{seed}'
    out.mkdir(parents=True,exist_ok=False)
    rates = p['training_rates']
    if phase == 'evaluation':
        lockfile = c.PACKAGE / p['output_root'] / 'training_selection.json'
        lock = json.loads(lockfile.read_text())
        if lock['protocol_sha256'] != c.sha(c.PROTOCOL):
            raise ValueError('Selection belongs to a different protocol')
    else:
        lock = None
    models,optimizers = {},{}
    for kind in c.KINDS:
        for domain in c.DOMAINS:
            candidates = [lock['selected_rates'][f'{kind}/{domain}']] if lock else rates
            for lr in candidates:
                key = f'{kind}/{domain}/{lr:g}'
                model = c.make_model(kind,args,grid,seed)
                models[key] = model
                cls = torch.optim.Adam if kind == 'damas_fista' else torch.optim.AdamW
                optimizers[key] = cls(model.parameters(),lr=lr,weight_decay=0.01 if kind=='damas_fista' else 1e-5)
    record = {'phase':phase,'seed':seed,'protocol_sha256':c.sha(c.PROTOCOL),
              'steps':steps_override or p['training_config']['steps'], 'device':device,
              'models':{k:sum(x.numel() for x in v.parameters()) for k,v in models.items()},
              'torch':torch.__version__,'cuda':torch.version.cuda}
    c.new_json(out/'manifest.json',record)
    rng = np.random.default_rng(seed+p['streams']['training'])
    g = torch.Generator(device=device).manual_seed(seed+p['streams']['snapshots'])
    started=time.perf_counter()
    ledger=(out/'progress.jsonl').open('x')
    for step in range(record['steps']):
        source = c.basic_batch(args,grid,mic,points,rng,args.batch_size)
        analytic=c.features(source,device)
        finite=c.features(source,device,p['snapshot_count'],g)
        inputs=c.fista_inputs(analytic)
        finite_inputs=(finite['Cs'].to(torch.complex128),*inputs[1:])
        losses={}
        for key,model in models.items():
            kind,domain,_=key.split('/')
            batch=analytic if domain=='analytic' else finite
            model.train()
            optimizer=optimizers[key]
            optimizer.zero_grad(set_to_none=True)
            loss=c.loss_for(model,kind,batch,inputs if domain=='analytic' else finite_inputs)
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Nonfinite loss {key} step {step}')
            loss.backward()
            if kind!='damas_fista':
                norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.0,error_if_nonfinite=True)
            elif not all(bool(torch.isfinite(x.grad).all()) for x in model.parameters() if x.grad is not None):
                raise FloatingPointError(f'Nonfinite gradient {key}')
            optimizer.step()
            losses[key]=float(loss.detach())
        if step==0 or (step+1)%50==0 or step==record['steps']-1:
            if device=='cuda': torch.cuda.synchronize()
            row=dict(step=step+1,elapsed=time.perf_counter()-started,losses=losses,
                     memory_peak_bytes=torch.cuda.max_memory_allocated() if device=='cuda' else 0,
                     observation_sha256=c.tensor_digest(analytic['Cs'],finite['Cs'],source['target_power']))
            ledger.write(json.dumps(row,allow_nan=False)+'\n');ledger.flush()
            print(json.dumps(row,allow_nan=False),flush=True)
    c.save_models(out/'models.pt',models,record)
    ledger.close()
    # This is development selection only. Evaluation models never select settings.
    validations=[]
    if phase in ('pilot','development'):
        for family_index,family in enumerate(c.engine.benchmark.CASES):
            vrng=np.random.default_rng(seed+p['streams']['development']+1009*family_index)
            rows=[c.engine.benchmark.make_observation(family,grid,mic,points,c.engine.data_args(args),vrng)
                  for _ in range(p['development_per_family'])]
            batch=c.features(c.engine.benchmark.stack_rows(rows),device)
            fi=c.fista_inputs(batch)
            with torch.no_grad():
                for key,model in models.items():
                    model.eval();kind=key.split('/')[0]
                    raw,_,_=c.output(model,kind,batch,fi)
                    validations.append(dict(model=key,family=family,metrics=c.metrics_for(raw,batch)))
    c.new_json(out/'result.json',dict(**record,complete=True,elapsed_seconds=time.perf_counter()-started,
                                    validation=validations,checkpoint_sha256=c.sha(out/'models.pt')))
    print(json.dumps({'complete':str(out),'elapsed':time.perf_counter()-started}),flush=True)

def select():
    p=c.load_protocol(); root=c.PACKAGE/p['output_root']
    scores={}
    for seed in p['development_seeds']:
        result=json.loads((root/'development'/f'seed_{seed}'/'result.json').read_text())
        if not result['complete'] or result['protocol_sha256']!=c.sha(c.PROTOCOL):
            raise ValueError('Incomplete or mismatched development')
        for row in result['validation']:
            scores.setdefault(row['model'],[]).append(float(np.mean(row['metrics']['shape_l1'])))
    expected=len(p['development_seeds'])*len(c.engine.benchmark.CASES)
    if any(len(v)!=expected for v in scores.values()): raise ValueError('Incomplete validation cells')
    selected={}
    for kind in c.KINDS:
        for domain in c.DOMAINS:
            selected[f'{kind}/{domain}']=min(p['training_rates'],key=lambda r:(np.mean(scores[f'{kind}/{domain}/{r:g}']),r))
    c.new_json(root/'training_selection.json',{'protocol_sha256':c.sha(c.PROTOCOL),'selected_rates':selected,
        'mean_shape_l1':{k:float(np.mean(v)) for k,v in scores.items()},'evaluation_used':False})
    print(json.dumps(selected),flush=True)

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--phase',choices=['pilot','development','evaluation','select'],required=True)
    a.add_argument('--seed',type=int);a.add_argument('--device',default='cuda');a.add_argument('--steps',type=int);a.add_argument('--out')
    args=a.parse_args()
    if args.phase=='select':select()
    else:
        if args.phase!='pilot' and (args.steps is not None or args.out is not None):raise ValueError('Overrides only allowed for pilot')
        train(args.seed,args.phase,args.device,args.steps,args.out)
