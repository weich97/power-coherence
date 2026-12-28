"""Sequential GPU timing adapter. Does not modify the frozen experiment code."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import subprocess
import time
import numpy as np
import torch
import feedback_gpu_common as c
from aero_loc_ml.projective_covariance_control import (
    _adam_update, _strict_normalized_power, projective_objective,
    trace_normalized_csm, covariance_diagonal_map,
)

TIMING = c.PACKAGE/'evidence/feedback_gpu_timing_protocol_v2.json'


def refinement_kernel(observed,H,q,z,representation,anchor,weight,rate,steps=80):
    """Same registered Adam updates, omitting truth-based reporting and CPU copies."""
    logits=torch.log(_strict_normalized_power(q)).detach().requires_grad_(True)
    factor=z.detach().clone().requires_grad_(True)
    anchor=_strict_normalized_power(anchor).detach()
    moments=[torch.zeros_like(logits),torch.zeros_like(logits),torch.zeros_like(factor),torch.zeros_like(factor.real)]
    for step in range(steps):
        power=torch.softmax(logits,-1)
        if not bool(torch.isfinite(power).all() and (power>0).all() and torch.isfinite(factor).all()):
            raise FloatingPointError('Invalid refinement state')
        loss=projective_objective(observed,H,power,factor,representation=representation,
                                 anchor_map=anchor,anchor_weight=weight)[0]
        gp,gf=torch.autograd.grad(loss,(logits,factor))
        if not bool(torch.isfinite(gp).all() and torch.isfinite(gf).all()):
            raise FloatingPointError('Invalid refinement gradient')
        logits,moments[0],moments[1]=_adam_update(logits,gp,moments[0],moments[1],step=step+1,
            step_size=rate,beta1=0.9,beta2=0.999,epsilon=1e-8)
        factor,moments[2],moments[3]=_adam_update(factor,gf,moments[2],moments[3],step=step+1,
            step_size=rate,beta1=0.9,beta2=0.999,epsilon=1e-8)
        logits=logits.detach().requires_grad_(True)
        factor=factor.detach().requires_grad_(True)
    with torch.no_grad():
        power=torch.softmax(logits,-1)
        return covariance_diagonal_map(power,factor,representation),trace_normalized_csm(H,power,factor,representation)


def pipeline(model,key,source,geometry_inputs,p,representation=None):
    # Input C and H already reside on the GPU. Feature computation is timed.
    with torch.no_grad():
        batch=c.features(source,'cuda')
        kind=key.split('/')[0]
        raw,predicted,initial=c.output(model,kind,batch,geometry_inputs)
        if initial is None:
            return c.normalize_nonnegative_power(raw),c.diagonal_csm(raw,batch['Hs'])
        if representation is None:
            return raw,predicted
        states=c.matched_initial_coordinates(*initial,origin=kind)
        states={name:(torch.softmax(torch.log(q),-1),z) for name,(q,z) in states.items()}
        anchor=covariance_diagonal_map(*states['power_coherence'],'power_coherence')
        q,z=states[representation]
    return refinement_kernel(batch['Cs'],batch['Hs'],q,z,representation,anchor,
            p['refinement']['anchor_weight'],p['refinement']['step_sizes'][representation])


def other_gpu_pids():
    result=subprocess.run(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],
                          capture_output=True,text=True,check=True)
    return [int(x.strip()) for x in result.stdout.splitlines() if x.strip().isdigit() and int(x.strip())!=os.getpid()]


def freeze():
    p=c.load_protocol()
    target=dict(training_protocol_sha256=c.sha(c.PROTOCOL),source_sha256=c.sha(__file__),
                evaluation_seeds=p['evaluation_seeds'],dataset='circular',family='point',
                batch_size=16,warmups=1,repetitions=3,
                order='Model key sorted, initial then Conventional then PC, independently per seed.',
                includes='Feature construction, CNN or DAMAS-FISTA inference, matched state conversion where applicable, 80 Adam updates, final map and CSM.',
                excludes='Training, observation synthesis, disk/host transfers, geometry-only external PSF/ATA/eigenspectrum precomputation, ground-truth metrics.',
                memory='Per-pipeline peak allocated bytes minus allocated baseline. One model resident at a time.',
                timing='perf_counter bounded by cuda.synchronize. Abort if another GPU compute process is visible.',
                input_replay='Regenerate raw point observations from the registered seed outside timing. Verify normalized observation digest and tensors exactly. Normalize once and retain original normalized-frequency precision.',
                replaces='v1 input replay failed because saved normalized CSM was normalized again and normalized frequency was reconstructed from rounded Hz. Frozen experiment and tolerances unchanged.',
                scope='Implementation-specific batched inference on this GPU. Not architectural or cross-device complexity.')
    if (c.PACKAGE/p['output_root']/'timing_v2').exists():
        raise ValueError('Timing output already exists')
    c.new_json(TIMING,target)
    print(json.dumps(dict(path=str(TIMING),sha256=c.sha(TIMING))),flush=True)


def run():
    p=c.load_protocol()
    t=json.loads(TIMING.read_text())
    if t['training_protocol_sha256']!=c.sha(c.PROTOCOL) or t['source_sha256']!=c.sha(__file__):
        raise ValueError('Timing source or protocol changed')
    root=c.PACKAGE/p['output_root']
    done=json.loads((root/'training_and_evaluation_complete.json').read_text())
    if not done['complete'] or done['protocol_sha256']!=c.sha(c.PROTOCOL):
        raise ValueError('Evaluation incomplete')
    c.setup('cuda')
    if other_gpu_pids():raise RuntimeError('Other GPU work still active')
    out=root/'timing_v2'
    out.mkdir(exist_ok=False)
    allrows=[]
    with (out/'timings.jsonl').open('x') as ledger:
        for seed in t['evaluation_seeds']:
            endpoint=root/'endpoints'/f'seed_{seed}'/t['dataset']
            result=json.loads((endpoint/'result.json').read_text())
            entry=next(x for x in result['results'] if x['family']==t['family'])
            mapfile=endpoint/(t['family']+'.pt')
            if c.sha(mapfile)!=entry['maps_sha256']:raise ValueError('Changed evaluation maps')
            maps=torch.load(mapfile,map_location='cpu',weights_only=False)
            args=c.args_for(p,seed,'cuda')
            grid,mic,points=c.engine.make_geometry(args)
            family_index=list(c.engine.benchmark.CASES).index(t['family'])
            rng=np.random.default_rng(seed+p['streams']['evaluation_circular']+1009*family_index)
            rawrows=[c.engine.benchmark.make_observation(t['family'],grid,mic,points,c.engine.data_args(args),rng)
                     for _ in range(t['batch_size'])]
            raw=c.engine.benchmark.stack_rows(rawrows)
            source={k:raw[k].cuda() for k in ('Cs','Hs','target_power','frequency_norm','frequency_hz')}
            hz=source['frequency_hz']
            prepared=c.features(source,'cuda')
            if c.tensor_digest(prepared['Cs'],prepared['Hs'],prepared['target_power'])!=entry['observations_sha256']:
                raise ValueError('Regenerated timing observations do not match frozen evaluation')
            for key,saved in [('Cs','observed_csm'),('Hs','steering'),('target_power','truth'),('frequency_hz','frequency_hz')]:
                torch.testing.assert_close(prepared[key].cpu(),maps[saved],rtol=0,atol=0)
            fi=c.fista_inputs(prepared)
            train=root/'evaluation'/f'seed_{seed}'
            manifest=json.loads((train/'result.json').read_text())
            if c.sha(train/'models.pt')!=manifest['checkpoint_sha256']:raise ValueError('Changed trained models')
            checkpoint=torch.load(train/'models.pt',map_location='cpu',weights_only=False)
            for key,state in sorted(checkpoint['models'].items()):
                kind=key.split('/')[0]
                model=c.make_model(kind,args,grid,seed)
                model.load_state_dict(state,strict=True)
                model.eval()
                methods=[None] if kind=='damas_fista' else [None,'legacy','power_coherence']
                for method in methods:
                    for repeat in range(-t['warmups'],t['repetitions']):
                        if other_gpu_pids():raise RuntimeError('Concurrent GPU process contaminated timing')
                        torch.cuda.synchronize()
                        base=torch.cuda.memory_allocated()
                        torch.cuda.reset_peak_memory_stats()
                        started=time.perf_counter()
                        output,predicted=pipeline(model,key,source,fi,p,method)
                        torch.cuda.synchronize()
                        seconds=time.perf_counter()-started
                        peak=torch.cuda.max_memory_allocated()-base
                        reference=maps[key+'/initial' if method is None else f'{key}/{method}/80']
                        expected=c.normalize_nonnegative_power(reference)
                        observed=c.normalize_nonnegative_power(output.detach().cpu())
                        torch.testing.assert_close(observed,expected,rtol=2e-4,atol=2e-5, msg=f'Seed {seed}, model {key}, method {method}, repeat {repeat}')
                        if repeat>=0:
                            row=dict(seed=seed,model=key,method=method or 'initial',repeat=repeat,
                                     batch_size=len(hz),seconds=seconds,incremental_peak_bytes=peak,
                                     map_max_error=float((observed-expected).abs().max()))
                            ledger.write(json.dumps(row)+'\n');ledger.flush();allrows.append(row)
                        del output,predicted
                del model
            del source,prepared,fi,checkpoint
            torch.cuda.empty_cache()
            print(json.dumps(dict(seed=seed,timing_complete=True)),flush=True)
    if len(allrows)!=len(t['evaluation_seeds'])*14*t['repetitions']:
        raise ValueError('Timing row count mismatch')
    c.new_json(out/'result.json',dict(complete=True,protocol_sha256=c.sha(c.PROTOCOL),timing_protocol_sha256=c.sha(TIMING),
               rows=len(allrows),timings_sha256=c.sha(out/'timings.jsonl'),gpu=torch.cuda.get_device_name(),torch=torch.__version__))


if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--freeze',action='store_true')
    if a.parse_args().freeze:freeze()
    else:run()
