"""Replay frozen endpoints to export, not alter, their covariance power components."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import time

os.environ['OMP_NUM_THREADS']='1'
os.environ['OPENBLAS_NUM_THREADS']='1'
ROOT=Path(__file__).resolve().parent
PACKAGE=ROOT.parents[1]/'ai_damas_iclr_draft_package'
CODE=PACKAGE/'code/ai_damas_project_v2'
sys.path[:0]=[str(CODE/'scripts'),str(CODE/'src')]
import numpy as np
import torch
import run_pat_lambda0_two_rate as frozen
from aero_loc_ml.power_coherence import bounded_row_coherence, normalize_nonnegative_power
from aero_loc_ml.projective_covariance_control import _strict_normalized_power

sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
read=lambda p:json.loads(Path(p).read_text(encoding='utf8'))
write=lambda p,d:Path(p).write_text(json.dumps(d,indent=2,allow_nan=False),encoding='utf8')
OUT=ROOT/'diagnostics'


def freeze():
    p=frozen.load_protocol()
    manifest=frozen.load_manifest(p)
    OUT.mkdir(exist_ok=False)
    write(OUT/'plan.json',dict(status='frozen_before_component_replay',
        interpretation='Post-hoc descriptive diagnostic of previously observed outcomes, not an independent experiment.',
        created_at=datetime.now(timezone.utc).isoformat(),
        seeds=p['evaluation_seeds'],origins=p['origins'],families=p['source_families'],
        streams=p['evaluation_streams'],updates=[0,20,80],reported_components_at=[0,80],
        policies={r:manifest['policies'][r]['two_block'] for r in frozen.REPRESENTATIONS},
        truth_mask='Existing per-map peak-minus-20-dB rule with 1e-12 floor.',
        definition='Unit-trace diagonal residual and low-rank diagonal; sum equals reported covariance power map.',
        endpoint_rule='All replayed metrics and maps must match their frozen endpoint exactly.',
        support_statistic='Power mass outside reference support, not the false-positive pixel fraction.',
        all_conditions_retained=True,no_training_or_selection=True,
        bindings={str(x.relative_to(PACKAGE)):sha(x) for x in [frozen.FROZEN,
            frozen.root_of(p)/'evaluation_manifest.json',frozen.root_of(p)/'evaluation_compact.json']},
        runner_sha256=sha(__file__)))


def components(power,factor,rep):
    q=normalize_nonnegative_power(power)
    if rep=='legacy':
        low=torch.sum(torch.abs(factor)**2,dim=-1).real
        total=(q+low).sum(-1,keepdim=True)
        return q/total,low/total
    v,residual=bounded_row_coherence(factor)
    return q*residual,q*torch.sum(torch.abs(v)**2,dim=-1).real


def statistics(diag,low,target):
    db=10*torch.log10(torch.relu(target)+1e-12)
    truth=(db>=db.amax(-1,keepdim=True)-20)&(target.amax(-1,keepdim=True)>0)
    outside=~truth
    dr=(diag*outside).sum(-1)
    lr=(low*outside).sum(-1)
    total=dr+lr
    return dict(diagonal_trace=diag.sum(-1).tolist(),lowrank_trace=low.sum(-1).tolist(),
        outside_diagonal=dr.tolist(),outside_lowrank=lr.tolist(),outside_total=total.tolist(),
        outside_lowrank_share=(lr/total.clamp_min(1e-20)).tolist(),
        outside_within_diagonal=(dr/diag.sum(-1).clamp_min(1e-20)).tolist(),
        outside_within_lowrank=(lr/low.sum(-1).clamp_min(1e-20)).tolist())


def seed_replay(seed):
    plan=read(OUT/'plan.json')
    assert plan['runner_sha256']==sha(__file__)
    for path,digest in plan['bindings'].items():assert sha(PACKAGE/path)==digest,path
    p=frozen.load_protocol()
    torch.set_num_threads(1)
    args,grid,mics,grid_t,trained,cached=frozen.prepare_evaluation(p,seed)
    batches=[(s,frozen.stream_batches(p,args,grid,mics,grid_t,s)) for s in p['evaluation_streams']]
    folder=OUT/f'seed_{seed}'
    folder.mkdir(exist_ok=False)
    rows=[]
    arrays={}
    started=time.perf_counter()
    largest_component_error=0.0
    for origin in p['origins']:
        saved_root=frozen.root_of(p)/'evaluation'/f'seed_{seed}'/origin
        saved=read(saved_root/'result.json')
        assert sha(saved_root/'maps.npz')==saved['maps_sha256']
        with np.load(saved_root/'maps.npz',allow_pickle=False) as maps:
            for stream,families in batches:
                for family,batch in families.items():
                    geometry=stream['geometry']
                    prefix=f'{geometry}_{family}'
                    digest=frozen.swap.sweep._tensor_digest(batch['Cs'],batch['Hs'],batch['target_power'])
                    assert digest==saved['observation_hashes'][prefix]
                    target=frozen.budget.base.engine.normalize_nonnegative_power(batch['target_power'])
                    states,anchor,checks,direct,_=frozen.initial_states(p,batch,target,origin,trained)
                    for rep in frozen.REPRESENTATIONS:
                        lr=plan['policies'][rep]
                        fitted=frozen.v1.refine(batch['Cs'],batch['Hs'],*states[rep],representation=rep,
                            target=target,anchor=anchor,anchor_weight=0.,power_lr=lr[0],factor_lr=lr[1],updates=(0,20,80))
                        old=next(r for r in saved['rows'] if r['geometry']==geometry and r['family']==family
                            and r['representation']==rep and r['strategy']=='two_block')
                        difference=frozen.largest_difference(dict(status='finite',records=fitted['records']),old)
                        assert difference==0,(seed,origin,geometry,family,rep,difference)
                        for update,power_map in zip((0,20,80),fitted['maps']):
                            key=f'{prefix}_{origin}_{rep}_two_block_{update}'
                            assert np.array_equal(power_map.numpy(),maps[key]),key
                        initial_power=torch.softmax(torch.log(_strict_normalized_power(states[rep][0])),-1)
                        stages=[(0,initial_power,states[rep][1],fitted['maps'][0]),
                            (80,fitted['final_power'],fitted['final_factor'],fitted['maps'][-1])]
                        for update,power,factor,power_map in stages:
                            with torch.no_grad():
                                diag,low=components(power,factor,rep)
                                err=float((diag+low-power_map).abs().max())
                                largest_component_error=max(largest_component_error,err)
                                assert err<3e-7
                                assert float(((diag+low).sum(-1)-1).abs().max())<5e-7
                                stats=statistics(diag,low,target)
                            key=f'{origin}_{prefix}_{rep}_{update}'
                            arrays[key+'_diagonal']=diag.numpy()
                            arrays[key+'_lowrank']=low.numpy()
                            rows.append(dict(seed=seed,origin=origin,geometry=geometry,family=family,
                                representation=rep,updates=update,statistics=stats))
                    print(json.dumps(dict(seed=seed,origin=origin,geometry=geometry,family=family,
                        elapsed_seconds=round(time.perf_counter()-started,1))),flush=True)
    np.savez_compressed(folder/'components.npz',**arrays)
    result=dict(status='complete',seed=seed,rows=rows,endpoint_metrics_and_maps='exact',
        largest_component_error=largest_component_error,component_sha256=sha(folder/'components.npz'),
        plan_sha256=sha(OUT/'plan.json'),elapsed_seconds=time.perf_counter()-started)
    write(folder/'result.json',result)
    return dict(seed=seed,seconds=result['elapsed_seconds'],rows=len(rows))


def aggregate():
    plan=read(OUT/'plan.json')
    results=[read(OUT/f'seed_{s}/result.json') for s in plan['seeds']]
    assert all(r['status']=='complete' and r['plan_sha256']==sha(OUT/'plan.json') for r in results)
    for r in results:assert sha(OUT/f"seed_{r['seed']}/components.npz")==r['component_sha256']
    rows=[row for r in results for row in r['rows']]
    summary=[]
    for origin in plan['origins']:
        for family in [*plan['families'],'pooled']:
            for rep in frozen.REPRESENTATIONS:
                for update in (0,80):
                    chosen=[r for r in rows if r['origin']==origin and r['representation']==rep and
                        r['updates']==update and (family=='pooled' or r['family']==family)]
                    values={key:[float(np.mean([v for r in chosen if r['seed']==s for v in r['statistics'][key]]))
                        for s in plan['seeds']] for key in chosen[0]['statistics']}
                    summary.append(dict(origin=origin,family=family,representation=rep,updates=update,
                        seed_values=values,means={k:float(np.mean(v)) for k,v in values.items()}))
    result=dict(status='complete',plan=plan,plan_sha256=sha(OUT/'plan.json'),summary=summary,
        seeds=len(results),trajectories=len(rows)//2,observations_per_trajectory=16,
        maximum_component_error=max(r['largest_component_error'] for r in results),
        endpoint_metrics_and_maps='exact',result_bindings={str((OUT/f"seed_{r['seed']}/result.json").relative_to(ROOT)):
            sha(OUT/f"seed_{r['seed']}/result.json") for r in results})
    write(ROOT/'diagnostic_summary.json',result)
    print(json.dumps([r for r in summary if r['family']=='pooled' and r['updates']==80],indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['freeze','replay','aggregate'])
    args=parser.parse_args()
    if args.action=='freeze':freeze()
    elif args.action=='aggregate':aggregate()
    else:
        plan=read(OUT/'plan.json')
        with ProcessPoolExecutor(max_workers=2) as pool:
            futures=[pool.submit(seed_replay,s) for s in plan['seeds']]
            for f in as_completed(futures):print(json.dumps(f.result()),flush=True)
        aggregate()
