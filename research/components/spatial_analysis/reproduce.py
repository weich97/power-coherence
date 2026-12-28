"""Verify the portable analysis supplement. No optimization or model inference."""
import hashlib
import gzip
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
def read(p):
    p=Path(p)
    if not p.exists() and p.with_suffix(p.suffix+'.gz').exists():
        with gzip.open(p.with_suffix(p.suffix+'.gz'),'rt',encoding='utf8') as handle:
            return json.load(handle)
    return json.loads(p.read_text(encoding='utf8'))
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()


def run():
    manifest=read(ROOT/'manifest.json')
    for name,digest in manifest['files'].items():assert sha(ROOT/name)==digest,name
    selection=read(ROOT/'inputs/selection_round_0.json')
    analysis=read(ROOT/'analysis.json')
    grid=selection['grid']
    for rep in ('legacy','power_coherence'):
        matrix=np.full((len(grid),len(grid)),np.nan)
        for row in selection['scores']:
            if row['representation']==rep and row['score'] is not None:
                matrix[grid.index(row['power_lr']),grid.index(row['factor_lr'])]=row['score']
        best=np.nanmin(matrix)
        stats=analysis['sensitivity'][rep]
        np.testing.assert_array_equal(matrix,stats['matrix'])
        assert best==stats['best_two_rate'] and np.nanmin(np.diag(matrix))==stats['best_scalar']
        for t in (5,10,20):
            assert np.sum(matrix<=best*(1+t/100))==stats['near_best_counts'][str(t)]['two_rate']
            assert np.sum(np.diag(matrix)<=best*(1+t/100))==stats['near_best_counts'][str(t)]['scalar']
    compact=read(ROOT/'inputs/evaluation_compact.json')
    for row in analysis['family']:
        source=next(r for r in compact['comparisons'] if r['kind']=='PC_vs_Conventional' and
            r['candidate']['strategy']=='two_block' and r['candidate']['updates']==80 and
            r['candidate']['geometry']=='pooled' and r['candidate']['family']==row['family'] and
            r['candidate']['origin']==row['origin'])
        for metric,stats in row['metrics'].items():
            assert stats==source['statistics'][metric]
            a,b=np.asarray(stats['reference']),np.asarray(stats['candidate'])
            value=np.mean(b-a) if metric in ('recall_m20','iou_m20') else np.mean(100*(a-b)/a)
            expected=stats['absolute_improvement']['mean'] if metric in ('recall_m20','iou_m20') else stats['relative_improvement_percent']['mean']
            assert abs(value-expected)<1e-10
    diagnostic=read(ROOT/'diagnostic_summary.json')
    allrows=[]
    max_difference=0.
    for seed in diagnostic['plan']['seeds']:
        data=read(ROOT/f'diagnostics/seed_{seed}/result.json')
        assert data['endpoint_metrics_and_maps']=='exact'
        allrows+=data['rows']
        with np.load(ROOT/f'diagnostics/seed_{seed}/components.npz',allow_pickle=False) as comps, np.load(ROOT/f'inputs/truth_seed_{seed}.npz',allow_pickle=False) as truth:
            for row in data['rows']:
                prefix=f"{row['geometry']}_{row['family']}"
                key=f"{row['origin']}_{prefix}_{row['representation']}_{row['updates']}"
                diag,low=comps[key+'_diagonal'],comps[key+'_lowrank']
                target=truth[prefix+'_truth']
                db=10*np.log10(np.maximum(target,0)+1e-12)
                outside=~((db>=db.max(-1,keepdims=True)-20)&(target.max(-1,keepdims=True)>0))
                dr=(diag*outside).sum(-1);lr=(low*outside).sum(-1);total=dr+lr
                values=dict(diagonal_trace=diag.sum(-1),lowrank_trace=low.sum(-1),outside_diagonal=dr,
                    outside_lowrank=lr,outside_total=total,outside_lowrank_share=lr/np.maximum(total,1e-20),
                    outside_within_diagonal=dr/np.maximum(diag.sum(-1),1e-20),
                    outside_within_lowrank=lr/np.maximum(low.sum(-1),1e-20))
                np.testing.assert_allclose((diag+low).sum(-1),1,rtol=0,atol=5e-7)
                for name,array in values.items():
                    diff=np.max(np.abs(array-np.asarray(row['statistics'][name])))
                    max_difference=max(max_difference,float(diff))
                    assert diff<5e-7,(seed,key,name,diff)
    for summary in diagnostic['summary']:
        selected=[r for r in allrows if r['origin']==summary['origin'] and r['representation']==summary['representation']
            and r['updates']==summary['updates'] and (summary['family']=='pooled' or r['family']==summary['family'])]
        for metric,mean in summary['means'].items():
            values=[np.mean([x for r in selected if r['seed']==seed for x in r['statistics'][metric]]) for seed in diagnostic['plan']['seeds']]
            np.testing.assert_array_equal(values,summary['seed_values'][metric])
            assert float(np.mean(values))==mean
    output=dict(status='passed',checked_files=len(manifest['files']),family_metric_cells=21*5,
        development_cells=338,diagnostic_rows=len(allrows),maximum_numpy_torch_mass_difference=max_difference,
        no_training_or_optimization=True)
    (ROOT/'verification.json').write_text(json.dumps(output,indent=2),encoding='utf8')
    print(json.dumps(output,indent=2))


if __name__=='__main__':run()
