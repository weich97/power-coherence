"""Reconstruct all reported spatial metrics and paired seed contrasts locally."""
import argparse
import itertools
import json
from pathlib import Path
import numpy as np
import torch
import feedback_gpu_common as c


def spatial_metrics(values, truth):
    def normalize(x):
        x=np.maximum(x,0)
        return x/np.maximum(x.sum(-1,keepdims=True),1e-12)
    prediction=normalize(values)
    target=normalize(truth)
    masks=[]
    for value in (prediction,target):
        db=10*np.log10(np.maximum(value,0)+1e-12)
        masks.append((db>=db.max(-1,keepdims=True)-20)&(value.max(-1,keepdims=True)>0))
    pred,actual=masks
    tp=(pred&actual).sum(-1)
    union=(pred|actual).sum(-1)
    size=actual.sum(-1)
    return dict(shape_l1=np.abs(prediction-target).sum(-1),
                fp_m20=(pred&~actual).sum(-1)/np.maximum(pred.sum(-1),1),
                recall_m20=np.where(size>0,tp/np.maximum(size,1),1),
                iou_m20=np.where(union>0,tp/np.maximum(union,1),1))


def paired(reference,test,lower):
    a=np.asarray(reference,dtype=float)
    b=np.asarray(test,dtype=float)
    difference=a-b if lower else b-a
    signs=np.asarray(list(itertools.product([-1,1],repeat=len(a))))
    pvalue=float(np.mean(np.abs((signs*difference).mean(-1))>=abs(difference.mean())-1e-14))
    sem=difference.std(ddof=1)/np.sqrt(len(a))
    # df=7, two-sided 95% Student-t interval, fixed eight paired seeds.
    if len(a)!=8:raise ValueError('Expected eight paired seeds')
    radius=2.3646242515927844*sem
    return dict(reference_mean=float(a.mean()),test_mean=float(b.mean()),
                favorable_difference=float(difference.mean()),ci95=[float(difference.mean()-radius),float(difference.mean()+radius)],
                favorable_seeds=int((difference>0).sum()),exact_two_sided_sign_flip_p=pvalue,
                relative_reduction_mean=float(np.mean((a-b)/a)) if lower and np.all(a>0) else None)


def main(root):
    root=Path(root)
    p=c.load_protocol()
    grouped={}
    spatial_count=0
    for seed,dataset in itertools.product(p['evaluation_seeds'],p['evaluation']['datasets']):
        directory=root/'endpoints'/f'seed_{seed}'/dataset
        r=json.loads((directory/'result.json').read_text())
        if r['protocol_sha256']!=c.sha(c.PROTOCOL):raise ValueError('Endpoint protocol mismatch')
        for family in r['results']:
            path=directory/(family['family']+'.pt')
            if c.sha(path)!=family['maps_sha256']:raise ValueError('Map hash mismatch')
            maps=torch.load(path,map_location='cpu',weights_only=False)
            truth=maps['truth'].numpy()
            for row in family['rows']:
                model,method,step=row['model'],row['method'],row['updates']
                mapkey=model+'/initial' if method=='initial' else f'{model}/{method}/{step}'
                values=spatial_metrics(maps[mapkey].numpy(),truth)
                for metric,computed in values.items():
                    np.testing.assert_allclose(computed,row['metrics'][metric],atol=2e-6,rtol=2e-5)
                spatial_count+=len(truth)
                key=(dataset,model,method,step)
                grouped.setdefault(key,{}).setdefault(seed,[]).append(
                    dict(family=family['family'],**{k:float(np.mean(v)) for k,v in row['metrics'].items()}))
    summary=[]
    means={}
    metrics=['shape_l1','fp_m20','recall_m20','iou_m20','csm_error']
    for key,seeds in sorted(grouped.items()):
        if set(seeds)!=set(p['evaluation_seeds']):raise ValueError('Incomplete seed coverage')
        means[key]={name:[float(np.mean([r[name] for r in seeds[seed]])) for seed in p['evaluation_seeds']] for name in metrics}
        summary.append(dict(dataset=key[0],model=key[1],method=key[2],updates=key[3],
                            seed_means=means[key],mean={k:float(np.mean(v)) for k,v in means[key].items()}))
    comparisons=[]
    for dataset in p['evaluation']['datasets']:
        for key in list(means):
            if key[0]!=dataset or key[2]!='power_coherence' or key[3]!=80:continue
            conv=(dataset,key[1],'legacy',80)
            initial=(dataset,key[1],'initial',0)
            domain=key[1].split('/')[1]
            external=next(k for k in means if k[0]==dataset and k[1].startswith('damas_fista/'+domain+'/') and k[2]=='initial')
            for label,reference in [('paired_conventional',conv),('initial',initial),('external_context',external)]:
                comparisons.append(dict(dataset=dataset,reference=reference[1:],test=key[1:],comparison=label,
                    statistics={name:paired(means[reference][name],means[key][name],name not in ('recall_m20','iou_m20')) for name in metrics},
                    note='External CSM is diagonal-map-induced, not a coherent covariance estimate.' if label=='external_context' else ''))
        for kind in c.KINDS:
            analytic=next(k for k in means if k[0]==dataset and k[1].startswith(kind+'/analytic/') and k[2]=='initial')
            finite=next(k for k in means if k[0]==dataset and k[1].startswith(kind+'/finite_snapshot/') and k[2]=='initial')
            comparisons.append(dict(dataset=dataset,reference=analytic[1:],test=finite[1:],comparison='training_domain_initial',
                statistics={name:paired(means[analytic][name],means[finite][name],name not in ('recall_m20','iou_m20')) for name in metrics}))
    c.new_json(root/'analysis.json',dict(protocol_sha256=c.sha(c.PROTOCOL),spatial_observations_checked=spatial_count,
               summary=summary,contrasts=comparisons,statistics='Family-macro then paired seed means. Descriptive unadjusted intervals and sign-flip p-values. No multiplicity-corrected significance claims.'))
    print(json.dumps(dict(spatial_observations_checked=spatial_count,summary_rows=len(summary),contrasts=len(comparisons))),flush=True)


if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--root',required=True)
    main(a.parse_args().root)
