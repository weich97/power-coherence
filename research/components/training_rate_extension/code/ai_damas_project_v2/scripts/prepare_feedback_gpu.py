"""Create a source-bound candidate, then freeze only after numerical preflight."""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import feedback_gpu_common as c

def prepare(freeze, candidate='feedback_gpu_candidate_v2.json'):
    source=c.PACKAGE/'evidence/projective_optimizer_budget_protocol_v2.json'
    base=json.loads(source.read_text())
    p=dict(status='frozen_before_development' if freeze else 'candidate_for_pilot',
           created_at=datetime.now(timezone.utc).isoformat(),
           output_root='results/feedback_gpu_v1',training_config=base['training_config'],
           development_seeds=[2029,2039,2053],evaluation_seeds=[2063,2069,2081,2083,2087,2089,2099,2111],
           training_rates=[0.0003,0.001,0.0015,0.003],snapshot_count=256,
           development_per_family=8,evaluation_per_family=16,
           streams=dict(training=8120000,snapshots=8130000,development=8140000,
                        evaluation_circular=8160000,evaluation_spiral=8170000,acoular=8180000),
           refinement=dict(updates=[0,80],anchor_weight=0.05,step_sizes={'legacy':0.002,'power_coherence':0.05},
                           selection='Imported previous internal development rates, not retuned on new evaluation'),
           external=dict(name='DAMAS-FISTA-Net',source='https://github.com/HauLiang/DAMAS-FISTA-Net',
                         commit='bd74ab0e4fda2c37e3ef13fefd1fb0fbab1678c4',layers=5,
                         adaptation='Grid-sized mapping layer and geometry-specific steering/PSF. Original forward retained.',
                         loss='Original sum squared map error; unit-sum targets',optimizer='Adam, weight_decay=0.01'),
           selection='Mean initial-map shape-L1 equally over six families and three development seeds, separately for each model/domain. Tie: smaller rate.',
           finite_snapshot='256 iid proper complex Gaussian microphone snapshots with analytic covariance. Not an Acoular time-domain training set.',
           comparison='Paired fresh synthetic seeds. Same scenes and initial weights across analytic/finite domains; only CSM sampling differs.',
           acoular=dict(version='26.04',cases=['points3','coherent_pair'],per_case=8,
                        fs=12800.,block=1024,duration_s=10.,noise_frac=0.05),
           evaluation=dict(datasets=['circular','acoular'], endpoints=[0,80], same_initial_tolerance=2e-5,
                           primary='Paired seed means of shape-L1. Also report FP-pix, Recall, IoU and best-scaled full CSM residual.',
                           external_csm='Diagonal map-induced CSM only, not an inferred coherent covariance.',
                           maps='All evaluation maps saved. Representative scene is nearest the median PC shape-L1 of the first evaluation seed, per family, without conditioning on improvement.'),
           timing='GPU synchronized inference, sequential comparison only. Concurrent training times are not inference efficiency evidence.',
           no_measured_data=True,no_source_family_oracle=True)
    candidates={source,*list((c.ROOT/'src').rglob('*.py'))}
    names=['train_submission_synthetic_benchmark.py','run_power_coherence_smoke.py',
           'run_crosssim_acoular.py','feedback_gpu_common.py','run_feedback_gpu.py','prepare_feedback_gpu.py',
           'evaluate_feedback_gpu.py','preflight_feedback_gpu.py','dispatch_feedback_gpu.py']
    candidates.update(c.ROOT/'scripts'/name for name in names)
    candidates.update((c.ROOT/'third_party/damas_fista_net').iterdir())
    p['bindings']=[dict(path=path.relative_to(c.PACKAGE).as_posix(),sha256=c.sha(path)) for path in sorted(candidates) if path.is_file()]
    # Scan structured prior protocol fields, not incidental numeric strings.
    def shifts(obj):
        if isinstance(obj,dict):
            for k,v in obj.items():
                if 'seed_shift' in k and isinstance(v,int):yield v
                yield from shifts(v)
        elif isinstance(obj,list):
            for v in obj:yield from shifts(v)
    for path in (c.PACKAGE/'evidence').glob('*.json'):
        if path.name.startswith('feedback_gpu_'):continue
        if set(shifts(json.loads(path.read_text(encoding='utf8')))) & set(p['streams'].values()):
            raise ValueError('Registered stream collision: '+path.name)
    target=c.PACKAGE/'evidence'/('feedback_gpu_protocol_v1.json' if freeze else candidate)
    if freeze:
        root=c.PACKAGE/p['output_root']
        if any((root/d).exists() for d in ('development','evaluation')):raise ValueError('Formal results already exist')
        preflight=c.PACKAGE/'evidence/feedback_gpu_preflight_v1.json'
        test=json.loads(preflight.read_text())
        if not test['passed']:raise ValueError('Preflight failed')
        p['preflight_sha256']=c.sha(preflight)
    c.new_json(target,p)
    print(json.dumps(dict(path=str(target),sha256=c.sha(target),bindings=len(p['bindings']))))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--freeze',action='store_true')
    parser.add_argument('--candidate',default='feedback_gpu_candidate_v2.json')
    args=parser.parse_args()
    prepare(args.freeze,args.candidate)
