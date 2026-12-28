"""Render verified E1/E2 results without selection on comparative improvement."""
import argparse,json,hashlib,sys
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

PACKAGE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PACKAGE/'code/ai_damas_project_v2/scripts'))
import summarize_feedback_gpu as summary

def read(path):return json.loads(path.read_text(encoding='utf8'))
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
METADATA={key:None for key in ('Creator','Producer','CreationDate','ModDate','Title','Author','Subject','Keywords')}

def build(root,manuscript,audit):
    root,manuscript,audit=map(Path,(root,manuscript,audit))
    audit.mkdir(exist_ok=False,parents=True)
    (manuscript/'tables').mkdir(exist_ok=True,parents=True)
    (manuscript/'figures').mkdir(exist_ok=True,parents=True)
    data=read(root/'analysis.json');protocol=read(PACKAGE/'evidence/feedback_gpu_protocol_v1.json')
    if data['protocol_sha256']!=sha(PACKAGE/'evidence/feedback_gpu_protocol_v1.json'):raise ValueError('Analysis binding')
    metrics=['shape_l1','fp_m20','recall_m20','iou_m20','csm_error']
    outputs={};table_rows={}
    for dataset in ['circular','acoular']:
        rows=[r for r in data['summary'] if r['dataset']==dataset and (r['method']=='initial' or r['updates']==80)]
        rows.sort(key=lambda r:(r['model'].split('/')[1],r['model'].split('/')[0],['initial','legacy','power_coherence'].index(r['method'])))
        lines=[r'\begin{tabular}{lllrrrrr}',r'\toprule',r'Training & Model / initializer & Output & Shape $\downarrow$ & FP-pix $\downarrow$ & Recall $\uparrow$ & IoU $\uparrow$ & CSM $\downarrow$ \\',r'\midrule']
        for row in rows:
            kind,domain,_=row['model'].split('/')
            name={'damas_fista':'DAMAS-FISTA-Net','legacy':'Conv.-trained CNN','power_coherence':'PC-trained CNN'}[kind]
            output={'initial':'Direct','legacy':'Conv., 80','power_coherence':'PC, 80'}[row['method']]
            lines.append(' & '.join([{'analytic':'Analytic','finite_snapshot':'Finite snapshots'}[domain],name,output]+[f"{row['mean'][m]:.3f}" for m in metrics])+r' \\')
        lines.extend([r'\bottomrule',r'\end{tabular}'])
        path=manuscript/f'tables/feedback_{dataset}.tex'
        path.write_text('\n'.join(lines)+'\n',encoding='utf8');outputs[path.relative_to(manuscript).as_posix()]=sha(path)
        table_rows[dataset]=rows
    timing=[json.loads(line) for line in (root/'timing_v2/timings.jsonl').read_text().splitlines()]
    timing_rows=[]
    for model,method in sorted({(r['model'],r['method']) for r in timing}):
        rows=[r for r in timing if (r['model'],r['method'])==(model,method)]
        means=[np.mean([r['seconds'] for r in rows if r['seed']==seed])*1000 for seed in protocol['evaluation_seeds']]
        timing_rows.append(dict(model=model,method=method,mean_batch_ms=float(np.mean(means)),seed_std_ms=float(np.std(means,ddof=1)),
                               max_incremental_mib=max(r['incremental_peak_bytes'] for r in rows)/2**20,seed_mean_ms=means))
    grouped=[]
    for dataset in ['circular','acoular']:
        for domain in ['analytic','finite_snapshot']:
            for method in ['initial','legacy','power_coherence']:
                selected=[r for r in table_rows[dataset] if not r['model'].startswith('damas_fista') and r['model'].split('/')[1]==domain and r['method']==method]
                grouped.append(dict(dataset=dataset,domain=domain,method=method,
                    mean={m:float(np.mean([r['mean'][m] for r in selected])) for m in metrics}))
    selections=[];panels=[]
    seed=protocol['evaluation_seeds'][0]
    # Fixed default initializer and analytic training, applied to every family.
    # No conditioning on which method wins, including the Acoular examples.
    model='legacy/analytic/0.003';external='damas_fista/analytic/0.0003'
    for dataset in ['circular','acoular']:
        directory=root/'endpoints'/f'seed_{seed}'/dataset
        result=read(directory/'result.json')
        for family in result['results']:
            file=directory/(family['family']+'.pt')
            if sha(file)!=family['maps_sha256']:raise ValueError('Changed map')
            row=next(r for r in family['rows'] if r['model']==model and r['method']=='power_coherence' and r['updates']==80)
            errors=np.asarray(row['metrics']['shape_l1']);median=float(np.median(errors))
            index=int(np.argmin(np.abs(errors-median)))
            maps=torch.load(file,map_location='cpu',weights_only=False)
            keys=['truth',external+'/initial',model+'/initial',model+'/legacy/80',model+'/power_coherence/80']
            values=[maps[k][index].numpy() for k in keys]
            selections.append(dict(dataset=dataset,family=family['family'],seed=seed,observation_index=index,
                 model=model,rule='Nearest median PC shape-L1 in first seed, first index on tie. Same analytic Conv.-trained initializer for all families.',
                 median_shape=median,selected_shape=float(errors[index]),maps_sha256=sha(file),frequency_hz=float(maps['frequency_hz'][index]),
                 metrics={k:{m:float(v[0]) for m,v in summary.spatial_metrics(a[None],values[0][None]).items()} for k,a in zip(keys[1:],values[1:])}))
            panels.append(dict(dataset=dataset,family=family['family'],values=values))
    (audit/'all_selected_scenes.json').write_text(json.dumps(selections,indent=2)+'\n')
    for dataset in ['circular','acoular']:
        chosen=[p for p in panels if p['dataset']==dataset]
        count=len(chosen)
        with plt.rc_context({'font.family':'DejaVu Sans','font.size':7,'pdf.fonttype':42}):
            fig,axes=plt.subplots(count,5,figsize=(7.1,1.62*count+.35),sharex=True,sharey=True)
            fig.subplots_adjust(left=.080,right=.91,bottom=.16 if count==2 else .05,top=.91 if count==2 else .965,hspace=.80,wspace=.16)
            for i,panel in enumerate(chosen):
                truth=np.maximum(panel['values'][0],0);truth=truth/max(truth.sum(),1e-12)
                for j,value in enumerate(panel['values']):
                    v=np.maximum(value,0);v=v/max(v.sum(),1e-12)
                    db=10*np.log10(np.maximum(v/max(truth.max(),1e-12),1e-3))
                    ax=axes[i,j]
                    mesh=ax.imshow(db.reshape(17,21),origin='lower',extent=[-.6,.6,-.45,.45],vmin=-30,vmax=0,cmap='viridis',interpolation='nearest',aspect='equal')
                    ax.set_xticks([-.6,0,.6]);ax.set_yticks([-.45,0,.45]);ax.tick_params(pad=1,length=2)
                    if i==0:ax.set_title(['Truth','DAMAS-FISTA-Net','CNN output','Conventional','PC'][j],pad=5,fontsize=7)
                    if j==0:ax.set_ylabel('y (m)',labelpad=2)
                    if count==2 or i==count-1:ax.set_xlabel('x (m)',labelpad=1)
                    if count==2:ax.tick_params(labelbottom=True)
                label={'points3':'Three independent points','coherent_pair':'Coherent pair and independent point'}.get(panel['family'],panel['family'].replace('_',' ').capitalize())
                y=axes[i,0].get_position().y0-.115 if count==2 else axes[i,0].get_position().y0-.025
                fig.text(.485,y,f'({chr(97+i)}) {label}',ha='center',va='top',fontsize=8)
            color=fig.add_axes([.935,.30,.016,.41 if count==2 else .40])
            fig.colorbar(mesh,cax=color,ticks=[-30,-20,-10,0])
            color.set_title('dB',fontsize=7,pad=5)
            target=manuscript/'figures/feedback_acoular_maps.pdf' if dataset=='acoular' else audit/'feedback_synthetic_maps.pdf'
            fig.savefig(target,metadata=METADATA)
            fig.savefig(audit/f'feedback_{dataset}_maps.png',dpi=170)
            plt.close(fig)
            if dataset=='acoular':outputs[target.relative_to(manuscript).as_posix()]=sha(target)
    receipt=dict(status='verified_data_render',protocol_sha256=data['protocol_sha256'],analysis_sha256=sha(root/'analysis.json'),
                 outputs=outputs,table_rows=table_rows,origin_averages=grouped,timing=timing_rows,
                 selection=selections,selection_qualification='Origin/domain held fixed for readability. Images illustrate prescribed median-error cases, not favorable-case selection.')
    (audit/'render_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf8')
    print(json.dumps(dict(tables=2,figures=2,selected_scenes=len(selections),timing_rows=len(timing_rows))))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--manuscript',required=True);p.add_argument('--audit',required=True)
    args=p.parse_args();build(args.root,args.manuscript,args.audit)
