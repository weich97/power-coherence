"""Descriptive analysis of the frozen no-anchor paired control."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

ROOT = Path(__file__).resolve().parent
PACKAGE = ROOT.parents[1] / 'ai_damas_iclr_draft_package'
EVIDENCE = PACKAGE / 'evidence'
DATA = PACKAGE / 'code/ai_damas_project_v2/outputs/pat_lambda0_two_rate_v1'
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
read = lambda p: json.loads(Path(p).read_text(encoding='utf8'))


def run():
    protocol = read(EVIDENCE/'pat_lambda0_two_rate_protocol_v1.json')
    selection = read(DATA/'selection_round_0.json')
    compact = read(DATA/'evaluation_compact.json')
    receipt = read(EVIDENCE/'pat_lambda0_two_rate_receipt_v1.json')
    for record in receipt['git_ignored_outputs']['files']:
        assert sha(PACKAGE/record['path']) == record['sha256']
    for record in compact['inputs']:
        assert sha(PACKAGE/record['path']) == record['sha256']
    sys.path[:0]=[str(PACKAGE/'code/ai_damas_project_v2/scripts'),str(PACKAGE/'code/ai_damas_project_v2/src')]
    import run_pat_lambda0_two_rate as frozen
    checked_protocol=frozen.load_protocol()
    checked_grid,by_key,shards,bound=frozen.development_panel(checked_protocol,0)
    assert checked_grid==selection['grid']
    assert frozen.scores_for(checked_protocol,checked_grid,by_key)==selection['scores']
    assert frozen.decide(checked_grid,selection['scores'])['selected']==selection['selected']
    assert selection['protocol_sha256'] == sha(EVIDENCE/'pat_lambda0_two_rate_protocol_v1.json')
    grid = selection['grid']
    sensitivity = {}
    matrices = {}
    for rep in ('legacy','power_coherence'):
        rows = [r for r in selection['scores'] if r['representation']==rep]
        matrix = np.full((len(grid),len(grid)),np.nan)
        for row in rows:
            if row['score'] is not None:
                matrix[grid.index(row['power_lr']),grid.index(row['factor_lr'])] = row['score']
        finite = np.isfinite(matrix)
        best = np.nanmin(matrix)
        scalar = np.diag(matrix)
        chosen = selection['selected'][rep]
        assert best == chosen['two_block']['score']
        assert np.nanmin(scalar) == chosen['scalar']['score']
        sensitivity[rep] = dict(total_cells=matrix.size,finite_cells=int(finite.sum()),
            failed_cells=int((~finite).sum()),best_two_rate=best,
            best_scalar=float(np.nanmin(scalar)),
            scalar_excess_over_best_percent=float(100*(np.nanmin(scalar)/best-1)),
            two_rate_reduction_vs_scalar_percent=float(100*(1-best/np.nanmin(scalar))),
            near_best_counts={str(t):dict(two_rate=int(np.sum(matrix<=best*(1+t/100))),
                scalar=int(np.sum(scalar<=best*(1+t/100)))) for t in (5,10,20)},
            selected=chosen,matrix=matrix.tolist())
        matrices[rep]=matrix
    family=[]
    for row in compact['comparisons']:
        key=row['candidate']
        if (row['kind']=='PC_vs_Conventional' and key['strategy']=='two_block' and
                key['updates']==80 and key['geometry']=='pooled'):
            family.append(dict(origin=key['origin'],family=key['family'],
                metrics={m:row['statistics'][m] for m in
                    ('csm_error','shape_l1','fp_m20','recall_m20','iou_m20')}))
    assert len(family)==21
    # Recompute displayed effects directly from the saved per-observation endpoints.
    raw={}
    for binding in compact['inputs']:
        if binding['path'].endswith('/result.json'):
            saved=read(PACKAGE/binding['path'])
            for row in saved['rows']:
                if row['strategy']!='two_block':continue
                terminal=next(v for v in row['records'] if v['updates']==80)
                key=(row['seed'],row['origin'],row['geometry'],row['family'],row['representation'])
                assert key not in raw
                raw[key]=terminal['metrics']
    for record in family:
        origin,fam=record['origin'],record['family']
        for metric,stats in record['metrics'].items():
            arrays=[]
            for rep in ('legacy','power_coherence'):
                arrays.append(np.array([np.mean([v for k,m in raw.items() if k[0]==seed and k[1]==origin
                    and k[4]==rep and (fam=='pooled' or k[3]==fam) for v in m[metric]])
                    for seed in protocol['evaluation_seeds']]))
            a,b=arrays
            np.testing.assert_allclose(a,stats['reference'],rtol=0,atol=2e-15)
            np.testing.assert_allclose(b,stats['candidate'],rtol=0,atol=2e-15)
            computed=float(np.mean(b-a)) if metric in ('recall_m20','iou_m20') else float(np.mean(100*(a-b)/a))
            expected=stats['absolute_improvement']['mean'] if metric in ('recall_m20','iou_m20') else stats['relative_improvement_percent']['mean']
            assert abs(computed-expected)<1e-11,(origin,fam,metric,computed,expected)
    out=dict(status='complete',description='Post-hoc descriptive reaggregation; no new selection or evaluation.',
        bindings={p.name:sha(p) for p in (DATA/'selection_round_0.json', DATA/'evaluation_compact.json',
            EVIDENCE/'pat_lambda0_two_rate_protocol_v1.json')},
        sensitivity=sensitivity,family=family,development_scores_reaggregated_from_raw_shards=True,
        family_effects_reaggregated_from_raw_observations=True,
        within_representation_csm=receipt['evaluation']['two_rate_vs_one_rate_within_parameterization_csm'])
    (ROOT/'analysis.json').write_text(json.dumps(out,indent=2,allow_nan=False),encoding='utf8')
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.labelsize':9,
        'axes.linewidth':0.7,'xtick.labelsize':8,'ytick.labelsize':8,'pdf.fonttype':42})
    fig,axes=plt.subplots(1,3,figsize=(11.5,3.25),gridspec_kw={'width_ratios':[1,1,1.1]})
    colors=['#b64d36','#246bb0']
    norm=LogNorm(vmin=.01,vmax=max(np.nanmax(m) for m in matrices.values()))
    for i,(rep,name) in enumerate([('legacy','Conventional'),('power_coherence','PC')]):
        ax=axes[i]
        im=ax.imshow(matrices[rep],origin='lower',cmap='viridis_r',norm=norm,aspect='equal')
        ax.set_xticks([0,3,6,9,12],['0.0001','0.001','0.01','0.1','1'])
        ax.set_yticks([0,3,6,9,12],['0.0001','0.001','0.01','0.1','1'])
        ax.set_xlabel('Factor learning rate')
        ax.set_ylabel('Power learning rate')
        for policy,mark,edge in [('scalar','o','white'),('two_block','D','black')]:
            r=selection['selected'][rep][policy]
            ax.scatter(grid.index(r['factor_lr']),grid.index(r['power_lr']),marker=mark,
                s=47,facecolors='none',edgecolors=edge,linewidths=1.5)
        ax.text(.5,-.31,f'({chr(97+i)}) {name}',ha='center',transform=ax.transAxes)
    fig.subplots_adjust(left=.055,right=.97,top=.97,bottom=.27,wspace=.48)
    cax=fig.add_axes([.623,.30,.011,.62])
    # Move the shared colorbar into the gap before the third panel.
    fig.colorbar(im,cax=cax)
    axes[2].set_position([.755,.27,.215,.69])
    for color,(rep,name) in zip(colors,[('legacy','Conventional'),('power_coherence','PC')]):
        axes[2].loglog(grid,np.diag(matrices[rep]),'-o',color=color,markersize=3,label=name)
        axes[2].axhline(sensitivity[rep]['best_two_rate'],color=color,linestyle='--',linewidth=1)
    axes[2].set_xlabel('Shared learning rate')
    axes[2].set_ylabel('Development CSM error')
    axes[2].grid(True,alpha=.15)
    axes[2].legend(fontsize=8,frameon=True,facecolor='white',framealpha=.95,edgecolor='none',loc='upper right')
    axes[2].text(.5,-.31,'(c) One-rate search',ha='center',transform=axes[2].transAxes)
    target=ROOT/'source/figures/pat_rate_response.pdf'
    fig.savefig(target,metadata={k:None for k in ['Title','Author','Subject','Keywords','Creator','Producer','CreationDate','ModDate']})
    fig.savefig(ROOT/'rate_response.png',dpi=170)
    plt.close(fig)
    labels={'point':'Point','line':'Line','arc':'Arc','coherent_line':'Coherent line',
        'coherent_arc':'Coherent arc','turbine_blade':'Blade mixture','pooled':'All families'}
    origins=[('legacy_trained','Conventional-trained CNN'),('power_coherence_trained','PC-trained CNN'),
        ('deterministic','Deterministic')]
    lines=[r'\begin{tabular}{lrrrrr}',r'\toprule',
        r'Source family & CSM (\%) & Shape (\%) & FP (\%) & Recall (pp) & IoU (pp) \\',r'\midrule']
    for oi,(origin,label) in enumerate(origins):
        lines.append(r'\multicolumn{6}{l}{'+label+r'} \\')
        for fam in [*protocol['source_families'],'pooled']:
            r=next(x for x in family if x['origin']==origin and x['family']==fam)['metrics']
            vals=[r[m]['relative_improvement_percent']['mean'] for m in ('csm_error','shape_l1','fp_m20')]
            vals += [100*r[m]['absolute_improvement']['mean'] for m in ('recall_m20','iou_m20')]
            lines.append(labels[fam]+' & '+' & '.join(f'{v:+.1f}' for v in vals)+r' \\')
        if oi<2: lines.append(r'\midrule')
    lines += [r'\bottomrule',r'\end{tabular}']
    (ROOT/'source/tables/pat_noanchor_family.tex').write_text('\n'.join(lines)+'\n',encoding='utf8')
    if (ROOT/'diagnostic_summary.json').exists():
        diagnostic=read(ROOT/'diagnostic_summary.json')
        rows=diagnostic['summary']
        lines=[r'\begin{tabular}{lrrrr}',r'\toprule',
            r'Source family & Low-rank share & Outside: diagonal & Outside: low-rank & Outside: total \\',r'\midrule']
        for oi,(origin,label) in enumerate(origins):
            lines.append(r'\multicolumn{5}{l}{'+label+r'} \\')
            for fam in ('pooled','coherent_line','coherent_arc'):
                pair=[next(r for r in rows if r['origin']==origin and r['family']==fam and r['representation']==rep and r['updates']==80)['means']
                    for rep in ('legacy','power_coherence')]
                vals=[f'{100*pair[0][m]:.1f} / {100*pair[1][m]:.1f}' for m in ('lowrank_trace','outside_diagonal','outside_lowrank','outside_total')]
                lines.append(labels[fam]+' & '+' & '.join(vals)+r' \\')
            if oi<2:lines.append(r'\midrule')
        lines+=[r'\bottomrule',r'\end{tabular}']
        (ROOT/'source/tables/pat_power_components.tex').write_text('\n'.join(lines)+'\n',encoding='utf8')
    print(json.dumps({k:{x:y for x,y in v.items() if x not in ('matrix','selected')} for k,v in sensitivity.items()},indent=2))


if __name__=='__main__':run()
