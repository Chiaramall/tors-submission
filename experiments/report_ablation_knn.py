"""Finalize one complete dataset of SASRec ablations or KNN robustness."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from paired_significance import paired,holm


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir',required=True);p.add_argument('--dataset',required=True)
    p.add_argument('--family',choices=['sasrec','knn'],required=True)
    p.add_argument('--completed-only',action='store_true')
    args=p.parse_args();root=Path(args.run_dir);rows=[];summaries=[]
    if args.family=='sasrec':
        manifest=json.loads((root/'manifest.json').read_text())
        jobs=[j for j in manifest['jobs'] if j['dataset']==args.dataset]
        pending=[j['variant'] for j in jobs if not (Path(j['output_dir'])/'robustness'/'SUCCESS').exists()]
        if args.completed_only:jobs=[j for j in jobs if j['variant'] not in pending]
        folders=[(j['variant'],Path(j['output_dir'])/'robustness'/'SASRec_per_user.csv') for j in jobs]
    else:
        folders=[(name,root/'knn'/args.dataset/f'{name}_per_user.csv') for name in ['ItemKNN','UserKNN']]
    reference_users=None
    for label,path in folders:
        assert (path.parent/'SUCCESS').exists(),f'Incomplete {path}'
        f=pd.read_csv(path)
        for (kind,intensity),g in f.groupby(['perturbation','intensity']):
            g=g.sort_values('user_idx')
            if reference_users is None:reference_users=g.user_idx.to_numpy()
            np.testing.assert_array_equal(reference_users,g.user_idx)
            record=dict(model=label,perturbation=kind,intensity=intensity,n_users=len(g),rbo=g.topk_rbo.mean())
            for metric in ['ndcg','recall']:
                a,b=g['original_'+metric].values,g['perturbed_'+metric].values
                t,pvalue,delta,lo,hi=paired(a,b)
                rows.append(dict(model=label,perturbation=kind,intensity=intensity,metric=metric,n_users=len(g),
                    original_mean=a.mean(),perturbed_mean=b.mean(),delta_mean=delta,t=t,p_raw=pvalue,ci95_low=lo,ci95_high=hi))
                record['original_'+metric]=a.mean();record['delta_'+metric]=delta
            if args.family=='knn' and kind=='swap':
                assert np.all(g.delta_ndcg==0) and np.all(g.delta_recall==0) and np.allclose(g.topk_rbo,1)
            summaries.append(record)
    tests=pd.DataFrame(rows);tests['p_holm']=holm(tests.p_raw)
    out=Path('results/tables')/('sasrec_ablation' if args.family=='sasrec' else 'knn')
    out.mkdir(parents=True,exist_ok=True)
    tests.to_csv(root/f'{args.family}_{args.dataset}_paired_tests.csv',index=False)
    pd.DataFrame(summaries).to_csv(root/f'{args.family}_{args.dataset}_aggregate.csv',index=False)
    intro=(f'{len(reference_users)} paired users. Δ = perturbed − original. nDCG/Recall @10; RBO_EXT p=0.9. '
        f'Two-sided paired t-test, Holm over {len(tests)} comparisons of this family and dataset; '
        'corrected p in parentheses, bold for p<0.05. The CIs in the CSVs are marginal. '
        'These tests compare perturbed with original, not variants with each other. Exploratory results.')
    if args.family=='knn':intro+=' Binary cosine KNN with k=100, embedding = normalized item-user columns. Swaps are invariant by construction.'
    else:intro+=' 50 epochs, seed 42, learning rate 0.001, final checkpoint with no selection on the test set. One parameter/group changed at a time.'
    if args.family=='sasrec' and args.completed_only and pending:
        intro+=' PARTIAL REPORT: pending variants: '+', '.join(pending)+'. Holm will be recomputed when the family is complete.'
    parts=[f'# {args.dataset} — {args.family}',intro]
    aggregate=pd.DataFrame(summaries)
    for pct in [5,10,20,30]:
        part=[f'## Intensity {pct}%', '| Model/variant | nDCG base | Recall base | ΔnDCG delete (p) | ΔRecall delete (p) | RBO delete | ΔnDCG swap (p) | ΔRecall swap (p) | RBO swap |',
              '| --- | --- | --- | --- | --- | --- | --- | --- | --- |']
        for label,_ in folders:
            a=aggregate[(aggregate.model==label)&np.isclose(aggregate.intensity,pct/100)].set_index('perturbation')
            t=tests[(tests.model==label)&np.isclose(tests.intensity,pct/100)].set_index(['perturbation','metric'])
            row=[label,f'{a.iloc[0].original_ndcg:.4f}',f'{a.iloc[0].original_recall:.4f}']
            for kind in ['delete','swap']:
                for metric in ['ndcg','recall']:
                    r=t.loc[(kind,metric)];v=f'{r.delta_mean:+.5f} ({r.p_holm:.3g})'
                    row.append('**'+v+'**' if r.p_holm<.05 else v)
                row.append(f'{a.loc[kind].rbo:.4f}')
            part.append('| '+' | '.join(row)+' |')
        parts+=part
        (out/f'{args.dataset}_{pct:02d}pct.md').write_text(intro+'\n\n'+'\n'.join(part)+'\n')
    (out/f'{args.dataset}_all_intensities.md').write_text('\n\n'.join(parts)+'\n')
    print('Reports saved:',out,flush=True)


if __name__=='__main__':main()
