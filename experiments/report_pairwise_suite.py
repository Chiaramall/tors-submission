"""Per-model pairwise robustness tables, with paired t-tests and Holm per dataset."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from paired_significance import paired,holm


def main():
    p=argparse.ArgumentParser();p.add_argument('--manifest',required=True);p.add_argument('--dataset',required=True)
    args=p.parse_args();mp=Path(args.manifest);m=json.loads(mp.read_text())
    jobs=[j for j in m['jobs'] if j['dataset']==args.dataset];tests=[];aggregate=[];users=None;baseline_audit=[]
    for job in jobs:
        directory=Path(job['output']);assert (directory/'SUCCESS').exists()
        for path in sorted(directory.glob('*_per_user.csv')):
            f=pd.read_csv(path)
            label=f.model.iloc[0] if job['kind'] in ['baseline','knn'] else 'SASRec/'+job['label']
            # Baseline must coincide with centroid-guided comparison.
            old=pd.read_csv(Path(job['comparison_dir'])/path.name)
            old=old.groupby('user_idx')[['original_ndcg','original_recall']].first().sort_index()
            current=f.groupby('user_idx')[['original_ndcg','original_recall']].first().sort_index()
            pd.testing.assert_index_equal(old.index,current.index)
            difference=current-old
            for user in difference.index[(difference.abs()>1e-10).any(axis=1)]:
                baseline_audit.append(dict(model=label,user_idx=int(user),
                    ndcg_difference=float(difference.loc[user,'original_ndcg']),
                    recall_difference=float(difference.loc[user,'original_recall'])))
            for (kind,intensity),g in f.groupby(['perturbation','intensity']):
                g=g.sort_values('user_idx')
                if users is None:users=g.user_idx.to_numpy()
                np.testing.assert_array_equal(users,g.user_idx)
                record=dict(model=label,perturbation=kind,intensity=intensity,n_users=len(g),rbo=g.topk_rbo.mean())
                for metric in ['ndcg','recall']:
                    a,b=g['original_'+metric].to_numpy(),g['perturbed_'+metric].to_numpy()
                    t,pvalue,delta,lo,hi=paired(a,b)
                    tests.append(dict(model=label,perturbation=kind,intensity=intensity,metric=metric,
                        n_users=len(g),original_mean=a.mean(),perturbed_mean=b.mean(),delta_mean=delta,
                        t_statistic=t,p_raw=pvalue,ci95_low=lo,ci95_high=hi))
                    record['original_'+metric]=a.mean();record['delta_'+metric]=delta
                aggregate.append(record)
    pd.DataFrame(baseline_audit,columns=['model','user_idx','ndcg_difference','recall_difference']).to_csv(mp.parent/f'{args.dataset}_baseline_audit.csv',index=False)
    tests=pd.DataFrame(tests);tests['p_holm']=holm(tests.p_raw);ag=pd.DataFrame(aggregate)
    tests.to_csv(mp.parent/f'{args.dataset}_paired_tests.csv',index=False)
    ag.to_csv(mp.parent/f'{args.dataset}_aggregate.csv',index=False)
    out=Path(m['report_dir']);out.mkdir(parents=True,exist_ok=True)
    intro=(f'{len(users)} users, {ag.model.nunique()} models/checkpoints available in the snapshot. '
        'Selection: mean Euclidean distance to ALL other distinct items in the training profile, '
        'excluding the item itself; the visible items with the highest mean are perturbed. '
        'The ascending ranking is kept separate from the original chronology. nDCG/Recall @10, RBO_EXT p=0.9. '
        f'Δ = perturbed − original. Two-sided paired t-test, Holm over the {len(tests)} comparisons '
        'of this dataset; corrected p in parentheses, bold for p<0.05. '
        'Tests are against each baseline, not between pairwise/centroid criteria or between models. '
        'CIs in the CSVs are marginal; exploratory analysis. KNN use normalized item-user vectors; '
        'neural models use learned embeddings. SASRec/ denotes a 50-epoch variant; '
        'SASRec without suffix is the baseline checkpoint. Dropout variants are excluded.')
    if baseline_audit:
        intro+=f' NOTE: {len(baseline_audit)} model/user pairs have baseline metrics that differ from the centroid-guided run (this execution uses CPU). The tests use the baseline of the present execution; numerical identity with the earlier run is not assumed. Details in the baseline_audit CSV.'
    allparts=[f'# {args.dataset} — pairwise selection',intro]
    for pct in [5,10,20,30]:
        parts=[f'## Intensity {pct}%',
            '| Model | nDCG base | Recall base | ΔnDCG delete (p) | ΔRecall delete (p) | RBO delete | ΔnDCG swap (p) | ΔRecall swap (p) | RBO swap |',
            '| --- | --- | --- | --- | --- | --- | --- | --- | --- |']
        for model in ag.model.unique():
            v=ag[(ag.model==model)&np.isclose(ag.intensity,pct/100)].set_index('perturbation')
            t=tests[(tests.model==model)&np.isclose(tests.intensity,pct/100)].set_index(['perturbation','metric'])
            row=[model,f'{v.iloc[0].original_ndcg:.4f}',f'{v.iloc[0].original_recall:.4f}']
            for kind in ['delete','swap']:
                for metric in ['ndcg','recall']:
                    r=t.loc[(kind,metric)];s=f'{r.delta_mean:+.5f} ({r.p_holm:.3g})'
                    row.append('**'+s+'**' if r.p_holm<.05 else s)
                row.append(f'{v.loc[kind].rbo:.4f}')
            parts.append('| '+' | '.join(row)+' |')
        (out/f'{args.dataset}_{pct:02d}pct.md').write_text(intro+'\n\n'+'\n'.join(parts)+'\n')
        allparts+=parts
    (out/f'{args.dataset}_all_intensities.md').write_text('\n\n'.join(allparts)+'\n')
    print('Report verified and written',args.dataset,flush=True)


if __name__=='__main__':main()
