"""Evaluate stable move-to-recent centroid-guided injection and write its report."""
import argparse
import subprocess
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from paired_significance import paired,holm


def main():
    p=argparse.ArgumentParser();p.add_argument('--output-dir',required=True);p.add_argument('--dataset',choices=['lastfm1k','movielens10m','yandex'],default='lastfm1k');args=p.parse_args()
    root=Path(args.output_dir);root.mkdir(parents=True,exist_ok=True)
    definition=('Injection = moving, without duplication, the occurrences farthest from the centroid to the final positions of the visible window. '
        'Centroid of the distinct items of the full training history; selection limited to the last 20 interactions. '
        'Relative order is preserved both among the selected occurrences and among the others. '
        'Intensity = fraction of selected occurrences, rounded as for deletion (at least 1). '
        'The fraction of positions holding a different item can be larger, smaller or zero if the items were already recent. '
        'Fixed checkpoints, original seen-item mask; no training. All eligible test users. '
        'ItemKNN/UserKNN are invariant to reordering, and the identity of their scores is checked.')
    (root/'protocol.md').write_text('# Injection towards recent interactions\n\n'+definition+'\n')
    for kind in ['baseline','knn']:
        out=root/kind
        if not (out/'SUCCESS').exists():
            command=[sys.executable,'experiments/'+('centroid_robustness.py' if kind=='baseline' else 'knn_robustness.py'),
                '--config',f'config/embedding_distances/{args.dataset}.yml','--output-dir',str(out),
                '--all-users','--selection-score','centroid','--perturbations','injection']
            if kind=='baseline':command+=['--device','cuda','--inference-batch-size','64']
            else:command+=['--reference-dir',f'results/robustness/ablation_knn/knn/{args.dataset}','--k','100']
            with (root/f'{kind}.log').open('w') as log:
                subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True)
    rows=[];tests=[];users=None
    for kind in ['baseline','knn']:
        for path in sorted((root/kind).glob('*_per_user.csv')):
            f=pd.read_csv(path,usecols=['model','user_idx','perturbation','intensity','original_ndcg','perturbed_ndcg','delta_ndcg','original_recall','perturbed_recall','delta_recall','topk_rbo','actual_fraction']);assert set(f.perturbation)=={'injection'}
            for intensity,g in f.groupby('intensity'):
                g=g.sort_values('user_idx');assert g.user_idx.is_unique
                if users is None:users=g.user_idx.to_numpy()
                np.testing.assert_array_equal(users,g.user_idx)
                name=g.model.iloc[0]
                row=dict(model=name,intensity=intensity,rbo=g.topk_rbo.mean(),actual_fraction=g.actual_fraction.mean())
                for metric in ['ndcg','recall']:
                    a=g['original_'+metric].to_numpy();b=g['perturbed_'+metric].to_numpy()
                    t,pv,delta,lo,hi=paired(a,b)
                    row['base_'+metric]=a.mean()
                    tests.append(dict(model=name,intensity=intensity,metric=metric,delta=delta,p_raw=pv,t=t,ci_low=lo,ci_high=hi))
                if kind=='knn':assert (g.delta_ndcg==0).all() and (g.delta_recall==0).all() and np.allclose(g.topk_rbo,1)
                rows.append(row)
    a=pd.DataFrame(rows);t=pd.DataFrame(tests);assert len(a)==44 and len(t)==88
    t['p_holm']=holm(t.p_raw);t.to_csv(root/'paired_tests.csv',index=False);a.to_csv(root/'aggregate.csv',index=False)
    parts=[f'# {args.dataset} — injection of the farthest items into recent positions',definition,
        f'{len(users)} users, 11 models. nDCG/Recall @10, RBO_EXT p=0.9. Δ = perturbed − original. '
        'Two-sided paired t-test with Holm over the 88 comparisons of the dataset; corrected p in parentheses, bold for p<0.05. RBO is descriptive.']
    for intensity in [.05,.1,.2,.3]:
        lines=[f'## Intensity {int(intensity*100)}%', '', '| Model | nDCG base | Recall base | ΔnDCG (p) | ΔRecall (p) | RBO | % changed positions |', '| --- | --- | --- | --- | --- | --- | --- |']
        for _,v in a[np.isclose(a.intensity,intensity)].iterrows():
            cells=[v.model,f'{v.base_ndcg:.5f}',f'{v.base_recall:.5f}']
            for metric in ['ndcg','recall']:
                z=t[(t.model==v.model)&np.isclose(t.intensity,intensity)&(t.metric==metric)].iloc[0]
                value=f'{z.delta:+.5f} ({z.p_holm:.3g})';cells.append('**'+value+'**' if z.p_holm<.05 else value)
            cells += [f'{v.rbo:.4f}',f'{100*v.actual_fraction:.2f}'];lines.append('| '+' | '.join(cells)+' |')
        parts.append('\n'.join(lines))
    (root/f'{args.dataset}_injection_all_intensities.md').write_text('\n\n'.join(parts)+'\n')
    (root/'SUCCESS').write_text('All 11 models and report complete\n')

if __name__=='__main__':main()
