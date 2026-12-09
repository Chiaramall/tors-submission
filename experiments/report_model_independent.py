"""Validate shared interventions, run paired tests, export control-study reports."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from paired_significance import paired,holm


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir',required=True);p.add_argument('--guided-dir',required=True)
    p.add_argument('--report-dir',default='results/tables/model_independent')
    args=p.parse_args();root=Path(args.run_dir);guided=Path(args.guided_dir)
    out=Path(args.report_dir);out.mkdir(parents=True,exist_ok=True)
    intro=('Model-independent deletion: the same chronological sequences (last 20 training interactions) and the same '
        'removed positions for every model. Early/recent are the beginning/end of the common window, not '
        'of the full history. Random: 5 repetitions with uniform positions without replacement, shared '
        'across models and nested across intensities; values are first averaged per user. Original seen-item mask '
        'and no refill with older interactions after deletion. Fixed checkpoints. '
        'Δ = perturbed − original. nDCG and Recall @10; RBO_EXT top-10, p=0.9. '
        '**Bold**: significant two-sided paired t-test with Holm p < 0.05. '
        'The p-values in parentheses are corrected over the 216 comparisons of each dataset '
        '(9 models × 3 conditions × 4 intensities × 2 metrics). This family is separate '
        'from the representation-guided one: it does not control the joint error rate of all analyses. '
        'RBO is descriptive. Exploratory results, dependent on the checkpoints and the sample; '
        'independence between users is assumed. Not significant does not imply equivalence.')
    by_pct={v:[f'# Model-independent deletion — {v}%',intro] for v in [5,10,20,30]}
    total=[];comparisons=[]
    for dataset,label in [('lastfm1k','LastFM'),('movielens10m','MovieLens10M'),('yandex','Yandex')]:
        folder=root/dataset
        assert (folder/'SUCCESS').exists(),f'{dataset} incomplete'
        users=pd.read_csv(folder/'users.csv')
        pd.testing.assert_frame_equal(users,pd.read_csv(guided/dataset/'users.csv'))
        reference=None;testrows=[]
        baseline_ref=pd.read_csv(guided/dataset/'aggregate.csv')
        for path in sorted(folder.glob('*_per_user.csv')):
            f=pd.read_csv(path);model=f.model.iloc[0]
            raw=pd.read_csv(folder/f'{model}_per_repeat.csv')
            audit=raw[['user_idx','condition','intensity','repeat','affected_positions']].sort_values(
                ['user_idx','condition','intensity','repeat']).reset_index(drop=True)
            if reference is None:reference=audit
            else:pd.testing.assert_frame_equal(reference,audit)
            expected=pd.read_csv(guided/dataset/f'{model}_per_user.csv').groupby('user_idx')[['original_ndcg','original_recall']].first().sort_index()
            actual=f.groupby('user_idx')[['original_ndcg','original_recall']].first().sort_index()
            np.testing.assert_allclose(actual,expected,atol=1e-12)
            assert (f[f.condition=='random'].n_repeats==5).all()
            for (condition,intensity),g in f.groupby(['condition','intensity']):
                g=g.sort_values('user_idx')
                assert np.array_equal(g.user_idx,users.user_idx.sort_values())
                for metric in ['ndcg','recall']:
                    a,b=g['original_'+metric].values,g['perturbed_'+metric].values
                    stat,pvalue,delta,lo,hi=paired(a,b)
                    testrows.append(dict(dataset=dataset,model=model,condition=condition,intensity=intensity,
                        metric=metric,n_users=len(g),original_mean=a.mean(),perturbed_mean=b.mean(),
                        delta_mean=delta,ci95_low=lo,ci95_high=hi,t_statistic=stat,p_raw=pvalue))
        tests=pd.DataFrame(testrows);assert len(tests)==216
        tests['p_holm']=holm(tests.p_raw);tests['significant']=tests.p_holm<.05
        tests.to_csv(folder/'paired_tests.csv',index=False);total.append(tests)
        a=pd.read_csv(folder/'aggregate.csv');assert len(a)==108
        parts=[f'# {label} — model-independent deletion',intro]
        for pct in [5,10,20,30]:
            ag=a[np.isclose(a.intensity,pct/100)].set_index(['model','condition'])
            tt=tests[np.isclose(tests.intensity,pct/100)].set_index(['model','condition','metric'])
            head=['Model','nDCG base','Recall base']
            for c in ['random','early','recent']:head += [f'ΔnDCG {c} (p)',f'ΔRecall {c} (p)',f'RBO {c}']
            lines=['| '+' | '.join(head)+' |','| '+' | '.join(['---']*len(head))+' |']
            for model in a.model.unique():
                baseline=ag.loc[(model,'random')]
                row=[model,f'{baseline.original_ndcg:.4f}',f'{baseline.original_recall:.4f}']
                for condition in ['random','early','recent']:
                    for metric in ['ndcg','recall']:
                        r=tt.loc[(model,condition,metric)]
                        text=f'{r.delta_mean:+.5f} ({r.p_holm:.3g})'
                        row.append('**'+text+'**' if r.significant else text)
                    row.append(f'{ag.loc[(model,condition)].topk_rbo:.4f}')
                lines.append('| '+' | '.join(row)+' |')
            sec=[f'## {label} — nominal {pct}% — {len(users)} users','\n'.join(lines),
                 f'Mean actual fraction of removed positions: {100*ag.actual_fraction.mean():.2f}%.']
            parts+=sec;by_pct[pct]+=sec
        (out/f'{dataset}_all_intensities.md').write_text('\n\n'.join(parts)+'\n')
        # Side-by-side observations; no significance claim between strategies.
        g=baseline_ref[(baseline_ref.perturbation=='delete')&np.isclose(baseline_ref.intensity,.3)].set_index('model')
        random=a[(a.condition=='random')&np.isclose(a.intensity,.3)].set_index('model')
        for model in random.index:
            comparisons.append(dict(dataset=dataset,model=model,
                delta_ndcg_random=random.loc[model].delta_ndcg,delta_ndcg_farthest=g.loc[model].delta_ndcg,
                delta_recall_random=random.loc[model].delta_recall,delta_recall_farthest=g.loc[model].delta_recall,
                rbo_random=random.loc[model].topk_rbo,rbo_farthest=g.loc[model].topk_rbo))
        print(dataset,'verified: identical interventions across all models; baseline matches guided run',flush=True)
    for pct,parts in by_pct.items():(out/f'tables_{pct:02d}pct.md').write_text('\n\n'.join(parts)+'\n')
    pd.concat(total,ignore_index=True).to_csv(root/'paired_tests_all.csv',index=False)
    comp=pd.DataFrame(comparisons);comp.to_csv(root/'random_vs_farthest_30pct.csv',index=False)
    lines=['# Random vs representation-guided deletion — 30%',
        'Same users, checkpoints and original input: descriptive comparison between strategies. '
        'This table does not test the difference between random and farthest. Random is averaged over five repetitions.']
    for dataset,g in comp.groupby('dataset',sort=False):
        lines += ['## '+dataset,'| Model | ΔnDCG random | ΔnDCG farthest | ΔRecall random | ΔRecall farthest | RBO random | RBO farthest |',
                  '| --- | --- | --- | --- | --- | --- | --- |']
        for row in g.drop(columns='dataset').itertuples(index=False,name=None):
            lines += ['| '+row[0]+' | '+' | '.join(f'{v:.5f}' for v in row[1:])+' |']
    (out/'random_vs_farthest_30pct.md').write_text('\n\n'.join(lines)+'\n')
    (out/'README.md').write_text('# Complementary analysis\n\n'+intro+'\n\n'
        'The three *_all_intensities.md files report the individual datasets. The four tables_*pct.md files collect '
        'the three datasets by intensity. random_vs_farthest_30pct.md places the two analyses side by side at 30%. '
        'The CIs in the CSVs are marginal (not simultaneous).\n')
    print('Completed reports:',out)


if __name__=='__main__':main()
