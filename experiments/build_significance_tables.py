"""Combine RBO aggregates and paired t-tests into per-dataset/intensity Markdown tables."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir',required=True)
    parser.add_argument('--correction',choices=['holm','none'],default='holm')
    args=parser.parse_args()
    root=Path(args.run_dir)
    out=root/'tables'/('with_significance' if args.correction=='holm' else 'significance_without_holm')
    out.mkdir(parents=True,exist_ok=True)
    p_column='p_holm' if args.correction=='holm' else 'p_raw'
    labels={'lastfm1k':'LastFM','movielens10m':'MovieLens10M','yandex':'Yandex'}
    intro=('Δ = perturbed − original; nDCG and Recall are @10. **Bold** = significant difference '
        'under a two-sided paired t-test with Holm p < 0.05. The p-value in parentheses is Holm-corrected '
        'over the 144 comparisons of each dataset (not the 432 overall). RBO_EXT top-10, p=0.9, '
        'is descriptive and is not tested. Each comparison is paired on the same user '
        'and contrasts perturbed with original, not different models. The 95% CIs in the test CSVs '
        'are marginal and uncorrected. Not significant does not mean equivalent. '
        'The results are exploratory and conditional on the fixed checkpoints and the user sample.')
    if args.correction=='none':
        intro=intro.replace(
            'under a two-sided paired t-test with Holm p < 0.05. The p-value in parentheses is Holm-corrected '
            'over the 144 comparisons of each dataset (not the 432 overall).',
            'under a two-sided paired t-test with raw p < 0.05, without Holm or any other correction '
            'for multiple comparisons. The p-value in parentheses is the raw one. The threshold applies per test '
            'and does not control the overall false positive rate. The comparisons share users and baselines '
            'and are not independent of each other.')
    reports={dataset:[f'# {label}: results with significance tests',intro] for dataset,label in labels.items()}
    by_intensity={pct:[f'# Intensity {pct}%: results by model',intro] for pct in [5,10,20,30]}
    all_tests=[]
    for dataset,label in labels.items():
        aggregate=pd.read_csv(root/dataset/'aggregate.csv')
        tests=pd.read_csv(root/dataset/'paired_ttest'/'paired_ttest_all.csv')
        assert len(tests)==144 and np.isfinite(tests.p_holm).all()
        assert (tests.p_holm >= tests.p_raw-1e-12).all()
        tests['p_used']=tests[p_column]
        tests['significant_used_005']=tests.p_used<.05
        tests['correction_used']=args.correction
        tests['conclusion_used']=np.where(tests.significant_used_005,
            np.where(tests.delta_mean<0,'significant decrease','significant increase'),
            'not significant')
        all_tests.append(tests.assign(dataset=dataset))
        for pct in [5,10,20,30]:
            a=aggregate[np.isclose(aggregate.intensity,pct/100)].set_index(['model','perturbation'])
            t=tests[np.isclose(tests.intensity,pct/100)].set_index(['model','perturbation','metric'])
            rows=[];export=[]
            for model in aggregate.model.unique():
                d=a.loc[(model,'delete')];s=a.loc[(model,'swap')]
                row=[model,f'{d.original_ndcg:.4f}',f'{d.original_recall:.4f}']
                csvrow=dict(model=model,original_ndcg=d.original_ndcg,original_recall=d.original_recall)
                for kind,base in [('delete',d),('swap',s)]:
                    for metric in ['ndcg','recall']:
                        r=t.loc[(model,kind,metric)]
                        assert np.isclose(r.delta_mean,base['delta_'+metric],atol=1e-12)
                        text=f'{r.delta_mean:+.5f} ({r.p_used:.3g})'
                        if r.significant_used_005: text='**'+text+'**'
                        row.append(text)
                        csvrow.update({f'delta_{metric}_{kind}':r.delta_mean,f'{p_column}_{metric}_{kind}':r.p_used,
                            f'significant_{metric}_{kind}':r.significant_used_005})
                    row.append(f'{base.topk_rbo:.4f}')
                    csvrow[f'rbo_{kind}']=base.topk_rbo
                row += [f'{100*d.actual_fraction:.2f}',f'{100*s.actual_fraction:.2f}']
                csvrow.update(actual_pct_delete=100*d.actual_fraction,actual_pct_swap=100*s.actual_fraction)
                rows.append(row);export.append(csvrow)
            header=['Model','nDCG base','Recall base','ΔnDCG delete (p)','ΔRecall delete (p)','RBO delete',
                'ΔnDCG swap (p)','ΔRecall swap (p)','RBO swap','% eff. delete','% eff. swap']
            table='\n'.join(['| '+' | '.join(header)+' |','| '+' | '.join(['---']*len(header))+' |']+
                ['| '+' | '.join(row)+' |' for row in rows])
            section=[f'## {label} — nominal intensity {pct}% — {int(d.n_users)} users',table,
                'Actual percentages: mean over users. Swap at 5% and 10% coincide because of rounding.']
            (out/f'{dataset}_{pct:02d}pct.md').write_text('\n\n'.join([intro]+section)+'\n')
            pd.DataFrame(export).to_csv(out/f'{dataset}_{pct:02d}pct.csv',index=False)
            reports[dataset]+=section;by_intensity[pct]+=section
    for dataset,parts in reports.items():
        (out/f'{dataset}_all_intensities.md').write_text('\n\n'.join(parts)+'\n')
    for pct,parts in by_intensity.items():
        (out/f'tables_{pct:02d}pct.md').write_text('\n\n'.join(parts)+'\n')
    pd.concat(all_tests,ignore_index=True).to_csv(out/'all_tests_432.csv',index=False)
    index=['# Tables with paired t-tests',intro,'## By dataset']
    index += [f'- [{label}: all intensities]({dataset}_all_intensities.md)' for dataset,label in labels.items()]
    index += ['\n## By intensity']+[f'- [{pct}%: all datasets](tables_{pct:02d}pct.md)' for pct in by_intensity]
    (out/'README.md').write_text('\n\n'.join(index)+'\n')
    print('432 tests verified; 12 tables with 9 models each, 3 dataset reports and 4 intensity reports.')


if __name__=='__main__': main()
