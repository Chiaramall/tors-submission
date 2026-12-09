"""Paired two-sided t-tests of perturbed vs original nDCG/Recall, with global Holm correction."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats


def holm(pvalues):
    p=np.asarray(pvalues,dtype=float)
    if not np.isfinite(p).all() or np.any((p<0)|(p>1)):
        raise ValueError('Invalid p-values')
    order=np.argsort(p)
    adjusted=np.minimum(1,np.maximum.accumulate(p[order]*(len(p)-np.arange(len(p)))))
    result=np.empty_like(p);result[order]=adjusted
    return result


def paired(original,perturbed):
    a,b=np.asarray(original,dtype=float),np.asarray(perturbed,dtype=float)
    if a.shape!=b.shape or a.ndim!=1 or len(a)<2 or not np.isfinite([a,b]).all():
        raise ValueError('Expected finite paired observations')
    delta=b-a
    if np.all(delta==0):
        return 0.,1.,0.,0.,0.
    result=stats.ttest_rel(b,a,alternative='two-sided',nan_policy='raise')
    ci=result.confidence_interval(confidence_level=.95)
    return float(result.statistic),float(result.pvalue),float(delta.mean()),float(ci.low),float(ci.high)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir',required=True)
    parser.add_argument('--output-dir',required=True)
    parser.add_argument('--dataset-name')
    args=parser.parse_args()
    root=Path(args.input_dir);out=Path(args.output_dir);out.mkdir(parents=True,exist_ok=True)
    users=pd.read_csv(root/'users.csv').user_idx.sort_values().to_numpy()
    label=args.dataset_name or root.name
    rows=[]
    for path in sorted(root.glob('*_per_user.csv')):
        f=pd.read_csv(path)
        for _,baseline in f.groupby('user_idx'):
            for metric in ['ndcg','recall']:
                if baseline['original_'+metric].nunique()!=1: raise ValueError('Inconsistent baseline')
        for (model,selection,kind,intensity),g in f.groupby(['model','selection','perturbation','intensity']):
            g=g.sort_values('user_idx')
            if not np.array_equal(g.user_idx.to_numpy(),users): raise ValueError('Mismatched or duplicate users')
            for metric in ['ndcg','recall']:
                a,b=g['original_'+metric].to_numpy(),g['perturbed_'+metric].to_numpy()
                t,p,delta,low,high=paired(a,b)
                rows.append(dict(model=model,selection=selection,perturbation=kind,intensity=intensity,
                    metric=metric,n_users=len(g),df=len(g)-1,original_mean=a.mean(),perturbed_mean=b.mean(),
                    delta_mean=delta,ci95_low=low,ci95_high=high,t_statistic=t,p_raw=p,
                    n_improved=int((b>a).sum()),n_worsened=int((b<a).sum()),n_unchanged=int((b==a).sum())))
    result=pd.DataFrame(rows)
    if len(result)!=144: raise ValueError(f'Expected 144 tests, got {len(result)}')
    result['p_holm']=holm(result.p_raw)
    result['significant_holm_005']=result.p_holm<.05
    result['conclusion']=np.where(result.significant_holm_005,
        np.where(result.delta_mean<0,'significant decrease','significant increase'),
        'not significant')
    result.to_csv(out/'paired_ttest_all.csv',index=False)
    intro=(f'{label}: {len(users)} paired users, fixed checkpoints. Two-sided paired t-test with scipy.stats.ttest_rel '
        '(perturbed, original): H0 = zero mean difference. Δ = perturbed − original. '
        'Holm correction over a single family of 144 tests: 9 models × 2 perturbations × 4 intensities × 2 metrics. '
        'Significance: p_Holm < 0.05. The 95% CIs are marginal, NOT corrected for multiple comparisons. '
        'Swap at 5% and 10% duplicate the same perturbation; both are kept in the family, which makes the correction conservative. '
        'This analysis compares each condition with its own baseline, not different models with each other. '
        'The t-tests assume independence between users and rely on the approximate distribution of the mean, '
        'without claiming that individual scores are normal. The conclusions are conditional on the checkpoints and the dataset '
        'and, since the results had already been observed, should be considered exploratory. Not significant does not mean equivalent. '
        'RBO is not tested against 1: it measures the stability of the lists, not relevance with respect to the test set.')
    report=[f'# Paired t-test — {label}',intro]
    for intensity in [.05,.1,.2,.3]:
        group=result[np.isclose(result.intensity,intensity)]
        group.to_csv(out/f'paired_ttest_{round(intensity*100):02d}pct.csv',index=False)
        text=[f'# {label} — {round(intensity*100)}%',intro]
        for metric in ['ndcg','recall']:
            text += [f'## {metric}@10', '| Model | Δ delete | p Holm delete | Outcome delete | Δ swap | p Holm swap | Outcome swap |',
                     '| --- | --- | --- | --- | --- | --- | --- |']
            sub=group[group.metric==metric]
            for model in sorted(sub.model.unique()):
                d=sub[(sub.model==model)&(sub.perturbation=='delete')].iloc[0]
                s=sub[(sub.model==model)&(sub.perturbation=='swap')].iloc[0]
                text.append(f'| {model} | {d.delta_mean:+.5f} | {d.p_holm:.3g} | {d.conclusion} | {s.delta_mean:+.5f} | {s.p_holm:.3g} | {s.conclusion} |')
        (out/f'test_{round(intensity*100):02d}pct.md').write_text('\n\n'.join(text[:2])+'\n\n'+'\n'.join(text[2:])+'\n')
        report += [f'\n## Intensity {round(intensity*100)}%\n'] + text[2:]
    report+=['\nAPI reference: https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ttest_rel.html']
    (out/'report.md').write_text('\n'.join(report)+'\n')
    print(result.groupby(['metric','perturbation','conclusion']).size().to_string())
    print('\n30%:')
    print(result[np.isclose(result.intensity,.3)][['model','perturbation','metric','delta_mean','p_holm','conclusion']].to_string(index=False))


if __name__=='__main__': main()
