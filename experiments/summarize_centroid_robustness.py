"""Build consistent descriptive CSV/Markdown tables from the RBO experiment."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd


def markdown(frame):
    def cell(x):
        if isinstance(x, (float, np.floating)):
            return f'{x:.4f}'
        return str(x)
    return '\n'.join(['| '+' | '.join(map(str, frame.columns))+' |',
                      '| '+' | '.join(['---']*len(frame.columns))+' |']+
                     ['| '+' | '.join(cell(v) for v in row)+' |' for row in frame.itertuples(index=False,name=None)])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',required=True)
    parser.add_argument('--output-dir',required=True)
    args=parser.parse_args()
    f=pd.read_csv(args.input)
    out=Path(args.output_dir);out.mkdir(parents=True,exist_ok=True)
    keys=['dataset','model','selection','perturbation','intensity']
    if f.duplicated(keys).any() or set(f.selection)!={'farthest'}:
        raise ValueError('Expected unique conditions and farthest selection only')
    for _,g in f.groupby(['dataset','model']):
        if len(g)!=8 or g.n_users.nunique()!=1:
            raise ValueError('Expected eight conditions with the same users per model')
        for c in ['original_ndcg','original_recall']:
            if not np.allclose(g[c],g[c].iloc[0]): raise ValueError('Baseline changed across conditions')
    f['intensity_pct']=f.intensity*100
    f['actual_pct']=f.actual_fraction*100
    sections=['# Centroid-guided robustness results',
        'Descriptive statistics: 9 models per dataset; 987 test users on LastFM, 1000 on MovieLens and Yandex. '
        'Fixed checkpoints, selection of the items farthest from the full centroid, perturbations on the visible window. '
        'nDCG and Recall are @10; RBO is extrapolated on the top-10 with p=0.9. '
        'Δ = perturbed − original: negative values indicate degradation. '
        'High RBO indicates stability, not necessarily good quality. '
        'Averages across models give each model equal weight and are not an absolute comparison between datasets. '
        'No significance tests were run.']
    def save(name,frame,title):
        frame.to_csv(out/(name+'.csv'),index=False)
        sections.extend(['## '+title,markdown(frame)])
    baseline=f.groupby(['dataset','model'],sort=False).first().reset_index()[
        ['dataset','model','n_users','original_ndcg','original_recall']]
    save('01_baseline',baseline,'1. Original quality: one row per model and dataset')
    summary=f.groupby(['dataset','perturbation','intensity_pct'],as_index=False).agg(
        n_models=('model','nunique'),actual_pct=('actual_pct','mean'),
        delta_ndcg=('delta_ndcg','mean'),delta_recall=('delta_recall','mean'),rbo=('topk_rbo','mean'))
    save('02_intensity_summary',summary,'2. Effect of intensity: unweighted mean over the nine models')
    for dataset in f.dataset.unique():
        for kind in ['delete','swap']:
            group=f[(f.dataset==dataset)&(f.perturbation==kind)]
            for metric in ['topk_rbo','delta_ndcg','delta_recall','actual_pct']:
                wide=group.pivot(index='model',columns='intensity_pct',values=metric)
                wide.columns=[f'{int(c)}%' for c in wide.columns]
                save(f'03_{dataset}_{kind}_{metric}',wide.reset_index(),f'{dataset}: {kind}, {metric}')
    focus=f[np.isclose(f.intensity,.3)][['dataset','model','perturbation','n_users','actual_pct',
        'original_ndcg','perturbed_ndcg','delta_ndcg','original_recall','perturbed_recall','delta_recall','topk_rbo']]
    save('04_detail_30pct',focus,'4. Detail at nominal 30%')
    combined=focus.pivot(index=['dataset','model'],columns='perturbation',values=['delta_ndcg','delta_recall','topk_rbo'])
    combined.columns=[f'{metric}_{kind}' for metric,kind in combined.columns]
    save('05_delete_vs_swap_30pct',combined.reset_index(),'5. Delete and swap side by side at 30%')
    swaps=f[f.perturbation=='swap']
    columns=['delta_ndcg','delta_recall','topk_rbo','actual_fraction','changed_count']
    low=swaps[np.isclose(swaps.intensity,.05)].sort_values(['dataset','model'])
    high=swaps[np.isclose(swaps.intensity,.1)].sort_values(['dataset','model'])
    same=np.allclose(low[columns],high[columns],rtol=0,atol=1e-12)
    sections.extend(['## Interpretation and limitations',
        f'- Swap at 5% and 10%: identical results and actual intensities across the 27 dataset/model pairs: {same}. '
        'Both nominal labels are shown for completeness but are not evidence of two different doses.',
        '- Percentages are fractions of positions; one swap changes two. Rounding and invalid pairs '
        'explain the differences between nominal and actual intensity.',
        '- Deletion shortens the sequence without refilling it with older interactions. The effects include '
        'content removal and changes in length/position, not only the semantic importance of the items.',
        '- There are no nearest or random conditions: these results do not show that selecting the farthest '
        'items is more harmful than selecting other items.',
        '- RBO alone should not be used for ranking models: it should be read with the original quality and ΔnDCG/ΔRecall. '
        'Small improvements or degradations should not be reported as significant without a paired per-user analysis.',
        '- For a short report, tables 1, 2 and 5 suffice; the per-intensity matrices '
        'can go in an appendix. To compare swaps across different windows, also use actual_pct.'])
    (out/'report.md').write_text('\n\n'.join(sections)+'\n',encoding='utf-8')
    print(out/'report.md')


if __name__=='__main__': main()
