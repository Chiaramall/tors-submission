"""Model-specific original hit@10 cohorts; three stable injection destinations."""
import argparse,json,subprocess,sys,time
from pathlib import Path
import numpy as np
import pandas as pd

DESTINATIONS=['injection_recent','injection_middle','injection_old']
PROTOCOL='''Per-model filter: at least one relevant test item in the ORIGINAL top-10, before perturbing. The group is fixed for all intensities and destinations; groups can differ between models. The analysis is conditional on original success: it is neither general robustness nor a paired comparison between models. Fixed checkpoints, no tuning on the test set. Centroid = mean embedding of the distinct items of the full training history; Euclidean distance. The farthest occurrences among the last 20 visible interactions are selected. Intensities 5/10/20/30%: selected count rounded to the nearest integer, at least 1, at most L-1. The selected block is removed and reinserted preserving its relative order: recent = end of the sequence; old = beginning; middle = after floor((L-k)/2) remaining interactions. No duplication; length and multiset are unchanged. The selected fraction and the fraction of positions holding a different item are distinct quantities. Recommendations keep the original seen-item mask. Only the 9 baselines; KNN excluded. Single metric: RBO@10 (RBO_EXT, p=0.9) between original and perturbed top-10. 1 = identical ranking; lower values indicate a larger change. No nDCG/Recall tests and no Holm correction. Groups without users are reported explicitly.'''


def report(root,dataset,filter_k=10):
    protocol=PROTOCOL.replace("ORIGINAL top-10",f"ORIGINAL top-{filter_k}")
    cohorts=[];rows=[]
    for kind in ['baseline']:
        folder=root/kind;assert (folder/'SUCCESS').exists()
        meta=json.loads((folder/'metadata.json').read_text());assert meta.get('filter_top_k',10)==filter_k and meta['top_k']==10
        for cp in sorted(folder.glob('*_cohort.csv')):
            name=cp.name.removesuffix('_cohort.csv');c=pd.read_csv(cp,usecols=['user_idx','hits','selected']).sort_values('user_idx')
            assert c.user_idx.is_unique
            np.testing.assert_array_equal(c.selected.to_numpy(),(c.hits>0).to_numpy())
            ids=c[c.selected].user_idx.to_numpy()
            cohorts.append(dict(model=name,eligible=len(c),selected=len(ids),fraction=len(ids)/len(c)))
            if not len(ids):continue
            f=pd.read_csv(folder/f'{name}_per_user.csv',usecols=['user_idx','perturbation','intensity','topk_rbo'])
            groups=list(f.groupby(['perturbation','intensity']));assert len(groups)==12
            for (destination,intensity),g in groups:
                g=g.sort_values('user_idx');np.testing.assert_array_equal(ids,g.user_idx)
                assert destination in DESTINATIONS and intensity in [.05,.1,.2,.3]
                assert np.isfinite(g.topk_rbo).all() and g.topk_rbo.between(0,1).all()
                if kind=='knn':assert np.allclose(g.topk_rbo,1)
                rows.append(dict(model=name,destination=destination,intensity=intensity,n_users=len(ids),rbo10=g.topk_rbo.mean()))
    assert len(cohorts)==9
    a=pd.DataFrame(rows);a.to_csv(root/'aggregate.csv',index=False)
    pd.DataFrame(cohorts).to_csv(root/'cohorts.csv',index=False)
    parts=[f'# {dataset} — injection on users with original hit@{filter_k} — RBO@10',protocol,
        f'| Model | Eligible users | Users with hit@{filter_k} | Fraction |\n| --- | --- | --- | --- |\n'+'\n'.join(f"| {c['model']} | {c['eligible']} | {c['selected']} | {100*c['fraction']:.2f}% |" for c in cohorts)]
    for destination in DESTINATIONS:
        lines=[f'## {destination}', '', '| Model | Users | RBO@10 5% | RBO@10 10% | RBO@10 20% | RBO@10 30% |','| --- | --- | --- | --- | --- | --- |']
        for c in cohorts:
            cells=[c['model'],str(c['selected'])]
            for intensity in [.05,.1,.2,.3]:
                if not c['selected']:cells.append('NA');continue
                v=a[(a.model==c['model'])&(a.destination==destination)&np.isclose(a.intensity,intensity)].iloc[0]
                cells.append(f'{v.rbo10:.4f}')
            lines.append('| '+' | '.join(cells)+' |')
        parts.append('\n'.join(lines))
    (root/f'{dataset}_hit_injection_all_intensities.md').write_text('\n\n'.join(parts)+'\n')
    (root/'protocol.md').write_text(protocol+'\n')
    old=root/'paired_tests.csv'
    if old.exists():
        archive=root/'previous_metrics_archive';archive.mkdir(exist_ok=True);old.replace(archive/old.name)


def main():
    p=argparse.ArgumentParser();p.add_argument('--dataset',required=True,choices=['lastfm1k','movielens10m','yandex']);p.add_argument('--output-dir',required=True);p.add_argument('--external-baseline-pid',type=int);p.add_argument('--filter-top-k',type=int,default=10);p.add_argument('--config');a=p.parse_args()
    protocol=PROTOCOL.replace('ORIGINAL top-10',f'ORIGINAL top-{a.filter_top_k}')
    root=Path(a.output_dir);root.mkdir(parents=True,exist_ok=True);(root/'protocol.md').write_text(protocol+'\n')
    for kind in ['baseline']:
        out=root/kind
        if kind=='baseline' and a.external_baseline_pid:
            proc=Path('/proc')/str(a.external_baseline_pid)
            while proc.exists() and not (out/'SUCCESS').exists():
                try:
                    if proc.joinpath('stat').read_text().split(') ',1)[1].startswith('Z'):break
                except FileNotFoundError:break
                time.sleep(10)
            if not (out/'SUCCESS').exists():raise RuntimeError('Existing baseline did not complete; inspect log')
        if (out/'SUCCESS').exists():continue
        command=[sys.executable,'experiments/'+('centroid_robustness.py' if kind=='baseline' else 'knn_robustness.py'),'--config',a.config or f'config/embedding_distances/{a.dataset}.yml','--output-dir',str(out),'--all-users','--rbo-only','--filter-top-k',str(a.filter_top_k),'--hit-only','--selection-score','centroid','--perturbations',*DESTINATIONS]
        if kind=='baseline':command+=['--device','cuda','--inference-batch-size','64']
        else:command+=['--reference-dir',f'results/robustness/ablation_knn/knn/{a.dataset}','--k','100']
        print('START',a.dataset,kind,flush=True)
        with (root/f'{kind}.log').open('w') as log:subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True)
    report(root,a.dataset,a.filter_top_k);(root/'SUCCESS').write_text('All 9 baseline cohorts verified; results and report completed\n')

if __name__=='__main__':main()
