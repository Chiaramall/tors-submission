"""Compute FRBO on saved top-k pairs, without loading models or using the GPU."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from frbo import finite_rank_biased_overlap


def report(source, output):
    source, output = Path(source), Path(output)
    if not (source/'SUCCESS').exists():
        raise ValueError('Source evaluation is incomplete')
    meta = json.loads((source/'metadata.json').read_text())
    k, p = int(meta['top_k']), float(meta['rbo_p'])
    output.mkdir(parents=True, exist_ok=True)
    (output/'SUCCESS').unlink(missing_ok=True)
    rows = []
    for model in meta['models']:
        cohort = pd.read_csv(source/f'{model}_cohort.csv')
        users = set(cohort.loc[cohort.selected, 'user_idx'])
        if not users:
            rows.append(dict(model=model, perturbation='no_eligible_users', intensity=np.nan, n_users=0, frbo=np.nan, rbo=np.nan))
            continue
        sums, counts, seen = {}, {}, {}
        dest = output/f'{model}_per_user_frbo.csv'
        tmp = dest.with_suffix('.tmp')
        first = True
        cols = ['user_idx', 'selection', 'perturbation', 'intensity', 'original_top_items', 'perturbed_top_items', 'topk_rbo']
        for chunk in pd.read_csv(source/f'{model}_per_user.csv', usecols=cols, chunksize=10000):
            scores = []
            for row in chunk.itertuples(index=False):
                a, b = json.loads(row.original_top_items), json.loads(row.perturbed_top_items)
                if len(a) != k or len(b) != k:
                    raise ValueError('Stored ranking depth disagrees with metadata')
                if row.user_idx not in users:
                    raise ValueError('Unexpected user outside the fixed cohort')
                scores.append(finite_rank_biased_overlap(a, b, p))
            chunk['topk_frbo'] = scores
            if not np.isfinite(chunk[['topk_frbo', 'topk_rbo']].to_numpy()).all():
                raise ValueError('Nonfinite similarity')
            for key, group in chunk.groupby(['selection', 'perturbation', 'intensity']):
                ids = set(group.user_idx)
                old = seen.setdefault(key, set())
                if len(ids) != len(group) or old & ids:
                    raise ValueError('Duplicate user within a condition')
                old.update(ids)
                sums[key] = sums.get(key, np.zeros(2)) + group[['topk_frbo', 'topk_rbo']].sum().to_numpy()
                counts[key] = counts.get(key, 0) + len(group)
            chunk.drop(columns=['original_top_items', 'perturbed_top_items']).to_csv(tmp, mode='w' if first else 'a', header=first, index=False)
            first = False
        if len(seen) != 12 or any(ids != users for ids in seen.values()):
            raise ValueError('Expected 12 injection conditions on the same cohort')
        tmp.replace(dest)
        for (selection, kind, intensity), values in sums.items():
            n = counts[(selection, kind, intensity)]
            rows.append(dict(model=model, selection=selection, perturbation=kind, intensity=intensity, n_users=n, frbo=values[0]/n, rbo=values[1]/n))
    df = pd.DataFrame(rows)
    df.to_csv(output/'aggregate_frbo.csv', index=False)
    text = [f'# Injection — FRBO@{k} and RBO@{k}',
            f'p={p}. Same rankings and users as the RBO report; original hit@{meta.get("filter_top_k", k)} filter. FRBO: normalized finite formula of Betello et al.; RBO: extrapolated variant. Values close to 1 indicate greater stability. No new inference.',
            'Source: https://github.com/federicosiciliano/finite_rank_biased_rbo/blob/main/frbo.py']
    for kind in ['injection_recent', 'injection_middle', 'injection_old']:
        text += ['', f'## {kind}', '', f'| Model | Intensity | Users | FRBO@{k} | RBO@{k} |', '| --- | --- | --- | --- | --- |']
        for row in df[df.perturbation == kind].sort_values(['model', 'intensity']).itertuples():
            text.append(f'| {row.model} | {row.intensity:.0%} | {row.n_users} | {row.frbo:.4f} | {row.rbo:.4f} |')
    empty = df[df.n_users == 0].model.tolist()
    if empty:
        text.append('No eligible users: '+', '.join(empty)+'.')
    (output/'injection_FRBO10_RBO10.md').write_text('\n\n'.join(text[:3])+'\n\n'+'\n'.join(text[3:])+'\n')
    (output/'metadata.json').write_text(json.dumps(dict(source=str(source), top_k=k, p=p, definition='Betello normalized finite-prefix sum; catalog >= 2k regime', source_metadata=meta), indent=2))
    (output/'SUCCESS').write_text('FRBO calculated from saved ranking pairs; all fixed cohorts checked\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', required=True)
    parser.add_argument('--output-dir', required=True)
    args = parser.parse_args()
    report(args.source, args.output_dir)
