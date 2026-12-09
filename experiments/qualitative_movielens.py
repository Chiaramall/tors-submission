"""Build a title-grounded qualitative report from saved SASRec interventions."""
import csv
import json
from collections import Counter
from pathlib import Path

BASE = Path('results/baselines/injection/movielens10m/baseline')
OUT = Path('results/qualitative_movielens_sasrec')

def rows(name):
    with (BASE / name).open() as f:
        yield from csv.DictReader(f)

def main():
    movies = {}
    for line in Path('data/movielens10m/movies.dat').read_text(encoding='latin-1').split('\n'):
        if not line.strip():
            continue
        mid, title, genres = line.split('::')
        movies[int(mid)] = (title, genres.split('|'))
    mapping = {}
    for r in rows('SASRec_ascending_items.csv'):
        idx, mid = int(r['item_idx']), int(r['item_id'])
        assert idx not in mapping or mapping[idx] == mid
        mapping[idx] = mid
    def movie(i):
        return movies[mapping[i]]
    def label(i):
        t, g = movie(i)
        return t.replace('|', '/') + ' — ' + ', '.join(g)
    def genres(seq):
        return Counter(g for i in seq for g in movie(i)[1])
    candidates = []
    for r in rows('SASRec_per_user.csv'):
        if r['intensity'] == '0.05' and r['perturbation'] == 'injection_recent' and int(r['selected_count']) == 1 and r['original_sequence'] != r['perturbed_sequence']:
            candidates.append(r)
    candidates.sort(key=lambda r: (float(r['topk_rbo']), int(r['user_id'])))
    chosen = [(name, candidates[round(q * (len(candidates)-1))]) for name,q in [('High sensitivity (10th RBO percentile)',.1), ('Median sensitivity (50th RBO percentile)',.5), ('Low sensitivity (90th RBO percentile)',.9)]]
    ids = {r['user_id'] for _, r in chosen}
    comparisons = {}
    for r in rows('SASRec_per_user.csv'):
        if r['user_id'] in ids and r['intensity'] == '0.05':
            comparisons.setdefault(r['user_id'], []).append(r)
    lines = ['# SASRec qualitative analysis — MovieLens 10M', '',
        'Source: `' + str(BASE) + '`. No new inference: analysis of the saved results and of the local movies.dat metadata.', '',
        '## Protocol and selection', '',
        f'Three users were selected at the 10th, 50th and 90th RBO percentiles among {len(candidates)} users with a single movie actually moved towards the end, intensity 5%. Ties are broken by user ID. These cases represent the sensitivity within this cohort, not all tastes or the whole population.', '',
        'The original cohort is filtered to at least one hit in the baseline top-20. The chosen movie is the farthest from the profile centroid in the SASRec embeddings; distance is not equivalent to genre diversity. Genres are used for post-hoc interpretation.', '',
        'Positions are numbered from 1, from oldest to most recent in the visible window. The movie is removed from its position and reinserted: the other movies keep their relative order. The checkpoint and the seen-item mask stay fixed. The labels old/middle/recent denote positions in the sequence, not changes to the real timestamps.', '',
        'RBO measures similarity between rankings (1 = identical; 0 = disjoint), not accuracy. The nDCG and Recall metrics are empty in these results, so no improvement or degradation in relevance can be concluded. The comparison documents the computational effect of the perturbation; it does not show a change in user taste or a mechanism of the attention heads.', '']
    evidence = []
    for name, selected in chosen:
        uid = selected['user_id']
        seq = json.loads(selected['original_sequence'])
        pos = json.loads(selected['affected_positions'])[0]
        item = seq[pos]
        lines += [f'## {name}: user {uid}', '', f'Moved movie: **{label(item)}**, original position **{pos+1}/{len(seq)}**. Training history: {selected["history_len"]} interactions.', '',
                  'Genres in the original window (a movie can contribute to several genres): ' + ', '.join(f'{g}: {n}/{len(seq)}' for g,n in genres(seq).most_common()) + '.', '',
                  '| Destination | Position before → after | RBO top-10 | Shared movies / 10 |', '| --- | --- | --- | --- |']
        for r in comparisons[uid]:
            s = json.loads(r['original_sequence']); p = json.loads(r['perturbed_sequence'])
            old = json.loads(r['original_top_items']); new = json.loads(r['perturbed_top_items'])
            destination = {'injection_recent': len(s)-1, 'injection_middle': (len(s)-1)//2, 'injection_old': 0}[r['perturbation']]
            remaining = s[:pos]+s[pos+1:]
            assert p == remaining[:destination]+[item]+remaining[destination:]
            assert len(old) == len(new) == 10
            lines += [f'| {r["perturbation"]} | {pos+1} → {destination+1} | {float(r["topk_rbo"]):.3f} | {len(set(old)&set(new))} |']
            evidence.append(r)
        old = json.loads(selected['original_top_items']); new = json.loads(selected['perturbed_top_items'])
        lines += ['', '### Recommendations: movie moved to the end', '', '| Rank | Before | After |', '| --- | --- | --- |']
        lines += [f'| {j} | {label(a)} | {label(b)} |' for j,(a,b) in enumerate(zip(old,new),1)]
        before, after = genres(old), genres(new)
        changes = sorted(((g,before[g],after[g]) for g in before.keys() | after.keys() if before[g]!=after[g]), key=lambda x:(-abs(x[2]-x[1]), x[0]))
        lines += ['', '**Genre changes in the top-10:** ' + ('; '.join(f'{g}: {a} → {b}' for g,a,b in changes) or 'none') + '. Counts overlap for multi-genre movies.', '',
                  f'{len(set(old)-set(new))} movies leave and {len(set(new)-set(old))} movies enter. The genre change describes the output; it is not enough to attribute the effect to the genre of the moved movie.', '',
                  '### Complete original sequence in the window', '']
        lines += [f'{j}. {label(i)}' + (' **← moved movie**' if j==pos+1 else '') for j,i in enumerate(seq,1)]
        lines += ['']
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT/'analysis.md').write_text('\n'.join(lines)+'\n')
    (OUT/'evidence.json').write_text(json.dumps({'source':str(BASE),'eligible_users':len(candidates),'cases':evidence}, indent=2))
    print('\n'.join(lines[:20]))
    for name,r in chosen:
        seq=json.loads(r['original_sequence']); pos=json.loads(r['affected_positions'])[0]
        print(name,r['user_id'],label(seq[pos]),pos+1,len(seq),'RBO',r['topk_rbo'])

if __name__ == '__main__':
    main()
