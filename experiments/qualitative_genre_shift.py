"""Search saved SASRec interventions for a dominant-to-minority genre shift.
Run from repository root: python3 experiments/qualitative_genre_shift.py
Uses only the standard library; no new inference or training.
"""
import csv
import itertools
import json
from collections import Counter
from pathlib import Path

BASE = Path('results/baselines/injection/movielens10m/baseline')
OUT = Path('results/qualitative_movielens_sasrec/genre_shift')
FEATURED = [('32052', 'Horror'), ('42065', 'Adventure'), ('45526', 'Action'),
            ('63861', 'Horror'), ('58437', 'Documentary')]


def rows(path):
    with path.open() as f:
        yield from csv.DictReader(f)


def main():
    movies = {}
    for line in Path('data/movielens10m/movies.dat').read_text(encoding='utf-8').split('\n'):
        if line.strip():
            mid, title, genres = line.split('::')
            movies[int(mid)] = (title, genres.split('|'))
    first, profiles, counts, lengths, seen = {}, {}, {}, {}, set()
    for uid, group in itertools.groupby(rows(Path('data/movielens10m/movielens10m.csv')), key=lambda r: r['user_id']):
        assert uid not in seen, 'Input must be grouped by user'
        seen.add(uid)
        ordered = sorted(group, key=lambda r: int(r['timestamp']))
        train = ordered[:max(1, int(len(ordered) * .9))]
        mids = [int(r['item_id']) for r in train]
        counts[uid] = Counter(g for mid in mids for g in movies[mid][1])
        lengths[uid] = len(mids)
        if uid in {u for u, _ in FEATURED}:
            profiles[uid] = mids
        for j, mid in enumerate(mids):
            key = (uid, j)
            if mid not in first or key < first[mid]:
                first[mid] = key
    mapping = dict(enumerate(sorted(first, key=first.get)))
    verified = 0
    for r in rows(BASE / 'SASRec_ascending_items.csv'):
        assert mapping[int(r['item_idx'])] == int(r['item_id'])
        verified += 1
    print(f'Verified {len(mapping)} item mappings against {verified} saved occurrences.', flush=True)

    def genres(items):
        return Counter(g for i in items for g in movies[mapping[i]][1])

    def label(i):
        title, gs = movies[mapping[i]]
        return title.replace('|', '/') + ' — ' + ', '.join(gs)

    candidates, examples, controls = [], {}, {}
    eligible = 0
    for r in rows(BASE / 'SASRec_per_user.csv'):
        if r['intensity'] != '0.05' or r['selected_count'] != '1':
            continue
        uid = r['user_id']
        if uid in profiles:
            controls.setdefault(uid, []).append(r)
        if r['perturbation'] != 'injection_recent':
            continue
        s = json.loads(r['original_sequence'])
        pos = json.loads(r['affected_positions'])[0]
        if pos == len(s) - 1:
            continue
        eligible += 1
        assert json.loads(r['perturbed_sequence']) == s[:pos] + s[pos+1:] + [s[pos]]
        assert lengths[uid] == int(r['history_len'])
        h = genres(s)
        dominant, n = h.most_common(1)[0]
        if n / len(s) < .75 or dominant in movies[mapping[s[pos]]][1]:
            continue
        before, after = genres(json.loads(r['original_top_items'])), genres(json.loads(r['perturbed_top_items']))
        for target in movies[mapping[s[pos]]][1]:
            if h[target] / len(s) > .3 or after[target] < 6 or after[target] - before[target] < 4 or before[dominant] < 5 or before[dominant] - after[dominant] < 3:
                continue
            c = dict(user_id=uid, dominant=dominant, visible_dominant=n, visible_len=len(s), target=target,
                     visible_target=h[target], full_dominant=counts[uid][dominant], full_len=lengths[uid],
                     full_target=counts[uid][target], full_fraction=counts[uid][dominant]/lengths[uid],
                     moved_movie=movies[mapping[s[pos]]][0], original_position=pos+1,
                     before_target=before[target], after_target=after[target],
                     before_dominant=before[dominant], after_dominant=after[dominant], rbo=float(r['topk_rbo']))
            candidates.append(c)
            if (uid, target) in FEATURED:
                examples[(uid, target)] = (c, r)
    strong = [c for c in candidates if c['full_fraction'] >= .75 and c['full_target']/c['full_len'] <= .3]
    OUT.mkdir(parents=True, exist_ok=True)
    for filename, values in [('all_window_candidates.csv', candidates), ('full_profile_candidates.csv', strong)]:
        with (OUT / filename).open('w') as f:
            w = csv.DictWriter(f, fieldnames=list(candidates[0])); w.writeheader(); w.writerows(values)
    lines = ['# SASRec: moving a minority-genre movie to the end changes the recommended genre', '',
             '## Search and criteria', '',
             f'All {eligible} saved cases in which a single movie is actually moved to the end, intensity 5%, were examined. {len(set(c["user_id"] for c in candidates))} users satisfy the criteria on the window; {len(set(c["user_id"] for c in strong))} also satisfy them on the full training profile.', '',
             '- Dominant genre present in at least 75% of the visible window.',
             '- The moved movie does not have the dominant genre; its target genre is present in at most 30% of the window.',
             '- In the top-10: the target increases by at least 4 movies and reaches at least 6; the dominant genre starts at 5 or more and decreases by at least 3.',
             '- For the main cases: dominant genre at least 75% in the full training profile too, target at most 30%.', '',
             'The five examples are selected for clarity and variety of genre transitions, after observing the effects. They illustrate the phenomenon searched for and do not estimate its frequency in the population. The source cohort requires at least one hit in the original top-20.', '',
             'In the original experiments the movie is selected by distance from the SASRec centroid, not by genre. Interventions with a genre contrast are searched for post hoc. No new training or inference. Positions run from 1 (oldest) to L (most recent); moving preserves the items and the relative order of the other movies, but also changes the last item and shifts those in between.', '',
             'Genres are those in movies.dat; a movie can belong to several genres. History = recorded interactions, not a statement of preference. The training split is reconstructed with 10% temporal_holdout, excluding the test split, and the mapping is verified against all saved occurrences.', '',
             '| User | Dominant genre in full training split | In window | Moved movie | Position | Target top-10 | Dominant top-10 |',
             '| --- | --- | --- | --- | --- | --- | --- |']
    for key in FEATURED:
        c, r = examples[key]
        assert c in strong
        lines.append(f'| {c["user_id"]} | {c["dominant"]}: {c["full_dominant"]}/{c["full_len"]} | {c["visible_dominant"]}/{c["visible_len"]} | {c["moved_movie"]} | {c["original_position"]} → {c["visible_len"]} | {c["target"]}: {c["before_target"]} → {c["after_target"]} | {c["before_dominant"]} → {c["after_dominant"]} |')
    evidence = []
    for key in FEATURED:
        c, r = examples[key]; uid, target = key; dominant = c['dominant']
        s = json.loads(r['original_sequence']); pos = c['original_position']-1
        assert profiles[uid][-len(s):] == [mapping[i] for i in s]
        before, after = json.loads(r['original_top_items']), json.loads(r['perturbed_top_items'])
        assert len(before) == len(after) == 10
        lines += ['', f'## User {uid}: {dominant} → {target}', '',
                  f'In the full training split: **{c["full_dominant"]}/{c["full_len"]} {dominant} ({100*c["full_fraction"]:.1f}%)**, versus {c["full_target"]}/{c["full_len"]} {target}. In the window: {c["visible_dominant"]}/{len(s)} {dominant}, {c["visible_target"]}/{len(s)} {target}.', '',
                  f'Moved movie: **{label(s[pos])}**, position **{pos+1} → {len(s)}**. The last movie before the move was *{label(s[-1])}*.', '',
                  f'The top-10 goes from **{c["before_target"]} to {c["after_target"]} {target}** and from **{c["before_dominant"]} to {c["after_dominant"]} {dominant}**. {len(set(after)-set(before))} movies change; RBO={c["rbo"]:.3f}.', '',
                  '### Control: the same movie in different positions', '',
                  '| Destination | Position | Target before → after | Dominant before → after | RBO |', '| --- | --- | --- | --- | --- |']
        for ctrl in sorted(controls[uid], key=lambda x:x['perturbation']):
            dest = {'injection_old':0, 'injection_middle':(len(s)-1)//2, 'injection_recent':len(s)-1}[ctrl['perturbation']]
            remaining = s[:pos]+s[pos+1:]
            assert json.loads(ctrl['original_sequence']) == s
            assert json.loads(ctrl['affected_positions']) == [pos]
            assert json.loads(ctrl['perturbed_sequence']) == remaining[:dest]+[s[pos]]+remaining[dest:]
            g = genres(json.loads(ctrl['perturbed_top_items']))
            lines.append(f'| {ctrl["perturbation"]} | {pos+1} → {dest+1} | {c["before_target"]} → {g[target]} | {c["before_dominant"]} → {g[dominant]} | {float(ctrl["topk_rbo"]):.3f} |')
        lines += ['', '### Top-10 before and after the move to the end', '', '| Rank | Before | After |', '| --- | --- | --- |']
        lines += [f'| {i} | {label(a)} | {label(b)} |' for i, (a,b) in enumerate(zip(before, after),1)]
        lines += ['', '### Original window', '']
        lines += [f'{i}. {label(item)}' + (' **← moved movie**' if i==pos+1 else '') for i,item in enumerate(s,1)]
        lines += ['', '### Full training profile', '', ', '.join(f'{g}: {n}/{c["full_len"]}' for g,n in counts[uid].most_common()), '']
        lines += [f'{i}. {movies[mid][0]} — {", ".join(movies[mid][1])}' for i,mid in enumerate(profiles[uid],1)]
        evidence.append(dict(summary=c, interventions=controls[uid], full_training_movie_ids=profiles[uid]))
    lines += ['', '## Interpretation', '',
              'In these cases, making a single minority-genre movie more recent shifts the content of the top-10 strongly towards that genre. The control with the same movie in the middle/at the beginning allows the role of position to be assessed. The measured effect is due to the whole sequence modification: it does not causally isolate the genre label from the other properties of the movie and the identity of the last item.', '',
              'This is not a measure of accuracy: the nDCG and Recall columns are empty in the source results. No inference is made that real tastes change or that the new recommendations are better.', '',
              '## Reproduction', '', '`python3 experiments/qualitative_genre_shift.py`', '', f'Source: `{BASE}`. Metadata and checkpoint: `metadata.json` in the same directory.']
    (OUT/'analysis.md').write_text('\n'.join(lines)+'\n')
    (OUT/'evidence.json').write_text(json.dumps(dict(source=str(BASE), eligible_users=eligible, mapping_verified_occurrences=verified, cases=evidence), indent=2, ensure_ascii=False))
    print('Eligible:', eligible, 'window users:', len(set(c['user_id'] for c in candidates)), 'full-profile users:',len(set(c['user_id'] for c in strong)))
    for key in FEATURED:
        print(examples[key][0])

if __name__ == '__main__':
    main()
