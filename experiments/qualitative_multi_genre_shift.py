"""Inspect multi-item SASRec genre shifts from saved interventions.
Run from repository root: python3 experiments/qualitative_multi_genre_shift.py
"""
import csv
import itertools
import json
from collections import Counter
from pathlib import Path
from qualitative_genre_shift import BASE, FEATURED, rows

OUT = Path('results/qualitative_movielens_sasrec/multi_genre_shift')


def main():
    movies = {}
    for line in Path('data/movielens10m/movies.dat').read_text().split('\n'):
        if line.strip():
            mid, title, gs = line.split('::')
            movies[int(mid)] = (title, gs.split('|'))
    first, counts, lengths, seen = {}, {}, {}, set()
    for uid, group in itertools.groupby(rows(Path('data/movielens10m/movielens10m.csv')), key=lambda r:r['user_id']):
        assert uid not in seen
        seen.add(uid)
        ordered = sorted(group, key=lambda r:int(r['timestamp']))
        train = ordered[:max(1, int(len(ordered)*.9))]
        mids = [int(r['item_id']) for r in train]
        counts[uid] = Counter(g for mid in mids for g in movies[mid][1])
        lengths[uid] = len(mids)
        for j, mid in enumerate(mids):
            key = (uid, j)
            if mid not in first or key < first[mid]:
                first[mid] = key
    mapping = dict(enumerate(sorted(first, key=first.get)))
    for r in rows(BASE/'SASRec_ascending_items.csv'):
        assert mapping[int(r['item_idx'])] == int(r['item_id'])
    print('Full mapping and training profiles reconstructed.', flush=True)
    def genres(seq):
        return Counter(g for i in seq for g in movies[mapping[i]][1])
    def label(i):
        t,gs = movies[mapping[i]]
        return t+' — '+', '.join(gs)
    candidates, eligible = [], Counter()
    previous = []
    for r in rows(BASE/'SASRec_per_user.csv'):
        uid = r['user_id']
        if r['perturbation'] != 'injection_recent':
            continue
        s = json.loads(r['original_sequence']); p = json.loads(r['affected_positions'])
        selected = [s[i] for i in p]; chosen = set(p)
        remaining = [v for i,v in enumerate(s) if i not in chosen]
        assert json.loads(r['perturbed_sequence']) == remaining+selected
        assert lengths[uid] == int(r['history_len'])
        before = genres(json.loads(r['original_top_items'])); after = genres(json.loads(r['perturbed_top_items']))
        h = genres(s); block = genres(selected)
        for old_uid,target in FEATURED:
            if uid == old_uid:
                previous.append(dict(user_id=uid,target=target,intensity=r['intensity'],selected_count=len(p),
                                     before_target=before[target],after_target=after[target],block_target=block[target],rbo=float(r['topk_rbo']),
                                     moved=[dict(film=label(s[i]),old=i+1,new=len(remaining)+j+1) for j,i in enumerate(p)]))
        if len(p)<2 or s==remaining+selected:
            continue
        eligible[r['intensity']] += 1
        dominant, n = h.most_common(1)[0]
        if n/len(s)<.75 or counts[uid][dominant]/lengths[uid]<.75:
            continue
        for target, block_count in block.items():
            if target==dominant or block_count<2 or h[target]/len(s)>.3 or counts[uid][target]/lengths[uid]>.3:
                continue
            if after[target]<6 or after[target]-before[target]<4 or before[dominant]<5 or before[dominant]-after[dominant]<3:
                continue
            candidates.append(dict(user_id=uid, dominant=dominant,target=target,intensity=r['intensity'],
                                   selected_count=len(p),block_target=block_count,block_dominant=block[dominant],
                                   pure_block=block_count==len(p) and block[dominant]==0,
                                   visible_dominant=n,visible_target=h[target],visible_len=len(s),
                                   full_dominant=counts[uid][dominant],full_target=counts[uid][target],full_len=lengths[uid],
                                   before_target=before[target],after_target=after[target],before_dominant=before[dominant],after_dominant=after[dominant],
                                   rbo=float(r['topk_rbo']), moved=[dict(film=label(s[i]),old=i+1,new=len(remaining)+j+1) for j,i in enumerate(p)]))
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/'candidates.json').write_text(json.dumps(candidates,indent=2,ensure_ascii=False))
    (OUT/'previous_users.json').write_text(json.dumps(previous,indent=2,ensure_ascii=False))
    (OUT/'metadata.json').write_text(json.dumps(dict(source=str(BASE),eligible=dict(eligible),mapping=mapping),indent=2))
    for intensity in ['0.1','0.2','0.3']:
        subset=[c for c in candidates if c['intensity']==intensity]
        subset.sort(key=lambda c:(-c['pure_block'],-c['block_target']/c['selected_count'],c['block_dominant'],-(c['after_target']-c['before_target']),-c['full_dominant']/c['full_len']))
        print('INTENSITY',intensity,'eligible',eligible[intensity],'candidates',len(subset),'pure',sum(c['pure_block'] for c in subset))
        for c in subset[:8]:print(c)

if __name__=='__main__':
    main()
