"""Render saved multi-item qualitative candidates and verify featured interventions."""
import csv
import json
from collections import Counter
from pathlib import Path
from qualitative_genre_shift import BASE, rows
from qualitative_multi_genre_shift import OUT


def main():
    candidates=json.loads((OUT/'candidates.json').read_text())
    previous=json.loads((OUT/'previous_users.json').read_text())
    meta=json.loads((OUT/'metadata.json').read_text())
    mapping={int(k):v for k,v in meta['mapping'].items()}
    movies={}
    for line in Path('data/movielens10m/movies.dat').read_text().split('\n'):
        if line.strip():
            mid,t,g=line.split('::');movies[int(mid)]=(t,g.split('|'))
    def label(i):
        t,g=movies[mapping[i]];return t.replace('|','/')+' — '+', '.join(g)
    def genres(s):
        return Counter(g for i in s for g in movies[mapping[i]][1])
    def score(c):
        return (-c['pure_block'],-c['block_target']/c['selected_count'],c['block_dominant'],
                -(c['after_target']-c['before_target']),-c['full_dominant']/c['full_len'],int(c['user_id']))
    featured=[]
    for intensity in ['0.1','0.2','0.3']:
        group=sorted([c for c in candidates if c['intensity']==intensity],key=score)
        if group:featured.append(group[0])
    ids={c['user_id'] for c in featured}
    interventions={}
    for r in rows(BASE/'SASRec_per_user.csv'):
        if r['user_id'] in ids:
            interventions[(r['user_id'],r['intensity'],r['perturbation'])]=r
    lines=['# SASRec MovieLens: moving several movies and the change of genre', '',
           '## Method', '',
           'Analysis of the saved interventions at 10%, 20%, 30% (2, 4, 6 movies selected out of 20). The block keeps its internal chronological order and is reinserted at the beginning, in the middle or at the end. Positions are numbered from 1. The number of selected movies can differ from the number of movies whose index changes, so all positions before/after are shown.', '',
           'Criteria: dominant genre ≥75% both in the window and in the full training split; target ≤30% in both; at least two movies of the block with the target genre; the target in the top-10 increases by at least 4 and reaches at least 6; the dominant genre in the top-10 starts at 5 or more and loses at least 3 movies.', '',
           'Pure block: all selected movies have the target genre and none has the dominant one. Otherwise the block is mixed, and this is stated. With at least 15 movies of the dominant genre out of 20, a block of 6 movies cannot be entirely free of that genre.', '',
           'For each intensity one case is selected by ordering on: pure block, fraction of target in the block, fewer dominant-genre movies in the block, increase of the target in the top-10, dominance in the training split, user ID. These are post-hoc examples, not an estimate of general frequency. Original cohort: at least one hit in the top-20; movies selected by distance from the SASRec centroid.', '',
           '| Intensity | Effective interventions examined | Candidate users | Users with pure block |', '| --- | --- | --- | --- |']
    for intensity in ['0.1','0.2','0.3']:
        group=[c for c in candidates if c['intensity']==intensity]
        lines.append(f'| {float(intensity):.0%} | {meta["eligible"][intensity]} | {len({c["user_id"] for c in group})} | {len({c["user_id"] for c in group if c["pure_block"]})} |')
    evidence=[]
    for c in featured:
        uid=c['user_id']; intensity=c['intensity']; target=c['target']; dominant=c['dominant']
        r=interventions[(uid,intensity,'injection_recent')]
        s=json.loads(r['original_sequence']);p=json.loads(r['affected_positions']);block=[s[i] for i in p]
        before=json.loads(r['original_top_items']);after=json.loads(r['perturbed_top_items'])
        lines += ['',f'## User {uid}: {len(p)} movies, {dominant} → {target}', '',
                  f'Full profile: **{c["full_dominant"]}/{c["full_len"]} {dominant}**, {c["full_target"]}/{c["full_len"]} {target}. Window: **{c["visible_dominant"]}/{len(s)} {dominant}**, {c["visible_target"]}/{len(s)} {target}.', '',
                  f'**{"Pure" if c["pure_block"] else "Mixed"}** block: {c["block_target"]}/{len(p)} {target} movies; {c["block_dominant"]}/{len(p)} {dominant} movies. Counts can overlap.', '',
                  '| Selected movie | Position before → after |', '| --- | --- |']
        lines += [f'| {m["film"]} | {m["old"]} → {m["new"]} |' for m in c['moved']]
        lines += ['',f'Top-10: **{target} {c["before_target"]} → {c["after_target"]}**; **{dominant} {c["before_dominant"]} → {c["after_dominant"]}**. {len(set(after)-set(before))}/10 titles change; RBO={c["rbo"]:.3f}.', '',
                  '### Destination control', '', '| Destination | Final positions of the block | Target in top-10 | Dominant in top-10 | RBO |', '| --- | --- | --- | --- | --- |']
        for kind in ['injection_old','injection_middle','injection_recent']:
            ctrl=interventions[(uid,intensity,kind)]
            assert json.loads(ctrl['original_sequence'])==s and json.loads(ctrl['affected_positions'])==p
            remaining=[v for i,v in enumerate(s) if i not in set(p)]
            dest={'injection_old':0,'injection_middle':len(remaining)//2,'injection_recent':len(remaining)}[kind]
            assert json.loads(ctrl['perturbed_sequence'])==remaining[:dest]+block+remaining[dest:]
            g=genres(json.loads(ctrl['perturbed_top_items']))
            lines.append(f'| {kind} | {dest+1}–{dest+len(p)} | {g[target]} | {g[dominant]} | {float(ctrl["topk_rbo"]):.3f} |')
        lines += ['', '### Comparison across intensities for the same user (destination: end)', '',
                  '| Intensity | Selected movies | Target in block | Dominant in block | Target top-10 | Dominant top-10 | RBO |', '| --- | --- | --- | --- | --- | --- | --- |']
        for a in ['0.05','0.1','0.2','0.3']:
            ctrl=interventions[(uid,a,'injection_recent')];ps=json.loads(ctrl['affected_positions']);g=genres(json.loads(ctrl['perturbed_top_items']));bg=genres([s[i] for i in ps])
            lines.append(f'| {float(a):.0%} | {len(ps)} | {bg[target]} | {bg[dominant]} | {g[target]} | {g[dominant]} | {float(ctrl["topk_rbo"]):.3f} |')
        lines += ['', '### Top-10', '', '| Rank | Before | After |', '| --- | --- | --- |']
        lines += [f'| {i} | {label(a)} | {label(b)} |' for i,(a,b) in enumerate(zip(before,after),1)]
        lines += ['', '### Original window', '']
        lines += [f'{i+1}. {label(v)}'+(' **← selected**' if i in p else '') for i,v in enumerate(s)]
        evidence.append(dict(summary=c,interventions=[v for k,v in interventions.items() if k[0]==uid]))
    lines += ['', '## Extension of the five users of the single-movie analysis', '',
              'The table shows how many target-genre movies appear in the top-10. Increasing the intensity also changes the composition of the block, so it is not an isolated test of the effect of the number of movies.', '',
              '| User | Target | Baseline | 1 movie (5%) | 2 movies (10%) | 4 movies (20%) | 6 movies (30%) |', '| --- | --- | --- | --- | --- | --- | --- |']
    for uid in dict.fromkeys(c['user_id'] for c in previous):
        group=sorted([c for c in previous if c['user_id']==uid],key=lambda c:float(c['intensity']))
        assert [c['selected_count'] for c in group]==[1,2,4,6]
        lines.append('| '+' | '.join([uid,group[0]['target'],str(group[0]['before_target'])]+[str(c['after_target']) for c in group])+' |')
        lines += []
    lines += ['', '### Selected movies for the previous users', '']
    for c in previous:
        if c['selected_count']<2:continue
        lines += [f'**User {c["user_id"]}, {c["selected_count"]} movies** ({c["block_target"]} with genre {c["target"]}):', '']
        lines += [f'- {m["film"]}: {m["old"]} → {m["new"]}' for m in c['moved']]
        lines += ['']
    lines += ['## Limitations and reproduction', '',
              'The checkpoint and the seen-item mask are those of the saved experiments; no new inference was run. The observed change concerns rankings and genres, not accuracy (nDCG/Recall not available). The effect cannot be attributed separately to the genre, the number of movies or the identity of the last item without further controlled interventions.', '',
              '`python3 experiments/qualitative_multi_genre_shift.py`', '',
              '`python3 experiments/report_multi_genre_shift.py`', '',f'Source: `{BASE}`.']
    (OUT/'analysis.md').write_text('\n'.join(lines)+'\n')
    (OUT/'evidence.json').write_text(json.dumps(evidence,indent=2,ensure_ascii=False))
    print('FEATURED',json.dumps(featured,ensure_ascii=False,indent=2))
    print('PREVIOUS',[(c['user_id'],c['selected_count'],c['after_target']) for c in previous])

if __name__=='__main__':main()
