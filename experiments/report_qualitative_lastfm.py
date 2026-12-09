"""Render verified Last.fm artist shifts with explicitly interpretive genre context."""
import json,struct
from collections import Counter,defaultdict
from pathlib import Path
from qualitative_lastfm import BASE,OUT,rows
CASES=[('user_000628','Queen','0.1'),('user_000223','Beirut','0.3'),('user_000020','The Brian Jonestown Massacre','0.05')]
CONTEXT={
'user_000628':'The window contains 12 Arcade Fire plays, 3 Echo & The Bunnymen, 4 Queen and 1 Justice. Grouping indie rock and post-punk as an alternative area gives 15/20 plays. This is a broad interpretive choice: the two subgenres are not identical. Arcade Fire: [Last.fm](https://www.last.fm/music/Arcade+Fire); Echo & The Bunnymen: [Last.fm](https://www.last.fm/music/Echo+%26+the+Bunnymen). Queen span arena rock and pop rock: [Last.fm](https://www.last.fm/music/Queen).',
'user_000223':'The window contains 12 Radiohead plays, 5 Babyshambles, 1 Someone Still Loves You Boris Yeltsin and 2 Beirut. Grouping alternative rock, indie rock and indie pop as an alternative area gives 18/20 plays. This is a qualitative reading, not a genre label native to the dataset. Sources: [Radiohead / Last.fm](https://www.last.fm/music/Radiohead), [Babyshambles / Rough Trade](https://www.roughtrade.com/artist/babyshambles), [Broom / Polyvinyl](https://www.polyvinylrecords.com/products/someone-still-loves-you-boris-yeltsin-broom). Beirut is also associated with folk and indie folk: [Last.fm](https://www.last.fm/music/Beirut). The genres overlap: Beirut also belongs to the indie area.',
'user_000020':'The window is dominated by Muse (14/20 plays), with 3 Black Rebel Motorcycle Club, 2 The Brian Jonestown Massacre and 1 Kings Of Leon. The shift between artists is reported here, without automatically assigning a genre to each track.'}
def main():
 data=json.loads((OUT/'track_metadata.json').read_text());mp={int(k):v for k,v in data['mapping'].items()};tracks={int(k):v for k,v in data['tracks'].items()}
 ids={u for u,_,_ in CASES};raw=defaultdict(list)
 for r in rows(Path('data/lastfm1k/user_events_30000.csv')):
  if r['user_id'] in ids:raw[r['user_id']].append(r)
 full={}
 for uid,rs in raw.items():
  train=sorted(rs,key=lambda r:struct.unpack('f',struct.pack('f',float(r['timestamp'])))[0])[:max(1,int(len(rs)*.9))]
  mids=[int(r['item_id']) for r in train]
  full[uid]=dict(n=len(mids),unknown=sum(i not in tracks for i in mids),artists=dict(Counter(tracks[i]['artist'] for i in mids if i in tracks)))
 def art(i):return tracks[mp[i]]['artist']
 def label(i):
  t=tracks[mp[i]];return (t['artist']+' — '+t['title']).replace('|','/')
 selected={};scanned=Counter()
 for r in rows(BASE/'SASRec_per_user.csv'):
  if r['perturbation']=='injection_recent':
   scanned['recent_conditions']+=1
   items=sum([json.loads(r[k]) for k in ['original_sequence','original_top_items','perturbed_top_items']],[])
   scanned['fully_resolved_conditions' if all(mp[i] in tracks for i in items) else 'excluded_metadata_conditions']+=1
  if r['user_id'] in ids:selected[(r['user_id'],r['intensity'],r['perturbation'])]=r
 lines=['# SASRec Last.fm: moving minority tracks changes the recommended artists', '',
 '## Data and interpretation', '',
 f'Analysis of the results saved in `{BASE}`. No new inference. The local dataset has no genres: quantitative counts are by artist; the genre context is an explicit interpretation based on external sources, accessed on 1 October 2026.', '',
 f'{len(tracks)}/30000 items were recovered by matching user and timestamp in the original TSV (up to three events per item); {len(data["ambiguous"])} items with ambiguous identity were excluded. The internal item mapping of the model is reconstructed from the training split and verified on the occurrences in SASRec_ascending_items.csv. Of {scanned["recent_conditions"]} conditions moving towards the end, {scanned["fully_resolved_conditions"]} have all metadata resolved; {scanned["excluded_metadata_conditions"]} are excluded from the search.', '',
 'Initial search: dominant artist ≥60% in the window, target artist ≤30%, target increase in the top-10 of at least 3 and final value of at least 4. Cases are selected post hoc for clarity. They do not correspond to the MovieLens criterion of 75% for a single genre over the whole profile. Broad musical groupings are described case by case and do not form an exclusive taxonomy.', '',
 'The cohort requires a hit in the original top-20. Tracks were selected by distance from the SASRec centroid, not by genre. History counts are listening events, including repeats. Recommendations are catalog items; repeats in the history are not counted as new tracks.', '',
 'Each move removes the selected occurrences and reinserts them as a block preserving their order. Position 1 = oldest, 20 = most recent. The block can include several artists. The nDCG and Recall columns are empty: changes are described, not accuracy improvements.', '']
 evidence=[]
 for uid,target,intensity in CASES:
  r=selected[(uid,intensity,'injection_recent')];s=json.loads(r['original_sequence']);p=json.loads(r['affected_positions']);before=json.loads(r['original_top_items']);after=json.loads(r['perturbed_top_items'])
  assert full[uid]['n']==int(r['history_len'])
  hc=Counter(map(art,s));bc=Counter(map(art,before));ac=Counter(map(art,after));fc=full[uid]
  lines += [f'## {uid}: towards {target}', '',CONTEXT[uid], '',
            f'**Full training profile ({fc["n"]} plays, {fc["unknown"]} with unresolved identity):** '+', '.join(f'{a}: {n} ({100*n/fc["n"]:.1f}%)' for a,n in sorted(fc['artists'].items(),key=lambda kv:-kv[1])[:8])+'.', '',
            'Recent dominance does not imply that the whole history has the same orientation.', '',
            f'### Main example: {len(p)} occurrences moved to the end', '',
            '| Track | Position before → after |', '| --- | --- |']
  lines += [f'| {label(s[pos])} | {pos+1} → {len(s)-len(p)+j+1} |' for j,pos in enumerate(p)]
  lines += ['', f'**{target} in the top-10: {bc[target]} → {ac[target]}**. {len(set(after)-set(before))}/10 items change; RBO={float(r["topk_rbo"]):.3f}.', '',
            '### Same block, different destinations', '',
            '| Destination | Block positions | Target tracks in top-10 | RBO |', '| --- | --- | --- | --- |']
  for kind in ['injection_old','injection_middle','injection_recent']:
   ctrl=selected[(uid,intensity,kind)];remaining=[v for i,v in enumerate(s) if i not in set(p)];block=[s[i] for i in p]
   dest={'injection_old':0,'injection_middle':len(remaining)//2,'injection_recent':len(remaining)}[kind]
   assert json.loads(ctrl['original_sequence'])==s and json.loads(ctrl['affected_positions'])==p
   assert json.loads(ctrl['perturbed_sequence'])==remaining[:dest]+block+remaining[dest:]
   a=Counter(map(art,json.loads(ctrl['perturbed_top_items'])))
   lines.append(f'| {kind} | {dest+1}–{dest+len(p)} | {a[target]} | {float(ctrl["topk_rbo"]):.3f} |')
  lines += ['', '### 1, 2, 4 and 6 occurrences moved to the end', '',
            '| Selected occurrences | Of which target | Target in top-10 | Last track after |', '| --- | --- | --- | --- |']
  for a in ['0.05','0.1','0.2','0.3']:
   ctrl=selected[(uid,a,'injection_recent')];ps=json.loads(ctrl['affected_positions']);out=json.loads(ctrl['perturbed_sequence']);recs=json.loads(ctrl['perturbed_top_items'])
   lines.append(f'| {len(ps)} | {sum(art(s[i])==target for i in ps)} | {sum(art(i)==target for i in recs)} | {label(out[-1])} |')
  lines += ['', '### Top-10 before/after in the main example', '', '| Rank | Before | After |', '| --- | --- | --- |']
  lines += [f'| {j} | {label(a)} | {label(b)} |' for j,(a,b) in enumerate(zip(before,after),1)]
  lines += ['', '### Original window', '']
  lines += [f'{i+1}. {label(v)}'+(' **← selected**' if i in p else '') for i,v in enumerate(s)]
  lines += ['', '### Detail of the other blocks moved to the end', '']
  for a in ['0.05','0.1','0.2','0.3']:
   if a==intensity:continue
   ctrl=selected[(uid,a,'injection_recent')];ps=json.loads(ctrl['affected_positions'])
   lines += [f'**{len(ps)} occurrences:**', '']+[f'- {label(s[pos])}: {pos+1} → {len(s)-len(ps)+j+1}' for j,pos in enumerate(ps)]+['']
  evidence.append(dict(user_id=uid,target_artist=target,main_intensity=intensity,full_training=fc,interventions=[v for k,v in selected.items() if k[0]==uid]))
 lines += ['## Conclusion', '',
           'The examples show recommendations concentrating on the artist made recent. In the Queen case the main block contains two tracks, both by Queen; in the Beirut case the block of six contains a single Beirut track and five by other artists, and ends with Gulag Orkestar. The change cannot be attributed to the number of target tracks or to genre alone.', '',
           'Supporting a genre shift independent of the artist would require consistent labels over the whole catalog and interventions with several artists of the same genre. These results directly support a shift between artists, accompanied by a qualitative musical reading.', '',
           '## Reproduction', '', '`python3 experiments/qualitative_lastfm.py`', '', '`python3 experiments/report_qualitative_lastfm.py`']
 (OUT/'analysis.md').write_text('\n'.join(lines)+'\n')
 (OUT/'evidence.json').write_text(json.dumps(dict(coverage=dict(scanned),cases=evidence),ensure_ascii=False,indent=2))
 print('COVERAGE',dict(scanned))
 for uid,target,a in CASES:
  print(uid,full[uid]['n'],sorted(full[uid]['artists'].items(),key=lambda kv:-kv[1])[:5])
  for intensity in ['0.05','0.1','0.2','0.3']:
   r=selected[(uid,intensity,'injection_recent')];print(intensity,sum(art(i)==target for i in json.loads(r['perturbed_top_items'])))
if __name__=='__main__':main()
