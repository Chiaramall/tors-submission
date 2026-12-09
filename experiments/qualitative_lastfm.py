"""Recover Last.fm track identities and search artist-shift interventions."""
import csv,json,itertools,struct
from collections import Counter,defaultdict
from datetime import datetime,timezone
from pathlib import Path
BASE=Path('results/baselines/injection/lastfm1k/baseline')
OUT=Path('results/qualitative_lastfm_sasrec')
def rows(p):
 with p.open() as f:yield from csv.DictReader(f)
def main():
 OUT.mkdir(parents=True,exist_ok=True)
 cache=OUT/'track_metadata.json'
 if not cache.exists():
  anchors=defaultdict(list);first={};seen=set()
  for uid,group in itertools.groupby(rows(Path('data/lastfm1k/user_events_30000.csv')),key=lambda r:r['user_id']):
   assert uid not in seen;seen.add(uid)
   rs=list(group)
   for r in rs:
    mid=int(r['item_id'])
    if len(anchors[mid])<3:anchors[mid].append((uid,datetime.fromtimestamp(int(r['timestamp']),timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')))
   train=sorted(rs,key=lambda r:struct.unpack('f',struct.pack('f',float(r['timestamp'])))[0])[:max(1,int(len(rs)*.9))]
   for j,r in enumerate(train):
    mid=int(r['item_id']);key=(uid,j)
    if mid not in first or key<first[mid]:first[mid]=key
  mapping=dict(enumerate(sorted(first,key=first.get)))
  for r in rows(BASE/'SASRec_ascending_items.csv'):assert mapping[int(r['item_idx'])]==int(r['item_id'])
  wanted=defaultdict(set)
  for mid,keys in anchors.items():
   for key in keys:wanted[key].add(mid)
  matched=defaultdict(Counter)
  with Path('data/lastfm1k/userid-timestamp-artid-artname-traid-traname.tsv').open() as f:
   for line in f:
    parts=line.rstrip('\n').split('\t')
    if len(parts)!=6:continue
    ids=wanted.get((parts[0],parts[1]))
    if ids:
     for mid in ids:matched[mid][tuple(parts[2:])]+=1
  tracks={};ambiguous=[]
  for mid,values in matched.items():
   best,n=values.most_common(1)[0]
   identities={v[2] or (v[0],v[3]) for v in values}
   if len(identities)>1:ambiguous.append(mid);continue
   tracks[mid]=dict(artist_id=best[0],artist=best[1],track_id=best[2],title=best[3],matched_anchors=sum(values.values()))
  cache.write_text(json.dumps(dict(mapping=mapping,tracks=tracks,ambiguous=ambiguous,anchor_count=sum(map(len,anchors.values()))),ensure_ascii=False))
  print('metadata',len(tracks),'ambiguous',len(ambiguous),flush=True)
 data=json.loads(cache.read_text());mp={int(k):v for k,v in data['mapping'].items()};tracks={int(k):v for k,v in data['tracks'].items()}
 def artist(i):return tracks[mp[i]]['artist']
 candidates=[]
 for r in rows(BASE/'SASRec_per_user.csv'):
  if r['perturbation']!='injection_recent':continue
  s=json.loads(r['original_sequence']);a=json.loads(r['original_top_items']);b=json.loads(r['perturbed_top_items']);p=json.loads(r['affected_positions'])
  if any(mp[i] not in tracks for i in s+a+b):continue
  h=Counter(map(artist,s));x=Counter(map(artist,a));y=Counter(map(artist,b));block=Counter(artist(s[i]) for i in p)
  dom,n=h.most_common(1)[0]
  if n/len(s)<.6:continue
  for target,k in block.items():
   if target==dom or h[target]/len(s)>.3 or y[target]<4 or y[target]-x[target]<3:continue
   candidates.append(dict(user=r['user_id'],dominant=dom,history_dom=n,target=target,history_target=h[target],block_target=k,selected=len(p),intensity=r['intensity'],before=x[target],after=y[target],dom_before=x[dom],dom_after=y[dom],rbo=float(r['topk_rbo']),moved=[dict(**tracks[mp[s[i]]],old=i+1,new=len(s)-len(p)+j+1) for j,i in enumerate(p)],row=r))
 candidates.sort(key=lambda c:(-c['history_dom'],-c['after']+c['before'],-c['block_target']))
 (OUT/'artist_candidates.json').write_text(json.dumps(candidates,ensure_ascii=False,indent=2))
 print('CANDIDATES',len(candidates))
 for c in candidates[:30]:print({k:v for k,v in c.items() if k!='row'})
if __name__=='__main__':main()
