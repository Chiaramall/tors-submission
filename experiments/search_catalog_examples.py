import csv,json
from pathlib import Path
from collections import Counter
B=Path('results/catalog_injection');O=Path('results/qualitative_catalog_sasrec');O.mkdir(exist_ok=True)
def rows(p):
 with p.open() as f:yield from csv.DictReader(f)
mp={}
for path in [Path('results/baselines/injection/movielens10m/baseline/SASRec_ascending_items.csv'),B/'movielens10m/SASRec/catalog_selection.csv',Path('results/embedding_distances/movielens10m/item_distances.csv')]:
 for r in rows(path):
  i,m=int(r['item_idx']),int(r['item_id']);assert i not in mp or mp[i]==m;mp[i]=m
movies={}
for l in Path('data/movielens10m/movies.dat').read_text().split('\n'):
 if l.strip():
  i,t,g=l.split('::');movies[int(i)]=dict(title=t,genres=g.split('|'))
(O/'movie_mapping.json').write_text(json.dumps(mp))
d=json.loads(Path('results/qualitative_lastfm_sasrec/track_metadata.json').read_text());lm={int(k):int(v) for k,v in d['mapping'].items()};tracks={int(k):v for k,v in d['tracks'].items()}
for ds in ['movielens10m','lastfm1k']:
 found=[];missing=0
 def entry(i):return movies[mp[i]] if ds=='movielens10m' else tracks[lm[i]]
 def tags(seq):return Counter(g for i in seq for g in (entry(i)['genres'] if ds=='movielens10m' else [entry(i)['artist']]))
 for pct in ['05','10','20','30']:
  for r in rows(B/ds/'SASRec'/f'recent_{pct}.csv'):
   s=json.loads(r['original_sequence']);a=json.loads(r['original_top_items']);b=json.loads(r['perturbed_top_items']);new=json.loads(r['new_items'])
   try:h=tags(s);x=tags(a);y=tags(b);block=tags(new)
   except KeyError:missing+=1;continue
   dom,n=h.most_common(1)[0]
   if n/len(s)<(.75 if ds=='movielens10m' else .6):continue
   for target,k in block.items():
    if target==dom or h[target]/len(s)>.3 or y[target]<5 or y[target]-x[target]<4:continue
    found.append(dict(user=r['user_id'],pct=pct,dom=dom,n=n,target=target,h_target=h[target],block_target=k,block_n=len(new),before=x[target],after=y[target],dom_before=x[dom],dom_after=y[dom],new=[entry(i) for i in new],row=r))
 found.sort(key=lambda c:(-c['after']+c['before'],-c['n'],-c['block_target']/c['block_n'],int(c['pct'])))
 (O/f'{ds}_candidates.json').write_text(json.dumps(found,ensure_ascii=False,indent=2))
 print(ds,'found',len(found),'missing',missing)
 for r in found[:8]:print({k:v for k,v in r.items() if k!='row'})
