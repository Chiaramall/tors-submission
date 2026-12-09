"""Build a publication table from saved SASRec catalog interventions."""
import csv,json,re,struct
from pathlib import Path
from frbo import finite_rank_biased_overlap
B=Path('results/catalog_injection');O=Path('results/qualitative_catalog_sasrec')
def rows(p):
 with p.open() as f:yield from csv.DictReader(f)
def main():
 mp={int(k):int(v) for k,v in json.loads((O/'movie_mapping.json').read_text()).items()};movies={}
 for line in Path('data/movielens10m/movies.dat').read_text().split('\n'):
  if line.strip():
   i,t,g=line.split('::');movies[int(i)]=dict(title=t,genres=g.split('|'))
 d=json.loads(Path('results/qualitative_lastfm_sasrec/track_metadata.json').read_text());lm={int(k):int(v) for k,v in d['mapping'].items()};tracks={int(k):v for k,v in d['tracks'].items()}
 cases=[]
 for ds,uid,pct,mapping,metadata in [('movielens10m','59996','20',mp,movies),('lastfm1k','user_000653','30',lm,tracks)]:
  controls={}
  for dest in ['old','middle','recent']:
   r=next(r for r in rows(B/ds/'SASRec'/f'{dest}_{pct}.csv') if r['user_id']==uid)
   for field in ['original_sequence','perturbed_sequence','new_items','removed_positions','inserted_positions','original_top_items','perturbed_top_items']:r[field]=json.loads(r[field])
   v=finite_rank_biased_overlap(r['original_top_items'],r['perturbed_top_items'],.9)
   assert abs(v-float(r['frbo10']))<1e-12
   r['verified_frbo10']=v;controls[dest]=r
  r=controls['recent'];s=r['original_sequence'];new=r['new_items']
  # Independent verification against the full training history.
  source=Path('data')/ds/('movielens10m.csv' if ds=='movielens10m' else 'user_events_30000.csv')
  raw=[x for x in rows(source) if x['user_id']==uid]
  def timestamp(x):
   v=float(x['timestamp']);return v if ds=='movielens10m' else struct.unpack('f',struct.pack('f',v))[0]
  train=sorted(raw,key=timestamp)[:max(1,int(len(raw)*.9))];train_ids=[int(x['item_id']) for x in train]
  assert len(train)==int(r['history_len'])
  assert train_ids[-len(s):]==[mapping[i] for i in s]
  assert not set(mapping[i] for i in new)&set(train_ids)
  for dest,c in controls.items():
   assert c['original_sequence']==s and c['new_items']==new
   rest=[v for j,v in enumerate(s) if j not in c['removed_positions']]
   start=c['inserted_positions'][0]
   assert c['perturbed_sequence']==rest[:start]+new+rest[start:]
  def entry(i):return dict(item_idx=i,item_id=mapping[i],**metadata[mapping[i]])
  cases.append(dict(dataset=ds,user_id=uid,intensity=pct,training_length=len(train),controls=controls,
                    original=[entry(i) for i in r['original_top_items']],recent=[entry(i) for i in r['perturbed_top_items']],
                    history=[entry(i) for i in s],removed=[dict(position=j+1,**entry(s[j])) for j in r['removed_positions']],
                    inserted=[dict(position=j+1,**entry(i)) for j,i in zip(r['inserted_positions'],new)]))
 (O/'table_evidence.json').write_text(json.dumps(cases,ensure_ascii=False,indent=2))
 # Readable display abbreviations only; full dataset titles are in evidence and report.
 short_movies={
 'Children of the Corn II: The Final Sacrifice (1993)':'Children of the Corn II',
 'Friday the 13th Part V: A New Beginning (1985)':'Friday the 13th Part V',
 'Friday the 13th Part VIII: Jason Takes Manhattan (1989)':'Friday the 13th Part VIII',
 'Howling II: Your Sister Is a Werewolf (1985)':'Howling II',
 'Halloween 4: The Return of Michael Myers (1988)':'Halloween 4',
 'Friday the 13th Part VI: Jason Lives (1986)':'Friday the 13th Part VI',
 'Invitation, The (Zaproszenie) (1986)':'The Invitation (Zaproszenie)',
 'Crows and Sparrows (Wuya yu maque) (1949)':'Crows and Sparrows',
 'Shadow of Angels (Schatten der Engel) (1976)':'Shadow of Angels',
 'Old Lady Who Walked in the Sea, The (Vieille qui marchait dans la mer, La) (1991)':'The Old Lady Who Walked in the Sea',
 'Midnight Dancers (Sibak) (1994)':'Midnight Dancers',
 'Day the Sun Turned Cold, The (Tianguo niezi) (1994)':'The Day the Sun Turned Cold',
 'Every Other Weekend (Un week-end sur deux) (1990)':'Every Other Weekend'}
 def tex(s):
  escape={'&':r'\&','%':r'\%','_':r'\_','#':r'\#','$':r'\$'}
  s=''.join(escape.get(c,c) for c in s)
  return re.sub(r'([\u3000-\u30ff\u3400-\u9fff]+)',lambda m:r'\jp{'+m.group(1)+'}',s)
 def title(e,movie=False):
  return short_movies.get(e['title'],re.sub(r' \(\d{4}\)$','',e['title'])) if movie else e['artist']+' -- '+e['title']
 texlines=[r'\begin{table}[!t]',r'\centering',r'\caption{Illustrative effects of recent catalog injection for SASRec. MovieLens-10M: user 59996, four new items (20\%); LastFM: user 653, six new items (30\%). New items are selected by maximum distance from the training-profile centroid, excluding the full training history. Equally many selected history occurrences are removed, preserving input length.}',r'\label{tab:qualitative_catalog_examples}',r'\small',r'\setlength{\tabcolsep}{2.3pt}',r'\renewcommand{\arraystretch}{0.94}',r'\begin{tabular}{@{}c>{\raggedright\arraybackslash}p{0.20\textwidth}>{\raggedright\arraybackslash}p{0.20\textwidth}@{\hspace{6pt}}>{\raggedright\arraybackslash}p{0.20\textwidth}>{\raggedright\arraybackslash}p{0.20\textwidth}@{}}',r'\toprule',r'& \multicolumn{2}{c}{\textbf{MovieLens-10M}} & \multicolumn{2}{c}{\textbf{LastFM}} \\',r'\cmidrule(lr){2-3}\cmidrule(lr){4-5}',r'\textbf{Rank} & \textbf{Original} & \textbf{Recent} & \textbf{Original} & \textbf{Recent} \\',r'\midrule']
 for j in range(10):
  cells=[]
  for case in cases:
   for key in ['original','recent']:
    e=case[key][j];cell=tex(title(e,case['dataset']=='movielens10m'))
    if key=='recent' and e['item_idx'] in case['controls']['recent']['new_items']:cell+=r'$^{\dagger}$'
    cells.append(cell)
  texlines.append(str(j+1)+' & '+' & '.join(cells)+r' \\')
 texlines += [r'\midrule',r'\textbf{History} & \multicolumn{2}{c}{20/20 Horror; 0/20 Drama} & \multicolumn{2}{c}{20/20 Beatles; 0/20 Chemistry} \\[1pt]',r'\textbf{Top-10} & \multicolumn{2}{c}{Horror $10\!\rightarrow\!0$; Drama $0\!\rightarrow\!9$} & \multicolumn{2}{c}{Beatles $5\!\rightarrow\!0$; Chemistry $0\!\rightarrow\!8$} \\[1pt]']
 metrics=[]
 for c in cases:
  metrics.append(' \\quad '.join(label+' '+f'{c["controls"][dest]["verified_frbo10"]:.3f}' for dest,label in [('old','Old'),('middle','Middle'),('recent','Recent')]))
 texlines += [r'\textbf{FRBO@10} & \multicolumn{2}{c}{'+metrics[0]+r'} & \multicolumn{2}{c}{'+metrics[1]+r'} \\',r'\bottomrule',r'\end{tabular}',r'\par\smallskip',r'\parbox{0.94\textwidth}{\footnotesize $\dagger$ Newly injected item. The recommendation mask excludes the original training history only, so injected items remain eligible. Both inserted blocks contain mixed genres/artists. History counts refer to the original 20-event input window; FRBO@10 uses $p=0.9$.}',r'\end{table}']
 (O/'qualitative_catalog_table.tex').write_text('\n'.join(texlines)+'\n')
 standalone=r'''\documentclass[10pt]{article}
\usepackage[a4paper,margin=16mm]{geometry}
\usepackage{booktabs,array,fontspec}
\setmainfont{DejaVu Serif}
\newfontfamily\japanesefont{Droid Sans Fallback}
\newcommand{\jp}[1]{{\japanesefont #1}}
\pagestyle{empty}
\begin{document}
\input{qualitative_catalog_table.tex}
\end{document}
'''
 (O/'preview.tex').write_text(standalone)
 lines=['# Qualitative SASRec examples with new catalog items','',
 'Illustrative post-hoc selection among cases with resolved metadata; not a representative sample. MovieLens counts are by genre, Last.fm counts by artist. No music genre is assigned to Chemistry from the name alone. The selections are those saved by the experiments: the new items were not chosen manually.', '',
 'FRBO is recomputed from the rankings for all three destinations. The reconstruction of the window from the full training history and the absence of all new items from the training split are also verified. Inserted items remain recommendable; those appearing in the top-10 are marked.', '']
 for c in cases:
  lines += [f'## {c["dataset"]} — {c["user_id"]}, {c["intensity"]}%', '',f'Training history: {c["training_length"]} events. The reported dominance refers only to the 20-event window.', '', '### New items inserted', '']
  for e in c['inserted']:lines.append(f'- Position {e["position"]}: '+(e.get('artist','')+' — ' if 'artist' in e else '')+e['title']+(' ['+', '.join(e['genres'])+']' if 'genres' in e else ''))
  lines += ['', '### Removed occurrences', '']
  for e in c['removed']:lines.append(f'- Original position {e["position"]}: '+(e.get('artist','')+' — ' if 'artist' in e else '')+e['title'])
  lines += ['', '### FRBO@10', '']
  for dest in ['old','middle','recent']:lines.append(f'- {dest}: {c["controls"][dest]["verified_frbo10"]:.9f}')
  lines += ['', '| Rank | Original | Recent |', '| --- | --- | --- |']
  for j,(a,b) in enumerate(zip(c['original'],c['recent']),1):lines.append(f'| {j} | {title(a,c["dataset"]=="movielens10m")} | {title(b,c["dataset"]=="movielens10m")}'+(' **[inserted]**' if b['item_idx'] in c['controls']['recent']['new_items'] else '')+' |')
  lines += ['', '### Original window', '']
  for j,e in enumerate(c['history'],1):lines.append(f'{j}. {title(e,c["dataset"]=="movielens10m")}')
  lines += ['']
 lines += ['## LaTeX', '', 'The fragment requires `booktabs` and `array`; Japanese titles are preserved through `\\jp{...}`. The preview document uses LuaLaTeX, fontspec and Droid Sans Fallback. In a two-column paper use `table*` to span the full width.', '', 'Titles are abbreviated for display only; the original titles and IDs are in `table_evidence.json`.']
 (O/'analysis.md').write_text('\n'.join(lines)+'\n')
 print('VERIFIED',[(c['dataset'],c['user_id'],{k:v['verified_frbo10'] for k,v in c['controls'].items()}) for c in cases])
if __name__=='__main__':main()
