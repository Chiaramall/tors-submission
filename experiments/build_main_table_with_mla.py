"""Table 1 (FRBO@10 / nDCG@10, 5% and 30%) from ndcg_05_30 plus SASRecMLA; bold/underline on unrounded column maxima."""
import pandas as pd
from pathlib import Path
R=Path('results')
a=pd.read_csv(R/'catalog_injection/ndcg_05_30/aggregate.csv')
parts=[a]
for ds in ['lastfm1k','movielens10m','yandex']:
    p=R/f'mla_robustness/ndcg_{ds}/aggregate.csv'
    if p.exists():parts.append(pd.read_csv(p))
p=R/'mla_robustness/ndcg_yandex_baselines/aggregate.csv'
if p.exists():parts.append(pd.read_csv(p))
a=pd.concat(parts);a['model']=a.model.replace({'SASRECMLA':'SASRecMLA'})
order=['BERT4Rec','BSARec','DuoRec','CL4SRec','GRU4Rec','LightSANs','SASRec','eSASRec','gSASRec','SASRecMLA']
names={'lastfm1k':'LastFM-1K','movielens10m':'ML-10M','yandex':'Yandex'}
def cells(df,ds,m):
    out={'N0':None}
    r=df[(df.dataset==ds)&(df.model==m)]
    if r.empty:return None
    out['N0']=r.original_ndcg10.iloc[0]
    for d in ['recent','middle','old']:
        for i,t in [(.05,5),(.3,30)]:
            x=r[(r.destination==d)&(r.intensity==i)].iloc[0]
            out[f'{d}F{t}']=x.frbo10;out[f'{d}N{t}']=x.ndcg10
    return out
keys=['N0']+[f'{d}{k}' for d in ['recent','middle','old'] for k in ['F5','F30','N5','N30']]
L=[]
for ds in ['lastfm1k','movielens10m','yandex']:
    rows={m:cells(a,ds,m) for m in order};rows={m:v for m,v in rows.items() if v}
    mx={k:max(v[k] for v in rows.values()) for k in keys}
    def fmt(m,k):
        v=rows[m][k];isF='F' in k
        s=(f'{v:.2f}' if isF else f'{v:.3f}')
        s=s.lstrip('0') if s.startswith('0.') else s
        if v==mx[k]:s=(r'\textbf{'+s+'}') if isF else (r'\underline{'+s+'}')
        return s
    n=len(order);L.append(rf'\multirow{{{n}}}{{*}}{{{names[ds]}}}')
    for m in order:
        if m=='SASRecMLA':L.append(r'\cmidrule(l){2-15}')
        if m not in rows:
            L.append(r'& \textbf{SASRecMLA} & \tbd'+r'& \tbd'*12+r' \\');continue
        c=[fmt(m,k) for k in keys];name=r'\textbf{SASRecMLA}' if m=='SASRecMLA' else m
        L.append(f'& {name} & {c[0]}\n& '+' & '.join(c[1:5])+'\n& '+' & '.join(c[5:9])+'\n& '+' & '.join(c[9:13])+r' \\'+'\n')
    L.append(r'\midrule' if ds!='yandex' else '')
Path('results/mla_robustness/main_results_table_with_mla.tex').write_text('\n'.join(L))
print('\n'.join(L))
