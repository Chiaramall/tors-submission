"""Run all three catalog perturbation datasets and maintain a partial/full report."""
import argparse,csv,json,os,subprocess,sys
from datetime import datetime,timezone
from pathlib import Path
DATASETS=['lastfm1k','movielens10m','yandex']
MODELS=['SASRec','BERT4Rec','gSASRec','GRU4Rec','LightSANs','DuoRec','CL4SRec','eSASRec','BSARec']
CONFIG=Path('config/baselines')
def report(root):
    records=[];status=[]
    for dataset in DATASETS:
        for name in MODELS:
            f=root/dataset/name
            training=Path('results/baselines/training')/dataset/name
            state='complete' if (f/'SUCCESS').exists() else 'error' if (f/'ERROR.json').exists() else 'checkpoint_unavailable' if (f/'BLOCKED.json').exists() or not (training/'SUCCESS').exists() else 'pending_or_running'
            status.append(dict(dataset=dataset,model=name,status=state))
            if state=='complete':
                values=json.loads((f/'aggregate.json').read_text());assert len(values)==12
                assert len({(r['destination'],r['intensity']) for r in values})==12
                records.extend(dict(dataset=dataset,**r) for r in values)
    (root/'status.json').write_text(json.dumps(status,indent=2))
    if records:
        with (root/'aggregate_frbo10.csv').open('w') as h:
            w=csv.DictWriter(h,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
    n=sum(s['status']=='complete' for s in status)
    lines=[f'# New catalog items — FRBO@10 ({n}/27 models completed)', '',
           'p=0.9; baseline hit@20 filter; intensities 5%, 10%, 20%, 30%. Centroid over the distinct items of the full training split; new catalog items exclude the whole training history. The farthest occurrences are removed from the window as in the relocation protocol, then the new block is reinserted at the beginning/middle/end. The mask remains the original training history in all conditions.', '',
           'New items are ordered by decreasing distance, so a larger block can change which item is inserted last. FRBO is ranking similarity, not accuracy. Models can have different cohorts and selected items.', '']
    for dataset in DATASETS:
        lines += [f'## {dataset}', '', '| Model | Position | 5% | 10% | 20% | 30% | Users |', '| --- | --- | --- | --- | --- | --- | --- |']
        for name in MODELS:
            rs=[r for r in records if r['dataset']==dataset and r['model']==name]
            if not rs:
                st=next(s['status'] for s in status if s['dataset']==dataset and s['model']==name)
                lines.append(f'| {name} | {st} | — | — | — | — | — |');continue
            for dest in ['old','middle','recent']:
                a=sorted([r for r in rs if r['destination']==dest],key=lambda r:r['intensity'])
                vals=['NA' if r['frbo10'] is None else f'{r["frbo10"]:.4f}' for r in a]
                lines.append('| '+' | '.join([name,dest,*vals,str(a[0]['n_users'])])+' |')
    (root/'FRBO10.md').write_text('\n'.join(lines)+'\n')
    if n==27:(root/'SUCCESS').write_text('27 model/dataset evaluations complete\n')
    return status

def main():
    p=argparse.ArgumentParser();p.add_argument('--output-dir',required=True);p.add_argument('--report-only',action='store_true');a=p.parse_args()
    root=Path(a.output_dir);root.mkdir(parents=True,exist_ok=True)
    if a.report_only:report(root);return
    (root/'runner.pid').write_text(str(os.getpid()))
    (root/'manifest.json').write_text(json.dumps(dict(started=datetime.now(timezone.utc).isoformat(),datasets=DATASETS,models=MODELS,python=sys.executable),indent=2))
    report(root)
    for dataset in DATASETS:
        command=[sys.executable,'-u','experiments/catalog_robustness.py','--config',str(CONFIG/f'{dataset}_eval.yml'),'--output-dir',str(root/dataset),'--batch-size','64']
        print('START',dataset,flush=True)
        with (root/f'{dataset}.log').open('a') as log:
            child=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT)
            (root/'active_job.json').write_text(json.dumps(dict(dataset=dataset,pid=child.pid,command=command),indent=2))
            while True:
                try:code=child.wait(timeout=30);break
                except subprocess.TimeoutExpired:report(root)
        print('END',dataset,'exit',code,flush=True)
        report(root)
    (root/'FINISHED.json').write_text(json.dumps(dict(status=report(root),finished=datetime.now(timezone.utc).isoformat()),indent=2))
if __name__=='__main__':main()
