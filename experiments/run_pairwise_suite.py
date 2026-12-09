"""Run a fixed snapshot of available checkpoints using mean-pairwise selection."""
import argparse
import json
import subprocess
import sys
from pathlib import Path


def main():
    p=argparse.ArgumentParser();p.add_argument('--manifest',required=True);a=p.parse_args()
    mp=Path(a.manifest);m=json.loads(mp.read_text());status=[]
    for job in m['jobs']:
        output=Path(job['output']);output.parent.mkdir(parents=True,exist_ok=True)
        command=[sys.executable,'experiments/knn_robustness.py' if job['kind']=='knn' else 'experiments/centroid_robustness.py',
            '--config',job['config'],'--output-dir',str(output),'--max-users','1000','--selection-score','pairwise']
        if job['kind']=='knn':command+=['--reference-dir',job['reference'],'--k','100']
        else:command+=['--device','cpu','--selection','farthest','--inference-batch-size','64']
        print('START',job['dataset'],job['label'],flush=True)
        if (output/'SUCCESS').exists():
            code=0
        else:
            with output.with_suffix('.log').open('w') as log:
                code=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT).returncode
        status.append(dict(dataset=job['dataset'],label=job['label'],exit_code=code))
        (mp.parent/'status.json').write_text(json.dumps(status,indent=2))
        print('END',job['dataset'],job['label'],'exit',code,flush=True)
        if code:sys.exit(code)
        group=[j for j in m['jobs'] if j['dataset']==job['dataset']]
        if all((Path(j['output'])/'SUCCESS').exists() for j in group):
            subprocess.run([sys.executable,'experiments/report_pairwise_suite.py','--manifest',str(mp),'--dataset',job['dataset']],check=True)
    (mp.parent/'SUCCESS').write_text('All snapshot models completed\n')


if __name__=='__main__':main()
