"""Run a fixed snapshot of available checkpoints using centroid selection for all eligible users."""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path


def main():
    p=argparse.ArgumentParser();p.add_argument('--manifest',required=True);a=p.parse_args()
    mp=Path(a.manifest);m=json.loads(mp.read_text());status=[]
    for job in m['jobs']:
        output=Path(job['output']);output.parent.mkdir(parents=True,exist_ok=True)
        command=[sys.executable,'experiments/knn_robustness.py' if job['kind']=='knn' else 'experiments/centroid_robustness.py',
            '--config',job['config'],'--output-dir',str(output),'--all-users','--selection-score','centroid']
        if job['kind']=='knn':command+=['--reference-dir',job['reference'],'--k','100']
        else:command+=['--device','cuda','--selection','farthest','--inference-batch-size','64']
        print('START',job['dataset'],job['label'],flush=True)
        if job.get('external_pid'):
            proc_path=Path('/proc')/str(job['external_pid'])
            while proc_path.exists() and not (output/'SUCCESS').exists():
                try:
                    if proc_path.joinpath('stat').read_text().split(') ',1)[1].startswith('Z'):
                        break
                except FileNotFoundError:
                    break
                time.sleep(10)
            if not (output/'SUCCESS').exists():
                raise RuntimeError(f'External job failed or stopped: {output}; inspect its log')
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
            subprocess.run([sys.executable,'experiments/report_centroid_all_users.py','--manifest',str(mp),'--dataset',job['dataset']],check=True)
    report=Path(m['report_dir'])
    combined='\n\n'.join((report/f'{d}_all_intensities.md').read_text() for d in ['lastfm1k','movielens10m','yandex'])
    (report/'centroid_all_users_all_datasets.md').write_text(combined)
    (mp.parent/'SUCCESS').write_text('All snapshot models completed\n')


if __name__=='__main__':main()
