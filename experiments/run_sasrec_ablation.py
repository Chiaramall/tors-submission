"""Resume a manifest using completed checkpoints; optionally await an existing trainer."""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',required=True);p.add_argument('--wait-pid',type=int)
    args=p.parse_args();mp=Path(args.manifest);manifest=json.loads(mp.read_text())
    if args.wait_pid:
        proc=Path(f'/proc/{args.wait_pid}/cmdline')
        while proc.exists():
            command=proc.read_bytes()
            if b'experiments/train_sasrec_ablation.py' not in command:break
            print(f'Waiting for existing trainer {args.wait_pid}',flush=True);time.sleep(30)
    status=[]
    for job in manifest['jobs']:
        directory=Path(job['output_dir']);directory.mkdir(parents=True,exist_ok=True)
        checkpoint=directory/'checkpoint';evaluation=directory/'robustness'
        print('START',job['dataset'],job['variant'],flush=True)
        code=0
        if not (checkpoint/'SUCCESS').exists():
            if checkpoint.exists() and any(checkpoint.iterdir()):
                raise RuntimeError(f'Incomplete checkpoint requires explicit recovery: {checkpoint}')
            with (directory/'training.log').open('a') as log:
                code=subprocess.run([sys.executable,'experiments/train_sasrec_ablation.py','--config',job['train_config'],
                    '--output-dir',str(checkpoint)],stdout=log,stderr=subprocess.STDOUT).returncode
        if code==0 and not (evaluation/'SUCCESS').exists():
            with (directory/'robustness.log').open('a') as log:
                code=subprocess.run([sys.executable,'experiments/centroid_robustness.py','--config',job['eval_config'],
                    '--models','SASRec','--selection','farthest','--max-users','1000','--seed','42',
                    '--device','cuda','--output-dir',str(evaluation)],stdout=log,stderr=subprocess.STDOUT).returncode
        status.append(dict(dataset=job['dataset'],variant=job['variant'],exit_code=code))
        Path(manifest['status_file']).write_text(json.dumps(status,indent=2))
        print('END',job['dataset'],job['variant'],'exit',code,flush=True)
        if code:sys.exit(code)
        group=[j for j in manifest['jobs'] if j['dataset']==job['dataset']]
        if all((Path(j['output_dir'])/'robustness'/'SUCCESS').exists() for j in group):
            subprocess.run([sys.executable,'experiments/report_ablation_knn.py','--run-dir',str(mp.parent),
                '--dataset',job['dataset'],'--family','sasrec'],check=True)
    Path(manifest['success_file']).write_text(f'{len(status)} training/evaluation jobs complete\n')


if __name__=='__main__':main()
