"""Fixed-budget SASRec training; epoch checkpoints and reproducible sample order."""
import argparse
import json
import os
import sys
import time
from pathlib import Path
import torch
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
os.environ.setdefault('MPLCONFIGDIR','/tmp/matplotlib')
os.environ.setdefault('XDG_CACHE_HOME','/tmp')


def main():
    from warprec.common import initialize_datasets,standard_optimizer
    from warprec.data.reader import ReaderFactory
    from warprec.utils.callback import WarpRecCallback
    from warprec.utils.config import load_train_configuration
    from warprec.utils.registry import model_registry
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',required=True);p.add_argument('--output-dir',required=True)
    args=p.parse_args();out=Path(args.output_dir);out.mkdir(parents=True,exist_ok=True)
    if any(out.iterdir()):raise ValueError('Training output must be empty')
    config=load_train_configuration(args.config)
    dataset,_,_=initialize_datasets(reader=ReaderFactory.get_reader(config=config),callback=WarpRecCallback(),config=config)
    params={k:(v[-1] if isinstance(v,list) else v) for k,v in dict(config.models['SASRec']).items() if k not in ('meta','optimization','early_stopping','lr_scheduler')}
    model=model_registry.get_class('SASRec')(params=params,interactions=dataset.train_set,info=dataset.info(),seed=42)
    device=config.general.device;model.to(device)
    # Use framework eager loader: zero-based items, padding=n_items.
    loader=model.get_dataloader(interactions=dataset.train_set,sessions=dataset.train_session,low_memory=False)
    generator=torch.Generator().manual_seed(42)
    loader=torch.utils.data.DataLoader(loader.dataset,batch_size=params['batch_size'],shuffle=True,generator=generator)
    if not len(loader):raise ValueError('No training samples')
    optimizer=standard_optimizer(model)
    user_map,item_map=dataset.get_inverse_mappings()
    (out/'params.json').write_text(json.dumps(params,indent=2))
    (out/'mappings.json').write_text(json.dumps(dict(users=user_map,items=item_map),default=str))
    print(f'Training samples={len(loader.dataset)}, batches/epoch={len(loader)}, epochs={params["epochs"]}',flush=True)
    losses=[];model.train()
    for epoch in range(params['epochs']):
        start=time.time();loss_sum=0.;count=0
        for step,batch in enumerate(loader,1):
            batch=[x.to(device) for x in batch]
            if epoch==0 and step==1:
                seq,lengths,pos,neg=batch
                valid=torch.arange(seq.shape[1],device=device)[None,:]<lengths[:,None]
                assert torch.all((seq[valid]>=0)&(seq[valid]<model.n_items))
                assert torch.all(seq[~valid]==model.n_items)
                assert torch.all((pos>=0)&(pos<model.n_items)) and torch.all((neg>=0)&(neg<model.n_items))
            optimizer.zero_grad(set_to_none=True)
            loss=model.train_step(batch,epoch)
            if not torch.isfinite(loss):raise ValueError(f'Nonfinite loss epoch {epoch+1} step {step}')
            loss.backward();optimizer.step()
            size=len(batch[0]);loss_sum+=loss.item()*size;count+=size
            if step==1 or step%250==0:
                print(f'epoch={epoch+1}/{params["epochs"]} batch={step}/{len(loader)} loss={loss_sum/count:.6f} elapsed={time.time()-start:.1f}s',flush=True)
        losses.append(dict(epoch=epoch+1,mean_loss=loss_sum/count,elapsed_sec=time.time()-start))
        checkpoint=dict(model_state=model.state_dict(),params=params,info=dataset.info(),epoch=epoch+1,
            optimizer_state=optimizer.state_dict(),torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),
            loader_rng=generator.get_state(),numpy_rng=np.random.get_state())
        # Atomic overwrite: always retain the last COMPLETE epoch.
        temporary=out/'checkpoint.tmp';torch.save(checkpoint,temporary);temporary.replace(out/'checkpoint.pt')
        (out/'training_log.json').write_text(json.dumps(losses,indent=2))
        print(f'EPOCH_COMPLETE {epoch+1} loss={loss_sum/count:.6f}',flush=True)
    (out/'SUCCESS').write_text('All requested epochs completed\n')


if __name__=='__main__':main()
