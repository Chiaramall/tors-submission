"""Shared random/early/recent test-time deletion, identical inputs across models."""
import argparse
import json
from pathlib import Path
import numpy as np


def deletion_plan(sequence, condition, intensity, user, repeat, seed):
    n=len(sequence)
    if n<2 or not 0<intensity<1: raise ValueError('Invalid history or intensity')
    count=min(n-1,max(1,int(np.floor(intensity*n+.5))))
    if condition=='early': order=np.arange(n)
    elif condition=='recent': order=np.arange(n-1,-1,-1)
    elif condition=='random':
        # No model or intensity in the seed: shared and nested selections.
        order=np.random.default_rng(np.random.SeedSequence([seed,int(user),repeat])).permutation(n)
    else: raise ValueError(condition)
    removed=sorted(int(i) for i in order[:count]);chosen=set(removed)
    return [item for pos,item in enumerate(sequence) if pos not in chosen],removed


def run(args):
    import pandas as pd
    import torch
    from deletion_robustness import (load_model,get_train_histories,choose_users,batched,
        recommend_batch,resolve_checkpoint)
    from centroid_robustness import rank_biased_overlap
    from warprec.common import initialize_datasets
    from warprec.data.reader import ReaderFactory
    from warprec.utils.callback import WarpRecCallback
    from warprec.utils.config import load_train_configuration
    out=Path(args.output_dir);out.mkdir(parents=True,exist_ok=True)
    if any(out.iterdir()): raise ValueError('Output directory must be empty')
    config=load_train_configuration(args.config)
    dataset,_,_=initialize_datasets(reader=ReaderFactory.get_reader(config=config),callback=WarpRecCallback(),config=config)
    histories=get_train_histories(dataset.train_session)
    sparse=dataset.eval_set.get_sparse().tocsr()
    users=choose_users(histories,sparse,2,1000,args.seed,True)
    user_map,_=dataset.get_inverse_mappings()
    seqs={u:list(histories[u][-args.window:]) for u in users}
    positives={u:set(sparse.indices[sparse.indptr[u]:sparse.indptr[u+1]]) for u in users}
    pd.DataFrame([dict(user_idx=u,user_id=user_map[u]) for u in users]).to_csv(out/'users.csv',index=False)
    conditions=[(condition,alpha,r) for condition in ['random','early','recent']
                for alpha in [.05,.1,.2,.3]
                for r in range(args.random_repeats if condition=='random' else 1)]
    plans={};audit=[]
    for condition,alpha,r in conditions:
        for u in users:
            seq,removed=deletion_plan(seqs[u],condition,alpha,u,r,args.seed)
            plans[(condition,alpha,r,u)]=(seq,removed)
            audit.append(dict(user_idx=u,condition=condition,intensity=alpha,repeat=r,
                original_sequence=json.dumps(seqs[u]),affected_positions=json.dumps(removed),perturbed_sequence=json.dumps(seq)))
    pd.DataFrame(audit).to_csv(out/'shared_interventions.csv',index=False)
    metadata=dict(vars(args),n_users=len(users),models=list(config.models),
        protocol='identical original sequences and precomputed deletions for every model; no refill',
        early_recent='positions within the last common-window training interactions, not full-history beginning',
        random='uniform positions without replacement; same seed/user/repeat across models; nested across intensities',
        mask='original complete training history in all conditions',
        checkpoints={n:str(resolve_checkpoint(m['meta']['load_from'])) for n,m in config.models.items()})
    (out/'metadata.json').write_text(json.dumps(metadata,indent=2))
    device=torch.device(args.device);aggregates=[]
    for name,mc in config.models.items():
        print('START',name,flush=True)
        model=load_model(name,dict(mc),dataset,device,strict=True)
        # Enforce identical effective window and compatibility with guided run.
        if model.max_seq_len!=args.window: raise ValueError(f'{name}: actual window {model.max_seq_len} != {args.window}')
        def recommend(batch,sequences):
            return recommend_batch(model,batch,sequences,[histories[u] for u in batch],positives,10,device)
        clean={}
        for batch in batched(users,128): clean.update(zip(batch,recommend(batch,[seqs[u] for u in batch])))
        records=[]
        for condition,alpha,r in conditions:
            for batch in batched(users,128):
                interventions=[plans[(condition,alpha,r,u)] for u in batch]
                predicted=recommend(batch,[x[0] for x in interventions])
                for u,pred,(seq,removed) in zip(batch,predicted,interventions):
                    base=clean[u]
                    records.append(dict(model=name,user_idx=u,user_id=user_map[u],condition=condition,
                        intensity=alpha,repeat=r,changed_count=len(removed),actual_fraction=len(removed)/len(seqs[u]),
                        affected_positions=json.dumps(removed),original_ndcg=base.ndcg,perturbed_ndcg=pred.ndcg,
                        delta_ndcg=pred.ndcg-base.ndcg,original_recall=base.recall,perturbed_recall=pred.recall,
                        delta_recall=pred.recall-base.recall,topk_rbo=rank_biased_overlap(base.top_items,pred.top_items,.9)))
            print(name,condition,alpha,'repeat',r,'complete',flush=True)
        raw=pd.DataFrame(records);raw.to_csv(out/f'{name}_per_repeat.csv',index=False)
        metrics=['original_ndcg','perturbed_ndcg','delta_ndcg','original_recall','perturbed_recall','delta_recall',
                 'topk_rbo','changed_count','actual_fraction']
        # Statistical unit = user, not user x random repeat.
        per_user=raw.groupby(['model','user_idx','user_id','condition','intensity'],as_index=False).agg(
            n_repeats=('repeat','nunique'),**{m:(m,'mean') for m in metrics})
        per_user.to_csv(out/f'{name}_per_user.csv',index=False)
        aggregates.append(per_user.groupby(['model','condition','intensity'],as_index=False).agg(
            n_users=('user_idx','nunique'),**{m:(m,'mean') for m in metrics}))
        pd.concat(aggregates,ignore_index=True).to_csv(out/'aggregate.csv',index=False)
        del model;torch.cuda.empty_cache()
        print('END',name,flush=True)
    (out/'SUCCESS').write_text('All models completed\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',required=True);p.add_argument('--output-dir',required=True)
    p.add_argument('--window',type=int,default=20);p.add_argument('--random-repeats',type=int,default=5)
    p.add_argument('--seed',type=int,default=42);p.add_argument('--device',default='cuda')
    args=p.parse_args()
    if args.window<2 or args.random_repeats<1: p.error('Invalid window/repeats')
    run(args)
