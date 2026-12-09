"""Item/User cosine KNN under centroid-guided deletion and adjacent swaps."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse
from profile_knn import ProfileKNN
from pairwise_selection import mean_pairwise_scores
from centroid_robustness import perturb_ranked,rank_biased_overlap


def run(args):
    from deletion_robustness import get_train_histories,choose_users,ranking_metrics,batched
    from warprec.common import initialize_datasets
    from warprec.data.reader import ReaderFactory
    from warprec.utils.callback import WarpRecCallback
    from warprec.utils.config import load_train_configuration
    out=Path(args.output_dir);out.mkdir(parents=True,exist_ok=True)
    if any(out.iterdir()):raise ValueError('Output directory must be empty')
    config=load_train_configuration(args.config)
    dataset,_,_=initialize_datasets(reader=ReaderFactory.get_reader(config=config),callback=WarpRecCallback(),config=config)
    histories=get_train_histories(dataset.train_session);evaluation=dataset.eval_set.get_sparse().tocsr()
    users=choose_users(histories,evaluation,2,None if args.all_users else args.max_users,42,True)
    user_map,item_map=dataset.get_inverse_mappings()
    sequences={u:list(histories[u][-20:]) for u in users}
    positives={u:set(evaluation.indices[evaluation.indptr[u]:evaluation.indptr[u+1]]) for u in users}
    knn=ProfileKNN(dataset.train_set.get_sparse(),k=args.k)
    sparse.save_npz(out/'training_reference.npz',knn.train)
    (out/'mappings.json').write_text(json.dumps(dict(users=user_map,items=item_map),default=str))
    if args.reference_dir:
        reference=Path(args.reference_dir)
        assert (sparse.load_npz(reference/'training_reference.npz') != knn.train).nnz==0
        assert json.loads((reference/'metadata.json').read_text())['k']==args.k
        knn.item_similarity=sparse.load_npz(reference/'item_similarity.npz')
    else:knn.fit_item()
    sparse.save_npz(out/'item_similarity.npz',knn.item_similarity)
    pd.DataFrame([dict(user_idx=u,user_id=user_map[u]) for u in users]).to_csv(out/'users.csv',index=False)
    orders={};rankrows=[]
    for u in users:
        if args.selection_score=='pairwise':
            ids=sorted(set(histories[u]));index={item:i for i,item in enumerate(ids)}
            d=mean_pairwise_scores(knn.item_vectors[ids],[index[item] for item in sequences[u]])
            orders[u]=sorted(range(len(sequences[u])),key=lambda pos:(d[pos],sequences[u][pos],pos))
        else:orders[u],d=knn.centroid_ranking(histories[u],sequences[u])
        for rank,pos in enumerate(orders[u],1):
            rankrows.append(dict(user_idx=u,rank=rank,position=pos,item_idx=sequences[u][pos],distance=d[pos]))
    pd.DataFrame(rankrows).to_csv(out/'ascending_items.csv',index=False)
    (out/'metadata.json').write_text(json.dumps(dict(vars(args),n_users=len(users),window=20,seed=42,
        similarity='cosine; binary interactions; positive top-k neighbors; deterministic ID ties',
        representation='L2-normalized training interaction columns (item-user vectors), shared by both KNNs; not learned neural embeddings',
        centroid='mean distinct full-training-history item vectors',
        userknn='fixed reference profiles, recompute neighbors for each query, exclude self',
        itemknn='fixed row-top-k item similarity; score binary query times similarity',
        repeats='binary profiles: deleting one occurrence may not remove the item if another occurrence remains',
        swap='order-invariant models; exact score invariance asserted',rbo_p=.9),indent=2))
    def recommend(model,batch,seqs):
        scores=knn.score(model,batch,seqs);answers=[]
        for row,u in enumerate(batch):
            scores[row,list(set(histories[u]))]=-np.inf
            # Stable tie-break is essential for exactly equal KNN scores.
            available=np.flatnonzero(np.isfinite(scores[row]))
            if len(available)<10:raise ValueError('Fewer than 10 unseen candidates')
            ranked=available[np.lexsort((available,-scores[row,available]))[:10]].tolist()
            ndcg,recall=ranking_metrics(ranked,positives[u],10) if not getattr(args,'rbo_only',False) else (float('nan'),float('nan'))
            answers.append((ranked,ndcg,recall))
        return answers
    aggregates=[]
    for model in ['ItemKNN','UserKNN']:
        print('START',model,flush=True);clean={}
        for batch in batched(users,128):clean.update(zip(batch,recommend(model,batch,[sequences[u] for u in batch])))
        evaluation_users=users
        if getattr(args,'hit_only',False):
            evaluation_users=[u for u in users if set(clean[u][0]) & positives[u]]
            selected_users=set(evaluation_users)
            pd.DataFrame([dict(user_idx=u,user_id=user_map[u],hits=len(set(clean[u][0])&positives[u]),
                selected=u in selected_users,original_ndcg=clean[u][1],original_recall=clean[u][2],
                original_top_items=json.dumps(clean[u][0])) for u in users]).to_csv(out/f'{model}_cohort.csv',index=False)
            print(f'COHORT {model}: {len(evaluation_users)}/{len(users)} original top-10 hit users',flush=True)
            if not evaluation_users:continue
        records=[]
        for kind in getattr(args,'perturbations',['delete','swap']):
            for intensity in [.05,.1,.2,.3]:
                for batch in batched(evaluation_users,128):
                    changes=[perturb_ranked(sequences[u],orders[u],kind,intensity,'farthest') for u in batch]
                    perturbed=[x[0] for x in changes]
                    if kind=='swap' or kind.startswith('injection'):
                        np.testing.assert_array_equal(knn.score(model,batch,[sequences[u] for u in batch]),knn.score(model,batch,perturbed))
                    results=recommend(model,batch,perturbed)
                    for u,(top,ndcg,recall),(seq,affected,requested) in zip(batch,results,changes):
                        base,bn,br=clean[u];count=(sum(a!=b for a,b in zip(sequences[u],seq)) if kind.startswith('injection') else len(affected)*(2 if kind=='swap' else 1))
                        records.append(dict(model=model,user_idx=u,user_id=user_map[u],selection='farthest',perturbation=kind,
                            intensity=intensity,original_ndcg=bn,perturbed_ndcg=ndcg,delta_ndcg=ndcg-bn,
                            original_recall=br,perturbed_recall=recall,delta_recall=recall-br,
                            topk_rbo=rank_biased_overlap(base,top),actual_fraction=count/len(sequences[u]),
                            changed_count=count,requested_changed_count=requested,affected_positions=json.dumps(affected),
                            selected_count=len(affected) if kind.startswith('injection') else count,
                            original_sequence=json.dumps(sequences[u]) if kind.startswith('injection') else '',
                            perturbed_sequence=json.dumps(seq) if kind.startswith('injection') else '',
                            original_top_items=json.dumps(base),perturbed_top_items=json.dumps(top)))
                pd.DataFrame(records).to_csv(out/f'{model}_per_user.csv',index=False)
                print(model,kind,intensity,'complete',flush=True)
        f=pd.DataFrame(records);f.to_csv(out/f'{model}_per_user.csv',index=False)
        cols=['original_ndcg','perturbed_ndcg','delta_ndcg','original_recall','perturbed_recall','delta_recall','topk_rbo','actual_fraction']
        aggregates.append(f.groupby(['model','selection','perturbation','intensity'],as_index=False).agg(n_users=('user_idx','nunique'),**{c:(c,'mean') for c in cols}))
        pd.concat(aggregates,ignore_index=True).to_csv(out/'aggregate.csv',index=False)
    (out/'SUCCESS').write_text('Both KNN models completed\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',required=True);p.add_argument('--output-dir',required=True)
    p.add_argument('--perturbations',nargs='+',choices=['delete','swap','injection','injection_recent','injection_middle','injection_old'],default=['delete','swap'])
    p.add_argument('--rbo-only',action='store_true')
    p.add_argument('--hit-only',action='store_true')
    p.add_argument('--all-users',action='store_true',help='Evaluate every eligible test user without sampling')
    p.add_argument('--selection-score',choices=['centroid','pairwise'],default='centroid')
    p.add_argument('--reference-dir')
    p.add_argument('--k',type=int,default=100);p.add_argument('--max-users',type=int,default=1000)
    run(p.parse_args())
