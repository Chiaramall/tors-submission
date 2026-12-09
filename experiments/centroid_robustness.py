"""Test-time deletion and adjacent swaps guided by ascending centroid distances."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def perturb_ranked(sequence, ascending_positions, perturbation, intensity, selection):
    """Select occurrences by centroid rank, preserving original chronology.

    Intensity is the target fraction of affected positions, for BOTH operations.
    Swaps are disjoint adjacent unequal pairs, each affecting two positions.
    """
    n = len(sequence)
    if sorted(ascending_positions) != list(range(n)):
        raise ValueError("Ranking must be a permutation of sequence positions")
    if not 0 < intensity < 1 or selection not in ("nearest", "farthest"):
        raise ValueError("Invalid intensity or selection")
    order = list(ascending_positions)
    if selection == "farthest":
        order.reverse()
    if n < 2:
        return list(sequence), [], 0
    target = min(n - 1, max(1, int(np.floor(intensity * n + 0.5))))
    if perturbation in ('injection','injection_recent','injection_middle','injection_old'):
        selected = sorted(order[:target])
        chosen = set(selected)
        remaining = [item for i,item in enumerate(sequence) if i not in chosen]
        block = [sequence[i] for i in selected]
        insertion = (0 if perturbation=='injection_old' else len(remaining)//2
                     if perturbation=='injection_middle' else len(remaining))
        return remaining[:insertion]+block+remaining[insertion:], selected, target
    if perturbation == "delete":
        selected = order[:target]
        chosen = set(selected)
        return [item for i, item in enumerate(sequence) if i not in chosen], selected, target
    if perturbation != "swap":
        raise ValueError(perturbation)
    target_pairs = min(n // 2, max(1, int(np.floor(intensity * n / 2 + 0.5))))
    result, used, pairs = list(sequence), set(), []
    priority = {position: rank for rank, position in enumerate(order)}
    for i in order:
        if i in used:
            continue
        neighbors = [j for j in (i - 1, i + 1)
                     if 0 <= j < n and j not in used and sequence[i] != sequence[j]]
        if not neighbors:
            continue
        # Prefer the neighbor that is also high in the selected distance ranking.
        j = min(neighbors, key=lambda j: (priority[j], j))
        result[i], result[j] = result[j], result[i]
        used.update((i, j))
        pairs.append([i, j])
        if len(pairs) == target_pairs:
            break
    return result, pairs, 2 * target_pairs


def rank_biased_overlap(first, second, p=0.9):
    """Extrapolated RBO for equal-length, nonempty rankings without duplicates.

    Webber et al. (2010), Eq. 23: (1-p) sum_d A_d p**(d-1) + A_k p**k.
    Input order is the returned recommendation order (ties already resolved).
    """
    if not 0 < p < 1:
        raise ValueError("RBO persistence p must lie in (0, 1)")
    if not first or len(first) != len(second):
        raise ValueError("RBO requires nonempty rankings of equal length")
    if len(set(first)) != len(first) or len(set(second)) != len(second):
        raise ValueError("RBO rankings must contain unique items")
    seen_first, seen_second = set(), set()
    score = 0.0
    for depth, (a, b) in enumerate(zip(first, second), start=1):
        seen_first.add(a)
        seen_second.add(b)
        agreement = len(seen_first & seen_second) / depth
        score += (1 - p) * agreement * p ** (depth - 1)
    return min(1.0, max(0.0, score + agreement * p ** len(first)))


def run(args):
    import pandas as pd
    import torch
    from deletion_robustness import (batched, choose_users, get_train_histories,
        load_model, recommend_batch, topk_stability, resolve_checkpoint)
    from embedding_distances import extract_embeddings, distance_matrix
    from pairwise_selection import mean_pairwise_scores
    from warprec.common import initialize_datasets
    from warprec.data.reader import ReaderFactory
    from warprec.utils.callback import WarpRecCallback
    from warprec.utils.config import load_train_configuration

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError(f"Output must be empty: {output}")
    config = load_train_configuration(args.config)
    names = args.models or list(config.models)
    dataset, _, _ = initialize_datasets(reader=ReaderFactory.get_reader(config=config),
        callback=WarpRecCallback(), config=config)
    histories = get_train_histories(dataset.train_session)
    eval_sparse = dataset.eval_set.get_sparse().tocsr()
    users = choose_users(histories, eval_sparse, 2, None if args.all_users else args.max_users, args.seed, True)
    if not users:
        raise ValueError("No eligible test users")
    user_map, item_map = dataset.get_inverse_mappings()
    pd.DataFrame([dict(user_idx=u, user_id=user_map[u]) for u in users]).to_csv(output/'users.csv', index=False)
    positives = {u: set(eval_sparse.indices[eval_sparse.indptr[u]:eval_sparse.indptr[u+1]]) for u in users}
    metadata = dict(vars(args), actual_users=len(users), models=names,
        centroid="mean of distinct items in full training history, independently per model",
        ranking="ascending distance; selection applies to visible occurrences only",
        selection_score_definition=('mean Euclidean distance to all OTHER distinct full-training-profile items' if args.selection_score=='pairwise' else 'distance to full-profile centroid'),
        baseline="original chronological visible history; no reordering before inference",
        swap="disjoint adjacent unequal pairs; intensity targets fraction of affected positions",
        deletion="remove selected occurrences, retain at least one; no refill from older history",
        mask_seen="original full training history in every condition",
        rank_similarity="RBO_EXT on returned top-k rankings, Webber et al. 2010 Eq. 23",
        checkpoints={n:str(resolve_checkpoint(config.models[n]['meta']['load_from'])) for n in names})
    (output/'metadata.json').write_text(json.dumps(metadata, indent=2))
    device = torch.device(args.device)
    all_aggregates = []
    for name in names:
        print(f"START {name}: {len(users)} test users", flush=True)
        model = load_model(name, dict(config.models[name]), dataset, device, strict=True)
        sequences = {u:list(histories[u][-model.max_seq_len:]) for u in users}
        rankings = {}
        with (output/f'{name}_ascending_items.csv').open('w', newline='') as handle:
            writer = csv.writer(handle)
            writer.writerow(['user_idx','user_id','rank','visible_position','item_idx','item_id',('pairwise_mean_distance' if args.selection_score=='pairwise' else 'centroid_distance')])
            for u in users:
                ids = sorted(set(int(i) for i in histories[u]))
                embeddings = extract_embeddings(model, ids, device)
                seq = sequences[u]
                if args.selection_score=='pairwise':
                    candidates=sorted(set(seq))
                    index={item:i for i,item in enumerate(ids)}
                    distances=mean_pairwise_scores(embeddings,[index[item] for item in candidates])
                    lookup=dict(zip(candidates,distances))
                else:
                    centroid = embeddings.mean(axis=0)
                    distances = distance_matrix(embeddings, centroid[None, :], args.metric)[:, 0]
                    lookup = dict(zip(ids, distances))
                rankings[u] = sorted(range(len(seq)), key=lambda p:(lookup[seq[p]], seq[p], p))
                for rank,p in enumerate(rankings[u], 1):
                    writer.writerow([u,user_map[u],rank,p,seq[p],item_map[seq[p]],lookup[seq[p]]])
        def recommend(batch, seqs):
            return recommend_batch(model, batch, seqs, [histories[u] for u in batch], positives,
                                   args.top_k, device, compute_metrics=not getattr(args,'rbo_only',False))
        original = {}
        for batch in batched(users, args.inference_batch_size):
            original.update(zip(batch,recommend(batch,[sequences[u] for u in batch])))
        evaluation_users = users
        if getattr(args,'hit_only',False):
            filter_k=getattr(args,'filter_top_k',args.top_k)
            filter_lists={u:original[u].top_items for u in users}
            if filter_k != args.top_k:
                filter_lists={}
                for batch in batched(users,args.inference_batch_size):
                    results=recommend_batch(model,batch,[sequences[u] for u in batch],
                        [histories[u] for u in batch],positives,filter_k,device,compute_metrics=False)
                    filter_lists.update((u,result.top_items) for u,result in zip(batch,results))
            evaluation_users = [u for u in users if set(filter_lists[u]) & positives[u]]
            selected_users=set(evaluation_users)
            pd.DataFrame([dict(user_idx=u,user_id=user_map[u],
                hits=len(set(filter_lists[u])&positives[u]),selected=u in selected_users,
                filter_top_k=filter_k,filter_top_items=json.dumps(filter_lists[u]),
                hits_at10=len(set(original[u].top_items[:10])&positives[u]),
                original_ndcg=original[u].ndcg,original_recall=original[u].recall,
                original_top_items=json.dumps(original[u].top_items)) for u in users]).to_csv(output/f'{name}_cohort.csv',index=False)
            print(f'COHORT {name}: {len(evaluation_users)}/{len(users)} original top-{filter_k} hit users',flush=True)
            if not evaluation_users:
                print(f'EMPTY COHORT {name}',flush=True)
                del model
                continue
        records = []
        for selection in args.selection:
            for kind in getattr(args, 'perturbations', ['delete','swap']):
                for intensity in args.intensities:
                    for batch in batched(evaluation_users,args.inference_batch_size):
                        interventions = [perturb_ranked(sequences[u],rankings[u],kind,intensity,selection) for u in batch]
                        results = recommend(batch,[x[0] for x in interventions])
                        for u, result, (seq, affected, requested) in zip(batch, results, interventions):
                            clean = original[u]
                            changed = (sum(a != b for a,b in zip(sequences[u],seq)) if kind.startswith('injection') else len(affected) if kind=='delete' else 2*len(affected))
                            _,jaccard = topk_stability(clean.top_items,result.top_items,args.top_k)
                            rbo = rank_biased_overlap(clean.top_items, result.top_items, args.rbo_p)
                            records.append(dict(model=name,user_idx=u,user_id=user_map[u],selection=selection,
                                perturbation=kind,intensity=intensity,history_len=len(histories[u]),
                                visible_len=len(sequences[u]),requested_changed_count=requested,
                                changed_count=changed,actual_fraction=changed/len(sequences[u]),
                                affected_positions=json.dumps(affected),
                                selected_count=len(affected) if kind.startswith('injection') else changed,
                                original_sequence=json.dumps(sequences[u]) if kind.startswith('injection') else '',
                                perturbed_sequence=json.dumps(seq) if kind.startswith('injection') else '',
                                original_ndcg=clean.ndcg,perturbed_ndcg=result.ndcg,delta_ndcg=result.ndcg-clean.ndcg,
                                original_recall=clean.recall,perturbed_recall=result.recall,delta_recall=result.recall-clean.recall,
                                topk_rbo=rbo,topk_jaccard=jaccard,
                                original_top_items=json.dumps(clean.top_items),
                                perturbed_top_items=json.dumps(result.top_items)))
                    print(f"{name}: {selection} {kind} {intensity:.0%} complete", flush=True)
                    # Persist each condition so completed work survives a later failure.
                    frame = pd.DataFrame(records)
                    frame.to_csv(output/f'{name}_per_user.csv',index=False)
        numeric = ['original_ndcg','perturbed_ndcg','delta_ndcg','original_recall','perturbed_recall',
                   'delta_recall','topk_rbo','topk_jaccard','actual_fraction','changed_count','requested_changed_count']
        aggregate = frame.groupby(['model','selection','perturbation','intensity'],as_index=False).agg(
            n_users=('user_idx','nunique'),**{c:(c,'mean') for c in numeric})
        all_aggregates.append(aggregate)
        pd.concat(all_aggregates,ignore_index=True).to_csv(output/'aggregate.csv',index=False)
        del model
        if device.type=='cuda':
            torch.cuda.empty_cache()
        print(f"END {name}",flush=True)
    (output/'SUCCESS').write_text('All requested models completed\n')


def parse_args():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',required=True)
    p.add_argument('--output-dir',required=True)
    p.add_argument('--models',nargs='+')
    p.add_argument('--selection',choices=['nearest','farthest'],nargs='+',default=['farthest'])
    p.add_argument('--intensities',type=float,nargs='+',default=[.05,.1,.2,.3])
    p.add_argument('--max-users',type=int,default=1000)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--top-k',type=int,default=10)
    p.add_argument('--rbo-p',type=float,default=0.9)
    p.add_argument('--inference-batch-size',type=int,default=128)
    p.add_argument('--metric',choices=['euclidean','cosine'],default='euclidean')
    p.add_argument('--perturbations',nargs='+',choices=['delete','swap','injection','injection_recent','injection_middle','injection_old'],default=['delete','swap'])
    p.add_argument('--rbo-only',action='store_true')
    p.add_argument('--filter-top-k',type=int,default=10)
    p.add_argument('--hit-only',action='store_true',help='Keep model-specific users with at least one original top-k hit')
    p.add_argument('--all-users',action='store_true',help='Evaluate every eligible test user without sampling')
    p.add_argument('--selection-score',choices=['centroid','pairwise'],default='centroid')
    p.add_argument('--device',default='cpu')
    args=p.parse_args()
    if args.selection_score=='pairwise' and args.metric!='euclidean': p.error('Pairwise selection uses Euclidean distance')
    if not 0 < args.rbo_p < 1: p.error('--rbo-p must lie in (0,1)')
    if any(not 0<i<1 for i in args.intensities): p.error('Intensities must lie in (0,1)')
    if min(args.max_users,args.top_k,args.inference_batch_size)<1: p.error('Counts must be positive')
    return args


if __name__=='__main__':
    run(parse_args())
