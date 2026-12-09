"""Rank training-profile items by embedding distances, separately per checkpoint."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def profile_geometry(embeddings, metric="euclidean", block_size=256):
    """Return centroid, item-centroid distances and mean distance to OTHER items.

    Pairwise computation is blocked: memory is O(block_size * profile_size).
    Cosine distance for zero vectors is undefined and rejected explicitly.
    """
    x = np.asarray(embeddings, dtype=np.float64)
    if x.ndim != 2 or not len(x) or not x.shape[1] or not np.isfinite(x).all():
        raise ValueError("Expected a nonempty finite embedding matrix")
    if metric not in ("euclidean", "cosine") or block_size < 1:
        raise ValueError("Invalid metric or block size")
    centroid = x.mean(axis=0)
    distances = distance_matrix(x, centroid[None, :], metric)[:, 0]
    pair_means = np.zeros(len(x))
    for start, block in pairwise_blocks(x, metric, block_size):
        if len(x) > 1:
            pair_means[start:start + len(block)] = block.sum(axis=1) / (len(x) - 1)
    return centroid, distances, pair_means


def distance_matrix(x, y, metric):
    if metric == "cosine":
        nx, ny = np.linalg.norm(x, axis=1), np.linalg.norm(y, axis=1)
        if np.any(nx <= 1e-12) or np.any(ny <= 1e-12):
            raise ValueError("Cosine distance undefined for a zero embedding/centroid; use euclidean")
        return np.clip(1 - (x / nx[:, None]) @ (y / ny[:, None]).T, 0, 2)
    # Compiled implementation avoids a Python loop for long full-history profiles.
    from scipy.spatial.distance import cdist
    return cdist(x, y, metric="euclidean")


def pairwise_blocks(x, metric, block_size):
    for start in range(0, len(x), block_size):
        block = distance_matrix(x[start:start + block_size], x, metric)
        block[np.arange(len(block)), start + np.arange(len(block))] = 0
        yield start, block


def normalize_distances(values):
    """Divide by profile mean: invariant to uniform scaling of embeddings."""
    mean = float(np.mean(values))
    return values / mean if mean > 0 else np.zeros_like(values)


def extract_embeddings(model, item_ids, device):
    import torch

    layer = getattr(model, "item_embedding", None)
    if layer is None:
        layer = getattr(model, "item_codes_layer", None)
    if layer is None:
        raise TypeError(f"{type(model).__name__}: no supported input item embedding layer")
    with torch.inference_mode():
        vectors = layer(torch.tensor(item_ids, dtype=torch.long, device=device))
    return vectors.detach().cpu().numpy().astype(np.float64)


def run(args):
    # Lazy imports keep geometry tests and --help independent of WarpRec.
    import torch
    import pandas as pd
    from deletion_robustness import get_train_histories, load_model, resolve_checkpoint
    from warprec.common import initialize_datasets
    from warprec.data.reader import ReaderFactory
    from warprec.utils.callback import WarpRecCallback
    from warprec.utils.config import load_train_configuration

    config = load_train_configuration(args.config)
    names = args.models or list(config.models)
    if len(names) != len(set(names)):
        raise ValueError("Duplicate models are not allowed")
    for name in names:
        if name not in config.models:
            raise ValueError(f"Unknown model: {name}")
        path = resolve_checkpoint(config.models[name].get("meta", {}).get("load_from"))
        if path is None or not path.is_file():
            raise FileNotFoundError(f"{name}: missing checkpoint {path}")
    dataset, _, _ = initialize_datasets(
        reader=ReaderFactory.get_reader(config=config), callback=WarpRecCallback(), config=config)
    histories = get_train_histories(dataset.train_session)
    user_map, item_map = dataset.get_inverse_mappings()
    # Identical histories across models; no model-specific window or held-out items.
    profiles = {}
    for user, history in sorted(histories.items()):
        history = list(history)
        if args.history_limit:
            history = history[-args.history_limit:]
        items = sorted(set(int(i) for i in history))
        if len(items) >= 2 and (not args.users or user in args.users):
            profiles[int(user)] = items
    if args.max_users and len(profiles) > args.max_users:
        users = np.random.default_rng(args.seed).choice(list(profiles), args.max_users, replace=False)
        profiles = {int(u): profiles[int(u)] for u in sorted(users)}
    if not profiles:
        raise ValueError("No users with at least two distinct training items")
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    # Prevent mixing old and new outputs accidentally.
    if any(out.iterdir()):
        raise ValueError(f"Output directory must be empty: {out}")
    rows, summaries, farthest, centroids = [], [], [], {}
    n_items = dataset.train_set.get_sparse().shape[1]
    for name in names:
        print(f"Analyzing {name}: {len(profiles)} users", flush=True)
        model = load_model(name, dict(config.models[name]), dataset, torch.device(args.device), strict=True)
        model_centroids = []
        with (out / f"pairwise_{name}.csv").open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["model", "user_idx", "item_i_idx", "item_j_idx", "item_i_id", "item_j_id", "distance"])
            for user_number, (user, ids) in enumerate(profiles.items(), start=1):
                if user_number == 1 or user_number % 25 == 0:
                    print(f"{name}: user {user_number}/{len(profiles)}, {len(ids)} distinct items", flush=True)
                if min(ids) < 0 or max(ids) >= n_items:
                    raise ValueError("Training history contains invalid item IDs")
                x = extract_embeddings(model, ids, args.device)
                c, d, p = profile_geometry(x, args.metric, args.block_size)
                model_centroids.append(c)
                nd, npair = normalize_distances(d), normalize_distances(p)
                # Item IDs resolve ties deterministically; equal distances share rank.
                order = np.lexsort((ids, d))
                ranks = np.searchsorted(np.sort(d), d, side="left") + 1
                pranks = np.searchsorted(np.sort(p), p, side="left") + 1
                for i in order:
                    rows.append(dict(model=name, user_idx=user, user_id=user_map[user],
                        item_idx=ids[i], item_id=item_map[ids[i]], n_items=len(ids),
                        centroid_distance=d[i], centroid_distance_relative=nd[i],
                        pairwise_mean_distance=p[i], pairwise_mean_distance_relative=npair[i],
                        centroid_rank=ranks[i], pairwise_rank=pranks[i]))
                f = int(np.lexsort((ids, -d))[0])
                farthest.append(dict(model=name, user_idx=user, user_id=user_map[user],
                    item_idx=ids[f], item_id=item_map[ids[f]], distance=d[f],
                    tied_items=int(np.sum(d == d[f]))))
                summaries.append(dict(model=name, user_idx=user, n_items=len(ids),
                    mean_centroid_distance=float(d.mean()), mean_pairwise_distance=float(p.mean()),
                    farthest_centroid_distance=float(d.max())))
                if args.save_pairwise:
                    for start, block in pairwise_blocks(x, args.metric, args.block_size):
                        for offset, values in enumerate(block):
                            i = start + offset
                            for j in range(i + 1, len(ids)):
                                writer.writerow([name, user, ids[i], ids[j], item_map[ids[i]], item_map[ids[j]], values[j]])
        if not args.save_pairwise:
            (out / f"pairwise_{name}.csv").unlink()
        centroids[name] = np.stack(model_centroids)
        del model
    frame = pd.DataFrame(rows)
    frame.to_csv(out / "item_distances.csv", index=False)
    pd.DataFrame(farthest).to_csv(out / "farthest_items.csv", index=False)
    summary = pd.DataFrame(summaries)
    summary.to_csv(out / "user_summary.csv", index=False)
    summary.groupby("model", sort=False).agg(
        n_users=("user_idx", "count"), mean_centroid_distance=("mean_centroid_distance", "mean"),
        mean_pairwise_distance=("mean_pairwise_distance", "mean"),
        mean_farthest_distance=("farthest_centroid_distance", "mean")
    ).reset_index().to_csv(out / "model_summary.csv", index=False)
    consensus = frame.groupby(["user_idx", "item_idx"], sort=True).agg(
        n_models=("model", "nunique"), mean_raw_distance=("centroid_distance", "mean"),
        mean_relative_distance=("centroid_distance_relative", "mean"),
        mean_rank=("centroid_rank", "mean"),
        mean_relative_pairwise_distance=("pairwise_mean_distance_relative", "mean")
    ).reset_index()
    consensus["user_id"] = consensus.user_idx.map(user_map)
    consensus["item_id"] = consensus.item_idx.map(item_map)
    consensus["consensus_rank"] = consensus.groupby("user_idx").mean_relative_distance.rank(method="min").astype(int)
    consensus.sort_values(["user_idx", "consensus_rank", "item_idx"]).to_csv(out / "consensus_ranking.csv", index=False)
    np.savez_compressed(out / "centroids.npz", user_idx=np.array(list(profiles)), **centroids)
    metadata = dict(vars(args), models=names, n_users=len(profiles),
        profile="unique training items, same window for all models",
        embeddings="input item embeddings; JPQ reconstructed via item_codes_layer",
        normalization="distance / mean distance within user and model; zero profile maps to zero",
        checkpoints={name: str(resolve_checkpoint(config.models[name].get('meta', {}).get('load_from'))) for name in names})
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Saved results to {out}", flush=True)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--models", nargs="+")
    parser.add_argument("--users", nargs="+", type=int, help="Internal user IDs")
    parser.add_argument("--max-users", type=int)
    parser.add_argument("--history-limit", type=int, help="Last N training interactions before deduplication")
    parser.add_argument("--metric", choices=["euclidean", "cosine"], default="euclidean")
    parser.add_argument("--block-size", type=int, default=256)
    parser.add_argument("--save-pairwise", action="store_true", help="Export all unordered profile pairs (quadratic disk cost)")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", default="results/embedding_distances")
    args = parser.parse_args()
    for name in ("max_users", "history_limit", "block_size"):
        if getattr(args, name) is not None and getattr(args, name) < 1:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    return args


if __name__ == "__main__":
    run(parse_args())
