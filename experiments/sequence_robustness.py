"""Robustness probes for sequential recommenders.

The script evaluates original recommendations against perturbed histories.
It supports length-preserving noise replacement and local swaps in addition
to deletion, using the same metrics as the deletion-only experiment.
"""

from __future__ import annotations

import argparse
import math
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from deletion_robustness import (
    DEFAULT_POSITIONS,
    RankingResult,
    batched,
    choose_users,
    delete_from_sequence,
    get_train_histories,
    load_model,
    recommend_batch,
    topk_stability,
)
from warprec.common import initialize_datasets
from warprec.data.reader import ReaderFactory
from warprec.recommenders.base_recommender import SequentialRecommenderUtils
from warprec.utils.callback import WarpRecCallback
from warprec.utils.config import load_train_configuration


DEFAULT_PERTURBATIONS = ("delete", "noise_replace", "swap")


def perturbation_count(sequence_length: int, intensity: float) -> int:
    if sequence_length <= 1:
        return 0
    count = int(round(sequence_length * intensity))
    return min(max(1, count), sequence_length - 1)


def region_indices(sequence_length: int, count: int, position: str, rng: np.random.Generator) -> list[int]:
    if count <= 0:
        return []
    if position == "early":
        return list(range(count))
    if position == "recent":
        return list(range(sequence_length - count, sequence_length))
    if position == "middle":
        start = max(0, (sequence_length - count) // 2)
        return list(range(start, start + count))
    if position == "random":
        return sorted(rng.choice(sequence_length, size=count, replace=False).tolist())
    raise ValueError(f"Unknown perturbation position: {position}")


def sample_noise_items(
    n_items: int,
    excluded_items: set[int],
    count: int,
    rng: np.random.Generator,
) -> list[int]:
    if count <= 0:
        return []

    sampled: list[int] = []
    attempts = 0
    max_attempts = max(1000, count * 100)
    while len(sampled) < count and attempts < max_attempts:
        item = int(rng.integers(0, n_items))
        if item not in excluded_items:
            sampled.append(item)
            excluded_items.add(item)
        attempts += 1

    if len(sampled) < count:
        candidates = [item for item in range(n_items) if item not in excluded_items]
        if not candidates:
            return sampled
        extra = rng.choice(candidates, size=min(count - len(sampled), len(candidates)), replace=False)
        sampled.extend(int(item) for item in extra.tolist())
    return sampled


def noise_replace_sequence(
    sequence: list[int],
    n_items: int,
    seen_items: set[int],
    intensity: float,
    position: str,
    rng: np.random.Generator,
) -> tuple[list[int], int]:
    count = perturbation_count(len(sequence), intensity)
    indices = region_indices(len(sequence), count, position, rng)
    if not indices:
        return sequence, 0

    perturbed = list(sequence)
    noise_items = sample_noise_items(n_items=n_items, excluded_items=set(seen_items), count=len(indices), rng=rng)
    for idx, noise_item in zip(indices, noise_items):
        perturbed[idx] = noise_item
    return perturbed, len(noise_items)


def swap_sequence(
    sequence: list[int],
    intensity: float,
    position: str,
    rng: np.random.Generator,
) -> tuple[list[int], int]:
    if len(sequence) <= 1:
        return sequence, 0

    pair_count = max(1, int(round((len(sequence) - 1) * intensity)))
    candidate_starts = list(range(len(sequence) - 1))
    if position == "early":
        starts = candidate_starts[:pair_count]
    elif position == "recent":
        starts = candidate_starts[-pair_count:]
    elif position == "middle":
        start = max(0, (len(candidate_starts) - pair_count) // 2)
        starts = candidate_starts[start : start + pair_count]
    elif position == "random":
        starts = sorted(rng.choice(candidate_starts, size=min(pair_count, len(candidate_starts)), replace=False).tolist())
    else:
        raise ValueError(f"Unknown perturbation position: {position}")

    perturbed = list(sequence)
    used: set[int] = set()
    swaps = 0
    for start in starts:
        if start in used or start + 1 in used:
            continue
        perturbed[start], perturbed[start + 1] = perturbed[start + 1], perturbed[start]
        used.update({start, start + 1})
        swaps += 1
    return perturbed, swaps


def perturb_sequence(
    perturbation: str,
    sequence: list[int],
    n_items: int,
    seen_items: set[int],
    intensity: float,
    position: str,
    rng: np.random.Generator,
) -> tuple[list[int], int]:
    if perturbation == "delete":
        return delete_from_sequence(sequence, intensity=intensity, position=position, rng=rng)
    if perturbation == "noise_replace":
        return noise_replace_sequence(
            sequence=sequence,
            n_items=n_items,
            seen_items=seen_items,
            intensity=intensity,
            position=position,
            rng=rng,
        )
    if perturbation == "swap":
        return swap_sequence(sequence=sequence, intensity=intensity, position=position, rng=rng)
    raise ValueError(f"Unknown perturbation: {perturbation}")


def summarize_property_view(per_user: pd.DataFrame, top_k: int) -> pd.DataFrame:
    if per_user.empty:
        return per_user

    rows = []
    stability_col = f"top{top_k}_overlap"
    ndcg_col = f"delta_nDCG@{top_k}"
    recall_col = f"delta_Recall@{top_k}"
    for (model, perturbation, intensity), group in per_user.groupby(["model", "perturbation", "intensity"]):
        rows.append(
            {
                "model": model,
                "perturbation": perturbation,
                "intensity": intensity,
                "n_users": group["user_idx"].nunique(),
                f"mean_delta_nDCG@{top_k}": group[ndcg_col].mean(),
                f"mean_delta_Recall@{top_k}": group[recall_col].mean(),
                f"mean_top{top_k}_overlap": group[stability_col].mean(),
                f"recent_delta_nDCG@{top_k}": group.loc[group["position"] == "recent", ndcg_col].mean(),
                f"recent_top{top_k}_overlap": group.loc[group["position"] == "recent", stability_col].mean(),
            }
        )
    return pd.DataFrame(rows).sort_values(["model", "perturbation", "intensity"])


def run_sequence_robustness(args: argparse.Namespace) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    config = load_train_configuration(args.config)
    reader = ReaderFactory.get_reader(config=config)
    dataset, _, _ = initialize_datasets(reader=reader, callback=WarpRecCallback(), config=config)

    histories = get_train_histories(dataset.train_session)
    eval_sparse = dataset.eval_set.get_sparse().tocsr()
    user_map, _ = dataset.get_inverse_mappings()

    users = choose_users(
        histories=histories,
        eval_sparse=eval_sparse,
        min_history=args.min_history,
        max_users=args.max_users,
        seed=args.seed,
        random_sample=args.random_users,
    )
    if not users:
        raise ValueError("No eligible users found for robustness evaluation.")

    selected_models = args.models or list(config.models.keys())
    rows: list[dict] = []
    device = torch.device(args.device)
    positives_by_user = {
        user_idx: set(eval_sparse.indices[eval_sparse.indptr[user_idx] : eval_sparse.indptr[user_idx + 1]])
        for user_idx in users
    }

    for model_name in selected_models:
        if model_name not in config.models:
            available = ", ".join(config.models.keys())
            raise ValueError(f"Model {model_name!r} is not in the config. Available models: {available}")

        model = load_model(model_name, dict(config.models[model_name]), dataset, device, strict=args.strict_load)
        if not isinstance(model, SequentialRecommenderUtils):
            print(f"Skipping {model_name}: robustness probes are defined for sequential models.")
            continue

        base_sequences = {
            user_idx: histories[user_idx][-model.max_seq_len :] if args.perturb_scope == "visible" else histories[user_idx]
            for user_idx in users
        }
        original_results: dict[int, RankingResult] = {}
        for user_batch in batched(users, args.inference_batch_size):
            batch_results = recommend_batch(
                model=model,
                user_idxs=user_batch,
                sequences=[base_sequences[user_idx] for user_idx in user_batch],
                mask_sequences=[histories[user_idx] for user_idx in user_batch],
                positives_by_user=positives_by_user,
                k=args.top_k,
                device=device,
            )
            original_results.update(dict(zip(user_batch, batch_results)))

        for perturbation in args.perturbations:
            for intensity in args.intensities:
                for position in args.positions:
                    for user_batch in batched(users, args.inference_batch_size):
                        perturbed_sequences = []
                        mask_sequences = []
                        changed_counts = []
                        for user_idx in user_batch:
                            full_history = histories[user_idx]
                            base_sequence = base_sequences[user_idx]
                            rng = np.random.default_rng(
                                args.seed
                                + user_idx
                                + int(intensity * 10_000)
                                + sum(ord(char) for char in perturbation + position)
                            )
                            perturbed_sequence, changed_count = perturb_sequence(
                                perturbation=perturbation,
                                sequence=base_sequence,
                                n_items=model.n_items,
                                seen_items=set(full_history),
                                intensity=intensity,
                                position=position,
                                rng=rng,
                            )
                            perturbed_sequences.append(perturbed_sequence)
                            changed_counts.append(changed_count)

                            if args.mask_seen == "original":
                                mask_sequences.append(full_history)
                            else:
                                mask_sequence = perturbed_sequence
                                if args.perturb_scope == "visible":
                                    prefix = full_history[: max(0, len(full_history) - len(base_sequence))]
                                    mask_sequence = prefix + perturbed_sequence
                                mask_sequences.append(mask_sequence)

                        perturbed_results = recommend_batch(
                            model=model,
                            user_idxs=user_batch,
                            sequences=perturbed_sequences,
                            mask_sequences=mask_sequences,
                            positives_by_user=positives_by_user,
                            k=args.top_k,
                            device=device,
                        )

                        for user_idx, perturbed, changed_count in zip(user_batch, perturbed_results, changed_counts):
                            original = original_results[user_idx]
                            base_sequence = base_sequences[user_idx]
                            overlap, jaccard = topk_stability(original.top_items, perturbed.top_items, args.top_k)
                            rows.append(
                                {
                                    "model": model_name,
                                    "user_idx": user_idx,
                                    "user_id": user_map[user_idx],
                                    "perturbation": perturbation,
                                    "position": position,
                                    "intensity": intensity,
                                    "history_len": len(base_sequence),
                                    "changed_count": changed_count,
                                    f"original_nDCG@{args.top_k}": original.ndcg,
                                    f"perturbed_nDCG@{args.top_k}": perturbed.ndcg,
                                    f"delta_nDCG@{args.top_k}": perturbed.ndcg - original.ndcg,
                                    f"original_Recall@{args.top_k}": original.recall,
                                    f"perturbed_Recall@{args.top_k}": perturbed.recall,
                                    f"delta_Recall@{args.top_k}": perturbed.recall - original.recall,
                                    f"top{args.top_k}_overlap": overlap,
                                    f"top{args.top_k}_jaccard": jaccard,
                                }
                            )

    per_user = pd.DataFrame(rows)
    if per_user.empty:
        return per_user, per_user, per_user

    metric_cols = [
        col
        for col in per_user.columns
        if col not in {"model", "user_idx", "user_id", "perturbation", "position", "intensity"}
    ]
    aggregate = (
        per_user.groupby(["model", "perturbation", "position", "intensity"], as_index=False)
        .agg(n_users=("user_idx", "nunique"), **{col: (col, "mean") for col in metric_cols})
        .sort_values(["model", "perturbation", "intensity", "position"])
    )
    property_view = summarize_property_view(per_user, args.top_k)
    return aggregate, per_user, property_view


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate sequence robustness probes for sequential recommenders.")
    parser.add_argument("--config", required=True, help="WarpRec config with dataset and model checkpoint paths.")
    parser.add_argument("--models", nargs="+", help="Subset of model names from the config.")
    parser.add_argument("--perturbations", nargs="+", default=list(DEFAULT_PERTURBATIONS), choices=list(DEFAULT_PERTURBATIONS))
    parser.add_argument("--positions", nargs="+", default=list(DEFAULT_POSITIONS), choices=list(DEFAULT_POSITIONS))
    parser.add_argument("--intensities", nargs="+", type=float, default=[0.05, 0.10, 0.20, 0.30])
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--min-history", type=int, default=2)
    parser.add_argument("--max-users", type=int, help="Optional cap for quick/debug runs.")
    parser.add_argument("--random-users", action="store_true")
    parser.add_argument("--perturb-scope", choices=["visible", "full"], default="visible")
    parser.add_argument("--mask-seen", choices=["original", "perturbed"], default="original")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--inference-batch-size", type=int, default=256)
    parser.add_argument("--strict-load", action="store_true")
    parser.add_argument("--output-dir", default="results/robustness/sequence")
    parser.add_argument("--save-per-user", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    aggregate, per_user, property_view = run_sequence_robustness(args)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    aggregate_path = output_dir / f"sequence_aggregate_{timestamp}.csv"
    aggregate.to_csv(aggregate_path, index=False)
    print(f"Saved aggregate results to {aggregate_path}")

    property_path = output_dir / f"sequence_property_view_{timestamp}.csv"
    property_view.to_csv(property_path, index=False)
    print(f"Saved property-view results to {property_path}")

    if args.save_per_user:
        per_user_path = output_dir / f"sequence_per_user_{timestamp}.csv"
        per_user.to_csv(per_user_path, index=False)
        print(f"Saved per-user results to {per_user_path}")


if __name__ == "__main__":
    main()
