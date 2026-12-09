"""Deletion robustness evaluation for sequential recommenders.

This script compares the recommendations produced from the original user
history with recommendations produced after deleting interactions from a
specific region of the history.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import torch

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp")

REPO_ROOT = Path(__file__).resolve().parents[1]
CODE_ROOT = Path(os.environ.get("WARPREC_CODE_ROOT", REPO_ROOT)).expanduser().resolve()
if CODE_ROOT != REPO_ROOT:
    blocked_roots = {REPO_ROOT, REPO_ROOT / "experiments"}
    cleaned_path = []
    for path_entry in sys.path:
        if not path_entry:
            continue
        try:
            if Path(path_entry).resolve() in blocked_roots:
                continue
        except OSError:
            pass
        cleaned_path.append(path_entry)
    sys.path = [str(CODE_ROOT), *cleaned_path]
else:
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))

from warprec.common import initialize_datasets
from warprec.data.reader import ReaderFactory
from warprec.recommenders.base_recommender import SequentialRecommenderUtils
from warprec.utils.callback import WarpRecCallback
from warprec.utils.config import load_train_configuration
from warprec.utils.registry import model_registry


DEFAULT_POSITIONS = ("early", "middle", "recent", "random")


@dataclass(frozen=True)
class RankingResult:
    top_items: list[int]
    ndcg: float
    recall: float


def deletion_indices(
    sequence_length: int,
    intensity: float,
    position: str,
    rng: np.random.Generator,
) -> list[int]:
    """Return the indexes to delete for a given perturbation condition."""
    if sequence_length <= 1:
        return []

    remove_count = int(round(sequence_length * intensity))
    remove_count = max(1, remove_count)
    remove_count = min(remove_count, sequence_length - 1)

    if position == "early":
        return list(range(remove_count))

    if position == "recent":
        return list(range(sequence_length - remove_count, sequence_length))

    if position == "middle":
        start = max(0, (sequence_length - remove_count) // 2)
        return list(range(start, start + remove_count))

    if position == "random":
        return sorted(rng.choice(sequence_length, size=remove_count, replace=False).tolist())

    raise ValueError(f"Unknown deletion position: {position}")


def delete_from_sequence(
    sequence: list[int],
    intensity: float,
    position: str,
    rng: np.random.Generator,
) -> tuple[list[int], int]:
    """Delete interactions and return the perturbed sequence plus deletion count."""
    to_delete = set(deletion_indices(len(sequence), intensity, position, rng))
    if not to_delete:
        return sequence, 0
    return [item for idx, item in enumerate(sequence) if idx not in to_delete], len(to_delete)


def padded_sequences(
    sequences: list[list[int]],
    max_seq_len: int,
    padding_idx: int,
    padding_side: str = "right",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Create fixed-width sequence tensors for one model inference batch."""
    tensor = torch.full((len(sequences), max_seq_len), padding_idx, dtype=torch.long)
    lengths = []
    for row_idx, sequence in enumerate(sequences):
        visible = sequence[-max_seq_len:]
        seq_len = len(visible)
        if seq_len == 0:
            visible = [padding_idx]
            seq_len = 1

        clipped = torch.tensor(visible[-max_seq_len:], dtype=torch.long)
        if padding_side == "left":
            tensor[row_idx, max_seq_len - clipped.numel() :] = clipped
        else:
            tensor[row_idx, : clipped.numel()] = clipped
        lengths.append(min(seq_len, max_seq_len))

    return tensor, torch.tensor(lengths, dtype=torch.long)


def padding_side_for_model(model) -> str:
    """Return the sequence padding convention needed by known model variants."""
    model_name = model.__class__.__name__.lower()
    if model_name == "gsasrecjpqmix":
        return "left"
    return "right"


def ranking_metrics(top_items: Iterable[int], positives: set[int], k: int) -> tuple[float, float]:
    """Compute binary nDCG@k and Recall@k for one user."""
    top_items = list(top_items)[:k]
    if not positives:
        return 0.0, 0.0

    dcg = 0.0
    for rank, item in enumerate(top_items, start=1):
        if item in positives:
            dcg += 1.0 / math.log2(rank + 1)

    ideal_hits = min(len(positives), k)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    recall = sum(1 for item in top_items if item in positives) / float(len(positives))
    return (dcg / idcg if idcg > 0 else 0.0), recall


def topk_stability(original: list[int], perturbed: list[int], k: int) -> tuple[float, float]:
    """Return overlap@k and Jaccard@k between two recommendation lists."""
    original_set = set(original[:k])
    perturbed_set = set(perturbed[:k])
    intersection = len(original_set & perturbed_set)
    union = len(original_set | perturbed_set)
    return intersection / float(k), intersection / float(union) if union else 0.0


def resolve_checkpoint(path_value: str | None) -> Path | None:
    """Resolve a checkpoint file from a config meta.load_from value."""
    if not path_value:
        return None

    path = Path(path_value).expanduser()
    if path.is_file():
        return path

    if path.is_dir():
        direct = path / "checkpoint.pt"
        if direct.is_file():
            return direct
        matches = sorted(path.rglob("checkpoint.pt"))
        if matches:
            return matches[-1]

    return path


def load_model_params(config_params: dict, checkpoint_path: Path | None, checkpoint: dict | None = None) -> dict:
    """Prefer Ray Tune params.json when available, otherwise use concrete config values."""
    if checkpoint is not None and checkpoint.get("params"):
        return checkpoint["params"]

    if checkpoint_path is not None:
        trial_dir = checkpoint_path.parent.parent
        params_path = trial_dir / "params.json"
        if params_path.is_file():
            with params_path.open("r", encoding="utf-8") as handle:
                params = json.load(handle)
            return {k: v for k, v in params.items() if k != "meta"}

    params = {}
    for key, value in config_params.items():
        if key == "meta":
            continue
        if isinstance(value, list) and value:
            params[key] = value[-1]
        else:
            params[key] = value
    return params


def load_model(model_name: str, model_config: dict, dataset, device: torch.device, strict: bool):
    """Instantiate a model and load the checkpoint configured for it."""
    checkpoint_path = resolve_checkpoint(model_config.get("meta", {}).get("load_from"))
    if checkpoint_path is None or not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"{model_name}: checkpoint not found. Expected meta.load_from to point to a checkpoint.pt file."
        )

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    checkpoint_dict = checkpoint if isinstance(checkpoint, dict) else None
    params = load_model_params(model_config, checkpoint_path, checkpoint_dict)
    info = checkpoint_dict.get("info", dataset.info()) if checkpoint_dict is not None else dataset.info()
    if checkpoint_dict is not None and 'mapping_digest' in checkpoint_dict:
        import hashlib
        current_digest=hashlib.sha256(json.dumps(dataset.get_inverse_mappings(),sort_keys=True,default=str).encode()).hexdigest()
        if current_digest != checkpoint_dict['mapping_digest']:
            raise ValueError('Training/evaluation user-item mapping mismatch')
    model = model_registry.get_class(model_name)(
        params=params,
        interactions=dataset.train_set,
        info=info,
    )

    if isinstance(checkpoint, dict):
        for key in ("model_state", "model_state_dict", "state_dict", "model"):
            if key in checkpoint:
                state_dict = checkpoint[key]
                break
        else:
            state_dict = checkpoint
    else:
        state_dict = checkpoint
    model.load_state_dict(state_dict, strict=strict)
    model.to(device)
    model.eval()
    return model


def get_train_histories(train_session) -> dict[int, list[int]]:
    """Return chronological item histories for each internal user id."""
    if hasattr(train_session, "_compute_cache_user_history"):
        train_session._compute_cache_user_history()
        return train_session._cached_user_histories

    cached = getattr(train_session, "_cached_user_histories", None)
    if cached:
        return cached

    flat_items = getattr(train_session, "_flat_items", None)
    user_offsets = getattr(train_session, "_user_offsets", None)
    if flat_items is not None and user_offsets is not None:
        histories = {}
        for user_idx, (start, end) in enumerate(zip(user_offsets[:-1], user_offsets[1:])):
            if end > start:
                histories[user_idx] = flat_items[start:end].tolist()
        train_session._cached_user_histories = histories
        return histories

    if hasattr(train_session, "_get_user_sessions"):
        sessions = train_session._get_user_sessions()
        histories = {int(user_idx): [int(item) for item in items] for user_idx, items in sessions.items()}
        train_session._cached_user_histories = histories
        return histories

    raise AttributeError("Unable to build user histories from the train session.")


@torch.no_grad()
def recommend_batch(
    model,
    user_idxs: list[int],
    sequences: list[list[int]],
    mask_sequences: list[list[int]],
    positives_by_user: dict[int, set[int]],
    k: int,
    device: torch.device,
    compute_metrics: bool = True,
) -> list[RankingResult]:
    """Compute Top-k recommendation lists and effectiveness metrics for one batch."""
    user_indices = torch.tensor(user_idxs, dtype=torch.long, device=device)
    user_seq, seq_len = padded_sequences(
        sequences,
        model.max_seq_len,
        model.n_items,
        padding_side=padding_side_for_model(model),
    )
    scores = model.predict(
        user_indices=user_indices,
        user_seq=user_seq.to(device),
        seq_len=seq_len.to(device),
    )

    for row_idx, mask_sequence in enumerate(mask_sequences):
        if not mask_sequence:
            continue
        seen_items = torch.tensor(list(set(mask_sequence)), dtype=torch.long, device=device)
        scores[row_idx, seen_items] = -torch.inf

    top_items_batch = torch.topk(scores, k, dim=1).indices.detach().cpu().tolist()
    results = []
    for user_idx, top_items in zip(user_idxs, top_items_batch):
        ndcg, recall = ranking_metrics(top_items, positives_by_user[user_idx], k) if compute_metrics else (float("nan"), float("nan"))
        results.append(RankingResult(top_items=top_items, ndcg=ndcg, recall=recall))
    return results


def batched(values: list[int], batch_size: int) -> Iterable[list[int]]:
    """Yield consecutive chunks from a list."""
    for start in range(0, len(values), batch_size):
        yield values[start : start + batch_size]


def choose_users(
    histories: dict[int, list[int]],
    eval_sparse,
    min_history: int,
    max_users: int | None,
    seed: int,
    random_sample: bool,
) -> list[int]:
    """Select users that have enough history and at least one evaluation item."""
    users = [
        user_idx
        for user_idx, history in histories.items()
        if len(history) >= min_history and eval_sparse.indptr[user_idx + 1] > eval_sparse.indptr[user_idx]
    ]
    users = sorted(users)
    if max_users is None or max_users >= len(users):
        return users
    if random_sample:
        rng = np.random.default_rng(seed)
        return sorted(rng.choice(users, size=max_users, replace=False).tolist())
    return users[:max_users]


def run_deletion_robustness(args: argparse.Namespace) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run robustness evaluation and return aggregate/per-user dataframes."""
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
    checkpoint_overrides = {}
    for override in args.checkpoint or []:
        if "=" not in override:
            raise ValueError("--checkpoint values must use MODEL=PATH format.")
        model_key, checkpoint_path = override.split("=", 1)
        checkpoint_overrides[model_key] = checkpoint_path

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

        model_config = dict(config.models[model_name])
        if model_name in checkpoint_overrides:
            model_config["meta"] = dict(model_config.get("meta", {}))
            model_config["meta"]["load_from"] = checkpoint_overrides[model_name]

        model = load_model(model_name, model_config, dataset, device, strict=args.strict_load)
        if not isinstance(model, SequentialRecommenderUtils):
            print(f"Skipping {model_name}: deletion perturbation is defined for sequential models.")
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

        for intensity in args.intensities:
            for position in args.positions:
                for user_batch in batched(users, args.inference_batch_size):
                    perturbed_sequences = []
                    mask_sequences = []
                    removed_counts = []
                    for user_idx in user_batch:
                        full_history = histories[user_idx]
                        base_sequence = base_sequences[user_idx]
                        rng = np.random.default_rng(args.seed + user_idx + int(intensity * 10_000))
                        perturbed_sequence, removed_count = delete_from_sequence(
                            base_sequence,
                            intensity=intensity,
                            position=position,
                            rng=rng,
                        )
                        perturbed_sequences.append(perturbed_sequence)
                        removed_counts.append(removed_count)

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

                    for user_idx, perturbed, removed_count in zip(user_batch, perturbed_results, removed_counts):
                        original = original_results[user_idx]
                        full_history = histories[user_idx]
                        base_sequence = base_sequences[user_idx]
                        overlap, jaccard = topk_stability(original.top_items, perturbed.top_items, args.top_k)
                        rows.append(
                            {
                                "model": model_name,
                                "user_idx": user_idx,
                                "user_id": user_map[user_idx],
                                "position": position,
                                "intensity": intensity,
                                "history_len": len(base_sequence),
                                "removed_count": removed_count,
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
        return per_user, per_user

    metric_cols = [col for col in per_user.columns if col not in {"model", "user_idx", "user_id", "position", "intensity"}]
    aggregate = (
        per_user.groupby(["model", "position", "intensity"], as_index=False)
        .agg(n_users=("user_idx", "nunique"), **{col: (col, "mean") for col in metric_cols})
        .sort_values(["model", "intensity", "position"])
    )
    return aggregate, per_user


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate deletion robustness for sequential recommenders.")
    parser.add_argument("--config", required=True, help="WarpRec config with dataset and model checkpoint paths.")
    parser.add_argument("--models", nargs="+", help="Subset of model names from the config.")
    parser.add_argument("--checkpoint", nargs="+", help="Override checkpoint paths as MODEL=PATH.")
    parser.add_argument("--positions", nargs="+", default=list(DEFAULT_POSITIONS), choices=list(DEFAULT_POSITIONS))
    parser.add_argument("--intensities", nargs="+", type=float, default=[0.10])
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--min-history", type=int, default=2)
    parser.add_argument("--max-users", type=int, help="Optional cap for quick/debug runs.")
    parser.add_argument("--random-users", action="store_true", help="Sample users randomly instead of taking the first eligible users.")
    parser.add_argument("--perturb-scope", choices=["visible", "full"], default="visible")
    parser.add_argument("--mask-seen", choices=["original", "perturbed"], default="original")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--inference-batch-size", type=int, default=256)
    parser.add_argument("--strict-load", action="store_true", help="Use strict=True when loading checkpoints.")
    parser.add_argument("--output-dir", default="results/robustness/deletion")
    parser.add_argument("--save-per-user", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    aggregate, per_user = run_deletion_robustness(args)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    aggregate_path = output_dir / f"deletion_aggregate_{timestamp}.csv"
    aggregate.to_csv(aggregate_path, index=False)
    print(f"Saved aggregate results to {aggregate_path}")

    if args.save_per_user:
        per_user_path = output_dir / f"deletion_per_user_{timestamp}.csv"
        per_user.to_csv(per_user_path, index=False)
        print(f"Saved per-user results to {per_user_path}")


if __name__ == "__main__":
    main()
