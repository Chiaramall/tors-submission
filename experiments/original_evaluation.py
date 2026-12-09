"""Evaluate unperturbed recommendation quality from saved checkpoints."""

from __future__ import annotations

import argparse
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import torch

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp")

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from deletion_robustness import load_model
from warprec.common import initialize_datasets
from warprec.data.reader import ReaderFactory
from warprec.evaluation.evaluator import Evaluator
from warprec.recommenders.base_recommender import SequentialRecommenderUtils
from warprec.utils.callback import WarpRecCallback
from warprec.utils.config import load_train_configuration
from warprec.utils.helpers import retrieve_evaluation_dataloader


def scalar(value: Any) -> float:
    if isinstance(value, torch.Tensor):
        if value.numel() != 1:
            raise ValueError("Expected a scalar metric tensor.")
        return float(value.detach().cpu().item())
    return float(value)


def evaluate_original(args: argparse.Namespace) -> pd.DataFrame:
    config = load_train_configuration(args.config)
    reader = ReaderFactory.get_reader(config=config)
    dataset, _, _ = initialize_datasets(reader=reader, callback=WarpRecCallback(), config=config)

    eval_sparse = dataset.eval_set.get_sparse().tocsr()
    valid_eval_users = int((eval_sparse.getnnz(axis=1) > 0).sum())
    selected_models = args.models or list(config.models.keys())
    rows: list[dict[str, Any]] = []

    for model_name in selected_models:
        if model_name not in config.models:
            available = ", ".join(config.models.keys())
            raise ValueError(f"Model {model_name!r} is not in the config. Available models: {available}")

        start = time.time()
        model = load_model(
            model_name,
            dict(config.models[model_name]),
            dataset,
            torch.device(args.device),
            strict=args.strict_load,
        )
        if not isinstance(model, SequentialRecommenderUtils):
            print(f"Skipping {model_name}: original sequential evaluation expects a sequential model.", flush=True)
            continue

        evaluator = Evaluator(
            args.metrics,
            args.top_k,
            train_set=dataset.train_set.get_sparse(),
            beta=config.evaluation.beta,
            pop_ratio=config.evaluation.pop_ratio,
            compute_per_user=False,
            feature_lookup=dataset.get_features_lookup(),
            user_cluster=dataset.get_user_cluster(),
            item_cluster=dataset.get_item_cluster(),
        )
        dataloader = retrieve_evaluation_dataloader(
            dataset=dataset,
            model=model,
            strategy=args.strategy,
            num_negatives=args.num_negatives,
            seed=args.seed,
        )
        evaluator.evaluate(
            model=model,
            dataloader=dataloader,
            strategy=args.strategy,
            dataset=dataset,
            device=args.device,
            verbose=True,
        )
        results = evaluator.compute_results()

        row: dict[str, Any] = {
            "dataset": args.dataset_name,
            "model": model_name,
            "strategy": args.strategy,
            "valid_eval_users": valid_eval_users,
            "eval_rows": len(dataloader.dataset),
            "train_users": dataset.train_set.get_sparse().shape[0],
            "train_items": dataset.train_set.get_sparse().shape[1],
            "elapsed_sec": time.time() - start,
        }
        for k, metric_values in results.items():
            for metric_name, metric_value in metric_values.items():
                output_metric_name = "nDCG" if metric_name == "nDCGRendle2020" else metric_name
                row[f"{output_metric_name}@{k}"] = scalar(metric_value)
        rows.append(row)
        print(f"Evaluated {model_name}: {row}", flush=True)

    return pd.DataFrame(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--dataset-name", required=True)
    parser.add_argument("--models", nargs="+")
    parser.add_argument(
        "--metrics",
        nargs="+",
        default=["nDCGRendle2020", "Recall", "Precision", "EPC", "ItemCoverage", "ARP"],
    )
    parser.add_argument("--top-k", nargs="+", type=int, default=[10])
    parser.add_argument("--strategy", choices=["full", "sampled"], default="full")
    parser.add_argument("--num-negatives", type=int, default=99)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--strict-load", action="store_true")
    parser.add_argument("--output-dir", default="results/robustness/original_eval")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    results = evaluate_original(args)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = output_dir / f"original_eval_{args.dataset_name}_{timestamp}.csv"
    results.to_csv(output_path, index=False)
    print(f"Saved original evaluation results to {output_path}", flush=True)


if __name__ == "__main__":
    main()
