"""Popularity-proportional sampling of items from an interaction log.

Input is a CSV with columns user_id, item_id, rating, timestamp.
"""

import argparse
from collections import Counter

import numpy as np
import pandas as pd


def sample_items(df: pd.DataFrame, n_items: int, seed: int) -> pd.DataFrame:
    """Keep the interactions of n_items items drawn proportionally to their frequency."""
    counts = Counter(df["item_id"])
    items, frequencies = zip(*counts.items())
    total = sum(frequencies)
    probabilities = [f / total for f in frequencies]
    np.random.seed(seed)
    kept = np.random.choice(items, size=min(n_items, len(items)), replace=False, p=probabilities)
    return df[df["item_id"].isin(set(kept))].copy()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--n-items", type=int, default=30000)
    parser.add_argument("--seed", type=int, default=27)
    parser.add_argument("--reindex", action="store_true", help="renumber the kept items from 0")
    args = parser.parse_args()

    df = pd.read_csv(args.input)
    df["item_id"] = pd.factorize(df["item_id"])[0]
    df = sample_items(df, args.n_items, args.seed)
    if args.reindex:
        df["item_id"] = pd.factorize(df["item_id"])[0]
    df[["user_id", "item_id", "rating", "timestamp"]].to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
