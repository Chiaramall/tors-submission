"""Recover titles, genres and artists for the qualitative examples of ranking changes.

Writes movie_mapping.json and track_metadata.json, read by search_catalog_examples.py and
report_catalog_examples.py. The interaction log of Last.fm-1K keeps only numeric item IDs, so
tracks are identified by matching user and time of up to three plays with the original log.
"""
import json
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd
import evaluation_utils  # adds the repository root to sys.path
from warprec.common import initialize_datasets
from warprec.data.reader import ReaderFactory
from warprec.utils.callback import WarpRecCallback
from warprec.utils.config import load_train_configuration

OUT = Path("results/qualitative_catalog_sasrec")
LOG = Path("data/lastfm1k/userid-timestamp-artid-artname-traid-traname.tsv")


def item_mapping(dataset_name):
    """Map the internal item index of the models to the item ID of the interaction log."""
    config = load_train_configuration(f"config/baselines/{dataset_name}_train.yml")
    dataset, _, _ = initialize_datasets(
        reader=ReaderFactory.get_reader(config=config), callback=WarpRecCallback(), config=config)
    return {int(k): int(v) for k, v in dataset.get_inverse_mappings()[1].items()}


def identify_tracks(events, log_lines, anchors_per_item=3):
    """Return the metadata of the items whose plays point to a single track."""
    anchors = events.groupby("item_id", sort=False).head(anchors_per_item)
    times = pd.to_datetime(anchors["timestamp"].astype("int64"), unit="s").dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    wanted = defaultdict(set)
    for user, time, item in zip(anchors["user_id"], times, anchors["item_id"]):
        wanted[user, time].add(int(item))
    matched = defaultdict(Counter)
    for line in log_lines:
        parts = line.rstrip("\n").split("\t")
        if len(parts) == 6:
            for item in wanted.get((parts[0], parts[1]), ()):
                matched[item][tuple(parts[2:])] += 1
    tracks, ambiguous = {}, []
    for item, values in matched.items():
        if len({v[2] or (v[0], v[3]) for v in values}) > 1:
            ambiguous.append(item)
            continue
        artist_id, artist, track_id, title = values.most_common(1)[0][0]
        tracks[item] = dict(artist_id=artist_id, artist=artist, track_id=track_id, title=title)
    return tracks, ambiguous


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "movie_mapping.json").write_text(json.dumps(item_mapping("movielens10m")))
    events = pd.read_csv("data/lastfm1k/user_events_30000.csv")
    with LOG.open(encoding="utf-8") as handle:
        tracks, ambiguous = identify_tracks(events, handle)
    (OUT / "track_metadata.json").write_text(json.dumps(
        dict(mapping=item_mapping("lastfm1k"), tracks=tracks, ambiguous=ambiguous), ensure_ascii=False))
    print("tracks", len(tracks), "ambiguous", len(ambiguous))


if __name__ == "__main__":
    main()
