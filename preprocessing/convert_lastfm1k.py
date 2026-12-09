"""Convert the original LastFM-1K listening log into the interaction log used here.

Input is userid-timestamp-artid-artname-traid-traname.tsv. Rows without a track
ID are dropped, track IDs are numbered in order of first appearance and every
listening event has rating 1.

The file is read with the default quoting rules of the csv module, as for the log
used in the experiments: a field that starts with a double quote extends to the
closing quote, possibly across lines.
"""

import argparse
import csv

import pandas as pd


def read_events(path: str) -> pd.DataFrame:
    """Return user, time and track ID of the records that have a track ID."""
    csv.field_size_limit(10**9)
    with open(path, encoding="utf-8", newline="") as handle:
        rows = [(r[0], r[1], r[4]) for r in csv.reader(handle, delimiter="\t") if len(r) >= 5 and r[4]]
    return pd.DataFrame(rows, columns=["user_id", "time", "track_id"])


def convert(events: pd.DataFrame) -> pd.DataFrame:
    """Build the user_id,item_id,rating,timestamp log."""
    elapsed = pd.to_datetime(events["time"], utc=True) - pd.Timestamp("1970-01-01", tz="UTC")
    return pd.DataFrame(
        {
            "user_id": events["user_id"],
            "item_id": pd.factorize(events["track_id"])[0],
            "rating": 1.0,
            "timestamp": elapsed // pd.Timedelta("1s"),
        }
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="data/lastfm1k/userid-timestamp-artid-artname-traid-traname.tsv")
    parser.add_argument("--output", default="data/lastfm1k/user_events1k.csv")
    args = parser.parse_args()

    convert(read_events(args.input)).to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
