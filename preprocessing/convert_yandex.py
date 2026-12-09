"""Convert the original Yandex Music event log into the interaction log used here.

Input is the user_events file (userId,itemType,itemId,event,unixtime). Only track
events are kept, track IDs are numbered in order of first appearance and the
event type is mapped to a rating.
"""

import argparse

import pandas as pd

EVENT_RATINGS = {"like": 2.0, "play": 1.0, "skip": -1.0, "dislike": -2.0}


def convert(events: pd.DataFrame) -> pd.DataFrame:
    """Build the user_id,item_id,rating,timestamp log."""
    tracks = events[events["itemType"] == "track"]
    ratings = tracks["event"].map(EVENT_RATINGS)
    if ratings.isna().any():
        raise ValueError("Unknown event type in the input log")
    return pd.DataFrame(
        {
            "user_id": tracks["userId"],
            "item_id": pd.factorize(tracks["itemId"])[0],
            "rating": ratings,
            "timestamp": tracks["unixtime"],
        }
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="data/yandex/user_events")
    parser.add_argument("--output", default="data/yandex/user_events.csv")
    args = parser.parse_args()

    events = pd.read_csv(args.input, usecols=["userId", "itemType", "itemId", "event", "unixtime"])
    convert(events).to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
