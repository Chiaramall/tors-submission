"""Join MovieLens 10M ratings.dat and movies.dat into a single CSV.

The files are read as latin-1, as for the CSV used in the experiments. Accented
titles therefore appear mis-encoded; titles are not used by any model.
"""

import argparse

import pandas as pd


def read_dat(path: str, names: list[str]) -> pd.DataFrame:
    return pd.read_csv(path, sep="::", engine="python", names=names, encoding="latin-1")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ratings", default="data/movielens10m/ratings.dat")
    parser.add_argument("--movies", default="data/movielens10m/movies.dat")
    parser.add_argument("--output", default="data/movielens10m/movielens10m.csv")
    args = parser.parse_args()

    ratings = read_dat(args.ratings, ["user_id", "item_id", "rating", "timestamp"])
    movies = read_dat(args.movies, ["item_id", "title", "genres"])
    ratings.merge(movies, on="item_id", how="left").to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
