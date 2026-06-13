"""
data_loader.py
Parse the Netflix Prize combined_data_*.txt files into a tidy DataFrame.
"""

import pandas as pd
from tqdm import tqdm


def load_netflix_file(file_path: str) -> pd.DataFrame:
    """
    Parse a single Netflix Prize combined_data file.

    Format:
        <movie_id>:
        <user_id>,<rating>,<date>
        ...

    Returns a DataFrame with columns: User_ID, Movie_ID, Rating, Date.
    """
    data = []
    movie_id = None

    with open(file_path, "r") as f:
        for line in tqdm(f, desc=f"Loading {file_path}"):
            line = line.strip()
            if line.endswith(":"):
                movie_id = int(line[:-1])
            else:
                user_id, rating, date = line.split(",")
                data.append([int(user_id), movie_id, int(rating), date])

    df = pd.DataFrame(data, columns=["User_ID", "Movie_ID", "Rating", "Date"])
    return df


def load_and_save_parquet(file_path: str, out_path: str) -> None:
    """Load a Netflix file and save as Snappy-compressed Parquet."""
    df = load_netflix_file(file_path)
    _downcast(df)
    df.to_parquet(out_path, compression="snappy")


def _downcast(df: pd.DataFrame) -> None:
    """In-place dtype downcasting to reduce memory usage."""
    df["User_ID"] = df["User_ID"].astype("int32")
    df["Movie_ID"] = df["Movie_ID"].astype("int16")
    df["Rating"] = df["Rating"].astype("int8")
    df["Date"] = pd.to_datetime(df["Date"])


def load_all_parquet(paths: list[str]) -> pd.DataFrame:
    """Concatenate multiple Parquet shards into one DataFrame."""
    return pd.concat(
        [pd.read_parquet(p) for p in paths], ignore_index=True
    )
