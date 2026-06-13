"""
preprocessing.py
Filter ratings and split into train / test sets.
"""

import pandas as pd


def filter_ratings(
    ratings: pd.DataFrame,
    min_user_ratings: int = 20,
    min_movie_ratings: int = 50,
) -> pd.DataFrame:
    """
    Keep only active users and popular movies.

    Args:
        ratings: Raw ratings DataFrame (User_ID, Movie_ID, Rating, Date).
        min_user_ratings: Minimum number of ratings a user must have.
        min_movie_ratings: Minimum number of ratings a movie must have.

    Returns:
        Filtered DataFrame.
    """
    user_counts = ratings.groupby("User_ID").size()
    active_users = user_counts[user_counts >= min_user_ratings].index
    ratings = ratings[ratings["User_ID"].isin(active_users)]

    movie_counts = ratings.groupby("Movie_ID").size()
    popular_movies = movie_counts[movie_counts >= min_movie_ratings].index
    ratings = ratings[ratings["Movie_ID"].isin(popular_movies)]

    return ratings.reset_index(drop=True)


def train_test_split(
    ratings: pd.DataFrame,
    test_size: int = 500_000,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Random split into train and test sets.

    Returns:
        (train, test) DataFrames.
    """
    test = ratings.sample(n=test_size, random_state=random_state)
    train = ratings.drop(test.index)
    return train.reset_index(drop=True), test.reset_index(drop=True)


def build_test_relevant(
    test: pd.DataFrame, min_rating: int = 4
) -> dict[int, set]:
    """
    Build a dict mapping each user to the set of movies they rated >= min_rating in test.
    Used for ranking evaluation (MAP, Recall).
    """
    high = test[test["Rating"] >= min_rating]
    return high.groupby("User_ID")["Movie_ID"].apply(set).to_dict()
