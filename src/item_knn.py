"""
item_knn.py
Item-based collaborative filtering using cosine similarity.
"""

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.metrics.pairwise import cosine_similarity


class ItemKNN:
    """
    Item-based KNN collaborative filter.

    Builds a user–item sparse matrix and computes pairwise cosine
    similarity between item vectors.  Predictions are a
    similarity-weighted average of the user's observed ratings.
    """

    def __init__(self) -> None:
        self.user_item_matrix: csr_matrix | None = None
        self.item_similarity: np.ndarray | None = None
        self.user_map: dict[int, int] = {}
        self.movie_to_idx: dict[int, int] = {}
        self.global_mean: float = 0.0

    def fit(self, train: pd.DataFrame) -> None:
        """Build the user–item matrix and item–item similarity matrix."""
        self.global_mean = train["Rating"].mean()

        user_ids = train["User_ID"].unique()
        movie_ids = train["Movie_ID"].unique()

        self.user_map = {uid: idx for idx, uid in enumerate(user_ids)}
        self.movie_to_idx = {mid: idx for idx, mid in enumerate(movie_ids)}

        user_idx = train["User_ID"].map(self.user_map)
        movie_idx = train["Movie_ID"].map(self.movie_to_idx)

        self.user_item_matrix = csr_matrix(
            (train["Rating"], (user_idx, movie_idx)),
            shape=(len(user_ids), len(movie_ids)),
        )

        self.item_similarity = cosine_similarity(
            self.user_item_matrix.T, dense_output=False
        )

    def predict(self, user_id: int, movie_id: int) -> float:
        """Predict rating for a (user, movie) pair."""
        if user_id not in self.user_map or movie_id not in self.movie_to_idx:
            return self.global_mean

        user_idx = self.user_map[user_id]
        movie_idx = self.movie_to_idx[movie_id]

        user_vector = self.user_item_matrix[user_idx]
        watched_movies = user_vector.indices
        watched_ratings = user_vector.data

        if len(watched_movies) == 0:
            return self.global_mean

        similarities = (
            self.item_similarity[movie_idx, watched_movies].toarray().ravel()
        )
        denom = np.sum(np.abs(similarities))

        if denom == 0:
            return self.global_mean

        pred = np.dot(similarities, watched_ratings) / denom
        return float(np.clip(pred, 1, 5))
