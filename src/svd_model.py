"""
svd_model.py
SVD-based matrix factorization recommender using TruncatedSVD.
"""

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD


class SVDRecommender:
    """
    SVD-based collaborative filter.

    Decomposes the user–item matrix with TruncatedSVD and predicts
    ratings as: global_mean + dot(user_factors, item_factors).
    """

    def __init__(self, n_components: int = 300, random_state: int = 42) -> None:
        self.n_components = n_components
        self.random_state = random_state

        self.user_factors: np.ndarray | None = None
        self.item_factors: np.ndarray | None = None
        self.user_map: dict[int, int] = {}
        self.movie_to_idx: dict[int, int] = {}
        self.movie_map: dict[int, int] = {}
        self.global_mean: float = 0.0
        self._train: pd.DataFrame | None = None

    def fit(self, train: pd.DataFrame) -> None:
        """Fit TruncatedSVD on the training user–item matrix."""
        self._train = train
        self.global_mean = train["Rating"].mean()

        user_ids = train["User_ID"].unique()
        movie_ids = train["Movie_ID"].unique()

        self.user_map = {uid: idx for idx, uid in enumerate(user_ids)}
        self.movie_to_idx = {mid: idx for idx, mid in enumerate(movie_ids)}
        self.movie_map = {idx: mid for mid, idx in self.movie_to_idx.items()}

        user_idx = train["User_ID"].map(self.user_map)
        movie_idx = train["Movie_ID"].map(self.movie_to_idx)

        matrix = csr_matrix(
            (train["Rating"], (user_idx, movie_idx)),
            shape=(len(user_ids), len(movie_ids)),
        )

        svd = TruncatedSVD(n_components=self.n_components, random_state=self.random_state)
        self.user_factors = svd.fit_transform(matrix)
        self.item_factors = svd.components_

    def predict(self, user_id: int, movie_id: int) -> float:
        """Predict rating for a (user, movie) pair."""
        if user_id not in self.user_map or movie_id not in self.movie_to_idx:
            return self.global_mean

        u = self.user_map[user_id]
        m = self.movie_to_idx[movie_id]
        pred = self.global_mean + np.dot(self.user_factors[u], self.item_factors[:, m])
        return float(np.clip(pred, 1, 5))

    def recommend(self, user_id: int, top_n: int = 10) -> list[int]:
        """
        Return top-N unseen movie IDs for a user, ranked by predicted score.
        """
        if user_id not in self.user_map:
            return []

        u = self.user_map[user_id]
        scores = np.dot(self.user_factors[u], self.item_factors)

        watched = set(
            self._train.loc[self._train["User_ID"] == user_id, "Movie_ID"]
        )

        recommendations = []
        for idx in np.argsort(scores)[::-1]:
            movie_id = self.movie_map[idx]
            if movie_id not in watched:
                recommendations.append(movie_id)
            if len(recommendations) == top_n:
                break

        return recommendations
