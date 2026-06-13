"""
evaluate.py
RMSE and ranking metrics (MAP@K, Precision@K, Recall@K).
"""

import random
from typing import Callable

import numpy as np
from sklearn.metrics import mean_squared_error


def rmse(y_true: list[float], y_pred: list[float]) -> float:
    """Root mean squared error."""
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def precision_at_k(recommended: list, relevant: set, k: int = 10) -> float:
    hits = len(set(recommended[:k]) & relevant)
    return hits / k


def recall_at_k(recommended: list, relevant: set, k: int = 10) -> float:
    if not relevant:
        return 0.0
    hits = len(set(recommended[:k]) & relevant)
    return hits / len(relevant)


def average_precision_at_k(recommended: list, relevant: set, k: int = 10) -> float:
    hit_count, score = 0, 0.0
    for i, item in enumerate(recommended[:k]):
        if item in relevant:
            hit_count += 1
            score += hit_count / (i + 1)
    return score / min(len(relevant), k) if relevant else 0.0


def evaluate_rmse(
    predict_fn: Callable[[int, int], float],
    test,
    n_samples: int = 10_000,
    random_state: int = 42,
) -> float:
    """
    Sample `n_samples` rows from test and compute RMSE.

    Args:
        predict_fn: Callable (user_id, movie_id) -> predicted_rating.
        test: Test DataFrame with columns User_ID, Movie_ID, Rating.
        n_samples: Number of rows to sample.

    Returns:
        RMSE value.
    """
    sample = test.sample(n=n_samples, random_state=random_state)
    y_true = sample["Rating"].tolist()
    y_pred = [predict_fn(row.User_ID, row.Movie_ID) for row in sample.itertuples()]
    return rmse(y_true, y_pred)


def evaluate_ranking(
    recommend_fn: Callable[[int, int], list],
    test_relevant: dict[int, set],
    n_users: int = 10_000,
    k: int = 10,
    random_state: int = 42,
) -> dict[str, float]:
    """
    Compute MAP@K, Precision@K, Recall@K over a sample of users.

    Args:
        recommend_fn: Callable (user_id, top_n) -> list of movie IDs.
        test_relevant: Dict mapping user_id -> set of relevant movie IDs.
        n_users: Number of users to sample for evaluation.
        k: Cut-off for ranking metrics.

    Returns:
        Dict with MAP@K, Precision@K, Recall@K.
    """
    random.seed(random_state)
    users = random.sample(list(test_relevant.keys()), min(n_users, len(test_relevant)))

    precisions, recalls, aps = [], [], []

    for user in users:
        relevant = test_relevant[user]
        recommended = recommend_fn(user, top_n=k)
        precisions.append(precision_at_k(recommended, relevant, k))
        recalls.append(recall_at_k(recommended, relevant, k))
        aps.append(average_precision_at_k(recommended, relevant, k))

    return {
        f"MAP@{k}": round(float(np.mean(aps)), 4),
        f"Precision@{k}": round(float(np.mean(precisions)), 4),
        f"Recall@{k}": round(float(np.mean(recalls)), 4),
    }
