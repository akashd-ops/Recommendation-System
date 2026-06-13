# Netflix Recommendation System

A collaborative filtering recommendation system built on the **Netflix Prize dataset**, implementing Item-based KNN and SVD-based approaches with full evaluation.

## Overview

| Step | Description |
|------|-------------|
| Data Ingestion | Parses Netflix Prize `.txt` files into typed Parquet shards |
| Preprocessing | Filters active users (≥20 ratings) and popular movies (≥50 ratings) |
| Item-KNN | Cosine-similarity item collaborative filtering |
| SVD | Truncated SVD (300 components) matrix factorization |
| Evaluation | RMSE, MAP@10, Precision@10, Recall@10 |

## Project Structure

```
netflix-recommender/
├── notebooks/
│   └── recommendation_system.ipynb   # Main notebook (Colab-ready)
├── src/
│   ├── data_loader.py                # Netflix file parser
│   ├── preprocessing.py              # Filtering + train/test split
│   ├── item_knn.py                   # Item-KNN collaborative filter
│   ├── svd_model.py                  # SVD-based recommender
│   └── evaluate.py                   # RMSE + ranking metrics
├── data/
│   └── .gitkeep                      # Place dataset files here (not tracked)
├── requirements.txt
└── README.md
```

## Dataset

Download the **Netflix Prize** dataset from [Kaggle](https://www.kaggle.com/datasets/netflix-inc/netflix-prize-data) and place the files in `data/`:

```
data/
├── combined_data_1.txt
├── combined_data_2.txt
├── combined_data_3.txt
├── combined_data_4.txt
└── movie_titles.csv
```

> The dataset is ~700MB uncompressed. It is **not** included in this repo.

## Setup

```bash
pip install -r requirements.txt
```

Open the notebook in Google Colab or locally:

```bash
jupyter notebook notebooks/recommendation_system.ipynb
```

If running locally, update the file paths (remove the Google Drive mounts).

## Results

| Model    | RMSE   | MAP@10 | Precision@10 | Recall@10 |
|----------|--------|--------|--------------|-----------|
| Item-KNN | ~0.787 | —      | —            | —         |
| SVD      | ~0.758 | ✓      | ✓            | ✓         |

*Exact values depend on the random seed and subsample size used during evaluation.*

## Methods

### Item-KNN
Builds a sparse user–item matrix and computes cosine similarity between item vectors. Predictions are a similarity-weighted average of the user's past ratings.

### SVD (Truncated)
Applies `TruncatedSVD` (scikit-learn) with 300 latent factors. Predicted rating = global mean + dot product of user and item latent vectors. Recommendations exclude already-watched titles.

## Requirements

See `requirements.txt`. Core dependencies: `pandas`, `numpy`, `scipy`, `scikit-learn`, `tqdm`, `pyarrow`, `fastparquet`.
