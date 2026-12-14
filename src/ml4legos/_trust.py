"""Trustworthiness on a subsample when there are many observations.

``sklearn.manifold.trustworthiness`` compares the distances between all pairs of
observations: with n rows it needs several n × n matrices (about 10 GB with
n = 20 000), which exhausts Colab's memory. Above ``max_samples`` observations it
is computed on a random sample, which gives a very similar value.
"""

from __future__ import annotations

import numpy as np
from sklearn.manifold import trustworthiness

TRUST_MAX_SAMPLES = 5000


def sampled_trustworthiness(X, embedding, n_neighbors: int = 5, metric: str = "euclidean",
                            max_samples: int | None = TRUST_MAX_SAMPLES, seed: int | None = 42) -> float:
    """Trustworthiness of ``embedding`` with respect to ``X``, subsampled if n > ``max_samples``.

    With ``metric="precomputed"``, ``X`` is the square dissimilarity matrix and the
    same rows and columns are taken. ``max_samples=None`` always uses every observation.
    """
    X = np.asarray(X)
    embedding = np.asarray(embedding)
    n = X.shape[0]
    if max_samples is not None and n > max_samples:
        idx = np.sort(np.random.default_rng(seed).choice(n, size=max_samples, replace=False))
        X = X[np.ix_(idx, idx)] if metric == "precomputed" else X[idx]
        embedding = embedding[idx]
        n = max_samples
    k = min(n_neighbors, max(1, (n - 1) // 2 - 1))
    return float(trustworthiness(X, embedding, n_neighbors=k, metric=metric))
