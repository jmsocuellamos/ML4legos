"""Trustworthiness sobre una submuestra cuando hay muchos individuos.

``sklearn.manifold.trustworthiness`` compara las distancias entre todos los pares
de individuos: con n filas necesita varias matrices n × n (unos 10 GB con
n = 20 000), lo que agota la memoria de Colab. Por encima de ``max_samples``
individuos se calcula sobre una muestra aleatoria, que da un valor muy parecido.
"""

from __future__ import annotations

import numpy as np
from sklearn.manifold import trustworthiness

TRUST_MAX_SAMPLES = 5000


def sampled_trustworthiness(X, embedding, n_neighbors: int = 5, metric: str = "euclidean",
                            max_samples: int | None = TRUST_MAX_SAMPLES, seed: int | None = 42) -> float:
    """Trustworthiness de ``embedding`` respecto a ``X``, con submuestra si n > ``max_samples``.

    Con ``metric="precomputed"``, ``X`` es la matriz cuadrada de disimilaridades y se
    toman las mismas filas y columnas. ``max_samples=None`` usa siempre todos los individuos.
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
