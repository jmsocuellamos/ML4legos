"""Dimensionality reduction: linear methods and manifold learning.

All methods are compared with the same metric, *trustworthiness*: it measures
to what extent the neighbours of each point in the projection were also
neighbours in the original space (1 = perfect). For the methods that compute
it, the explained variance is also shown.

Linear methods (PCA, SVD, factor analysis, ICA) can project new data with
``transform``. t-SNE and MDS only project the data they are fitted on (use
``fit_transform``).
"""

from __future__ import annotations

import time
import warnings

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.decomposition import PCA, FactorAnalysis, FastICA, KernelPCA, TruncatedSVD
from sklearn.manifold import MDS, TSNE, Isomap, LocallyLinearEmbedding, SpectralEmbedding
from sklearn.pipeline import Pipeline

from ._trust import sampled_trustworthiness
from .clustering import _select, _transformed
from .compare import Leaderboard
from .models import get_models, register_model

TASK = "dimensionality_reduction"

# Métodos lineales y manifold, todos en el mismo catálogo.
_t = TASK
register_model("pca", "PCA", lambda s, n: PCA(n_components=n, random_state=s), _t)
register_model("svd", "Truncated SVD", lambda s, n: TruncatedSVD(n_components=n, random_state=s), _t)
register_model("fa", "Factor Analysis", lambda s, n: FactorAnalysis(n_components=n, random_state=s), _t)
register_model("ica", "Fast ICA", lambda s, n: FastICA(n_components=n, random_state=s, max_iter=1000), _t)
register_model("kpca", "Kernel PCA (RBF)", lambda s, n: KernelPCA(n_components=n, kernel="rbf", random_state=s), _t)
register_model("isomap", "Isomap", lambda s, n: Isomap(n_components=n), _t)
register_model("lle", "Locally Linear Embedding", lambda s, n: LocallyLinearEmbedding(n_components=n, random_state=s), _t)
register_model("spectral", "Spectral Embedding", lambda s, n: SpectralEmbedding(n_components=n, random_state=s), _t)
register_model("mds", "MDS", lambda s, n: MDS(n_components=n, random_state=s, n_init=1), _t)
register_model("tsne", "t-SNE", lambda s, n: TSNE(n_components=n, random_state=s, init="pca"), _t)

LINEAR = ("pca", "svd", "fa", "ica")
"""Identificadores de los métodos lineales del catálogo."""


def _register_optional() -> None:
    """UMAP is registered only if umap-learn is installed ('manifold' extra)."""
    try:
        from umap import UMAP

        register_model("umap", "UMAP", lambda s, n: UMAP(n_components=n, random_state=s), _t)
    except ImportError:
        pass


_register_optional()


def _explained_variance(model) -> float:
    ratio = getattr(model, "explained_variance_ratio_", None)
    return float(np.sum(ratio)) if ratio is not None else np.nan


def compare_embeddings(
    X: pd.DataFrame,
    preprocessor=None,
    n_components: int = 2,
    include: list[str] | None = None,
    exclude: list[str] | None = None,
    sort: str = "Trustworthiness",
    n_select: int = 1,
    n_neighbors: int = 5,
    seed: int | None = 42,
    errors: str = "ignore",
    verbose: bool = False,
) -> Leaderboard:
    """Project ``X`` with each method in the catalogue and sort them by quality.

    The returned ``Leaderboard`` stores in ``top`` the pipelines already fitted on ``X``;
    ``board.best.fit_transform(X)`` gives the projection of the best method.

    Parameters
    ----------
    X
        Data (without target variable).
    preprocessor
        Previous transformer, for example ``make_preprocessor(X)``. Almost all
        methods need scaled data.
    n_components
        Dimension of the projection (2 or 3 for plotting).
    sort
        "Trustworthiness" or "Explained variance" (the latter only exists for PCA and SVD).
    n_neighbors
        Neighbours used to compute the trustworthiness.
    """
    if errors not in ("ignore", "raise"):
        raise ValueError("errors must be 'ignore' or 'raise'.")
    if sort not in ("Trustworthiness", "Explained variance"):
        raise ValueError("sort must be 'Trustworthiness' or 'Explained variance'.")

    catalog = _select(get_models(TASK), include, exclude)
    rows, pipelines, failures = [], {}, {}
    for model_id, spec in catalog.items():
        steps = [("model", spec.factory(seed, n_components))]
        if preprocessor is not None:
            steps.insert(0, ("preprocessor", clone(preprocessor)))
        pipe = Pipeline(steps)
        start = time.perf_counter()
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                embedding = np.asarray(pipe.fit_transform(X))
                X_model = _transformed(pipe, X)
                trust = sampled_trustworthiness(X_model, embedding, n_neighbors=n_neighbors, seed=seed)
        except Exception as exc:  # noqa: BLE001
            if errors == "raise":
                raise
            failures[model_id] = str(exc)
            if verbose:
                print(f"[ml4legos] {spec.name} failed: {exc}")
            continue
        rows.append({
            "ID": model_id,
            "Model": spec.name,
            "Linear": model_id in LINEAR,
            "Trustworthiness": float(trust),
            "Explained variance": _explained_variance(pipe.steps[-1][1]),
            "Time (s)": round(time.perf_counter() - start, 3),
        })
        pipelines[model_id] = pipe

    if not rows:
        raise RuntimeError(
            "No method could be fitted. Run again with errors='raise' to see the error."
        )
    table = (
        pd.DataFrame(rows).set_index("ID")
        .sort_values(sort, ascending=False, na_position="last")
        .round(4)
    )
    top = [pipelines[i] for i in table.index[:n_select]]
    return Leaderboard(table, top, sort, True, failures)


def plot_embedding(embedding, labels=None, ax=None, title: str | None = None):
    """Scatter plot of a 2D projection, coloured by ``labels`` if given."""
    import matplotlib.pyplot as plt

    emb = np.asarray(embedding)
    if emb.shape[1] < 2:
        raise ValueError("The projection needs at least 2 components to be plotted.")
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 5))
    if labels is None:
        ax.scatter(emb[:, 0], emb[:, 1], s=12)
    else:
        labels = np.asarray(labels)
        for lab in pd.unique(labels):
            m = labels == lab
            ax.scatter(emb[m, 0], emb[m, 1], s=12, label=str(lab))
        ax.legend(title="Group", fontsize=8)
    ax.set_xlabel("Component 1")
    ax.set_ylabel("Component 2")
    if title:
        ax.set_title(title)
    return ax.figure
