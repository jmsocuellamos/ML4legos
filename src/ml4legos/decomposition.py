"""Reducción de la dimensión: métodos lineales y manifold learning.

Todos los métodos se comparan con la misma métrica, la *trustworthiness*
(confianza): mide hasta qué punto los vecinos de cada punto en la proyección
también eran vecinos en el espacio original (1 = perfecto). Para los métodos que
la calculan se muestra además la varianza explicada.

Los métodos lineales (PCA, SVD, análisis factorial, ICA) pueden proyectar datos
nuevos con ``transform``. t-SNE y MDS solo proyectan los datos con los que se
ajustan (usa ``fit_transform``).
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
    """UMAP se registra solo si umap-learn está instalado (extra 'manifold')."""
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
    """Proyecta ``X`` con cada método del catálogo y los ordena por calidad.

    El ``Leaderboard`` devuelto guarda en ``top`` los pipelines ya ajustados con ``X``;
    ``board.best.fit_transform(X)`` da la proyección del mejor método.

    Parameters
    ----------
    X
        Datos (sin variable objetivo).
    preprocessor
        Transformador previo, por ejemplo ``make_preprocessor(X)``. Casi todos los
        métodos necesitan datos escalados.
    n_components
        Dimensión de la proyección (2 o 3 para representar).
    sort
        "Trustworthiness" o "Explained variance" (esta solo existe para PCA y SVD).
    n_neighbors
        Vecinos usados para calcular la trustworthiness.
    """
    if errors not in ("ignore", "raise"):
        raise ValueError("errors debe ser 'ignore' o 'raise'.")
    if sort not in ("Trustworthiness", "Explained variance"):
        raise ValueError("sort debe ser 'Trustworthiness' o 'Explained variance'.")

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
                print(f"[ml4legos] {spec.name} ha fallado: {exc}")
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
            "No se ha podido ajustar ningún método. Repite con errors='raise' para ver el fallo."
        )
    table = (
        pd.DataFrame(rows).set_index("ID")
        .sort_values(sort, ascending=False, na_position="last")
        .round(4)
    )
    top = [pipelines[i] for i in table.index[:n_select]]
    return Leaderboard(table, top, sort, True, failures)


def plot_embedding(embedding, labels=None, ax=None, title: str | None = None):
    """Diagrama de dispersión de una proyección 2D, coloreado por ``labels`` si se dan."""
    import matplotlib.pyplot as plt

    emb = np.asarray(embedding)
    if emb.shape[1] < 2:
        raise ValueError("La proyección necesita al menos 2 componentes para dibujarla.")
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
