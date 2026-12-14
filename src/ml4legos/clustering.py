"""Clustering: model catalogue, comparison and choice of the number of clusters.

The metrics are internal (they do not need true labels): silhouette,
Calinski-Harabasz and Davies-Bouldin. If true labels ``y`` are given, the
adjusted Rand index (ARI) and the normalised mutual information (NMI) are added.
"""

from __future__ import annotations

import time
import warnings

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.cluster import DBSCAN, HDBSCAN, AgglomerativeClustering, Birch, KMeans, MiniBatchKMeans
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    normalized_mutual_info_score,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.pipeline import Pipeline

from .compare import Leaderboard
from .models import get_models, register_model

TASK = "clustering"

# (nombre, mayor_es_mejor)
_METRICS = {
    "Silhouette": True,
    "Calinski-Harabasz": True,
    "Davies-Bouldin": False,
}
_LABEL_METRICS = {"ARI": True, "NMI": True}

_t = TASK
register_model("kmeans", "K-Means", lambda s, k: KMeans(n_clusters=k, n_init=10, random_state=s), _t)
register_model("minibatch", "Mini-Batch K-Means", lambda s, k: MiniBatchKMeans(n_clusters=k, n_init=10, random_state=s), _t)
register_model("ward", "Agglomerative (Ward)", lambda s, k: AgglomerativeClustering(n_clusters=k, linkage="ward"), _t)
register_model("average", "Agglomerative (average)", lambda s, k: AgglomerativeClustering(n_clusters=k, linkage="average"), _t)
register_model("birch", "Birch", lambda s, k: Birch(n_clusters=k), _t)
register_model("gmm", "Gaussian Mixture", lambda s, k: GaussianMixture(n_components=k, random_state=s), _t)
register_model("dbscan", "DBSCAN", lambda s, k: DBSCAN(), _t)
register_model("hdbscan", "HDBSCAN", lambda s, k: HDBSCAN(), _t)


def _fit_labels(pipe: Pipeline, X) -> np.ndarray:
    """Fit the pipeline and return the cluster labels."""
    if hasattr(pipe, "fit_predict"):
        try:
            return np.asarray(pipe.fit_predict(X))
        except AttributeError:
            pass
    pipe.fit(X)
    model = pipe.steps[-1][1]
    if hasattr(model, "labels_"):
        return np.asarray(model.labels_)
    return np.asarray(pipe.predict(X))


def _transformed(pipe: Pipeline, X) -> np.ndarray:
    """Data as the model sees them (after preprocessing)."""
    if len(pipe.steps) > 1:
        return np.asarray(pipe[:-1].transform(X))
    return np.asarray(X, dtype=float)


def cluster_metrics(X_model, labels, y=None) -> dict[str, float]:
    """Quality metrics of a partition. ``X_model`` is the already preprocessed data.

    Points marked as noise (label -1, in DBSCAN and HDBSCAN) are excluded.
    With fewer than two clusters the internal metrics are NaN.
    """
    labels = np.asarray(labels)
    mask = labels != -1
    n_groups = len(set(labels[mask]))
    out: dict[str, float] = {"Clusters": n_groups, "Noise (%)": round(100 * (1 - mask.mean()), 2)}
    if n_groups >= 2 and mask.sum() > n_groups:
        Xm, lm = X_model[mask], labels[mask]
        out["Silhouette"] = float(silhouette_score(Xm, lm))
        out["Calinski-Harabasz"] = float(calinski_harabasz_score(Xm, lm))
        out["Davies-Bouldin"] = float(davies_bouldin_score(Xm, lm))
    else:
        out.update({m: np.nan for m in _METRICS})
    if y is not None:
        out["ARI"] = float(adjusted_rand_score(y, labels))
        out["NMI"] = float(normalized_mutual_info_score(y, labels))
    return out


def compare_clusterings(
    X: pd.DataFrame,
    preprocessor=None,
    n_clusters: int = 3,
    y=None,
    include: list[str] | None = None,
    exclude: list[str] | None = None,
    sort: str = "Silhouette",
    n_select: int = 1,
    seed: int | None = 42,
    errors: str = "ignore",
    verbose: bool = False,
) -> Leaderboard:
    """Fit each clustering model in the catalogue and sort them by a metric.

    Parameters
    ----------
    X
        Data (without target variable).
    preprocessor
        Transformer placed in front of each model (for example
        ``make_preprocessor(X)``). Recommended: clustering is sensitive to scale.
    n_clusters
        Number of clusters for the models that need it (DBSCAN and HDBSCAN ignore it).
    y
        Optional true labels, only for evaluation (ARI, NMI); not used for fitting.
    sort
        "Silhouette", "Calinski-Harabasz", "Davies-Bouldin" or, with ``y``, "ARI" / "NMI".
    n_select
        How many of the best pipelines are returned (already fitted on ``X``).
    """
    if errors not in ("ignore", "raise"):
        raise ValueError("errors must be 'ignore' or 'raise'.")
    available = dict(_METRICS, **(_LABEL_METRICS if y is not None else {}))
    if sort not in available:
        raise ValueError(f"Metric '{sort}' is not available. Use one of: {list(available)}.")

    catalog = _select(get_models(TASK), include, exclude)
    rows, pipelines, failures = [], {}, {}
    for model_id, spec in catalog.items():
        steps = [("model", spec.factory(seed, n_clusters))]
        if preprocessor is not None:
            steps.insert(0, ("preprocessor", clone(preprocessor)))
        pipe = Pipeline(steps)
        start = time.perf_counter()
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                labels = _fit_labels(pipe, X)
                metrics = cluster_metrics(_transformed(pipe, X), labels, y)
        except Exception as exc:  # noqa: BLE001
            if errors == "raise":
                raise
            failures[model_id] = str(exc)
            if verbose:
                print(f"[ml4legos] {spec.name} failed: {exc}")
            continue
        row = {"ID": model_id, "Model": spec.name, **metrics,
               "Time (s)": round(time.perf_counter() - start, 3)}
        rows.append(row)
        pipelines[model_id] = pipe

    if not rows:
        raise RuntimeError(
            "No model could be fitted. Run again with errors='raise' to see the error."
        )
    greater = available[sort]
    table = (
        pd.DataFrame(rows).set_index("ID")
        .sort_values(sort, ascending=not greater, na_position="last")
        .round(4)
    )
    top = [pipelines[i] for i in table.index[:n_select]]
    return Leaderboard(table, top, sort, greater, failures)


def choose_k(
    X: pd.DataFrame,
    preprocessor=None,
    k_range=range(2, 11),
    model: str = "kmeans",
    seed: int | None = 42,
) -> pd.DataFrame:
    """Try several numbers of clusters with one model and return the metrics per k.

    For K-Means it also includes the inertia (elbow method). Use the table to
    choose k: high silhouette, high Calinski-Harabasz, low Davies-Bouldin.
    """
    spec = get_models(TASK).get(model)
    if spec is None:
        raise ValueError(f"Unknown model: {model!r}. Available: {sorted(get_models(TASK))}.")
    rows = []
    for k in k_range:
        steps = [("model", spec.factory(seed, k))]
        if preprocessor is not None:
            steps.insert(0, ("preprocessor", clone(preprocessor)))
        pipe = Pipeline(steps)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            labels = _fit_labels(pipe, X)
        row = {"k": k, **cluster_metrics(_transformed(pipe, X), labels)}
        if hasattr(pipe.steps[-1][1], "inertia_"):
            row["Inertia"] = float(pipe.steps[-1][1].inertia_)
        rows.append(row)
    return pd.DataFrame(rows).set_index("k").round(4)


def cluster_profile(X: pd.DataFrame, labels) -> pd.DataFrame:
    """Mean of each numeric variable per cluster, with the size of each cluster."""
    df = X.select_dtypes("number").copy()
    df["Cluster"] = np.asarray(labels)
    profile = df.groupby("Cluster").mean()
    profile.insert(0, "Size", df.groupby("Cluster").size())
    return profile


def _select(catalog: dict, include, exclude) -> dict:
    if include is not None:
        unknown = set(include) - set(catalog)
        if unknown:
            raise ValueError(f"Unknown models: {sorted(unknown)}. Available: {sorted(catalog)}.")
        catalog = {k: catalog[k] for k in include}
    if exclude:
        catalog = {k: v for k, v in catalog.items() if k not in exclude}
    return catalog
