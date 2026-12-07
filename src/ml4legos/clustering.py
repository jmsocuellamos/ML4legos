"""Clustering: catálogo de modelos, comparación y elección del número de grupos.

Las métricas son internas (no necesitan etiquetas reales): silueta,
Calinski-Harabasz y Davies-Bouldin. Si se pasan etiquetas reales ``y``, se
añaden el índice de Rand ajustado (ARI) y la información mutua normalizada (NMI).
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
    """Ajusta el pipeline y devuelve las etiquetas de grupo."""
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
    """Datos tal como los ve el modelo (después del preprocesado)."""
    if len(pipe.steps) > 1:
        return np.asarray(pipe[:-1].transform(X))
    return np.asarray(X, dtype=float)


def cluster_metrics(X_model, labels, y=None) -> dict[str, float]:
    """Métricas de calidad de una partición. ``X_model`` son los datos ya preprocesados.

    Los puntos marcados como ruido (etiqueta -1, en DBSCAN y HDBSCAN) se excluyen.
    Con menos de dos grupos las métricas internas quedan como NaN.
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
    seed: int | None = None,
    errors: str = "ignore",
    verbose: bool = False,
) -> Leaderboard:
    """Ajusta cada modelo de clustering del catálogo y los ordena por una métrica.

    Parámetros
    ----------
    X
        Datos (sin variable objetivo).
    preprocessor
        Transformador que se pone delante de cada modelo (por ejemplo
        ``make_preprocessor(X)``). Recomendable: el clustering es sensible a la escala.
    n_clusters
        Número de grupos para los modelos que lo necesitan (DBSCAN y HDBSCAN lo ignoran).
    y
        Etiquetas reales opcionales, solo para evaluar (ARI, NMI); no se usan al ajustar.
    sort
        "Silhouette", "Calinski-Harabasz", "Davies-Bouldin" o, con ``y``, "ARI" / "NMI".
    n_select
        Cuántos de los mejores pipelines se devuelven (ya ajustados con ``X``).
    """
    if errors not in ("ignore", "raise"):
        raise ValueError("errors debe ser 'ignore' o 'raise'.")
    available = dict(_METRICS, **(_LABEL_METRICS if y is not None else {}))
    if sort not in available:
        raise ValueError(f"La métrica '{sort}' no está disponible. Usa una de estas: {list(available)}.")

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
                print(f"[ml4legos] {spec.name} ha fallado: {exc}")
            continue
        row = {"ID": model_id, "Model": spec.name, **metrics,
               "Time (s)": round(time.perf_counter() - start, 3)}
        rows.append(row)
        pipelines[model_id] = pipe

    if not rows:
        raise RuntimeError(
            "No se ha podido ajustar ningún modelo. Repite con errors='raise' para ver el fallo."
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
    seed: int | None = None,
) -> pd.DataFrame:
    """Prueba varios números de grupos con un modelo y devuelve las métricas por k.

    Para K-Means incluye también la inercia (método del codo). Usa la tabla para
    elegir k: silueta alta, Calinski-Harabasz alto, Davies-Bouldin bajo.
    """
    spec = get_models(TASK).get(model)
    if spec is None:
        raise ValueError(f"Modelo desconocido: {model!r}. Disponibles: {sorted(get_models(TASK))}.")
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
    """Media de cada variable numérica por grupo, con el tamaño de cada grupo."""
    df = X.select_dtypes("number").copy()
    df["Cluster"] = np.asarray(labels)
    profile = df.groupby("Cluster").mean()
    profile.insert(0, "Size", df.groupby("Cluster").size())
    return profile


def _select(catalog: dict, include, exclude) -> dict:
    if include is not None:
        unknown = set(include) - set(catalog)
        if unknown:
            raise ValueError(f"Modelos desconocidos: {sorted(unknown)}. Disponibles: {sorted(catalog)}.")
        catalog = {k: catalog[k] for k in include}
    if exclude:
        catalog = {k: v for k, v in catalog.items() if k not in exclude}
    return catalog
