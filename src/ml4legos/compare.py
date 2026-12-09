"""Comparación de modelos con validación cruzada.

``compare_task_models`` recibe los datos de entrenamiento y, opcionalmente, un
preprocesado (ver ``ml4legos.preprocessing.make_preprocessor``).
"""

from __future__ import annotations

import time
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import KFold, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline

from .evaluation import get_metrics
from .models import get_models

_DEFAULT_SORT = {"classification": "Accuracy", "regression": "R2"}


@dataclass
class Leaderboard:
    """Resultado de ``compare_task_models``.

    Attributes
    ---------
    best
        Pipeline del mejor modelo, ya entrenado con todo el conjunto de entrenamiento.
    top
        Lista con los ``n_select`` mejores Pipelines entrenados, en orden.
    metric
        Métrica por la que se ha ordenado.
    """

    data: pd.DataFrame
    top: list[Pipeline]
    metric: str
    greater_is_better: bool = True
    errors: dict[str, str] = field(default_factory=dict)

    @property
    def best(self) -> Pipeline:
        return self.top[0]

    def table(self) -> pd.DataFrame:
        """Tabla de métricas medias de la validación cruzada, ordenada."""
        return self.data.copy()

    def plot(self, ax=None):
        """Gráfico de barras de la métrica de orden. Devuelve la figura."""
        try:
            import matplotlib.pyplot as plt
        except ImportError as exc:
            raise ImportError(
                "Para dibujar hace falta matplotlib: pip install matplotlib"
            ) from exc
        if ax is None:
            _, ax = plt.subplots(figsize=(6, 0.4 * len(self.data) + 1))
        values = self.data[self.metric][::-1]
        ax.barh(self.data["Model"][::-1], values)
        ax.set_xlabel(self.metric)
        ax.set_title("Model comparison (cross-validation)")
        return ax.figure

    def __repr__(self) -> str:
        return repr(self.data)

    def _repr_html_(self) -> str:
        return self.data._repr_html_()


def compare_task_models(
    X: pd.DataFrame,
    y: pd.Series,
    task: str,
    preprocessor=None,
    include: list[str] | None = None,
    exclude: list[str] | None = None,
    sort: str | None = None,
    n_select: int = 1,
    folds: int = 10,
    seed: int | None = None,
    cv=None,
    n_jobs: int | None = None,
    errors: str = "ignore",
    verbose: bool = False,
) -> Leaderboard:
    """Evalúa con validación cruzada cada modelo del catálogo de ``task``.

    Parameters
    ----------
    X, y
        Datos de entrenamiento.
    task
        "classification" o "regression".
    preprocessor
        Transformador que se pone delante de cada modelo (opcional).
    include, exclude
        Identificadores de modelos (ver ``list_models``).
    sort
        Métrica para ordenar. Por defecto Accuracy (clasificación) o R2 (regresión).
    n_select
        Cuántos de los mejores modelos se reentrenan y devuelven.
    folds, seed
        Validación cruzada estratificada (clasificación) o KFold (regresión).
    cv
        Objeto de validación de sklearn que sustituye a ``folds``.
    errors
        "ignore" salta los modelos que fallan; "raise" detiene la ejecución.
    """
    if errors not in ("ignore", "raise"):
        raise ValueError("errors debe ser 'ignore' o 'raise'.")
    if task not in _DEFAULT_SORT:
        alternatives = {
            "clustering": "ml4legos.clustering.compare_clusterings",
            "dimensionality_reduction": "ml4legos.decomposition.compare_embeddings",
            "timeseries": "ml4legos.timeseries.compare_forecasters",
        }
        hint = alternatives.get(task)
        raise ValueError(
            f"compare_task_models es para 'classification' y 'regression'."
            + (f" Para '{task}' usa {hint}." if hint else "")
        )

    catalog = get_models(task)
    if include is not None:
        unknown = set(include) - set(catalog)
        if unknown:
            raise ValueError(
                f"Modelos desconocidos: {sorted(unknown)}. Disponibles: {sorted(catalog)}."
            )
        catalog = {k: catalog[k] for k in include}
    if exclude:
        catalog = {k: v for k, v in catalog.items() if k not in exclude}

    binary = task == "classification" and pd.Series(y).nunique() == 2
    metrics = get_metrics(task, binary=binary)
    sort = sort or _DEFAULT_SORT[task]
    if sort not in metrics:
        raise ValueError(
            f"La métrica '{sort}' no está disponible. Usa una de estas: {list(metrics)}."
        )

    if cv is None:
        splitter = StratifiedKFold if task == "classification" else KFold
        cv = splitter(n_splits=folds, shuffle=True, random_state=seed)

    scorers = {name: m.scorer for name, m in metrics.items()}
    rows, pipelines, failures = [], {}, {}
    for model_id, spec in catalog.items():
        steps = [("model", spec.factory(seed))]
        if preprocessor is not None:
            steps.insert(0, ("preprocessor", clone(preprocessor)))
        pipe = Pipeline(steps)

        start = time.perf_counter()
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res = cross_validate(
                    pipe, X, y, cv=cv, scoring=scorers, n_jobs=n_jobs, error_score="raise",
                )
        except Exception as exc:  # noqa: BLE001
            if errors == "raise":
                raise
            failures[model_id] = str(exc)
            if verbose:
                print(f"[ml4legos] {spec.name} ha fallado: {exc}")
            continue

        row = {"ID": model_id, "Model": spec.name}
        for name, m in metrics.items():
            values = res[f"test_{name}"]
            row[name] = float(np.mean(values if m.greater_is_better else -values))
        row["Time (s)"] = round(time.perf_counter() - start, 3)
        rows.append(row)
        pipelines[model_id] = pipe
        if verbose:
            print(f"[ml4legos] {spec.name}: {sort}={row[sort]:.4f}")

    if not rows:
        raise RuntimeError(
            "No se ha podido evaluar ningún modelo. Repite con errors='raise' para ver el fallo."
        )

    greater_is_better = metrics[sort].greater_is_better
    table = (
        pd.DataFrame(rows).set_index("ID")
        .sort_values(sort, ascending=not greater_is_better)
        .round(4)
    )
    fitted = [clone(pipelines[i]).fit(X, y) for i in table.index[:n_select]]
    return Leaderboard(table, fitted, sort, greater_is_better, failures)
