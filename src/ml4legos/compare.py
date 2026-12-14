"""Model comparison with cross-validation.

``compare_task_models`` receives the training data and, optionally, a
preprocessor (see ``ml4legos.preprocessing.make_preprocessor``).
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
    """Result of ``compare_task_models``.

    Attributes
    ---------
    best
        Pipeline of the best model, already trained on the whole training set.
    top
        List with the ``n_select`` best trained Pipelines, in order.
    metric
        Metric used for sorting.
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
        """Table of mean cross-validation metrics, sorted."""
        return self.data.copy()

    def plot(self, ax=None):
        """Bar chart of the sorting metric. Returns the figure."""
        try:
            import matplotlib.pyplot as plt
        except ImportError as exc:
            raise ImportError(
                "Plotting needs matplotlib: pip install matplotlib"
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
    seed: int | None = 42,
    cv=None,
    n_jobs: int | None = None,
    errors: str = "ignore",
    verbose: bool = False,
) -> Leaderboard:
    """Evaluate each model in the ``task`` catalogue with cross-validation.

    Parameters
    ----------
    X, y
        Training data.
    task
        "classification" or "regression".
    preprocessor
        Transformer placed in front of each model (optional).
    include, exclude
        Model identifiers (see ``list_models``).
    sort
        Metric used for sorting. Defaults to Accuracy (classification) or R2 (regression).
    n_select
        How many of the best models are refitted and returned.
    folds, seed
        Stratified cross-validation (classification) or KFold (regression).
    cv
        scikit-learn cross-validation object that replaces ``folds``.
    errors
        "ignore" skips the models that fail; "raise" stops execution.
    """
    if errors not in ("ignore", "raise"):
        raise ValueError("errors must be 'ignore' or 'raise'.")
    if task not in _DEFAULT_SORT:
        alternatives = {
            "clustering": "ml4legos.clustering.compare_clusterings",
            "dimensionality_reduction": "ml4legos.decomposition.compare_embeddings",
            "timeseries": "ml4legos.timeseries.compare_forecasters",
        }
        hint = alternatives.get(task)
        raise ValueError(
            f"compare_task_models is for 'classification' and 'regression'."
            + (f" For '{task}' use {hint}." if hint else "")
        )

    catalog = get_models(task)
    if include is not None:
        unknown = set(include) - set(catalog)
        if unknown:
            raise ValueError(
                f"Unknown models: {sorted(unknown)}. Available: {sorted(catalog)}."
            )
        catalog = {k: catalog[k] for k in include}
    if exclude:
        catalog = {k: v for k, v in catalog.items() if k not in exclude}

    binary = task == "classification" and pd.Series(y).nunique() == 2
    metrics = get_metrics(task, binary=binary)
    sort = sort or _DEFAULT_SORT[task]
    if sort not in metrics:
        raise ValueError(
            f"Metric '{sort}' is not available. Use one of: {list(metrics)}."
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
                print(f"[ml4legos] {spec.name} failed: {exc}")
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
            "No model could be evaluated. Run again with errors='raise' to see the error."
        )

    greater_is_better = metrics[sort].greater_is_better
    table = (
        pd.DataFrame(rows).set_index("ID")
        .sort_values(sort, ascending=not greater_is_better)
        .round(4)
    )
    fitted = [clone(pipelines[i]).fit(X, y) for i in table.index[:n_select]]
    return Leaderboard(table, fitted, sort, greater_is_better, failures)
