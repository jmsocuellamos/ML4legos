"""Catalogue of metrics used in cross-validation.

Each metric is associated with a scikit-learn *scorer*. For error metrics
(MAE, RMSE...) scikit-learn returns negative values; here they are stored with
``greater_is_better=False`` and their sign is flipped when the table is shown.
"""

from __future__ import annotations

from dataclasses import dataclass

from sklearn.metrics import get_scorer, make_scorer

from .models import TASKS, _check_task


@dataclass
class MetricSpec:
    name: str
    scorer: object
    greater_is_better: bool
    task: str


_CATALOG: dict[str, dict[str, MetricSpec]] = {t: {} for t in TASKS}


def register_metric(
    name: str,
    scorer,
    task: str,
    greater_is_better: bool = True,
    overwrite: bool = False,
) -> None:
    """Add a metric.

    ``scorer`` can be the name of a scikit-learn scorer
    (``"f1_macro"``), an already built scorer or a function
    ``f(y_true, y_pred) -> float``, which is converted with ``make_scorer``.
    """
    _check_task(task)
    if task not in ("classification", "regression"):
        raise ValueError("register_metric only accepts 'classification' and 'regression'.")
    if name in _CATALOG[task] and not overwrite:
        raise ValueError(
            f"Metric '{name}' already exists for {task}. Use overwrite=True to replace it."
        )
    if isinstance(scorer, str):
        scorer = get_scorer(scorer)
    elif not hasattr(scorer, "_score_func"):
        scorer = make_scorer(scorer, greater_is_better=greater_is_better)
    _CATALOG[task][name] = MetricSpec(name, scorer, greater_is_better, task)


def get_metrics(task: str, binary: bool = True) -> dict[str, MetricSpec]:
    _check_task(task)
    metrics = dict(_CATALOG[task])
    if task == "classification" and not binary and "AUC" in metrics:
        # Binary AUC is not valid for multiclass; the one-vs-rest version is used.
        metrics["AUC"] = MetricSpec("AUC", get_scorer("roc_auc_ovr_weighted"), True, task)
    return metrics


_c = "classification"
register_metric("Accuracy", "accuracy", _c)
register_metric("AUC", "roc_auc", _c)
register_metric("Recall", "recall_weighted", _c)
register_metric("Precision", "precision_weighted", _c)
register_metric("F1", "f1_weighted", _c)

_r = "regression"
register_metric("MAE", "neg_mean_absolute_error", _r, greater_is_better=False)
register_metric("RMSE", "neg_root_mean_squared_error", _r, greater_is_better=False)
register_metric("R2", "r2", _r)
