"""Catálogo de métricas usadas en la validación cruzada.

Cada métrica se asocia a un *scorer* de scikit-learn. Para las métricas de error
(MAE, RMSE...) scikit-learn devuelve valores negativos; aquí se guardan con
``greater_is_better=False`` y se les da la vuelta al mostrar la tabla.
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
    """Añade una métrica.

    ``scorer`` puede ser el nombre de un scorer de scikit-learn
    (``"f1_macro"``), un scorer ya construido o una función
    ``f(y_true, y_pred) -> float``, que se convierte con ``make_scorer``.
    """
    _check_task(task)
    if task not in ("classification", "regression"):
        raise ValueError("register_metric solo admite 'classification' y 'regression'.")
    if name in _CATALOG[task] and not overwrite:
        raise ValueError(
            f"Ya existe la métrica '{name}' para {task}. Usa overwrite=True para reemplazarla."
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
        # El AUC binario no vale para multiclase; se usa la versión one-vs-rest.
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
