"""Comparison of several trained models and full review of one of them."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ._result import PlotResult, _is_ours, as_model, as_models, finish

__all__ = ["ModelReview", "review_model", "summarize_models"]

_METRICS = {"binary": ["Accuracy", "Balanced Accuracy", "Recall", "Specificity", "AUC", "Log-loss"],
            "multiclass": ["Accuracy", "Balanced Accuracy", "F1", "Kappa", "AUC", "Log-loss"],
            "regression": ["RMSE", "MAE", "SMAPE", "R2"]}


def summarize_models(models, X_train: pd.DataFrame, y_train, X_test: pd.DataFrame, y_test,
                     metrics: list[str] | None = None, show: bool = True) -> pd.DataFrame:
    """Table with the training and test metrics of several trained models, side by side.

    Useful to close an analysis: the basic model, the one with selected
    predictors, the optimised one, the one with another threshold...

    Parameters
    ----------
    models : list or dict
        Trained models. A dictionary ``{name: model}`` gives the names, and a
        pair ``(model, threshold)`` applies another threshold to a binary model.
    X_train, y_train : pandas.DataFrame, array-like
        Training sample.
    X_test, y_test : pandas.DataFrame, array-like
        Test sample.
    metrics : list of str, optional
        Metrics shown. By default, the most usual ones for the type of problem.
    show : bool
        Show the table.

    Returns
    -------
    pandas.DataFrame
        One row per model with the number of predictors, the threshold (if any
        is used) and each metric on ``Train`` and ``Test``.
    """
    from .importance import _variables
    from .prediction import _as_frame, _ctx, _encode, _predictor

    def is_pair(m):
        return isinstance(m, tuple) and len(m) == 2 and _is_ours(m[0]) and np.isscalar(m[1])

    if is_pair(models):
        models = [models]
    if not isinstance(models, dict):
        models = [models] if _is_ours(models) else list(models)
        thr = [m[1] if is_pair(m) else None for m in models]
        named = as_models([m[0] if is_pair(m) else m for m in models])
        items = [(f"{n} (threshold {t:g})" if t is not None else n, m, t) for (n, m), t in zip(named.items(), thr)]
    else:
        items = [(str(n), *(m if is_pair(m) else (m, None))) for n, m in models.items()]
    if not items:
        raise ValueError("There are no models.")
    any_thr = any(t is not None for *_, t in items)
    rows, names, tasks = {}, None, set()
    for name, m, t in items:
        m = as_model(m)
        tasks.add(m.task)
        if len(tasks) > 1:
            raise ValueError("All the models must solve the same type of problem.")
        pred, scores = _predictor(m, t), {}
        for part, (X, y) in {"Train": (X_train, y_train), "Test": (X_test, y_test)}.items():
            D, yy = _as_frame(m, X), _encode(m, y)
            ctx = _ctx(m, D, yy)
            names = names or [ctx.resolve(k) for k in (metrics or _METRICS[m.task])]
            scores[part] = ctx.score(pred, D, yy, names)
        rows[name] = {("Predictors", ""): len(_variables(m)),
                      **({("Threshold", ""): 0.5 if t is None else t} if any_thr else {}),
                      **{(k, part): scores[part][k] for k in names for part in ("Train", "Test")}}
    table = pd.DataFrame.from_dict(rows, orient="index")
    table.columns = pd.MultiIndex.from_tuples(table.columns)
    table = table.astype(float).round(4)
    table[("Predictors", "")] = table[("Predictors", "")].astype(int)
    table.index.name = "Model"
    if show:
        finish(None, table, "Training and test metrics of each model", True)
    return table


@dataclass
class ModelReview:
    """Result of ``review_model``.

    Attributes
    ----------
    evaluation : EvaluationReport
        Result of ``evaluate_predict``.
    permutation : PermutationResult or None
        Result of ``variable_permutation`` on the test sample.
    coefficients : PlotResult or None
        Result of ``coefficient_star``, in linear models.
    profiles : PlotResult or None
        Result of ``actual_vs_predicted`` (classification).
    regions : PlotResult or None
        Result of ``decision_regions``, in classifiers with two predictors.
    shap : ShapResult or None
        Result of ``shapley_values``, if requested.
    """

    evaluation: object
    permutation: object = None
    coefficients: PlotResult | None = None
    profiles: PlotResult | None = None
    regions: PlotResult | None = None
    shap: object = field(default=None)

    @property
    def metrics(self) -> pd.DataFrame:
        """Training and test metrics."""
        return self.evaluation.metrics

    def __repr__(self) -> str:
        return repr(self.metrics)

    def _repr_html_(self) -> str:
        return self.metrics._repr_html_()


def review_model(model, X_train: pd.DataFrame, y_train, X_test: pd.DataFrame, y_test,
                 threshold: float | None = None, metric: str | None = None, repeats: int = 10,
                 permutation: bool = True, shap: bool = False, learning_curve: bool = True, seed: int = 42,
                 n_jobs: int | None = None, show: bool = True) -> ModelReview:
    """Full review of a trained model with a single call.

    It joins the usual steps of the analysis of a model:

    1. ``evaluate_predict``: training and test metrics, confusion matrix, ROC
       curve, learning curve...
    2. ``coefficient_star``, if the model has coefficients.
    3. ``variable_permutation`` on the test sample.
    4. ``actual_vs_predicted`` on the test sample (classification), or
       ``decision_regions`` if the model only uses two numeric predictors.
    5. ``shapley_values`` on the test sample, only if ``shap=True``.

    Parameters
    ----------
    model : TrainedModel or result that contains one
        Trained model.
    X_train, y_train : pandas.DataFrame, array-like
        Training sample.
    X_test, y_test : pandas.DataFrame, array-like
        Test sample.
    threshold : float, optional
        Binary classification only: threshold of the positive class.
    metric : str, optional
        Metric of the permutation importance.
    repeats : int
        Permutations of each predictor.
    permutation : bool
        Compute the permutation importance.
    shap : bool
        Compute the Shapley values (slow if the model is not a tree model).
    learning_curve : bool
        Compute the learning curve.
    seed : int
        Seed.
    n_jobs : int, optional
        Parallel processes (``-1`` = all cores).
    show : bool
        Show tables and plots.

    Returns
    -------
    ModelReview
        With the result of each step.
    """
    from .importance import _variables, shapley_values
    from .permutation import variable_permutation
    from .prediction import evaluate_predict
    from .regions import decision_regions
    from .stars import actual_vs_predicted, coefficient_star

    model = as_model(model)
    out = ModelReview(evaluate_predict(model, X_train, y_train, X_test, y_test, threshold=threshold, seed=seed,
                                       n_jobs=n_jobs, learning_curve=learning_curve, show=show))
    try:
        out.coefficients = coefficient_star(model, show=show)
    except (ValueError, AttributeError):
        pass  # the model has no coefficients
    if permutation:
        out.permutation = variable_permutation(model, X_test, y_test, metric=metric, repeats=repeats, seed=seed,
                                               n_jobs=n_jobs, show=show)
    if model.task != "regression":
        numeric = [c for c in _variables(model) if pd.api.types.is_numeric_dtype(X_test[c])]
        if len(_variables(model)) == 2 and len(numeric) == 2 and threshold is None:
            out.regions = decision_regions(model, X_test, y_test, show=show)
        elif numeric:
            out.profiles = actual_vs_predicted(model, X_test, y_test, threshold=threshold, show=show)
    if shap:
        out.shap = shapley_values(model, X_test, seed=seed, show=show)
    return out
