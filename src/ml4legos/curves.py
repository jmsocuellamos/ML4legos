"""Curves to understand and choose a model.

* ``hyperparameter_curve``: metric on training and validation for each value of
  a hyperparameter.
* ``calibration_curves``: whether the predicted probabilities can be trusted.
* ``staged_curves``: metric of a boosting model as trees are added.
* ``oob_curve``: out-of-bag estimate of a forest or a bagging by number of models.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import clone

from ._pipes import final_estimator, transformers
from ._result import PlotResult, as_model, as_models, finish
from ._style import BLUE, COLORS, GREEN, GREY, PURPLE, RED

__all__ = ["CurveResult", "calibration_curves", "hyperparameter_curve", "oob_curve", "staged_curves"]

# End of the range that gives the simplest model
_SIMPLER = {"C": "low", "alpha": "high", "n_neighbors": "high", "reg_param": "high", "lam": "high",
            "shrinkage": "high", "max_depth": "low", "max_leaf_nodes": "low", "num_leaves": "low",
            "min_samples_leaf": "high", "min_samples_split": "high", "ccp_alpha": "high",
            "var_smoothing": "high", "learning_rate": "low", "degree": "low", "l2_regularization": "high",
            "reg_lambda": "high", "n_estimators": "low", "max_iter": "low"}


@dataclass(repr=False)
class CurveResult(PlotResult):
    """Result of ``hyperparameter_curve``.

    Attributes
    ----------
    table : pandas.DataFrame
        For each value: mean on training and on validation, and SD and standard
        error of the validation.
    figure : matplotlib.figure.Figure
        Curve.
    best : object
        Value with the best validation mean.
    one_se : object or None
        Simplest value whose mean is within one standard error of the best one.
    param, metric : str
        Hyperparameter and metric.
    """

    best: object = None
    one_se: object = None
    param: str = ""
    metric: str = ""


def _context_of(model, X, y, folds):
    from .binary import _context
    from .training import _class_weight_arg

    ctx = _context(X, y, "regression" if model.task == "regression" else "classification", model.pos_label,
                   True if model.has_preprocessor else None, _class_weight_arg(model), folds)
    if model.task != ctx.kind or (model.classes and list(model.classes) != list(ctx.classes)):
        raise ValueError(f"{model.name} was trained for another problem or with other classes.")
    return ctx


def _log_axis(ax, x):
    if len(x) > 2 and np.min(x) > 0 and np.max(x) / np.min(x) > 50:
        ax.set_xscale("log")


def hyperparameter_curve(model, X: pd.DataFrame, y, param: str, values, metric: str | None = None,
                         folds: int = 10, seed: int = 42, simpler: str | None = None, n_jobs: int | None = None,
                         ax=None, title: str | None = None, show: bool = True) -> CurveResult:
    """Metric on training and validation for each value of a hyperparameter.

    For each value the model is trained in each cross-validation fold and
    evaluated on the training part and on the held-out part. Where both curves
    are low the model is too simple; where the training one is much better than
    the validation one, it overfits. The best value and the simplest value whose
    mean is within one standard error of the best (the *one standard error
    rule*) are marked.

    Parameters
    ----------
    model : TrainedModel or result that contains one
        Trained model, whose other hyperparameters do not change.
    X : pandas.DataFrame
        Training predictors.
    y : array-like
        Training response.
    param : str
        Hyperparameter (scikit-learn name, without prefix): ``"C"``,
        ``"n_neighbors"``, ``"max_depth"``...
    values : sequence
        Values tried.
    metric : str, optional
        Metric. By default, Balanced Accuracy in classification and SMAPE in
        regression.
    folds : int
        Cross-validation folds.
    seed : int
        Seed of the folds.
    simpler : {"low", "high"}, optional
        Which end of the values gives the simplest model. It is known for the
        usual hyperparameters (``C``, ``n_neighbors``, ``max_depth``...); if it
        is not, the one standard error rule is not applied.
    n_jobs : int, optional
        Parallel processes (``-1`` = all cores).
    ax : matplotlib.axes.Axes, optional
        Axes to draw on.
    title : str, optional
        Title of the plot.
    show : bool
        Show the table and the plot.

    Returns
    -------
    CurveResult
        With ``table``, ``figure``, ``best`` and ``one_se``.
    """
    import matplotlib.pyplot as plt
    from joblib import Parallel, delayed

    from .binary import _fit

    model = as_model(model)
    values = list(values)
    if not values:
        raise ValueError("values is empty.")
    if simpler not in (None, "low", "high"):
        raise ValueError("simpler must be 'low', 'high' or None.")
    base = model.unfitted()
    valid = base.named_steps["model"].get_params(deep=True)
    if param not in valid:
        raise ValueError(f"Unknown hyperparameter for {model.name}: {param!r}. Available: {sorted(valid)[:30]}")
    ctx = _context_of(model, X, y, folds)
    metric = ctx.resolve(metric or ("SMAPE" if ctx.kind == "regression" else "Balanced Accuracy"))
    greater = ctx.spec(metric).greater_is_better
    sw = ctx.sw_all if model.weighting == "sample_weight" else None
    splits = ctx.splitter(int(folds), seed)

    def one(v, tr, te):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m = _fit(clone(base).set_params(**{f"model__{param}": v}), ctx.X.iloc[tr], ctx.y[tr],
                     None if sw is None else sw[tr])
            return [ctx.score(m, ctx.X.iloc[i], ctx.y[i], [metric])[metric] for i in (tr, te)]

    res = np.array(Parallel(n_jobs=n_jobs)(delayed(one)(v, tr, te) for v in values for tr, te in splits),
                   dtype=float).reshape(len(values), len(splits), 2)
    train, val = res[:, :, 0].mean(axis=1), res[:, :, 1].mean(axis=1)
    if np.isnan(val).all():
        raise ValueError(f"{metric} cannot be computed with {model.name}.")
    sd = res[:, :, 1].std(axis=1, ddof=1)
    se = sd / np.sqrt(len(splits))
    ib = int(np.nanargmax(val) if greater else np.nanargmin(val))
    numeric = all(isinstance(v, (int, float, np.number)) and not isinstance(v, bool) for v in values)
    gamma_rda = param == "gamma" and type(final_estimator(base)).__name__ == "RegularizedDiscriminantAnalysis"
    simpler = simpler or ("high" if gamma_rda else "low" if param == "gamma" else _SIMPLER.get(param))
    i1 = None
    if numeric and simpler:
        ok = np.flatnonzero(val >= val[ib] - se[ib] if greater else val <= val[ib] + se[ib])
        i1 = int(min(ok, key=lambda i: values[i] if simpler == "low" else -values[i]))
    table = pd.DataFrame({"Train": train, "Validation": val, "SD": sd, "SE": se,
                          "Choice": ["best" if i == ib and i != i1 else "best, 1-SE" if i == ib
                                     else "1-SE" if i == i1 else "" for i in range(len(values))]},
                         index=pd.Index([str(v) for v in values] if not numeric else values, name=param)).round(4)

    fig, ax = (plt.subplots(figsize=(6.8, 3.9)) if ax is None else (ax.figure, ax))
    x = np.asarray(values, dtype=float) if numeric else np.arange(len(values))
    o = np.argsort(x)
    ax.plot(x[o], train[o], "o-", color=BLUE, lw=2, label="Training")
    ax.plot(x[o], val[o], "s--", color=RED, lw=2, label="Validation (± 1 SE)")
    ax.fill_between(x[o], (val - se)[o], (val + se)[o], color=RED, alpha=0.15, lw=0)
    ax.axvline(x[ib], color=GREEN, ls="--", lw=1.5, label=f"Best: {param} = {_text(values[ib])}")
    if i1 is not None and i1 != ib:
        ax.axvline(x[i1], color=PURPLE, ls=":", lw=2, label=f"One-SE rule: {param} = {_text(values[i1])}")
    if numeric:
        _log_axis(ax, x)
    else:
        ax.set_xticks(x, [str(v) for v in values])
    ax.set_xlabel(param)
    ax.set_ylabel(metric)
    ax.set_title(title or f"{model.name}: {metric} by {param} ({folds}-fold CV)", fontsize=10.5)
    ax.legend(fontsize=8.5)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    finish(fig, table, f"{metric} on training and validation by {param}", show)
    return CurveResult(table, fig, best=values[ib], one_se=None if i1 is None else values[i1], param=param,
                       metric=metric)


def _text(v):
    return f"{v:.4g}" if isinstance(v, (float, np.floating)) else str(v)


def calibration_curves(models, X: pd.DataFrame, y, class_=None, bins: int = 8, title: str | None = None,
                       show: bool = True) -> PlotResult:
    """Reliability of the predicted probabilities of one or several models.

    The cases are grouped by their predicted probability (in groups of equal
    size) and the mean predicted probability of each group is compared with the
    observed share of the class. In a well calibrated model both agree and the
    curve follows the diagonal. The histogram shows how the predicted
    probabilities are distributed: if they pile up at 0 and 1, the model is very
    sure of itself.

    Parameters
    ----------
    models : TrainedModel, list or dict
        Trained classifiers with probabilities; a dictionary ``{name: model}``
        gives the names shown.
    X : pandas.DataFrame
        Predictors (those of the test sample).
    y : array-like
        Observed class.
    class_ : optional
        Class whose probability is studied. By default, the positive class in
        binary classification and the first one in multiclass.
    bins : int
        Groups of the reliability diagram.
    title : str, optional
        Title of the plot.
    show : bool
        Show the table and the plot.

    Returns
    -------
    PlotResult
        ``table`` has, for each model, the Brier score and the log-loss of the
        class against the rest and the percentage of cases with a probability
        above 0.99 or below 0.01.
    """
    import matplotlib.pyplot as plt
    from sklearn.calibration import calibration_curve
    from sklearn.metrics import brier_score_loss, log_loss

    from .prediction import _as_frame

    models = {n: as_model(m) for n, m in as_models(models).items()}
    first = next(iter(models.values()))
    if first.task == "regression":
        raise ValueError("calibration_curves is only for classification.")
    if class_ is None:
        class_ = first.pos_label if first.task == "binary" else first.classes[0]
    pos = np.asarray(pd.Series(np.asarray(y)) == class_)
    if not pos.any() or pos.all():
        raise ValueError(f"Class {class_!r} must have some cases in y, and not all of them.")
    fig, ax = plt.subplots(1, 2, figsize=(10.8, 4))
    ax[0].plot([0, 1], [0, 1], color=GREY, ls="--", label="Perfect calibration")
    rows = {}
    for i, (n, m) in enumerate(models.items()):
        p = m.predict_proba(_as_frame(m, X))
        if class_ not in p.columns:
            raise ValueError(f"{n} does not know class {class_!r}.")
        p, color = p[class_].to_numpy(), COLORS[i % len(COLORS)]
        obs, pred = calibration_curve(pos, p, n_bins=bins, strategy="quantile")
        ax[0].plot(pred, obs, "o-", color=color, lw=2, label=n)
        ax[1].hist(p, bins=20, range=(0, 1), color=color, alpha=0.45, label=n)
        rows[n] = {"Brier": brier_score_loss(pos, p), "Log-loss": log_loss(pos, np.clip(p, 1e-15, 1 - 1e-15)),
                   "% cases with P > 0.99 or P < 0.01": 100 * np.mean((p > 0.99) | (p < 0.01))}
    ax[0].set_xlabel(f"Mean predicted probability of {class_}")
    ax[0].set_ylabel(f"Observed share of {class_}")
    ax[0].set_title("Reliability diagram", fontsize=10.5)
    ax[1].set_xlabel(f"Predicted probability of {class_}")
    ax[1].set_ylabel("Cases")
    ax[1].set_title("Distribution of the predicted probability", fontsize=10.5)
    for a in ax:
        a.legend(fontsize=8)
    fig.suptitle(title or "Calibration of the probabilities", fontsize=11.5)
    fig.tight_layout()
    table = pd.DataFrame(rows).T.round(4)
    table.index.name = "Model"
    finish(fig, table, f"Calibration of the probability of {class_}", show)
    return PlotResult(table, fig)


class _Fixed:
    """Predictions already computed, with the interface of a model (to score them)."""

    def __init__(self, pred, proba=None, classes=None):
        self._pred, self._proba = pred, proba
        self.classes_ = classes
        if proba is not None:
            self.predict_proba = lambda X: self._proba

    def predict(self, X):
        return self._pred


def _stages(total, points=60):
    return np.unique(np.round(np.geomspace(1, total, min(points, total))).astype(int))


def _staged(est, Z, regression):
    """Predictions of a boosting model after some numbers of trees: list of (m, output)."""
    name = type(est).__name__
    staged = "staged_predict" if regression else "staged_predict_proba"
    if hasattr(est, staged):
        out = list(getattr(est, staged)(Z))
        return [(int(m), np.asarray(out[m - 1])) for m in _stages(len(out))]
    method = "predict" if regression else "predict_proba"
    if name.startswith("XGB"):
        total, kw = est.get_booster().num_boosted_rounds(), lambda m: {"iteration_range": (0, int(m))}
    elif name.startswith("LGBM"):
        total, kw = est.booster_.current_iteration(), lambda m: {"num_iteration": int(m)}
    elif name.startswith("CatBoost"):
        total, kw = est.tree_count_, lambda m: {"ntree_end": int(m)}
    else:
        raise ValueError(f"{name} is not a boosting model with stages.")
    return [(int(m), np.asarray(getattr(est, method)(Z, **kw(m)))) for m in _stages(total)]


def staged_curves(models, X_train: pd.DataFrame, y_train, X_test: pd.DataFrame, y_test, metric: str | None = None,
                  title: str | None = None, show: bool = True) -> PlotResult:
    """Metric of one or several boosting models as trees are added.

    It uses the models already trained: the predictions with the first ``m``
    trees are obtained without training again. If the test curve gets worse
    while the training one keeps improving, the model has too many trees (or too
    high a learning rate). It works with AdaBoost, Gradient Boosting, Histogram
    Gradient Boosting, XGBoost, LightGBM and CatBoost.

    Parameters
    ----------
    models : TrainedModel, list or dict
        Trained boosting models; a dictionary ``{name: model}`` gives the names.
    X_train, y_train : pandas.DataFrame, array-like
        Training sample.
    X_test, y_test : pandas.DataFrame, array-like
        Test (or validation) sample.
    metric : str, optional
        Metric. By default, Log-loss in classification and RMSE in regression.
    title : str, optional
        Title of the plot.
    show : bool
        Show the table and the plot.

    Returns
    -------
    PlotResult
        ``table`` has, for each model, the number of trees with the best test
        value, that value, and the training and test values with all the trees.
    """
    import matplotlib.pyplot as plt

    from .prediction import _as_frame, _ctx, _encode

    models = {n: as_model(m) for n, m in as_models(models).items()}
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    rows, name_metric = {}, None
    for i, (n, m) in enumerate(models.items()):
        reg = m.task == "regression"
        prep, est, curves = transformers(m.pipeline), m.estimator, {}
        for part, (X, y) in {"Train": (X_train, y_train), "Test": (X_test, y_test)}.items():
            yy, D = _encode(m, y), _as_frame(m, X)
            ctx = _ctx(m, D, yy)
            name_metric = ctx.resolve(metric or ("RMSE" if reg else "Log-loss"))
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                Z = prep.transform(D) if len(prep) else D
                stages = _staged(est, Z, reg)
            curves[part] = [ctx.score(_Fixed(P.ravel()) if reg else _Fixed(P.argmax(axis=1), P, np.arange(P.shape[1])),
                                      D, yy, [name_metric])[name_metric] for _, P in stages]
        trees, te = [s[0] for s in stages], np.asarray(curves["Test"], dtype=float)
        greater = ctx.spec(name_metric).greater_is_better
        b = int(np.nanargmax(te) if greater else np.nanargmin(te))
        color = COLORS[i % len(COLORS)]
        ax.plot(trees, curves["Train"], ls="--", lw=1.2, color=color, alpha=0.8)
        ax.plot(trees, te, lw=2, color=color, label=n)
        ax.scatter(trees[b], te[b], s=55, color=color, edgecolor="black", zorder=5)
        rows[n] = {"Trees": trees[-1], "Best number of trees": trees[b], f"Test {name_metric} (best)": te[b],
                   f"Test {name_metric} (all trees)": te[-1], f"Train {name_metric} (all trees)": curves["Train"][-1]}
    if max(r["Trees"] for r in rows.values()) > 50:
        ax.set_xscale("log")
    ax.set_xlabel("Number of trees")
    ax.set_ylabel(name_metric)
    ax.set_title(title or f"{name_metric} as trees are added: test (solid) and training (dashed)", fontsize=10.5)
    ax.legend(fontsize=8.5, title="● = best on test", title_fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    table = pd.DataFrame(rows).T.round(4)
    table[["Trees", "Best number of trees"]] = table[["Trees", "Best number of trees"]].astype(int)
    table.index.name = "Model"
    finish(fig, table, f"{name_metric} by number of trees", show)
    return PlotResult(table, fig)


def oob_curve(models, X: pd.DataFrame, y, values=(10, 25, 50, 100, 200, 400), metric: str | None = None,
              seed: int = 42, title: str | None = None, show: bool = True) -> PlotResult:
    """Out-of-bag (OOB) estimate by number of models in a forest or a bagging.

    Each tree (or model) is trained with a bootstrap sample, which leaves out
    about 37 % of the cases. Predicting each case only with the models that have
    not seen it gives an honest estimate without cross-validation. The curve
    shows from how many models on the estimate becomes stable.

    Parameters
    ----------
    models : TrainedModel, list or dict
        Random Forest, Extra Trees with ``bootstrap=True`` or bagging
        (``"bag"`` or ``model_ensemble(method="bagging")``).
    X : pandas.DataFrame
        Training predictors.
    y : array-like
        Training response.
    values : sequence of int
        Numbers of models tried. With very few models some cases are not left
        out of any of them, and they are not counted.
    metric : str, optional
        Metric. By default, Balanced Accuracy in classification and RMSE in
        regression.
    seed : int
        Seed used if the model has none.
    title : str, optional
        Title of the plot.
    show : bool
        Show the table and the plot.

    Returns
    -------
    PlotResult
        ``table`` has the OOB estimate of each model (columns) for each number
        of models (rows).
    """
    import matplotlib.pyplot as plt

    from .prediction import _as_frame, _ctx, _encode

    models = {n: as_model(m) for n, m in as_models(models).items()}
    fig, ax = plt.subplots(figsize=(6.8, 3.9))
    out, name_metric = {}, None
    for i, (n, m) in enumerate(models.items()):
        reg, base = m.task == "regression", m.unfitted()[-1]
        p = base.get_params(deep=False)
        if "oob_score" not in p or not p.get("bootstrap", False):
            raise ValueError(f"{n} has no out-of-bag estimate: it needs a forest or a bagging with bootstrap=True.")
        yy, D = _encode(m, y), _as_frame(m, X)
        ctx = _ctx(m, D, yy)
        name_metric = ctx.resolve(metric or ("RMSE" if reg else "Balanced Accuracy"))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            prep = transformers(m.pipeline)
            Z = prep.transform(D) if len(prep) else D
        fit = {"sample_weight": np.array([m._w01[int(c)] for c in yy])} if m.weighting == "sample_weight" else {}
        curve = []
        for B in values:
            est = clone(base).set_params(n_estimators=int(B), oob_score=True)
            if p.get("random_state") is None:
                est.set_params(random_state=seed)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                est.fit(Z, yy, **fit)
                P = np.asarray(est.oob_prediction_ if reg else est.oob_decision_function_, dtype=float)
                seen = np.isfinite(P) if reg else np.isfinite(P).all(axis=1) & (P.sum(axis=1) > 0)
                pred = _Fixed(P[seen]) if reg else _Fixed(P[seen].argmax(axis=1), P[seen], np.arange(P.shape[1]))
                curve.append(ctx.score(pred, D[seen], yy[seen], [name_metric])[name_metric])
        out[n] = curve
        ax.plot(list(values), curve, "o-", lw=2, color=COLORS[i % len(COLORS)], label=n)
    if max(values) / min(values) > 20:
        ax.set_xscale("log")
    ax.set_xticks(list(values), [str(v) for v in values])
    ax.minorticks_off()
    ax.set_xlabel("Number of models")
    ax.set_ylabel(f"{name_metric} (out of bag)")
    ax.set_title(title or "Out-of-bag estimate by number of models", fontsize=10.5)
    ax.legend(fontsize=8.5)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    table = pd.DataFrame(out, index=pd.Index(list(values), name="Models")).round(4)
    finish(fig, table, f"Out-of-bag {name_metric}", show)
    return PlotResult(table, fig)
