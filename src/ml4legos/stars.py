"""Star plots that describe the classes and the weight of the predictors.

* ``class_profiles``: mean profile of the cases of each class.
* ``actual_vs_predicted``: profile of the cases that belong to each class
  against that of the cases that the model assigns to it.
* ``coefficient_star``: weight of each predictor in the equation of a linear
  model, with the sign of its coefficient (green or red).
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy import stats

from ._result import PlotResult, as_model, finish
from ._style import BLACK, BLUE, COLORS, GREY, PURPLE, RED, closed, polar_grid, sign_handles, signed_star, star_layout, wrap

__all__ = ["actual_vs_predicted", "class_profiles", "coefficient_star"]


def _numeric(X, predictors):
    X = pd.DataFrame(X).reset_index(drop=True)
    if predictors is not None:
        missing = [c for c in predictors if c not in X.columns]
        if missing:
            raise ValueError(f"Unknown predictors: {missing}.")
        X = X[list(predictors)]
    num = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c]) and not pd.api.types.is_bool_dtype(X[c])]
    if not num:
        raise ValueError("There are no numeric predictors to draw.")
    return X[num].astype(float), [c for c in X.columns if c not in num]


def _percentile(col, value):
    v = col[~np.isnan(col)]
    return stats.percentileofscore(v, value) if len(v) and np.isfinite(value) else np.nan


def _summary(X, mask, confidence):
    """Mean, SD, confidence interval and percentile of the mean of each predictor in a group."""
    sub = X[mask]
    n = sub.notna().sum()
    mean, sd = sub.mean(), sub.std(ddof=1).fillna(0)
    half = stats.t.ppf((1 + confidence) / 2, np.maximum(n - 1, 1)) * sd / np.sqrt(np.maximum(n, 1))
    half = half.where(n > 1, 0)
    t = pd.DataFrame({"Mean": mean, "SD": sd, "Lower": mean - half, "Upper": mean + half})
    for name, col in (("Percentile", "Mean"), ("_lo", "Lower"), ("_hi", "Upper")):
        t[name] = [_percentile(X[c].to_numpy(), t.loc[c, col]) for c in X.columns]
    return t


def _axes(ax, names, angles):
    ax.plot(np.linspace(0, 2 * np.pi, 200), np.full(200, 50), color=GREY, ls="--", lw=1.1,
            label="Median of the whole sample")
    ax.set_xticks(angles, wrap(names), fontsize=8, linespacing=0.95)
    ax.tick_params(axis="x", pad=6)
    ax.set_ylim(0, 100)
    ax.set_yticks([25, 50, 75], ["25", "50", "75"], fontsize=7, color="#636363")


def _labels(y, order=None):
    y = pd.Series(np.asarray(y, dtype=object)).reset_index(drop=True)
    present = [v for v in pd.unique(y) if not pd.isna(v)]
    if order is not None:
        return y, [c for c in order if c in present] + [c for c in present if c not in order]
    try:
        return y, sorted(present)
    except TypeError:
        return y, sorted(present, key=str)


def _color(i, n):
    return [BLUE, RED][i] if n == 2 else COLORS[i % len(COLORS)]


def _legend(fig, ax, nrow, ncol, title):
    h, lab = ax.get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=ncol, fontsize=9, frameon=False)
    fig.suptitle(title, fontsize=11)
    star_layout(fig)


def class_profiles(X: pd.DataFrame, groups, predictors: list[str] | None = None, confidence: float = 0.95,
                   ncol: int = 2, title: str | None = None, show: bool = True) -> PlotResult:
    """Profile of each class (or of any group) in a star plot.

    Each radius is a numeric predictor and its scale is the percentile (0-100)
    of the mean of the group within the whole sample, so that all the predictors
    share the same scale. The line is the mean of the group, the band its
    confidence interval and the dashed circle the median of the whole sample.
    The predictors where the line moves away from the circle are the ones that
    characterise the group.

    Parameters
    ----------
    X : pandas.DataFrame
        Predictors, unpreprocessed. Only the numeric ones are used.
    groups : array-like
        Group of each case: the observed class, the predicted one, a cluster...
    predictors : list of str, optional
        Predictors drawn, in that order (all the numeric ones by default).
    confidence : float
        Level of the confidence intervals.
    ncol : int
        Stars per row.
    title : str, optional
        Title of the plot.
    show : bool
        Show the table and the plot.

    Returns
    -------
    PlotResult
        ``table`` has, for each group and predictor, the mean, SD, confidence
        interval and percentile. With fewer than three numeric predictors there
        is no plot.
    """
    Xn, left = _numeric(X, predictors)
    g, ids = _labels(groups)
    if len(g) != len(Xn):
        raise ValueError(f"X has {len(Xn)} rows and groups has {len(g)}.")
    parts = {str(c): _summary(Xn, (g == c).to_numpy(), confidence) for c in ids}
    fig = None
    if Xn.shape[1] >= 3:
        ang = np.linspace(0, 2 * np.pi, Xn.shape[1], endpoint=False)
        fig, axes, nrow = polar_grid(len(ids), ncol)
        for i, (ax, c) in enumerate(zip(axes, ids)):
            t, color = parts[str(c)], _color(i, len(ids))
            ax.fill_between(closed(ang), closed(t["_lo"].to_numpy()), closed(t["_hi"].to_numpy()), color=color,
                            alpha=0.3, lw=0, label=f"{confidence:.0%} CI of the mean")
            ax.fill(closed(ang), closed(t["Percentile"].to_numpy()), color=color, alpha=0.08)
            ax.plot(closed(ang), closed(t["Percentile"].to_numpy()), "-o", color=color, lw=2, ms=4, label="Group mean")
            _axes(ax, Xn.columns, ang)
            ax.set_title(f"{c} (n = {int((g == c).sum())})", color=color, pad=16, weight="bold", fontsize=11)
        _legend(fig, axes[0], nrow, 3, f"{title or 'Profile of each class'}\n"
                                       "(axes = percentile of the group mean within the whole sample)")
    table = pd.concat(parts, names=["Group", "Predictor"]).drop(columns=["_lo", "_hi"]).round(3)
    if show and left:
        print(f"Not drawn (not numeric): {', '.join(map(str, left))}")
    finish(fig, table, "Mean, SD, confidence interval and percentile by group", show)
    return PlotResult(table, fig)


def actual_vs_predicted(model, X: pd.DataFrame, y, threshold: float | None = None,
                        predictors: list[str] | None = None, confidence: float = 0.95, ncol: int = 2,
                        title: str | None = None, show: bool = True) -> PlotResult:
    """Profile of the actual classes against that of the classes assigned by the model.

    One star per class. The solid line (with the confidence interval of the
    mean) is the profile of the cases that really belong to the class and the
    dashed black line, that of the cases that the model assigns to it. Each
    radius is a numeric predictor in the percentile scale (0-100) of the whole
    sample. If both lines coincide, the model reproduces the profile of the
    class; if they separate, it assigns to that class cases with another profile.

    Parameters
    ----------
    model : TrainedModel or result that contains one
        Trained classifier.
    X : pandas.DataFrame
        Predictors, unpreprocessed (for example, those of the test sample).
    y : array-like
        Observed class.
    threshold : float, optional
        Binary classification only: probability threshold of the positive class.
    predictors : list of str, optional
        Predictors drawn (by default, the numeric ones that the model uses).
    confidence : float
        Level of the confidence intervals.
    ncol : int
        Stars per row.
    title : str, optional
        Title of the plot.
    show : bool
        Show the table and the plot.

    Returns
    -------
    PlotResult
        ``table`` has the percentile of the mean of each predictor (columns) for
        the actual and the assigned cases of each class, and their number.
    """
    from .importance import _variables
    from .prediction import _as_frame, _encode, _predictor

    model = as_model(model)
    if model.task == "regression":
        raise ValueError("actual_vs_predicted is only for classification.")
    if predictors is None:
        used = set(_variables(model))
        predictors = [c for c in X.columns if c in used]
    Xn, _ = _numeric(X, predictors)
    yt = _encode(model, y)
    if len(yt) != len(Xn):
        raise ValueError(f"X has {len(Xn)} rows and y has {len(yt)}.")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yp = np.asarray(_predictor(model, threshold).predict(_as_frame(model, X))).astype(int)
    draw = Xn.shape[1] >= 3
    K = len(model.classes)
    fig = None
    if draw:
        ang = np.linspace(0, 2 * np.pi, Xn.shape[1], endpoint=False)
        fig, axes, nrow = polar_grid(K, ncol, height=4.7)
    rows = {}
    for k, c in enumerate(model.classes):
        real, pred = yt == k, yp == k
        parts = {"actual": _summary(Xn, real, confidence) if real.any() else None,
                 "assigned": _summary(Xn, pred, confidence) if pred.any() else None}
        for kind, mask in (("actual", real), ("assigned", pred)):
            t = parts[kind]
            values = t["Percentile"] if t is not None else pd.Series(np.nan, index=Xn.columns)
            rows[(str(c), kind)] = {"n": int(mask.sum()), **values.round(1).to_dict()}
        if not draw:
            continue
        ax, color = axes[k], _color(k, K)
        t = parts["actual"]
        if t is not None:
            ax.fill_between(closed(ang), closed(t["_lo"].to_numpy()), closed(t["_hi"].to_numpy()), color=color,
                            alpha=0.25, lw=0, label=f"{confidence:.0%} CI (actual class)")
            ax.plot(closed(ang), closed(t["Percentile"].to_numpy()), "-o", color=color, lw=2.2, ms=4,
                    label="Actual class")
        t = parts["assigned"]
        if t is not None:
            ax.plot(closed(ang), closed(t["Percentile"].to_numpy()), "--s", color=BLACK, lw=1.6, ms=3.5,
                    label="Assigned by the model")
        _axes(ax, Xn.columns, ang)
        ax.set_title(f"{c}\nactual n = {real.sum()} · assigned n = {pred.sum()} · correct = {(real & pred).sum()}",
                     color=color, pad=17, weight="bold", fontsize=10)
    if draw:
        _legend(fig, max(axes, key=lambda a: len(a.lines)), nrow, 2,
                f"{title or f'Actual class vs class assigned by the model: {model.name}'}\n"
                "(axes = percentile of the mean within the whole sample)")
    table = pd.DataFrame(rows).T
    table.index.names = ["Class", "Cases"]
    table["n"] = table["n"].astype(int)
    finish(fig, table, "Percentile of the mean of each predictor (actual vs assigned)", show)
    return PlotResult(table, fig)


def _coefficients(model):
    """Coefficients (outputs x columns), names of the columns and names of the outputs."""
    from .importance import _model_columns

    est = model.estimator
    coef = getattr(est, "coef_", None)
    if coef is None and hasattr(est, "estimator_"):
        coef = getattr(est.estimator_, "coef_", None)
    if coef is None:
        raise ValueError(f"{model.name} has no coefficients: use variable_permutation or shapley_values.")
    coef = np.atleast_2d(np.asarray(coef.toarray() if hasattr(coef, "toarray") else coef, dtype=float))
    if model.task == "regression":
        outputs = ["prediction"]
    elif len(coef) == 1:
        outputs = [str(model.pos_label if model.task == "binary" else model.classes[-1])]
    elif len(coef) == len(model.classes):
        outputs = [str(c) for c in model.classes]
    else:
        outputs = [f"function {i + 1}" for i in range(len(coef))]
    return coef, _model_columns(model, coef.shape[1]), outputs


def _weights_figure(coef, names, titles, ncol, title, positive, negative):
    """Stars with the share of each squared coefficient."""
    total = (coef ** 2).sum(axis=1, keepdims=True)
    weight = 100 * coef ** 2 / np.where(total > 0, total, 1)
    p = len(names)
    if p < 3:
        return weight, None
    fig, axes, nrow = polar_grid(len(coef), ncol, *((6.0, 6.0) if len(coef) == 1 else (4.3, 4.6)))
    for k, ax in enumerate(axes):
        signed_star(ax, names, np.where(coef[k] < 0, -weight[k], weight[k]), reference=100 / p, fmt="{:+.0f}%",
                    color=PURPLE if len(coef) <= 1 else COLORS[k % len(COLORS)], min_label=2)
        ax.set_title(titles[k], weight="bold", pad=18, fontsize=11)
    fig.legend(handles=sign_handles(positive, negative, f"equal weight (100/{p} = {100 / p:.1f}%)"),
               loc="lower center", ncol=2, fontsize=9, frameon=False)
    fig.suptitle(f"{title}\n(% of the sum of squared coefficients; square-root radial scale)", fontsize=11)
    star_layout(fig)
    return weight, fig


def coefficient_star(model, ncol: int = 3, title: str | None = None, show: bool = True) -> PlotResult:
    """Weight of each predictor in the equation of a linear model, in a star plot.

    The weight of a predictor is its squared coefficient divided by the sum of
    all of them (in %), like the contributions of the variables to a principal
    component. The vertex is green if the coefficient is positive (the predictor
    makes the class more likely, or raises the prediction in regression) and red
    if it is negative; the dashed circle is the weight that each predictor would
    have if all weighed the same. In multiclass there is one star per class.

    The coefficients can only be compared if the predictors are standardised,
    as ``preproces_df`` and ``make_preprocessor`` do by default.

    Parameters
    ----------
    model : TrainedModel or result that contains one
        Trained linear model: logistic or linear regression, LDA, linear SVM...
    ncol : int
        Stars per row (multiclass).
    title : str, optional
        Title of the plot.
    show : bool
        Show the table and the plot.

    Returns
    -------
    PlotResult
        ``table`` has the coefficient and the weight (%) of each predictor, from
        the largest to the smallest weight, and the odds ratio in logistic
        regression. With fewer than three predictors there is no plot.
    """
    from .binary import LogisticRegression

    model = as_model(model)
    coef, names, outputs = _coefficients(model)
    raises = "raises the prediction" if model.task == "regression" else "the class is more likely"
    lowers = "lowers the prediction" if model.task == "regression" else "the class is less likely"
    titles = [model.name if model.task == "regression" else f"Class {o}" for o in outputs]
    weight, fig = _weights_figure(coef, names, titles, ncol, title or f"Weight of each predictor: {model.name}",
                                  f"positive coefficient ({raises})", f"negative coefficient ({lowers})")
    logistic = isinstance(model.estimator, LogisticRegression)
    if len(coef) == 1:
        table = pd.DataFrame({"Coefficient": coef[0], "Weight (%)": weight[0]}, index=names)
        if logistic:
            table.insert(1, "Odds ratio", np.exp(coef[0]))
        table = table.sort_values("Weight (%)", ascending=False, kind="stable")
    else:
        table = pd.concat({"Coefficient": pd.DataFrame(coef.T, index=names, columns=outputs),
                           "Weight (%)": pd.DataFrame(weight.T, index=names, columns=outputs)}, axis=1)
        order = np.argsort(-weight.max(axis=0), kind="stable")
        table = table.iloc[order]
    table.index.name = "Predictor"
    table = table.round(3)
    finish(fig, table, f"Coefficients and weight of each predictor ({', '.join(titles)})" if len(titles) == 1
           else "Coefficients and weight of each predictor by class", show)
    return PlotResult(table, fig)
