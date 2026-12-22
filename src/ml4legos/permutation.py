"""Permutation importance, valid for any model."""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ._result import PlotResult, as_model, finish
from ._style import BLUE, polar_grid, sign_handles, signed_star, star_layout

__all__ = ["PermutationResult", "variable_permutation"]


@dataclass(repr=False)
class PermutationResult(PlotResult):
    """Result of ``variable_permutation``.

    Attributes
    ----------
    table : pandas.DataFrame
        Mean and SD of the loss of each predictor, from largest to smallest.
    figure : matplotlib.figure.Figure or None
        Star plot (``None`` with fewer than three predictors).
    values : pandas.DataFrame
        Loss in each repetition (rows) for each predictor (columns).
    score : float
        Value of the metric with the original data.
    metric : str
        Metric used.
    """

    values: pd.DataFrame = field(default=None)
    score: float = np.nan
    metric: str = ""


def variable_permutation(model, X: pd.DataFrame, y, metric: str | None = None, repeats: int = 20,
                         seed: int = 42, n_jobs: int | None = None, title: str | None = None,
                         show: bool = True) -> PermutationResult:
    """Importance of each predictor by permutation, for any model.

    The values of a predictor are shuffled among the cases, which breaks its
    relationship with the response, and the metric is computed again: the more
    it gets worse, the more the model depends on that predictor. It is repeated
    ``repeats`` times and averaged. It only needs the predictions, so it works
    with models without coefficients or feature importances (K neighbours, QDA,
    Naive Bayes, SVM with kernel, ensembles...), and it works on the original
    predictors: a factor is shuffled as a whole.

    It should be computed on the test sample. If two predictors carry the same
    information, shuffling one of them hardly changes the metric, because the
    model still has the other.

    Parameters
    ----------
    model : TrainedModel or result that contains one
        Trained model.
    X : pandas.DataFrame
        Predictors, unpreprocessed if the model carries its own preprocessing.
    y : array-like
        Observed response.
    metric : str, optional
        Metric. By default, Balanced Accuracy in classification and SMAPE in
        regression.
    repeats : int
        Permutations of each predictor.
    seed : int
        Seed of the permutations.
    n_jobs : int, optional
        Parallel processes (``-1`` = all cores).
    title : str, optional
        Title of the plot.
    show : bool
        Show the table and the plot.

    Returns
    -------
    PermutationResult
        With ``table``, ``figure``, ``values`` and ``score``. In the star plot,
        green vertices are predictors that help the model and red ones,
        predictors that only add noise.
    """
    from joblib import Parallel, delayed

    from .importance import _variables
    from .prediction import _ctx, _encode

    model = as_model(model)
    if int(repeats) < 1:
        raise ValueError("repeats must be at least 1.")
    used = _variables(model)
    missing = [c for c in used if c not in X.columns]
    if missing:
        raise ValueError(f"X is missing predictors of the model: {missing}.")
    X = X.reset_index(drop=True)
    variables = [c for c in X.columns if c in set(used)]
    yy = _encode(model, y)
    if len(yy) != len(X):
        raise ValueError(f"X has {len(X)} rows and y has {len(yy)}.")
    ctx = _ctx(model, X, yy)
    metric = ctx.resolve(metric or ("SMAPE" if model.task == "regression" else "Balanced Accuracy"))
    sign = 1 if ctx.spec(metric).greater_is_better else -1
    cols = getattr(model.pipeline, "feature_names_in_", None)
    data = X[list(cols)] if cols is not None else X

    def score(D):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return ctx.score(model.pipeline, D, yy, [metric])[metric]

    base = score(data)
    if np.isnan(base):
        raise ValueError(f"{metric} cannot be computed with {model.name}.")
    rng = np.random.default_rng(seed)
    perms = [rng.permutation(len(X)) for _ in range(int(repeats) * len(variables))]

    def one(c, perm):
        D = data.copy()
        D[c] = data[c].take(perm).set_axis(data.index)
        return sign * (base - score(D))

    jobs = [(c, perms[i * int(repeats) + r]) for i, c in enumerate(variables) for r in range(int(repeats))]
    drops = np.array(Parallel(n_jobs=n_jobs)(delayed(one)(c, p) for c, p in jobs)).reshape(len(variables), -1)
    word = "drop" if sign == 1 else "increase"
    col = f"Mean {metric} {word} when shuffled"
    values = pd.DataFrame(drops.T, columns=variables, index=pd.RangeIndex(1, int(repeats) + 1, name="Repetition"))
    table = pd.DataFrame({col: drops.mean(axis=1), "SD": drops.std(axis=1, ddof=1 if repeats > 1 else 0)},
                         index=pd.Index(variables, name="Predictor"))
    fig = None
    if len(variables) >= 3 and np.abs(table[col]).max() > 0:
        size = 5.6 if len(variables) <= 12 else 6.8
        fig, axes, _ = polar_grid(1, 1, size, size)
        big = np.abs(table[col]).max()
        step = 10.0 ** np.floor(np.log10(big))
        ticks = [t * step for t in (0.1, 0.25, 0.5, 1, 2, 4, 7)]
        signed_star(axes[0], variables, table[col].to_numpy(), color=BLUE, fmt="{:+.3f}" if big < 10 else "{:+.1f}",
                    ticks=ticks, tick_fmt="{:.2g}", min_label=0.15 * big)
        fig.legend(handles=sign_handles(f"{metric} gets worse (the predictor helps)",
                                        f"{metric} improves (the predictor only adds noise)"),
                   loc="lower center", ncol=1, fontsize=9, frameon=False)
        axes[0].set_title(f"{title or f'Permutation importance: {model.name}'}\n(radius = {word} in {metric} when "
                          "shuffled, square-root scale)", fontsize=10.5, pad=20)
        star_layout(fig)
    table = table.sort_values(col, ascending=False, kind="stable").round(4)
    if show:
        print(f"Permutation importance of {model.name}: {metric} = {base:.4f} with the original data (n = {len(X)}); "
              f"{word} when each predictor is shuffled, {int(repeats)} repetitions")
    finish(fig, table, "Permutation importance (highest first; <= 0: the predictor does not help)", show)
    return PermutationResult(table, fig, values=values, score=float(base), metric=metric)
