"""Choice of the members of an ensemble of models."""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ._result import PlotResult, as_model, as_models, finish
from ._style import BLUE, COLORS, GREEN, GREY, RED

__all__ = ["CommitteeResult", "model_diversity", "select_ensemble"]


def _cv_outputs(models, X, y, folds, seed, n_jobs, proba):
    """Predictions of each model on the held-out part of each fold."""
    from joblib import Parallel, delayed

    from .binary import _fit, _proba_matrix
    from .curves import _context_of

    ctxs = {n: _context_of(m, X, y, folds) for n, m in models.items()}
    ctx = next(iter(ctxs.values()))
    if any(c.kind != ctx.kind or list(c.classes) != list(ctx.classes) for c in ctxs.values()):
        raise ValueError("All the models must solve the same problem.")
    splits = ctx.splitter(int(folds), seed)

    def one(m, tr, te):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sw = ctx.sw_all[tr] if m.weighting == "sample_weight" else None
            f = _fit(m.unfitted(), ctx.X.iloc[tr], ctx.y[tr], sw)
            if proba and ctx.kind != "regression":
                return _proba_matrix(f, ctx.X.iloc[te], len(ctx.classes))
            return np.asarray(f.predict(ctx.X.iloc[te])).ravel()

    res = Parallel(n_jobs=n_jobs)(delayed(one)(m, tr, te) for m in models.values() for tr, te in splits)
    k = len(splits)
    return ctx, splits, {n: res[i * k:(i + 1) * k] for i, n in enumerate(models)}


def model_diversity(models, X: pd.DataFrame, y, folds: int = 10, seed: int = 42, n_jobs: int | None = None,
                    show: bool = True) -> PlotResult:
    """How much the models of an ensemble complement each other.

    An ensemble only improves on its members if they fail in different cases.
    With cross-validation predictions, the correlation between the errors of each
    pair of models is computed (the lower, the better they complement each
    other), as well as the share of cases that both misclassify.

    Parameters
    ----------
    models : list or dict
        At least two trained models; a dictionary ``{name: model}`` gives the names.
    X : pandas.DataFrame
        Training predictors.
    y : array-like
        Training response.
    folds : int
        Cross-validation folds.
    seed : int
        Seed of the folds.
    n_jobs : int, optional
        Parallel processes (``-1`` = all cores).
    show : bool
        Show the table and the plot.

    Returns
    -------
    PlotResult
        ``table`` has the correlations between errors (residuals in regression)
        and, in the last column, the accuracy (or RMSE) of each model.
    """
    import matplotlib.pyplot as plt

    models = {n: as_model(m) for n, m in as_models(models).items()}
    if len(models) < 2:
        raise ValueError("At least two models are needed.")
    ctx, splits, out = _cv_outputs(models, X, y, folds, seed, n_jobs, proba=False)
    truth = np.concatenate([ctx.y[te] for _, te in splits])
    reg = ctx.kind == "regression"
    err = pd.DataFrame({n: (np.concatenate(v) - truth) if reg else (np.concatenate(v).astype(int) != truth).astype(float)
                        for n, v in out.items()})
    corr = err.corr()
    panels = [(corr, "Correlation between the errors", "coolwarm", -1, 1, "{:.2f}")]
    if not reg:
        both = pd.DataFrame(err.T.to_numpy() @ err.to_numpy() / len(err), index=corr.index, columns=corr.columns)
        panels.append((both, "Share of cases that both misclassify\n(diagonal: error rate of each model)", "Reds",
                       0, max(both.to_numpy().max(), 1e-9), "{:.3f}"))
    k = len(models)
    side = max(3.8, 0.7 * k + 1.8)
    fig, axes = plt.subplots(1, len(panels), figsize=((side + 1) * len(panels), side), squeeze=False)
    for ax, (M, name, cmap, lo, hi, fmt) in zip(axes[0], panels):
        A = M.to_numpy()
        ax.imshow(A, cmap=cmap, vmin=lo, vmax=hi)
        for i in range(k):
            for j in range(k):
                strong = (abs(A[i, j]) if lo < 0 else A[i, j] / hi) > 0.65
                ax.text(j, i, fmt.format(A[i, j]), ha="center", va="center", fontsize=8.5,
                        color="white" if strong else "black")
        ax.set_xticks(range(k), M.columns, rotation=35, ha="right", fontsize=8.5)
        ax.set_yticks(range(k), M.index, fontsize=8.5)
        ax.set_title(name, fontsize=10)
    fig.tight_layout()
    table = corr.round(3)
    table["CV RMSE" if reg else "CV accuracy"] = (np.sqrt((err ** 2).mean()) if reg else 1 - err.mean()).round(4)
    table.index.name = "Model"
    finish(fig, table, "Correlation between the errors of the models (lower = they complement each other better)", show)
    return PlotResult(table, fig)


@dataclass(repr=False)
class CommitteeResult(PlotResult):
    """Result of ``select_ensemble``.

    Attributes
    ----------
    table : pandas.DataFrame
        Metric of the ensemble at each step, when each model is added.
    figure : matplotlib.figure.Figure
        Metric by size of the ensemble.
    selected : list of str
        Models chosen, in the order in which they entered.
    individual : pandas.DataFrame
        Cross-validation metric of each model alone.
    model : TrainedModel
        Voting ensemble with the chosen models, trained on the whole sample (if
        only one is chosen, that model).
    metric : str
        Metric used.
    """

    selected: list = field(default_factory=list)
    individual: pd.DataFrame = field(default=None)
    model: object = None
    metric: str = ""


def select_ensemble(models, X: pd.DataFrame, y, metric: str | None = None, rule: str = "best", folds: int = 10,
                    seed: int = 42, n_jobs: int | None = None, show: bool = True) -> CommitteeResult:
    """Choose which models form a voting ensemble, by forward selection.

    It starts with the best model and at each step adds the one that most
    improves the cross-validation metric of the ensemble (mean of the
    probabilities; mean of the predictions in regression). Each model is
    trained only once per fold, so trying many ensembles is cheap.

    The metric of the chosen ensemble is somewhat optimistic, because it has
    been used to choose it: evaluate the final model on the test sample.

    Parameters
    ----------
    models : list or dict
        At least two trained models; a dictionary ``{name: model}`` gives the names.
    X : pandas.DataFrame
        Training predictors.
    y : array-like
        Training response.
    metric : str, optional
        Metric. By default, Balanced Accuracy in classification and SMAPE in
        regression.
    rule : {"best", "one_se"}
        ``"best"``: the ensemble with the best mean. ``"one_se"``: the smallest
        one within one standard error of the best.
    folds : int
        Cross-validation folds.
    seed : int
        Seed of the folds.
    n_jobs : int, optional
        Parallel processes (``-1`` = all cores).
    show : bool
        Show the tables and the plot.

    Returns
    -------
    CommitteeResult
        With ``table``, ``selected``, ``individual`` and ``model``.
    """
    import matplotlib.pyplot as plt

    from .curves import _Fixed
    from .training import model_ensemble

    if rule not in ("best", "one_se"):
        raise ValueError("rule must be 'best' or 'one_se'.")
    models = {n: as_model(m) for n, m in as_models(models).items()}
    if len(models) < 2:
        raise ValueError("At least two models are needed.")
    lacking = [n for n, m in models.items() if m.task != "regression" and not hasattr(m.pipeline, "predict_proba")]
    if lacking:
        raise ValueError(f"These models do not compute probabilities: {lacking}. "
                         "For an SVM use SVMClassifier.")
    ctx, splits, out = _cv_outputs(models, X, y, folds, seed, n_jobs, proba=True)
    reg = ctx.kind == "regression"
    metric = ctx.resolve(metric or ("SMAPE" if reg else "Balanced Accuracy"))
    greater = ctx.spec(metric).greater_is_better

    def score(members):
        vals = []
        for f, (_, te) in enumerate(splits):
            P = np.mean([out[n][f] for n in members], axis=0)
            fixed = _Fixed(P) if reg else _Fixed(P.argmax(axis=1), P, np.arange(P.shape[1]))
            vals.append(ctx.score(fixed, ctx.X.iloc[te], ctx.y[te], [metric])[metric])
        return np.asarray(vals, dtype=float)

    pick = max if greater else min
    alone = {n: score([n]) for n in models}
    members, steps = [], []
    while len(members) < len(models):
        options = {n: score(members + [n]) for n in models if n not in members}
        new = pick(options, key=lambda n: options[n].mean())
        members.append(new)
        v = options[new]
        steps.append({"Added": new, "Mean": v.mean(), "SD": v.std(ddof=1), "SE": v.std(ddof=1) / np.sqrt(len(v))})
    table = pd.DataFrame(steps, index=pd.RangeIndex(1, len(steps) + 1, name="Models"))
    best = int(table["Mean"].idxmax() if greater else table["Mean"].idxmin())
    limit = table.loc[best, "Mean"] + (-1 if greater else 1) * table.loc[best, "SE"]
    ok = table["Mean"] >= limit if greater else table["Mean"] <= limit
    one_se = int(table.index[ok].min())
    k = best if rule == "best" else one_se
    table["Selected"] = ["*" if i <= k else "" for i in table.index]
    table = table.round(4)
    selected = members[:k]
    individual = pd.DataFrame({"Mean": {n: v.mean() for n, v in alone.items()},
                               "SD": {n: v.std(ddof=1) for n, v in alone.items()}}
                              ).sort_values("Mean", ascending=not greater).round(4)
    individual.index.name = "Model"

    fig, ax = plt.subplots(figsize=(max(6.4, 0.8 * len(table) + 2.5), 4.2))
    ax.errorbar(table.index, table["Mean"], yerr=table["SE"], fmt="o-", color=BLUE, ecolor=GREY, capsize=3,
                label="CV mean ± 1 SE")
    ax.axhline(individual["Mean"].iloc[0], color=COLORS[1], ls=":", lw=1.4, label=f"Best model alone ({individual.index[0]})")
    if best != k:
        ax.axvline(best, color=GREEN, ls="--", label=f"Best mean: {best}")
    ax.axvline(k, color=RED, lw=1.6, label=f"Chosen: {k} model{'s' if k > 1 else ''}")
    ax.set_xticks(table.index, [f"+ {n}" for n in table["Added"]], rotation=30, ha="right", fontsize=8.5)
    ax.set_xlabel("Model added at each step")
    ax.set_ylabel(metric)
    ax.set_title(f"{metric} of the ensemble as models are added ({folds}-fold CV)", fontsize=10.5)
    ax.legend(fontsize=8.5)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()

    if k == 1:
        final = models[selected[0]]
    else:
        ids = [models[n].rename(n) for n in selected]
        final = model_ensemble(ids, X, y, method="voting", seed=seed, show=False,
                               task="regression" if reg else "classification", pos_label=ctx.pos_label)
    if show:
        print(f"Forward selection of the ensemble, {folds}-fold CV; rule: "
              f"{'best mean' if rule == 'best' else 'fewest models within one SE of the best mean'}")
        print(f"Chosen ({k} of {len(models)}): {', '.join(selected)}")
        finish(None, individual, f"{metric} of each model alone", True)
    finish(fig, table, f"{metric} of the ensemble at each step (* = chosen)", show)
    return CommitteeResult(table, fig, selected=selected, individual=individual, model=final, metric=metric)
