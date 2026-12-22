"""Choice of the classification threshold by cross-validation."""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats

from ._result import PlotResult, as_model, finish
from ._style import BLUE, COLORS, GREEN, RED

__all__ = ["ThresholdResult", "cv_threshold"]


@dataclass(repr=False)
class ThresholdResult(PlotResult):
    """Result of ``cv_threshold``.

    Attributes
    ----------
    table : pandas.DataFrame
        Mean of each metric over the folds for each threshold.
    figure : matplotlib.figure.Figure
        Metrics by threshold.
    threshold : float
        Chosen threshold.
    summary : pandas.DataFrame
        Mean, SD and confidence interval of each metric with threshold 0.5 and
        with the chosen one.
    criterion : str
        Criterion used.
    folds : pandas.DataFrame
        Value of each metric in each fold for each threshold.
    """

    threshold: float = 0.5
    summary: pd.DataFrame = field(default=None)
    criterion: str = ""
    folds: pd.DataFrame = field(default=None)


def cv_threshold(model, X: pd.DataFrame, y, thresholds=None, criterion: str = "Balanced Accuracy",
                 metrics=("Recall", "Specificity", "Precision", "Balanced Accuracy"), folds: int = 10,
                 seed: int = 42, confidence: float = 0.95, n_jobs: int | None = None,
                 show: bool = True) -> ThresholdResult:
    """Choose the threshold of a binary classifier by cross-validation.

    The model is trained in each fold and the metrics are computed on the
    held-out part for every threshold, so the threshold is chosen without
    looking at the test sample (``evaluate_predict`` draws the same curve on
    test, for illustration). The result can be passed to
    ``evaluate_predict(threshold=)`` and ``predict_model(threshold=)``.

    Parameters
    ----------
    model : TrainedModel or result that contains one
        Trained binary classifier with probabilities.
    X : pandas.DataFrame
        Training predictors.
    y : array-like
        Training response.
    thresholds : float or sequence of float, optional
        Thresholds evaluated (0.01, 0.02, ..., 0.99 by default). With a single
        value, that threshold is evaluated instead of chosen.
    criterion : str
        Metric maximised by the chosen threshold. ``"Balanced Accuracy"`` (the
        default) is equivalent to the Youden index; ``"F1"`` looks for a balance
        between precision and recall. ``"equal"`` chooses the threshold where
        sensitivity and specificity coincide.
    metrics : sequence of str
        Metrics in the tables and in the plot.
    folds : int
        Cross-validation folds.
    seed : int
        Seed of the folds.
    confidence : float
        Level of the confidence intervals.
    n_jobs : int, optional
        Parallel processes (``-1`` = all cores).
    show : bool
        Show the summary and the plot.

    Returns
    -------
    ThresholdResult
        With ``threshold``, ``summary``, ``table`` and ``figure``.
    """
    import matplotlib.pyplot as plt
    from joblib import Parallel, delayed

    from .binary import _fit, _positive_scores
    from .curves import _context_of, _Fixed

    model = as_model(model)
    if model.task != "binary":
        raise ValueError("cv_threshold is only for binary classification. With more classes, use "
                         "EqualPriorClassifier or class_weight='balanced'.")
    if not hasattr(model.pipeline, "predict_proba"):
        raise ValueError(f"{model.name} does not compute probabilities.")
    ctx = _context_of(model, X, y, folds)
    ts = np.round(np.linspace(0.01, 0.99, 99), 2) if thresholds is None else np.unique(np.atleast_1d(thresholds))
    if len(ts) == 0 or ts.min() <= 0 or ts.max() >= 1:
        raise ValueError("The thresholds must be between 0 and 1.")
    grid = np.union1d(ts, [0.5])
    names = list(dict.fromkeys(ctx.resolve(m) for m in metrics))
    if any(ctx.spec(m).needs != "pred" for m in names):
        raise ValueError("metrics only accepts metrics of the predicted class: AUC, Brier or Log-loss "
                         "do not depend on the threshold.")
    equal = criterion == "equal"
    crit = None if equal else ctx.resolve(criterion)
    if crit is not None and ctx.spec(crit).needs != "pred":
        raise ValueError(f"{crit} does not depend on the threshold: choose another criterion.")
    wanted = list(dict.fromkeys(names + (["Recall", "Specificity"] if equal else [crit])))
    sw = ctx.sw_all if model.weighting == "sample_weight" else None
    base = model.unfitted()

    def one(tr, te):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m = _fit(base, ctx.X.iloc[tr], ctx.y[tr], None if sw is None else sw[tr])
            p = _positive_scores(m, ctx.X.iloc[te], proba_only=True)
            return [list(ctx.score(_Fixed((p >= t).astype(int)), None, ctx.y[te], wanted).values()) for t in grid]

    res = np.array(Parallel(n_jobs=n_jobs)(delayed(one)(tr, te) for tr, te in ctx.splitter(int(folds), seed)))
    mean = pd.DataFrame(res.mean(axis=0), index=pd.Index(grid, name="Threshold"), columns=wanted)
    candidates = mean.loc[ts]
    if len(ts) == 1:
        best = float(ts[0])
    elif equal:
        best = float((candidates["Recall"] - candidates["Specificity"]).abs().idxmin())
    else:
        c = candidates[crit]
        best = float(c.idxmax() if ctx.spec(crit).greater_is_better else c.idxmin())
    k = res.shape[0]
    q = stats.t.ppf(0.5 + confidence / 2, k - 1) / np.sqrt(k)
    rows = []
    for t in dict.fromkeys([0.5, best]):
        i = int(np.flatnonzero(grid == t)[0])
        for m in names:
            v = res[:, i, wanted.index(m)]
            lo, hi = ctx.spec(m).bounds or (None, None)
            rows.append({"Threshold": t, "Metric": m, "Mean": v.mean(), "SD": v.std(ddof=1),
                         "Lower": np.clip(v.mean() - q * v.std(ddof=1), lo, hi),
                         "Upper": np.clip(v.mean() + q * v.std(ddof=1), lo, hi)})
    summary = pd.DataFrame(rows).set_index(["Threshold", "Metric"]).round(4)
    fold_table = pd.concat({float(t): pd.DataFrame(res[:, i], columns=wanted, index=[f"Fold {j}" for j in range(1, k + 1)])
                            for i, t in enumerate(grid)}, names=["Threshold", "Fold"]).round(4)

    fig = None
    if len(ts) > 1:
        fig, ax = plt.subplots(figsize=(7, 4.1))
        palette = [BLUE, GREEN, COLORS[1], COLORS[3], *COLORS[5:]]
        for i, m in enumerate(names):
            ax.plot(candidates.index, candidates[m], lw=2, color=palette[i % len(palette)], label=m)
        ax.axvline(0.5, color="black", lw=0.8, alpha=0.5)
        ax.axvline(best, color=RED, ls="--", lw=1.6, label=f"Chosen: {best:.2f}")
        ax.set_xlabel(f"Classification threshold (probability of {model.pos_label})")
        ax.set_ylabel(f"Mean over {k} folds")
        ax.set_xlim(0, 1)
        ax.set_title(f"Metrics by threshold in cross-validation: {model.name}", fontsize=10.5)
        ax.legend(fontsize=8.5)
        ax.grid(alpha=0.3)
        fig.tight_layout()
    label = "sensitivity = specificity" if equal else f"best {crit}"
    if show and len(ts) > 1:
        print(f"Chosen threshold: {best:.2f} ({label} in {k}-fold stratified CV)")
    finish(fig, summary, f"Metrics with threshold 0.5 and {best:g} ({confidence:.0%} CI over {k} folds)", show)
    return ThresholdResult(candidates[names].round(4), fig, threshold=best, summary=summary,
                           criterion=label, folds=fold_table)
