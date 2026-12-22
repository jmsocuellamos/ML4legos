"""Tools for discriminant analysis (LDA, QDA and RDA).

* ``check_discriminant``: normality of each class (Mardia) and equality of the
  covariance matrices (Box's M).
* ``canonical_plot``: cases on the plane of the first two discriminant functions.
* ``discriminant_contributions``: weight of each predictor in each function.
* ``RegularizedDiscriminantAnalysis``: Friedman's RDA, between LDA and QDA.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats

from ._pipes import transformers
from ._rda import RegularizedDiscriminantAnalysis
from ._result import PlotResult, as_model, finish
from ._style import BLACK, COLORS

__all__ = ["CanonicalResult", "RegularizedDiscriminantAnalysis", "canonical_plot", "check_discriminant",
           "discriminant_contributions"]


# =========================================================================== assumptions
def _mardia(X):
    n, p = X.shape
    Z = X - X.mean(axis=0)
    D = Z @ np.linalg.pinv(Z.T @ Z / n) @ Z.T
    skew, kurt = (D ** 3).sum() / n ** 2, (np.diag(D) ** 2).mean()
    p_skew = stats.chi2.sf(n * skew / 6, p * (p + 1) * (p + 2) / 6)
    p_kurt = 2 * stats.norm.sf(abs((kurt - p * (p + 2)) / np.sqrt(8 * p * (p + 2) / n)))
    return skew, p_skew, kurt, p_kurt


def _box_m(groups):
    p, K = groups[0].shape[1], len(groups)
    nk = np.array([len(g) for g in groups])
    n = nk.sum()
    S = [np.cov(g, rowvar=False).reshape(p, p) for g in groups]
    pooled = sum((m - 1) * s for m, s in zip(nk, S)) / (n - K)

    def logdet(A):
        return np.linalg.slogdet(A)[1]

    M = (n - K) * logdet(pooled) - sum((m - 1) * logdet(s) for m, s in zip(nk, S))
    c = (np.sum(1 / (nk - 1)) - 1 / (n - K)) * (2 * p ** 2 + 3 * p - 1) / (6 * (p + 1) * (K - 1))
    df = p * (p + 1) * (K - 1) / 2
    chi2 = M * (1 - c)
    return chi2, df, stats.chi2.sf(chi2, df)


def check_discriminant(X: pd.DataFrame, y, predictors: list[str] | None = None, alpha: float = 0.05,
                       ncol: int = 3, show: bool = True) -> PlotResult:
    """Check the assumptions of discriminant analysis: normality and equal covariances.

    * **Normality of each class** (Mardia's test, multivariate skewness and
      kurtosis), with a quantile-quantile plot: the squared Mahalanobis
      distances of the cases against the quantiles of a chi-squared; if the
      class is normal the points follow the diagonal.
    * **Equal covariance matrices** (Box's M test), assumed by LDA but not by QDA.

    With large samples both tests reject almost always, even with small
    departures: the plot and the cross-validation of LDA and QDA are then more
    useful than the p-value.

    Parameters
    ----------
    X : pandas.DataFrame
        Predictors. Only the numeric ones are used, without missing values.
    y : array-like
        Class.
    predictors : list of str, optional
        Predictors tested (all the numeric ones by default).
    alpha : float
        Significance level.
    ncol : int
        Plots per row.
    show : bool
        Show the table and the plot.

    Returns
    -------
    PlotResult
        ``table`` has one row per test, with the statistic, the p-value and
        whether the assumption can be kept.
    """
    import matplotlib.pyplot as plt

    from .stars import _labels, _numeric

    Xn, _ = _numeric(X, predictors)
    g, ids = _labels(y)
    if len(g) != len(Xn):
        raise ValueError(f"X has {len(Xn)} rows and y has {len(g)}.")
    ok = Xn.notna().all(axis=1) & g.notna()
    Xn, g = Xn[ok], g[ok]
    p = Xn.shape[1]
    if len(ids) < 2:
        raise ValueError("y must have at least two classes.")
    groups = [Xn[(g == c).to_numpy()].to_numpy() for c in ids]
    small = [str(c) for c, G in zip(ids, groups) if len(G) <= p]
    rows = {}
    for c, G in zip(ids, groups):
        name = f"Normality of {c} (Mardia)"
        if len(G) <= p:
            rows[name] = {"Statistic": "too few cases", "p-value": np.nan, "Holds": "-"}
            continue
        s, ps, k, pk = _mardia(G)
        pv = min(1.0, 2 * min(ps, pk))  # two tests: Bonferroni
        rows[name] = {"Statistic": f"skewness {s:.2f}, kurtosis {k:.2f}", "p-value": pv,
                      "Holds": "yes" if pv > alpha else "no"}
    name = "Equal covariance matrices (Box's M)"
    if small:
        rows[name] = {"Statistic": f"too few cases in {', '.join(small)}", "p-value": np.nan, "Holds": "-"}
    else:
        chi2, df, pv = _box_m(groups)
        if np.isfinite(chi2):
            rows[name] = {"Statistic": f"chi2 = {chi2:.1f} (df = {df:.0f})", "p-value": pv,
                          "Holds": "yes" if pv > alpha else "no"}
        else:
            rows[name] = {"Statistic": "singular covariance matrix", "p-value": np.nan, "Holds": "-"}
    table = pd.DataFrame(rows).T
    table["p-value"] = table["p-value"].astype(float).round(4)
    table.index.name = "Assumption"

    ncol = max(1, min(ncol, len(ids)))
    nrow = -(-len(ids) // ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(4 * ncol, 3.6 * nrow), squeeze=False)
    axes = axes.ravel()
    for i, (ax, c, G) in enumerate(zip(axes, ids, groups)):
        color = COLORS[i % len(COLORS)]
        ax.set_title(f"{c} (n = {len(G)})", color=color, weight="bold", fontsize=10.5)
        if len(G) <= p:
            ax.text(0.5, 0.5, "too few cases", ha="center", transform=ax.transAxes)
            continue
        Z = G - G.mean(axis=0)
        d2 = np.sort(np.einsum("ij,jk,ik->i", Z, np.linalg.pinv(np.cov(Z, rowvar=False).reshape(p, p)), Z))
        q = stats.chi2.ppf((np.arange(1, len(d2) + 1) - 0.5) / len(d2), p)
        ax.scatter(q, d2, s=12, color=color, alpha=0.7)
        ax.plot([0, q.max()], [0, q.max()], color=BLACK, ls="--", lw=1.2, label="normal distribution")
        ax.set_xlabel(f"Chi-squared quantiles ({p} df)")
        ax.set_ylabel("Squared Mahalanobis distance")
        ax.legend(fontsize=8, loc="upper left")
    for ax in axes[len(ids):]:
        ax.remove()
    fig.suptitle("Normality of each class", fontsize=11.5)
    fig.tight_layout()
    finish(fig, table, f"Assumptions of discriminant analysis (alpha = {alpha:g})", show)
    return PlotResult(table, fig)


# =========================================================================== discriminant functions
def _lda(model):
    model = as_model(model)
    est = model.estimator
    if not hasattr(est, "scalings_") or not hasattr(est, "explained_variance_ratio_"):
        raise ValueError(f"{model.name} has no discriminant functions: use an LDA with solver='svd' or 'eigen'.")
    return model, est


@dataclass(repr=False)
class CanonicalResult(PlotResult):
    """Result of ``canonical_plot``.

    Attributes
    ----------
    table : pandas.DataFrame
        Correlation of each predictor with each discriminant function.
    figure : matplotlib.figure.Figure
        Plot.
    scores : pandas.DataFrame
        Scores of the cases on the discriminant functions.
    separation : pandas.Series
        Share of the separation between classes explained by each function.
    """

    scores: pd.DataFrame = field(default=None)
    separation: pd.Series = field(default=None)


def canonical_plot(model, X: pd.DataFrame, y, arrows: bool = True, top: int | None = 8, ax=None,
                   title: str | None = None, show: bool = True) -> CanonicalResult:
    """Cases on the plane of the first two discriminant functions of an LDA.

    The discriminant functions are the directions that best separate the
    classes. Each point is a case with the colour of its class and the stars are
    the centroids. The arrows are the correlations of the predictors with both
    functions: a long arrow is a predictor closely linked to that direction of
    separation. With two classes there is only one function and a histogram is
    drawn.

    Parameters
    ----------
    model : TrainedModel or result that contains one
        Trained LDA (solver ``"svd"`` or ``"eigen"``).
    X : pandas.DataFrame
        Predictors, unpreprocessed.
    y : array-like
        Class of each case.
    arrows : bool
        Draw the arrows.
    top : int, optional
        Number of arrows, those of the most correlated predictors (``None`` = all).
    ax : matplotlib.axes.Axes, optional
        Axes to draw on.
    title : str, optional
        Title of the plot.
    show : bool
        Show the table and the plot.

    Returns
    -------
    CanonicalResult
        With ``table`` (correlations), ``scores``, ``separation`` and ``figure``.
    """
    import matplotlib.pyplot as plt

    from .importance import _model_columns
    from .prediction import _as_frame, _encode

    model, est = _lda(model)
    D = _as_frame(model, X)
    yy = _encode(model, y)
    prep = transformers(model.pipeline)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        T = prep.transform(D) if len(prep) else D
        Z = np.asarray(est.transform(T))
    names = [f"LD{i + 1}" for i in range(Z.shape[1])]
    scores = pd.DataFrame(Z, columns=names, index=D.index)
    T = np.asarray(T, dtype=float)
    with np.errstate(invalid="ignore", divide="ignore"):
        A, B = T - T.mean(axis=0), Z - Z.mean(axis=0)
        R = (A.T @ B) / np.sqrt((A ** 2).sum(axis=0)[:, None] * (B ** 2).sum(axis=0)[None, :])
    table = pd.DataFrame(np.nan_to_num(R), index=pd.Index(_model_columns(model, T.shape[1]), name="Predictor"),
                         columns=names)
    share = pd.Series(np.asarray(est.explained_variance_ratio_)[:len(names)], index=names, name="Separation")

    fig, ax = (plt.subplots(figsize=(6.6, 5.2)) if ax is None else (ax.figure, ax))
    if Z.shape[1] == 1:
        bins = np.histogram_bin_edges(Z[:, 0], bins=30)
        for k, c in enumerate(model.classes):
            ax.hist(Z[yy == k, 0], bins=bins, alpha=0.55, color=COLORS[k % len(COLORS)], edgecolor="white", label=str(c))
        ax.set_xlabel("LD1")
        ax.set_ylabel("Cases")
        ax.legend(title="Class")
    else:
        for k, c in enumerate(model.classes):
            m, color = yy == k, COLORS[k % len(COLORS)]
            if m.any():
                ax.scatter(Z[m, 0], Z[m, 1], s=16, alpha=0.55, color=color, label=str(c))
                ax.scatter(*Z[m, :2].mean(axis=0), marker="*", s=380, color=color, edgecolor="black", zorder=5)
        ax.axhline(0, color="grey", ls=":", lw=1)
        ax.axvline(0, color="grey", ls=":", lw=1)
        ax.set_xlabel(f"LD1 ({share['LD1']:.1%} of the separation)")
        ax.set_ylabel(f"LD2 ({share['LD2']:.1%} of the separation)")
        if arrows:
            order = (table[["LD1", "LD2"]] ** 2).sum(axis=1).sort_values(ascending=False).index[:top]
            scale = 0.85 * min(np.abs(Z[:, 0]).max(), np.abs(Z[:, 1]).max())
            for v in order:
                a, b = table.loc[v, ["LD1", "LD2"]].to_numpy() * scale
                ax.annotate("", (a, b), (0, 0), arrowprops={"arrowstyle": "-|>", "color": BLACK, "lw": 1.3}, zorder=6)
                ax.annotate(str(v), (a, b), xytext=(np.sign(a) * 4, np.sign(b) * 5), textcoords="offset points",
                            fontsize=8.5, ha="left" if a >= 0 else "right", va="center", zorder=7,
                            bbox={"boxstyle": "round,pad=0.1", "fc": "white", "ec": "none", "alpha": 0.7})
        ax.legend(title="Class (★ = centroid)", fontsize=8.5, title_fontsize=8.5)
    ax.set_title(title or ("Scores on the only discriminant function" if Z.shape[1] == 1
                           else "Plane of the discriminant functions LD1 and LD2"), fontsize=11)
    fig.tight_layout()
    finish(fig, table.round(3), "Correlation of each predictor with each discriminant function", show)
    return CanonicalResult(table.round(4), fig, scores=scores, separation=share.round(4))


def discriminant_contributions(model, ncol: int = 3, title: str | None = None, show: bool = True) -> PlotResult:
    """Weight of each predictor in each discriminant function of an LDA.

    The contribution of a predictor is its squared coefficient divided by the
    sum of those of the function (in %), like the contributions to the principal
    components. With two functions or more there is one star per function, whose
    vertices are green if the coefficient is positive and red if it is negative.
    With only one function (two classes) or fewer than three predictors, only
    the table is given.

    The coefficients can only be compared if the predictors are standardised,
    as ``preproces_df`` and ``make_preprocessor`` do by default. The sign of a
    whole function is arbitrary: what matters is which predictors have the same
    sign and which the opposite one.

    Parameters
    ----------
    model : TrainedModel or result that contains one
        Trained LDA (solver ``"svd"`` or ``"eigen"``).
    ncol : int
        Stars per row.
    title : str, optional
        Title of the plot.
    show : bool
        Show the table and the plot.

    Returns
    -------
    PlotResult
        ``table`` has the coefficient and the contribution (%) of each predictor
        (rows) in each function (columns).
    """
    from .importance import _model_columns
    from .stars import _weights_figure

    model, est = _lda(model)
    L = min(len(est.explained_variance_ratio_), len(model.classes) - 1, est.scalings_.shape[1])
    coef = np.asarray(est.scalings_)[:, :L].T
    names = _model_columns(model, coef.shape[1])
    lds = [f"LD{i + 1}" for i in range(L)]
    share = est.explained_variance_ratio_
    if L > 1:
        weight, fig = _weights_figure(coef, names, [f"{d} · {share[i]:.1%} of the separation" for i, d in enumerate(lds)],
                                      ncol, title or "Contribution of each predictor to the discriminant functions",
                                      "positive coefficient", "negative coefficient")
    else:
        weight, fig = 100 * coef ** 2 / (coef ** 2).sum(axis=1, keepdims=True), None
    idx = pd.Index(names, name="Predictor")
    table = pd.concat({"Coefficient": pd.DataFrame(coef.T, index=idx, columns=lds),
                       "Contribution (%)": pd.DataFrame(weight.T, index=idx, columns=lds)}, axis=1).round(3)
    finish(fig, table, f"Coefficients and contributions (equal weight = {100 / len(names):.1f}%)", show)
    return PlotResult(table, fig)
