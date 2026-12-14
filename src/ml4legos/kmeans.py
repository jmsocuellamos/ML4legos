"""Tools for K-means (scikit-learn's ``KMeans``) and for validating clustering solutions.

* ``Kmeans_selected_k``: choice of the number of clusters with several criteria
  (inertia elbow, silhouette, Calinski-Harabasz and Davies-Bouldin), with one
  plot per criterion and a report with the optimum of each.
* ``silhouette_plot``: silhouette diagram of a solution (per cluster, sorted,
  with the mean silhouette and the misassigned observations).
* ``validate_clusters``: validation of a clustering solution against a known
  classification (confusion table with the clusters matched to the classes,
  Accuracy, ARI and NMI) and description of the clusters with the predictors
  (means, standard deviations and confidence intervals, and one radar per cluster).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

__all__ = [
    "KSelectionResult",
    "SilhouetteResult",
    "ClusterValidation",
    "Kmeans_selected_k",
    "kmeans_selected_k",
    "silhouette_plot",
    "validate_clusters",
]

_DARK, _MID, _LIGHT = "#08519c", "#4292c6", "#c6dbef"
_MARK = "#e6550d"


# =========================================================================== utilidades
def _matrix(X, scale: bool):
    """Numeric matrix for K-means (standardised if ``scale``)."""
    if isinstance(X, pd.DataFrame):
        bad = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
        if bad:
            raise ValueError(f"K-means needs numeric predictors; remove or encode these: {bad}.")
        A = X.to_numpy(dtype=float)
    else:
        A = np.asarray(X, dtype=float)
    if A.ndim != 2:
        raise ValueError("X must be a table (rows = observations, columns = predictors).")
    if np.isnan(A).any():
        raise ValueError("X has missing values: impute or remove those rows before clustering.")
    if scale:
        sd = A.std(axis=0)
        sd[sd == 0] = 1.0
        A = (A - A.mean(axis=0)) / sd
    return A


def _elbow(ks: np.ndarray, inertia: np.ndarray) -> int:
    """Elbow of the inertia curve: point furthest from the line joining the first and the last.

    Both axes are normalised to [0, 1] so that the distance does not depend on
    the units (*kneedle* method).
    """
    if len(ks) < 3:
        return int(ks[0])
    x = (ks - ks.min()) / (ks.max() - ks.min())
    y = (inertia - inertia.min()) / ((inertia.max() - inertia.min()) or 1.0)
    # line from the first to the last point: perpendicular distance
    x0, y0, x1, y1 = x[0], y[0], x[-1], y[-1]
    d = np.abs((y1 - y0) * x - (x1 - x0) * y + x1 * y0 - y1 * x0) / np.hypot(y1 - y0, x1 - x0)
    return int(ks[int(np.argmax(d))])


# =========================================================================== 1. choice of k
@dataclass
class KSelectionResult:
    """Result of ``Kmeans_selected_k``.

    Attributes
    ----------
    table : pandas.DataFrame
        One row per value of k: ``Inertia``, ``Silhouette``,
        ``Calinski-Harabasz`` and ``Davies-Bouldin``.
    best : pandas.DataFrame
        Optimum of each criterion: chosen k, value of the criterion and rule.
    k : int
        Proposed number of clusters: the most voted by the four criteria (in
        case of a tie, the one with the highest silhouette).
    labels : dict
        Cluster labels of each solution ``{k: array}``.
    models : dict
        Trained ``KMeans`` models ``{k: KMeans}``.
    scaled : bool
        Whether the predictors were standardised before clustering.
    method : str
        Clustering method (``"K-means"`` or ``"Hierarchical (<linkage>)"``).
    """

    table: pd.DataFrame
    best: pd.DataFrame
    k: int
    labels: dict = field(repr=False)
    models: dict = field(repr=False)
    scaled: bool = True
    method: str = "K-means"

    def plot(self):
        """2×2 grid with one criterion per panel and its optimum marked.

        Returns
        -------
        matplotlib.figure.Figure
        """
        import matplotlib.pyplot as plt

        ks = self.table.index.to_numpy()
        inertia_title = ("Inertia (elbow method)" if self.method == "K-means"
                         else "Within-cluster sum of squares (elbow method)")
        panels = [("Inertia", inertia_title, "Elbow"),
                  ("Silhouette", "Mean silhouette (higher = better)", "Silhouette"),
                  ("Calinski-Harabasz", "Calinski-Harabasz (higher = better)", "Calinski-Harabasz"),
                  ("Davies-Bouldin", "Davies-Bouldin (lower = better)", "Davies-Bouldin")]
        fig, axes = plt.subplots(2, 2, figsize=(12, 8.5), layout="constrained")
        for ax, (col, title, crit) in zip(axes.ravel(), panels):
            v = self.table[col].to_numpy(dtype=float)
            kb = int(self.best.loc[crit, "k"])
            ax.plot(ks, v, "-o", color=_MID, lw=1.8, markersize=5)
            ax.plot([kb], [self.table.loc[kb, col]], "o", color=_DARK, markersize=11, zorder=3)
            ax.axvline(kb, color=_DARK, ls="--", lw=1.2, alpha=0.8, label=f"Optimum: k = {kb}")
            if col == "Inertia":  # line of the kneedle method
                ax.plot([ks[0], ks[-1]], [v[0], v[-1]], ":", color="#969696", lw=1)
            ax.set_title(title, fontsize=11)
            ax.set_xlabel("Number of clusters k")
            ax.set_ylabel("Within-cluster SS" if col == "Inertia" and self.method != "K-means" else col)
            ax.set_xticks(ks)
            ax.grid(alpha=0.3)
            ax.legend(fontsize=9)
        fig.suptitle(f"{self.method}: choice of the number of clusters (proposed k = {self.k})", fontsize=12)
        return fig

    def __repr__(self) -> str:
        return repr(self.table)

    def _repr_html_(self) -> str:
        return self.table._repr_html_()


def Kmeans_selected_k(  # noqa: N802  (name requested this way)
    X,
    k_values=range(2, 9),
    scale: bool = True,
    seed: int | None = 42,
    n_init="auto",
    show: bool = True,
    **kmeans_params,
) -> KSelectionResult:
    """Choice of the number of K-means clusters with several criteria.

    Fits ``KMeans`` for each value in ``k_values`` and computes:

    * **inertia** (within-cluster sum of squares): always decreases with k; the
      **elbow** is sought, the k beyond which adding clusters no longer reduces
      it much. It is located as the point of the curve furthest from the line
      joining the first and the last k (*kneedle* method, with normalised axes);
    * **mean silhouette** (Rousseeuw): higher = better;
    * **Calinski-Harabasz**: between-cluster versus within-cluster dispersion;
      higher = better;
    * **Davies-Bouldin**: mean similarity of each cluster with its most similar
      one; lower = better.

    It shows the table of the criteria, a report with the optimal k of each one
    and a 2×2 plot with the optimum marked in each panel. The proposed k is the
    most voted by the four criteria (in case of a tie, the one with the highest
    silhouette).

    Parameters
    ----------
    X : pandas.DataFrame or array-like
        Numeric predictors, without missing values.
    k_values : iterable of int
        Sequence of numbers of clusters evaluated (2 to 8 by default).
        All must be at least 2.
    scale : bool
        Standardise the predictors before clustering (recommended: K-means uses
        Euclidean distances and the predictors with more variance would
        dominate). With ``False`` they are used as they are (for example, if
        already preprocessed).
    seed : int, default 42
        Seed of ``KMeans``.
    n_init : int or "auto"
        Number of ``KMeans`` initialisations.
    show : bool
        Show the table, the report and the plot.
    **kmeans_params
        Other parameters of ``sklearn.cluster.KMeans`` (``max_iter``,
        ``algorithm``...).

    Returns
    -------
    KSelectionResult
        With ``table``, ``best``, ``k`` (proposed), ``labels``, ``models`` and
        ``plot()``.
    """
    from sklearn.cluster import KMeans

    A = _matrix(X, scale)
    ks = _check_ks(k_values, len(A))

    def fitter(k):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            km = KMeans(n_clusters=k, n_init=n_init, random_state=seed, **kmeans_params).fit(A)
        return km.labels_, km

    return _select_k(A, ks, fitter, method="K-means", scaled=scale, show=show,
                     header=f"K-means with k in {ks} | n = {len(A)} observations, {A.shape[1]} predictors"
                     + (" (standardized)" if scale else "") + f" | seed = {seed}")


def _check_ks(k_values, n: int) -> list:
    ks = sorted({int(k) for k in k_values})
    if not ks:
        raise ValueError("k_values cannot be empty.")
    if ks[0] < 2:
        raise ValueError("All values of k_values must be at least 2 (the metrics compare clusters).")
    if ks[-1] >= n:
        raise ValueError(f"k cannot reach the number of observations ({n}).")
    return ks


def _within_ss(A: np.ndarray, lab: np.ndarray) -> float:
    """Within-cluster sum of squares (the K-means inertia)."""
    return float(sum(((A[lab == g] - A[lab == g].mean(axis=0)) ** 2).sum() for g in np.unique(lab)))


def _select_k(A, ks, fitter, method: str, scaled: bool, show: bool, header: str,
              metric: str = "euclidean") -> KSelectionResult:
    """Criteria for choosing k shared by K-means and hierarchical clustering."""
    from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score

    rows, labels, models = [], {}, {}
    for k in ks:
        lab, mod = fitter(k)
        lab = np.asarray(lab)
        labels[k], models[k] = lab, mod
        rows.append({"k": k, "Inertia": _within_ss(A, lab), "Silhouette": silhouette_score(A, lab, metric=metric),
                     "Calinski-Harabasz": calinski_harabasz_score(A, lab),
                     "Davies-Bouldin": davies_bouldin_score(A, lab)})
    table = pd.DataFrame(rows).set_index("k")
    karr = table.index.to_numpy()
    elbow_rule = "elbow of the inertia curve" if method == "K-means" else "elbow of the within-cluster SS"
    best = pd.DataFrame(
        [{"Criterion": "Elbow", "k": _elbow(karr, table["Inertia"].to_numpy(float)), "Rule": elbow_rule},
         {"Criterion": "Silhouette", "k": int(table["Silhouette"].idxmax()), "Rule": "maximum"},
         {"Criterion": "Calinski-Harabasz", "k": int(table["Calinski-Harabasz"].idxmax()), "Rule": "maximum"},
         {"Criterion": "Davies-Bouldin", "k": int(table["Davies-Bouldin"].idxmin()), "Rule": "minimum"}]
    ).set_index("Criterion")
    col = {"Elbow": "Inertia", "Silhouette": "Silhouette", "Calinski-Harabasz": "Calinski-Harabasz",
           "Davies-Bouldin": "Davies-Bouldin"}
    best.insert(1, "Value", [table.loc[best.loc[c, "k"], col[c]] for c in best.index])
    votes = best["k"].value_counts()
    tied = votes[votes == votes.max()].index
    k_prop = int(max(tied, key=lambda k: table.loc[k, "Silhouette"]))
    result = KSelectionResult(table=table.round(4), best=best.round(4), k=k_prop, labels=labels,
                              models=models, scaled=scaled, method=method)
    if show:
        from .eda import _show_figure, _show_table

        print(header)
        _show_table(result.table, "Criteria for each number of clusters"
                    + ("" if method == "K-means" else " (Inertia = within-cluster sum of squares)"))
        _show_table(result.best, "Optimal number of clusters for each criterion")
        agree = ", ".join(f"{c} (k = {int(result.best.loc[c, 'k'])})" for c in result.best.index)
        print(f"\nReport: {agree}.")
        n_agree = int(votes.max())
        print(f"Proposed number of clusters: k = {k_prop} "
              f"({n_agree} of 4 criteria agree" + (", tie broken by the silhouette" if len(tied) > 1 else "")
              + ").")
        _show_figure(result.plot(), True)
    return result


kmeans_selected_k = Kmeans_selected_k
"""Alias en minúsculas de ``Kmeans_selected_k``."""


# =========================================================================== 2. silueta
@dataclass
class SilhouetteResult:
    """Result of ``silhouette_plot``.

    Attributes
    ----------
    values : numpy.ndarray
        Silhouette coefficient of each observation.
    labels : numpy.ndarray
        Cluster of each observation.
    table : pandas.DataFrame
        Per cluster: size, mean, minimum and maximum silhouette, and number and
        percentage of observations with negative silhouette (probably
        misassigned).
    mean : float
        Mean silhouette of all the observations.
    """

    values: np.ndarray = field(repr=False)
    labels: np.ndarray = field(repr=False)
    table: pd.DataFrame
    mean: float

    def plot(self):
        """Silhouette diagram: one block per cluster, with the observations sorted.

        Returns
        -------
        matplotlib.figure.Figure
        """
        import matplotlib.pyplot as plt

        groups = list(self.table.index)
        n = len(self.values)
        gap = max(10, int(0.02 * n))
        fig, ax = plt.subplots(figsize=(9, max(5.5, 0.9 * len(groups) + 4)), layout="constrained")
        cmap = plt.cm.Blues
        y0, ticks, ticklabels = 0, [], []
        for j, g in enumerate(groups[::-1]):  # first cluster on top
            s = np.sort(self.values[self.labels == g])
            col = cmap(0.9 - 0.5 * j / max(1, len(groups) - 1))
            ys = np.arange(y0, y0 + len(s))
            ax.fill_betweenx(ys, 0, s, facecolor=col, edgecolor=col, alpha=0.85)
            neg = s < 0
            if neg.any():
                ax.fill_betweenx(ys[neg], 0, s[neg], facecolor=_MARK, edgecolor=_MARK, alpha=0.9)
            row = self.table.loc[g]
            ticks.append(y0 + len(s) / 2)
            ticklabels.append(f"Cluster {g}\nn = {int(row['n'])}\nmean = {row['Mean']:.2f}")
            y0 += len(s) + gap
        ax.axvline(self.mean, color=_DARK, ls="--", lw=1.5, label=f"Mean silhouette = {self.mean:.3f}")
        ax.axvline(0, color="black", lw=0.8)
        lo = min(-0.1, float(self.values.min()) - 0.05)
        ax.set_xlim(lo, 1)
        ax.set_yticks(ticks, ticklabels, fontsize=8.5)
        ax.tick_params(axis="y", length=0)
        ax.set_xlabel("Silhouette coefficient")
        ax.set_ylabel("Observations, grouped by cluster and sorted")
        n_neg = int((self.values < 0).sum())
        from matplotlib.patches import Patch

        handles = [ax.get_legend_handles_labels()[0][0],
                   Patch(color=_MARK, label=f"Negative silhouette: {n_neg} ({100 * n_neg / n:.1f}%)")]
        ax.legend(handles=handles, fontsize=9, loc="lower right")
        ax.set_title(f"Silhouette plot (k = {len(groups)})", fontsize=12)
        ax.grid(axis="x", alpha=0.3)
        return fig

    def __repr__(self) -> str:
        return repr(self.table)

    def _repr_html_(self) -> str:
        return self.table._repr_html_()


def silhouette_plot(
    X,
    k: int | None = None,
    labels=None,
    scale: bool = True,
    seed: int | None = 42,
    n_init="auto",
    show: bool = True,
    method: str = "kmeans",
    linkage: str = "ward",
    metric: str = "euclidean",
) -> SilhouetteResult:
    """Silhouette diagram of a K-means solution (or of any clustering).

    For each observation, the silhouette coefficient compares its **cohesion**
    :math:`a(i)` (mean distance to its own cluster) with its **separation**
    :math:`b(i)` (mean distance to the nearest neighbouring cluster):
    :math:`s(i) = (b(i) - a(i)) / \\max(a(i), b(i)) \\in [-1, 1]`. Close to 1 =
    well clustered; close to 0 = on the boundary; negative = probably
    misassigned.

    The plot shows one block per cluster with the sorted silhouettes, the size
    and mean silhouette of each cluster, the overall mean silhouette and, in
    orange, the observations with negative silhouette. A good clustering has
    wide blocks (above the mean) of similar sizes.

    Parameters
    ----------
    X : pandas.DataFrame or array-like
        Numeric predictors used for clustering.
    k : int, optional
        Number of clusters: ``KMeans`` is fitted with that k. Used if ``labels``
        is not given.
    labels : array-like, optional
        Cluster labels of an already obtained solution (from K-means or another
        method). If given, no model is fitted.
    scale : bool
        Standardise the predictors (to fit K-means and for the silhouette
        distances). It must match what was used for clustering.
    seed : int, default 42
        Seed of ``KMeans``.
    n_init : int or "auto"
        Number of ``KMeans`` initialisations.
    show : bool
        Show the table and the plot.
    method : {"kmeans", "hierarchical"}
        Method used for clustering when ``k`` is given: K-means or agglomerative
        hierarchical clustering (``AgglomerativeClustering``).
    linkage : {"ward", "complete", "average", "single"}
        Linkage of the hierarchical clustering.
    metric : str, default "euclidean"
        Distance of the hierarchical clustering and of the silhouette (``ward``
        only accepts Euclidean).

    Returns
    -------
    SilhouetteResult
        With ``values``, ``labels``, ``table``, ``mean`` and ``plot()``.
    """
    from sklearn.metrics import silhouette_samples

    A = _matrix(X, scale)
    if labels is None:
        if k is None:
            raise ValueError("Set the number of clusters k or the labels of a solution (labels=).")
        if int(k) < 2:
            raise ValueError("k must be at least 2.")
        if method == "hierarchical":
            from sklearn.cluster import AgglomerativeClustering

            labels = AgglomerativeClustering(n_clusters=int(k), linkage=linkage, metric=metric).fit_predict(A)
        elif method == "kmeans":
            from sklearn.cluster import KMeans

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                labels = KMeans(n_clusters=int(k), n_init=n_init, random_state=seed).fit_predict(A)
        else:
            raise ValueError('method must be "kmeans" or "hierarchical".')
    labels = np.asarray(labels)
    if len(labels) != len(A):
        raise ValueError(f"labels has {len(labels)} values and X has {len(A)} rows.")
    groups = sorted(pd.unique(labels), key=lambda v: (str(type(v)), v))
    if len(groups) < 2:
        raise ValueError("The silhouette needs at least two clusters.")
    sv = silhouette_samples(A, labels, metric=metric)
    rows = []
    for g in groups:
        s = sv[labels == g]
        rows.append({"Cluster": g, "n": len(s), "%": 100 * len(s) / len(sv), "Mean": s.mean(), "Min": s.min(),
                     "Max": s.max(), "Negative": int((s < 0).sum()), "% negative": 100 * (s < 0).mean()})
    table = pd.DataFrame(rows).set_index("Cluster").round(3)
    result = SilhouetteResult(values=sv, labels=labels, table=table, mean=float(sv.mean()))
    if show:
        from .eda import _show_figure, _show_table

        print(f"Silhouette of a solution with {len(groups)} clusters | n = {len(sv)}"
              + (" (standardized predictors)" if scale else ""))
        _show_table(table, "Silhouette by cluster")
        n_neg = int((sv < 0).sum())
        low = [str(g) for g in groups if table.loc[g, "Mean"] < result.mean]
        print(f"\nMean silhouette = {result.mean:.3f}; {n_neg} observations ({100 * n_neg / len(sv):.1f}%) "
              "have a negative silhouette (probably misassigned)."
              + (f" Clusters below the mean: {', '.join(low)}." if low else ""))
        _show_figure(result.plot(), True)
    return result


# =========================================================================== 3. validation
@dataclass
class ClusterValidation:
    """Result of ``validate_clusters``.

    Attributes
    ----------
    metrics : pandas.Series
        ``Accuracy`` (with the clusters matched to the classes), ``ARI``
        (adjusted Rand index) and ``NMI`` (normalised mutual information).
    mapping : pandas.DataFrame
        Class assigned to each cluster, with the number of observations in the
        cluster and those belonging to that class.
    contingency : pandas.DataFrame
        Contingency table true class (rows) × cluster (columns), with the
        original cluster labels.
    confusion : pandas.DataFrame
        Confusion matrix true class (rows) × class assigned through the cluster
        (columns).
    labels : pandas.Series
        Class assigned to each observation through its cluster.
    summary : pandas.DataFrame or None
        Mean and standard deviation of each predictor (rows) in each cluster
        (columns) and overall.
    profile : pandas.DataFrame or None
        Percentile (relative to the whole sample) of the mean of each predictor
        in each cluster: the line of each radar.
    profile_lower, profile_upper : pandas.DataFrame or None
        Percentile of the ends of the confidence interval of the mean: the band
        of each radar.
    ci : pandas.DataFrame or None
        Confidence interval of the mean of each predictor (rows) in each
        cluster, in the original units (``Lower`` and ``Upper``).
    confidence : float
        Level of the confidence intervals.
    """

    metrics: pd.Series
    mapping: pd.DataFrame
    contingency: pd.DataFrame
    confusion: pd.DataFrame
    labels: pd.Series = field(repr=False)
    summary: pd.DataFrame | None = None
    profile: pd.DataFrame | None = None
    profile_lower: pd.DataFrame | None = None
    profile_upper: pd.DataFrame | None = None
    ci: pd.DataFrame | None = None
    confidence: float = 0.95
    _X: pd.DataFrame | None = field(default=None, repr=False)
    _clusters: pd.Series | None = field(default=None, repr=False)

    def plot_confusion(self):
        """Confusion matrix (counts and % of each true class), in shades of blue.

        Returns
        -------
        matplotlib.figure.Figure
        """
        import matplotlib.pyplot as plt

        C = self.confusion.to_numpy(dtype=float)
        P = 100 * C / np.where(C.sum(axis=1, keepdims=True) == 0, 1, C.sum(axis=1, keepdims=True))
        k = C.shape[0]
        fig, ax = plt.subplots(figsize=(max(5.5, 1.2 * k + 3), max(4.5, 1.0 * k + 2.5)), layout="constrained")
        im = ax.imshow(P, cmap="Blues", vmin=0, vmax=100)
        for i in range(C.shape[0]):
            for j in range(C.shape[1]):
                ax.text(j, i, f"{int(C[i, j])}\n({P[i, j]:.0f}%)", ha="center", va="center", fontsize=9,
                        color="white" if P[i, j] > 55 else "black")
        ax.set_xticks(range(C.shape[1]), [str(c) for c in self.confusion.columns])
        ax.set_yticks(range(C.shape[0]), [str(c) for c in self.confusion.index])
        ax.set_xlabel("Class assigned through the cluster")
        ax.set_ylabel("True class")
        fig.colorbar(im, ax=ax, label="% of the true class")
        m = self.metrics
        ax.set_title(f"Confusion matrix | Accuracy = {m['Accuracy']:.3f}, ARI = {m['ARI']:.3f}, "
                     f"NMI = {m['NMI']:.3f}", fontsize=10.5)
        return fig

    def plot_radar(self, ncol: int = 2):
        """Grid of radars, one per cluster: mean of each predictor and its confidence interval.

        Each axis is the percentile, within the whole sample, of the cluster mean
        (line) and of the ends of its confidence interval (shaded band), so that
        all predictors share the 0-100 scale.

        Parameters
        ----------
        ncol : int
            Grid columns.

        Returns
        -------
        matplotlib.figure.Figure
        """
        import matplotlib.pyplot as plt

        from .profiles import _two_lines

        if self.profile is None:
            raise ValueError("For the radar chart pass the predictors in X.")
        names = list(self.profile.index)
        groups = list(self.profile.columns)
        ang = np.linspace(0, 2 * np.pi, len(names), endpoint=False)
        angc = np.r_[ang, ang[:1]]
        ncol = max(1, min(int(ncol), len(groups)))
        nrow = int(np.ceil(len(groups) / ncol))
        fig, axes = plt.subplots(nrow, ncol, figsize=(6.6 * ncol, 6.2 * nrow), subplot_kw={"polar": True},
                                 layout="constrained", squeeze=False)
        lab = f"{100 * self.confidence:.0f}% CI of the mean"
        for ax, g in zip(axes.ravel(), groups):
            m = self.profile[g].to_numpy(dtype=float)
            lo = self.profile_lower[g].to_numpy(dtype=float)
            hi = self.profile_upper[g].to_numpy(dtype=float)
            ax.fill_between(angc, np.r_[lo, lo[:1]], np.r_[hi, hi[:1]], color=_MID, alpha=0.3, lw=0, label=lab)
            ax.plot(angc, np.r_[m, m[:1]], "-o", color=_DARK, lw=2, markersize=3.5, label="Mean")
            ax.set_ylim(0, 100)
            ax.set_yticks([25, 50, 75], ["25", "50", "75"], fontsize=7, color="#636363")
            ax.set_xticks(ang, [_two_lines(n) for n in names], fontsize=7.5, linespacing=0.95)
            ax.tick_params(axis="x", pad=5)
            n = int((self._clusters == g).sum())
            ax.set_title(f"Cluster {g} (n = {n})", fontsize=11, pad=14)
        for ax in axes.ravel()[len(groups):]:
            ax.axis("off")
        h, l_ = axes.ravel()[0].get_legend_handles_labels()
        fig.legend(h, l_, loc="outside lower center", ncol=2, fontsize=9)
        fig.suptitle("Mean of each predictor by cluster (axes = percentile in the whole sample)", fontsize=12)
        return fig

    def __repr__(self) -> str:
        return repr(self.metrics)


def _match(cont: pd.DataFrame, method: str) -> dict:
    """Class assigned to each cluster from the contingency table (rows class, columns cluster)."""
    C = cont.to_numpy()
    classes, groups = list(cont.index), list(cont.columns)
    majority = {g: classes[int(np.argmax(C[:, j]))] for j, g in enumerate(groups)}
    if method == "majority":
        return majority
    from scipy.optimize import linear_sum_assignment

    r, c = linear_sum_assignment(-C)  # one-to-one matching that maximises the hits
    out = {groups[j]: classes[i] for i, j in zip(r, c)}
    for g in groups:  # leftover clusters (more clusters than classes): majority class
        out.setdefault(g, majority[g])
    return out


def validate_clusters(
    y_true,
    clusters,
    X: pd.DataFrame | None = None,
    matching: str = "hungarian",
    confidence: float = 0.95,
    ncol: int = 2,
    show: bool = True,
) -> ClusterValidation:
    """Validation report of a clustering solution against a known classification.

    Cluster numbers are arbitrary (K-means cluster 0 need not be class 0):
    before comparing, each cluster is **matched** with a class. With
    ``matching="hungarian"`` (default) the matching is one-to-one and maximises
    the hits (Hungarian algorithm); the leftover clusters, if there are more
    clusters than classes, take their majority class. With
    ``matching="majority"`` each cluster takes its majority class (several
    clusters may end up in the same class).

    The report includes:

    * the class × cluster contingency table and the matching;
    * the true class × assigned class confusion matrix (plot in blues);
    * **Accuracy** (with the matching), **ARI** (adjusted Rand index:
      0 = chance, 1 = perfect agreement) and **NMI** (normalised mutual
      information, from 0 to 1); ARI and NMI do not depend on the cluster
      numbers;
    * if ``X`` is given, the mean, standard deviation and confidence interval of
      the mean of each predictor in each cluster, and a grid of radars (one per
      cluster) with the mean (line) and its confidence interval (band).

    Parameters
    ----------
    y_true : array-like
        Original classification (categorical target variable).
    clusters : array-like
        Cluster labels of the clustering solution (for example,
        ``KMeans(...).fit_predict(X)``).
    X : pandas.DataFrame, optional
        Predictors used to create the clusters, on their original scale (not
        standardised), to describe the clusters. Only numeric ones are used.
    matching : {"hungarian", "majority"}
        How to match clusters and classes.
    confidence : float
        Level of the confidence intervals of the mean (Student's t).
    ncol : int
        Columns of the radar grid.
    show : bool
        Show the report and the plots.

    Returns
    -------
    ClusterValidation
        With ``metrics``, ``mapping``, ``contingency``, ``confusion``,
        ``labels``, ``summary``, ``ci``, ``profile``, ``profile_lower``,
        ``profile_upper``, ``plot_confusion()`` and ``plot_radar()``.
    """
    from sklearn.metrics import accuracy_score, adjusted_rand_score, normalized_mutual_info_score

    if matching not in ("hungarian", "majority"):
        raise ValueError("matching must be 'hungarian' or 'majority'.")
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between 0 and 1.")
    y = pd.Series(np.asarray(y_true), name="True class")
    cl = pd.Series(np.asarray(clusters), name="Cluster")
    if len(y) != len(cl):
        raise ValueError(f"y_true has {len(y)} values and clusters has {len(cl)}.")
    if y.isna().any() or cl.isna().any():
        raise ValueError("y_true and clusters cannot have missing values.")
    cont = pd.crosstab(y, cl)
    mapping = _match(cont, matching)
    assigned = cl.map(mapping).rename("Assigned class")
    classes = list(cont.index)
    conf = pd.crosstab(y, assigned).reindex(index=classes, columns=classes, fill_value=0)
    conf.index.name, conf.columns.name = "True class", "Assigned class"
    metrics = pd.Series({"Accuracy": accuracy_score(y.astype(str), assigned.astype(str)),
                         "ARI": adjusted_rand_score(y, cl), "NMI": normalized_mutual_info_score(y, cl)},
                        name="Value").round(4)
    map_df = pd.DataFrame({"Assigned class": pd.Series(mapping), "n": cont.sum(axis=0),
                           "Of that class": [int(cont.loc[mapping[g], g]) for g in cont.columns]})
    map_df.index.name = "Cluster"
    map_df["%"] = (100 * map_df["Of that class"] / map_df["n"]).round(1)

    summary = profile = p_lo = p_hi = ci = Xn = None
    dropped = []
    if X is not None:
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(np.asarray(X), columns=[f"x{i}" for i in range(np.asarray(X).shape[1])])
        if len(X) != len(cl):
            raise ValueError(f"X has {len(X)} rows and clusters has {len(cl)} values.")
        Xn = X.reset_index(drop=True)
        dropped = [c for c in Xn.columns if not pd.api.types.is_numeric_dtype(Xn[c])]
        Xn = Xn.drop(columns=dropped)
        if Xn.shape[1] == 0:
            raise ValueError("X has no numeric predictors.")
        groups = list(cont.columns)
        parts = {}
        for g in groups + ["All"]:
            D = Xn if g == "All" else Xn[(cl == g).to_numpy()]
            parts[(g, "Mean")] = D.mean()
            parts[(g, "SD")] = D.std(ddof=1)
        summary = pd.DataFrame(parts)
        summary.columns = pd.MultiIndex.from_tuples(summary.columns, names=["Cluster", ""])
        summary.index.name = "Predictor"
        summary = summary.round(3)
        from scipy import stats

        def pct(c, v):
            ref = Xn[c].dropna().to_numpy()
            return 100 * float(np.mean(ref <= v))

        prof, lo_d, hi_d, ci_parts = {}, {}, {}, {}
        for g in groups:
            D = Xn[(cl == g).to_numpy()]
            n_g = D.count()
            mean, sd = D.mean(), D.std(ddof=1).fillna(0)
            half = stats.t.ppf(0.5 + confidence / 2, np.maximum(n_g - 1, 1)) * sd / np.sqrt(np.maximum(n_g, 1))
            lo, hi = mean - half, mean + half
            prof[g] = [pct(c, mean[c]) for c in Xn.columns]
            lo_d[g] = [pct(c, lo[c]) for c in Xn.columns]
            hi_d[g] = [pct(c, hi[c]) for c in Xn.columns]
            ci_parts[(g, "Lower")], ci_parts[(g, "Upper")] = lo, hi
        idx = pd.Index(list(Xn.columns), name="Predictor")
        profile = pd.DataFrame(prof, index=idx).round(1)
        p_lo, p_hi = pd.DataFrame(lo_d, index=idx).round(1), pd.DataFrame(hi_d, index=idx).round(1)
        ci = pd.DataFrame(ci_parts)
        ci.columns = pd.MultiIndex.from_tuples(ci.columns, names=["Cluster", ""])
        ci.index.name = "Predictor"
        ci = ci.round(3)

    result = ClusterValidation(metrics=metrics, mapping=map_df, contingency=cont, confusion=conf,
                               labels=assigned, summary=summary, profile=profile, profile_lower=p_lo,
                               profile_upper=p_hi, ci=ci, confidence=confidence, _X=Xn, _clusters=cl)
    if show:
        from .eda import _section, _show_figure, _show_table

        k, c = cont.shape[1], cont.shape[0]
        _section("Validation report of the clustering solution")
        print(f"n = {len(y)} observations | {k} clusters | {c} true classes | matching: "
              + ("one-to-one (Hungarian algorithm)" if matching == "hungarian" else "majority class of each cluster"))
        _show_table(cont, "Contingency table: true class (rows) × cluster (columns)")
        _show_table(map_df, "Class assigned to each cluster")
        _show_table(conf, "Confusion matrix: true class × class assigned through the cluster")
        _show_table(metrics.to_frame(), "Agreement with the true classes")
        m = metrics
        print(f"\nAccuracy = {m['Accuracy']:.3f} (share of observations whose cluster corresponds to their class) | "
              f"ARI = {m['ARI']:.3f} (0 = chance, 1 = perfect) | NMI = {m['NMI']:.3f} (0 = independent, 1 = identical)")
        _show_figure(result.plot_confusion(), True)
        if summary is not None:
            _section("Description of the clusters")
            if dropped:
                print(f"Non-numeric columns not described: {dropped}")
            _show_table(summary, "Mean and standard deviation of each predictor by cluster")
            _show_table(ci, f"{100 * confidence:.0f}% confidence interval of the mean of each predictor by cluster")
            _show_table(profile, "Percentile (within the whole sample) of the mean of each predictor by cluster")
            _show_figure(result.plot_radar(ncol), True)
    return result
