"""Tools for hierarchical cluster analysis (``AgglomerativeClustering``).

* ``plot_dendrogram``: dendrogram of a scikit-learn hierarchical model (or of a
  scipy linkage matrix), with automatic truncation when there are many
  observations, cut into k clusters or at a height, branches coloured by cluster
  and a table of the heights of the last merges to choose the number of clusters.
* ``Hclust_selected_k``: choice of the number of clusters with the same four
  criteria as ``Kmeans_selected_k`` (elbow, silhouette, Calinski-Harabasz and
  Davies-Bouldin). Once k is chosen, the silhouette (``silhouette_plot`` with
  ``method="hierarchical"`` or ``labels=``) and the validation
  (``validate_clusters``) are the same as in K-means.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

__all__ = ["DendrogramResult", "plot_dendrogram", "linkage_matrix", "Hclust_selected_k", "hclust_selected_k"]

_DARK, _MID = "#08519c", "#4292c6"
_MARK = "#e6550d"
_GREY = "#969696"
# shades of blue alternating light/dark so that two neighbouring clusters can be told apart
_BRANCH_COLORS = ["#08519c", "#6baed6", "#08306b", "#4292c6", "#2171b5", "#9ecae1"]


# =========================================================================== utilidades
def _final_step(model):
    """Return (preprocessing, final estimator) if ``model`` is a Pipeline."""
    from sklearn.pipeline import Pipeline

    if isinstance(model, Pipeline):
        return model[:-1], model[-1]
    return None, model


def _has_full_tree(est) -> bool:
    return (hasattr(est, "children_") and getattr(est, "distances_", None) is not None
            and est.children_.shape[0] == est.n_leaves_ - 1)


def linkage_matrix(model) -> np.ndarray:
    """scipy linkage matrix from a fitted ``AgglomerativeClustering``.

    Row ``i`` of ``children_`` holds the two nodes merged at step ``i``: an index
    smaller than ``n`` is an observation and one greater than or equal to ``n``
    is the cluster formed at step ``index - n``. From ``children_``, the heights
    ``distances_`` and the number of observations in each merge, the matrix
    ``[child1, child2, distance, no. of observations]`` expected by
    ``scipy.cluster.hierarchy.dendrogram`` and ``fcluster`` is built.

    Parameters
    ----------
    model : AgglomerativeClustering or Pipeline
        Model fitted with the full tree and its distances
        (``compute_distances=True`` or ``distance_threshold``).

    Returns
    -------
    numpy.ndarray
        Linkage matrix of shape ``(n - 1) × 4``.
    """
    _, est = _final_step(model)
    if not _has_full_tree(est):
        raise ValueError("The model does not keep the full tree with its distances: fit it with "
                         "compute_distances=True (and compute_full_tree=True if you set n_clusters) or use "
                         "plot_dendrogram(model, X), which refits it.")
    children = est.children_
    n = est.n_leaves_
    counts = np.zeros(children.shape[0])
    for i, (a, b) in enumerate(children):
        counts[i] = (1 if a < n else counts[a - n]) + (1 if b < n else counts[b - n])
    return np.column_stack([children, est.distances_, counts]).astype(float)


def _check_linkage(Z) -> np.ndarray:
    Z = np.asarray(Z, dtype=float)
    if Z.ndim != 2 or Z.shape[1] != 4:
        raise ValueError("A linkage matrix must have 4 columns: child1, child2, distance and number of "
                         "observations.")
    return Z


def _cut_height(heights: np.ndarray, k: int) -> float:
    """Height between the merge that leaves k clusters and the next one."""
    h = np.sort(heights)
    n = len(h) + 1
    if not 1 <= k <= n:
        raise ValueError(f"n_clusters must be between 1 and {n}.")
    if k == 1:
        return float(h[-1]) * 1.02
    if k == n:
        return float(h[0]) / 2
    return float(h[n - k - 1] + h[n - k]) / 2


# =========================================================================== resultado
@dataclass
class DendrogramResult:
    """Result of ``plot_dendrogram``.

    Attributes
    ----------
    linkage : numpy.ndarray
        scipy linkage matrix, ``(n - 1) × 4``.
    merges : pandas.DataFrame
        Last merges, indexed by the number of clusters k before each one: merge
        height (``Height``), jump from the previous merge (``Jump``) and ratio
        of both heights (``Ratio``). A large jump means that distant clusters
        are being joined, so the k of that jump is a good candidate.
    k_jump : int
        Number of clusters (between 2 and 10) with the largest relative jump
        (``Ratio``). The ratio and not the difference is used because heights
        grow as one goes up the tree and the difference always favours small k.
    n_clusters : int or None
        Number of clusters of the cut (if a cut was requested).
    height : float or None
        Height of the cut.
    labels : numpy.ndarray or None
        Cluster of each observation with the cut (0, 1, ...), in the
        left-to-right order of the dendrogram.
    sizes : pandas.Series or None
        Size of each cluster of the cut.
    model : object
        Model used (refitted if needed to obtain the full tree).
    observation_names : list or None
        Names of the observations (DataFrame index).
    linkage_method : str
        Linkage method (``ward``, ``complete``, ``average``, ``single``).
    dendrogram : dict
        What ``scipy.cluster.hierarchy.dendrogram`` returned in the last
        drawing (``ivl``, ``leaves``, ``color_list``...).
    """

    linkage: np.ndarray = field(repr=False)
    merges: pd.DataFrame
    k_jump: int
    n_clusters: int | None = None
    height: float | None = None
    labels: np.ndarray | None = field(default=None, repr=False)
    sizes: pd.Series | None = None
    model: object = field(default=None, repr=False)
    observation_names: list | None = field(default=None, repr=False)
    linkage_method: str = ""
    dendrogram: dict = field(default_factory=dict, repr=False)

    @property
    def n(self) -> int:
        """Number of observations."""
        return self.linkage.shape[0] + 1

    def plot(self, truncate="auto", p: int = 30, max_leaves: int = 50, labels=None,
             color: bool = True, orientation: str = "top", ax=None, title: str | None = None,
             **kwargs):
        """Draw the dendrogram.

        Parameters
        ----------
        truncate : {"auto", "lastp", "level", None}
            ``"auto"``: full tree if there are at most ``max_leaves``
            observations and, otherwise, ``"lastp"``. ``"lastp"``: only the ``p``
            top nodes (the last ``p - 1`` merges); each leaf is a collapsed
            branch with its number of observations in brackets.
            ``"level"``: at most ``p`` levels below the root.
            ``None``: full tree.
        p : int, default 30
            Truncation parameter. With a cut into k clusters at least k is used.
        max_leaves : int, default 50
            Maximum number of observations to draw the full tree with
            ``truncate="auto"``.
        labels : list, optional
            Leaf names (by default, the DataFrame index).
        color : bool, default True
            Colour the branches of each cluster of the cut (in shades of blue;
            above the cut, in grey).
        orientation : {"top", "bottom", "left", "right"}
            Orientation of the dendrogram.
        ax : matplotlib.axes.Axes, optional
            Axes to draw on (to combine several dendrograms in one figure).
        title : str, optional
            Plot title.
        **kwargs
            Other arguments of ``scipy.cluster.hierarchy.dendrogram``
            (``show_contracted``, ``leaf_rotation``, ``leaf_font_size``,
            ``color_threshold``...); they take priority over the previous ones.

        Returns
        -------
        matplotlib.figure.Figure
        """
        import matplotlib.pyplot as plt
        from scipy.cluster.hierarchy import dendrogram, set_link_color_palette

        n = self.n
        if truncate == "auto":
            truncate = "lastp" if n > max_leaves else None
        if truncate not in (None, "none", "lastp", "level"):
            raise ValueError('truncate must be "auto", "lastp", "level" or None.')
        truncate = None if truncate == "none" else truncate
        if truncate == "lastp" and self.n_clusters:
            p = max(p, self.n_clusters)
        if truncate == "lastp":
            p = min(p, n)

        opts: dict = {"orientation": orientation, "above_threshold_color": _GREY}
        if truncate:
            opts.update(truncate_mode=truncate, p=p, show_leaf_counts=True, show_contracted=True)
            n_shown = p if truncate == "lastp" else None
        else:
            n_shown = n
        if labels is None and self.observation_names is not None and not truncate:
            labels = self.observation_names
        if labels is not None:
            opts["labels"] = [str(v) for v in labels]
        if not truncate and n > 200:
            opts["no_labels"] = True
        if self.height is not None and color:
            opts["color_threshold"] = self.height
        else:
            opts["color_threshold"] = 0  # everything in the same colour
            opts["above_threshold_color"] = _DARK
        vertical = orientation in ("top", "bottom")
        if n_shown is None or n_shown <= 60:
            opts["leaf_rotation"] = 90 if vertical else 0
        opts.update(kwargs)

        if ax is None:
            leaves = n_shown or 40
            if vertical:
                size = (min(18, max(8, 0.28 * leaves + 2)), 5)
            else:
                size = (8, min(16, max(4.5, 0.25 * leaves + 1.5)))
            fig, ax = plt.subplots(figsize=size, layout="constrained")
        else:
            fig = ax.figure

        set_link_color_palette(_BRANCH_COLORS)
        try:
            self.dendrogram = dendrogram(self.linkage, ax=ax, **opts)
        finally:
            set_link_color_palette(None)

        if self.height is not None:
            line = ax.axhline if vertical else ax.axvline
            lab = f"Cut at {self.height:.3g}" + (f" ({self.n_clusters} clusters)" if self.n_clusters else "")
            line(self.height, color=_MARK, ls="--", lw=1.4, label=lab)
            ax.legend(loc="upper right" if orientation != "right" else "upper left", fontsize=9)
        dist_label = f"Distance ({self.linkage_method} linkage)" if self.linkage_method else "Distance"
        (ax.set_ylabel if vertical else ax.set_xlabel)(dist_label)
        if truncate == "lastp":
            leaf_lab = f"Clusters (number of observations); last {p - 1} merges"
        elif truncate == "level":
            leaf_lab = f"Top {p} levels of the tree (number of observations)"
        else:
            leaf_lab = "Observations"
        (ax.set_xlabel if vertical else ax.set_ylabel)(leaf_lab)
        ax.grid(axis="y" if vertical else "x", alpha=0.3)
        if title is None:
            title = f"Dendrogram | n = {n}" + (f" | {self.linkage_method} linkage" if self.linkage_method else "")
        ax.set_title(title, fontsize=11)
        return fig

    def __repr__(self) -> str:
        return repr(self.merges)

    def _repr_html_(self) -> str:
        return self.merges._repr_html_()


# =========================================================================== main function
def plot_dendrogram(
    model,
    X=None,
    n_clusters: int | None = None,
    height: float | None = None,
    truncate="auto",
    p: int = 30,
    max_leaves: int = 50,
    labels=None,
    n_merges: int = 10,
    show: bool = True,
    **kwargs,
) -> DendrogramResult:
    """Dendrogram of a hierarchical cluster analysis.

    ``AgglomerativeClustering`` does not draw the dendrogram; scipy draws it from
    the **linkage matrix** ``[child1, child2, distance, no. of observations]``,
    which is rebuilt from ``children_`` (the nodes merged at each step),
    ``distances_`` (the height of each merge) and the number of observations
    under each merge (see ``linkage_matrix``).

    The function adapts to each situation:

    * **model without distances or with an incomplete tree** (fitted with
      ``n_clusters`` and without ``compute_distances=True``): if ``X`` is given,
      a copy is refitted with ``compute_distances=True`` and
      ``compute_full_tree=True``; without ``X``, an explanatory error;
    * **unfitted model**: it is fitted with ``X``;
    * **Pipeline** (for example, standardisation + ``AgglomerativeClustering``):
      the last step is used and, if refitting is needed, ``X`` first goes
      through the preprocessing;
    * **scipy linkage matrix** (``scipy.cluster.hierarchy.linkage``): used
      directly;
    * **many observations**: with ``truncate="auto"`` the tree is drawn in full
      up to ``max_leaves`` leaves and, above that, only its ``p`` top nodes
      (``truncate_mode="lastp"``), with the number of observations of each
      collapsed branch and marks on the contracted merges;
    * **cut**: with ``n_clusters`` (or ``height``) the cut line is drawn, the
      branches of each cluster in a shade of blue, and the clusters are
      returned. If neither is given, the model's ``n_clusters`` or
      ``distance_threshold`` is used, if it has them.

    It also shows the heights of the last merges and their **jump** (difference
    and ratio with the previous merge): a large jump when going from k to k - 1
    clusters means that distant clusters are joined, so k is a good candidate.
    The k (between 2 and 10) with the largest relative jump is proposed.

    Parameters
    ----------
    model : AgglomerativeClustering, Pipeline or numpy.ndarray
        scikit-learn hierarchical model (fitted or not), a Pipeline ending in
        it or a scipy linkage matrix.
    X : pandas.DataFrame or array-like, optional
        Data the model was (or will be) fitted with. Needed if the model is not
        fitted or does not have the full tree with its distances. If it is a
        DataFrame, its index gives the leaf names.
    n_clusters : int, optional
        Number of clusters of the cut.
    height : float, optional
        Height of the cut (alternative to ``n_clusters``).
    truncate : {"auto", "lastp", "level", None}
        Truncation of the drawing (see ``DendrogramResult.plot``).
    p : int, default 30
        Truncation parameter: leaves (``"lastp"``) or levels (``"level"``).
    max_leaves : int, default 50
        Maximum number of observations to draw the full tree with
        ``truncate="auto"``.
    labels : list, optional
        Names of the observations (by default, the index of ``X``).
    n_merges : int, default 10
        Number of last merges in the heights table.
    show : bool, default True
        Show the report and the plot.
    **kwargs
        Other arguments of ``scipy.cluster.hierarchy.dendrogram``
        (``orientation``, ``color_threshold``, ``leaf_rotation``, ``ax``...).

    Returns
    -------
    DendrogramResult
        Linkage matrix, table of merges, cut and clusters; ``plot()`` redraws
        with other options.

    Examples
    --------
    >>> from sklearn.cluster import AgglomerativeClustering
    >>> model = AgglomerativeClustering(n_clusters=3, linkage="ward").fit(X)
    >>> den = plot_dendrogram(model, X)                # refits with the distances
    >>> den.plot(truncate="level", p=4)                # another truncation
    """
    from scipy.cluster.hierarchy import fcluster

    if n_clusters is not None and height is not None:
        raise ValueError("Set n_clusters or height, not both.")
    names = labels
    if names is None and isinstance(X, pd.DataFrame):
        names = list(X.index)

    method = ""
    used = model
    if isinstance(model, (np.ndarray, list)) and np.asarray(model).ndim == 2:
        Z = _check_linkage(model)
    else:
        from sklearn.base import clone

        prep, est = _final_step(model)
        if not hasattr(est, "children_") and not hasattr(est, "fit"):
            raise TypeError("model must be an AgglomerativeClustering, a Pipeline ending in one or "
                            "a scipy linkage matrix.")
        if not _has_full_tree(est):
            if X is None:
                raise ValueError("The model does not keep the full tree with its distances (it was fitted with "
                                 "n_clusters and without compute_distances=True, or it is not fitted). Pass the "
                                 "data: plot_dendrogram(model, X).")
            new = clone(est)
            params = new.get_params()
            upd = {"compute_distances": True}
            if params.get("distance_threshold") is None:
                upd["compute_full_tree"] = True
            new.set_params(**upd)
            if prep is not None:
                fitted_prep = prep if hasattr(est, "children_") else clone(prep).fit(X)
                Xt = fitted_prep.transform(X)
            else:
                Xt = X
            new.fit(np.asarray(Xt, dtype=float))
            est = new
            used = new if prep is None else model.__class__(list(model.steps[:-1]) + [(model.steps[-1][0], new)])
        Z = linkage_matrix(est)
        method = str(getattr(est, "linkage", ""))
        if n_clusters is None and height is None:
            if getattr(est, "distance_threshold", None) not in (None, 0):
                height = float(est.distance_threshold)
            elif getattr(est, "n_clusters", None) is not None:
                n_clusters = int(est.n_clusters)

    n = Z.shape[0] + 1
    if names is not None and len(names) != n:
        raise ValueError(f"labels has {len(names)} names and there are {n} observations.")

    # table of the last merges: k = clusters before the merge
    h = np.sort(Z[:, 2])
    kmax = min(n, n_merges + 1)
    ks = np.arange(2, kmax + 1)
    heights = h[n - ks]
    prev = np.where(n - ks - 1 >= 0, h[np.clip(n - ks - 1, 0, None)], 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(prev > 0, heights / prev, np.nan)
    merges = pd.DataFrame({"Height": heights, "Jump": heights - prev, "Ratio": ratio},
                          index=pd.Index(ks, name="k"))
    cand = merges.loc[merges.index <= 10, "Ratio"]
    k_jump = int(cand.idxmax()) if cand.notna().any() else int(merges.loc[merges.index <= 10, "Jump"].idxmax())

    labs = sizes = None
    if n_clusters is not None:
        n_clusters = int(n_clusters)
        height = _cut_height(Z[:, 2], n_clusters)
    if height is not None:
        raw = fcluster(Z, t=height, criterion="distance")
        if n_clusters is None:
            n_clusters = int(len(np.unique(raw)))
        # number the clusters from left to right of the dendrogram
        from scipy.cluster.hierarchy import leaves_list

        order = leaves_list(Z)
        seen: dict = {}
        for leaf in order:
            seen.setdefault(raw[leaf], len(seen))
        labs = np.array([seen[r] for r in raw])
        sizes = pd.Series(np.bincount(labs), index=pd.Index(range(n_clusters), name="Cluster"), name="n")

    result = DendrogramResult(linkage=Z, merges=merges.round(4), k_jump=k_jump, n_clusters=n_clusters,
                              height=height, labels=labs, sizes=sizes, model=used,
                              observation_names=names, linkage_method=method)
    ax = kwargs.get("ax")
    if show or ax is not None:
        fig = result.plot(truncate=truncate, p=p, max_leaves=max_leaves, **kwargs)
    if show:
        from .eda import _show_figure, _show_table

        print(f"Hierarchical clustering | n = {n} observations"
              + (f" | {method} linkage" if method else "")
              + (" | model refitted with compute_distances=True" if used is not model else ""))
        _show_table(result.merges, f"Height of the last {len(merges)} merges (k = clusters before the merge)")
        print(f"\nLargest relative jump in height (k between 2 and 10): merging {k_jump} clusters into {k_jump - 1} "
              f"multiplies the height by {merges.loc[k_jump, 'Ratio']:.2f} -> candidate k = {k_jump}.")
        if sizes is not None:
            print(f"Cut at height {height:.4g}: {n_clusters} clusters.")
            _show_table(sizes.to_frame().T, "Cluster sizes (numbered from left to right)")
        if ax is None:
            _show_figure(fig, True)
    return result


# =========================================================================== choice of k
def Hclust_selected_k(  # noqa: N802  (same style as Kmeans_selected_k)
    X,
    k_values=range(2, 9),
    linkage: str = "ward",
    metric: str = "euclidean",
    scale: bool = True,
    show: bool = True,
    **params,
):
    """Choice of the number of clusters of a hierarchical clustering with several criteria.

    For each k in ``k_values`` it cuts the ``AgglomerativeClustering`` tree into
    k clusters and computes the same criteria as ``Kmeans_selected_k``:

    * **within-cluster sum of squares** (the K-means inertia): always decreases
      with k; the **elbow** is sought (*kneedle* method);
    * **mean silhouette** (with the ``metric`` distance): higher = better;
    * **Calinski-Harabasz**: higher = better;
    * **Davies-Bouldin**: lower = better.

    It shows the table of the criteria, the optimal k of each one, the proposed k
    (the most voted; in case of a tie, the one with the highest silhouette) and
    the 2×2 plot. The dendrogram (``plot_dendrogram``) also gives the height of
    the merges, another criterion specific to hierarchical clustering.

    Once k is chosen, the rest of the analysis is that of K-means:
    ``silhouette_plot(X, k, method="hierarchical", linkage=...)`` or
    ``silhouette_plot(X, labels=res.labels[k])`` and
    ``validate_clusters(y, res.labels[k], X)``.

    Parameters
    ----------
    X : pandas.DataFrame or array-like
        Numeric predictors, without missing values.
    k_values : iterable of int
        Sequence of numbers of clusters evaluated (2 to 8 by default).
    linkage : {"ward", "complete", "average", "single"}
        Linkage criterion. ``ward`` (default) joins the clusters that least
        increase the within-cluster sum of squares.
    metric : str, default "euclidean"
        Distance between observations (``ward`` only accepts Euclidean); also
        used in the silhouette.
    scale : bool
        Standardise the predictors before clustering (recommended).
    show : bool
        Show the table, the report and the plot.
    **params
        Other parameters of ``sklearn.cluster.AgglomerativeClustering``.

    Returns
    -------
    KSelectionResult
        With ``table``, ``best``, ``k`` (proposed), ``labels`` ``{k: array}``,
        ``models`` ``{k: AgglomerativeClustering}`` and ``plot()``.
    """
    from sklearn.cluster import AgglomerativeClustering

    from .kmeans import _check_ks, _matrix, _select_k

    if linkage == "ward" and metric != "euclidean":
        raise ValueError('The "ward" linkage only accepts metric="euclidean".')
    A = _matrix(X, scale)
    ks = _check_ks(k_values, len(A))

    def fitter(k):
        m = AgglomerativeClustering(n_clusters=k, linkage=linkage, metric=metric, **params).fit(A)
        return m.labels_, m

    return _select_k(A, ks, fitter, method=f"Hierarchical clustering ({linkage} linkage)", scaled=scale,
                     show=show, metric=metric,
                     header=f"Hierarchical clustering ({linkage} linkage, {metric} distance) with k in {ks} | "
                     f"n = {len(A)} observations, {A.shape[1]} predictors" + (" (standardized)" if scale else ""))


hclust_selected_k = Hclust_selected_k
"""Alias en minúsculas de ``Hclust_selected_k``."""
