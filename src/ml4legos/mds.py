"""Multidimensional scaling (MDS): classical, metric and non-metric, with their goodness-of-fit measures.

The three methods are fitted with ``dimred`` (``method="cmds"``, ``"mds"`` or
``"nmds"``), from the data or from a dissimilarity matrix
(``distance="precomputed"``). This module adds the MDS-specific diagnostics:

- **Kruskal's Stress-1**: ``sqrt(sum((d̂ - d)²) / sum(d²))``, where ``d`` are
  the distances in the configuration and ``d̂`` the disparities: in metric and
  classical MDS, the dissimilarities multiplied by the optimal scale (ratio
  MDS); in non-metric MDS, their optimal monotone transformation (isotonic
  regression). Kruskal's (1964) guide: 0.20 poor, 0.10 fair, 0.05 good,
  0.025 excellent, 0 perfect (above 0.20, very poor).
- **Raw stress**: ``sum((d̂ - d)²)``.
- **RSQ**: squared correlation between disparities and distances.
- **GOF** (classical only): proportion of the positive eigenvalues captured by
  the retained dimensions.
- **Point stress**: percentage of the raw stress due to each observation.

Plots: ``plot_shepard`` (Shepard diagram), ``plot_stress`` (stress by number
of dimensions) and ``plot_point_stress`` (stress per observation).
"""

from __future__ import annotations

import inspect
import warnings

import numpy as np
import pandas as pd
from scipy.spatial.distance import squareform
from sklearn.isotonic import IsotonicRegression
from sklearn.manifold import MDS
from sklearn.metrics import pairwise_distances

KRUSKAL_GUIDE = ((0.025, "excellent"), (0.05, "good"), (0.10, "fair"), (0.20, "poor"))
"""Guía de Kruskal (1964) para el Stress-1: valores de referencia y etiqueta."""

MDS_METHODS = ("cmds", "mds", "nmds")


def kruskal_label(stress1: float) -> str:
    """Rating of Stress-1 according to Kruskal's guide (in English, for the plots)."""
    if stress1 <= 1e-12:
        return "perfect"
    for limit, label in KRUSKAL_GUIDE:
        if stress1 <= limit:
            return label
    return "very poor"


# --------------------------------------------------------------------------- disimilaridades
def dissimilarities(X: pd.DataFrame | np.ndarray, distance: str = "euclidean") -> np.ndarray:
    """Square matrix of dissimilarities between observations.

    Parameters
    ----------
    X
        Data (observations x variables) or, with ``distance="precomputed"``, the
        square dissimilarity matrix itself.
    distance
        Any metric of ``sklearn.metrics.pairwise_distances`` or of
        ``scipy.spatial.distance.pdist`` (``"euclidean"``, ``"manhattan"``,
        ``"cosine"``, ``"correlation"``, ``"chebyshev"``...), or ``"precomputed"``.
    """
    A = np.asarray(X, dtype=float)
    if distance == "precomputed":
        if A.ndim != 2 or A.shape[0] != A.shape[1]:
            raise ValueError("With distance='precomputed', X must be a square dissimilarity matrix.")
        if not np.allclose(A, A.T, equal_nan=True):
            raise ValueError("The dissimilarity matrix must be symmetric.")
        if (A < 0).any() or not np.allclose(np.diag(A), 0):
            raise ValueError("Dissimilarities must be >= 0 and the diagonal must be 0.")
        return A
    return pairwise_distances(A, metric=distance)


# --------------------------------------------------------------------------- ajuste
def classical_mds(D: np.ndarray, n_components: int) -> tuple[np.ndarray, np.ndarray]:
    """Classical MDS (Torgerson-Gower): coordinates and all eigenvalues (largest to smallest)."""
    n = D.shape[0]
    J = np.eye(n) - np.ones((n, n)) / n
    B = -0.5 * J @ (D ** 2) @ J
    vals, vecs = np.linalg.eigh(B)
    order = np.argsort(vals)[::-1]
    vals, vecs = vals[order], vecs[:, order]
    k = n_components
    pos = np.clip(vals[:k], 0, None)
    coords = vecs[:, :k] * np.sqrt(pos)
    # signo determinista: la mayor coordenada en valor absoluto de cada eje, positiva
    signs = np.sign(coords[np.abs(coords).argmax(axis=0), range(k)])
    signs[signs == 0] = 1
    return coords * signs, vals


def _smacof_estimator(n_components: int, metric: bool, seed, **params) -> MDS:
    """scikit-learn MDS on precomputed dissimilarities, compatible with 1.7 to 1.9+."""
    sig = inspect.signature(MDS).parameters
    kw = {"n_components": n_components, "random_state": seed, "n_init": 4, "max_iter": 500}
    if "metric_mds" in sig:  # scikit-learn >= 1.8
        kw.update(metric_mds=metric, metric="precomputed", init="random")
    else:
        kw.update(metric=metric, dissimilarity="precomputed")
    kw.update(params)
    return MDS(**kw)


def fit_mds(D: np.ndarray, method: str, n_components: int, seed=None, **params):
    """Fit an MDS on ``D`` and return ``(coordinates, model, eigenvalues or None)``."""
    if method == "cmds":
        coords, vals = classical_mds(D, n_components)
        return coords, None, vals
    model = _smacof_estimator(n_components, method == "mds", seed, **params)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        coords = model.fit_transform(D)
    return coords, model, None


# --------------------------------------------------------------------------- diagnóstico
def mds_diagnostics(D: np.ndarray, coords: np.ndarray, nonmetric: bool, index=None) -> dict:
    """Goodness-of-fit measures of an MDS configuration.

    Returns a dictionary with the dissimilarities, distances and disparities
    (condensed format), ``stress_raw``, ``stress1``, ``rsq`` and
    ``point_stress`` (percentage of the stress due to each observation).
    """
    delta = squareform(D, checks=False)
    dist = squareform(pairwise_distances(coords), checks=False)
    if nonmetric:
        disp = IsotonicRegression().fit_transform(delta, dist)
    else:  # MDS de razón: disparidades proporcionales a las disimilaridades, con la escala óptima
        disp = delta * (delta @ dist) / max(delta @ delta, 1e-300)
    resid2 = (disp - dist) ** 2
    raw = float(resid2.sum())
    stress1 = float(np.sqrt(raw / max((dist ** 2).sum(), 1e-300)))
    rsq = float(np.corrcoef(disp, dist)[0, 1] ** 2) if dist.std() > 0 and disp.std() > 0 else np.nan
    per_point = squareform(resid2).sum(axis=1) / 2  # cada par se reparte entre sus dos puntos
    point = pd.Series(100 * per_point / max(raw, 1e-300), index=index, name="Stress (%)")
    return {"delta": delta, "distances": dist, "disparities": disp, "stress_raw": raw,
            "stress1": stress1, "rsq": rsq, "point_stress": point}


def stress_table(
    X,
    method: str = "nmds",
    dimensions=range(1, 7),
    distance: str = "euclidean",
    scale: str | None = "standard",
    seed: int | None = 42,
    **params,
) -> pd.DataFrame:
    """Stress-1, RSQ (and GOF for classical MDS) by number of dimensions.

    Useful to choose the dimension: look for the elbow or the first value with a
    fair (<= 0.10) or good (<= 0.05) Stress-1.

    Parameters
    ----------
    X
        Numeric data or dissimilarity matrix (``distance="precomputed"``).
    method
        ``"cmds"``, ``"mds"`` or ``"nmds"``.
    dimensions
        Numbers of dimensions to try.
    distance
        Dissimilarity metric (see ``dissimilarities``).
    scale
        Prior scaling of the data: ``"standard"``, ``"minmax"`` or None.
    seed
        Seed.
    **params
        Parameters of scikit-learn's ``MDS`` (``n_init``, ``max_iter``...).
    """
    if method not in MDS_METHODS:
        raise ValueError(f"method must be one of {MDS_METHODS}.")
    from .projection import _scale_data

    Z, _ = _scale_data(X, scale) if distance != "precomputed" else (np.asarray(X, dtype=float), None)
    D = dissimilarities(Z, distance)
    rows = []
    for k in dimensions:
        coords, _, vals = fit_mds(D, method, k, seed, **params)
        diag = mds_diagnostics(D, coords, method == "nmds")
        row = {"Dimensions": k, "Stress-1": diag["stress1"], "Fit (Kruskal)": kruskal_label(diag["stress1"]),
               "RSQ": diag["rsq"], "Raw stress": diag["stress_raw"]}
        if vals is not None:
            row["GOF (%)"] = 100 * np.clip(vals[:k], 0, None).sum() / np.clip(vals, 0, None).sum()
        rows.append(row)
    return pd.DataFrame(rows).set_index("Dimensions").round(4)


# --------------------------------------------------------------------------- gráficos
def _need_mds(proj):
    if proj.method not in MDS_METHODS:
        raise ValueError(f"This plot is for multidimensional scaling (cmds, mds, nmds), not for {proj.name}.")
    return proj.diagnostics


def plot_shepard(proj, max_pairs: int = 20000, seed: int = 0, figsize=(7, 6), show: bool = True):
    """Shepard diagram: original dissimilarities against distances in the configuration.

    Each point is a pair of observations. In metric and classical MDS the reference
    is the line ``d = b·δ`` (b = optimal scale); in non-metric MDS, the fitted monotone
    function (disparities, as a staircase). The closer the points are to the
    reference, the better the fit. The title shows Stress-1, its rating and RSQ.

    Parameters
    ----------
    proj
        Result of ``dimred`` with ``method`` ``"cmds"``, ``"mds"`` or ``"nmds"``.
    max_pairs
        Maximum number of pairs drawn (random sample if there are more).
    seed
        Seed of the sample of pairs.
    figsize
        Figure size.
    show
        If True, shows the figure.
    """
    import matplotlib.pyplot as plt

    from .projection import _finish

    d = _need_mds(proj)
    delta, dist, disp = d["delta"], d["distances"], d["disparities"]
    idx = np.arange(len(delta))
    if len(idx) > max_pairs:
        idx = np.random.default_rng(seed).choice(idx, max_pairs, replace=False)
    fig, ax = plt.subplots(figsize=figsize)
    few = len(idx) <= 500
    ax.scatter(delta[idx], dist[idx], s=25 if few else 6, alpha=0.35 if len(idx) > 2000 else 0.8,
               color="#4C72B0", edgecolor="white" if few else "none", linewidth=0.5, zorder=3,
               label="Pairs of individuals")
    order = np.argsort(delta)
    if proj.method == "nmds":
        ax.step(delta[order], disp[order], where="post", color="#C44E52", lw=2, label="Monotone fit (disparities)")
    else:
        b = (delta @ dist) / max(delta @ delta, 1e-300)
        lim = np.array([0, delta.max()])
        ax.plot(lim, b * lim, color="#C44E52", lw=2, label=f"Perfect fit (d = {b:.3g}·δ)")
    ax.set_xlabel("Original dissimilarity (δ)")
    ax.set_ylabel("Distance in the configuration (d)")
    ax.set_title(f"{proj.name}: Shepard diagram\nStress-1 = {d['stress1']:.4f} ({kruskal_label(d['stress1'])}), "
                 f"RSQ = {d['rsq']:.4f}")
    ax.legend(frameon=False, fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return _finish(fig, show)


def plot_stress(table: pd.DataFrame, figsize=(8, 4.8), show: bool = True):
    """Stress-1 by number of dimensions, with Kruskal's reference values.

    Parameters
    ----------
    table
        Result of ``stress_table``.
    figsize
        Figure size.
    show
        If True, shows the figure.
    """
    import matplotlib.pyplot as plt

    from .projection import _finish

    fig, ax = plt.subplots(figsize=figsize)
    k = table.index.to_numpy()
    ax.plot(k, table["Stress-1"], "o-", color="#4C72B0", lw=2, label="Stress-1")
    colors = {"excellent": "#55A868", "good": "#8CBF6E", "fair": "#DD8452", "poor": "#C44E52"}
    for limit, label in KRUSKAL_GUIDE:
        ax.axhline(limit, ls="--", lw=1, color=colors[label], label=f"{limit} ({label})")
    for x, s in zip(k, table["Stress-1"]):
        ax.text(x, s, f" {s:.3f}", fontsize=8, va="bottom")
    ax.set_xticks(k)
    ax.set_xlabel("Number of dimensions")
    ax.set_ylabel("Kruskal Stress-1")
    ax.set_ylim(0, max(0.22, table["Stress-1"].max() * 1.15))
    ax.set_title("Stress-1 by number of dimensions (look for the elbow)")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(True, ls="--", alpha=0.4)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return _finish(fig, show)


def plot_point_stress(proj, top: int | None = 20, figsize=None, show: bool = True):
    """Contribution of each observation to the stress (%): the worst represented at the top.

    Parameters
    ----------
    proj
        Result of ``dimred`` with MDS.
    top
        Number of observations shown (None = all).
    figsize
        Figure size.
    show
        If True, shows the figure.
    """
    import matplotlib.pyplot as plt

    from .projection import _finish

    s = _need_mds(proj)["point_stress"].sort_values(ascending=False)
    if top:
        s = s.iloc[:top]
    s = s.iloc[::-1]
    fig, ax = plt.subplots(figsize=figsize or (7, max(3, 0.3 * len(s) + 1.2)))
    mean = 100 / len(proj.scores)
    ax.barh(s.index.astype(str), s, color=["#C44E52" if v > 2 * mean else "#4C72B0" for v in s])
    ax.axvline(mean, color="black", ls="--", lw=1, label=f"Average ({mean:.2f}%)")
    ax.set_xlabel("Share of the raw stress (%)")
    ax.set_ylabel("Individual")
    ax.set_title(f"{proj.name}: stress by individual (red = more than twice the average)")
    ax.legend(frameon=False, fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return _finish(fig, show)
