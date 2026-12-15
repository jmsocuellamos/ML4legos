"""Principal components, other linear projections and manifold learning: fitting and plots.

Adaptation of the functions in ``cpl_lib.py`` (designed for PCA) to all of
scikit-learn's dimensionality reduction methods:

| Original function | New function |
|---|---|
| ``var_contrib`` | ``dimred`` (``.loadings`` and ``.scores``) |
| ``plot_var_explained``, ``graf_PCA`` | ``variance_table`` and ``plot_variance`` |
| ``optim_ncomp`` | ``choose_n_components`` |
| ``plot_contrib`` | ``plot_loadings`` |
| ``biplot_loadings`` | ``plot_variables`` |
| ``biplot_coordenadas`` | ``plot_scores`` |
| ``biplot_conjoint`` | ``biplot`` |
| (new) | ``plot_projections``: several methods side by side |
| (new) | ``plot_variable_map``: projection coloured by each variable |

What each method offers:

- **Linear methods** (PCA, Incremental PCA, Truncated SVD, Sparse PCA, factor
  analysis, ICA, NMF): each component is a combination of the variables, so
  they have **loadings** and contributions (``plot_loadings``,
  ``plot_variables``, ``biplot``). The explained variance is exact in PCA/SVD;
  in factor analysis it is the sum of squared loadings of each factor; in
  Sparse PCA, ICA and NMF, the R² of reconstructing the data with the first k
  components. In ICA the loadings are the mixing matrix (``mixing_``).
- **Kernel PCA**: variance in the kernel space, but no loadings.
- **Manifold** (Isomap, LLE, Spectral, t-SNE, UMAP): no variance or loadings;
  they are assessed with trustworthiness.
- **Multidimensional scaling** (classical, metric and non-metric): no loadings;
  assessed with Kruskal's Stress-1, RSQ and, for classical MDS, the
  goodness of fit of the eigenvalues (see ``ml4legos.mds``).

All methods are compared with the **trustworthiness** (Venna and Kaski,
2001) of the first two dimensions: proportion, between 0 and 1, of local
neighbours that are preserved. For each observation its k neighbours in the
projection (``n_neighbors``) are examined and those that were not neighbours in
the original data are penalised, the more the further away they were.
1 = no false neighbours; > 0.95 very good; ~0.90 good; < 0.80 the projection
brings distant points together. It only measures local structure, not the
distances between groups.

In methods without loadings the dimensions are not combinations of the
variables, so there are no contributions to interpret. To see how each variable
is distributed over the projection, use ``plot_variable_map``.
"""

from __future__ import annotations

import time
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.decomposition import (
    NMF,
    PCA,
    FactorAnalysis,
    FastICA,
    IncrementalPCA,
    KernelPCA,
    SparsePCA,
    TruncatedSVD,
)
from sklearn.manifold import TSNE, Isomap, LocallyLinearEmbedding, SpectralEmbedding
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from ._trust import TRUST_MAX_SAMPLES, sampled_trustworthiness
from .eda import is_factor
from .mds import MDS_METHODS, dissimilarities, fit_mds, kruskal_label, mds_diagnostics

# --------------------------------------------------------------------------- catalogue
# id -> (name, constructor(n_components, seed, **params), family, column prefix)
_METHODS: dict[str, tuple] = {
    "pca": ("PCA", lambda n, s, **p: PCA(n_components=n, random_state=s, **p), "variance", "PC"),
    "ipca": ("Incremental PCA", lambda n, s, **p: IncrementalPCA(n_components=n, **p), "variance", "PC"),
    "svd": ("Truncated SVD", lambda n, s, **p: TruncatedSVD(n_components=n, random_state=s, **p), "variance", "PC"),
    "kpca": ("Kernel PCA", lambda n, s, **p: KernelPCA(n_components=n, random_state=s, **{"kernel": "rbf", **p}), "kernel", "PC"),
    "sparsepca": ("Sparse PCA", lambda n, s, **p: SparsePCA(n_components=n, random_state=s, **p), "linear", "PC"),
    "fa": ("Factor Analysis", lambda n, s, **p: FactorAnalysis(n_components=n, random_state=s, **p), "factor", "F"),
    "ica": ("Fast ICA", lambda n, s, **p: FastICA(n_components=n, random_state=s, **{"max_iter": 1000, **p}), "linear", "IC"),
    "nmf": ("NMF", lambda n, s, **p: NMF(n_components=n, random_state=s, **{"max_iter": 1000, "init": "nndsvda", **p}), "linear", "C"),
    "isomap": ("Isomap", lambda n, s, **p: Isomap(n_components=n, **p), "manifold", "Dim"),
    "lle": ("Locally Linear Embedding", lambda n, s, **p: LocallyLinearEmbedding(n_components=n, random_state=s, **p), "manifold", "Dim"),
    "spectral": ("Spectral Embedding", lambda n, s, **p: SpectralEmbedding(n_components=n, random_state=s, **p), "manifold", "Dim"),
    "cmds": ("Classical MDS", None, "mds", "Dim"),
    "mds": ("Metric MDS", None, "mds", "Dim"),
    "nmds": ("Non-metric MDS", None, "mds", "Dim"),
    "tsne": ("t-SNE", lambda n, s, **p: TSNE(n_components=n, random_state=s, **{"init": "pca", **p}), "manifold", "Dim"),
}


def _umap(n, s, **p):
    try:
        from umap import UMAP
    except ImportError as exc:
        raise ImportError("UMAP needs the 'manifold' extra: pip install 'ml4legos[manifold]'.") from exc
    return UMAP(n_components=n, random_state=s, **p)


_METHODS["umap"] = ("UMAP", _umap, "manifold", "Dim")

METHODS = {k: v[0] for k, v in _METHODS.items()}
"""Métodos disponibles en ``dimred``: identificador -> nombre."""

_DEFAULT_ALL = ("pca", "ipca", "kpca", "fa", "sparsepca")  # n_components=None -> all
LINEAR_FAMILIES = ("variance", "factor", "linear")
"""Familias con cargas (contribuciones de las variables): PCA, SVD, Sparse PCA, FA, ICA, NMF."""


# --------------------------------------------------------------------------- resultado
@dataclass
class Projection:
    """Result of ``dimred``: the fitted model and everything needed for the tables and plots.

    Attributes
    ----------
    method
        Method identifier (``"pca"``, ``"tsne"``...).
    name
        Readable name of the method.
    family
        ``"variance"``, ``"kernel"``, ``"factor"``, ``"linear"`` or ``"manifold"``.
    model
        Fitted scikit-learn estimator.
    scaler
        Fitted scaler applied beforehand (or None).
    scores
        Coordinates of each observation on each component (rows = indices of ``X``).
    loadings
        Loadings of each variable on each component (``components_``), or None if
        the method has none (Kernel PCA and manifold).
    correlations
        Pearson correlation of each original variable with each component.
        In non-linear methods it is only descriptive (they are not contributions).
        None when starting from a dissimilarity matrix.
    variance
        Table of explained (%) and cumulative (%) variance, or None (manifold).
    variance_note
        How the variance was computed for this method.
    quality
        Quality measures: ``Trustworthiness (2D)`` and, depending on the method,
        reconstruction error, KL divergence or, in MDS, Stress-1, RSQ and GOF.
    diagnostics
        In MDS: dissimilarities, distances, disparities and point stress
        (see ``ml4legos.mds.mds_diagnostics``).
    """

    method: str
    name: str
    family: str
    model: object
    scaler: object
    columns: list[str]
    scores: pd.DataFrame
    loadings: pd.DataFrame | None
    correlations: pd.DataFrame | None
    variance: pd.DataFrame | None
    variance_note: str
    quality: dict = field(default_factory=dict)
    diagnostics: dict = field(default_factory=dict)

    @property
    def has_loadings(self) -> bool:
        """True if the method has loadings, i.e. contributions of the variables (linear methods)."""
        return self.loadings is not None

    @property
    def components(self) -> list[str]:
        return list(self.scores.columns)

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Project new data (not available for t-SNE, MDS or Spectral Embedding)."""
        if self.model is None or not hasattr(self.model, "transform"):
            raise AttributeError(f"{self.name} cannot project new data; only the data used for fitting.")
        Z = X[self.columns].to_numpy(dtype=float)
        if self.scaler is not None:
            Z = self.scaler.transform(Z)
        return pd.DataFrame(self.model.transform(Z), columns=self.components, index=X.index)

    def __repr__(self) -> str:
        return f"Projection(method='{self.method}', components={len(self.components)}, n={len(self.scores)})"


# --------------------------------------------------------------------------- ajuste
def dimred(
    X: pd.DataFrame,
    method: str = "pca",
    n_components: int | None = None,
    scale: str | None = "standard",
    seed: int | None = 42,
    n_neighbors: int = 5,
    distance: str = "euclidean",
    trust_samples: int | None = TRUST_MAX_SAMPLES,
    model_params: dict | None = None,
    **params,
) -> Projection:
    """Fit a dimensionality reduction method and return its results.

    Replaces ``var_contrib``: the loadings are in ``.loadings`` and the
    coordinates of the observations in ``.scores``.

    Parameters
    ----------
    X
        Numeric data without the target variable, for example ``X_train`` from
        ``preproces_df``. Non-numeric columns raise an error.
    method
        Method identifier (see ``METHODS``): ``"pca"``, ``"ipca"``,
        ``"svd"``, ``"kpca"``, ``"sparsepca"``, ``"fa"``, ``"ica"``, ``"nmf"``,
        ``"isomap"``, ``"lle"``, ``"spectral"``, ``"tsne"``, ``"umap"`` or, for
        multidimensional scaling, ``"cmds"`` (classical), ``"mds"`` (metric,
        SMACOF) and ``"nmds"`` (non-metric).
    n_components
        Number of components. By default: the maximum possible, ``min(n, p)``
        (n observations and p variables), in PCA, Incremental PCA, Kernel PCA,
        Sparse PCA and factor analysis; ``min(n, p - 1)`` in Truncated SVD; 2 in
        the rest.
    scale
        Prior scaling: ``"standard"`` (default, mean 0 and SD 1, as in a PCA on
        the correlation matrix), ``"minmax"`` or None (the data are already
        scaled, for example from ``preproces_df``). NMF needs non-negative data:
        with ``"standard"`` it switches to ``"minmax"`` with a warning.
    seed
        Seed for the random methods.
    n_neighbors
        Neighbours (k) to compute the trustworthiness: proportion, between 0 and
        1, of neighbours in the projection that were also neighbours in the
        original data (penalising more the farther false neighbours). See the
        help page.
    trust_samples
        With more observations than this number, the trustworthiness is computed
        on a random sample of that size (it compares every pair of observations
        and, with tens of thousands, would exhaust the memory). None always uses
        all of them.
    distance
        MDS only: dissimilarity between observations (``"euclidean"``,
        ``"manhattan"``, ``"cosine"``... see ``ml4legos.mds.dissimilarities``) or
        ``"precomputed"`` if ``X`` is already a square dissimilarity matrix (its
        indices name the observations).
    **params
        Other parameters of the scikit-learn estimator, for example
        ``kernel="poly"`` in Kernel PCA or ``perplexity=50`` in t-SNE.
    model_params
        Parameters of the scikit-learn estimator whose names clash with those of
        ``dimred`` itself, for example the neighbours of the graph in Isomap,
        LLE, Spectral Embedding or UMAP (``model_params={"n_neighbors": 10}``;
        the ``n_neighbors`` argument of ``dimred`` is only used for the
        trustworthiness) or the LLE variant
        (``model_params={"method": "modified"}``). They are added to ``params``
        and win over them.

    Returns
    -------
    Projection
        Fitted model, coordinates, loadings, correlations, variance and quality
        (including the fitting time in seconds, ``"Fit time (s)"``).
    """
    params = {**params, **(model_params or {})}
    if method not in _METHODS:
        raise ValueError(f"Invalid method {method!r}. Options: {', '.join(_METHODS)}.")
    if not isinstance(X, pd.DataFrame):
        X = pd.DataFrame(X, columns=[f"x{i + 1}" for i in range(np.asarray(X).shape[1])])
    name, build, family, prefix = _METHODS[method]
    if distance != "euclidean" and family != "mds":
        raise ValueError("distance is only used with multidimensional scaling (cmds, mds, nmds).")
    precomputed = distance == "precomputed"
    if not precomputed:
        _check_numeric(X)
    elif X.isna().any().any():
        raise ValueError("The dissimilarity matrix has missing values.")

    n, p = X.shape
    if n_components is None:
        if method in _DEFAULT_ALL:
            n_components = min(n, p)
        elif method == "svd":
            n_components = min(n, p - 1)
        else:
            n_components = 2
    if method == "nmf" and scale == "standard":
        warnings.warn("NMF needs non-negative data: using scale='minmax'.", stacklevel=2)
        scale = "minmax"
    if precomputed:
        Z, scaler = X.to_numpy(dtype=float), None
    else:
        Z, scaler = _scale_data(X, scale)
    if method == "nmf" and (Z < 0).any():
        raise ValueError("NMF needs non-negative data. Use scale='minmax'.")

    diagnostics: dict = {}
    quality: dict = {}
    loadings = None
    start = time.perf_counter()
    if family == "mds":
        D = dissimilarities(Z, distance)
        scores_arr, model, eigvals = fit_mds(D, method, n_components, seed, **params)
        diagnostics = mds_diagnostics(D, scores_arr, method == "nmds", index=X.index)
        diagnostics["eigenvalues"] = eigvals
    else:
        model = build(n_components, seed, **params)
        scores_arr = model.fit_transform(Z)
        if family in LINEAR_FAMILIES:
            # Loadings: in ICA, the mixing matrix (how each source makes up each variable)
            L = model.mixing_ if method == "ica" else model.components_.T
            loadings = pd.DataFrame(L, index=X.columns, columns=[f"{prefix}{i + 1}" for i in range(L.shape[1])])
            loadings.index.name = "Variable"
    fit_time = time.perf_counter() - start
    comps = [f"{prefix}{i + 1}" for i in range(scores_arr.shape[1])]
    scores = pd.DataFrame(scores_arr, columns=comps, index=X.index)

    correlations = None
    if not precomputed:
        correlations = pd.DataFrame(_correlations(Z, scores_arr), index=X.columns, columns=comps)
        correlations.index.name = "Variable"

    if family == "mds":
        variance, note = _mds_variance(method, diagnostics.get("eigenvalues"), n_components, comps)
        quality.update({"Stress-1": diagnostics["stress1"], "Fit (Kruskal)": kruskal_label(diagnostics["stress1"]),
                        "RSQ": diagnostics["rsq"], "Raw stress": diagnostics["stress_raw"]})
        if variance is not None:
            quality["GOF (%)"] = float(variance["Cumulative variance (%)"].iloc[-1])
    else:
        variance, note = _variance(model, family, Z, scores_arr, comps)

    try:
        t = sampled_trustworthiness(Z, scores_arr[:, :2], n_neighbors=n_neighbors,
                                    metric="precomputed" if precomputed else "euclidean",
                                    max_samples=trust_samples, seed=seed)
        quality["Trustworthiness (2D)"] = t
    except ValueError:
        pass
    for attr, label in [("reconstruction_error_", "Reconstruction error"), ("reconstruction_err_", "Reconstruction error"),
                        ("kl_divergence_", "KL divergence")]:
        if hasattr(model, attr):
            quality[label] = float(getattr(model, attr))
    quality["Fit time (s)"] = round(fit_time, 3)
    columns = list(X.columns) if not precomputed else []
    return Projection(method, name, family, model, scaler, columns, scores, loadings,
                      correlations, variance, note, quality, diagnostics)


def _check_numeric(X: pd.DataFrame) -> None:
    non_numeric = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c]) or pd.api.types.is_bool_dtype(X[c])]
    if non_numeric:
        raise TypeError(
            f"There are non-numeric columns: {non_numeric}. Preprocess the data first, for example with preproces_df."
        )
    if X.isna().any().any():
        raise ValueError("There are missing values. Impute the data first, for example with preproces_df.")


def _scale_data(X, scale):
    """Return (scaled numpy matrix, fitted scaler or None)."""
    scalers = {"standard": StandardScaler, "minmax": MinMaxScaler}
    if scale not in (None, *scalers):
        raise ValueError("scale must be 'standard', 'minmax' or None.")
    A = np.asarray(X, dtype=float)
    if not scale:
        return A, None
    scaler = scalers[scale]().fit(A)
    return scaler.transform(A), scaler


def _mds_variance(method, eigvals, k, comps):
    if method != "cmds":
        return None, "Not available: metric and non-metric MDS are judged by the stress (see quality)."
    pos = np.clip(eigvals, 0, None)
    ratio = pos[:k] / pos.sum()
    table = pd.DataFrame(
        {"Explained variance (%)": 100 * ratio, "Cumulative variance (%)": 100 * np.cumsum(ratio)},
        index=pd.Index(comps, name="Component"),
    ).round(4)
    neg = eigvals[eigvals < -1e-9 * abs(eigvals).max()]
    note = "Goodness of fit: share of the positive eigenvalues of the double-centred matrix (classical MDS)."
    if len(neg):
        note += f" There are {len(neg)} negative eigenvalues: the dissimilarities are not exactly Euclidean."
    return table, note


def _correlations(Z: np.ndarray, S: np.ndarray) -> np.ndarray:
    Zc = Z - Z.mean(axis=0)
    Sc = S - S.mean(axis=0)
    num = Zc.T @ Sc
    den = np.outer(np.sqrt((Zc ** 2).sum(axis=0)), np.sqrt((Sc ** 2).sum(axis=0)))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / den, np.nan)


def _variance(model, family, Z, S, comps):
    if family == "manifold":
        return None, "Not available for manifold methods (no linear components)."
    if family == "variance":
        ratio = np.asarray(model.explained_variance_ratio_)
        note = "Share of the total variance of the data explained by each component."
    elif family == "kernel":
        ev = np.asarray(model.eigenvalues_)
        try:  # total variance in kernel space = trace of the centred kernel
            from sklearn.preprocessing import KernelCenterer

            total = np.trace(KernelCenterer().fit_transform(model._get_kernel(Z)))
            note = "Share of the total variance in the kernel feature space (eigenvalues / trace of the centred kernel)."
        except Exception:  # pragma: no cover - private scikit-learn API
            total = ev.sum()
            note = "Share of the variance in the kernel feature space, relative to the computed components."
        ratio = ev / total
    elif family == "factor":
        L = np.asarray(model.components_)
        total = np.var(Z, axis=0).sum()
        ratio = (L ** 2).sum(axis=1) / total
        note = "Sum of squared loadings of each factor over the total variance of the data."
    else:
        # R² of linearly reconstructing the data with the first k components
        Zc = Z - Z.mean(axis=0)
        Sc = S - S.mean(axis=0)
        total = (Zc ** 2).sum()
        cum = []
        for k in range(1, S.shape[1] + 1):
            coef, *_ = np.linalg.lstsq(Sc[:, :k], Zc, rcond=None)
            cum.append(1 - ((Zc - Sc[:, :k] @ coef) ** 2).sum() / total)
        cum = np.maximum.accumulate(np.clip(cum, 0, 1))
        ratio = np.diff(np.concatenate([[0], cum]))
        note = "Linear R² of the data reconstructed with the first k components (components are not ordered by variance)."
    table = pd.DataFrame(
        {"Explained variance (%)": 100 * ratio, "Cumulative variance (%)": 100 * np.cumsum(ratio)},
        index=pd.Index(comps, name="Component"),
    )
    return table.round(4), note


# --------------------------------------------------------------------------- varianza
def _need_variance(proj: Projection) -> pd.DataFrame:
    if proj.variance is None:
        raise ValueError(
            f"{proj.name} has no explained variance (it is a manifold method). "
            "Use proj.quality (trustworthiness) to assess the projection."
        )
    return proj.variance


def variance_table(proj: Projection) -> pd.DataFrame:
    """Table of explained and cumulative variance (%) of each component.

    Replaces the table of ``plot_var_explained`` and ``graf_PCA``. For Kernel
    PCA, factor analysis, Sparse PCA, ICA and NMF the variance is computed as
    stated in ``proj.variance_note``.
    """
    return _need_variance(proj).copy()


def choose_n_components(proj: Projection, variance: float = 80) -> int:
    """Minimum number of components that explain at least ``variance`` % of the variance.

    Replaces ``optim_ncomp``.

    Parameters
    ----------
    proj
        Result of ``dimred`` (best with all components, ``n_components=None``).
    variance
        Required percentage of cumulative variance (between 0 and 100).
    """
    if not 0 < variance <= 100:
        raise ValueError("variance is a percentage between 0 and 100.")
    cum = _need_variance(proj)["Cumulative variance (%)"].to_numpy()
    reached = np.nonzero(cum >= variance - 1e-9)[0]
    if len(reached) == 0:
        warnings.warn(
            f"The {len(cum)} computed components only explain {cum[-1]:.1f} %. "
            "Fit dimred with more components.", stacklevel=2)
        return len(cum)
    return int(reached[0] + 1)


def plot_variance(proj: Projection, thresholds=(70, 80, 90), figsize=(12, 4.5), show: bool = True):
    """Explained variance plots: bars with the cumulative variance and scree plot.

    Replaces ``plot_var_explained`` and ``graf_PCA``. On the left, the variance
    explained by each component (bars) and the cumulative variance (line) with
    the given thresholds; on the right, the scree plot to look for the elbow.

    Parameters
    ----------
    proj
        Result of ``dimred``.
    thresholds
        Cumulative variance thresholds (%) marked with horizontal lines.
    figsize
        Figure size.
    show
        If True, shows the figure.
    """
    import matplotlib.pyplot as plt

    table = _need_variance(proj)
    k = np.arange(1, len(table) + 1)
    exp, cum = table.iloc[:, 0].to_numpy(), table.iloc[:, 1].to_numpy()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
    ax1.bar(k, exp, color="#4C72B0", label="Explained")
    ax1.plot(k, cum, "o-", color="black", label="Cumulative")
    colors = ["#C44E52", "#DD8452", "#CCB974", "#55A868"]
    for t, c in zip(thresholds, colors * 3):
        ax1.axhline(t, ls="--", lw=1, color=c, label=f"{t}% (k = {choose_n_components(proj, t) if cum[-1] >= t else '>' + str(len(k))})")
    ax1.set_ylim(0, 105)
    ax1.set_xlabel("Component")
    ax1.set_ylabel("Variance (%)")
    ax1.set_title(f"{proj.name}: explained and cumulative variance")
    ax1.legend(fontsize=8, loc="center right")
    ax2.plot(k, exp, "o-", color="#4C72B0")
    ax2.set_xlabel("Component")
    ax2.set_ylabel("Explained variance (%)")
    ax2.set_title(f"{proj.name}: scree plot")
    step = max(1, len(k) // 20)
    for ax in (ax1, ax2):
        ax.set_xticks(k[::step])
        ax.grid(True, ls="--", alpha=0.5)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return _finish(fig, show)


# --------------------------------------------------------------------------- loadings and variables
def _matrix(proj: Projection, kind: str | None) -> tuple[pd.DataFrame, str]:
    """Loadings, contributions (%) or correlations, only for methods with loadings."""
    if not proj.has_loadings:
        raise ValueError(
            f"{proj.name} has no loadings: it is a nonlinear method and its dimensions are not combinations of "
            "the variables, so there are no contributions or variable arrows to interpret. "
            "To see how each variable is spread over the projection use plot_variable_map(proj, X)."
        )
    kind = kind or "loadings"
    if kind == "loadings":
        return proj.loadings, "loadings"
    if kind == "contribution":
        L2 = proj.loadings ** 2
        return 100 * L2 / L2.sum(axis=0), "contribution"
    if kind == "correlation":
        return proj.correlations, "correlation"
    raise ValueError("kind must be 'loadings', 'contribution' or 'correlation'.")


def _comp(proj: Projection, c) -> str:
    if isinstance(c, (int, np.integer)):
        if not 1 <= c <= len(proj.components):
            raise ValueError(f"The component must be between 1 and {len(proj.components)}.")
        return proj.components[c - 1]
    if c not in proj.components:
        raise ValueError(f"Invalid component {c!r}. Options: {proj.components}.")
    return c


def _axis_label(proj: Projection, comp: str) -> str:
    if proj.variance is not None:
        return f"{comp} ({proj.variance.loc[comp, 'Explained variance (%)']:.1f}%)"
    return comp


def plot_loadings(proj: Projection, component=1, kind: str | None = None, top: int | None = None,
                  figsize=None, show: bool = True):
    """Contribution of each variable to a component (sorted horizontal bars).

    Replaces ``plot_contrib``. Green = positive contribution; red = negative.

    Parameters
    ----------
    proj
        Result of ``dimred``.
    component
        Component: number (1, 2...) or name (``"PC1"``).
    kind
        ``"loadings"`` (default): signed loadings; ``"contribution"``:
        contribution of each variable to the component in % (loading² / sum of
        squared loadings of the component); ``"correlation"``: variable-component
        correlation. Linear methods only (PCA, SVD, Sparse PCA, factor analysis,
        ICA, NMF).
    top
        Show only the ``top`` variables with the largest absolute contribution.
    figsize
        Figure size.
    show
        If True, shows the figure.
    """
    import matplotlib.pyplot as plt

    mat, kind = _matrix(proj, kind)
    comp = _comp(proj, component)
    values = mat[comp].dropna()
    if top:
        values = values.reindex(values.abs().sort_values(ascending=False).index[:top])
    values = values.sort_values()
    fig, ax = plt.subplots(figsize=figsize or (7, max(3, 0.32 * len(values) + 1.2)))
    colors = ["#55A868" if v > 0 else "#C44E52" for v in values]
    ax.barh(values.index.astype(str), values, color=colors)
    for i, v in enumerate(values):
        ax.text(v, i, f" {v:.2f} " if v >= 0 else f" {v:.2f} ", va="center",
                ha="left" if v >= 0 else "right", fontsize=8)
    ax.axvline(0, color="black", lw=0.8)
    lim = max(abs(values).max() * 1.25, 1e-9)
    ax.set_xlim(0 if kind == "contribution" else -lim, lim)
    if kind == "contribution":
        ax.axvline(100 / len(mat), color="grey", ls="--", lw=1, label=f"Uniform ({100 / len(mat):.1f}%)")
        ax.legend(frameon=False, fontsize=8)
    ax.set_xlabel({"loadings": "Loading", "contribution": "Contribution (%)",
                   "correlation": "Correlation with the component"}[kind])
    ax.set_ylabel("Variable")
    ax.set_title(f"{proj.name}: contribution of each variable to {_axis_label(proj, comp)}")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return _finish(fig, show)


def plot_variables(proj: Projection, components=(1, 2), kind: str | None = None, figsize=(7, 7),
                   show: bool = True):
    """Variables as arrows on the plane of two components.

    Replaces ``biplot_loadings``. With ``kind="correlation"`` it is the
    correlation circle: each arrow is the correlation of the variable with each
    component, and its length shows how well it is represented on the plane.

    Parameters
    ----------
    proj
        Result of ``dimred``.
    components
        The two components of the plane (numbers or names).
    kind
        ``"loadings"`` (default) or ``"correlation"``. Linear methods only.
    figsize
        Figure size.
    show
        If True, shows the figure.
    """
    import matplotlib.pyplot as plt

    if kind == "contribution":
        raise ValueError("plot_variables uses kind='loadings' or 'correlation'.")
    mat, kind = _matrix(proj, kind)
    c1, c2 = _comp(proj, components[0]), _comp(proj, components[1])
    fig, ax = plt.subplots(figsize=figsize)
    if kind == "correlation":
        ax.add_patch(plt.Circle((0, 0), 1, fill=False, color="grey", ls="--"))
        lim = 1.1
    else:
        lim = max(1e-9, np.nanmax(np.abs(mat[[c1, c2]].to_numpy()))) * 1.25
    for var, (x, y) in mat[[c1, c2]].iterrows():
        ax.arrow(0, 0, x, y, color="#4C72B0", width=0.002 * lim, head_width=0.025 * lim, length_includes_head=True)
        ax.text(x * 1.07, y * 1.07, str(var), fontsize=9, ha="left" if x >= 0 else "right", va="center")
    ax.axhline(0, color="#C44E52", ls=":", lw=1)
    ax.axvline(0, color="#C44E52", ls=":", lw=1)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.set_xlabel(_axis_label(proj, c1))
    ax.set_ylabel(_axis_label(proj, c2))
    what = "Correlation circle" if kind == "correlation" else "Loadings"
    ax.set_title(f"{proj.name}: {what} ({c1} vs {c2})")
    fig.tight_layout()
    return _finish(fig, show)


# --------------------------------------------------------------------------- individuos
def _scatter_by(ax, x, y, labels, s=14):
    """Scatter coloured by a factor (legend) or a numeric variable (colour bar)."""
    import matplotlib.pyplot as plt

    alpha = 0.7 if len(x) < 2000 else 0.35
    if labels is None:
        ax.scatter(x, y, s=s, alpha=alpha, color="#4C72B0", edgecolor="none")
        return
    labels = pd.Series(np.asarray(labels), index=x.index if hasattr(x, "index") else None)
    if is_factor(labels) or labels.nunique() <= 10:
        levels = list(labels.astype("category").cat.categories) if not isinstance(labels.dtype, pd.CategoricalDtype) \
            else list(labels.cat.categories)
        cmap = plt.get_cmap("tab10" if len(levels) <= 10 else "tab20")
        for i, lev in enumerate(levels):
            m = (labels == lev).to_numpy()
            ax.scatter(np.asarray(x)[m], np.asarray(y)[m], s=s, alpha=alpha, color=cmap(i % cmap.N),
                       edgecolor="none", label=f"{lev} (n={m.sum()})")
        ax.legend(title=labels.name, fontsize=8, markerscale=1.5, frameon=False)
    else:
        sc = ax.scatter(x, y, s=s, alpha=alpha, c=labels, cmap="coolwarm", edgecolor="none")
        ax.figure.colorbar(sc, ax=ax, label=labels.name)


def plot_scores(proj: Projection, y=None, components=(1, 2), labels: bool | None = None, figsize=(8, 6),
                show: bool = True):
    """Observations on the plane of two components, coloured by the target.

    Replaces ``biplot_coordenadas``. If ``y`` is a factor, one colour per
    category is used; if it is numeric, a colour scale.

    Parameters
    ----------
    proj
        Result of ``dimred``.
    y
        Variable used for colouring (for example, the target ``y_train``), or None.
    components
        The two components of the plane.
    labels
        If True, writes each point's name (the data index) next to it, useful in
        MDS with few observations (cities, countries...). By default, only if
        there are 60 observations or fewer.
    figsize
        Figure size.
    show
        If True, shows the figure.
    """
    import matplotlib.pyplot as plt

    c1, c2 = _comp(proj, components[0]), _comp(proj, components[1])
    y = _align(y, proj)
    fig, ax = plt.subplots(figsize=figsize)
    _scatter_by(ax, proj.scores[c1], proj.scores[c2], y)
    if labels or (labels is None and len(proj.scores) <= 60):
        for name, (a, b) in proj.scores[[c1, c2]].iterrows():
            ax.annotate(str(name), (a, b), xytext=(3, 3), textcoords="offset points", fontsize=8)
    ax.axhline(0, color="#C44E52", ls=":", lw=1)
    ax.axvline(0, color="#C44E52", ls=":", lw=1)
    ax.set_xlabel(_axis_label(proj, c1))
    ax.set_ylabel(_axis_label(proj, c2))
    by = f" by {y.name}" if y is not None and y.name is not None else ""
    ax.set_title(f"{proj.name}: individuals on {c1} and {c2}{by}{_quality_text(proj)}")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return _finish(fig, show)


def biplot(proj: Projection, y=None, components=(1, 2), kind: str | None = None, figsize=(8, 7),
           show: bool = True):
    """Biplot: observations and variables on the same plane.

    Replaces ``biplot_conjoint``. The coordinates of the observations are
    rescaled by dividing by their range so that they fit alongside the arrows of
    the variables (loadings or correlations). Linear methods only: non-linear
    ones (Kernel PCA, manifold, MDS) have no variable arrows; use
    ``plot_scores`` and ``plot_variable_map``.

    Parameters
    ----------
    proj
        Result of ``dimred``.
    y
        Variable used to colour the observations, or None.
    components
        The two components of the plane.
    kind
        ``"loadings"`` (default) or ``"correlation"`` for the arrows.
    figsize
        Figure size.
    show
        If True, shows the figure.
    """
    import matplotlib.pyplot as plt

    if kind == "contribution":
        raise ValueError("biplot uses kind='loadings' or 'correlation'.")
    mat, kind = _matrix(proj, kind)
    c1, c2 = _comp(proj, components[0]), _comp(proj, components[1])
    y = _align(y, proj)
    xs, ys = proj.scores[c1], proj.scores[c2]
    xs = xs / max(xs.max() - xs.min(), 1e-12)
    ys = ys / max(ys.max() - ys.min(), 1e-12)
    arrows = mat[[c1, c2]]
    # The arrows are scaled to the point cloud
    k = 0.9 * max(xs.abs().max(), ys.abs().max()) / max(1e-12, np.nanmax(np.abs(arrows.to_numpy())))
    fig, ax = plt.subplots(figsize=figsize)
    _scatter_by(ax, xs, ys, y, s=10)
    for var, (a, b) in arrows.iterrows():
        ax.arrow(0, 0, k * a, k * b, color="black", width=0.0015, head_width=0.015, length_includes_head=True)
        ax.text(k * a * 1.08, k * b * 1.08, str(var), fontsize=9, ha="left" if a >= 0 else "right", va="center")
    ax.axhline(0, color="#C44E52", ls=":", lw=1)
    ax.axvline(0, color="#C44E52", ls=":", lw=1)
    ax.set_xlabel(_axis_label(proj, c1))
    ax.set_ylabel(_axis_label(proj, c2))
    arrows_txt = "loadings" if kind == "loadings" else "correlations"
    ax.set_title(f"{proj.name} biplot: individuals and variables ({arrows_txt})")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return _finish(fig, show)


def plot_projections(
    X: pd.DataFrame,
    methods=("pca", "kpca", "isomap", "lle", "tsne"),
    y=None,
    scale: str | None = "standard",
    seed: int | None = 42,
    ncols: int = 3,
    params: dict | None = None,
    show: bool = True,
):
    """2D projections of several methods side by side, with their trustworthiness.

    Fits each method with 2 components and draws the observations coloured by
    ``y``. Useful to compare linear and manifold methods at a glance.

    Parameters
    ----------
    X
        Numeric data without the target.
    methods
        Method identifiers (see ``METHODS``) or a dict ``{title: method}`` to
        compare one method with different settings, where each value is an
        identifier or a pair ``(identifier, parameters)``, for example
        ``{"Isomap (k = 5)": ("isomap", {"model_params": {"n_neighbors": 5}}),
        "t-SNE (perplexity = 50)": ("tsne", {"perplexity": 50})}``. The titles
        are the keys of the returned dict. The parameters may also change
        ``seed`` or ``scale`` for that plot only.
    y
        Variable used for colouring, or None.
    scale
        Prior scaling, as in ``dimred``.
    seed
        Seed.
    ncols
        Plots per row.
    params
        Parameters per method, for example ``{"tsne": {"perplexity": 50}}`` or
        ``{"isomap": {"model_params": {"n_neighbors": 10}}}``.
    show
        If True, shows the figure.

    Returns
    -------
    tuple
        ``(figure, dict with the Projection of each method)``.
    """
    import matplotlib.pyplot as plt

    params = params or {}
    if isinstance(methods, dict):
        specs = [(title, *(v if isinstance(v, tuple) else (v, {}))) for title, v in methods.items()]
    else:
        specs = [(m, m, {}) for m in methods]
    results = {}
    n = len(specs)
    ncols = min(ncols, n)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4.4 * nrows), squeeze=False)
    for ax, (title, m, extra) in zip(axes.flat, specs):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            proj = dimred(X, m, **{"n_components": 2, "scale": scale, "seed": seed, **params.get(m, {}), **extra})
        results[title] = proj
        _scatter_by(ax, proj.scores.iloc[:, 0], proj.scores.iloc[:, 1], _align(y, proj), s=8)
        if ax is not axes.flat[0] and ax.get_legend() is not None:
            ax.get_legend().remove()
        name = proj.name if title == m else title
        ax.set_title(f"{name}{_quality_text(proj)}", fontsize=10)
        ax.set_xlabel(_axis_label(proj, proj.components[0]))
        ax.set_ylabel(_axis_label(proj, proj.components[1]))
        ax.spines[["top", "right"]].set_visible(False)
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    by = f" coloured by {y.name}" if isinstance(y, pd.Series) and y.name is not None else ""
    fig.suptitle(f"2D projections{by}", fontsize=12)
    fig.tight_layout()
    return _finish(fig, show), results


def plot_variable_map(proj: Projection, X: pd.DataFrame, variables: list[str] | None = None, components=(1, 2),
                      ncols: int = 4, show: bool = True):
    """Projection coloured by each original variable (one plot per variable).

    It is the way to interpret the dimensions of any method, including non-linear
    ones (Kernel PCA, manifold, MDS), which have no loadings: it shows in which
    regions of the projection each variable takes high or low values.

    Parameters
    ----------
    proj
        Result of ``dimred``.
    X
        Original data (same rows as those used in ``dimred``), for example
        unscaled to read the values in their units.
    variables
        Variables to draw; by default, all numeric ones.
    components
        The two components of the plane.
    ncols
        Plots per row.
    show
        If True, shows the figure.
    """
    import matplotlib.pyplot as plt

    X = X.reindex(proj.scores.index)
    if variables is None:
        variables = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
    c1, c2 = _comp(proj, components[0]), _comp(proj, components[1])
    n = len(variables)
    ncols = min(ncols, n)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.8 * ncols, 3.4 * nrows), squeeze=False)
    for ax, var in zip(axes.flat, variables):
        sc = ax.scatter(proj.scores[c1], proj.scores[c2], c=X[var], cmap="viridis", s=8, alpha=0.8)
        fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.02)
        ax.set_title(str(var), fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    fig.suptitle(f"{proj.name}: {c1} vs {c2} coloured by each variable", fontsize=12)
    fig.tight_layout()
    return _finish(fig, show)


# --------------------------------------------------------------------------- utilidades
def _align(y, proj: Projection):
    if y is None:
        return None
    if isinstance(y, pd.Series):
        if not y.index.equals(proj.scores.index):
            y = y.reindex(proj.scores.index)
        return y
    y = pd.Series(np.asarray(y), index=proj.scores.index, name="y")
    return y


def _quality_text(proj: Projection) -> str:
    parts = []
    if "Stress-1" in proj.quality:
        parts.append(f"Stress-1 = {proj.quality['Stress-1']:.3f}")
    t = proj.quality.get("Trustworthiness (2D)")
    if t is not None:
        parts.append(f"trustworthiness = {t:.3f}")
    return f"\n({', '.join(parts)})" if parts else ""


def _finish(fig, show: bool):
    import matplotlib.pyplot as plt

    if show:
        plt.show()
    plt.close(fig)
    return fig
