"""Componentes principales, otras proyecciones lineales y manifold learning: ajuste y gráficos.

Adaptación de las funciones de ``cpl_lib.py`` (pensadas para PCA) a todos los
métodos de reducción de la dimensión de scikit-learn:

| Función original | Función nueva |
|---|---|
| ``var_contrib`` | ``dimred`` (``.loadings`` y ``.scores``) |
| ``plot_var_explained``, ``graf_PCA`` | ``variance_table`` y ``plot_variance`` |
| ``optim_ncomp`` | ``choose_n_components`` |
| ``plot_contrib`` | ``plot_loadings`` |
| ``biplot_loadings`` | ``plot_variables`` |
| ``biplot_coordenadas`` | ``plot_scores`` |
| ``biplot_conjoint`` | ``biplot`` |
| (nueva) | ``plot_projections``: varios métodos lado a lado |
| (nueva) | ``plot_variable_map``: proyección coloreada por cada variable |

Qué ofrece cada método:

- **Métodos lineales** (PCA, Incremental PCA, Truncated SVD, Sparse PCA,
  análisis factorial, ICA, NMF): cada componente es una combinación de las
  variables, así que tienen **cargas** y contribuciones (``plot_loadings``,
  ``plot_variables``, ``biplot``). La varianza explicada es exacta en
  PCA/SVD; en el análisis factorial es la suma de cargas² de cada factor; en
  Sparse PCA, ICA y NMF, el R² de reconstruir los datos con las primeras k
  componentes. En ICA las cargas son la matriz de mezcla (``mixing_``).
- **Kernel PCA**: varianza en el espacio del núcleo, pero sin cargas.
- **Manifold** (Isomap, LLE, Spectral, t-SNE, UMAP): sin varianza ni cargas;
  se valoran con la trustworthiness.
- **Escalado multidimensional** (clásico, métrico y no métrico): sin cargas;
  se valoran con el Stress-1 de Kruskal, RSQ y, en el clásico, la bondad de
  ajuste de los autovalores (ver ``ml4legos.mds``).

Todos los métodos se comparan con la **trustworthiness** (Venna y Kaski,
2001) de las dos primeras dimensiones: proporción, entre 0 y 1, de vecinos
locales que se conservan. Para cada individuo se miran sus k vecinos en la
proyección (``n_neighbors``) y se penalizan los que no eran vecinos en los datos
originales, más cuanto más lejos estaban. 1 = ningún falso vecino; > 0.95 muy
buena; ~0.90 buena; < 0.80 la proyección junta puntos lejanos. Solo mide la
estructura local, no las distancias entre grupos.

En los métodos sin cargas las dimensiones no son combinaciones de las
variables, así que no hay contribuciones que interpretar. Para ver cómo se
reparte cada variable en la proyección se usa ``plot_variable_map``.
"""

from __future__ import annotations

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

# --------------------------------------------------------------------------- catálogo
# id -> (nombre, constructor(n_components, seed, **params), familia, prefijo de las columnas)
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
        raise ImportError("UMAP necesita el extra 'manifold': pip install 'ml4legos[manifold]'.") from exc
    return UMAP(n_components=n, random_state=s, **p)


_METHODS["umap"] = ("UMAP", _umap, "manifold", "Dim")

METHODS = {k: v[0] for k, v in _METHODS.items()}
"""Métodos disponibles en ``dimred``: identificador -> nombre."""

_DEFAULT_ALL = ("pca", "ipca", "kpca", "fa", "sparsepca")  # n_components=None -> todas
LINEAR_FAMILIES = ("variance", "factor", "linear")
"""Familias con cargas (contribuciones de las variables): PCA, SVD, Sparse PCA, FA, ICA, NMF."""


# --------------------------------------------------------------------------- resultado
@dataclass
class Projection:
    """Resultado de ``dimred``: el modelo ajustado y todo lo necesario para las tablas y gráficos.

    Attributes
    ----------
    method
        Identificador del método (``"pca"``, ``"tsne"``...).
    name
        Nombre legible del método.
    family
        ``"variance"``, ``"kernel"``, ``"factor"``, ``"linear"`` o ``"manifold"``.
    model
        Estimador de scikit-learn ya ajustado.
    scaler
        Escalador ajustado aplicado antes (o None).
    scores
        Coordenadas de cada individuo en cada componente (filas = índices de ``X``).
    loadings
        Cargas de cada variable en cada componente (``components_``), o None si el
        método no las tiene (Kernel PCA y manifold).
    correlations
        Correlación de Pearson de cada variable original con cada componente.
        En los métodos no lineales es solo descriptiva (no son contribuciones).
        None si se parte de una matriz de disimilaridades.
    variance
        Tabla de varianza explicada (%) y acumulada (%), o None (manifold).
    variance_note
        Cómo se ha calculado la varianza para este método.
    quality
        Medidas de calidad: ``Trustworthiness (2D)`` y, según el método, error de
        reconstrucción, divergencia KL o, en MDS, Stress-1, RSQ y GOF.
    diagnostics
        En MDS: disimilaridades, distancias, disparidades y stress de cada punto
        (ver ``ml4legos.mds.mds_diagnostics``).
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
        """True si el método tiene cargas, es decir, contribuciones de las variables (métodos lineales)."""
        return self.loadings is not None

    @property
    def components(self) -> list[str]:
        return list(self.scores.columns)

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Proyecta datos nuevos (no disponible en t-SNE, MDS ni Spectral Embedding)."""
        if self.model is None or not hasattr(self.model, "transform"):
            raise AttributeError(f"{self.name} no puede proyectar datos nuevos; solo los usados al ajustar.")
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
    **params,
) -> Projection:
    """Ajusta un método de reducción de la dimensión y devuelve sus resultados.

    Sustituye a ``var_contrib``: las cargas están en ``.loadings`` y las
    coordenadas de los individuos en ``.scores``.

    Parameters
    ----------
    X
        Datos numéricos sin la variable objetivo, por ejemplo ``X_train`` de
        ``preproces_df``. Las columnas no numéricas dan error.
    method
        Identificador del método (ver ``METHODS``): ``"pca"``, ``"ipca"``,
        ``"svd"``, ``"kpca"``, ``"sparsepca"``, ``"fa"``, ``"ica"``, ``"nmf"``,
        ``"isomap"``, ``"lle"``, ``"spectral"``, ``"tsne"``, ``"umap"`` o, para
        escalado multidimensional, ``"cmds"`` (clásico), ``"mds"`` (métrico,
        SMACOF) y ``"nmds"`` (no métrico).
    n_components
        Número de componentes. Por defecto: el máximo posible, ``min(n, p)``
        (n individuos y p variables), en PCA, Incremental PCA, Kernel PCA, Sparse
        PCA y análisis factorial; ``min(n, p - 1)`` en Truncated SVD; 2 en el resto.
    scale
        Escalado previo: ``"standard"`` (por defecto, media 0 y DT 1, como en un
        PCA sobre la matriz de correlaciones), ``"minmax"`` o None (los datos ya
        vienen escalados, por ejemplo de ``preproces_df``). NMF necesita datos no
        negativos: con ``"standard"`` se cambia a ``"minmax"`` con un aviso.
    seed
        Semilla para los métodos con azar.
    n_neighbors
        Vecinos (k) para calcular la trustworthiness: proporción, entre 0 y 1, de
        vecinos de la proyección que también lo eran en los datos originales
        (penalizando más los falsos vecinos más lejanos). Ver la página de ayuda.
    trust_samples
        Con más individuos que este número, la trustworthiness se calcula sobre una
        muestra aleatoria de ese tamaño (compara todos los pares de individuos y,
        con decenas de miles, agotaría la memoria). None usa siempre todos.
    distance
        Solo MDS: disimilaridad entre individuos (``"euclidean"``,
        ``"manhattan"``, ``"cosine"``... ver ``ml4legos.mds.dissimilarities``) o
        ``"precomputed"`` si ``X`` ya es una matriz cuadrada de disimilaridades
        (sus índices dan nombre a los individuos).
    **params
        Otros parámetros del estimador de scikit-learn, por ejemplo
        ``kernel="poly"`` en Kernel PCA o ``perplexity=50`` en t-SNE.

    Returns
    -------
    Projection
        Modelo ajustado, coordenadas, cargas, correlaciones, varianza y calidad.
    """
    if method not in _METHODS:
        raise ValueError(f"Método {method!r} no válido. Opciones: {', '.join(_METHODS)}.")
    if not isinstance(X, pd.DataFrame):
        X = pd.DataFrame(X, columns=[f"x{i + 1}" for i in range(np.asarray(X).shape[1])])
    name, build, family, prefix = _METHODS[method]
    if distance != "euclidean" and family != "mds":
        raise ValueError("distance solo se usa con escalado multidimensional (cmds, mds, nmds).")
    precomputed = distance == "precomputed"
    if not precomputed:
        _check_numeric(X)
    elif X.isna().any().any():
        raise ValueError("La matriz de disimilaridades tiene valores perdidos.")

    n, p = X.shape
    if n_components is None:
        if method in _DEFAULT_ALL:
            n_components = min(n, p)
        elif method == "svd":
            n_components = min(n, p - 1)
        else:
            n_components = 2
    if method == "nmf" and scale == "standard":
        warnings.warn("NMF necesita datos no negativos: se usa scale='minmax'.", stacklevel=2)
        scale = "minmax"
    if precomputed:
        Z, scaler = X.to_numpy(dtype=float), None
    else:
        Z, scaler = _scale_data(X, scale)
    if method == "nmf" and (Z < 0).any():
        raise ValueError("NMF necesita datos no negativos. Usa scale='minmax'.")

    diagnostics: dict = {}
    quality: dict = {}
    loadings = None
    if family == "mds":
        D = dissimilarities(Z, distance)
        scores_arr, model, eigvals = fit_mds(D, method, n_components, seed, **params)
        diagnostics = mds_diagnostics(D, scores_arr, method == "nmds", index=X.index)
        diagnostics["eigenvalues"] = eigvals
    else:
        model = build(n_components, seed, **params)
        scores_arr = model.fit_transform(Z)
        if family in LINEAR_FAMILIES:
            # Cargas: en ICA, la matriz de mezcla (cómo cada fuente compone cada variable)
            L = model.mixing_ if method == "ica" else model.components_.T
            loadings = pd.DataFrame(L, index=X.columns, columns=[f"{prefix}{i + 1}" for i in range(L.shape[1])])
            loadings.index.name = "Variable"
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
    columns = list(X.columns) if not precomputed else []
    return Projection(method, name, family, model, scaler, columns, scores, loadings,
                      correlations, variance, note, quality, diagnostics)


def _check_numeric(X: pd.DataFrame) -> None:
    non_numeric = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c]) or pd.api.types.is_bool_dtype(X[c])]
    if non_numeric:
        raise TypeError(
            f"Hay columnas no numéricas: {non_numeric}. Preprocesa antes los datos, por ejemplo con preproces_df."
        )
    if X.isna().any().any():
        raise ValueError("Hay valores perdidos. Imputa antes los datos, por ejemplo con preproces_df.")


def _scale_data(X, scale):
    """Devuelve (matriz numpy escalada, escalador ajustado o None)."""
    scalers = {"standard": StandardScaler, "minmax": MinMaxScaler}
    if scale not in (None, *scalers):
        raise ValueError("scale debe ser 'standard', 'minmax' o None.")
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
        try:  # varianza total en el espacio del núcleo = traza del núcleo centrado
            from sklearn.preprocessing import KernelCenterer

            total = np.trace(KernelCenterer().fit_transform(model._get_kernel(Z)))
            note = "Share of the total variance in the kernel feature space (eigenvalues / trace of the centred kernel)."
        except Exception:  # pragma: no cover - API privada de scikit-learn
            total = ev.sum()
            note = "Share of the variance in the kernel feature space, relative to the computed components."
        ratio = ev / total
    elif family == "factor":
        L = np.asarray(model.components_)
        total = np.var(Z, axis=0).sum()
        ratio = (L ** 2).sum(axis=1) / total
        note = "Sum of squared loadings of each factor over the total variance of the data."
    else:
        # R² de reconstruir linealmente los datos con las primeras k componentes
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
            f"{proj.name} no tiene varianza explicada (es un método manifold). "
            "Usa proj.quality (trustworthiness) para valorar la proyección."
        )
    return proj.variance


def variance_table(proj: Projection) -> pd.DataFrame:
    """Tabla de varianza explicada y acumulada (%) de cada componente.

    Sustituye a la tabla de ``plot_var_explained`` y ``graf_PCA``. Para Kernel
    PCA, análisis factorial, Sparse PCA, ICA y NMF la varianza se calcula como se
    indica en ``proj.variance_note``.
    """
    return _need_variance(proj).copy()


def choose_n_components(proj: Projection, variance: float = 80) -> int:
    """Número mínimo de componentes que explican al menos ``variance`` % de la varianza.

    Sustituye a ``optim_ncomp``.

    Parameters
    ----------
    proj
        Resultado de ``dimred`` (mejor con todas las componentes, ``n_components=None``).
    variance
        Porcentaje de varianza acumulada requerido (entre 0 y 100).
    """
    if not 0 < variance <= 100:
        raise ValueError("variance es un porcentaje entre 0 y 100.")
    cum = _need_variance(proj)["Cumulative variance (%)"].to_numpy()
    reached = np.nonzero(cum >= variance - 1e-9)[0]
    if len(reached) == 0:
        warnings.warn(
            f"Las {len(cum)} componentes calculadas solo explican el {cum[-1]:.1f} %. "
            "Ajusta dimred con más componentes.", stacklevel=2)
        return len(cum)
    return int(reached[0] + 1)


def plot_variance(proj: Projection, thresholds=(70, 80, 90), figsize=(12, 4.5), show: bool = True):
    """Gráficos de varianza explicada: barras con la acumulada y gráfico de sedimentación.

    Sustituye a ``plot_var_explained`` y ``graf_PCA``. A la izquierda, la
    varianza explicada por cada componente (barras) y la acumulada (línea) con
    los umbrales indicados; a la derecha, el gráfico de sedimentación (*scree*)
    para buscar el codo.

    Parameters
    ----------
    proj
        Resultado de ``dimred``.
    thresholds
        Umbrales de varianza acumulada (%) que se marcan con líneas horizontales.
    figsize
        Tamaño de la figura.
    show
        Si es True, muestra la figura.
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


# --------------------------------------------------------------------------- cargas y variables
def _matrix(proj: Projection, kind: str | None) -> tuple[pd.DataFrame, str]:
    """Cargas, contribuciones (%) o correlaciones, solo para métodos con cargas."""
    if not proj.has_loadings:
        raise ValueError(
            f"{proj.name} no tiene cargas: es un método no lineal y sus dimensiones no son combinaciones de "
            "las variables, así que no hay contribuciones ni flechas de variables que interpretar. "
            "Para ver cómo se reparte cada variable en la proyección usa plot_variable_map(proj, X)."
        )
    kind = kind or "loadings"
    if kind == "loadings":
        return proj.loadings, "loadings"
    if kind == "contribution":
        L2 = proj.loadings ** 2
        return 100 * L2 / L2.sum(axis=0), "contribution"
    if kind == "correlation":
        return proj.correlations, "correlation"
    raise ValueError("kind debe ser 'loadings', 'contribution' o 'correlation'.")


def _comp(proj: Projection, c) -> str:
    if isinstance(c, (int, np.integer)):
        if not 1 <= c <= len(proj.components):
            raise ValueError(f"La componente debe estar entre 1 y {len(proj.components)}.")
        return proj.components[c - 1]
    if c not in proj.components:
        raise ValueError(f"Componente {c!r} no válida. Opciones: {proj.components}.")
    return c


def _axis_label(proj: Projection, comp: str) -> str:
    if proj.variance is not None:
        return f"{comp} ({proj.variance.loc[comp, 'Explained variance (%)']:.1f}%)"
    return comp


def plot_loadings(proj: Projection, component=1, kind: str | None = None, top: int | None = None,
                  figsize=None, show: bool = True):
    """Contribución de cada variable a una componente (barras horizontales ordenadas).

    Sustituye a ``plot_contrib``. Verde = contribución positiva; rojo = negativa.

    Parameters
    ----------
    proj
        Resultado de ``dimred``.
    component
        Componente: número (1, 2...) o nombre (``"PC1"``).
    kind
        ``"loadings"`` (por defecto): cargas con signo; ``"contribution"``:
        contribución de cada variable a la componente en % (carga² / suma de
        cargas² de la componente); ``"correlation"``: correlación
        variable-componente. Solo para métodos lineales (PCA, SVD, Sparse PCA,
        análisis factorial, ICA, NMF).
    top
        Mostrar solo las ``top`` variables con mayor contribución en valor absoluto.
    figsize
        Tamaño de la figura.
    show
        Si es True, muestra la figura.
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
    """Variables como flechas en el plano de dos componentes.

    Sustituye a ``biplot_loadings``. Con ``kind="correlation"`` es el círculo de
    correlaciones: cada flecha es la correlación de la variable con cada
    componente, y la longitud indica lo bien representada que está en el plano.

    Parameters
    ----------
    proj
        Resultado de ``dimred``.
    components
        Las dos componentes del plano (números o nombres).
    kind
        ``"loadings"`` (por defecto) o ``"correlation"``. Solo para métodos lineales.
    figsize
        Tamaño de la figura.
    show
        Si es True, muestra la figura.
    """
    import matplotlib.pyplot as plt

    if kind == "contribution":
        raise ValueError("plot_variables usa kind='loadings' o 'correlation'.")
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
    """Dispersión coloreada por un factor (leyenda) o una numérica (barra de color)."""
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
    """Individuos en el plano de dos componentes, coloreados por el objetivo.

    Sustituye a ``biplot_coordenadas``. Si ``y`` es un factor se usa un color por
    categoría; si es numérico, una escala de color.

    Parameters
    ----------
    proj
        Resultado de ``dimred``.
    y
        Variable para colorear (por ejemplo, el objetivo ``y_train``), o None.
    components
        Las dos componentes del plano.
    labels
        Si es True, escribe junto a cada punto su nombre (el índice de los datos),
        útil en MDS con pocos individuos (ciudades, países...). Por defecto, solo
        si hay 60 individuos o menos.
    figsize
        Tamaño de la figura.
    show
        Si es True, muestra la figura.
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
    """Biplot: individuos y variables en el mismo plano.

    Sustituye a ``biplot_conjoint``. Las coordenadas de los individuos se
    reescalan dividiendo por su rango para que quepan junto a las flechas de las
    variables (cargas o correlaciones). Solo para métodos lineales: en los no
    lineales (Kernel PCA, manifold, MDS) no hay flechas de variables; usa
    ``plot_scores`` y ``plot_variable_map``.

    Parameters
    ----------
    proj
        Resultado de ``dimred``.
    y
        Variable para colorear los individuos, o None.
    components
        Las dos componentes del plano.
    kind
        ``"loadings"`` (por defecto) o ``"correlation"`` para las flechas.
    figsize
        Tamaño de la figura.
    show
        Si es True, muestra la figura.
    """
    import matplotlib.pyplot as plt

    if kind == "contribution":
        raise ValueError("biplot usa kind='loadings' o 'correlation'.")
    mat, kind = _matrix(proj, kind)
    c1, c2 = _comp(proj, components[0]), _comp(proj, components[1])
    y = _align(y, proj)
    xs, ys = proj.scores[c1], proj.scores[c2]
    xs = xs / max(xs.max() - xs.min(), 1e-12)
    ys = ys / max(ys.max() - ys.min(), 1e-12)
    arrows = mat[[c1, c2]]
    # Las flechas se ajustan a la nube de puntos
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
    """Proyecciones 2D de varios métodos lado a lado, con su trustworthiness.

    Ajusta cada método con 2 componentes y dibuja los individuos coloreados por
    ``y``. Sirve para comparar métodos lineales y manifold de un vistazo.

    Parameters
    ----------
    X
        Datos numéricos sin el objetivo.
    methods
        Identificadores de los métodos (ver ``METHODS``).
    y
        Variable para colorear, o None.
    scale
        Escalado previo, como en ``dimred``.
    seed
        Semilla.
    ncols
        Gráficos por fila.
    params
        Parámetros por método, por ejemplo ``{"tsne": {"perplexity": 50}}``.
    show
        Si es True, muestra la figura.

    Returns
    -------
    tuple
        ``(figura, dict con la Projection de cada método)``.
    """
    import matplotlib.pyplot as plt

    params = params or {}
    results = {}
    n = len(methods)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, min(ncols, n), figsize=(5 * min(ncols, n), 4.4 * nrows), squeeze=False)
    for ax, m in zip(axes.flat, methods):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            proj = dimred(X, m, n_components=2, scale=scale, seed=seed, **params.get(m, {}))
        results[m] = proj
        _scatter_by(ax, proj.scores.iloc[:, 0], proj.scores.iloc[:, 1], _align(y, proj), s=8)
        if ax is not axes.flat[0] and ax.get_legend() is not None:
            ax.get_legend().remove()
        ax.set_title(f"{proj.name}{_quality_text(proj)}", fontsize=10)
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
    """Proyección coloreada por cada variable original (un gráfico por variable).

    Es la forma de interpretar las dimensiones de cualquier método, también de
    los no lineales (Kernel PCA, manifold, MDS), en los que no hay cargas: se ve
    en qué zonas de la proyección toma cada variable valores altos o bajos.

    Parameters
    ----------
    proj
        Resultado de ``dimred``.
    X
        Datos originales (mismas filas que los usados en ``dimred``), por ejemplo
        sin escalar para leer los valores en sus unidades.
    variables
        Variables a dibujar; por defecto, todas las numéricas.
    components
        Las dos componentes del plano.
    ncols
        Gráficos por fila.
    show
        Si es True, muestra la figura.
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
