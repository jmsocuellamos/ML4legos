"""Escalado multidimensional (MDS): clásico, métrico y no métrico, con sus medidas de ajuste.

Los tres métodos se ajustan con ``dimred`` (``method="cmds"``, ``"mds"`` o
``"nmds"``), a partir de los datos o de una matriz de disimilaridades
(``distance="precomputed"``). Este módulo añade el diagnóstico propio del MDS:

- **Stress-1 de Kruskal**: ``sqrt(sum((d̂ - d)²) / sum(d²))``, donde ``d`` son
  las distancias en la configuración y ``d̂`` las disparidades: en el MDS
  métrico y clásico, las disimilaridades multiplicadas por la escala óptima
  (MDS de razón); en el no métrico, su transformación monótona óptima
  (regresión isotónica). Guía de Kruskal (1964): 0.20 pobre, 0.10 aceptable,
  0.05 bueno, 0.025 excelente, 0 perfecto (por encima de 0.20, muy pobre).
- **Stress bruto**: ``sum((d̂ - d)²)``.
- **RSQ**: correlación al cuadrado entre disparidades y distancias.
- **GOF** (solo clásico): proporción de los autovalores positivos que recogen
  las dimensiones retenidas.
- **Stress de cada punto**: porcentaje del stress bruto debido a cada individuo.

Gráficos: ``plot_shepard`` (diagrama de Shepard), ``plot_stress`` (stress
según el número de dimensiones) y ``plot_point_stress`` (stress por individuo).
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
    """Valoración del Stress-1 según la guía de Kruskal (en inglés, para los gráficos)."""
    if stress1 <= 1e-12:
        return "perfect"
    for limit, label in KRUSKAL_GUIDE:
        if stress1 <= limit:
            return label
    return "very poor"


# --------------------------------------------------------------------------- disimilaridades
def dissimilarities(X: pd.DataFrame | np.ndarray, distance: str = "euclidean") -> np.ndarray:
    """Matriz cuadrada de disimilaridades entre individuos.

    Parameters
    ----------
    X
        Datos (individuos x variables) o, con ``distance="precomputed"``, la propia
        matriz cuadrada de disimilaridades.
    distance
        Cualquier métrica de ``sklearn.metrics.pairwise_distances`` o de
        ``scipy.spatial.distance.pdist`` (``"euclidean"``, ``"manhattan"``,
        ``"cosine"``, ``"correlation"``, ``"chebyshev"``...), o ``"precomputed"``.
    """
    A = np.asarray(X, dtype=float)
    if distance == "precomputed":
        if A.ndim != 2 or A.shape[0] != A.shape[1]:
            raise ValueError("Con distance='precomputed', X debe ser una matriz cuadrada de disimilaridades.")
        if not np.allclose(A, A.T, equal_nan=True):
            raise ValueError("La matriz de disimilaridades debe ser simétrica.")
        if (A < 0).any() or not np.allclose(np.diag(A), 0):
            raise ValueError("Las disimilaridades deben ser >= 0 y la diagonal, 0.")
        return A
    return pairwise_distances(A, metric=distance)


# --------------------------------------------------------------------------- ajuste
def classical_mds(D: np.ndarray, n_components: int) -> tuple[np.ndarray, np.ndarray]:
    """MDS clásico (Torgerson-Gower): coordenadas y todos los autovalores (de mayor a menor)."""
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
    """MDS de scikit-learn sobre disimilaridades precalculadas, compatible con 1.7 a 1.9+."""
    sig = inspect.signature(MDS).parameters
    kw = {"n_components": n_components, "random_state": seed, "n_init": 4, "max_iter": 500}
    if "metric_mds" in sig:  # scikit-learn >= 1.8
        kw.update(metric_mds=metric, metric="precomputed", init="random")
    else:
        kw.update(metric=metric, dissimilarity="precomputed")
    kw.update(params)
    return MDS(**kw)


def fit_mds(D: np.ndarray, method: str, n_components: int, seed=None, **params):
    """Ajusta un MDS sobre ``D`` y devuelve ``(coordenadas, modelo, autovalores o None)``."""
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
    """Medidas de ajuste de una configuración MDS.

    Devuelve un diccionario con las disimilaridades, distancias y disparidades
    (formato condensado), ``stress_raw``, ``stress1``, ``rsq`` y
    ``point_stress`` (porcentaje del stress de cada individuo).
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
    seed: int | None = None,
    **params,
) -> pd.DataFrame:
    """Stress-1, RSQ (y GOF en el clásico) según el número de dimensiones.

    Sirve para elegir la dimensión: se busca el codo o el primer valor con un
    Stress-1 aceptable (<= 0.10) o bueno (<= 0.05).

    Parameters
    ----------
    X
        Datos numéricos o matriz de disimilaridades (``distance="precomputed"``).
    method
        ``"cmds"``, ``"mds"`` o ``"nmds"``.
    dimensions
        Números de dimensiones a probar.
    distance
        Métrica de disimilaridad (ver ``dissimilarities``).
    scale
        Escalado previo de los datos: ``"standard"``, ``"minmax"`` o None.
    seed
        Semilla.
    **params
        Parámetros del ``MDS`` de scikit-learn (``n_init``, ``max_iter``...).
    """
    if method not in MDS_METHODS:
        raise ValueError(f"method debe ser uno de {MDS_METHODS}.")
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
        raise ValueError(f"Este gráfico es para escalado multidimensional (cmds, mds, nmds), no para {proj.name}.")
    return proj.diagnostics


def plot_shepard(proj, max_pairs: int = 20000, seed: int = 0, figsize=(7, 6), show: bool = True):
    """Diagrama de Shepard: disimilaridades originales frente a distancias en la configuración.

    Cada punto es un par de individuos. En el MDS métrico y clásico la referencia
    es la recta ``d = b·δ`` (b = escala óptima); en el no métrico, la función monótona ajustada
    (disparidades, en escalera). Cuanto más pegados estén los puntos a la
    referencia, mejor el ajuste. El título muestra Stress-1, su valoración y RSQ.

    Parameters
    ----------
    proj
        Resultado de ``dimred`` con ``method`` ``"cmds"``, ``"mds"`` o ``"nmds"``.
    max_pairs
        Máximo de pares dibujados (muestra aleatoria si hay más).
    seed
        Semilla de la muestra de pares.
    figsize
        Tamaño de la figura.
    show
        Si es True, muestra la figura.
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
    """Stress-1 según el número de dimensiones, con las referencias de Kruskal.

    Parameters
    ----------
    table
        Resultado de ``stress_table``.
    figsize
        Tamaño de la figura.
    show
        Si es True, muestra la figura.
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
    """Contribución de cada individuo al stress (%): los peor representados arriba.

    Parameters
    ----------
    proj
        Resultado de ``dimred`` con MDS.
    top
        Número de individuos que se muestran (None = todos).
    figsize
        Tamaño de la figura.
    show
        Si es True, muestra la figura.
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
