"""Herramientas para el análisis cluster jerárquico (``AgglomerativeClustering``).

* ``plot_dendrogram``: dendrograma de un modelo jerárquico de scikit-learn (o
  de una matriz de enlace de scipy), con truncado automático cuando hay muchas
  observaciones, corte en k grupos o a una altura, ramas coloreadas por grupo y
  una tabla de las alturas de las últimas fusiones para elegir el número de
  grupos.
* ``Hclust_selected_k``: elección del número de grupos con los mismos cuatro
  criterios que ``Kmeans_selected_k`` (codo, silueta, Calinski-Harabasz y
  Davies-Bouldin). Una vez elegido k, la silueta (``silhouette_plot`` con
  ``method="hierarchical"`` o ``labels=``) y la validación
  (``validate_clusters``) son las mismas que en K-medias.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

__all__ = ["DendrogramResult", "plot_dendrogram", "linkage_matrix", "Hclust_selected_k", "hclust_selected_k"]

_DARK, _MID = "#08519c", "#4292c6"
_MARK = "#e6550d"
_GREY = "#969696"
# tonos azules alternando claro/oscuro para que dos grupos vecinos se distingan
_BRANCH_COLORS = ["#08519c", "#6baed6", "#08306b", "#4292c6", "#2171b5", "#9ecae1"]


# =========================================================================== utilidades
def _final_step(model):
    """Devuelve (preprocesado, estimador final) si ``model`` es un Pipeline."""
    from sklearn.pipeline import Pipeline

    if isinstance(model, Pipeline):
        return model[:-1], model[-1]
    return None, model


def _has_full_tree(est) -> bool:
    return (hasattr(est, "children_") and getattr(est, "distances_", None) is not None
            and est.children_.shape[0] == est.n_leaves_ - 1)


def linkage_matrix(model) -> np.ndarray:
    """Matriz de enlace de scipy a partir de un ``AgglomerativeClustering`` ajustado.

    La fila ``i`` de ``children_`` son los dos nodos fusionados en el paso ``i``:
    un índice menor que ``n`` es una observación y uno mayor o igual que ``n``
    es el grupo formado en el paso ``índice - n``. Con ``children_``, las
    alturas ``distances_`` y el número de observaciones de cada fusión se
    construye la matriz ``[hijo1, hijo2, distancia, nº de observaciones]`` que
    esperan ``scipy.cluster.hierarchy.dendrogram`` y ``fcluster``.

    Parameters
    ----------
    model : AgglomerativeClustering or Pipeline
        Modelo ajustado con el árbol completo y sus distancias
        (``compute_distances=True`` o ``distance_threshold``).

    Returns
    -------
    numpy.ndarray
        Matriz de enlace de dimensión ``(n - 1) × 4``.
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
    """Altura entre la fusión que deja k grupos y la siguiente."""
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
    """Resultado de ``plot_dendrogram``.

    Attributes
    ----------
    linkage : numpy.ndarray
        Matriz de enlace de scipy, ``(n - 1) × 4``.
    merges : pandas.DataFrame
        Últimas fusiones, indexadas por el número de grupos k que hay antes de
        cada una: altura de la fusión (``Height``), salto respecto a la fusión
        anterior (``Jump``) y cociente entre ambas alturas (``Ratio``). Un
        salto grande indica que se unen grupos lejanos, así que el k de ese
        salto es un buen candidato.
    k_jump : int
        Número de grupos (entre 2 y 10) con el mayor salto relativo
        (``Ratio``). Se usa el cociente y no la diferencia porque las alturas
        crecen al subir por el árbol y la diferencia favorece siempre a los k
        pequeños.
    n_clusters : int or None
        Número de grupos del corte (si se pidió un corte).
    height : float or None
        Altura del corte.
    labels : numpy.ndarray or None
        Grupo de cada observación con el corte (0, 1, ...), en el orden de
        izquierda a derecha del dendrograma.
    sizes : pandas.Series or None
        Tamaño de cada grupo del corte.
    model : object
        Modelo usado (reajustado si hizo falta para obtener el árbol completo).
    observation_names : list or None
        Nombres de las observaciones (índice del DataFrame).
    linkage_method : str
        Método de enlace (``ward``, ``complete``, ``average``, ``single``).
    dendrogram : dict
        Lo que devuelve ``scipy.cluster.hierarchy.dendrogram`` en el último
        dibujo (``ivl``, ``leaves``, ``color_list``...).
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
        """Número de observaciones."""
        return self.linkage.shape[0] + 1

    def plot(self, truncate="auto", p: int = 30, max_leaves: int = 50, labels=None,
             color: bool = True, orientation: str = "top", ax=None, title: str | None = None,
             **kwargs):
        """Dibuja el dendrograma.

        Parameters
        ----------
        truncate : {"auto", "lastp", "level", None}
            ``"auto"``: árbol completo si hay como mucho ``max_leaves``
            observaciones y, si no, ``"lastp"``. ``"lastp"``: solo los ``p``
            nodos superiores (las ``p - 1`` últimas fusiones); cada hoja es una
            rama colapsada con su número de observaciones entre paréntesis.
            ``"level"``: como mucho ``p`` niveles por debajo de la raíz.
            ``None``: árbol completo.
        p : int, default 30
            Parámetro del truncado. Con un corte en k grupos se usa al menos k.
        max_leaves : int, default 50
            Máximo de observaciones para dibujar el árbol completo con
            ``truncate="auto"``.
        labels : list, optional
            Nombres de las hojas (por defecto, el índice del DataFrame).
        color : bool, default True
            Colorear las ramas de cada grupo del corte (en tonos azules; por
            encima del corte, en gris).
        orientation : {"top", "bottom", "left", "right"}
            Orientación del dendrograma.
        ax : matplotlib.axes.Axes, optional
            Ejes donde dibujar (para combinar varios dendrogramas en una figura).
        title : str, optional
            Título del gráfico.
        **kwargs
            Otros argumentos de ``scipy.cluster.hierarchy.dendrogram``
            (``show_contracted``, ``leaf_rotation``, ``leaf_font_size``,
            ``color_threshold``...); tienen prioridad sobre los anteriores.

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
            opts["color_threshold"] = 0  # todo del mismo color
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


# =========================================================================== función principal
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
    """Dendrograma de un análisis cluster jerárquico.

    ``AgglomerativeClustering`` no dibuja el dendrograma; lo dibuja scipy a
    partir de la **matriz de enlace** ``[hijo1, hijo2, distancia, nº de
    observaciones]``, que se reconstruye con ``children_`` (los nodos que se
    fusionan en cada paso), ``distances_`` (la altura de cada fusión) y el
    número de observaciones que hay debajo de cada fusión (ver
    ``linkage_matrix``).

    La función se adapta a cada situación:

    * **modelo sin distancias o con el árbol incompleto** (ajustado con
      ``n_clusters`` y sin ``compute_distances=True``): si se da ``X``, se
      reajusta una copia con ``compute_distances=True`` y
      ``compute_full_tree=True``; sin ``X``, error explicativo;
    * **modelo sin ajustar**: se ajusta con ``X``;
    * **Pipeline** (por ejemplo, tipificación + ``AgglomerativeClustering``):
      se usa el último paso y, si hay que reajustar, ``X`` pasa antes por el
      preprocesado;
    * **matriz de enlace de scipy** (``scipy.cluster.hierarchy.linkage``): se
      usa directamente;
    * **muchas observaciones**: con ``truncate="auto"`` el árbol se dibuja
      completo hasta ``max_leaves`` hojas y, por encima, solo sus ``p`` nodos
      superiores (``truncate_mode="lastp"``), con el número de observaciones de
      cada rama colapsada y marcas en las fusiones contraídas;
    * **corte**: con ``n_clusters`` (o ``height``) se dibuja la línea de corte,
      las ramas de cada grupo en un tono de azul y se devuelven los grupos. Si
      no se da ninguno, se usa el ``n_clusters`` o el ``distance_threshold``
      del modelo, si los tiene.

    Además muestra las alturas de las últimas fusiones y su **salto**
    (diferencia y cociente con la fusión anterior): un salto grande al pasar de
    k a k - 1 grupos indica que se unen grupos lejanos, así que k es un buen
    candidato. Se propone el k (entre 2 y 10) con el mayor salto relativo.

    Parameters
    ----------
    model : AgglomerativeClustering, Pipeline or numpy.ndarray
        Modelo jerárquico de scikit-learn (ajustado o no), un Pipeline que
        termina en él o una matriz de enlace de scipy.
    X : pandas.DataFrame or array-like, optional
        Datos con los que se ajustó (o se ajustará) el modelo. Necesario si el
        modelo no está ajustado o no tiene el árbol completo con sus
        distancias. Si es un DataFrame, su índice da los nombres de las hojas.
    n_clusters : int, optional
        Número de grupos del corte.
    height : float, optional
        Altura del corte (alternativa a ``n_clusters``).
    truncate : {"auto", "lastp", "level", None}
        Truncado del dibujo (ver ``DendrogramResult.plot``).
    p : int, default 30
        Parámetro del truncado: hojas (``"lastp"``) o niveles (``"level"``).
    max_leaves : int, default 50
        Máximo de observaciones para dibujar el árbol completo con
        ``truncate="auto"``.
    labels : list, optional
        Nombres de las observaciones (por defecto, el índice de ``X``).
    n_merges : int, default 10
        Número de últimas fusiones de la tabla de alturas.
    show : bool, default True
        Mostrar el informe y el gráfico.
    **kwargs
        Otros argumentos de ``scipy.cluster.hierarchy.dendrogram``
        (``orientation``, ``color_threshold``, ``leaf_rotation``, ``ax``...).

    Returns
    -------
    DendrogramResult
        Matriz de enlace, tabla de fusiones, corte y grupos; ``plot()`` vuelve
        a dibujar con otras opciones.

    Examples
    --------
    >>> from sklearn.cluster import AgglomerativeClustering
    >>> modelo = AgglomerativeClustering(n_clusters=3, linkage="ward").fit(X)
    >>> den = plot_dendrogram(modelo, X)               # reajusta con las distancias
    >>> den.plot(truncate="level", p=4)                # otro truncado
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

    # tabla de las últimas fusiones: k = grupos antes de la fusión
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
        # numerar los grupos de izquierda a derecha del dendrograma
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


# =========================================================================== elección de k
def Hclust_selected_k(  # noqa: N802  (mismo estilo que Kmeans_selected_k)
    X,
    k_values=range(2, 9),
    linkage: str = "ward",
    metric: str = "euclidean",
    scale: bool = True,
    show: bool = True,
    **params,
):
    """Elección del número de grupos de un cluster jerárquico con varios criterios.

    Para cada k de ``k_values`` corta el árbol de ``AgglomerativeClustering``
    en k grupos y calcula los mismos criterios que ``Kmeans_selected_k``:

    * **suma de cuadrados dentro de los grupos** (la inercia de K-medias):
      siempre decrece con k; se busca el **codo** (método *kneedle*);
    * **silueta media** (con la distancia ``metric``): mayor = mejor;
    * **Calinski-Harabasz**: mayor = mejor;
    * **Davies-Bouldin**: menor = mejor.

    Muestra la tabla de los criterios, el k óptimo de cada uno, el k propuesto
    (el más votado; en caso de empate, el de mayor silueta) y el gráfico 2×2.
    El dendrograma (``plot_dendrogram``) da además la altura de las fusiones,
    otro criterio propio del jerárquico.

    Una vez elegido k, el resto del análisis es el de K-medias:
    ``silhouette_plot(X, k, method="hierarchical", linkage=...)`` o
    ``silhouette_plot(X, labels=res.labels[k])`` y
    ``validate_clusters(y, res.labels[k], X)``.

    Parameters
    ----------
    X : pandas.DataFrame or array-like
        Predictoras numéricas, sin valores perdidos.
    k_values : iterable of int
        Secuencia de números de grupos que se evalúan (por defecto, de 2 a 8).
    linkage : {"ward", "complete", "average", "single"}
        Criterio de enlace. ``ward`` (por defecto) une los grupos que menos
        aumentan la suma de cuadrados dentro de los grupos.
    metric : str, default "euclidean"
        Distancia entre observaciones (``ward`` solo admite la euclídea); se
        usa también en la silueta.
    scale : bool
        Tipificar las predictoras antes de agrupar (recomendado).
    show : bool
        Mostrar la tabla, el informe y el gráfico.
    **params
        Otros parámetros de ``sklearn.cluster.AgglomerativeClustering``.

    Returns
    -------
    KSelectionResult
        Con ``table``, ``best``, ``k`` (propuesto), ``labels`` ``{k: array}``,
        ``models`` ``{k: AgglomerativeClustering}`` y ``plot()``.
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
