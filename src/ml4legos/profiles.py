"""Gráficos para visualizar cómo predice el modelo a partir de los valores de las predictoras.

* ``prediction_radar``: gráficos de radar con el perfil típico de las
  observaciones según su predicción (tramos de probabilidad en clasificación
  binaria, clase predicha en multiclase y cuartiles de la predicción en
  regresión), con el perfil de un sujeto superpuesto.
* ``what_if_profiles``: perfiles de "¿qué pasaría si...?": cómo cambia la
  predicción al variar una predictora con las demás fijadas en valores
  conocidos (percentiles 25, 50 y 75, o los de un sujeto).

Los dos sirven para cualquier modelo (también combinaciones) porque solo usan
sus predicciones, y trabajan con las predictoras originales sin preprocesar.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .importance import _as_model, _variables
from .training import TrainedModel

__all__ = ["PatternResult", "SubjectResult", "WhatIfResult", "predict_pattern", "predict_subject", "what_if_profiles"]

_LINE_COLORS = ["#9ecae1", "#4292c6", "#08306b"]  # P25, P50, P75
_SUBJECT_COLOR = "#e6550d"


# =========================================================================== utilidades
def _is_factor(s: pd.Series) -> bool:
    return isinstance(s.dtype, pd.CategoricalDtype) or not pd.api.types.is_numeric_dtype(s) \
        or pd.api.types.is_bool_dtype(s)


def _levels(s: pd.Series) -> list:
    if isinstance(s.dtype, pd.CategoricalDtype):
        return list(s.cat.categories)
    return sorted(s.dropna().unique().tolist(), key=str)


def _subject_frame(subject, X: pd.DataFrame) -> pd.DataFrame | None:
    if subject is None:
        return None
    if isinstance(subject, dict):
        subject = pd.DataFrame([subject])
    elif isinstance(subject, pd.Series):
        subject = subject.to_frame().T
    if not isinstance(subject, pd.DataFrame) or len(subject) != 1:
        raise ValueError("subject debe ser un diccionario, una fila (Series) o un DataFrame de una fila.")
    missing = [c for c in X.columns if c not in subject.columns]
    if missing:
        raise ValueError(f"Faltan predictoras en subject: {missing}.")
    return _typed(subject[list(X.columns)].reset_index(drop=True), X)


def _typed(D: pd.DataFrame, X: pd.DataFrame) -> pd.DataFrame:
    """Da a ``D`` los mismos tipos que ``X`` (categorías incluidas)."""
    D = D.copy()
    for c in X.columns:
        if isinstance(X[c].dtype, pd.CategoricalDtype):
            D[c] = pd.Categorical(D[c], categories=X[c].cat.categories)
        elif pd.api.types.is_numeric_dtype(X[c]):
            D[c] = pd.to_numeric(D[c], errors="coerce").astype(float)
        else:
            D[c] = D[c].astype(object)
    return D


def _output(model: TrainedModel, D: pd.DataFrame, class_=None) -> tuple[np.ndarray, str]:
    """Salida del modelo que se dibuja y su nombre."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if model.task == "regression":
            return model.predict(D), "Prediction"
        if hasattr(model.pipeline, "predict_proba"):
            P = model.predict_proba(D)
            lab = model.pos_label if model.task == "binary" else class_
            return P[lab].to_numpy(dtype=float), f"P({lab})"
        dec = np.asarray(model.pipeline.decision_function(D), dtype=float)
        if dec.ndim == 1:
            return dec, f"Decision function ({model.pos_label})"
        k = [model.classes[int(c)] for c in model.pipeline.classes_].index(class_)
        return dec[:, k], f"Decision function ({class_})"


def _grid_shape(n, ncol):
    ncol = min(ncol, n)
    return int(np.ceil(n / ncol)), ncol


# =========================================================================== grupos de predicción
def _prediction_groups(model: TrainedModel, X_train: pd.DataFrame, y_train=None, bins=None):
    """Define los grupos de predicción y devuelve (nombres, función que asigna grupo y texto)."""
    if model.task == "multiclass":
        names = [f"Predicted {c}" for c in model.classes]
        proba = hasattr(model.pipeline, "predict_proba")

        def assign(D):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                p = model.predict(D)
                txt = [f"Predicted {v}" for v in p]
                if proba:
                    P = model.predict_proba(D)
                    txt = [f"Predicted {v} (P = {P[v].iloc[i]:.2f})" for i, v in enumerate(p)]
            return [f"Predicted {v}" for v in p], txt

        return names, assign, "predicted class"
    if model.task == "binary":
        out, oname = _output(model, X_train.iloc[:2])
        if oname.startswith("Decision"):
            raise ValueError("El modelo no calcula probabilidades: los tramos de probabilidad no se pueden formar.")
        edges = np.asarray(bins if bins is not None else (0, 0.25, 0.5, 0.75, 1.0), dtype=float)
        fmt, what = "{:.2f}", oname
    else:
        if bins is not None:
            edges = np.asarray(bins, dtype=float)
            what = "Prediction"
        else:
            ref = np.asarray(y_train, dtype=float) if y_train is not None else _output(model, X_train)[0]
            edges = np.quantile(ref, [0, .25, .5, .75, 1])
            what = "Prediction (quartiles of the training target)" if y_train is not None \
                else "Prediction (quartiles of the training predictions)"
        oname = "Prediction"
        fmt = "{:,.0f}" if np.nanmax(np.abs(edges)) >= 1000 else "{:.3g}"
    edges = np.unique(edges)
    names = [f"{oname} in [{fmt.format(a)}, {fmt.format(b)}" + ("]" if i == len(edges) - 2 else ")")
             for i, (a, b) in enumerate(zip(edges[:-1], edges[1:]))]

    def assign(D):
        o, _ = _output(model, D)
        idx = np.clip(np.searchsorted(edges, o, side="right") - 1, 0, len(names) - 1)  # fuera del rango: extremos
        return [names[i] for i in idx], [f"{oname} = {fmt.format(v)}" for v in o]

    return names, assign, what


def _prepare(model, X_test, X_train, predictors):
    model = _as_model(model)
    variables = _variables(model)
    for nm, D in (("X_test", X_test), ("X_train", X_train)):
        if not isinstance(D, pd.DataFrame):
            raise ValueError(f"{nm} debe ser un DataFrame con las predictoras.")
        missing = [c for c in variables if c not in D.columns]
        if missing:
            raise ValueError(f"Faltan en {nm} predictoras del modelo: {missing}.")
    Xtr = X_train[variables].reset_index(drop=True)
    numeric = [c for c in variables if not _is_factor(Xtr[c])]
    factors = [c for c in variables if _is_factor(Xtr[c])]
    if predictors is not None:
        unknown = [c for c in predictors if c not in variables]
        if unknown:
            raise ValueError(f"Predictoras desconocidas: {unknown}.")
        numeric = [c for c in predictors if c in numeric]
        factors = [c for c in predictors if c in factors]
    if len(numeric) < 3:
        raise ValueError("El radar necesita al menos tres predictoras numéricas: indícalas con predictors=.")
    return model, variables, Xtr, numeric, factors


def _pct(Xtr, c, values):
    """Percentil (0-100) de cada valor respecto a la muestra de entrenamiento."""
    ref = np.sort(Xtr[c].dropna().to_numpy(dtype=float))
    v = np.asarray(values, dtype=float)
    out = 100 * np.searchsorted(ref, v, side="right") / len(ref)
    out[~np.isfinite(v)] = np.nan
    return out


def _two_lines(name, limit: int = 12) -> str:
    """Parte un nombre largo en dos líneas por el separador (``_``, ``.``, ``-``, espacio)
    más cercano a la mitad; si no hay separador, lo corta por la mitad."""
    name = str(name)
    if len(name) <= limit:
        return name
    mid = len(name) / 2
    cuts = [i + 1 for i, ch in enumerate(name[:-1]) if ch in "_.- "]
    if cuts:
        i = min(cuts, key=lambda j: abs(j - mid))
        return name[:i] + "\n" + name[i:].lstrip()
    if len(name) <= 16:  # palabra única no muy larga: no se corta
        return name
    i = int(np.ceil(mid))
    return name[:i] + "\n" + name[i:]


def _factor_label(label: str) -> str:
    """Etiqueta de un nivel de factor en dos líneas: ``variable`` / ``= nivel``."""
    label = str(label)
    if " = " in label:
        var, lev = label.split(" = ", 1)
        return f"{var}\n= {lev}"
    return _two_lines(label, 16)


def _radar(ax, names, values, color, fill=True):
    ang = np.linspace(0, 2 * np.pi, len(names), endpoint=False)
    angc = np.r_[ang, ang[:1]]
    vals = np.r_[values, values[:1]]
    ax.plot(angc, vals, "-o", color=color, lw=2, markersize=3)
    if fill:
        ax.fill(angc, vals, color=color, alpha=0.15)
    ax.set_ylim(0, 100)
    ax.set_yticks([25, 50, 75], ["25", "50", "75"], fontsize=6.5, color="#636363")
    # nombres exactos de las columnas, en dos líneas si son largos
    ax.set_xticks(ang, [_two_lines(n) for n in names], fontsize=7.5, linespacing=0.95)
    ax.tick_params(axis="x", pad=6)


# =========================================================================== predict_pattern
@dataclass
class PatternResult:
    """Resultado de ``predict_pattern``.

    Attributes
    ----------
    numeric : pandas.DataFrame
        Percentil (respecto a la muestra de entrenamiento) mediano, o medio, de
        cada predictora numérica (filas) en cada grupo (columnas).
    factors : pandas.DataFrame
        Porcentaje de sujetos de cada grupo con cada nivel de los factores.
    groups : pandas.DataFrame
        Grupos con su número de sujetos de test.
    stat : str
        ``"median"`` o ``"mean"``.
    """

    numeric: pd.DataFrame
    factors: pd.DataFrame
    groups: pd.DataFrame
    stat: str
    _title: str = ""

    def plot(self):
        """Rejilla de 2 columnas: para cada grupo, un radar con las numéricas y barras con los factores.

        Returns
        -------
        matplotlib.figure.Figure
        """
        import matplotlib.pyplot as plt

        groups = list(self.groups.index)
        has_f = len(self.factors) > 0
        nrow = int(np.ceil(len(groups) / 2))
        ncols = 4 if has_f else 2
        width = [1.5, 0.6] * 2 if has_f else [1, 1]
        nbar = len(self.factors)
        # alturas en pulgadas: radar ~4.6; el panel de barras crece con el nº de niveles
        bar_h = 0.27 * nbar + 0.5 if has_f else 0
        row_h = max(4.4, bar_h + 0.8)
        fig = plt.figure(figsize=(12 if has_f else 9.5, row_h * nrow + 0.4), layout="constrained")
        fig.get_layout_engine().set(w_pad=0.05, h_pad=0.08, wspace=0.04, hspace=0.04)
        gs = fig.add_gridspec(nrow, ncols, width_ratios=width)
        for k, g in enumerate(groups):
            r, c = divmod(k, 2)
            col = c * (2 if has_f else 1)
            ax = fig.add_subplot(gs[r, col], polar=True)
            _radar(ax, list(self.numeric.index), self.numeric[g].to_numpy(dtype=float),
                   "#08519c")
            ax.set_title(f"{g}\n(n = {int(self.groups.loc[g, 'n'])} test subjects)", fontsize=10, pad=16)
            if has_f:
                # barras pequeñas: la altura del panel crece con el número de niveles
                frac = min(0.9, bar_h / row_h)
                sub = gs[r, col + 1].subgridspec(3, 1, height_ratios=[(1 - frac) / 2, frac, (1 - frac) / 2])
                axb = fig.add_subplot(sub[1])
                v = self.factors[g].to_numpy(dtype=float)[::-1]
                lab = list(self.factors.index)[::-1]
                axb.barh(range(len(v)), v, height=0.6, color=plt.cm.Blues(0.35 + 0.6 * v / 100), edgecolor="#08519c", lw=0.5)
                axb.set_yticks(range(len(v)), [_factor_label(x) for x in lab], fontsize=7, linespacing=0.95)
                axb.set_xlim(0, 118)
                axb.set_xticks([0, 50, 100])
                for i, x in enumerate(v):
                    axb.text(min(x, 100) + 1.5, i, f"{x:.0f}%", va="center", fontsize=7, color="#08306b")
                axb.set_xlabel("% of subjects", fontsize=7.5)
                axb.tick_params(axis="x", labelsize=7)
                axb.grid(axis="x", alpha=0.3)
                axb.set_title("Factors", fontsize=9)
        fig.suptitle(self._title, fontsize=11.5)
        return fig

    def __repr__(self) -> str:
        return repr(self.numeric)

    def _repr_html_(self) -> str:
        return self.numeric._repr_html_()


def predict_pattern(
    model,
    X_test: pd.DataFrame,
    X_train: pd.DataFrame,
    y_train=None,
    bins=None,
    stat: str = "median",
    predictors: list[str] | None = None,
    show: bool = True,
) -> PatternResult:
    """Patrón de predicción: perfil de los sujetos de test en cada grupo de predicción.

    Los sujetos de ``X_test`` se reparten en grupos según la predicción del
    modelo:

    * **clasificación binaria**: cuatro tramos de la probabilidad de la clase
      positiva (``[0, 0.25)``, ``[0.25, 0.5)``, ``[0.5, 0.75)``, ``[0.75, 1]``);
    * **multiclase**: la clase predicha;
    * **regresión**: los cuartiles de la respuesta con la que se entrenó el
      modelo (``y_train``) o, si no se da, de sus predicciones en ``X_train``.

    Para cada grupo se dibuja un **radar** con las predictoras numéricas: cada
    eje es el percentil respecto a la muestra de entrenamiento (0-100) y la
    línea, la mediana (o la media, ``stat="mean"``) de los sujetos del grupo.
    Los **factores** se muestran al lado, en barras con el porcentaje de
    sujetos del grupo con cada nivel (en un radar, un factor 0-1 no se
    interpreta bien).

    Parameters
    ----------
    model : TrainedModel, OptimizationResult or SelectionResult
        Modelo entrenado (también combinaciones).
    X_test : pandas.DataFrame
        Sujetos que se agrupan (muestra de test), sin preprocesar.
    X_train : pandas.DataFrame
        Muestra de entrenamiento: referencia de los percentiles.
    y_train : array-like, optional
        Solo regresión: respuesta de entrenamiento, para los cuartiles.
    bins : sequence of float, optional
        Otros límites de los grupos (probabilidad o predicción).
    stat : {"median", "mean"}
        Resumen de los percentiles de cada grupo.
    predictors : list of str, optional
        Predictoras que se muestran (por defecto, todas).
    show : bool
        Mostrar las tablas y los gráficos.

    Returns
    -------
    PatternResult
        Con ``numeric``, ``factors``, ``groups`` y ``plot()``.
    """
    if stat not in ("median", "mean"):
        raise ValueError("stat debe ser 'median' o 'mean'.")
    model, variables, Xtr, numeric, factors = _prepare(model, X_test, X_train, predictors)
    Xte = _typed(X_test[variables].reset_index(drop=True), Xtr)
    names, assign, what = _prediction_groups(model, Xtr, y_train, bins)
    groups = pd.Series(assign(Xte)[0])
    names = [g for g in names if (groups == g).any()]
    num = pd.DataFrame(index=pd.Index(numeric, name="Predictor"))
    rows = []
    for c in factors:
        lv = _levels(Xtr[c])
        for level in (lv[1:] if len(lv) == 2 else lv):
            rows.append((f"{c} = {level}", c, level))
    fac = pd.DataFrame(index=pd.Index([r[0] for r in rows], name="Level"))
    for g in names:
        mask = (groups == g).to_numpy()
        pct = {c: _pct(Xtr, c, Xte.loc[mask, c]) for c in numeric}
        num[g] = [np.nanmedian(pct[c]) if stat == "median" else np.nanmean(pct[c]) for c in numeric]
        fac[g] = [100 * (Xte.loc[mask, c].astype(object) == level).mean() for _, c, level in rows]
    num, fac = num.round(1), fac.round(1)
    counts = pd.DataFrame({"n": [int((groups == g).sum()) for g in names]}, index=pd.Index(names, name="Group"))
    counts["%"] = (100 * counts["n"] / len(Xte)).round(1)
    title = (f"{model.name}: {stat} profile of the test subjects in each group ({what}); "
             "axes = percentile in the training sample")
    result = PatternResult(numeric=num, factors=fac, groups=counts, stat=stat, _title=title)
    if show:
        from .eda import _show_figure, _show_table

        print(f"{model.name}: test subjects grouped by {what} (n = {len(Xte)})")
        _show_table(counts, "Groups")
        _show_table(num, f"Numeric predictors: {stat} percentile (within the training sample)")
        if len(fac):
            _show_table(fac, "Factors: % of subjects with each level")
        _show_figure(result.plot(), True)
    return result


# =========================================================================== predict_subject
@dataclass
class SubjectResult:
    """Resultado de ``predict_subject``.

    Attributes
    ----------
    subjects : pandas.DataFrame
        Sujetos representados: sus predictoras, su predicción, el grupo en el
        que caen y, si se da ``y_test``, el valor observado.
    percentiles : pandas.DataFrame
        Percentil de cada predictora numérica (filas) de cada sujeto (columnas)
        respecto a la muestra de entrenamiento.
    """

    subjects: pd.DataFrame
    percentiles: pd.DataFrame
    _factors: list = field(default_factory=list)
    _title: str = ""

    def plot(self, ncol: int = 3):
        """Rejilla de radares (3 columnas): un sujeto en cada uno.

        La línea naranja son los percentiles del sujeto en las predictoras
        numéricas; el título da su predicción y el grupo en el que cae, y
        debajo se escriben sus factores.

        Parameters
        ----------
        ncol : int
            Columnas de la rejilla.

        Returns
        -------
        matplotlib.figure.Figure
        """
        import matplotlib.pyplot as plt

        ids = list(self.percentiles.columns)
        nrow, nc = _grid_shape(len(ids), ncol)
        nlines = int(np.ceil(len(self._factors) / 2)) if self._factors else 0
        text_h = 0.22 * nlines + 0.25 if nlines else 0.05
        fig = plt.figure(figsize=(5.0 * nc, (4.9 + text_h) * nrow + 0.5))
        gs = fig.add_gridspec(2 * nrow, nc, height_ratios=[4.9, text_h] * nrow, hspace=0.5, wspace=0.45)
        for k, sid in enumerate(ids):
            r, c = divmod(k, nc)
            ax = fig.add_subplot(gs[2 * r, c], polar=True)
            info = self.subjects.loc[sid]
            _radar(ax, list(self.percentiles.index),
                   self.percentiles[sid].to_numpy(dtype=float), _SUBJECT_COLOR)
            title = f"{sid}: {info['Prediction']}\nGroup: {info['Group']}"
            if "Observed" in self.subjects:
                title += f"  |  Observed: {info['Observed']}"
            ax.set_title(title, fontsize=8.5, pad=18)
            if self._factors:
                axt = fig.add_subplot(gs[2 * r + 1, c])
                axt.axis("off")
                items = [f"{f} = {info[f]}" for f in self._factors]
                lines = ["    ".join(items[i:i + 2]) for i in range(0, len(items), 2)]
                axt.text(0.5, 1.0, "\n".join(lines), transform=axt.transAxes, ha="center", va="top",
                         fontsize=7.5, color="#08306b",
                         bbox={"boxstyle": "round,pad=0.35", "fc": "#f7fbff", "ec": "#c6dbef"})
        fig.suptitle(self._title, fontsize=11.5, y=1 - 0.15 / ((4.9 + text_h) * nrow + 0.5))
        return fig

    def __repr__(self) -> str:
        return repr(self.subjects)

    def _repr_html_(self) -> str:
        return self.subjects._repr_html_()


def predict_subject(
    model,
    X_test: pd.DataFrame,
    X_train: pd.DataFrame,
    n: int = 9,
    subjects=None,
    y_test=None,
    y_train=None,
    bins=None,
    predictors: list[str] | None = None,
    seed: int | None = 42,
    ncol: int = 3,
    show: bool = True,
) -> SubjectResult:
    """Perfil de sujetos concretos de la muestra de test, con su predicción.

    Se eligen ``n`` sujetos de ``X_test`` al azar (o los de ``subjects``) y se
    dibuja un radar por sujeto en una rejilla de 3 columnas. Cada eje es el
    percentil de una predictora numérica respecto a la muestra de
    entrenamiento; los factores se escriben debajo del radar. El título da la
    predicción y el grupo de ``predict_pattern`` en el que cae el sujeto, para
    comparar su perfil con el patrón de ese grupo.

    Parameters
    ----------
    model : TrainedModel, OptimizationResult or SelectionResult
        Modelo entrenado (también combinaciones).
    X_test : pandas.DataFrame
        Muestra de test, sin preprocesar.
    X_train : pandas.DataFrame
        Muestra de entrenamiento: referencia de los percentiles.
    n : int
        Sujetos que se eligen al azar (9 por defecto).
    subjects : list, optional
        Etiquetas del índice de ``X_test`` de los sujetos que se quieren
        representar (en lugar de elegirlos al azar).
    y_test : array-like, optional
        Respuesta observada de test, que se añade al título.
    y_train, bins
        Como en ``predict_pattern`` (definen los grupos).
    predictors : list of str, optional
        Predictoras que se muestran (por defecto, todas).
    seed : int, default 42
        Semilla para elegir los sujetos.
    ncol : int
        Columnas de la rejilla (3 por defecto).
    show : bool
        Mostrar la tabla y los gráficos.

    Returns
    -------
    SubjectResult
        Con ``subjects``, ``percentiles`` y ``plot()``.
    """
    model, variables, Xtr, numeric, factors = _prepare(model, X_test, X_train, predictors)
    if subjects is not None:
        unknown = [s for s in subjects if s not in X_test.index]
        if unknown:
            raise ValueError(f"Estos sujetos no están en el índice de X_test: {unknown}.")
        S = X_test.loc[list(subjects), variables]
    else:
        S = X_test[variables].sample(n=min(int(n), len(X_test)), random_state=seed)
    ids = [f"Subject {i}" for i in S.index]
    St = _typed(S.reset_index(drop=True), Xtr)
    _, assign, what = _prediction_groups(model, Xtr, y_train, bins)
    g, txt = assign(St)
    info = S.copy()
    info.index = ids
    info["Prediction"] = txt
    info["Group"] = g
    if y_test is not None:
        yt = pd.Series(np.asarray(y_test), index=X_test.index)
        info["Observed"] = yt.loc[S.index].to_numpy()
    pct = pd.DataFrame({sid: [float(_pct(Xtr, c, [St[c].iloc[i]])[0]) for c in numeric]
                        for i, sid in enumerate(ids)}, index=pd.Index(numeric, name="Predictor")).round(1)
    title = f"{model.name}: test subjects (axes = percentile in the training sample)"
    result = SubjectResult(subjects=info, percentiles=pct, _factors=factors, _title=title)
    if show:
        from .eda import _show_figure, _show_table

        how = "chosen" if subjects is not None else "chosen at random"
        print(f"{model.name}: {len(ids)} test subjects ({how}); groups by {what}")
        _show_table(info[["Prediction", "Group"] + (["Observed"] if "Observed" in info else [])], "Subjects")
        _show_table(pct, "Percentile of each numeric predictor (within the training sample)")
        _show_figure(result.plot(ncol), True)
    return result


# =========================================================================== what_if_profiles
@dataclass
class WhatIfResult:
    """Resultado de ``what_if_profiles``.

    Attributes
    ----------
    fixed : pandas.DataFrame
        Valores en los que se fijan las predictoras en cada escenario
        (columnas ``P25``, ``P50``, ``P75`` y, si hay sujeto, ``Subject``):
        percentiles en las numéricas y nivel más frecuente en los factores.
    curves : pandas.DataFrame
        Predicción en cada punto: ``Predictor``, ``Value``, ``Scenario`` y la
        salida del modelo.
    output : str
        Qué se dibuja (probabilidad de una clase, predicción...).
    """

    fixed: pd.DataFrame
    curves: pd.DataFrame
    output: str
    _title: str = ""
    _subject: pd.DataFrame | None = field(default=None, repr=False)
    _threshold: float | None = None
    _factors: tuple = ()

    def plot(self, ncol: int = 3):
        """Un panel por predictora: la salida del modelo al variar esa predictora.

        Cada línea es un escenario: las demás predictoras fijadas en su
        percentil 25, 50 o 75 (tonos de azul) o en los valores del sujeto
        (naranja, con su valor actual marcado). En los factores, un punto por
        nivel.

        Parameters
        ----------
        ncol : int
            Paneles por fila.

        Returns
        -------
        matplotlib.figure.Figure
        """
        import matplotlib.pyplot as plt

        preds = list(dict.fromkeys(self.curves["Predictor"]))
        scen = list(dict.fromkeys(self.curves["Scenario"]))
        nrow, nc = _grid_shape(len(preds), ncol)
        fig, axs = plt.subplots(nrow, nc, figsize=(4.4 * nc, 3.4 * nrow), sharey=True, squeeze=False)
        colors = {s: (_SUBJECT_COLOR if s == "Subject" else _LINE_COLORS[i % 3]) for i, s in enumerate(scen)}
        for k, ax in enumerate(axs.ravel()):
            if k >= len(preds):
                ax.set_visible(False)
                continue
            p = preds[k]
            d = self.curves[self.curves["Predictor"] == p]
            factor = p in self._factors
            for s in scen:
                ds = d[d["Scenario"] == s]
                style = "--" if s == "Subject" else "-"
                label = "Others at subject's values" if s == "Subject" else f"Others at {s}"
                if factor:
                    ax.plot(ds["Value"].astype(str), ds[self.output], style + "o", color=colors[s], lw=1.4,
                            markersize=5, label=label)
                else:
                    ax.plot(ds["Value"].astype(float), ds[self.output], style, color=colors[s], lw=2, label=label)
            if self._subject is not None:
                v = self._subject[p].iloc[0]
                dsub = d[d["Scenario"] == "Subject"]
                if factor:
                    y = dsub.loc[dsub["Value"].astype(str) == str(v), self.output]
                    xs = str(v)
                else:
                    y = np.interp([float(v)], dsub["Value"].astype(float), dsub[self.output])
                    xs = float(v)
                    ax.axvline(xs, color=_SUBJECT_COLOR, lw=0.8, ls=":")
                if len(y):
                    ax.scatter([xs], [float(np.asarray(y)[0])], s=60, color=_SUBJECT_COLOR, zorder=5,
                               edgecolors="k", label="Subject")
            if self._threshold is not None:
                ax.axhline(self._threshold, color="#636363", lw=0.8, ls=":")
            ax.set_xlabel(p)
            if factor:
                ax.tick_params(axis="x", rotation=30)
            ax.grid(alpha=0.3)
        for r in range(nrow):
            axs[r, 0].set_ylabel(self.output)
        handles, labels = axs.ravel()[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=len(labels), fontsize=8.5, frameon=False)
        fig.suptitle(self._title, fontsize=11)
        fig.tight_layout(rect=(0, 0.07 / nrow, 1, 0.97))
        return fig

    def __repr__(self) -> str:
        return repr(self.fixed)

    def _repr_html_(self) -> str:
        return self.fixed._repr_html_()


def what_if_profiles(
    model,
    X: pd.DataFrame,
    subject=None,
    predictors: list[str] | None = None,
    quantiles=(0.25, 0.5, 0.75),
    class_=None,
    fixed: dict | None = None,
    n_points: int = 60,
    ncol: int = 3,
    show: bool = True,
) -> WhatIfResult:
    """Perfiles de "¿qué pasaría si...?": la predicción al variar una predictora.

    Para cada predictora de ``predictors`` se recorre su rango (del percentil
    1 al 99 de ``X``; todos los niveles en los factores) y se calcula la
    predicción del modelo con las **demás predictoras fijadas** en cada
    escenario:

    * ``P25``, ``P50``, ``P75``: todas las numéricas en su percentil 25, 50 o
      75 de ``X`` y los factores en su nivel más frecuente (o en los valores
      de ``fixed``);
    * ``Subject``: los valores del sujeto, si se da.

    La tabla ``fixed`` da exactamente los valores de cada escenario, para que
    se sepa en qué condiciones se ha calculado cada curva. Sirve para
    cualquier modelo (también combinaciones).

    Parameters
    ----------
    model : TrainedModel, OptimizationResult or SelectionResult
        Modelo entrenado.
    X : pandas.DataFrame
        Observaciones de referencia sin preprocesar (para los percentiles y los
        rangos), por ejemplo la muestra de entrenamiento.
    subject : dict, pandas.Series or pandas.DataFrame, optional
        Perfil de un sujeto (todas las predictoras).
    predictors : list of str, optional
        Predictoras que se hacen variar (un panel cada una). Por defecto, las
        numéricas.
    quantiles : sequence of float
        Percentiles de los escenarios (por defecto 0.25, 0.5 y 0.75).
    class_ : optional
        En multiclase, clase cuya probabilidad se dibuja (por defecto, la
        predicha para el sujeto o, sin sujeto, la primera).
    fixed : dict, optional
        Valores fijos para algunas predictoras en todos los escenarios de
        percentiles (por ejemplo ``{"gender": "Female"}``).
    n_points : int
        Puntos de cada curva numérica.
    ncol : int
        Paneles por fila.
    show : bool
        Mostrar la tabla de valores fijados y los gráficos.

    Returns
    -------
    WhatIfResult
        Con ``fixed`` (valores de cada escenario), ``curves`` y ``plot()``.
    """
    model = _as_model(model)
    variables = _variables(model)
    if not isinstance(X, pd.DataFrame):
        raise ValueError("X debe ser un DataFrame con las predictoras.")
    missing = [c for c in variables if c not in X.columns]
    if missing:
        raise ValueError(f"Faltan en X predictoras del modelo: {missing}.")
    X = X[variables].reset_index(drop=True)
    subj = _subject_frame(subject, X)
    if predictors is None:
        predictors = [c for c in variables if not _is_factor(X[c])]
    unknown = [c for c in predictors if c not in variables]
    if unknown:
        raise ValueError(f"Predictoras desconocidas: {unknown}.")
    if not predictors:
        raise ValueError("No hay predictoras que variar: indícalas con predictors=.")
    fixed = dict(fixed or {})
    bad = [c for c in fixed if c not in variables]
    if bad:
        raise ValueError(f"Predictoras desconocidas en fixed: {bad}.")

    if model.task == "multiclass":
        if class_ is None:
            class_ = model.predict(subj)[0] if subj is not None else model.classes[0]
        if class_ not in model.classes:
            raise ValueError(f"Clase desconocida: {class_!r}. Clases: {list(model.classes)}.")

    # escenarios
    scen = {}
    for q in quantiles:
        row = {}
        for c in variables:
            if c in fixed:
                row[c] = fixed[c]
            elif _is_factor(X[c]):
                row[c] = X[c].mode(dropna=True).iloc[0]
            else:
                row[c] = float(X[c].quantile(q))
        scen[f"P{round(100 * q):d}"] = row
    if subj is not None:
        scen["Subject"] = subj.iloc[0].to_dict()
    fixed_tab = pd.DataFrame(scen, index=pd.Index(variables, name="Predictor"), dtype=object)
    for c in variables:
        if not _is_factor(X[c]):
            fixed_tab.loc[c] = [round(float(v), 4) for v in fixed_tab.loc[c]]

    rows = []
    oname = None
    for p in predictors:
        if _is_factor(X[p]):
            grid = _levels(X[p])
        else:
            grid = np.unique(np.linspace(X[p].quantile(0.01), X[p].quantile(0.99), n_points))
        for s, base in scen.items():
            D = pd.DataFrame([base] * len(grid))
            D[p] = grid
            D = _typed(D, X)
            out, oname = _output(model, D, class_)
            rows.append(pd.DataFrame({"Predictor": p, "Value": list(grid), "Scenario": s, "out": out}))
    curves = pd.concat(rows, ignore_index=True).rename(columns={"out": oname})
    threshold = 0.5 if (model.task == "binary" and oname.startswith("P(")) else None
    title = f"{model.name}: what if one predictor changes (others fixed at each scenario)"
    result = WhatIfResult(fixed=fixed_tab, curves=curves, output=oname, _title=title, _subject=subj,
                          _threshold=threshold, _factors=tuple(c for c in predictors if _is_factor(X[c])))
    if show:
        from .eda import _show_figure, _show_table

        print(f"{title}\nOutput: {oname}" + (" | dotted line: threshold 0.5" if threshold else ""))
        if subj is not None:
            so, _ = _output(model, subj, class_)
            print(f"Subject: {oname} = {so[0]:.4g}")
        _show_table(fixed_tab, "Values of the other predictors in each scenario "
                               "(percentiles of X; factors at their most frequent level)")
        _show_figure(result.plot(ncol), True)
    return result
