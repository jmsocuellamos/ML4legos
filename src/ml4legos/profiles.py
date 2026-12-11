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

__all__ = ["RadarResult", "WhatIfResult", "prediction_radar", "what_if_profiles"]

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


# =========================================================================== prediction_radar
@dataclass
class RadarResult:
    """Resultado de ``prediction_radar``.

    Attributes
    ----------
    table : pandas.DataFrame
        Perfil de cada grupo (columnas) en cada eje (filas): **mediana** de los
        percentiles en las predictoras numéricas y porcentaje de observaciones
        con cada nivel en los factores. Después, una columna por sujeto.
    groups : pandas.DataFrame
        Grupos (tramos de probabilidad, clases predichas o cuartiles de la
        predicción) con su número de observaciones.
    subjects : pandas.DataFrame
        Sujetos dibujados: sus predictoras, su predicción y el grupo en el que cae.
    """

    table: pd.DataFrame
    groups: pd.DataFrame
    subjects: pd.DataFrame
    _title: str = ""

    def plot(self, ncol: int = 4):
        """Rejilla de gráficos de radar: un radar por grupo y una fila por sujeto.

        La línea azul es el perfil mediano del grupo (mediana de los percentiles
        en las numéricas, porcentaje en los factores). En cada fila, la línea
        naranja es un sujeto, dibujado en el radar del grupo en el que cae su
        predicción. Sin sujetos, una sola fila con los perfiles de los grupos.

        Parameters
        ----------
        ncol : int
            Radares por fila cuando no hay sujetos.

        Returns
        -------
        matplotlib.figure.Figure
        """
        import matplotlib.pyplot as plt
        from matplotlib.lines import Line2D

        groups = list(self.groups.index)
        axes_names = list(self.table.index)
        subj_cols = list(self.subjects.index)
        if subj_cols:
            nrow, nc = len(subj_cols), len(groups)
        else:
            nrow, nc = _grid_shape(len(groups), ncol)
        fig, axs = plt.subplots(nrow, nc, figsize=(3.9 * nc, 3.9 * nrow + 0.6), subplot_kw={"polar": True},
                                squeeze=False)
        ang = np.linspace(0, 2 * np.pi, len(axes_names), endpoint=False)
        close = lambda v: np.r_[v, v[:1]]  # noqa: E731
        angc = close(ang)
        for r in range(nrow):
            for c in range(nc):
                ax = axs[r, c]
                k = c if subj_cols else r * nc + c
                if k >= len(groups):
                    ax.set_visible(False)
                    continue
                g = groups[k]
                ax.plot(angc, close(self.table[g].to_numpy(dtype=float)), "-o", color="#08519c", lw=2,
                        markersize=3)
                title = f"{g}\n(n = {int(self.groups.loc[g, 'n'])})" if r == 0 else ""
                if subj_cols:
                    sid = subj_cols[r]
                    if self.subjects.loc[sid, "Group"] == g:
                        ax.plot(angc, close(self.table[sid].to_numpy(dtype=float)), "-", color=_SUBJECT_COLOR,
                                lw=2.2)
                        ax.set_facecolor("#fff5eb")
                    if c == 0:
                        ax.text(-0.42, 0.5, f"{sid}\n{self.subjects.loc[sid, 'Prediction']}",
                                transform=ax.transAxes, ha="center", va="center", rotation=90, fontsize=9,
                                color=_SUBJECT_COLOR)
                ax.set_ylim(0, 100)
                ax.set_yticks([25, 50, 75], ["25", "50", "75"], fontsize=6.5, color="#636363")
                ax.set_xticks(ang, [self._short(a) for a in axes_names], fontsize=7)
                if title:
                    ax.set_title(title, fontsize=9.5, pad=14)
        handles = [Line2D([], [], color="#08519c", lw=2, marker="o", markersize=3)]
        labels = ["Group median profile"]
        if subj_cols:
            handles.append(Line2D([], [], color=_SUBJECT_COLOR, lw=2.2))
            labels.append("Subject (in the group of its prediction)")
        fig.legend(handles, labels, loc="lower center", ncol=2, fontsize=9, frameon=False)
        fig.suptitle(self._title, fontsize=11)
        fig.tight_layout(rect=(0.02 if subj_cols else 0, 0.35 / (3.9 * nrow + 0.6), 1, 1 - 0.4 / (3.9 * nrow + 0.6)))
        return fig

    @staticmethod
    def _short(name: str, n: int = 28) -> str:
        return name if len(name) <= n else name[: n - 1] + "…"

    def __repr__(self) -> str:
        return repr(self.table)

    def _repr_html_(self) -> str:
        return self.table._repr_html_()


def _subjects_frame(subjects, X: pd.DataFrame, n_subjects: int | None, seed) -> pd.DataFrame | None:
    if subjects is None:
        return None
    if isinstance(subjects, (dict, pd.Series)):
        return _subject_frame(subjects, X).set_axis(["Subject"], axis=0)
    if not isinstance(subjects, pd.DataFrame):
        raise ValueError("subjects debe ser un DataFrame (por ejemplo, la muestra de test), una fila o un diccionario.")
    missing = [c for c in X.columns if c not in subjects.columns]
    if missing:
        raise ValueError(f"Faltan predictoras en subjects: {missing}.")
    S = subjects[list(X.columns)]
    if n_subjects is not None and len(S) > n_subjects:
        S = S.sample(n=n_subjects, random_state=seed)
    idx = [f"Subject {i}" for i in S.index]
    return _typed(S.reset_index(drop=True), X).set_axis(idx, axis=0)


def prediction_radar(
    model,
    X: pd.DataFrame,
    subjects=None,
    n_subjects: int | None = 5,
    predictors: list[str] | None = None,
    bins=None,
    seed: int | None = 42,
    ncol: int = 4,
    show: bool = True,
) -> RadarResult:
    """Gráficos de radar con el perfil mediano de las observaciones según su predicción.

    Las observaciones de ``X`` se agrupan por su predicción y, para cada
    grupo, se dibuja un radar con un eje por predictora:

    * **clasificación binaria**: tramos de la probabilidad de la clase
      positiva (por defecto ``[0, 0.25)``, ``[0.25, 0.5)``, ``[0.5, 0.75)`` y
      ``[0.75, 1]``);
    * **multiclase**: la clase predicha;
    * **regresión**: cuartiles de la predicción (o los tramos de ``bins``).

    En las predictoras numéricas, el eje es el **percentil** (0-100) respecto a
    ``X`` y la línea es la **mediana** del grupo (más robusta que la media). En
    los factores, el eje es el **porcentaje** de observaciones del grupo con un
    nivel (en los de dos niveles, el segundo; en los de más, un eje por nivel).

    Con ``subjects`` (por ejemplo, la muestra de test) se dibuja una
    **rejilla**: una fila por sujeto, elegidos al azar (``n_subjects``, 5 por
    defecto), con su perfil en el radar del grupo en el que cae su predicción.
    Así se ve a qué perfil típico se parece cada sujeto.

    Parameters
    ----------
    model : TrainedModel, OptimizationResult or SelectionResult
        Modelo entrenado (también combinaciones).
    X : pandas.DataFrame
        Observaciones de referencia sin preprocesar, con las que se forman los
        grupos y los percentiles (por ejemplo, la muestra de entrenamiento).
    subjects : pandas.DataFrame, pandas.Series or dict, optional
        Sujetos que se dibujan: un DataFrame (se eligen ``n_subjects`` filas al
        azar), o una fila o diccionario con un solo sujeto.
    n_subjects : int or None
        Sujetos que se eligen al azar de ``subjects`` (None = todos).
    predictors : list of str, optional
        Predictoras que forman los ejes. Por defecto, las numéricas y los
        factores de dos niveles; un factor de más niveles se puede incluir aquí
        (un eje por nivel).
    bins : sequence of float, optional
        Límites de los tramos (probabilidad en binaria, valores de la
        predicción en regresión). No se usa en multiclase.
    seed : int, default 42
        Semilla para elegir los sujetos.
    ncol : int
        Radares por fila cuando no hay sujetos.
    show : bool
        Mostrar las tablas y la rejilla de gráficos.

    Returns
    -------
    RadarResult
        Con ``table`` (perfiles de los grupos y de los sujetos), ``groups``,
        ``subjects`` y ``plot()``.
    """
    model = _as_model(model)
    variables = _variables(model)
    if not isinstance(X, pd.DataFrame):
        raise ValueError("X debe ser un DataFrame con las predictoras.")
    missing = [c for c in variables if c not in X.columns]
    if missing:
        raise ValueError(f"Faltan en X predictoras del modelo: {missing}.")
    X = X[variables].reset_index(drop=True)
    S = _subjects_frame(subjects, X, n_subjects, seed)

    if predictors is None:
        predictors = [c for c in variables if not _is_factor(X[c]) or len(_levels(X[c])) == 2]
    unknown = [c for c in predictors if c not in variables]
    if unknown:
        raise ValueError(f"Predictoras desconocidas: {unknown}.")
    if len(predictors) < 3:
        raise ValueError("El radar necesita al menos tres predictoras: indícalas con predictors=.")

    # grupos según la predicción, para X y para los sujetos
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if model.task == "multiclass":
            pred = pd.Series(model.predict(X))
            groups = pred.map(lambda c: f"Predicted {c}")
            names = [f"Predicted {c}" for c in model.classes if (pred == c).any()]
            title = f"{model.name}: median profile of the observations by predicted class"

            def assign(D):
                p = model.predict(D)
                txt = [str(v) for v in p]
                if hasattr(model.pipeline, "predict_proba"):
                    P = model.predict_proba(D)
                    txt = [f"{v} (P = {P[v].iloc[i]:.2f})" for i, v in enumerate(p)]
                return [f"Predicted {v}" for v in p], txt
        else:
            out, oname = _output(model, X)
            if model.task == "binary":
                if oname.startswith("Decision"):
                    raise ValueError("El modelo no calcula probabilidades: los tramos de probabilidad "
                                     "no se pueden formar.")
                edges = np.asarray(bins if bins is not None else (0, 0.25, 0.5, 0.75, 1.0), dtype=float)
                fmt = "{:.2f}"
                title = f"{model.name}: median profile of the observations by {oname}"
            else:
                edges = np.asarray(bins if bins is not None else np.quantile(out, [0, .25, .5, .75, 1]),
                                   dtype=float)
                fmt = "{:,.0f}" if np.nanmax(np.abs(edges)) >= 1000 else "{:.3g}"
                title = f"{model.name}: median profile of the observations by quartile of the prediction"
            edges = np.unique(edges)
            labels = [f"{oname} in [{fmt.format(a)}, {fmt.format(b)}" + ("]" if i == len(edges) - 2 else ")")
                      for i, (a, b) in enumerate(zip(edges[:-1], edges[1:]))]

            def which(o):
                return np.clip(np.searchsorted(edges, o, side="right") - 1, 0, len(labels) - 1)

            groups = pd.Series(np.asarray(labels, dtype=object)[which(out)])
            names = [lab for lab in labels if (groups == lab).any()]

            def assign(D):
                o, _ = _output(model, D)
                return [labels[i] for i in which(o)], [f"{oname} = {fmt.format(v)}" for v in o]

    # ejes del radar
    axes_def = []  # (nombre del eje, columna, nivel o None)
    for c in predictors:
        if _is_factor(X[c]):
            lv = _levels(X[c])
            for level in (lv[1:] if len(lv) == 2 else lv):
                axes_def.append((f"{c} = {level} (%)", c, level))
        else:
            axes_def.append((f"{c} (pct)", c, None))
    ranks = {c: X[c].rank(pct=True) * 100 for _, c, lv in axes_def if lv is None}

    def profile(mask):
        return [ranks[c][mask].median() if level is None
                else 100 * (X.loc[mask, c].astype(object) == level).mean()
                for _, c, level in axes_def]

    table = pd.DataFrame(index=pd.Index([a[0] for a in axes_def], name="Axis"))
    for g in names:
        table[g] = profile((groups == g).to_numpy())
    subj_info = pd.DataFrame(columns=["Prediction", "Group"])
    if S is not None:
        sgroups, stext = assign(S)
        subj_info = pd.DataFrame({"Prediction": stext, "Group": sgroups}, index=S.index)
        for i, sid in enumerate(S.index):
            table[sid] = [100 * (X[c] <= S[c].iloc[i]).mean() if level is None
                          else (100.0 if S[c].astype(object).iloc[i] == level else 0.0)
                          for _, c, level in axes_def]
        subj_info = pd.concat([S.set_axis(S.index), subj_info], axis=1)
    table = table.round(1)
    counts = pd.DataFrame({"n": [int((groups == g).sum()) for g in names]}, index=pd.Index(names, name="Group"))
    counts["%"] = (100 * counts["n"] / len(X)).round(1)
    result = RadarResult(table=table, groups=counts, subjects=subj_info, _title=title)
    if show:
        from .eda import _show_figure, _show_table

        print(f"{title} (n = {len(X)})")
        print("Axes: median percentile within X (numeric predictors) or % of observations with the level (factors)")
        _show_table(counts, "Groups")
        if len(subj_info):
            _show_table(subj_info, f"Subjects ({len(subj_info)}, chosen at random)" if n_subjects else "Subjects")
        _show_table(table, "Profiles (median percentile or %)")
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
