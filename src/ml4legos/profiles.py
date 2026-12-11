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
        Perfil de cada grupo (columnas) en cada eje (filas): percentil mediano
        de las predictoras numéricas y porcentaje de observaciones con cada
        nivel en los factores. Si hay sujeto, una columna ``Subject``.
    groups : pandas.DataFrame
        Grupos (tramos de probabilidad, clases predichas o cuartiles de la
        predicción) con su número de observaciones.
    subject_group : str or None
        Grupo en el que cae la predicción del sujeto.
    subject_prediction : str or None
        Predicción del sujeto.
    """

    table: pd.DataFrame
    groups: pd.DataFrame
    subject_group: str | None
    subject_prediction: str | None
    _spread: dict = field(default_factory=dict, repr=False)
    _title: str = ""

    def plot(self, ncol: int = 4):
        """Un gráfico de radar por grupo, con el perfil del sujeto en su grupo.

        La línea oscura es la mediana del grupo y la banda, el rango
        intercuartílico (solo en las predictoras numéricas); la línea
        discontinua gris es el perfil mediano de todas las observaciones y la
        naranja, el sujeto.

        Parameters
        ----------
        ncol : int
            Gráficos por fila.

        Returns
        -------
        matplotlib.figure.Figure
        """
        import matplotlib.pyplot as plt

        groups = list(self.groups.index)
        axes_names = list(self.table.index)
        nrow, nc = _grid_shape(len(groups), ncol)
        fig, axs = plt.subplots(nrow, nc, figsize=(4.3 * nc, 4.4 * nrow), subplot_kw={"polar": True},
                                squeeze=False)
        ang = np.linspace(0, 2 * np.pi, len(axes_names), endpoint=False)
        close = lambda v: np.r_[v, v[:1]]  # noqa: E731
        angc = close(ang)
        overall = self.table["All"].to_numpy(dtype=float)
        for k, ax in enumerate(axs.ravel()):
            if k >= len(groups):
                ax.set_visible(False)
                continue
            g = groups[k]
            vals = self.table[g].to_numpy(dtype=float)
            lo, hi = self._spread.get(g, (vals, vals))
            ax.fill_between(angc, close(lo), close(hi), color="#9ecae1", alpha=0.35, lw=0)
            ax.plot(angc, close(overall), "--", color="#969696", lw=1.2, label="All observations")
            ax.plot(angc, close(vals), "-o", color="#08519c", lw=2, markersize=3, label="Group median")
            if "Subject" in self.table and g == self.subject_group:
                sv = self.table["Subject"].to_numpy(dtype=float)
                ax.plot(angc, close(sv), "-", color=_SUBJECT_COLOR, lw=2.2)
            ax.set_ylim(0, 100)
            ax.set_yticks([25, 50, 75], ["25", "50", "75"], fontsize=7, color="#636363")
            ax.set_xticks(ang, [self._short(a) for a in axes_names], fontsize=7.5)
            n = int(self.groups.loc[g, "n"])
            mark = "  <- subject" if g == self.subject_group else ""
            ax.set_title(f"{g}\n(n = {n}){mark}", fontsize=9.5, pad=14)
        handles, labels = axs.ravel()[0].get_legend_handles_labels()
        if self.subject_group is not None:
            from matplotlib.lines import Line2D

            handles.append(Line2D([], [], color=_SUBJECT_COLOR, lw=2.2))
            labels.append(f"Subject ({self.subject_prediction})")
        handles.append(plt.Rectangle((0, 0), 1, 1, color="#9ecae1", alpha=0.35))
        labels.append("Group IQR (numeric)")
        fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=8.5, frameon=False)
        fig.suptitle(self._title, fontsize=11)
        fig.tight_layout(rect=(0, 0.08 / nrow, 1, 0.97))
        return fig

    @staticmethod
    def _short(name: str, n: int = 28) -> str:
        return name if len(name) <= n else name[: n - 1] + "…"

    def __repr__(self) -> str:
        return repr(self.table)

    def _repr_html_(self) -> str:
        return self.table._repr_html_()


def prediction_radar(
    model,
    X: pd.DataFrame,
    subject=None,
    predictors: list[str] | None = None,
    bins=None,
    ncol: int = 4,
    show: bool = True,
) -> RadarResult:
    """Gráficos de radar con el perfil típico de las observaciones según su predicción.

    Las observaciones de ``X`` se agrupan por su predicción y, para cada
    grupo, se dibuja un radar con un eje por predictora:

    * **clasificación binaria**: tramos de la probabilidad de la clase
      positiva (por defecto ``[0, 0.25)``, ``[0.25, 0.5)``, ``[0.5, 0.75)`` y
      ``[0.75, 1]``);
    * **multiclase**: la clase predicha;
    * **regresión**: cuartiles de la predicción (o los tramos de ``bins``).

    En las predictoras numéricas, el eje es el **percentil** (0-100) respecto a
    ``X``: la línea es la mediana del grupo y la banda, su rango
    intercuartílico. En los factores, el eje es el **porcentaje** de
    observaciones del grupo con un nivel (en los de dos niveles, el segundo;
    en los de más, un eje por nivel). Si se da un sujeto, su perfil aparece en
    el radar del grupo en el que cae su predicción. Así se ve qué valores de
    las predictoras llevan a cada predicción y a qué grupo se parece el sujeto.

    Parameters
    ----------
    model : TrainedModel, OptimizationResult or SelectionResult
        Modelo entrenado (también combinaciones).
    X : pandas.DataFrame
        Observaciones de referencia sin preprocesar (por ejemplo, la muestra
        de entrenamiento o de test).
    subject : dict, pandas.Series or pandas.DataFrame, optional
        Perfil de un sujeto (todas las predictoras).
    predictors : list of str, optional
        Predictoras que forman los ejes. Por defecto, las numéricas y los
        factores de dos niveles; un factor de más niveles se puede incluir aquí
        (un eje por nivel).
    bins : sequence of float, optional
        Límites de los tramos (probabilidad en binaria, valores de la
        predicción en regresión). No se usa en multiclase.
    ncol : int
        Radares por fila.
    show : bool
        Mostrar la tabla de perfiles y los gráficos.

    Returns
    -------
    RadarResult
        Con ``table`` (perfiles), ``groups`` y ``plot()``.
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
        predictors = [c for c in variables if not _is_factor(X[c]) or len(_levels(X[c])) == 2]
    unknown = [c for c in predictors if c not in variables]
    if unknown:
        raise ValueError(f"Predictoras desconocidas: {unknown}.")
    if len(predictors) < 3:
        raise ValueError("El radar necesita al menos tres predictoras: indícalas con predictors=.")

    # grupos según la predicción
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if model.task == "multiclass":
            pred = pd.Series(model.predict(X))
            order = [c for c in model.classes if (pred == c).any()]
            groups = pred.map(lambda c: f"Predicted {c}")
            names = [f"Predicted {c}" for c in order]
            title = f"{model.name}: profile of the observations by predicted class"
            sp = model.predict(subj)[0] if subj is not None else None
            sgroup = f"Predicted {sp}" if subj is not None else None
            if subj is not None and hasattr(model.pipeline, "predict_proba"):
                sp = f"{sp}, P = {model.predict_proba(subj)[sp].iloc[0]:.2f}"
        else:
            out, oname = _output(model, X)
            if model.task == "binary":
                edges = np.asarray(bins if bins is not None else (0, 0.25, 0.5, 0.75, 1.0), dtype=float)
                if oname.startswith("Decision"):
                    raise ValueError("El modelo no calcula probabilidades: los tramos de probabilidad "
                                     "no se pueden formar.")
                fmt = "{:.2f}"
                title = f"{model.name}: profile of the observations by {oname}"
            else:
                edges = np.asarray(bins if bins is not None else np.quantile(out, [0, .25, .5, .75, 1]),
                                   dtype=float)
                fmt = "{:,.0f}" if np.nanmax(np.abs(edges)) >= 1000 else "{:.3g}"
                title = f"{model.name}: profile of the observations by quartile of the prediction"
            edges = np.unique(edges)
            labels = [f"{oname} in [{fmt.format(a)}, {fmt.format(b)}" + ("]" if i == len(edges) - 2 else ")")
                      for i, (a, b) in enumerate(zip(edges[:-1], edges[1:]))]
            idx = np.clip(np.searchsorted(edges, out, side="right") - 1, 0, len(labels) - 1)
            groups = pd.Series(np.asarray(labels, dtype=object)[idx])
            names = [lab for lab in labels if (groups == lab).any()]
            sgroup = sp = None
            if subj is not None:
                so, _ = _output(model, subj)
                sgroup = labels[int(np.clip(np.searchsorted(edges, so[0], side="right") - 1, 0,
                                            len(labels) - 1))]
                sp = f"{oname} = {fmt.format(so[0])}"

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
        vals, lo, hi = [], [], []
        for name, c, level in axes_def:
            if level is None:
                r = ranks[c][mask]
                vals.append(r.median())
                lo.append(r.quantile(0.25))
                hi.append(r.quantile(0.75))
            else:
                v = 100 * (X.loc[mask, c].astype(object) == level).mean()
                vals.append(v)
                lo.append(v)
                hi.append(v)
        return np.array(vals), np.array(lo), np.array(hi)

    table = pd.DataFrame(index=pd.Index([a[0] for a in axes_def], name="Axis"))
    spread = {}
    for g in names:
        v, lo, hi = profile((groups == g).to_numpy())
        table[g] = v
        spread[g] = (lo, hi)
    table["All"] = profile(np.ones(len(X), dtype=bool))[0]
    if subj is not None:
        sv = []
        for name, c, level in axes_def:
            if level is None:
                sv.append(100 * (X[c] <= subj[c].iloc[0]).mean())
            else:
                sv.append(100.0 if subj[c].astype(object).iloc[0] == level else 0.0)
        table["Subject"] = sv
    table = table.round(1)
    counts = pd.DataFrame({"n": [int((groups == g).sum()) for g in names]}, index=pd.Index(names, name="Group"))
    counts["%"] = (100 * counts["n"] / len(X)).round(1)
    result = RadarResult(table=table, groups=counts, subject_group=sgroup, subject_prediction=sp,
                         _spread=spread, _title=title)
    if show:
        from .eda import _show_figure, _show_table

        print(f"{title} (n = {len(X)})")
        print("Axes: percentile within X (numeric predictors) or % of observations with the level (factors)")
        if sgroup is not None:
            print(f"Subject: {sp} -> group '{sgroup}'")
        _show_table(counts, "Groups")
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
