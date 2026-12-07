"""Análisis exploratorio (EDA) de un DataFrame respecto de su variable objetivo.

La función principal es ``dea_df``. Los tipos de las columnas deben estar
asignados ANTES de llamarla:

- variable numérica: dtype numérico (int o float);
- factor: dtype ``category``, ``object``, ``string`` o ``bool``.

Por ejemplo, una variable 0/1 que es un factor se convierte con
``df["x"] = df["x"].astype("category")``.

Los títulos de tablas y gráficos están en inglés y usan los nombres de las
columnas del DataFrame.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats

MISSING_LABEL = "Missing"
_BAR = "#4C72B0"
_MISS = "#B0B0B0"
_ACCENT = "#C44E52"
_MAX_POINTS = 5000


# --------------------------------------------------------------------------- formato
def _fmt(v: float) -> str:
    """Número legible: miles con separador, el resto con 3-4 cifras significativas."""
    if pd.isna(v):
        return "NA"
    return f"{v:,.0f}" if abs(v) >= 1000 else f"{v:.4g}"


def _fmt_p(p: float) -> str:
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


def _round(table: pd.DataFrame, digits: int = 4) -> pd.DataFrame:
    """Redondea salvo los p-valores, que se dejan completos para no mostrar 0.0."""
    cols = [c for c in table.columns if c != "p-value"]
    return table.round({c: digits for c in cols})


# --------------------------------------------------------------------------- tipos
def is_factor(s: pd.Series) -> bool:
    """True si la columna se trata como factor (categórica)."""
    return (
        isinstance(s.dtype, pd.CategoricalDtype)
        or pd.api.types.is_object_dtype(s)
        or pd.api.types.is_string_dtype(s)
        or pd.api.types.is_bool_dtype(s)
    )


def is_numeric(s: pd.Series) -> bool:
    """True si la columna se trata como variable numérica."""
    return pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)


def _kind(s: pd.Series) -> str:
    if is_numeric(s):
        return "numeric"
    if is_factor(s):
        return "factor"
    return "other"


def _levels(s: pd.Series) -> list:
    """Niveles del factor en su orden (el de la categoría si lo tiene)."""
    if isinstance(s.dtype, pd.CategoricalDtype):
        return [c for c in s.cat.categories if (s == c).any()]
    return sorted(s.dropna().unique(), key=str)


# --------------------------------------------------------------------------- informe
@dataclass
class Relation:
    """Resultado del análisis de una predictora frente al objetivo."""

    predictor: str
    kind: str  # "numeric-numeric", "numeric-factor" o "factor-factor"
    table: pd.DataFrame
    tests: pd.DataFrame
    figure: object = None


@dataclass
class EDAReport:
    """Resultado de ``dea_df``: tablas, contrastes y figuras de cada apartado."""

    target: str
    target_type: str
    target_table: pd.DataFrame
    target_figure: object
    missing: pd.DataFrame
    missing_figure: object
    relations: dict[str, Relation] = field(default_factory=dict)
    skipped: dict[str, str] = field(default_factory=dict)

    def __repr__(self) -> str:
        return (
            f"EDAReport(target='{self.target}' ({self.target_type}), "
            f"{len(self.relations)} relations, {len(self.skipped)} skipped)"
        )


# --------------------------------------------------------------------------- salida
def _section(title: str) -> None:
    line = "=" * 78
    print(f"\n{line}\n{title}\n{line}")


def _subsection(title: str) -> None:
    print(f"\n--- {title} " + "-" * max(3, 72 - len(title)))


def _show_table(table: pd.DataFrame, title: str) -> None:
    print(f"\n{title}")
    try:  # en Jupyter/Colab se ve como tabla HTML
        from IPython import get_ipython
        from IPython.display import display

        if get_ipython() is not None and "IPKernelApp" in get_ipython().config:
            display(table)
            return
    except ImportError:
        pass
    print(table.to_string())


def _show_figure(fig, show: bool) -> None:
    import matplotlib.pyplot as plt

    if show:
        plt.show()
    plt.close(fig)


# --------------------------------------------------------------------------- 1. target
def _factor_frequencies(s: pd.Series) -> pd.DataFrame:
    counts = s.value_counts(dropna=False, sort=False)
    order = _levels(s)
    index = order + ([np.nan] if s.isna().any() else [])
    counts = counts.reindex(index).fillna(0).astype(int)
    is_missing = [pd.isna(i) for i in counts.index]
    labels = [MISSING_LABEL if m else i for i, m in zip(counts.index, is_missing)]
    n = len(s)
    n_valid = n - int(s.isna().sum())
    table = pd.DataFrame(
        {
            "Count": counts.values,
            "Percent (%)": 100 * counts.values / n,
            "Valid percent (%)": [np.nan if m else 100 * c / n_valid for c, m in zip(counts.values, is_missing)],
        },
        index=pd.Index(labels, name=s.name),
    )
    table["Cumulative percent (%)"] = table["Percent (%)"].cumsum()
    table.loc["Total"] = [n, 100.0, 100.0 if n_valid else np.nan, np.nan]
    table["Count"] = table["Count"].astype(int)
    return table.round(2)


def _plot_factor_target(s: pd.Series, table: pd.DataFrame):
    import matplotlib.pyplot as plt

    data = table.drop(index="Total")
    labels = [str(i) for i in data.index]
    colors = [_MISS if lab == MISSING_LABEL else _BAR for lab in labels]
    fig, ax = plt.subplots(figsize=(max(6, 0.9 * len(labels) + 3), 4.5))
    bars = ax.bar(labels, data["Count"], color=colors, edgecolor="black", linewidth=0.6)
    for bar, lab in zip(bars, labels):
        if lab == MISSING_LABEL:
            bar.set_hatch("//")
    top = data["Count"].max()
    for bar, c, p in zip(bars, data["Count"], data["Percent (%)"]):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01 * top,
                f"{c}\n({p:.1f}%)", ha="center", va="bottom", fontsize=9)
    n_miss = int(s.isna().sum())
    miss_txt = f"Missing: {n_miss} ({100 * n_miss / len(s):.1f}%)" if n_miss else "No missing values"
    ax.set_title(f"Distribution of {s.name}\n(n = {len(s)}; {miss_txt})")
    ax.set_xlabel(s.name)
    ax.set_ylabel("Count")
    ax.set_ylim(0, top * 1.18)
    ax.spines[["top", "right"]].set_visible(False)
    if len(labels) > 6:
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    fig.tight_layout()
    return fig


def _numeric_summary(s: pd.Series) -> pd.DataFrame:
    x = s.dropna()
    q1, q3 = x.quantile([0.25, 0.75])
    iqr = q3 - q1
    outliers = int(((x < q1 - 1.5 * iqr) | (x > q3 + 1.5 * iqr)).sum())
    values = {
        "Count": len(s),
        "Missing": int(s.isna().sum()),
        "Missing (%)": 100 * s.isna().mean(),
        "Mean": x.mean(),
        "Std. deviation": x.std(),
        "Coef. of variation (%)": 100 * x.std() / x.mean() if x.mean() != 0 else np.nan,
        "Min": x.min(),
        "Q1 (25%)": q1,
        "Median": x.median(),
        "Q3 (75%)": q3,
        "Max": x.max(),
        "Range": x.max() - x.min(),
        "IQR": iqr,
        "Skewness": x.skew(),
        "Kurtosis (excess)": x.kurt(),
        "Outliers (1.5 IQR)": outliers,
    }
    return pd.DataFrame({s.name: values}).round(4)


def _plot_numeric_target(s: pd.Series):
    import matplotlib.pyplot as plt

    x = s.dropna()
    fig, (ax_h, ax_b) = plt.subplots(
        2, 1, figsize=(8, 5.5), sharex=True, gridspec_kw={"height_ratios": [3, 1]}
    )
    ax_h.hist(x, bins="auto", color=_BAR, edgecolor="white", alpha=0.85, density=True, label="Histogram")
    if x.nunique() > 1:
        grid = np.linspace(x.min(), x.max(), 300)
        ax_h.plot(grid, stats.gaussian_kde(x)(grid), color="black", lw=1.5, label="Density (KDE)")
    ax_h.axvline(x.mean(), color=_ACCENT, ls="--", lw=1.5, label=f"Mean = {_fmt(x.mean())}")
    ax_h.axvline(x.median(), color="darkgreen", ls=":", lw=2, label=f"Median = {_fmt(x.median())}")
    ax_h.set_ylabel("Density")
    ax_h.legend(frameon=False, fontsize=9)
    ax_h.spines[["top", "right"]].set_visible(False)
    n_miss = int(s.isna().sum())
    miss_txt = f"Missing: {n_miss} ({100 * n_miss / len(s):.1f}%)" if n_miss else "No missing values"
    ax_h.set_title(f"Distribution of {s.name}\n(n = {len(x)}; {miss_txt})")

    ax_b.boxplot(x, orientation="horizontal", widths=0.6, patch_artist=True, showmeans=True,
                 boxprops={"facecolor": _BAR, "alpha": 0.6}, medianprops={"color": "black", "lw": 1.5},
                 meanprops={"marker": "D", "markerfacecolor": _ACCENT, "markeredgecolor": "black"},
                 flierprops={"marker": "o", "markersize": 3, "alpha": 0.5})
    ax_b.set_yticks([])
    ax_b.set_xlabel(s.name)
    ax_b.spines[["top", "right", "left"]].set_visible(False)
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------- 2. missings
def _missing_table(df: pd.DataFrame, predictors: list[str]) -> pd.DataFrame:
    n = len(df)
    miss = df[predictors].isna().sum()
    table = pd.DataFrame(
        {
            "Type": [_kind(df[c]) for c in predictors],
            "Missing": miss.values,
            "Missing (%)": (100 * miss / n).round(2).values,
            "Non-missing": (n - miss).values,
        },
        index=pd.Index(predictors, name="Predictor"),
    )
    return table.sort_values("Missing", ascending=False, kind="stable")


def _plot_missing(table: pd.DataFrame, n: int):
    import matplotlib.pyplot as plt

    data = table[table["Missing"] > 0].iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, max(2.5, 0.4 * len(data) + 1.5)))
    bars = ax.barh(data.index.astype(str), data["Missing (%)"], color=_MISS, edgecolor="black", linewidth=0.6)
    for bar, c, p in zip(bars, data["Missing"], data["Missing (%)"]):
        ax.text(bar.get_width(), bar.get_y() + bar.get_height() / 2, f" {c} ({p:.1f}%)", va="center", fontsize=9)
    ax.set_xlabel("Missing (%)")
    ax.set_xlim(0, max(5, data["Missing (%)"].max() * 1.3))
    ax.set_title(f"Missing values by predictor (n = {n})")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------- 3. relaciones
def _num_num(df, pred, target, plot):
    d = df[[pred, target]].dropna()
    n = len(d)
    rows = {}
    if n > 2 and d[pred].nunique() > 1 and d[target].nunique() > 1:
        r, p = stats.pearsonr(d[pred], d[target])
        rho, p_s = stats.spearmanr(d[pred], d[target])
        rows = {"Pearson r": (r, p), "Spearman rho": (rho, p_s)}
    tests = pd.DataFrame(
        [{"Statistic": k, "Value": v[0], "p-value": v[1], "n": n} for k, v in rows.items()]
    )
    tests = _round(tests)
    table = d.describe().T.round(4)
    table.index.name = "Variable"
    fig = None
    if plot and n > 0:
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(7, 5))
        alpha = 0.6 if n < 1000 else 0.25
        # Con muchos casos se dibuja una muestra (los estadísticos usan todos).
        shown = d.sample(_MAX_POINTS, random_state=0) if n > _MAX_POINTS else d
        label = "Observations" if n <= _MAX_POINTS else f"Observations (random sample of {_MAX_POINTS})"
        ax.scatter(shown[pred], shown[target], s=12, alpha=alpha, color=_BAR, edgecolor="none", label=label)
        if rows:
            b, a = np.polyfit(d[pred], d[target], 1)
            grid = np.linspace(d[pred].min(), d[pred].max(), 100)
            ax.plot(grid, a + b * grid, color=_ACCENT, lw=2, label=f"Linear fit: y = {_fmt(a)} {'-' if b < 0 else '+'} {_fmt(abs(b))}·x")
            r, p = rows["Pearson r"]
            ax.text(0.02, 0.97, f"Pearson r = {r:.3f} ({_fmt_p(p)})\nSpearman rho = {rows['Spearman rho'][0]:.3f}"
                    f"\nn = {n}", transform=ax.transAxes, va="top", fontsize=9,
                    bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.8})
        ax.set_xlabel(pred)
        ax.set_ylabel(target)
        ax.set_title(f"{target} vs {pred}")
        ax.legend(frameon=False, fontsize=9, loc="lower right")
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
    return table, tests, fig


def _num_factor(df, num, fac, plot, fac_is_target=False):
    d = df[[num, fac]].dropna()
    levels = _levels(d[fac])
    groups = [d.loc[d[fac] == lev, num] for lev in levels]
    table = pd.DataFrame(
        {
            "n": [len(g) for g in groups],
            "Mean": [g.mean() for g in groups],
            "Std. deviation": [g.std() for g in groups],
            "Min": [g.min() for g in groups],
            "Q1 (25%)": [g.quantile(0.25) for g in groups],
            "Median": [g.median() for g in groups],
            "Q3 (75%)": [g.quantile(0.75) for g in groups],
            "Max": [g.max() for g in groups],
        },
        index=pd.Index(levels, name=fac),
    ).round(4)
    valid = [g for g in groups if len(g) > 1]
    tests = []
    if len(valid) > 1:
        f, p = stats.f_oneway(*valid)
        h, p_k = stats.kruskal(*valid)
        tests = [
            {"Test": "One-way ANOVA (F)", "Statistic": f, "p-value": p, "n": len(d)},
            {"Test": "Kruskal-Wallis (H)", "Statistic": h, "p-value": p_k, "n": len(d)},
        ]
    tests = _round(pd.DataFrame(tests))
    fig = None
    if plot and len(levels) > 0:
        import matplotlib.pyplot as plt

        # El objetivo siempre en el eje y: si el objetivo es el factor, cajas horizontales.
        horizontal = fac_is_target
        labels = [f"{lev} (n={len(g)})" if horizontal else f"{lev}\n(n={len(g)})" for lev, g in zip(levels, groups)]
        pos = np.arange(len(levels))
        if horizontal:
            fig, ax = plt.subplots(figsize=(8, max(3.5, 0.7 * len(levels) + 2)))
        else:
            fig, ax = plt.subplots(figsize=(min(18, max(7, 1.1 * len(levels) + 3)), 5))
        ax.boxplot([g.values for g in groups], positions=pos, widths=0.6, patch_artist=True, showmeans=True,
                   orientation="horizontal" if horizontal else "vertical",
                   boxprops={"facecolor": _BAR, "alpha": 0.5}, medianprops={"color": "black", "lw": 1.5},
                   meanprops={"marker": "D", "markerfacecolor": _ACCENT, "markeredgecolor": "black"},
                   flierprops={"marker": "o", "markersize": 3, "alpha": 0.4})
        if len(d) <= 2000:  # puntos individuales con algo de ruido
            rng = np.random.default_rng(0)
            for k, g in zip(pos, groups):
                jitter = k + rng.uniform(-0.15, 0.15, len(g))
                xs, ys = (g, jitter) if horizontal else (jitter, g)
                ax.scatter(xs, ys, s=6, alpha=0.3, color="black")
        if horizontal:
            ax.set_yticks(pos, labels)
            ax.set_xlabel(num)
            ax.set_ylabel(fac)
        else:
            ax.set_xticks(pos, labels)
            ax.set_xlabel(fac)
            ax.set_ylabel(num)
            if len(levels) > 5:
                plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
        from matplotlib.lines import Line2D

        ax.legend(handles=[Line2D([], [], color="black", lw=1.5, label="Median"),
                           Line2D([], [], marker="D", ls="", markerfacecolor=_ACCENT, markeredgecolor="black", label="Mean")],
                  frameon=False, fontsize=9, loc="best")
        subtitle = ""
        if len(tests):
            subtitle = f"\nANOVA {_fmt_p(tests.loc[0, 'p-value'])}; Kruskal-Wallis {_fmt_p(tests.loc[1, 'p-value'])}"
        target, pred = (fac, num) if fac_is_target else (num, fac)
        ax.set_title(f"{target} vs {pred}{subtitle}")
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
    return table, tests, fig


def _factor_factor(df, pred, target, plot):
    d = df[[pred, target]].dropna()
    rows, cols = _levels(d[pred]), _levels(d[target])
    counts = pd.crosstab(d[pred], d[target]).reindex(index=rows, columns=cols, fill_value=0)
    row_pct = 100 * counts.div(counts.sum(axis=1).replace(0, np.nan), axis=0)
    total_pct = 100 * counts / counts.values.sum()
    # Tabla: "n (% fila)" con totales
    table = counts.astype(str) + " (" + row_pct.round(1).astype(str) + "%)"
    table["Total"] = counts.sum(axis=1).astype(str) + " (" + (100 * counts.sum(axis=1) / len(d)).round(1).astype(str) + "%)"
    col_tot = counts.sum(axis=0)
    table.loc["Total"] = list(col_tot.astype(str) + " (" + (100 * col_tot / len(d)).round(1).astype(str) + "%)") + [f"{len(d)} (100.0%)"]
    table.index.name = pred
    table.columns.name = target

    tests = []
    expected = None
    if counts.shape[0] > 1 and counts.shape[1] > 1:
        chi2, p, dof, expected = stats.chi2_contingency(counts)
        k = min(counts.shape) - 1
        cramer = np.sqrt(chi2 / (len(d) * k)) if k > 0 and len(d) else np.nan
        low = 100 * (expected < 5).mean()
        tests = [{"Test": "Pearson chi-square", "Statistic": chi2, "df": dof, "p-value": p,
                  "Cramer's V": cramer, "Expected < 5 (%)": low, "n": len(d)}]
    tests = _round(pd.DataFrame(tests))

    fig = None
    if plot and counts.size:
        import matplotlib.pyplot as plt

        fig, (ax_s, ax_h) = plt.subplots(1, 2, figsize=(min(18, 6 + 0.9 * len(rows) + 0.9 * len(cols) + 4), 4.8),
                                         gridspec_kw={"width_ratios": [1.2, 1]})
        cmap = plt.get_cmap("tab10" if len(cols) <= 10 else "tab20")
        bottom = np.zeros(len(rows))
        pos = np.arange(len(rows))
        for j, c in enumerate(cols):
            vals = row_pct[c].fillna(0).values
            ax_s.bar(pos, vals, bottom=bottom, color=cmap(j % cmap.N), edgecolor="white", label=str(c))
            for x, v, b in zip(pos, vals, bottom):
                if v >= 4:
                    ax_s.text(x, b + v / 2, f"{v:.1f}%", ha="center", va="center", fontsize=8)
            bottom += vals
        ax_s.set_xticks(pos, [f"{r}\n(n={n})" for r, n in zip(rows, counts.sum(axis=1))])
        ax_s.set_ylabel(f"Percent of {target} within {pred} (%)")
        ax_s.set_xlabel(pred)
        ax_s.set_ylim(0, 100)
        ax_s.legend(title=target, frameon=False, fontsize=8, bbox_to_anchor=(1.0, 1.0), loc="upper left")
        sub = ""
        if len(tests):
            sub = f"\nChi-square = {tests.loc[0, 'Statistic']:.2f}, {_fmt_p(tests.loc[0, 'p-value'])}, Cramer's V = {tests.loc[0, "Cramer's V"]:.3f}"
        ax_s.set_title(f"{target} by {pred} (row percentages){sub}")
        ax_s.spines[["top", "right"]].set_visible(False)

        # Mapa de calor: % del total en cada casilla y residuos estandarizados como color
        if expected is not None:
            resid = (counts - expected) / np.sqrt(np.where(expected > 0, expected, np.nan))
            lim = max(2.0, float(np.nanmax(np.abs(resid.values))))
            im = ax_h.imshow(resid.values.T, cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
            fig.colorbar(im, ax=ax_h, label="Pearson residual")
            title_h = f"Contingency table {pred} x {target}\n(count, % of total; color = residual)"
        else:
            im = ax_h.imshow(counts.values.T, cmap="Blues", aspect="auto")
            title_h = f"Contingency table {pred} x {target}\n(count, % of total)"
        for i in range(len(rows)):
            for j in range(len(cols)):
                dark = expected is not None and abs(resid.iat[i, j]) > 0.6 * lim
                ax_h.text(i, j, f"{counts.iat[i, j]}\n{total_pct.iat[i, j]:.1f}%", ha="center", va="center",
                          fontsize=8, color="white" if dark else "black")
        # Objetivo en el eje y y predictora en el eje x, como en el resto de gráficos.
        ax_h.set_xticks(range(len(rows)), [str(r) for r in rows])
        ax_h.set_yticks(range(len(cols)), [str(c) for c in cols])
        ax_h.set_xlabel(pred)
        ax_h.set_ylabel(target)
        ax_h.set_title(title_h)
        if len(rows) > 5:
            plt.setp(ax_s.get_xticklabels(), rotation=45, ha="right")
            plt.setp(ax_h.get_xticklabels(), rotation=45, ha="right")
        fig.tight_layout()
    return table, tests, fig


# --------------------------------------------------------------------------- función principal
def dea_df(
    df: pd.DataFrame,
    target: str,
    predictors: list[str] | None = None,
    ignore: list[str] | None = None,
    max_levels: int = 20,
    plots: bool = True,
    show: bool = True,
) -> EDAReport:
    """Análisis descriptivo del DataFrame respecto de la variable objetivo.

    La salida tiene tres apartados:

    1. **Target analysis**: si el objetivo es un factor, tabla de frecuencias y
       porcentajes (con los valores perdidos) y gráfico de barras; si es numérico,
       resumen (media, mediana, desviación típica, cuartiles, asimetría...) y
       gráfico combinado de histograma y diagrama de cajas.
    2. **Missing values analysis**: número y porcentaje de valores perdidos en cada
       predictora, respecto del total de filas.
    3. **Relational analysis**: el objetivo frente a cada predictora:

       - numérica vs numérica: correlaciones de Pearson y Spearman y diagrama de
         dispersión (predictora en el eje x, objetivo en el eje y) con la recta
         de regresión;
       - numérica vs factor: medias y desviaciones típicas por nivel, ANOVA y
         Kruskal-Wallis, gráfico de medias ± desviación típica y de cajas;
       - factor vs factor: tabla de contingencia con porcentajes por fila, test
         ji-cuadrado con la V de Cramer, gráfico de barras apiladas al 100 % y
         mapa de calor de la tabla coloreado por los residuos.

    Los tipos de las columnas deben estar asignados antes: numéricas con dtype
    numérico y factores con dtype ``category``, ``object``, ``string`` o ``bool``.
    En cada relación se usan los casos sin valores perdidos en las dos variables.

    Parámetros
    ----------
    df
        DataFrame completo, con el objetivo.
    target
        Nombre de la columna objetivo.
    predictors
        Predictoras a analizar. Por defecto, todas las columnas salvo el objetivo.
    ignore
        Columnas a excluir (por ejemplo, identificadores).
    max_levels
        Los factores con más niveles que este valor no se analizan en el
        apartado relacional (salen en ``skipped``), porque sus tablas y gráficos
        no se pueden leer. El objetivo siempre se analiza.
    plots
        Si es False, no genera gráficos (solo tablas).
    show
        Si es True, imprime las tablas y muestra los gráficos. Si es False, no
        muestra nada y solo devuelve el informe.

    Devuelve
    --------
    EDAReport
        Con todas las tablas, contrastes y figuras: ``target_table``,
        ``target_figure``, ``missing``, ``missing_figure`` y ``relations``
        (un ``Relation`` por predictora con ``table``, ``tests`` y ``figure``).
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df debe ser un DataFrame de pandas.")
    if target not in df.columns:
        raise KeyError(f"La columna objetivo '{target}' no está en los datos. Columnas disponibles: {list(df.columns)}.")
    ignore = list(ignore or [])
    if predictors is None:
        predictors = [c for c in df.columns if c != target and c not in ignore]
    else:
        missing_cols = [c for c in predictors if c not in df.columns]
        if missing_cols:
            raise KeyError(f"Estas predictoras no están en los datos: {missing_cols}.")
        predictors = [c for c in predictors if c != target and c not in ignore]

    y = df[target]
    target_type = _kind(y)
    if target_type == "other":
        raise TypeError(
            f"El objetivo '{target}' tiene un tipo no soportado ({y.dtype}). "
            "Conviértelo a numérico o a factor con .astype('category')."
        )
    if y.notna().sum() == 0:
        raise ValueError(f"El objetivo '{target}' no tiene ningún valor observado.")
    if plots:
        import matplotlib.pyplot as plt  # noqa: F401  (error claro si falta matplotlib)

    # 1. Target ------------------------------------------------------------
    if show:
        _section(f"1. TARGET ANALYSIS: {target} ({target_type})")
    if target_type == "factor":
        target_table = _factor_frequencies(y)
        title = f"Frequency table of {target}"
        target_fig = _plot_factor_target(y, target_table) if plots else None
    else:
        target_table = _numeric_summary(y)
        title = f"Descriptive statistics of {target}"
        target_fig = _plot_numeric_target(y) if plots else None
    if show:
        _show_table(target_table, title)
        if target_fig is not None:
            _show_figure(target_fig, show)

    # 2. Missings ----------------------------------------------------------
    missing = _missing_table(df, predictors)
    missing_fig = None
    if plots and (missing["Missing"] > 0).any():
        missing_fig = _plot_missing(missing, len(df))
    if show:
        _section("2. MISSING VALUES ANALYSIS")
        n_with = int((missing["Missing"] > 0).sum())
        print(f"Rows: {len(df)}. Predictors: {len(predictors)}. Predictors with missing values: {n_with}.")
        _show_table(missing, "Missing values by predictor")
        if missing_fig is not None:
            _show_figure(missing_fig, show)

    # 3. Relaciones --------------------------------------------------------
    report = EDAReport(target, target_type, target_table, target_fig, missing, missing_fig)
    if show:
        _section(f"3. RELATIONAL ANALYSIS: {target} vs each predictor")
    for pred in predictors:
        x = df[pred]
        kind = _kind(x)
        reason = None
        if kind == "other":
            reason = f"tipo no soportado ({x.dtype})"
        elif x.notna().sum() == 0:
            reason = "no tiene valores observados"
        elif kind == "factor" and x.nunique() > max_levels:
            reason = f"factor con {x.nunique()} niveles (> max_levels={max_levels})"
        elif target_type == "factor" and y.nunique() > max_levels:
            reason = f"el objetivo tiene {y.nunique()} niveles (> max_levels={max_levels})"
        if reason:
            report.skipped[pred] = reason
            continue

        if kind == "numeric" and target_type == "numeric":
            rel_kind, (table, tests, fig) = "numeric-numeric", _num_num(df, pred, target, plots)
            titles = (f"Summary of {pred} and {target}", f"Correlation between {pred} and {target}")
        elif kind == "factor" and target_type == "factor":
            rel_kind, (table, tests, fig) = "factor-factor", _factor_factor(df, pred, target, plots)
            titles = (f"Contingency table {pred} x {target}: count (row %)", f"Chi-square test of independence: {pred} x {target}")
        elif target_type == "numeric":
            rel_kind, (table, tests, fig) = "numeric-factor", _num_factor(df, target, pred, plots)
            titles = (f"{target} by levels of {pred}", f"Comparison of {target} across levels of {pred}")
        else:
            rel_kind, (table, tests, fig) = "numeric-factor", _num_factor(df, pred, target, plots, fac_is_target=True)
            titles = (f"{pred} by levels of {target}", f"Comparison of {pred} across levels of {target}")

        report.relations[pred] = Relation(pred, rel_kind, table, tests, fig)
        if show:
            _subsection(f"{target} vs {pred} ({rel_kind.replace('-', ' vs ')})")
            _show_table(table, titles[0])
            if len(tests):
                _show_table(tests, titles[1])
            if fig is not None:
                _show_figure(fig, show)

    if plots and not show:  # las figuras quedan en el informe, pero no se acumulan abiertas
        import matplotlib.pyplot as plt

        for f in [target_fig, missing_fig] + [r.figure for r in report.relations.values()]:
            if f is not None:
                plt.close(f)
    if show and report.skipped:
        _subsection("Predictors not analysed")
        for pred, reason in report.skipped.items():
            print(f"  {pred}: {reason}")
    return report
