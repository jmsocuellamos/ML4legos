"""Comparación de modelos de clasificación binaria.

``compare_binary_models`` entrena con validación cruzada estratificada todos los
modelos del catálogo binario (o los que se indiquen), con sus hiperparámetros por
defecto, y devuelve una tabla con las métricas elegidas (columnas) para cada
modelo (filas), ordenada por la métrica que se indique, y un gráfico con el
intervalo de confianza de cada modelo calculado a partir de los pliegues.

Pesos de clase
--------------
Por defecto la categoría mayoritaria recibe peso 1 y la minoritaria peso
``a = n_mayoritaria / n_minoritaria``. Según el modelo, el peso se aplica así:

* ``class_weight`` (o ``class_weights`` en CatBoost) cuando el modelo lo admite.
* ``sample_weight`` en ``fit`` cuando el modelo no tiene ``class_weight``
  (Gradient Boosting, AdaBoost, XGBoost y CatBoost, cuyo ``class_weights``
  no se puede clonar con scikit-learn).
* Probabilidades a priori iguales (``priors=[0.5, 0.5]``) en LDA, QDA y Naive
  Bayes: con esos pesos las dos clases suman lo mismo, que es justo lo que
  representan unas probabilidades a priori iguales en la regla de decisión.
* K vecinos no admite pesos de clase: se entrena sin ellos.
"""

from __future__ import annotations

import inspect
import re
import time
import warnings
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import BaseEstimator, clone
from sklearn.discriminant_analysis import (
    LinearDiscriminantAnalysis,
    QuadraticDiscriminantAnalysis,
)
from sklearn.ensemble import (
    AdaBoostClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn import metrics as skm
from sklearn.model_selection import StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC, LinearSVC
from sklearn.tree import DecisionTreeClassifier, ExtraTreeClassifier

__all__ = [
    "BINARY_WEIGHTING",
    "BinaryComparison",
    "binary_class_weights",
    "compare_binary_models",
    "list_binary_metrics",
    "list_binary_models",
    "register_binary_metric",
    "register_binary_model",
]

BINARY_WEIGHTING = {
    "class_weight": "class_weight (1 mayoritaria, a minoritaria)",
    "sample_weight": "sample_weight en fit (1 mayoritaria, a minoritaria)",
    "priors": "probabilidades a priori iguales (0.5, 0.5)",
    "none": "sin pesos (el modelo no los admite)",
}
"""Formas de aplicar los pesos de clase según el modelo."""


# =========================================================================== modelos
@dataclass
class BinaryModelSpec:
    id: str
    name: str
    family: str
    factory: Callable[[int | None], BaseEstimator]
    weighting: str = "class_weight"
    weight_param: str = "class_weight"
    requires: str | None = None


_MODELS: dict[str, BinaryModelSpec] = {}


def register_binary_model(
    id: str,
    name: str,
    factory: Callable[[int | None], BaseEstimator],
    family: str = "Other",
    weighting: str = "class_weight",
    weight_param: str = "class_weight",
    overwrite: bool = False,
) -> None:
    """Añade un modelo al catálogo de clasificación binaria.

    Parameters
    ----------
    id : str
        Identificador corto que se usa en ``models=`` (por ejemplo ``"mine"``).
    name : str
        Nombre que aparece en la tabla y en el gráfico.
    factory : callable
        Función ``factory(seed)`` que devuelve el estimador sin entrenar.
    family : str
        Familia del modelo (solo informativa: aparece en ``list_binary_models``).
    weighting : {"class_weight", "sample_weight", "priors", "none"}
        Cómo se aplican los pesos de clase (ver ``BINARY_WEIGHTING``).
    weight_param : str
        Nombre del parámetro del estimador que recibe los pesos cuando
        ``weighting="class_weight"`` (``"class_weight"`` casi siempre).
    overwrite : bool
        Reemplazar un modelo que ya exista con el mismo ``id``.
    """
    if weighting not in BINARY_WEIGHTING:
        raise ValueError(
            f"weighting debe ser uno de {list(BINARY_WEIGHTING)}; se ha recibido {weighting!r}."
        )
    if id in _MODELS and not overwrite:
        raise ValueError(f"Ya existe el modelo '{id}'. Usa overwrite=True para reemplazarlo.")
    _MODELS[id] = BinaryModelSpec(id, name, family, factory, weighting, weight_param)


def _logistic(kind: str, seed):
    """Regresión logística compatible con scikit-learn 1.7 a 1.9.

    Desde la versión 1.8 ``penalty`` está obsoleto: la penalización se indica
    con ``l1_ratio`` y ``C=np.inf`` equivale a no penalizar.
    """
    new_api = inspect.signature(LogisticRegression).parameters["penalty"].default == "deprecated"
    if kind == "none":
        kw = {"C": np.inf} if new_api else {"penalty": None}
    elif kind == "l2":
        kw = {}
    elif kind == "l1":
        kw = {"l1_ratio": 1.0, "solver": "liblinear"} if new_api else {"penalty": "l1", "solver": "liblinear"}
    else:  # elastic-net
        kw = {"l1_ratio": 0.5, "solver": "saga"}
        if not new_api:
            kw["penalty"] = "elasticnet"
    return LogisticRegression(random_state=seed, **kw)


def _register_defaults() -> None:
    reg = register_binary_model
    reg("lr", "Logistic Regression", lambda s: _logistic("none", s), "Linear")
    reg("ridge", "Logistic Regression (Ridge, L2)", lambda s: _logistic("l2", s), "Linear")
    reg("lasso", "Logistic Regression (Lasso, L1)", lambda s: _logistic("l1", s), "Linear")
    reg("enet", "Logistic Regression (Elastic-Net)", lambda s: _logistic("enet", s), "Linear")
    reg("lda", "Linear Discriminant Analysis", lambda s: LinearDiscriminantAnalysis(),
        "Discriminant", weighting="priors")
    reg("qda", "Quadratic Discriminant Analysis", lambda s: QuadraticDiscriminantAnalysis(),
        "Discriminant", weighting="priors")
    reg("nb", "Naive Bayes (Gaussian)", lambda s: GaussianNB(), "Naive Bayes", weighting="priors")
    reg("knn", "K Neighbors", lambda s: KNeighborsClassifier(), "Neighbors", weighting="none")
    reg("svm_linear", "SVM (linear)", lambda s: LinearSVC(random_state=s), "SVM")
    reg("svm_rbf", "SVM (RBF kernel)", lambda s: SVC(kernel="rbf", random_state=s), "SVM")
    reg("dt", "Decision Tree", lambda s: DecisionTreeClassifier(random_state=s), "Tree")
    reg("etree", "Extra Tree (single)", lambda s: ExtraTreeClassifier(random_state=s), "Tree")
    reg("rf", "Random Forest", lambda s: RandomForestClassifier(random_state=s), "Ensemble (bagging)")
    reg("et", "Extra Trees", lambda s: ExtraTreesClassifier(random_state=s), "Ensemble (bagging)")
    reg("ada", "AdaBoost", lambda s: AdaBoostClassifier(random_state=s), "Boosting",
        weighting="sample_weight")
    reg("gbc", "Gradient Boosting", lambda s: GradientBoostingClassifier(random_state=s), "Boosting",
        weighting="sample_weight")
    reg("hgb", "Histogram Gradient Boosting",
        lambda s: HistGradientBoostingClassifier(random_state=s), "Boosting")

    # Opcionales: se registran si están instalados (pip install "ml4legos[boosting]").
    try:
        from xgboost import XGBClassifier

        reg("xgboost", "XGBoost", lambda s: XGBClassifier(random_state=s, verbosity=0, n_jobs=1),
            "Boosting", weighting="sample_weight")
    except ImportError:
        pass
    try:
        from lightgbm import LGBMClassifier

        reg("lightgbm", "LightGBM", lambda s: LGBMClassifier(random_state=s, verbose=-1, n_jobs=1),
            "Boosting")
    except ImportError:
        pass
    try:
        from catboost import CatBoostClassifier

        reg("catboost", "CatBoost",
            lambda s: CatBoostClassifier(random_seed=s, verbose=0, allow_writing_files=False,
                                         thread_count=1),
            "Boosting", weighting="sample_weight")
    except ImportError:
        pass


_OPTIONAL = {"xgboost": "xgboost", "lightgbm": "lightgbm", "catboost": "catboost"}


def list_binary_models() -> pd.DataFrame:
    """Tabla con los modelos disponibles para clasificación binaria.

    Returns
    -------
    pandas.DataFrame
        Una fila por modelo (índice ``ID``) con su nombre, familia, el estimador
        de scikit-learn que se usa y cómo se aplican los pesos de clase. Los
        modelos de las librerías opcionales que no estén instaladas aparecen con
        la indicación de cómo instalarlas.
    """
    rows = []
    for spec in _MODELS.values():
        est = spec.factory(0)
        rows.append({
            "ID": spec.id, "Model": spec.name, "Family": spec.family,
            "Estimator": type(est).__name__,
            "Class weights": BINARY_WEIGHTING[spec.weighting],
        })
    for mid, pkg in _OPTIONAL.items():
        if mid not in _MODELS:
            rows.append({"ID": mid, "Model": pkg, "Family": "Boosting", "Estimator": "-",
                         "Class weights": f'no instalado: pip install "ml4legos[boosting]"'})
    return pd.DataFrame(rows).set_index("ID")


# =========================================================================== métricas
@dataclass
class BinaryMetricSpec:
    name: str
    func: Callable
    needs: str  # "pred", "score" o "proba"
    greater_is_better: bool = True
    description: str = ""
    bounds: tuple | None = (0.0, 1.0)


_METRICS: dict[str, BinaryMetricSpec] = {}
_ALIASES: dict[str, str] = {}


def _key(name: str) -> str:
    return re.sub(r"[\s_\-()]", "", name.lower())


def register_binary_metric(
    name: str,
    func: Callable,
    needs: str = "pred",
    greater_is_better: bool = True,
    description: str = "",
    aliases: tuple[str, ...] = (),
    bounds: tuple | None = (0.0, 1.0),
    overwrite: bool = False,
) -> None:
    """Añade una métrica para clasificación binaria.

    Parameters
    ----------
    name : str
        Nombre de la columna en la tabla de resultados.
    func : callable
        Función ``func(y_true, y)`` donde ``y_true`` vale 0/1 (1 = clase positiva)
        e ``y`` es lo que indique ``needs``.
    needs : {"pred", "score", "proba"}
        ``"pred"``: clases predichas (0/1). ``"score"``: puntuación de la clase
        positiva (probabilidad o, si el modelo no la da, ``decision_function``).
        ``"proba"``: probabilidad de la clase positiva; si el modelo no la
        calcula, la métrica queda como NaN.
    greater_is_better : bool
        Si valores más altos indican un modelo mejor.
    description : str
        Texto que aparece en ``list_binary_metrics``.
    aliases : tuple of str
        Otros nombres con los que se puede pedir la métrica.
    bounds : tuple or None
        Rango posible de la métrica; los intervalos de confianza se recortan a
        ese rango. ``None`` si no está acotada.
    overwrite : bool
        Reemplazar una métrica que ya exista con el mismo nombre.
    """
    if needs not in ("pred", "score", "proba"):
        raise ValueError("needs debe ser 'pred', 'score' o 'proba'.")
    if name in _METRICS and not overwrite:
        raise ValueError(f"Ya existe la métrica '{name}'. Usa overwrite=True para reemplazarla.")
    _METRICS[name] = BinaryMetricSpec(name, func, needs, greater_is_better, description, bounds)
    for alias in (name, *aliases):
        _ALIASES[_key(alias)] = name


def _confusion(y, p):
    tn, fp, fn, tp = skm.confusion_matrix(y, p, labels=[0, 1]).ravel()
    return tn, fp, fn, tp


def _ratio(a, b):
    return float(a / b) if b else 0.0


def _specificity(y, p):
    tn, fp, _, _ = _confusion(y, p)
    return _ratio(tn, tn + fp)


def _npv(y, p):
    tn, _, fn, _ = _confusion(y, p)
    return _ratio(tn, tn + fn)


def _gmean(y, p):
    return float(np.sqrt(skm.recall_score(y, p, zero_division=0) * _specificity(y, p)))


def _youden(y, p):
    return skm.recall_score(y, p, zero_division=0) + _specificity(y, p) - 1


def _register_default_metrics() -> None:
    reg = register_binary_metric
    reg("Accuracy", skm.accuracy_score, description="Proporción de aciertos")
    reg("Balanced Accuracy", skm.balanced_accuracy_score,
        description="Media de sensibilidad y especificidad", aliases=("balanced_accuracy", "bacc"))
    reg("Recall", lambda y, p: skm.recall_score(y, p, zero_division=0),
        description="Sensibilidad: positivos detectados entre los positivos reales",
        aliases=("sensitivity", "tpr", "sensibilidad"))
    reg("Specificity", _specificity,
        description="Especificidad: negativos acertados entre los negativos reales",
        aliases=("tnr", "especificidad"))
    reg("Precision", lambda y, p: skm.precision_score(y, p, zero_division=0),
        description="Valor predictivo positivo: aciertos entre los predichos positivos",
        aliases=("ppv", "precision"))
    reg("NPV", _npv, description="Valor predictivo negativo: aciertos entre los predichos negativos",
        aliases=("vpn",))
    reg("F1", lambda y, p: skm.f1_score(y, p, zero_division=0),
        description="Media armónica de precisión y sensibilidad", aliases=("f1_score",))
    reg("F2", lambda y, p: skm.fbeta_score(y, p, beta=2, zero_division=0),
        description="F-beta con beta=2 (da más peso a la sensibilidad)")
    reg("MCC", skm.matthews_corrcoef, description="Coeficiente de correlación de Matthews", bounds=(-1.0, 1.0),
        aliases=("matthews", "matthews_corrcoef"))
    reg("Kappa", skm.cohen_kappa_score, description="Kappa de Cohen", bounds=(-1.0, 1.0), aliases=("cohen_kappa",))
    reg("G-Mean", _gmean, description="Media geométrica de sensibilidad y especificidad",
        aliases=("gmean",))
    reg("Youden", _youden, description="Índice J de Youden: sensibilidad + especificidad - 1", bounds=(-1.0, 1.0),
        aliases=("informedness", "youden_j"))
    reg("AUC", skm.roc_auc_score, needs="score", description="Área bajo la curva ROC",
        aliases=("roc_auc", "auc_roc"))
    reg("PR-AUC", skm.average_precision_score, needs="score",
        description="Área bajo la curva precisión-sensibilidad (average precision)",
        aliases=("average_precision", "ap", "auprc"))
    reg("Log Loss", lambda y, s: skm.log_loss(y, s, labels=[0, 1]), needs="proba",
        greater_is_better=False, description="Pérdida logarítmica (menor es mejor)", bounds=(0.0, None),
        aliases=("logloss", "neg_log_loss", "cross_entropy"))
    reg("Brier", skm.brier_score_loss, needs="proba", greater_is_better=False,
        description="Error cuadrático medio de la probabilidad (menor es mejor)",
        aliases=("brier_score", "brier_score_loss"))


def list_binary_metrics() -> pd.DataFrame:
    """Tabla con las métricas disponibles para clasificación binaria.

    Returns
    -------
    pandas.DataFrame
        Una fila por métrica con su descripción, qué necesita del modelo
        (clases, puntuación o probabilidad) y si mayor es mejor.
    """
    needs = {"pred": "predicted class", "score": "score / probability", "proba": "probability"}
    return pd.DataFrame([
        {"Metric": m.name, "Description": m.description, "Uses": needs[m.needs],
         "Greater is better": m.greater_is_better,
         "Range": "unbounded" if m.bounds is None else f"[{m.bounds[0]:g}, {'inf' if m.bounds[1] is None else format(m.bounds[1], 'g')}]"}
        for m in _METRICS.values()
    ]).set_index("Metric")


def _resolve_metric(name: str) -> str:
    key = _key(name)
    if key not in _ALIASES:
        raise ValueError(
            f"Métrica desconocida: {name!r}. Disponibles: {list(_METRICS)} "
            "(ver list_binary_metrics())."
        )
    return _ALIASES[key]


_register_defaults()
_register_default_metrics()


# =========================================================================== pesos
def binary_class_weights(y, pos_label=None) -> dict:
    """Pesos de clase: 1 para la mayoritaria y ``n_mayoritaria / n_minoritaria`` para la otra.

    Parameters
    ----------
    y : array-like
        Variable respuesta con exactamente dos niveles.
    pos_label : optional
        No cambia los pesos; se acepta para validar que existe en ``y``.

    Returns
    -------
    dict
        ``{etiqueta: peso}`` con las etiquetas originales de ``y``.
    """
    counts = pd.Series(y).value_counts()
    if len(counts) != 2:
        raise ValueError(
            f"La respuesta debe tener exactamente dos niveles; tiene {len(counts)}: {list(counts.index)}."
        )
    if pos_label is not None and pos_label not in counts.index:
        raise ValueError(f"pos_label={pos_label!r} no aparece en y. Niveles: {list(counts.index)}.")
    majority, minority = counts.index[0], counts.index[1]
    return {majority: 1.0, minority: float(counts.iloc[0] / counts.iloc[1])}


# =========================================================================== resultado
@dataclass
class BinaryComparison:
    """Resultado de ``compare_binary_models``.

    Attributes
    ----------
    table : pandas.DataFrame
        Media de cada métrica en los pliegues (columnas) para cada modelo (filas),
        ordenada por ``sort``. Incluye el tiempo total de la validación cruzada.
    folds : pandas.DataFrame
        Valor de cada métrica en cada pliegue (índice ``ID``, ``Fold``).
    sort : str
        Métrica de ordenación.
    metrics : list of str
        Métricas calculadas.
    pos_label
        Etiqueta tratada como clase positiva.
    class_weights : dict or None
        Pesos usados ``{etiqueta: peso}``; ``None`` si no se han usado.
    weighting : pandas.Series
        Cómo se ha aplicado el peso en cada modelo.
    pipelines : dict
        Pipeline sin entrenar de cada modelo, para reutilizarlo.
    errors : dict
        Modelos que han fallado y el mensaje de error.
    confidence : float
        Nivel de confianza de los intervalos.
    figure : matplotlib.figure.Figure or None
        Gráfico de intervalos de confianza para ``sort``.
    """

    table: pd.DataFrame
    folds: pd.DataFrame
    sort: str
    metrics: list[str]
    pos_label: object
    class_weights: dict | None
    weighting: pd.Series
    pipelines: dict[str, Pipeline]
    errors: dict[str, str] = field(default_factory=dict)
    confidence: float = 0.95
    figure: object = None
    _fit_data: tuple = field(default=None, repr=False)

    @property
    def best_id(self) -> str:
        """Identificador del primer modelo de la tabla."""
        return self.table.index[0]

    def summary(self, metric: str | None = None) -> pd.DataFrame:
        """Media, desviación típica e intervalo de confianza de una métrica.

        Parameters
        ----------
        metric : str, optional
            Métrica (por defecto, la de ordenación).

        Returns
        -------
        pandas.DataFrame
            Columnas ``Model``, ``Mean``, ``SD``, ``Lower``, ``Upper``, ``Folds``,
            ordenadas de mejor a peor. El intervalo es
            ``media ± t(k-1) · SD / sqrt(k)`` con ``k`` pliegues, recortado al
            rango posible de la métrica (por ejemplo, [0, 1] para Recall).
        """
        metric = _resolve_metric(metric) if metric else self.sort
        if metric not in self.metrics:
            raise ValueError(f"La métrica {metric!r} no se ha calculado. Calculadas: {self.metrics}.")
        g = self.folds[metric].groupby(level="ID")
        mean, sd, k = g.mean(), g.std(ddof=1), g.count()
        tq = stats.t.ppf(0.5 + self.confidence / 2, np.maximum(k - 1, 1))
        half = tq * sd / np.sqrt(k)
        lower, upper = mean - half, mean + half
        bounds = _METRICS[metric].bounds
        if bounds is not None:
            lower, upper = lower.clip(bounds[0], bounds[1]), upper.clip(bounds[0], bounds[1])
        out = pd.DataFrame({
            "Model": self.table.loc[mean.index, "Model"], "Mean": mean, "SD": sd,
            "Lower": lower, "Upper": upper, "Folds": k,
        })
        out = out[out["Folds"] > 0]
        asc = not _METRICS[metric].greater_is_better
        return out.sort_values("Mean", ascending=asc).round(4)

    def plot(self, metric: str | None = None, ax=None, show_folds: bool = True):
        """Gráfico ordenado de la métrica con el intervalo de confianza de cada modelo.

        Parameters
        ----------
        metric : str, optional
            Métrica a representar (por defecto, la de ordenación).
        ax : matplotlib.axes.Axes, optional
            Ejes donde dibujar.
        show_folds : bool
            Dibujar también el valor de cada pliegue como puntos claros.

        Returns
        -------
        matplotlib.figure.Figure
        """
        import matplotlib.pyplot as plt

        metric = _resolve_metric(metric) if metric else self.sort
        s = self.summary(metric).iloc[::-1]  # el mejor arriba
        if ax is None:
            _, ax = plt.subplots(figsize=(8, 0.42 * len(s) + 1.6))
        ypos = np.arange(len(s))
        if show_folds:
            for y0, mid in zip(ypos, s.index):
                vals = self.folds.loc[mid, metric].dropna().values
                jitter = np.linspace(-0.12, 0.12, len(vals)) if len(vals) > 1 else [0]
                ax.scatter(vals, y0 + np.asarray(jitter), s=14, color="#9ecae1", zorder=2,
                           label="Fold value" if y0 == 0 else None)
        ax.errorbar(s["Mean"], ypos, xerr=[s["Mean"] - s["Lower"], s["Upper"] - s["Mean"]],
                    fmt="o", color="#08519c", ecolor="#3182bd", elinewidth=2, capsize=4,
                    markersize=6, zorder=3, label=f"Mean and {self.confidence:.0%} CI")
        ax.set_yticks(ypos, s["Model"])
        ax.set_xlabel(metric)
        ax.set_ylabel("Model")
        k = int(s["Folds"].max()) if len(s) else 0
        ax.set_title(f"{metric} by model ({k}-fold cross-validation, {self.confidence:.0%} CI)")
        ax.grid(axis="x", alpha=0.3)
        ax.legend(loc="lower right" if _METRICS[metric].greater_is_better else "lower left",
                  fontsize=8)
        ax.figure.tight_layout()
        return ax.figure

    def fit(self, model: str | None = None):
        """Entrena un modelo con todos los datos usados en la comparación.

        Parameters
        ----------
        model : str, optional
            Identificador del modelo (por defecto, el primero de la tabla).

        Returns
        -------
        sklearn.pipeline.Pipeline
            Pipeline entrenado (con los mismos pesos de clase). Predice las
            etiquetas codificadas: 1 = ``pos_label``, 0 = la otra clase.
        """
        model = model or self.best_id
        if model not in self.pipelines:
            raise ValueError(f"Modelo desconocido: {model!r}. Disponibles: {list(self.pipelines)}.")
        X, y01, sw = self._fit_data
        pipe = clone(self.pipelines[model])
        params = {"model__sample_weight": sw} if self.weighting.get(model) == "sample_weight" and sw is not None else {}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return pipe.fit(X, y01, **params)

    def __repr__(self) -> str:
        return repr(self.table)

    def _repr_html_(self) -> str:
        return self.table._repr_html_()


# =========================================================================== comparación
def _positive_scores(model, X, proba_only: bool):
    if hasattr(model, "predict_proba"):
        try:
            return model.predict_proba(X)[:, 1]
        except Exception:  # noqa: BLE001  (p. ej. SVC sin probability=True)
            pass
    if proba_only:
        return None
    if hasattr(model, "decision_function"):
        return np.asarray(model.decision_function(X)).ravel()
    return None


def _evaluate_fold(pipe, X, y, train, test, sw, metrics):
    Xtr, Xte = X.iloc[train], X.iloc[test]
    ytr, yte = y[train], y[test]
    params = {"model__sample_weight": sw[train]} if sw is not None else {}
    start = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = clone(pipe).fit(Xtr, ytr, **params)
        pred = np.asarray(model.predict(Xte)).astype(int)
        score = _positive_scores(model, Xte, proba_only=False)
        proba = _positive_scores(model, Xte, proba_only=True)
    elapsed = time.perf_counter() - start
    row = {}
    for name in metrics:
        spec = _METRICS[name]
        arg = {"pred": pred, "score": score, "proba": proba}[spec.needs]
        if arg is None:
            row[name] = np.nan
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                row[name] = float(spec.func(yte, arg))
            except ValueError:
                row[name] = np.nan
    row["Time (s)"] = elapsed
    return row


def compare_binary_models(
    X: pd.DataFrame,
    y,
    models: list[str] | None = None,
    exclude: list[str] | None = None,
    metrics: list[str] | None = None,
    sort: str = "Recall",
    folds: int = 5,
    seed: int | None = None,
    class_weight: bool = True,
    pos_label=None,
    preprocessor=None,
    confidence: float = 0.95,
    plot: bool = True,
    show: bool = True,
    n_jobs: int | None = None,
    errors: str = "ignore",
    verbose: bool = False,
) -> BinaryComparison:
    """Compara modelos de clasificación binaria con validación cruzada estratificada.

    Cada modelo se entrena con sus hiperparámetros por defecto y, salvo que se
    indique ``class_weight=False``, con peso 1 para la clase mayoritaria y
    ``a = n_mayoritaria / n_minoritaria`` para la minoritaria (ver
    ``list_binary_models`` para cómo se aplica en cada modelo). Los modelos
    que necesitan otro *solver* para su penalización (Lasso con ``liblinear``,
    Elastic-Net con ``saga`` y ``l1_ratio=0.5``) solo cambian lo imprescindible.
    Los modelos sin ``predict_proba`` (SVM) usan ``decision_function`` para AUC
    y PR-AUC, y dejan como NaN Log Loss y Brier.

    Parameters
    ----------
    X : pandas.DataFrame
        Predictoras de entrenamiento. Si no están preprocesadas, pasa un
        ``preprocessor`` para que se ajuste dentro de cada pliegue.
    y : array-like
        Respuesta con exactamente dos niveles.
    models : list of str, optional
        Identificadores de los modelos a entrenar (ver ``list_binary_models``).
        Por defecto, todos los disponibles.
    exclude : list of str, optional
        Modelos que se quitan de la lista.
    metrics : list of str, optional
        Métricas de la tabla (ver ``list_binary_metrics``); se admiten también
        nombres de scikit-learn como ``"roc_auc"`` o ``"balanced_accuracy"``.
        Por defecto, todas. La métrica ``sort`` se añade si no está.
    sort : str
        Métrica para ordenar la tabla y el gráfico. Por defecto ``"Recall"``.
    folds : int
        Número de pliegues de la validación cruzada estratificada (5 por defecto).
    seed : int, optional
        Semilla de los pliegues y de los modelos aleatorios.
    class_weight : bool
        Aplicar los pesos de clase descritos arriba.
    pos_label : optional
        Etiqueta de la clase positiva (la que mide Recall, Precision...). Por
        defecto, la clase minoritaria.
    preprocessor : transformer, optional
        Preprocesado que se coloca delante de cada modelo y se ajusta en cada
        pliegue (por ejemplo ``preproces_df(...).pipeline``, que se clona sin
        sus parámetros aprendidos).
    confidence : float
        Nivel de confianza de los intervalos (0.95 por defecto).
    plot : bool
        Crear el gráfico de intervalos de confianza para ``sort``.
    show : bool
        Mostrar la tabla y el gráfico (en Jupyter se ven como tabla HTML y figura).
    n_jobs : int, optional
        Pliegues que se entrenan en paralelo (``-1`` = todos los núcleos).
    errors : {"ignore", "raise"}
        ``"ignore"`` salta los modelos que fallan (quedan en ``errors``);
        ``"raise"`` detiene la ejecución.
    verbose : bool
        Imprimir el progreso modelo a modelo.

    Returns
    -------
    BinaryComparison
        Con ``table`` (medias por modelo), ``folds`` (valores por pliegue),
        ``summary()`` (media, SD e intervalo), ``plot()`` y ``fit()``.
    """
    from joblib import Parallel, delayed

    if errors not in ("ignore", "raise"):
        raise ValueError("errors debe ser 'ignore' o 'raise'.")
    if not 0 < confidence < 1:
        raise ValueError("confidence debe estar entre 0 y 1.")
    if int(folds) < 2:
        raise ValueError("folds debe ser al menos 2.")
    X = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
    y = pd.Series(y).reset_index(drop=True)
    if len(X) != len(y):
        raise ValueError(f"X tiene {len(X)} filas e y tiene {len(y)}.")
    if y.isna().any():
        raise ValueError("La respuesta tiene valores perdidos; elimínalos antes de comparar.")
    X = X.reset_index(drop=True)

    weights = binary_class_weights(y, pos_label)
    counts = y.value_counts()
    if pos_label is None:
        pos_label = counts.index[-1]  # minoritaria
    y01 = (y == pos_label).astype(int).to_numpy()
    if counts.min() < folds:
        raise ValueError(
            f"La clase menos frecuente tiene {counts.min()} casos; hacen falta al menos folds={folds}."
        )

    # modelos
    if models is None:
        ids = list(_MODELS)
    else:
        unknown = [m for m in models if m not in _MODELS]
        if unknown:
            missing_opt = [m for m in unknown if m in _OPTIONAL]
            hint = (f' {missing_opt} necesitan pip install "ml4legos[boosting]".' if missing_opt else "")
            raise ValueError(f"Modelos desconocidos: {unknown}. Disponibles: {list(_MODELS)}.{hint}")
        ids = list(dict.fromkeys(models))
    ids = [m for m in ids if m not in set(exclude or [])]
    if not ids:
        raise ValueError("La lista de modelos está vacía.")

    # métricas
    sort = _resolve_metric(sort)
    chosen = list(_METRICS) if metrics is None else [_resolve_metric(m) for m in metrics]
    chosen = list(dict.fromkeys(chosen))
    if sort not in chosen:
        chosen.insert(0, sort)

    # pesos en la codificación 0/1
    w01 = {int(lab == pos_label): w for lab, w in weights.items()}
    sw_all = np.where(y01 == 1, w01[1], w01[0])

    cv = StratifiedKFold(n_splits=int(folds), shuffle=True, random_state=seed)
    splits = list(cv.split(X, y01))

    rows, fold_rows, pipelines, failures, weighting = [], [], {}, {}, {}
    for mid in ids:
        spec = _MODELS[mid]
        est = spec.factory(seed)
        how = spec.weighting if class_weight else "none"
        if how == "class_weight":
            est.set_params(**{spec.weight_param: dict(w01)})
        elif how == "priors":
            est.set_params(priors=[0.5, 0.5])
        steps = [("model", est)]
        if preprocessor is not None:
            steps.insert(0, ("preprocessor", clone(preprocessor)))
        pipe = Pipeline(steps)
        sw = sw_all if how == "sample_weight" else None
        weighting[mid] = how

        start = time.perf_counter()
        try:
            results = Parallel(n_jobs=n_jobs)(
                delayed(_evaluate_fold)(pipe, X, y01, tr, te, sw, chosen) for tr, te in splits
            )
        except Exception as exc:  # noqa: BLE001
            if errors == "raise":
                raise
            failures[mid] = f"{type(exc).__name__}: {exc}"
            if verbose:
                print(f"[ml4legos] {spec.name} ha fallado: {exc}")
            continue
        total = time.perf_counter() - start

        per_fold = pd.DataFrame(results)
        per_fold.insert(0, "Fold", np.arange(1, len(results) + 1))
        per_fold.insert(0, "ID", mid)
        fold_rows.append(per_fold)
        row = {"ID": mid, "Model": spec.name, **per_fold[chosen].mean().to_dict(),
               "Time (s)": round(total, 2)}
        rows.append(row)
        pipelines[mid] = pipe
        if verbose:
            print(f"[ml4legos] {spec.name}: {sort} = {row[sort]:.4f} ({total:.1f} s)")

    if not rows:
        raise RuntimeError(
            "No se ha podido evaluar ningún modelo. Repite con errors='raise' para ver el fallo. "
            f"Errores: {failures}"
        )

    asc = not _METRICS[sort].greater_is_better
    table = (pd.DataFrame(rows).set_index("ID")
             .sort_values(sort, ascending=asc, na_position="last")
             .round(4))
    folds_df = pd.concat(fold_rows).set_index(["ID", "Fold"])

    result = BinaryComparison(
        table=table, folds=folds_df, sort=sort, metrics=chosen, pos_label=pos_label,
        class_weights=weights if class_weight else None,
        weighting=pd.Series(weighting, name="Class weights"), pipelines=pipelines,
        errors=failures, confidence=confidence,
        _fit_data=(X, y01, sw_all if class_weight else None),
    )

    if show:
        from .eda import _show_table

        wtxt = ", ".join(f"{k}: {v:.4g}" for k, v in weights.items())
        info = (f"Positive class: {pos_label} | "
                + (f"class weights {{{wtxt}}}" if class_weight else "no class weights")
                + f" | {folds}-fold stratified CV")
        print(info)
        _show_table(table, f"Model comparison (mean of {folds} folds), sorted by {sort}")
        if failures:
            print("\nModels that failed:")
            for k, v in failures.items():
                print(f"  {k}: {v}")
        nan_cols = [c for c in chosen if table[c].isna().any()]
        if nan_cols:
            print(f"\nNaN: the model does not provide probabilities for {nan_cols}.")
    if plot:
        import matplotlib.pyplot as plt

        result.figure = result.plot()
        if show:
            plt.show()
        plt.close(result.figure)
    return result
