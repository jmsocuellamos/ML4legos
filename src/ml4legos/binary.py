"""Entrenamiento y comparación de modelos de clasificación (binaria y multiclase).

Las funciones detectan el número de clases de la respuesta: con dos usan las
métricas binarias (``list_binary_metrics``, clase positiva = minoritaria) y con
más de dos las multiclase (``list_multiclass_metrics``, promedios *macro*), sin
pesos de clase y con Balanced Accuracy como métrica por defecto.

Dos pasos:

* ``compare_models`` entrena todos los modelos del catálogo (o los que se
  indiquen), con sus hiperparámetros por defecto, con la muestra de
  entrenamiento completa, sin pliegues, y devuelve una tabla con los modelos en
  las filas y las métricas en las columnas, ordenada por la métrica elegida
  (Recall por defecto).
* ``cv_models`` evalúa con validación cruzada estratificada (10 pliegues por
  defecto) una sola métrica, con el preprocesado ajustado dentro de cada
  pliegue, y devuelve la media, la desviación típica y el intervalo de confianza
  de cada modelo, con su gráfico.

Pesos de clase
--------------
En clasificación binaria, por defecto la categoría mayoritaria recibe peso 1 y la
minoritaria ``a = n_mayoritaria / n_minoritaria``. En multiclase no se usan
pesos (la métrica por defecto, Balanced Accuracy, ya trata igual a todas las
clases). Según el modelo, el peso se aplica así:

* ``class_weight`` (o ``class_weights`` en CatBoost) cuando el modelo lo admite.
* ``sample_weight`` en ``fit`` cuando el modelo no tiene ``class_weight``
  (Gradient Boosting, AdaBoost, XGBoost y CatBoost, cuyo ``class_weights``
  no se puede clonar con scikit-learn).
* LDA, QDA y Naive Bayes no admiten pesos: usan como probabilidades a priori
  la proporción de cada clase en la muestra de entrenamiento.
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
from sklearn.tree import DecisionTreeClassifier

__all__ = [
    "BINARY_WEIGHTING",
    "CVResult",
    "ModelComparison",
    "binary_class_weights",
    "class_weights",
    "list_multiclass_metrics",
    "register_multiclass_metric",
    "compare_models",
    "cv_models",
    "list_binary_metrics",
    "list_binary_models",
    "register_binary_metric",
    "register_binary_model",
]

BINARY_WEIGHTING = {
    "class_weight": "class_weight (1 mayoritaria, a minoritaria)",
    "sample_weight": "sample_weight en fit (1 mayoritaria, a minoritaria)",
    "priors": "probabilidades a priori = proporción de cada clase",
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
    _pen = inspect.signature(LogisticRegression).parameters.get("penalty")
    new_api = _pen is None or _pen.default == "deprecated"  # 1.10 ya no tiene penalty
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
_MULTI_METRICS: dict[str, BinaryMetricSpec] = {}
_MULTI_ALIASES: dict[str, str] = {}


def _registry(multi: bool):
    return (_MULTI_METRICS, _MULTI_ALIASES) if multi else (_METRICS, _ALIASES)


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
    _add_metric(False, name, func, needs, greater_is_better, description, aliases, bounds, overwrite)


def _add_metric(multi, name, func, needs, greater_is_better, description, aliases, bounds, overwrite):
    store, alias_map = _registry(multi)
    if needs not in ("pred", "score", "proba"):
        raise ValueError("needs debe ser 'pred', 'score' o 'proba'.")
    if name in store and not overwrite:
        raise ValueError(f"Ya existe la métrica '{name}'. Usa overwrite=True para reemplazarla.")
    store[name] = BinaryMetricSpec(name, func, needs, greater_is_better, description, bounds)
    for alias in (name, *aliases):
        alias_map[_key(alias)] = name


def register_multiclass_metric(
    name: str,
    func: Callable,
    needs: str = "pred",
    greater_is_better: bool = True,
    description: str = "",
    aliases: tuple[str, ...] = (),
    bounds: tuple | None = (0.0, 1.0),
    overwrite: bool = False,
) -> None:
    """Añade una métrica para clasificación multiclase (más de dos niveles).

    Parameters
    ----------
    name : str
        Nombre de la columna en la tabla de resultados.
    func : callable
        Función ``func(y_true, y)`` donde ``y_true`` son los códigos de clase
        ``0, ..., K-1`` (en el orden de ``classes``) e ``y`` es lo que indique
        ``needs``.
    needs : {"pred", "proba"}
        ``"pred"``: códigos de las clases predichas. ``"proba"``: matriz de
        probabilidades ``(n, K)``; si el modelo no la calcula, la métrica queda
        como NaN.
    greater_is_better : bool
        Si valores más altos indican un modelo mejor.
    description : str
        Texto que aparece en ``list_multiclass_metrics``.
    aliases : tuple of str
        Otros nombres con los que se puede pedir la métrica.
    bounds : tuple or None
        Rango posible de la métrica (para recortar los intervalos).
    overwrite : bool
        Reemplazar una métrica que ya exista con el mismo nombre.
    """
    if needs == "score":
        needs = "proba"
    _add_metric(True, name, func, needs, greater_is_better, description, aliases, bounds, overwrite)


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
    reg("Kappa", skm.cohen_kappa_score, description="Kappa de Cohen", bounds=(-1.0, 1.0), aliases=("cohen_kappa",))
    reg("AUC", skm.roc_auc_score, needs="score", description="Área bajo la curva ROC",
        aliases=("roc_auc", "auc_roc"))
    reg("PR-AUC", skm.average_precision_score, needs="score",
        description="Área bajo la curva precisión-sensibilidad (average precision)",
        aliases=("average_precision", "ap", "auprc"))
    reg("Brier", skm.brier_score_loss, needs="proba", greater_is_better=False,
        description="Error cuadrático medio de la probabilidad (menor es mejor)",
        aliases=("brier_score", "brier_score_loss"))


def _multi_confusion(y, p, k):
    cm = skm.confusion_matrix(y, p, labels=list(range(k)))
    tp = np.diag(cm).astype(float)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp
    tn = cm.sum() - tp - fp - fn
    return tn, fp, fn, tp


def _macro(num, den):
    den = np.asarray(den, dtype=float)
    return float(np.mean(np.divide(num, den, out=np.zeros_like(den), where=den > 0)))


def _k(y, p):
    return int(max(np.max(y), np.max(p) if np.ndim(p) == 1 else np.shape(p)[1] - 1)) + 1


def _m_specificity(y, p):
    tn, fp, _, _ = _multi_confusion(y, p, _k(y, p))
    return _macro(tn, tn + fp)


def _m_npv(y, p):
    tn, _, fn, _ = _multi_confusion(y, p, _k(y, p))
    return _macro(tn, tn + fn)


def _onehot(y, k):
    out = np.zeros((len(y), k))
    out[np.arange(len(y)), np.asarray(y, dtype=int)] = 1
    return out


def _m_auc(y, P):
    return skm.roc_auc_score(y, P, multi_class="ovr", average="macro", labels=list(range(P.shape[1])))


def _m_ap(y, P):
    return skm.average_precision_score(_onehot(y, P.shape[1]), P, average="macro")


def _m_brier(y, P):
    return float(np.mean(np.sum((P - _onehot(y, P.shape[1])) ** 2, axis=1)))


def _register_default_multiclass_metrics() -> None:
    def reg(name, func, needs="pred", greater=True, description="", aliases=(), bounds=(0.0, 1.0)):
        _add_metric(True, name, func, needs, greater, description, aliases, bounds, False)

    reg("Accuracy", skm.accuracy_score, description="Proporción de aciertos")
    reg("Balanced Accuracy", skm.balanced_accuracy_score,
        description="Media de la sensibilidad de cada clase (igual a Recall macro)",
        aliases=("balanced_accuracy", "bacc"))
    reg("Recall", lambda y, p: skm.recall_score(y, p, average="macro", zero_division=0),
        description="Sensibilidad media de las clases (macro)",
        aliases=("sensitivity", "recall_macro", "sensibilidad"))
    reg("Specificity", _m_specificity, description="Especificidad media de las clases (macro)",
        aliases=("especificidad", "tnr"))
    reg("Precision", lambda y, p: skm.precision_score(y, p, average="macro", zero_division=0),
        description="Precisión media de las clases (macro)", aliases=("precision_macro", "ppv"))
    reg("NPV", _m_npv, description="Valor predictivo negativo medio de las clases (macro)",
        aliases=("vpn",))
    reg("F1", lambda y, p: skm.f1_score(y, p, average="macro", zero_division=0),
        description="F1 media de las clases (macro)", aliases=("f1_macro", "f1_score"))
    reg("Kappa", skm.cohen_kappa_score, description="Kappa de Cohen", aliases=("cohen_kappa",),
        bounds=(-1.0, 1.0))
    reg("AUC", _m_auc, needs="proba", description="Área bajo la curva ROC, uno contra el resto (macro)",
        aliases=("roc_auc", "roc_auc_ovr", "auc_roc"))
    reg("PR-AUC", _m_ap, needs="proba",
        description="Área bajo la curva precisión-sensibilidad, uno contra el resto (macro)",
        aliases=("average_precision", "ap", "auprc"))
    reg("Brier", _m_brier, needs="proba", greater=False,
        description="Suma de errores cuadráticos de las probabilidades (menor es mejor)",
        aliases=("brier_score", "brier_score_loss"), bounds=(0.0, 2.0))


def _metrics_table(store) -> pd.DataFrame:
    needs = {"pred": "predicted class", "score": "score / probability", "proba": "probability"}
    return pd.DataFrame([
        {"Metric": m.name, "Description": m.description, "Uses": needs[m.needs],
         "Greater is better": m.greater_is_better,
         "Range": "unbounded" if m.bounds is None else f"[{m.bounds[0]:g}, {'inf' if m.bounds[1] is None else format(m.bounds[1], 'g')}]"}
        for m in store.values()
    ]).set_index("Metric")


def list_multiclass_metrics() -> pd.DataFrame:
    """Tabla con las métricas disponibles para clasificación multiclase.

    Las métricas por clase (Recall, Precision, F1, Specificity, NPV, AUC,
    PR-AUC) se calculan para cada clase frente al resto y se promedian sin
    ponderar (*macro*), de modo que todas las clases cuentan igual.

    Returns
    -------
    pandas.DataFrame
        Una fila por métrica con su descripción, qué necesita del modelo y si
        mayor es mejor.
    """
    return _metrics_table(_MULTI_METRICS)


def list_binary_metrics() -> pd.DataFrame:
    """Tabla con las métricas disponibles para clasificación binaria.

    Returns
    -------
    pandas.DataFrame
        Una fila por métrica con su descripción, qué necesita del modelo
        (clases, puntuación o probabilidad) y si mayor es mejor.
    """
    return _metrics_table(_METRICS)


def _resolve_metric(name: str, multi: bool = False) -> str:
    store, alias_map = _registry(multi)
    key = _key(name)
    if key not in alias_map:
        lister = "list_multiclass_metrics()" if multi else "list_binary_metrics()"
        raise ValueError(f"Métrica desconocida: {name!r}. Disponibles: {list(store)} (ver {lister}).")
    return alias_map[key]


def _spec(name: str, multi: bool) -> BinaryMetricSpec:
    return _registry(multi)[0][name]


_register_defaults()
_register_default_metrics()
_register_default_multiclass_metrics()


# =========================================================================== pesos
def class_weights(y) -> dict:
    """Pesos de clase: 1 para la clase mayoritaria y ``n_mayoritaria / n_k`` para cada clase ``k``.

    Con dos clases es el peso ``a = n_mayoritaria / n_minoritaria`` de la
    clase minoritaria; con más clases cada una pesa tanto más cuanto menos
    casos tiene, de modo que todas suman lo mismo que la mayoritaria.

    Parameters
    ----------
    y : array-like
        Variable respuesta con dos o más niveles.

    Returns
    -------
    dict
        ``{etiqueta: peso}`` con las etiquetas originales de ``y``, de la
        clase más frecuente a la menos frecuente.
    """
    counts = pd.Series(y).value_counts()
    if len(counts) < 2:
        raise ValueError("La respuesta debe tener al menos dos niveles.")
    return {lab: float(counts.iloc[0] / n) for lab, n in counts.items()}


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


# =========================================================================== utilidades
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


def _proba_matrix(model, X, k):
    if not hasattr(model, "predict_proba"):
        return None
    try:
        P = np.asarray(model.predict_proba(X))
    except Exception:  # noqa: BLE001
        return None
    if P.shape[1] != k:  # alguna clase no estaba en el entrenamiento del pliegue
        classes = list(model.classes_)
        full = np.zeros((P.shape[0], k))
        full[:, classes] = P
        P = full
    return P


def _score_model(model, X, y01, metrics, multi=False, k=2) -> dict:
    """Calcula las métricas de un modelo ya entrenado sobre (X, y01)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pred = np.asarray(model.predict(X)).astype(int)
        needs = {_spec(m, multi).needs for m in metrics}
        if multi:
            score = None
            proba = _proba_matrix(model, X, k) if needs & {"score", "proba"} else None
        else:
            score = _positive_scores(model, X, proba_only=False) if "score" in needs else None
            proba = _positive_scores(model, X, proba_only=True) if "proba" in needs else None
    row = {}
    for name in metrics:
        spec = _spec(name, multi)
        arg = {"pred": pred, "score": proba if multi else score, "proba": proba}[spec.needs]
        if arg is None:
            row[name] = np.nan
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                row[name] = float(spec.func(y01, arg))
            except ValueError:
                row[name] = np.nan
    return row


def _fit(pipe, X, y01, sw):
    params = {"model__sample_weight": sw} if sw is not None else {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return clone(pipe).fit(X, y01, **params)


def _check_numeric_X(X, preprocessor):
    if preprocessor is None:
        bad = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
        if bad or X.isna().any().any():
            raise ValueError(
                "X tiene columnas no numéricas o valores perdidos "
                f"({bad[:5] or 'perdidos'}). Pasa los datos preprocesados (preproces_df) o "
                "indica preprocessor= para que se preprocesen dentro del entrenamiento."
            )


def _prepare(X, y, pos_label, preprocessor, min_per_class=1, check_continuous=True):
    X = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
    y = pd.Series(y).reset_index(drop=True)
    if len(X) != len(y):
        raise ValueError(f"X tiene {len(X)} filas e y tiene {len(y)}.")
    if y.isna().any():
        raise ValueError("La respuesta tiene valores perdidos; elimínalos antes de entrenar.")
    if y.nunique() < 2:
        raise ValueError("La respuesta debe tener al menos dos niveles.")
    if check_continuous and pd.api.types.is_float_dtype(y) and y.nunique() > 20:
        raise ValueError(
            "La respuesta parece continua (más de 20 valores distintos): compare_models y cv_models "
            "son para clasificación. Para regresión usa compare_task_models."
        )
    X = X.reset_index(drop=True)
    _check_numeric_X(X, preprocessor)
    counts = y.value_counts()
    if counts.min() < min_per_class:
        raise ValueError(
            f"La clase menos frecuente tiene {counts.min()} casos; hacen falta al menos {min_per_class}."
        )
    weights = class_weights(y)
    if len(counts) == 2:
        binary_class_weights(y, pos_label)  # valida pos_label
        if pos_label is None:
            pos_label = counts.index[-1]  # minoritaria
        y01 = (y == pos_label).astype(int).to_numpy()
        classes = [lab for lab in counts.index if lab != pos_label] + [pos_label]
    else:
        if pos_label is not None:
            raise ValueError("pos_label solo tiene sentido con dos clases.")
        cat = y.astype("category")
        classes = list(cat.cat.categories)
        y01 = cat.cat.codes.to_numpy().astype(int)
    w01 = {classes.index(lab): w for lab, w in weights.items()}
    sw_all = np.array([w01[c] for c in y01])
    classes = [c.item() if isinstance(c, np.generic) else c for c in classes]
    if isinstance(pos_label, np.generic):
        pos_label = pos_label.item()
    return X, y01, pos_label, weights, w01, sw_all, classes


def _model_ids(models, exclude=None, registry=None) -> list[str]:
    _MODELS_, _OPTIONAL_ = registry or (_MODELS, _OPTIONAL)
    if isinstance(models, (ModelComparison, CVResult)):
        models = list(models.table.index)
    if models is None:
        ids = list(_MODELS_)
    else:
        if isinstance(models, str):
            models = [models]
        unknown = [m for m in models if m not in _MODELS_]
        if unknown:
            missing_opt = [m for m in unknown if m in _OPTIONAL_]
            hint = (f' {missing_opt} necesitan pip install "ml4legos[boosting]".' if missing_opt else "")
            raise ValueError(f"Modelos desconocidos: {unknown}. Disponibles: {list(_MODELS_)}.{hint}")
        ids = list(dict.fromkeys(models))
    ids = [m for m in ids if m not in set(exclude or [])]
    if not ids:
        raise ValueError("La lista de modelos está vacía.")
    return ids


def _pipeline(mid, seed, class_weight, w01, preprocessor):
    spec = _MODELS[mid]
    est = spec.factory(seed)
    how = spec.weighting if class_weight else "none"
    if how == "class_weight":
        est.set_params(**{spec.weight_param: dict(w01)})
    if len(w01) > 2 and getattr(est, "solver", None) == "liblinear":
        est.set_params(solver="saga")  # liblinear no admite más de dos clases
    # "priors": LDA, QDA y Naive Bayes usan por defecto la proporción de cada clase.
    steps = [("model", est)]
    if preprocessor is not None:
        steps.insert(0, ("preprocessor", clone(preprocessor)))
    return Pipeline(steps), how


def _defaults(multi, class_weight, chosen_metric):
    """Pesos y métrica por defecto según el número de clases."""
    if multi:
        if class_weight:
            raise ValueError(
                "En clasificación multiclase no se usan pesos de clase: la métrica por defecto, "
                "Balanced Accuracy, ya da el mismo peso a todas las clases. Quita class_weight=True."
            )
        return False, chosen_metric or "Balanced Accuracy"
    return (True if class_weight is None else bool(class_weight)), chosen_metric or "Recall"


def _is_regression(y: pd.Series, task: str | None) -> bool:
    if task is not None:
        if task not in ("classification", "regression"):
            raise ValueError("task debe ser 'classification', 'regression' o None (automático).")
        return task == "regression"
    if isinstance(y.dtype, pd.CategoricalDtype) or pd.api.types.is_bool_dtype(y):
        return False
    return pd.api.types.is_numeric_dtype(y) and y.nunique() > 20


@dataclass
class _Ctx:
    """Todo lo que depende del tipo de problema (binaria, multiclase o regresión)."""

    kind: str
    X: pd.DataFrame
    y: np.ndarray
    classes: list
    pos_label: object = None
    weights: dict | None = None
    w01: dict | None = None
    sw_all: np.ndarray | None = None
    class_weight: bool = False

    @property
    def multi(self):
        return self.kind == "multiclass"

    @property
    def store(self):
        if self.kind == "regression":
            from .regression import _REG_METRICS
            return _REG_METRICS
        return _registry(self.multi)[0]

    def resolve(self, name):
        if self.kind == "regression":
            from .regression import resolve_metric
            return resolve_metric(name)
        return _resolve_metric(name, self.multi)

    def spec(self, name):
        return self.store[name]

    def default_metric(self):
        return {"binary": "Recall", "multiclass": "Balanced Accuracy", "regression": "SMAPE"}[self.kind]

    def models(self):
        if self.kind == "regression":
            from .regression import _OPTIONAL as opt, _REG_MODELS
            return _REG_MODELS, opt
        return _MODELS, _OPTIONAL

    def pipeline(self, mid, seed, preprocessor):
        if self.kind == "regression":
            steps = [("model", self.models()[0][mid].factory(seed))]
            if preprocessor is not None:
                steps.insert(0, ("preprocessor", clone(preprocessor)))
            return Pipeline(steps), "none"
        return _pipeline(mid, seed, self.class_weight, self.w01, preprocessor)

    def score(self, model, X, y, metrics):
        if self.kind == "regression":
            from .regression import score
            return score(model, X, y, metrics)
        return _score_model(model, X, y, metrics, self.multi, len(self.classes))

    def splitter(self, folds, seed):
        from sklearn.model_selection import KFold

        cls = KFold if self.kind == "regression" else StratifiedKFold
        return list(cls(n_splits=folds, shuffle=True, random_state=seed).split(self.X, self.y))

    def header(self, metric, extra):
        print(f"Metric: {metric}")
        if self.kind == "regression":
            print(f"Regression (n = {len(self.y)}) | {extra}")
        else:
            _header(self.pos_label, self.weights, self.class_weight, extra, self.classes)


def _context(X, y, task, pos_label, preprocessor, class_weight, min_per_class=1) -> _Ctx:
    ys = pd.Series(y).reset_index(drop=True)
    if _is_regression(ys, task):
        Xd = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        if len(Xd) != len(ys):
            raise ValueError(f"X tiene {len(Xd)} filas e y tiene {len(ys)}.")
        if ys.isna().any():
            raise ValueError("La respuesta tiene valores perdidos; elimínalos antes de entrenar.")
        if not pd.api.types.is_numeric_dtype(ys):
            raise ValueError("En regresión la respuesta debe ser numérica.")
        if class_weight:
            raise ValueError("En regresión no hay pesos de clase. Quita class_weight=True.")
        if pos_label is not None:
            raise ValueError("pos_label solo tiene sentido en clasificación binaria.")
        Xd = Xd.reset_index(drop=True)
        _check_numeric_X(Xd, preprocessor)
        return _Ctx("regression", Xd, ys.to_numpy(dtype=float), [])
    if task == "classification" and pd.api.types.is_float_dtype(ys) and ys.nunique() > 20:
        pass  # el usuario fuerza clasificación
    Xp, y01, pos_label, weights, w01, sw_all, classes = _prepare(
        X, ys, pos_label, preprocessor, min_per_class, check_continuous=False)
    kind = "multiclass" if len(classes) > 2 else "binary"
    cw, _ = _defaults(kind == "multiclass", class_weight, "x")
    return _Ctx(kind, Xp, y01, classes, pos_label, weights, w01, sw_all, cw)


def _header(pos_label, weights, class_weight, extra, classes=None):
    wtxt = ", ".join(f"{k}: {v:.4g}" for k, v in weights.items())
    first = (f"Positive class: {pos_label}" if classes is None or len(classes) == 2
             else f"{len(classes)} classes (macro averages)")
    print(f"{first} | "
          + (f"class weights {{{wtxt}}}" if class_weight else "no class weights") + f" | {extra}")


def _report_failures(failures):
    if failures:
        print("\nModels that failed:")
        for k, v in failures.items():
            print(f"  {k}: {v}")


# =========================================================================== compare_models
@dataclass
class ModelComparison:
    """Resultado de ``compare_models``.

    Attributes
    ----------
    table : pandas.DataFrame
        Métricas de cada modelo (filas) calculadas sobre la muestra de
        entrenamiento, ordenadas por ``sort``, con el tiempo de entrenamiento.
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
    models : dict
        Pipelines entrenados con toda la muestra, por identificador. Predicen
        códigos de clase: con dos clases 1 = ``pos_label`` y 0 = la otra; con
        más, la posición de la clase en ``classes``.
    errors : dict
        Modelos que han fallado y el mensaje de error.
    classes : list
        Etiquetas originales en el orden de los códigos que predicen los modelos.
    """

    table: pd.DataFrame
    sort: str
    metrics: list[str]
    pos_label: object
    class_weights: dict | None
    weighting: pd.Series
    models: dict[str, Pipeline]
    errors: dict[str, str] = field(default_factory=dict)
    classes: list = field(default_factory=list)
    task: str = "binary"

    def top(self, n: int = 5) -> list[str]:
        """Identificadores de los ``n`` primeros modelos de la tabla (para ``cv_models``)."""
        return list(self.table.index[:n])

    def __repr__(self) -> str:
        return repr(self.table)

    def _repr_html_(self) -> str:
        return self.table._repr_html_()


def compare_models(
    X: pd.DataFrame,
    y,
    models: list[str] | None = None,
    exclude: list[str] | None = None,
    sort: str | None = None,
    metrics: list[str] | None = None,
    seed: int | None = 42,
    class_weight: bool | None = None,
    pos_label=None,
    preprocessor=None,
    task: str | None = None,
    show: bool = True,
    errors: str = "ignore",
    verbose: bool = False,
) -> ModelComparison:
    """Entrena los modelos de clasificación o regresión con toda la muestra de entrenamiento.

    Comparación inicial, sin pliegues: cada modelo se entrena con sus
    hiperparámetros por defecto con ``X`` e ``y`` completos (por ejemplo, el
    80 % de entrenamiento de ``split_sample``) y las métricas se calculan sobre
    esa misma muestra. Son medidas de ajuste, optimistas en los modelos que se
    adaptan mucho a los datos (árboles, vecinos...); para estimar el
    comportamiento con datos nuevos usa después ``cv_models``.

    Con dos clases, salvo ``class_weight=False``, la mayoritaria recibe peso 1 y
    la minoritaria ``a = n_mayoritaria / n_minoritaria`` (ver
    ``list_binary_models`` para cómo se aplica en cada modelo), se usan las
    métricas de ``list_binary_metrics`` y se ordena por Recall.

    Con más de dos clases no se usan pesos, se usan las métricas de
    ``list_multiclass_metrics`` (promedios *macro*) y se ordena por Balanced
    Accuracy, que da el mismo peso a todas las clases.

    En regresión (respuesta numérica continua) se usan los modelos de
    ``list_regression_models`` y las métricas de ``list_regression_metrics``,
    y se ordena por SMAPE.

    Parameters
    ----------
    X : pandas.DataFrame
        Predictoras de entrenamiento, ya preprocesadas (``preproces_df``) o sin
        preprocesar si se indica ``preprocessor``.
    y : array-like
        Respuesta con dos o más niveles.
    models : list of str, optional
        Identificadores de los modelos a entrenar (ver ``list_binary_models``).
        Por defecto, todos los disponibles.
    exclude : list of str, optional
        Modelos que se quitan de la lista.
    sort : str
        Métrica para ordenar la tabla (ver ``list_binary_metrics`` o
        ``list_multiclass_metrics`` o ``list_regression_metrics``). Por defecto
        ``"Recall"`` con dos clases, ``"Balanced Accuracy"`` con más de dos y
        ``"SMAPE"`` en regresión. Se admiten
        nombres de scikit-learn como ``"roc_auc"``.
    metrics : list of str, optional
        Métricas que aparecen en la tabla. Por defecto, todas.
    seed : int, default 42
        Semilla de los modelos aleatorios.
    class_weight : bool, optional
        Solo con dos clases: aplicar los pesos de clase (por defecto sí). En
        clasificación multiclase no se usan pesos: la métrica por defecto,
        Balanced Accuracy, ya da el mismo peso a todas las clases.
    pos_label : optional
        Solo con dos clases: etiqueta de la clase positiva (la que miden
        Recall, Precision...). Por defecto, la clase minoritaria.
    preprocessor : transformer, optional
        Preprocesado que se coloca delante de cada modelo (por ejemplo
        ``preproces_df(...).pipeline``; se clona sin lo aprendido).
    task : {"classification", "regression"}, optional
        Tipo de problema. Por defecto se deduce de ``y``: regresión si es
        numérica con más de 20 valores distintos; clasificación si es factor,
        texto, booleana o numérica con pocos valores.
    show : bool
        Mostrar la tabla (en Jupyter, como tabla HTML).
    errors : {"ignore", "raise"}
        ``"ignore"`` salta los modelos que fallan (quedan en ``errors``);
        ``"raise"`` detiene la ejecución.
    verbose : bool
        Imprimir el progreso modelo a modelo.

    Returns
    -------
    ModelComparison
        Con ``table`` (métricas por modelo), ``models`` (pipelines entrenados) y
        ``top(n)``.
    """
    if errors not in ("ignore", "raise"):
        raise ValueError("errors debe ser 'ignore' o 'raise'.")
    ctx = _context(X, y, task, pos_label, preprocessor, class_weight)
    X, y01 = ctx.X, ctx.y
    registry = ctx.models()
    ids = _model_ids(models, exclude, registry)
    sort = ctx.resolve(sort or ctx.default_metric())
    chosen = list(ctx.store) if metrics is None else [ctx.resolve(m) for m in metrics]
    chosen = list(dict.fromkeys(chosen))
    if sort not in chosen:
        chosen.insert(0, sort)

    rows, fitted, failures, weighting = [], {}, {}, {}
    for mid in ids:
        pipe, how = ctx.pipeline(mid, seed, preprocessor)
        weighting[mid] = how
        start = time.perf_counter()
        try:
            model = _fit(pipe, X, y01, ctx.sw_all if how == "sample_weight" else None)
            row = ctx.score(model, X, y01, chosen)
        except Exception as exc:  # noqa: BLE001
            if errors == "raise":
                raise
            failures[mid] = f"{type(exc).__name__}: {exc}"
            continue
        row = {"ID": mid, "Model": registry[0][mid].name, **row,
               "Time (s)": round(time.perf_counter() - start, 2)}
        rows.append(row)
        fitted[mid] = model
        if verbose:
            print(f"[ml4legos] {registry[0][mid].name}: {sort} = {row[sort]:.4f}")
    if not rows:
        raise RuntimeError(f"No se ha podido entrenar ningún modelo. Errores: {failures}")

    asc = not ctx.spec(sort).greater_is_better
    table = (pd.DataFrame(rows).set_index("ID")
             .sort_values(sort, ascending=asc, na_position="last").round(4))
    result = ModelComparison(
        table=table, sort=sort, metrics=chosen, pos_label=ctx.pos_label,
        class_weights=ctx.weights if ctx.class_weight else None,
        weighting=pd.Series(weighting, name="Class weights"), models=fitted, errors=failures,
        classes=ctx.classes, task=ctx.kind,
    )
    if show:
        from .eda import _show_table

        ctx.header(sort, f"training sample (n = {len(y01)}), no folds")
        _show_table(table, f"Model comparison on the training sample, sorted by {sort}")
        _report_failures(failures)
        nan_cols = [c for c in chosen if table[c].isna().any()]
        if nan_cols:
            why = ("not defined for these values" if ctx.kind == "regression"
                   else "the model does not provide probabilities")
            print(f"\nNaN ({why}): {nan_cols}.")
    return result


# =========================================================================== cv_models
@dataclass
class CVResult:
    """Resultado de ``cv_models``.

    Attributes
    ----------
    table : pandas.DataFrame
        Para cada modelo: ``Model``, ``Mean``, ``SD``, ``Lower``, ``Upper``,
        ``Folds`` y ``Time (s)``, ordenada de mejor a peor.
    folds : pandas.DataFrame
        Valor de la métrica en cada pliegue (modelos en filas, pliegues en columnas).
    metric : str
        Métrica evaluada.
    confidence : float
        Nivel de confianza de los intervalos.
    pos_label
        Etiqueta tratada como clase positiva.
    class_weights : dict or None
        Pesos usados ``{etiqueta: peso}``; ``None`` si no se han usado.
    weighting : pandas.Series
        Cómo se ha aplicado el peso en cada modelo.
    errors : dict
        Modelos que han fallado y el mensaje de error.
    figure : matplotlib.figure.Figure or None
        Gráfico de intervalos de confianza.
    classes : list
        Etiquetas originales en el orden de los códigos de clase.
    """

    table: pd.DataFrame
    folds: pd.DataFrame
    metric: str
    confidence: float
    pos_label: object
    class_weights: dict | None
    weighting: pd.Series
    errors: dict[str, str] = field(default_factory=dict)
    figure: object = None
    classes: list = field(default_factory=list)
    task: str = "binary"

    def plot(self, ax=None, show_folds: bool = True):
        """Gráfico ordenado de la métrica con el intervalo de confianza de cada modelo.

        Parameters
        ----------
        ax : matplotlib.axes.Axes, optional
            Ejes donde dibujar.
        show_folds : bool
            Dibujar también el valor de cada pliegue como puntos claros.

        Returns
        -------
        matplotlib.figure.Figure
        """
        import matplotlib.pyplot as plt

        s = self.table.dropna(subset=["Mean"]).iloc[::-1]  # el mejor arriba
        if ax is None:
            _, ax = plt.subplots(figsize=(8, 0.42 * len(s) + 1.6))
        ypos = np.arange(len(s))
        if show_folds:
            for y0, mid in zip(ypos, s.index):
                vals = self.folds.loc[mid].dropna().values
                jitter = np.linspace(-0.15, 0.15, len(vals)) if len(vals) > 1 else [0]
                ax.scatter(vals, y0 + np.asarray(jitter), s=14, color="#9ecae1", zorder=2,
                           label="Fold value" if y0 == 0 else None)
        ax.errorbar(s["Mean"], ypos, xerr=[s["Mean"] - s["Lower"], s["Upper"] - s["Mean"]],
                    fmt="o", color="#08519c", ecolor="#3182bd", elinewidth=2, capsize=4,
                    markersize=6, zorder=3, label=f"Mean and {self.confidence:.0%} CI")
        ax.set_yticks(ypos, s["Model"])
        ax.set_xlabel(self.metric)
        ax.set_ylabel("Model")
        k = self.folds.shape[1]
        ax.set_title(f"{self.metric} by model ({k}-fold cross-validation, {self.confidence:.0%} CI)")
        ax.grid(axis="x", alpha=0.3)
        greater = _Ctx(self.task, None, None, self.classes).spec(self.metric).greater_is_better
        ax.legend(loc="lower right" if greater else "lower left",
                  fontsize=8)
        ax.figure.tight_layout()
        return ax.figure

    def __repr__(self) -> str:
        return repr(self.table)

    def _repr_html_(self) -> str:
        return self.table._repr_html_()


def _cv_fold(pipe, X, y01, train, test, sw, metric, ctx):
    model = _fit(pipe, X.iloc[train], y01[train], None if sw is None else sw[train])
    return ctx.score(model, X.iloc[test], y01[test], [metric])[metric]


def cv_models(
    X: pd.DataFrame,
    y,
    models=None,
    metric: str | None = None,
    folds: int = 10,
    seed: int | None = 42,
    preprocessor=None,
    class_weight: bool | None = None,
    pos_label=None,
    confidence: float = 0.95,
    task: str | None = None,
    plot: bool = True,
    show: bool = True,
    n_jobs: int | None = None,
    errors: str = "ignore",
    verbose: bool = False,
) -> CVResult:
    """Validación cruzada de los modelos para una métrica.

    En clasificación los pliegues son estratificados; en regresión, aleatorios
    (``KFold`` con barajado). La métrica por defecto es Recall en binaria,
    Balanced Accuracy en multiclase y SMAPE en regresión.

    Cada modelo se entrena ``folds`` veces con sus hiperparámetros por defecto
    y los mismos pesos de clase que en ``compare_models``, y se evalúa solo la
    métrica indicada en el pliegue que queda fuera. Si se indica
    ``preprocessor``, el preprocesado se ajusta dentro de cada pliegue solo con
    los datos de entrenamiento del pliegue, sin fuga de información.

    Para cada modelo se calcula la media, la desviación típica y el intervalo
    de confianza ``media ± t(k-1) · SD / sqrt(k)`` con los ``k`` valores de los
    pliegues, recortado al rango de la métrica.

    Parameters
    ----------
    X : pandas.DataFrame
        Predictoras de entrenamiento sin preprocesar (con ``preprocessor``) o ya
        preprocesadas.
    y : array-like
        Respuesta con dos o más niveles.
    models : list or ModelComparison, optional
        Modelos a evaluar: una lista de identificadores del catálogo y/o de
        modelos ya configurados (``TrainedModel`` de ``model_train`` o
        ``model_ensemble``, que conservan su propio preprocesado y
        hiperparámetros), o el resultado de ``compare_models`` (se usan sus
        modelos). Por defecto, todos los del catálogo.
    metric : str
        Métrica a evaluar (ver ``list_binary_metrics`` o
        ``list_multiclass_metrics`` o ``list_regression_metrics``). Por defecto
        ``"Recall"`` con dos clases, ``"Balanced Accuracy"`` con más de dos y
        ``"SMAPE"`` en regresión.
    folds : int
        Número de pliegues (10 por defecto).
    seed : int, default 42
        Semilla de los pliegues y de los modelos aleatorios.
    preprocessor : transformer, optional
        Preprocesado que se ajusta dentro de cada pliegue, por ejemplo
        ``preproces_df(...).pipeline`` (se clona sin lo aprendido).
    class_weight : bool, optional
        Solo con dos clases: aplicar los pesos de clase (por defecto sí). En
        clasificación multiclase no se usan pesos: la métrica por defecto,
        Balanced Accuracy, ya da el mismo peso a todas las clases.
    pos_label : optional
        Solo con dos clases: etiqueta de la clase positiva. Por defecto, la
        minoritaria.
    confidence : float
        Nivel de confianza de los intervalos (0.95 por defecto).
    task : {"classification", "regression"}, optional
        Tipo de problema. Por defecto se deduce de ``y``: regresión si es
        numérica con más de 20 valores distintos; clasificación si es factor,
        texto, booleana o numérica con pocos valores.
    plot : bool
        Crear el gráfico de intervalos de confianza.
    show : bool
        Mostrar la tabla y el gráfico.
    n_jobs : int, optional
        Pliegues que se entrenan en paralelo (``-1`` = todos los núcleos).
    errors : {"ignore", "raise"}
        ``"ignore"`` salta los modelos que fallan (quedan en ``errors``);
        ``"raise"`` detiene la ejecución.
    verbose : bool
        Imprimir el progreso modelo a modelo.

    Returns
    -------
    CVResult
        Con ``table`` (media, SD e intervalo por modelo), ``folds`` (valor de
        cada pliegue), ``figure`` y ``plot()``.
    """
    from joblib import Parallel, delayed

    if errors not in ("ignore", "raise"):
        raise ValueError("errors debe ser 'ignore' o 'raise'.")
    if not 0 < confidence < 1:
        raise ValueError("confidence debe estar entre 0 y 1.")
    if int(folds) < 2:
        raise ValueError("folds debe ser al menos 2.")
    folds = int(folds)
    own_prep = isinstance(models, (list, tuple)) and len(models) > 0 and all(
        getattr(m, "has_preprocessor", False) for m in models)
    ctx = _context(X, y, task, pos_label, preprocessor if preprocessor is not None or not own_prep else True,
                   class_weight, folds)
    X, y01 = ctx.X, ctx.y
    registry = ctx.models()
    # Modelos ya configurados (TrainedModel de model_train o model_ensemble).
    objects = {}
    if isinstance(models, (list, tuple)):
        plain = []
        for m in models:
            if hasattr(m, "unfitted") and hasattr(m, "task"):
                if m.task != ctx.kind:
                    raise ValueError(f"{m.name} se entrenó para un problema {m.task}; estos datos son {ctx.kind}.")
                key = m.id if m.id not in objects else f"{m.id}_{len(objects) + 1}"
                objects[key] = m
                plain.append(key)
            else:
                plain.append(m)
        catalog_ids = [i for i in plain if i not in objects]
        if catalog_ids:
            _model_ids(catalog_ids, None, registry)  # comprueba que existen
        ids = list(dict.fromkeys(plain))
    else:
        ids = _model_ids(models, None, registry)
    names = {i: (objects[i].name if i in objects else registry[0][i].name) for i in ids}
    metric = ctx.resolve(metric or ctx.default_metric())
    spec_m = ctx.spec(metric)
    splits = ctx.splitter(folds, seed)

    fold_values, times, failures, weighting = {}, {}, {}, {}
    for mid in ids:
        if mid in objects:
            pipe, how = objects[mid].unfitted(), objects[mid].weighting
        else:
            pipe, how = ctx.pipeline(mid, seed, preprocessor)
        weighting[mid] = how
        sw = ctx.sw_all if how == "sample_weight" else None
        start = time.perf_counter()
        try:
            vals = Parallel(n_jobs=n_jobs)(
                delayed(_cv_fold)(pipe, X, y01, tr, te, sw, metric, ctx) for tr, te in splits
            )
        except Exception as exc:  # noqa: BLE001
            if errors == "raise":
                raise
            failures[mid] = f"{type(exc).__name__}: {exc}"
            continue
        fold_values[mid] = vals
        times[mid] = round(time.perf_counter() - start, 2)
        if verbose:
            print(f"[ml4legos] {names[mid]}: {metric} = {np.nanmean(vals):.4f}")
    if not fold_values:
        raise RuntimeError(f"No se ha podido evaluar ningún modelo. Errores: {failures}")

    folds_df = pd.DataFrame(fold_values, index=[f"Fold {i}" for i in range(1, folds + 1)]).T
    folds_df.index.name = "ID"
    mean, sd, k = folds_df.mean(axis=1), folds_df.std(axis=1, ddof=1), folds_df.count(axis=1)
    tq = stats.t.ppf(0.5 + confidence / 2, np.maximum(k - 1, 1))
    half = tq * sd / np.sqrt(k)
    lower, upper = mean - half, mean + half
    if spec_m.bounds is not None:
        lower, upper = lower.clip(*spec_m.bounds), upper.clip(*spec_m.bounds)
    table = pd.DataFrame({
        "Model": [names[m] for m in folds_df.index], "Mean": mean, "SD": sd,
        "Lower": lower, "Upper": upper, "Folds": k, "Time (s)": pd.Series(times),
    })
    table.index.name = "ID"
    table = table.sort_values("Mean", ascending=not spec_m.greater_is_better,
                              na_position="last").round(4)
    folds_df = folds_df.loc[table.index].round(4)

    result = CVResult(
        table=table, folds=folds_df, metric=metric, confidence=confidence, pos_label=ctx.pos_label,
        class_weights=ctx.weights if ctx.class_weight else None,
        weighting=pd.Series(weighting, name="Class weights"), errors=failures, classes=ctx.classes,
        task=ctx.kind,
    )
    if show:
        from .eda import _show_table

        prep = "preprocessing fitted in each fold" if preprocessor is not None or own_prep else "no preprocessing step"
        cvname = f"{folds}-fold CV" if ctx.kind == "regression" else f"{folds}-fold stratified CV"
        ctx.header(metric, f"{cvname}, {prep}")
        _show_table(table, f"{metric}: mean, SD and {confidence:.0%} CI over {folds} folds")
        _report_failures(failures)
        if table["Mean"].isna().any():
            why = ("not defined for these values" if ctx.kind == "regression"
                   else "the model does not provide probabilities")
            print(f"\nNaN ({why}): {metric}.")
    if plot:
        import matplotlib.pyplot as plt

        result.figure = result.plot()
        if show:
            plt.show()
        plt.close(result.figure)
    return result
