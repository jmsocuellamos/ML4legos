"""Predicción con un modelo entrenado y evaluación sobre la muestra de test.

* ``predict_model`` predice un conjunto de datos nuevo (la muestra de test o el
  perfil de una o varias observaciones nuevas) con un modelo de ``model_train``,
  ``model_ensemble`` u ``optimize_model``. Si se da la respuesta observada,
  compara las métricas de entrenamiento y de test.
* ``evaluate_predict`` evalúa el modelo en entrenamiento y test: comparación de
  métricas y, en clasificación, informe de clasificación, curva ROC (binaria),
  curva de aprendizaje y curva de sensibilidad y especificidad según el umbral
  (binaria). En regresión, solo la comparación de métricas.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .binary import _Ctx, _fit, _positive_scores
from .training import TrainedModel

__all__ = ["EvaluationReport", "PredictionResult", "evaluate_predict", "predict_model"]

_TRAIN, _TEST = "#9ecae1", "#08519c"  # tonos azules: entrenamiento claro, test oscuro


# =========================================================================== utilidades
def _as_model(model) -> TrainedModel:
    """Acepta un TrainedModel o el resultado de optimize_model."""
    if isinstance(model, TrainedModel):
        return model
    if hasattr(model, "model") and isinstance(model.model, TrainedModel):
        return model.model  # OptimizationResult
    raise ValueError("model debe ser el resultado de model_train, model_ensemble u optimize_model.")


def _as_frame(model: TrainedModel, X) -> pd.DataFrame:
    if isinstance(X, dict):
        X = pd.DataFrame([X])
    elif isinstance(X, pd.Series):
        X = X.to_frame().T
    elif not isinstance(X, pd.DataFrame):
        X = pd.DataFrame(X)
    cols = getattr(model.pipeline, "feature_names_in_", None)
    if cols is not None:
        missing = [c for c in cols if c not in X.columns]
        if missing:
            raise ValueError(f"Faltan columnas que el modelo usó al entrenar: {missing}.")
        X = X[list(cols)]
    return X


def _ctx(model: TrainedModel, X, y_enc) -> _Ctx:
    return _Ctx(model.task, X, y_enc, list(model.classes), model.pos_label,
                model.class_weights or {}, model._w01, None, bool(model.class_weights))


def _encode(model: TrainedModel, y) -> np.ndarray:
    y = pd.Series(y).reset_index(drop=True)
    if y.isna().any():
        raise ValueError("La respuesta tiene valores perdidos.")
    if model.task == "regression":
        return y.to_numpy(dtype=float)
    pos = {lab: i for i, lab in enumerate(model.classes)}
    unknown = sorted({str(v) for v in y.unique() if v not in pos})
    if unknown:
        raise ValueError(f"Etiquetas que el modelo no conoce: {unknown}. Clases del modelo: {list(model.classes)}.")
    return y.map(pos).to_numpy(dtype=int)


class _Thresholded:
    """Clasificador binario que predice la clase positiva si su probabilidad >= umbral."""

    def __init__(self, pipe, threshold):
        self.pipe, self.threshold = pipe, threshold
        self.classes_ = getattr(pipe, "classes_", np.array([0, 1]))
        self.n_features_in_ = getattr(pipe[-1], "n_features_in_", None)

    def __getitem__(self, i):
        return self.pipe[i]

    def predict(self, X):
        return (self.pipe.predict_proba(X)[:, 1] >= self.threshold).astype(int)

    def predict_proba(self, X):
        return self.pipe.predict_proba(X)

    def decision_function(self, X):
        return self.pipe.decision_function(X)


def _predictor(model: TrainedModel, threshold):
    if threshold is None:
        return model.pipeline
    if model.task != "binary":
        raise ValueError("threshold solo se usa en clasificación binaria.")
    if not 0 < threshold < 1:
        raise ValueError("threshold debe estar entre 0 y 1.")
    if not hasattr(model.pipeline, "predict_proba"):
        raise ValueError(f"{model.name} no calcula probabilidades: no se puede cambiar el umbral.")
    return _Thresholded(model.pipeline, threshold)


def _metric_names(model: TrainedModel):
    from .regression import _REG_METRICS
    from .binary import _registry

    if model.task == "regression":
        return list(_REG_METRICS)
    return list(_registry(model.task == "multiclass")[0])


def _train_row(model: TrainedModel) -> pd.Series:
    """Métricas de entrenamiento guardadas en el modelo (en las combinaciones, la última fila)."""
    m = model.metrics
    row = m.loc[model.id] if model.id in m.index else m.iloc[-1]
    if isinstance(row, pd.DataFrame):
        row = row.iloc[-1]
    return row.drop(labels=["Model", "Time (s)"], errors="ignore").astype(float)


def _compare(train: pd.Series, test: pd.Series) -> pd.DataFrame:
    cols = [c for c in test.index if c in train.index]
    t = pd.DataFrame([train[cols], test[cols]], index=["Train", "Test"])
    t.loc["Difference (Test - Train)"] = t.loc["Test"] - t.loc["Train"]
    t.index.name = "Sample"
    return t.astype(float).round(4)


def _header(model, extra, n):
    if model.task == "regression":
        print("Metric: all available")
        print(f"Regression | {extra}")
        return
    _ctx(model, None, np.zeros(n)).header("all available", extra)


# =========================================================================== predict_model
@dataclass
class PredictionResult:
    """Resultado de ``predict_model``.

    Attributes
    ----------
    predictions : pandas.DataFrame
        Una fila por observación: la predicción (``Prediction``), en
        clasificación la probabilidad de cada clase (``Prob <clase>``) si el
        modelo la calcula y, si se dio ``y``, el valor observado (``Observed``).
    metrics : pandas.DataFrame or None
        Si se dio ``y``: métricas en entrenamiento y en los datos nuevos y su
        diferencia (Test - Train).
    model : TrainedModel
        Modelo usado.
    threshold : float or None
        Umbral de la clase positiva (clasificación binaria), si se indicó.
    """

    predictions: pd.DataFrame
    metrics: pd.DataFrame | None
    model: TrainedModel
    threshold: float | None = None

    def __repr__(self) -> str:
        return f"PredictionResult({self.model.name!r}, n={len(self.predictions)})"


def predict_model(
    model,
    X,
    y=None,
    threshold: float | None = None,
    X_train=None,
    y_train=None,
    show: bool = True,
    show_rows: int = 10,
) -> PredictionResult:
    """Predice un conjunto de datos nuevo con un modelo entrenado.

    Sirve para la muestra de test (con ``y``, compara sus métricas con las de
    entrenamiento) y para el perfil de una o varias observaciones nuevas (sin
    ``y``, solo las predicciones).

    Parameters
    ----------
    model : TrainedModel or OptimizationResult
        Modelo de ``model_train`` (básico), ``optimize_model`` (optimizado) o
        ``model_ensemble`` (combinación).
    X : pandas.DataFrame, pandas.Series or dict
        Predictoras de los datos nuevos, con las mismas columnas que en el
        entrenamiento (sin preprocesar si el modelo lleva su preprocesado). Un
        ``dict`` o una ``Series`` es el perfil de una observación.
    y : array-like, optional
        Respuesta observada (por ejemplo, la de test). Si se da, se calculan las
        métricas y se comparan con las de entrenamiento.
    threshold : float, optional
        Solo clasificación binaria: umbral de probabilidad para predecir la clase
        positiva (por defecto, la predicción del modelo, que equivale a 0.5 en los
        modelos con probabilidades). Se puede elegir con ``evaluate_predict``.
    X_train, y_train : optional
        Muestra de entrenamiento. Solo hace falta con ``threshold``, para
        calcular las métricas de entrenamiento con el mismo umbral (sin ellas,
        la fila Train es la del modelo con su umbral por defecto).
    show : bool
        Mostrar las tablas.
    show_rows : int
        Filas de predicciones que se muestran.

    Returns
    -------
    PredictionResult
        Con ``predictions`` y, si se dio ``y``, ``metrics`` (Train, Test y diferencia).
    """
    model = _as_model(model)
    X = _as_frame(model, X)
    pred_model = _predictor(model, threshold)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            raw = np.asarray(pred_model.predict(X))
        except Exception as exc:  # noqa: BLE001
            raise ValueError(f"No se ha podido predecir con {model.name}: {exc}. Comprueba que X tiene las "
                             "mismas columnas y tipos que en el entrenamiento (sin preprocesar si el "
                             "modelo lleva su preprocesado).") from exc
    out = pd.DataFrame(index=X.index)
    if model.task == "regression":
        out["Prediction"] = raw.astype(float).ravel()
    else:
        out["Prediction"] = np.asarray(model.classes, dtype=object)[raw.astype(int)]
        if hasattr(model.pipeline, "predict_proba"):
            try:
                proba = model.predict_proba(X)
                for c in proba.columns:
                    out[f"Prob {c}"] = proba[c].round(4).to_numpy()
            except ValueError:
                pass
    metrics = None
    if y is not None:
        y_enc = _encode(model, y)
        if len(y_enc) != len(X):
            raise ValueError(f"X tiene {len(X)} filas e y tiene {len(y_enc)}.")
        out.insert(0, "Observed", pd.Series(y).to_numpy())
        ctx = _ctx(model, X, y_enc)
        test = pd.Series(ctx.score(pred_model, X, y_enc, _metric_names(model)))
        train = _train_row(model)
        if threshold is not None and X_train is not None and y_train is not None:
            Xtr, ytr = _as_frame(model, X_train), _encode(model, y_train)
            train = pd.Series(_ctx(model, Xtr, ytr).score(pred_model, Xtr, ytr, _metric_names(model)))
        metrics = _compare(train, test)
    result = PredictionResult(out, metrics, model, threshold)
    if show:
        from .eda import _show_table

        thr = f", threshold {threshold}" if threshold is not None else ""
        if metrics is not None:
            _header(model, f"new data (n = {len(X)}){thr}", len(X))
            _show_table(metrics, f"{model.name}: training vs new data")
            if threshold is not None and X_train is None:
                print("Note: the Train row uses the model's default threshold; pass X_train and y_train "
                      "to compute it with the same threshold.")
        else:
            print(f"{model.name}: predictions for {len(X)} new observation(s){thr}")
        _show_table(out.head(show_rows), f"Predictions (first {min(show_rows, len(out))} of {len(out)})"
                    if len(out) > show_rows else "Predictions")
    return result


# =========================================================================== evaluate_predict
@dataclass
class EvaluationReport:
    """Resultado de ``evaluate_predict``.

    Attributes
    ----------
    metrics : pandas.DataFrame
        Métricas en entrenamiento y test y su diferencia (Test - Train).
    confusion : pandas.DataFrame or None
        Clasificación: matriz de confusión en porcentaje de cada clase real
        (filas = clase real, columnas = clase predicha; cada fila suma 100) en
        entrenamiento y test.
    report : pandas.DataFrame or None
        Clasificación: informe de clasificación (precision, recall, f1-score y
        support por clase, accuracy, macro avg y weighted avg) en entrenamiento y test.
    roc : pandas.DataFrame or None
        Binaria: puntos de la curva ROC (FPR, TPR) en entrenamiento y test.
    learning_curve : pandas.DataFrame or None
        Clasificación: métrica en entrenamiento y test según el tamaño de la
        muestra de entrenamiento (media y SD de las repeticiones).
    thresholds : pandas.DataFrame or None
        Binaria: sensibilidad, especificidad y J de Youden en test para cada umbral.
    threshold_summary : pandas.DataFrame or None
        Binaria: umbrales destacados (0.5, sensibilidad = especificidad y máximo
        de Youden) con sus métricas en test.
    figures : dict
        Gráficos (``"confusion"``, ``"roc"``, ``"learning_curve"``, ``"thresholds"``).
    """

    metrics: pd.DataFrame
    model: TrainedModel
    confusion: pd.DataFrame | None = None
    report: pd.DataFrame | None = None
    roc: pd.DataFrame | None = None
    learning_curve: pd.DataFrame | None = None
    learning_metric: str | None = None
    thresholds: pd.DataFrame | None = None
    threshold_summary: pd.DataFrame | None = None
    figures: dict = field(default_factory=dict)

    def plot_confusion(self):
        """Matrices de confusión en porcentaje (entrenamiento y test), en tonos azules."""
        if self.confusion is None:
            raise ValueError("La matriz de confusión solo existe en clasificación.")
        import matplotlib.pyplot as plt

        labels = list(self.confusion.index.get_level_values(1).unique())
        k = len(labels)
        size = max(3.6, 0.9 * k + 2)
        fig, axes = plt.subplots(1, 2, figsize=(2 * size + 1, size))
        for ax, sample in zip(axes, ("Train", "Test")):
            M = self.confusion.loc[sample].to_numpy(dtype=float)
            ax.imshow(M, cmap="Blues", vmin=0, vmax=100)
            for i in range(k):
                for j in range(k):
                    ax.text(j, i, f"{M[i, j]:.1f}%", ha="center", va="center",
                            color="white" if M[i, j] > 55 else "#08306b", fontsize=10)
            ax.set_xticks(range(k), labels)
            ax.set_yticks(range(k), labels)
            ax.set_xlabel("Predicted class")
            ax.set_ylabel("True class")
            ax.set_title(f"{sample} (% of each true class)")
        fig.suptitle(f"Confusion matrix: {self.model.name}")
        fig.tight_layout()
        return fig

    def plot_roc(self, ax=None):
        """Curva ROC en entrenamiento y test (clasificación binaria)."""
        if self.roc is None:
            raise ValueError("La curva ROC solo existe en clasificación binaria con probabilidades o puntuaciones.")
        import matplotlib.pyplot as plt

        fig, ax = (plt.subplots(figsize=(5.5, 5)) if ax is None else (ax.figure, ax))
        for sample, color in (("Train", _TRAIN), ("Test", _TEST)):
            d = self.roc[self.roc["Sample"] == sample]
            auc = self.metrics.loc[sample, "AUC"] if "AUC" in self.metrics else np.nan
            ax.plot(d["FPR"], d["TPR"], color=color, lw=2, label=f"{sample} (AUC = {auc:.3f})")
        ax.plot([0, 1], [0, 1], color="grey", ls="--", lw=1, label="Random classifier")
        ax.set_xlabel("False positive rate (1 - specificity)")
        ax.set_ylabel("True positive rate (sensitivity)")
        ax.set_title(f"ROC curve: {self.model.name}")
        ax.set_xlim(0, 1), ax.set_ylim(0, 1.01)
        ax.legend(loc="lower right", frameon=False)
        fig.tight_layout()
        return fig

    def plot_learning_curve(self, ax=None):
        """Métrica en entrenamiento y test según el tamaño de la muestra de entrenamiento."""
        if self.learning_curve is None:
            raise ValueError("No se ha calculado la curva de aprendizaje.")
        import matplotlib.pyplot as plt

        fig, ax = (plt.subplots(figsize=(7, 4.5)) if ax is None else (ax.figure, ax))
        d = self.learning_curve
        for sample, color in (("Train", _TRAIN), ("Test", _TEST)):
            m, s = d[f"{sample} mean"], d[f"{sample} SD"].fillna(0)
            ax.plot(d["Train size"], m, "o-", color=color, lw=2, label=sample)
            ax.fill_between(d["Train size"], m - s, m + s, color=color, alpha=0.2, lw=0)
        ax.set_xlabel("Training sample size")
        ax.set_ylabel(self.learning_metric)
        ax.set_title(f"Learning curve: {self.model.name}")
        ax.legend(frameon=False)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        return fig

    def plot_thresholds(self, ax=None):
        """Sensibilidad y especificidad en test según el umbral de clasificación (binaria)."""
        if self.thresholds is None:
            raise ValueError("La curva de umbrales solo existe en clasificación binaria con probabilidades.")
        import matplotlib.pyplot as plt

        fig, ax = (plt.subplots(figsize=(7, 4.5)) if ax is None else (ax.figure, ax))
        d = self.thresholds
        ax.plot(d["Threshold"], d["Sensitivity"], color=_TEST, lw=2, label="Sensitivity (recall)")
        ax.plot(d["Threshold"], d["Specificity"], color="#6baed6", lw=2, ls="--", label="Specificity")
        marks = self.threshold_summary
        for name, ls in (("Sensitivity = Specificity", ":"), ("Max Youden J", "-.")):
            if name in marks.index:
                t = marks.loc[name, "Threshold"]
                ax.axvline(t, color="grey", ls=ls, lw=1, label=f"{name} ({t:.2f})")
        ax.axvline(0.5, color="black", lw=0.6, alpha=0.4)
        ax.set_xlabel("Classification threshold (probability of the positive class)")
        ax.set_ylabel("Test value")
        ax.set_title(f"Sensitivity and specificity by threshold: {self.model.name}")
        ax.set_xlim(0, 1), ax.set_ylim(0, 1.02)
        ax.legend(frameon=False, fontsize=9)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        return fig

    def __repr__(self) -> str:
        return f"EvaluationReport({self.model.name!r})\n{self.metrics!r}"


def _classification_report(model, y_tr, p_tr, y_te, p_te) -> pd.DataFrame:
    from sklearn.metrics import classification_report

    labels = list(range(len(model.classes)))
    names = [str(c) for c in model.classes]
    parts = {}
    for sample, (yt, yp) in {"Train": (y_tr, p_tr), "Test": (y_te, p_te)}.items():
        r = classification_report(yt, yp, labels=labels, target_names=names, output_dict=True, zero_division=0)
        acc = r.pop("accuracy")
        df = pd.DataFrame(r).T
        df.loc["accuracy"] = [np.nan, np.nan, acc, len(yt)]
        df = df.loc[names + ["accuracy", "macro avg", "weighted avg"]]
        parts[sample] = df
    cols = ["precision", "recall", "f1-score", "support"]
    out = pd.concat({s: parts[s][cols] for s in ("Train", "Test")}, axis=1).swaplevel(axis=1)
    out = out[[(c, s) for c in cols for s in ("Train", "Test")]]
    out.index.name = "Class"
    for s in ("Train", "Test"):
        out[("support", s)] = out[("support", s)].astype(int)
    return out.round(4)


def _confusion(model, y_tr, p_tr, y_te, p_te) -> pd.DataFrame:
    from sklearn.metrics import confusion_matrix

    labels = list(range(len(model.classes)))
    names = [str(c) for c in model.classes]
    parts = {}
    for sample, (yt, yp) in {"Train": (y_tr, p_tr), "Test": (y_te, p_te)}.items():
        M = confusion_matrix(yt, yp, labels=labels, normalize="true") * 100
        parts[sample] = pd.DataFrame(M, index=pd.Index(names, name="True class"),
                                     columns=pd.Index(names, name="Predicted class"))
    return pd.concat(parts, names=["Sample"]).round(1)


def _learning_curve(model, X_tr, y_tr, X_te, y_te, metric, sizes, repeats, seed, n_jobs):
    from joblib import Parallel, delayed
    from sklearn.model_selection import train_test_split

    ctx = _ctx(model, X_tr, y_tr)
    pipe = model.unfitted()
    sw_all = (np.array([model._w01[int(c)] for c in y_tr])
              if model.weighting == "sample_weight" and model._w01 else None)
    strat = model.task != "regression"

    def one(frac, r):
        if frac >= 1:
            idx = np.arange(len(y_tr))
        else:
            idx, _ = train_test_split(np.arange(len(y_tr)), train_size=frac, random_state=seed + r,
                                      stratify=y_tr if strat else None)
        Xs, ys = X_tr.iloc[idx], y_tr[idx]
        fitted = _fit(pipe, Xs, ys, None if sw_all is None else sw_all[idx])
        return (len(idx), ctx.score(fitted, Xs, ys, [metric])[metric],
                ctx.score(fitted, X_te, y_te, [metric])[metric])

    jobs = [(f, r) for f in sizes for r in (range(1) if f >= 1 else range(repeats))]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = Parallel(n_jobs=n_jobs)(delayed(one)(f, r) for f, r in jobs)
    df = pd.DataFrame(res, columns=["Train size", "Train", "Test"])
    g = df.groupby("Train size").agg(["mean", "std"])
    g.columns = [f"{a} {'mean' if b == 'mean' else 'SD'}" for a, b in g.columns]
    return g.reset_index().round(4)


def _threshold_table(y01, p):
    t = np.round(np.linspace(0.01, 0.99, 99), 2)
    pos, neg = y01 == 1, y01 == 0
    sens = np.array([(p[pos] >= x).mean() for x in t])
    spec = np.array([(p[neg] < x).mean() for x in t])
    return pd.DataFrame({"Threshold": t, "Sensitivity": sens, "Specificity": spec,
                         "Youden J": sens + spec - 1}).round(4)


def _threshold_summary(tab, y01, p):
    rows = {}
    i_eq = int(np.argmin(np.abs(tab["Sensitivity"] - tab["Specificity"])))
    i_j = int(np.argmax(tab["Youden J"]))
    for name, t in (("Default (0.5)", 0.5), ("Sensitivity = Specificity", tab["Threshold"][i_eq]),
                    ("Max Youden J", tab["Threshold"][i_j])):
        pred = (p >= t).astype(int)
        tp, fp = ((pred == 1) & (y01 == 1)).sum(), ((pred == 1) & (y01 == 0)).sum()
        sens = ((pred == 1) & (y01 == 1)).sum() / max((y01 == 1).sum(), 1)
        spec = ((pred == 0) & (y01 == 0)).sum() / max((y01 == 0).sum(), 1)
        rows[name] = {"Threshold": float(t), "Sensitivity": sens, "Specificity": spec,
                      "Balanced Accuracy": (sens + spec) / 2,
                      "Precision": tp / (tp + fp) if tp + fp else np.nan}
    out = pd.DataFrame(rows).T.astype(float).round(4)
    out.index.name = "Threshold choice"
    return out


def evaluate_predict(
    model,
    X_train,
    y_train,
    X_test,
    y_test,
    threshold: float | None = None,
    learning_metric: str | None = None,
    train_sizes=(0.1, 0.25, 0.5, 0.75, 1.0),
    repeats: int = 3,
    seed: int = 42,
    n_jobs: int | None = None,
    learning_curve: bool = True,
    show: bool = True,
) -> EvaluationReport:
    """Evalúa un modelo entrenado en las muestras de entrenamiento y de test.

    * Todos los problemas: comparación de las métricas en entrenamiento y test.
    * Clasificación: matriz de confusión en porcentaje (tonos azules), informe
      de clasificación (como ``classification_report`` de scikit-learn) en
      entrenamiento y test, y curva de aprendizaje.
    * Clasificación binaria: además, curva ROC y curva de sensibilidad y
      especificidad según el umbral de clasificación, con los umbrales
      destacados (0.5, sensibilidad = especificidad y máximo de Youden).

    En regresión solo se comparan las métricas.

    Parameters
    ----------
    model : TrainedModel or OptimizationResult
        Modelo de ``model_train``, ``optimize_model`` o ``model_ensemble``.
    X_train, y_train : pandas.DataFrame, array-like
        Muestra de entrenamiento con la que se entrenó el modelo.
    X_test, y_test : pandas.DataFrame, array-like
        Muestra de test.
    threshold : float, optional
        Solo binaria: umbral de la clase positiva para las métricas y el informe
        (por defecto, la predicción del modelo).
    learning_metric : str, optional
        Métrica de la curva de aprendizaje. Por defecto, la de ``cv_models``
        (Recall en binaria, Balanced Accuracy en multiclase).
    train_sizes : sequence of float
        Fracciones de la muestra de entrenamiento de la curva de aprendizaje.
    repeats : int
        Submuestras al azar de cada tamaño (menos del 100 %) en la curva de aprendizaje.
    seed : int
        Semilla de las submuestras.
    n_jobs : int, optional
        Procesos en paralelo para la curva de aprendizaje.
    learning_curve : bool
        Calcular la curva de aprendizaje (reentrena el modelo varias veces).
    show : bool
        Mostrar tablas y gráficos.

    Returns
    -------
    EvaluationReport
        Con ``metrics``, ``confusion``, ``report``, ``roc``, ``learning_curve``, ``thresholds``,
        ``threshold_summary``, ``figures`` y los métodos ``plot_confusion()``, ``plot_roc()``,
        ``plot_learning_curve()`` y ``plot_thresholds()``.
    """
    model = _as_model(model)
    X_tr, X_te = _as_frame(model, X_train).reset_index(drop=True), _as_frame(model, X_test).reset_index(drop=True)
    y_tr, y_te = _encode(model, y_train), _encode(model, y_test)
    if len(X_tr) != len(y_tr) or len(X_te) != len(y_te):
        raise ValueError("X_train/y_train o X_test/y_test no tienen el mismo número de filas.")
    pred_model = _predictor(model, threshold)
    names = _metric_names(model)
    ctx_tr, ctx_te = _ctx(model, X_tr, y_tr), _ctx(model, X_te, y_te)
    metrics = _compare(pd.Series(ctx_tr.score(pred_model, X_tr, y_tr, names)),
                       pd.Series(ctx_te.score(pred_model, X_te, y_te, names)))
    rep = EvaluationReport(metrics=metrics, model=model)

    if model.task != "regression":
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            p_tr = np.asarray(pred_model.predict(X_tr)).astype(int)
            p_te = np.asarray(pred_model.predict(X_te)).astype(int)
        rep.confusion = _confusion(model, y_tr, p_tr, y_te, p_te)
        rep.report = _classification_report(model, y_tr, p_tr, y_te, p_te)
        if model.task == "binary":
            from sklearn.metrics import roc_curve

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                s_tr = _positive_scores(model.pipeline, X_tr, proba_only=False)
                s_te = _positive_scores(model.pipeline, X_te, proba_only=False)
                prob_te = _positive_scores(model.pipeline, X_te, proba_only=True)
            if s_tr is not None:
                parts = []
                for sample, yy, ss in (("Train", y_tr, s_tr), ("Test", y_te, s_te)):
                    fpr, tpr, _ = roc_curve(yy, ss)
                    parts.append(pd.DataFrame({"Sample": sample, "FPR": fpr, "TPR": tpr}))
                rep.roc = pd.concat(parts, ignore_index=True)
            if prob_te is not None:
                rep.thresholds = _threshold_table(y_te, np.asarray(prob_te))
                rep.threshold_summary = _threshold_summary(rep.thresholds, y_te, np.asarray(prob_te))
        if learning_curve:
            lm = ctx_tr.resolve(learning_metric or ctx_tr.default_metric())
            rep.learning_metric = lm
            rep.learning_curve = _learning_curve(model, X_tr, y_tr, X_te, y_te, lm, sorted(train_sizes),
                                                 repeats, seed, n_jobs)

    if show:
        import matplotlib.pyplot as plt
        from .eda import _show_table

        thr = f", threshold {threshold}" if threshold is not None else ""
        _header(model, f"train (n = {len(y_tr)}) vs test (n = {len(y_te)}){thr}", len(y_te))
        _show_table(metrics, f"{model.name}: training vs test metrics")
        if rep.confusion is not None:
            _show_table(rep.confusion, "Confusion matrix (% of each true class; rows = true, columns = predicted)")
            fig = rep.plot_confusion()
            rep.figures["confusion"] = fig
            plt.show()
            plt.close(fig)
        if rep.report is not None:
            _show_table(rep.report, "Classification report (train vs test)")
        for key, fn, ok in (("roc", rep.plot_roc, rep.roc is not None),
                            ("learning_curve", rep.plot_learning_curve, rep.learning_curve is not None),
                            ("thresholds", rep.plot_thresholds, rep.thresholds is not None)):
            if ok:
                if key == "learning_curve":
                    _show_table(rep.learning_curve, f"Learning curve: {rep.learning_metric} by training size")
                if key == "thresholds":
                    _show_table(rep.threshold_summary, "Classification thresholds (test sample)")
                fig = fn()
                rep.figures[key] = fig
                plt.show()
                plt.close(fig)
        if model.task == "binary" and rep.roc is None:
            print("\nROC and threshold curves not available: the model gives no scores.")
        elif model.task == "binary" and rep.thresholds is None:
            print("\nThreshold curve not available: the model gives no probabilities.")
    return rep
