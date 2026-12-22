"""Prediction with a trained model and evaluation on the test sample.

* ``predict_model`` predicts a new data set (the test sample or the profile of
  one or more new observations) with a model from ``model_train``,
  ``model_ensemble`` or ``optimize_model``. If the observed response is given,
  it compares the training and test metrics.
* ``evaluate_predict`` evaluates the model on training and test: comparison of
  metrics and, in classification, classification report, ROC curve,
  learning curve and sensitivity and specificity curve by threshold (binary).
  In regression, only the comparison of metrics.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .binary import _Ctx, _fit, _positive_scores
from .training import TrainedModel

__all__ = ["EvaluationReport", "PredictionResult", "evaluate_predict", "predict_model"]

_TRAIN, _TEST = "#9ecae1", "#08519c"  # shades of blue: training light, test dark


# =========================================================================== utilidades
def _as_model(model) -> TrainedModel:
    """Accept a TrainedModel or the result of optimize_model."""
    if isinstance(model, TrainedModel):
        return model
    if hasattr(model, "model") and isinstance(model.model, TrainedModel):
        return model.model  # OptimizationResult
    raise ValueError("model must be the result of model_train, model_ensemble or optimize_model.")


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
            raise ValueError(f"Missing columns that the model used in training: {missing}.")
        X = X[list(cols)]
    return X


def _ctx(model: TrainedModel, X, y_enc) -> _Ctx:
    return _Ctx(model.task, X, y_enc, list(model.classes), model.pos_label,
                model.class_weights or {}, model._w01, None, bool(model.class_weights))


def _encode(model: TrainedModel, y) -> np.ndarray:
    y = pd.Series(y).reset_index(drop=True)
    if y.isna().any():
        raise ValueError("The response has missing values.")
    if model.task == "regression":
        return y.to_numpy(dtype=float)
    pos = {lab: i for i, lab in enumerate(model.classes)}
    unknown = sorted({str(v) for v in y.unique() if v not in pos})
    if unknown:
        raise ValueError(f"Labels unknown to the model: {unknown}. Model classes: {list(model.classes)}.")
    return y.map(pos).to_numpy(dtype=int)


class _Thresholded:
    """Binary classifier that predicts the positive class if its probability >= threshold."""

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
        raise ValueError("threshold is only used in binary classification.")
    if not 0 < threshold < 1:
        raise ValueError("threshold must be between 0 and 1.")
    if not hasattr(model.pipeline, "predict_proba"):
        raise ValueError(f"{model.name} does not compute probabilities: the threshold cannot be changed.")
    return _Thresholded(model.pipeline, threshold)


def _metric_names(model: TrainedModel):
    from .regression import _REG_METRICS
    from .binary import _registry

    if model.task == "regression":
        return list(_REG_METRICS)
    return list(_registry(model.task == "multiclass")[0])


def _train_row(model: TrainedModel) -> pd.Series:
    """Training metrics stored in the model (for ensembles, the last row)."""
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
    _ctx(model, None, np.zeros(n)).header("all available", extra, model.weighting, model.balance)


# =========================================================================== predict_model
@dataclass
class PredictionResult:
    """Result of ``predict_model``.

    Attributes
    ----------
    predictions : pandas.DataFrame
        One row per observation: the prediction (``Prediction``), in
        classification the probability of each class (``Prob <class>``) if the
        model computes it and, if ``y`` was given, the observed value (``Observed``).
    metrics : pandas.DataFrame or None
        If ``y`` was given: metrics on training and on the new data and their
        difference (Test - Train).
    model : TrainedModel
        Model used.
    threshold : float or None
        Threshold for the positive class (binary classification), if given.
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
    """Predict a new data set with a trained model.

    It serves for the test sample (with ``y``, it compares its metrics with the
    training ones) and for the profile of one or more new observations (without
    ``y``, only the predictions).

    Parameters
    ----------
    model : TrainedModel or OptimizationResult
        Model from ``model_train`` (basic), ``optimize_model`` (optimised) or
        ``model_ensemble`` (ensemble).
    X : pandas.DataFrame, pandas.Series or dict
        Predictors of the new data, with the same columns as in training
        (unpreprocessed if the model carries its own preprocessing). A ``dict``
        or a ``Series`` is the profile of one observation.
    y : array-like, optional
        Observed response (for example, the test one). If given, the metrics are
        computed and compared with the training ones.
    threshold : float, optional
        Binary classification only: probability threshold to predict the positive
        class (by default, the model's prediction, equivalent to 0.5 for models
        with probabilities). It can be chosen with ``evaluate_predict``.
    X_train, y_train : optional
        Training sample. Only needed with ``threshold``, to compute the training
        metrics with the same threshold (without them, the Train row is that of
        the model with its default threshold).
    show : bool
        Show the tables.
    show_rows : int
        Number of prediction rows shown.

    Returns
    -------
    PredictionResult
        With ``predictions`` and, if ``y`` was given, ``metrics`` (Train, Test and difference).
    """
    model = _as_model(model)
    X = _as_frame(model, X)
    pred_model = _predictor(model, threshold)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            raw = np.asarray(pred_model.predict(X))
        except Exception as exc:  # noqa: BLE001
            raise ValueError(f"Could not predict with {model.name}: {exc}. Check that X has the "
                             "same columns and types as in training (not preprocessed if the "
                             "model includes its own preprocessing).") from exc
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
            raise ValueError(f"X has {len(X)} rows and y has {len(y_enc)}.")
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
    """Result of ``evaluate_predict``.

    Attributes
    ----------
    metrics : pandas.DataFrame
        Metrics on training and test and their difference (Test - Train).
    confusion : pandas.DataFrame or None
        Classification: confusion matrix as a percentage of each true class
        (rows = true class, columns = predicted class; each row sums to 100) on
        training and test.
    report : pandas.DataFrame or None
        Classification: classification report (precision, recall, f1-score and
        support per class, accuracy, macro avg and weighted avg) on training and test.
    roc : pandas.DataFrame or None
        Points of the ROC curve (FPR, TPR) on training and test; in multiclass,
        one curve per class against the rest (column ``Class``).
    class_auc : pandas.DataFrame or None
        Multiclass: area under the ROC curve of each class against the rest.
    true_class_probability : pandas.DataFrame or None
        Multiclass: probability given to the actual class of each test case.
    learning_curve : pandas.DataFrame or None
        Classification: metric on training and test by training sample size
        (mean and SD of the repetitions).
    thresholds : pandas.DataFrame or None
        Binary: sensitivity, specificity and Youden's J on test for each threshold.
    threshold_summary : pandas.DataFrame or None
        Binary: highlighted thresholds (0.5, sensitivity = specificity and
        maximum Youden) with their test metrics.
    figures : dict
        Plots (``"confusion"``, ``"roc"``, ``"true_class"``, ``"learning_curve"``, ``"thresholds"``).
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
    class_auc: pd.DataFrame | None = None
    true_class_probability: pd.DataFrame | None = None
    figures: dict = field(default_factory=dict)

    def plot_confusion(self):
        """Confusion matrices in percentage (training and test), in shades of blue."""
        if self.confusion is None:
            raise ValueError("The confusion matrix only exists in classification.")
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
        """ROC curve: on training and test (binary) or of each class against the rest on test (multiclass)."""
        if self.roc is None:
            raise ValueError("The ROC curve only exists in classification with probabilities or scores.")
        import matplotlib.pyplot as plt

        if self.class_auc is not None:
            return self._plot_roc_classes(ax)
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

    def _plot_roc_classes(self, ax=None):
        import matplotlib.pyplot as plt
        from ._style import COLORS

        fig, ax = (plt.subplots(figsize=(6, 5)) if ax is None else (ax.figure, ax))
        d = self.roc[self.roc["Sample"] == "Test"]
        labels = list(self.class_auc.index)
        for i, c in enumerate(labels):
            k = d[d["Class"] == c]
            ax.plot(k["FPR"], k["TPR"], color=COLORS[i % len(COLORS)], lw=2,
                    label=f"{c} (AUC = {self.class_auc.loc[c, 'Test']:.3f})")
        ax.plot([0, 1], [0, 1], color="grey", ls="--", lw=1, label="Random classifier")
        ax.set_xlabel("False positive rate (1 - specificity)")
        ax.set_ylabel("True positive rate (sensitivity)")
        ax.set_title(f"ROC curve of each class vs the rest (test): {self.model.name}", fontsize=10.5)
        ax.set_xlim(0, 1), ax.set_ylim(0, 1.01)
        ax.legend(loc="lower right", frameon=False, fontsize=9 if len(labels) <= 6 else 7)
        fig.tight_layout()
        return fig

    def plot_true_class(self, ax=None):
        """Probability that the model gives to the actual class of each test case (multiclass)."""
        if self.true_class_probability is None:
            raise ValueError("This plot only exists in multiclass classification with probabilities.")
        import matplotlib.pyplot as plt
        from ._style import COLORS

        fig, ax = (plt.subplots(figsize=(6, 4.5)) if ax is None else (ax.figure, ax))
        d, labels = self.true_class_probability, list(self.class_auc.index)
        groups = [d.loc[d["Class"] == c, "Probability"].to_numpy() for c in labels]
        bp = ax.boxplot(groups, tick_labels=[str(c) for c in labels], showfliers=False, patch_artist=True,
                        medianprops={"color": "black"})
        rng = np.random.default_rng(0)
        for i, (box, v) in enumerate(zip(bp["boxes"], groups)):
            box.set(facecolor=COLORS[i % len(COLORS)], alpha=0.45)
            ax.scatter(i + 1 + rng.uniform(-0.15, 0.15, len(v)), v, s=7, color="black", alpha=0.4, lw=0, zorder=3)
        ax.axhline(1 / len(labels), color="grey", ls="--", lw=1.2,
                   label=f"1/{len(labels)} = {1 / len(labels):.2f} (no information)")
        ax.set_ylim(-0.02, 1.02)
        ax.set_xlabel("Actual class")
        ax.set_ylabel("Probability given to the actual class")
        ax.set_title(f"Certainty in the right class (test): {self.model.name}", fontsize=10.5)
        ax.legend(loc="lower right", fontsize=8.5)
        fig.tight_layout()
        return fig

    def plot_learning_curve(self, ax=None):
        """Metric on training and test by training sample size."""
        if self.learning_curve is None:
            raise ValueError("The learning curve has not been computed.")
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
        """Sensitivity and specificity on test by classification threshold (binary)."""
        if self.thresholds is None:
            raise ValueError("The threshold curve only exists in binary classification with probabilities.")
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
        try:
            fitted = _fit(pipe, Xs, ys, None if sw_all is None else sw_all[idx])
        except ValueError:
            if frac >= 1:
                raise
            return len(idx), np.nan, np.nan  # too few cases of a class (for example, for SMOTE)
        return (len(idx), ctx.score(fitted, Xs, ys, [metric])[metric],
                ctx.score(fitted, X_te, y_te, [metric])[metric])

    jobs = [(f, r) for f in sizes for r in (range(1) if f >= 1 else range(repeats))]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = Parallel(n_jobs=n_jobs)(delayed(one)(f, r) for f, r in jobs)
    df = pd.DataFrame(res, columns=["Train size", "Train", "Test"]).dropna(subset=["Train", "Test"], how="all")
    g = df.groupby("Train size").agg(["mean", "std"])
    g.columns = [f"{a} {'mean' if b == 'mean' else 'SD'}" for a, b in g.columns]
    return g.reset_index().round(4)


def _multiclass_roc(rep, model, X_tr, y_tr, X_te, y_te):
    """ROC curves of each class against the rest and probability of the actual class."""
    from sklearn.metrics import roc_auc_score, roc_curve

    from .binary import _proba_matrix

    K = len(model.classes)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        P = {"Train": (y_tr, _proba_matrix(model.pipeline, X_tr, K)),
             "Test": (y_te, _proba_matrix(model.pipeline, X_te, K))}
    if P["Test"][1] is None:
        return
    parts, auc = [], {}
    for sample, (yy, prob) in P.items():
        for k, c in enumerate(model.classes):
            pos = yy == k
            if pos.any() and not pos.all():
                fpr, tpr, _ = roc_curve(pos, prob[:, k])
                parts.append(pd.DataFrame({"Sample": sample, "Class": [c] * len(fpr), "FPR": fpr, "TPR": tpr}))
                auc.setdefault(sample, {})[c] = roc_auc_score(pos, prob[:, k])
    rep.roc = pd.concat(parts, ignore_index=True)
    rep.class_auc = pd.DataFrame(auc).reindex(index=model.classes, columns=["Train", "Test"]).round(4)
    rep.class_auc.index.name = "Class"
    prob = P["Test"][1]
    rep.true_class_probability = pd.DataFrame({
        "Class": [model.classes[k] for k in y_te], "Probability": prob[np.arange(len(y_te)), y_te]})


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
    """Evaluate a trained model on the training and test samples.

    * All problems: comparison of the metrics on training and test.
    * Classification: confusion matrix in percentage (shades of blue),
      classification report (like scikit-learn's ``classification_report``) on
      training and test, and learning curve.
    * Binary classification: also the ROC curve and the sensitivity and
      specificity curve by classification threshold, with the highlighted
      thresholds (0.5, sensitivity = specificity and maximum Youden).
    * Multiclass classification: also the ROC curve of each class against the
      rest and the probability given to the actual class of each test case.

    In regression only the metrics are compared.

    Parameters
    ----------
    model : TrainedModel or OptimizationResult
        Model from ``model_train``, ``optimize_model`` or ``model_ensemble``.
    X_train, y_train : pandas.DataFrame, array-like
        Training sample the model was trained with.
    X_test, y_test : pandas.DataFrame, array-like
        Test sample.
    threshold : float, optional
        Binary only: threshold for the positive class for the metrics and the
        report (by default, the model's prediction).
    learning_metric : str, optional
        Metric of the learning curve. By default, Balanced Accuracy.
    train_sizes : sequence of float
        Fractions of the training sample for the learning curve.
    repeats : int
        Random subsamples of each size (below 100 %) in the learning curve.
    seed : int
        Seed of the subsamples.
    n_jobs : int, optional
        Parallel processes for the learning curve.
    learning_curve : bool
        Compute the learning curve (refits the model several times).
    show : bool
        Show tables and plots.

    Returns
    -------
    EvaluationReport
        With ``metrics``, ``confusion``, ``report``, ``roc``, ``learning_curve``, ``thresholds``,
        ``threshold_summary``, ``figures`` and the methods ``plot_confusion()``, ``plot_roc()``,
        ``plot_true_class()``, ``plot_learning_curve()`` and ``plot_thresholds()``.
    """
    model = _as_model(model)
    X_tr, X_te = _as_frame(model, X_train).reset_index(drop=True), _as_frame(model, X_test).reset_index(drop=True)
    y_tr, y_te = _encode(model, y_train), _encode(model, y_test)
    if len(X_tr) != len(y_tr) or len(X_te) != len(y_te):
        raise ValueError("X_train/y_train or X_test/y_test do not have the same number of rows.")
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
        else:
            _multiclass_roc(rep, model, X_tr, y_tr, X_te, y_te)
        if learning_curve:
            lm = ctx_tr.resolve(learning_metric or "Balanced Accuracy")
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
            fig = rep.plot_confusion()
            rep.figures["confusion"] = fig
            plt.show()
            plt.close(fig)
        if rep.report is not None:
            _show_table(rep.report, "Classification report (train vs test)")
        if rep.class_auc is not None:
            _show_table(rep.class_auc, "AUC of each class vs the rest")
        for key, fn, ok in (("roc", rep.plot_roc, rep.roc is not None),
                            ("true_class", rep.plot_true_class, rep.true_class_probability is not None),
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
