"""Anomaly detection.

* ``detect_anomalies``: anomaly score of each case, without labels, with
  Isolation Forest, LOF, One-Class SVM or the robust covariance.
* ``AnomalyDetector``: the same detectors with the form of a classifier, to
  use them in ``model_train``, ``cv_models``, ``evaluate_predict``... when the
  actual anomalies are known.
* ``gain_curve``: how many anomalies are found when the cases with the highest
  scores are reviewed.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.covariance import EllipticEnvelope
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.svm import OneClassSVM
from sklearn.utils.validation import check_is_fitted, validate_data

from ._result import PlotResult, finish
from ._style import BLACK, BLUE, COLORS, GREY, RED

__all__ = ["ANOMALY_METHODS", "AnomalyDetector", "AnomalyResult", "detect_anomalies", "gain_curve"]

ANOMALY_METHODS = {
    "iforest": "Isolation Forest: anomalies are isolated with few random cuts",
    "lof": "Local Outlier Factor: density of each case compared with that of its neighbours",
    "ocsvm": "One-Class SVM: border that surrounds most of the cases",
    "elliptic": "Robust covariance (Elliptic Envelope): Mahalanobis distance to the centre of a normal cloud",
}
"""Detectors available in ``detect_anomalies`` and ``AnomalyDetector``."""


class AnomalyDetector(ClassifierMixin, BaseEstimator):
    """Anomaly detector with the form of a classifier.

    It is trained **without looking at the response** and predicts 1 (anomaly)
    or 0 (normal), so that it can be used with the functions for binary
    classification (``model_train``, ``cv_models``, ``evaluate_predict``,
    ``variable_permutation``...) when the actual anomalies are known. The
    positive class must be the anomaly.

    ``predict_proba`` gives a score between 0 and 1 that is 0.5 at the threshold
    of the detector. It ranks the cases (AUC, PR-AUC), but it is **not a
    calibrated probability**: do not interpret Brier or Log-loss.

    Parameters
    ----------
    method : {"iforest", "lof", "ocsvm", "elliptic"}
        Detector (``ANOMALY_METHODS``).
    contamination : "auto" or float
        Share of anomalies expected, which sets the threshold (the detector's
        own threshold with ``"auto"``). It does not change the scores.
    n_estimators, max_samples, max_features
        Trees of Isolation Forest and cases and predictors of each one.
    n_neighbors : int
        Neighbours of LOF.
    nu, gamma
        Parameters of the One-Class SVM.
    only_normal : bool
        Train only with the cases of class 0 (novelty detection). It is the only
        option that uses the response.
    random_state : int
        Seed.
    """

    def __init__(self, method="iforest", contamination="auto", n_estimators=200, max_samples="auto",
                 max_features=1.0, n_neighbors=20, nu=0.1, gamma="scale", only_normal=False, random_state=42):
        self.method = method
        self.contamination = contamination
        self.n_estimators = n_estimators
        self.max_samples = max_samples
        self.max_features = max_features
        self.n_neighbors = n_neighbors
        self.nu = nu
        self.gamma = gamma
        self.only_normal = only_normal
        self.random_state = random_state

    def _make(self):
        if self.method == "iforest":
            return IsolationForest(n_estimators=self.n_estimators, max_samples=self.max_samples,
                                   max_features=self.max_features, random_state=self.random_state)
        if self.method == "lof":
            return LocalOutlierFactor(n_neighbors=self.n_neighbors, novelty=True)
        if self.method == "ocsvm":
            return OneClassSVM(nu=self.nu, gamma=self.gamma)
        if self.method == "elliptic":
            return EllipticEnvelope(random_state=self.random_state)
        raise ValueError(f"method must be one of {list(ANOMALY_METHODS)}; got {self.method!r}.")

    def fit(self, X, y=None):
        """Train the detector (the response is only used with ``only_normal=True``)."""
        if self.contamination != "auto" and not 0 < self.contamination <= 0.5:
            raise ValueError("contamination must be 'auto' or a number between 0 and 0.5.")
        X = validate_data(self, X, dtype=float)
        self.classes_ = np.array([0, 1])
        if self.only_normal:
            if y is None:
                raise ValueError("only_normal=True needs y.")
            X = X[np.asarray(y) == 0]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.detector_ = self._make().fit(X)
        # LOF: the score of a training case must not count the case itself as its neighbour
        self.training_scores_ = (-self.detector_.negative_outlier_factor_ if self.method == "lof"
                                 else -self.detector_.score_samples(X))
        self.threshold_ = (float(-np.ravel(self.detector_.offset_)[0]) if self.contamination == "auto"
                           else float(np.quantile(self.training_scores_, 1 - self.contamination)))
        self.scale_ = float(self.training_scores_.std()) or 1.0
        return self

    def anomaly_score(self, X):
        """Anomaly score: the higher, the more anomalous."""
        check_is_fitted(self)
        return -self.detector_.score_samples(validate_data(self, X, dtype=float, reset=False))

    def decision_function(self, X):
        """Anomaly score minus the threshold (positive = anomaly)."""
        return self.anomaly_score(X) - self.threshold_

    def predict_proba(self, X):
        """Score between 0 and 1, with the threshold at 0.5 (not a calibrated probability)."""
        from scipy.special import expit

        p = expit(self.decision_function(X) / self.scale_)
        return np.column_stack([1 - p, p])

    def predict(self, X):
        """1 = anomaly, 0 = normal."""
        return (self.decision_function(X) > 0).astype(int)


@dataclass(repr=False)
class AnomalyResult(PlotResult):
    """Result of ``detect_anomalies``.

    Attributes
    ----------
    table : pandas.DataFrame
        Most anomalous cases, with their score and their predictors.
    figure : matplotlib.figure.Figure
        Histogram of the scores and most anomalous cases.
    scores : pandas.Series
        Anomaly score of each case (the higher, the more anomalous).
    anomalies : pandas.Series
        Whether each case exceeds the threshold.
    threshold : float
        Threshold.
    pipeline : sklearn.pipeline.Pipeline
        Preprocessing and trained detector.
    method : str
        Detector.
    """

    scores: pd.Series = field(default=None)
    anomalies: pd.Series = field(default=None)
    threshold: float = np.nan
    pipeline: object = None
    method: str = ""
    data: pd.DataFrame = field(default=None)

    def score(self, X_new: pd.DataFrame) -> pd.DataFrame:
        """Anomaly score of new cases and whether they exceed the threshold.

        Parameters
        ----------
        X_new : pandas.DataFrame
            New cases, unpreprocessed.

        Returns
        -------
        pandas.DataFrame
        """
        Z = X_new[list(self.data.columns)]
        for _, step in self.pipeline.steps[:-1]:
            Z = step.transform(Z)
        s = self.pipeline[-1].anomaly_score(Z)
        return pd.DataFrame({"Score": s, "Anomaly": s > self.threshold}, index=X_new.index)

    def plot_case(self, case=None, top: int = 10):
        """Profile of a case: percentile of its predictors within the whole sample.

        The vertices close to the centre or to the edge are the values that make
        the case unusual; the band is the central half of the sample.

        Parameters
        ----------
        case : optional
            Index of the case. By default, the most anomalous one.
        top : int
            Predictors drawn, those with the most extreme percentiles.

        Returns
        -------
        matplotlib.figure.Figure
        """
        from .stars import _numeric, _percentile
        from ._style import closed, polar_grid, star_layout, wrap

        case = self.scores.idxmax() if case is None else case
        if case not in self.data.index:
            raise ValueError(f"Case {case!r} is not in the data.")
        Xn, _ = _numeric(self.data, None)
        row = Xn.iloc[self.data.index.get_loc(case)]
        pct = pd.Series({c: _percentile(Xn[c].to_numpy(), row[c]) for c in Xn.columns}).dropna()
        if len(pct) < 3:
            raise ValueError("At least three numeric predictors are needed.")
        keep = (pct - 50).abs().sort_values(ascending=False).index[:top]
        pct = pct[[c for c in pct.index if c in set(keep)]]
        ang = np.linspace(0, 2 * np.pi, len(pct), endpoint=False)
        fig, axes, _ = polar_grid(1, 1, 5.6, 5.6)
        ax, t = axes[0], np.linspace(0, 2 * np.pi, 200)
        ax.fill_between(t, 25, 75, color=GREY, alpha=0.25, lw=0, label="Central half of the sample")
        ax.plot(t, np.full(200, 50), color=GREY, ls="--", lw=1, label="Median")
        ax.plot(closed(ang), closed(pct.to_numpy()), "-o", color=RED, lw=2, label=f"Case {case}")
        ax.set_xticks(ang, [f"{w}\n{row[c]:.4g}" for w, c in zip(wrap(pct.index), pct.index)], fontsize=8)
        ax.tick_params(axis="x", pad=9)
        ax.set_ylim(0, 100)
        ax.set_yticks([25, 50, 75], ["25", "50", "75"], fontsize=7, color="#636363")
        ax.set_title(f"Case {case}: score = {self.scores.loc[case]:.3f} "
                     f"({'anomaly' if self.anomalies.loc[case] else 'normal'})\n(axes = percentile within the sample)",
                     fontsize=10.5, pad=18)
        fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=3, fontsize=8.5, frameon=False)
        star_layout(fig)
        return fig


def detect_anomalies(X: pd.DataFrame, method: str = "iforest", contamination="auto", preprocessor="auto",
                     params: dict | None = None, top: int = 10, seed: int = 42, show: bool = True) -> AnomalyResult:
    """Look for anomalous cases, without labels.

    Each case gets an anomaly score, and those that exceed the threshold are
    marked. The scores rank the cases; the threshold is a decision that depends
    on how many cases can be reviewed.

    Parameters
    ----------
    X : pandas.DataFrame
        Data, unpreprocessed.
    method : {"iforest", "lof", "ocsvm", "elliptic"}
        Detector (``ANOMALY_METHODS``).
    contamination : "auto" or float
        Share of cases marked as anomalies (``"auto"``: threshold of the detector).
    preprocessor : "auto", transformer or None
        ``"auto"`` imputes, standardises and encodes the data with
        ``make_preprocessor``; ``None`` uses them as they are.
    params : dict, optional
        Parameters of ``AnomalyDetector`` (``n_neighbors``, ``n_estimators``...).
    top : int
        Cases in the table and in the bar plot.
    seed : int
        Seed.
    show : bool
        Show the table and the plot.

    Returns
    -------
    AnomalyResult
        With ``scores``, ``anomalies``, ``threshold``, ``table``, ``score()``
        (new cases) and ``plot_case()`` (profile of a case).
    """
    import matplotlib.pyplot as plt
    from sklearn.pipeline import Pipeline

    from .preprocessing import make_preprocessor

    X = pd.DataFrame(X)
    det = AnomalyDetector(method=method, contamination=contamination, random_state=seed)
    if params:
        det.set_params(**params)
    if isinstance(preprocessor, str):
        if preprocessor != "auto":
            raise ValueError("preprocessor must be 'auto', a transformer or None.")
        preprocessor = make_preprocessor(X)
    Z, steps = X, []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if preprocessor is not None:
            prep = clone(preprocessor)
            Z = prep.fit_transform(X)
            steps = [("preprocessor", prep)]
        det.fit(Z)
    scores = pd.Series(det.training_scores_, index=X.index, name="Score")
    flags = (scores > det.threshold_).rename("Anomaly")
    order = np.argsort(-scores.to_numpy(), kind="stable")[:max(1, int(top))]
    table = pd.concat([scores.iloc[order].round(4), flags.iloc[order], X.iloc[order]], axis=1)

    fig, ax = plt.subplots(1, 2, figsize=(10.4, max(3.8, 0.26 * len(order) + 1.4)), width_ratios=[1.3, 1])
    bins = np.histogram_bin_edges(scores, bins=40)
    ax[0].hist(scores[~flags], bins=bins, color=BLUE, alpha=0.6, label=f"normal ({int((~flags).sum())})")
    ax[0].hist(scores[flags], bins=bins, color=RED, alpha=0.8, label=f"anomalies ({int(flags.sum())})")
    ax[0].axvline(det.threshold_, color=BLACK, ls="--", lw=1.3, label=f"threshold = {det.threshold_:.3f}")
    ax[0].set_yscale("symlog")
    ax[0].set_xlabel("Anomaly score")
    ax[0].set_ylabel("Cases (log scale)")
    ax[0].legend(fontsize=8.5)
    r = order[::-1]
    ax[1].barh(range(len(r)), scores.iloc[r], color=[RED if f else BLUE for f in flags.iloc[r]], alpha=0.8)
    ax[1].set_yticks(range(len(r)), [str(i) for i in scores.index[r]], fontsize=8)
    ax[1].set_xlabel("Anomaly score")
    ax[1].set_ylabel("Case")
    ax[1].set_title(f"The {len(r)} most anomalous cases", fontsize=10.5)
    ax[0].set_title("Distribution of the scores", fontsize=10.5)
    fig.suptitle(ANOMALY_METHODS[det.method].split(":")[0], fontsize=11.5)
    fig.tight_layout()
    if show:
        print(f"{ANOMALY_METHODS[det.method]}\nCases marked: {int(flags.sum())} of {len(X)} ({flags.mean():.1%}), "
              f"threshold {det.threshold_:.4f} (contamination = {det.contamination})")
    finish(fig, table, f"The {len(order)} most anomalous cases", show)
    return AnomalyResult(table, fig, scores=scores, anomalies=flags, threshold=det.threshold_,
                         pipeline=Pipeline(steps + [("model", det)]), method=det.method, data=X)


def gain_curve(y, scores, pos_label=None, top: list[int] | None = None, title: str | None = None,
               show: bool = True) -> PlotResult:
    """Share of the positives found when the cases with the highest scores are reviewed.

    If only ``K`` cases can be reviewed, those with the highest scores are
    chosen: the curve says which percentage of all the positives is among them.
    It is useful for anomalies, fraud or any rare class, and it accepts scores or
    probabilities.

    Parameters
    ----------
    y : array-like
        Actual class.
    scores : array-like or dict
        Score of each case, or a dictionary ``{name: scores}`` to compare several models.
    pos_label : optional
        Positive class (the least frequent one by default).
    top : list of int, optional
        Numbers of cases reviewed that are shown in the table (1, 2, 5, 10 and
        20 % of the cases by default).
    title : str, optional
        Title of the plot.
    show : bool
        Show the table and the plot.

    Returns
    -------
    PlotResult
        ``table`` has, for each model and number of cases, the positives found,
        their percentage and the precision (share of positives among the cases
        reviewed).
    """
    import matplotlib.pyplot as plt

    y = pd.Series(np.asarray(y, dtype=object))
    counts = y.value_counts()
    if len(counts) != 2:
        raise ValueError(f"y must have two classes; it has {len(counts)}.")
    if pos_label is None:
        pos_label = counts.index[-1]
    elif pos_label not in counts.index:
        raise ValueError(f"pos_label={pos_label!r} does not appear in y.")
    pos = (y == pos_label).to_numpy()
    if not isinstance(scores, dict):
        scores = {"model": scores}
    n, total = len(pos), int(pos.sum())
    top = sorted({min(n, max(1, int(k))) for k in (top or [round(f * n) for f in (0.01, 0.02, 0.05, 0.1, 0.2)])})
    fig, ax = plt.subplots(figsize=(6.8, 4.1))
    x, rows = np.arange(1, n + 1), {}
    for i, (name, s) in enumerate(scores.items()):
        s = np.asarray(s, dtype=float).ravel()
        if len(s) != n:
            raise ValueError(f"{name} has {len(s)} scores and y has {n} cases.")
        found = np.cumsum(pos[np.argsort(-s, kind="stable")])
        ax.plot(x, 100 * found / total, color=COLORS[i % len(COLORS)], lw=2, label=name)
        for k in top:
            rows[(name, k)] = {"Found": int(found[k - 1]), "% of the positives": 100 * found[k - 1] / total,
                               "Precision": found[k - 1] / k}
    ax.plot(x, 100 * x / n, color=GREY, ls="--", label="random order")
    ax.plot(x, 100 * np.minimum(x, total) / total, color=BLACK, ls=":", label="perfect order")
    ax.set_xscale("log")
    ax.set_xlabel("Cases reviewed, from the highest score (log scale)")
    ax.set_ylabel(f"% of {pos_label} found")
    ax.set_title(title or "Gain curve", fontsize=11)
    ax.legend(fontsize=8.5)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    table = pd.DataFrame(rows).T
    table.index.names = ["Model", "Cases reviewed"]
    table["Found"] = table["Found"].astype(int)
    table = table.round(3)
    finish(fig, table, f"Cases of {pos_label} found ({total} in total)", show)
    return PlotResult(table, fig)
