"""Star plots, curves, regions, thresholds, trees, committees, discriminant tools and anomalies."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import load_iris, make_classification, make_regression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

import ml4legos as ml


@pytest.fixture(autouse=True)
def _close():
    yield
    plt.close("all")


@pytest.fixture(scope="module")
def binary():
    X, y = make_classification(400, 5, n_informative=3, n_redundant=1, weights=[0.8], class_sep=1.2, random_state=1)
    X = pd.DataFrame(X * [1, 10, 100, 1, 1] + [0, 50, 500, 0, 0], columns=list("abcde"))
    y = pd.Series(np.where(y == 1, "Yes", "No"), name="ill")
    return X[:280], y[:280], X[280:], y[280:]


@pytest.fixture(scope="module")
def iris():
    d = load_iris(as_frame=True)
    X = d.data.set_axis(["sl", "sw", "pl", "pw"], axis=1)
    y = pd.Series(d.target_names[d.target], name="species")
    o = np.random.default_rng(0).permutation(150)
    X, y = X.iloc[o].reset_index(drop=True), y.iloc[o].reset_index(drop=True)
    return X[:105], y[:105], X[105:], y[105:]


@pytest.fixture(scope="module")
def regression():
    X, y = make_regression(200, 4, noise=10, random_state=0)
    X = pd.DataFrame(X, columns=list("abcd"))
    return X[:140], y[:140], X[140:], y[140:]


def train(data, model, **kw):
    kw.setdefault("preprocessor", ml.make_preprocessor(data[0]))
    return ml.model_train(data[0], data[1], model, show=False, **kw)


@pytest.fixture(scope="module")
def ridge(binary):
    return train(binary, "ridge")


@pytest.fixture(scope="module")
def lda(iris):
    return train(iris, "lda", class_weight=False)


# --------------------------------------------------------------------------- stars
def test_class_profiles(iris):
    r = ml.class_profiles(iris[0], iris[1], show=False)
    assert r.figure is not None and not r.table.empty


def test_actual_vs_predicted(iris, lda, binary, ridge):
    assert not ml.actual_vs_predicted(lda, iris[2], iris[3], show=False).table.empty
    assert not ml.actual_vs_predicted(ridge, binary[2], binary[3], threshold=0.3, show=False).table.empty


def test_coefficient_star(ridge, lda, binary, iris):
    r = ml.coefficient_star(ridge, show=False)
    assert r.table.filter(like="(%)").sum().round(0).eq(100).all()
    ml.coefficient_star(lda, show=False)
    with pytest.raises(ValueError):
        ml.coefficient_star(train(binary, "nb"), show=False)


# --------------------------------------------------------------------------- permutation
def test_variable_permutation(ridge, binary, regression):
    r = ml.variable_permutation(ridge, binary[2], binary[3], repeats=3, show=False)
    assert len(r.table) == 5 and r.metric == "Balanced Accuracy"
    r2 = ml.variable_permutation(train(regression, "ridge"), regression[2], regression[3], repeats=3, show=False)
    assert len(r2.table) == 4


# --------------------------------------------------------------------------- curves
def test_hyperparameter_curve(ridge, binary):
    knn = train(binary, "knn")
    r = ml.hyperparameter_curve(knn, binary[0], binary[1], "n_neighbors", [1, 5, 15, 45], folds=5, show=False)
    assert r.best in (1, 5, 15, 45) and r.one_se >= r.best
    assert r.table["Train"].iloc[0] > 0.99  # with one neighbour training is perfect
    with pytest.raises(ValueError, match="Unknown hyperparameter"):
        ml.hyperparameter_curve(knn, binary[0], binary[1], "nope", [1], show=False)


def test_hyperparameter_curve_regression_and_text(regression):
    m = train(regression, "dt")
    r = ml.hyperparameter_curve(m, regression[0], regression[1], "criterion", ["squared_error", "absolute_error"],
                                metric="RMSE", folds=4, show=False)
    assert r.metric == "RMSE" and r.one_se is None


def test_calibration(ridge, binary, lda, iris):
    r = ml.calibration_curves({"A": ridge, "B": train(binary, "nb")}, binary[2], binary[3], show=False)
    assert list(r.table.index) == ["A", "B"]
    ml.calibration_curves(lda, iris[2], iris[3], class_="virginica", bins=4, show=False)
    with pytest.raises(ValueError):
        ml.calibration_curves(ridge, binary[2], binary[3], class_="other", show=False)


@pytest.mark.parametrize("mid", ["ada", "gbc", "hgb", "xgboost", "lightgbm", "catboost"])
def test_staged_curves(binary, mid):
    pytest.importorskip({"xgboost": "xgboost", "lightgbm": "lightgbm", "catboost": "catboost"}.get(mid, "sklearn"))
    m = train(binary, mid)
    r = ml.staged_curves(m, *binary, metric="Accuracy", show=False)
    acc = float(np.mean(m.predict(binary[2]) == binary[3].to_numpy()))
    assert r.table["Test Accuracy (all trees)"].iloc[0] == pytest.approx(acc, abs=1e-4)


def test_staged_curves_regression(regression):
    r = ml.staged_curves({"g": train(regression, "gbr")}, *regression, show=False)
    assert "Test RMSE (best)" in r.table
    with pytest.raises(ValueError, match="not a boosting"):
        ml.staged_curves(train(regression, "ridge"), *regression, show=False)


def test_oob_curve(binary, ridge):
    rf = train(binary, "rf")
    r = ml.oob_curve(rf, binary[0], binary[1], values=(20, 60), show=False)
    assert r.table.shape == (2, 1) and r.table.notna().all().all()
    with pytest.raises(ValueError, match="out-of-bag"):
        ml.oob_curve(ridge, binary[0], binary[1], show=False)


# --------------------------------------------------------------------------- threshold
def test_cv_threshold(ridge, binary, lda, iris):
    r = ml.cv_threshold(ridge, binary[0], binary[1], folds=5, show=False)
    assert r.table["Balanced Accuracy"].max() == pytest.approx(r.table.loc[r.threshold, "Balanced Accuracy"])
    assert r.table["Recall"].is_monotonic_decreasing
    e = ml.cv_threshold(ridge, binary[0], binary[1], criterion="equal", folds=5, show=False)
    row = e.table.loc[e.threshold]
    assert abs(row["Recall"] - row["Specificity"]) < 0.1
    assert ml.cv_threshold(ridge, binary[0], binary[1], thresholds=0.3, folds=5, show=False).threshold == 0.3
    with pytest.raises(ValueError):
        ml.cv_threshold(lda, iris[0], iris[1], show=False)
    with pytest.raises(ValueError):
        ml.cv_threshold(ridge, binary[0], binary[1], criterion="AUC", show=False)


# --------------------------------------------------------------------------- regions and SVM
def test_decision_regions(iris):
    X2 = iris[0][["pl", "pw"]]
    a = ml.model_train(X2, iris[1], "lda", preprocessor=ml.make_preprocessor(X2), show=False)
    b = DecisionTreeClassifier(max_depth=2).fit(X2, iris[1])
    r = ml.decision_regions({"LDA": a, "Tree": b}, X2, iris[1], points={"pl": 1.4, "pw": 0.2}, show=False)
    assert (r.table["Q1"] == "setosa").all()
    acc = float(np.mean(a.predict(X2) == iris[1].to_numpy()))
    assert r.table.loc["LDA", "Accuracy"] == pytest.approx(acc, abs=1e-4)
    with pytest.raises(ValueError, match="exactly two"):
        ml.decision_regions(b, iris[0], iris[1], show=False)


def test_svm_margin(iris):
    keep = (iris[1] != "setosa").to_numpy()
    X, y = iris[0].loc[keep, ["pl", "pw"]], iris[1][keep]
    svc = SVC(kernel="linear").fit(X, y)
    r = ml.svm_margin(svc, X, y, show=False)
    assert r.table.loc["Total", "Support vectors"] == len(svc.support_)
    prep = ml.make_preprocessor(X)
    for model in ("svm_linear", "svm_rbf", ml.SVMClassifier("linear"), ml.SVMClassifier("poly")):
        t = ml.svm_margin(ml.model_train(X, y, model, preprocessor=prep, show=False), X, y, show=False).table
        assert 0 < t.loc["Total", "Support vectors"] <= len(X)


@pytest.mark.parametrize("kernel", ["linear", "rbf"])
def test_svm_classifier(iris, binary, kernel):
    for data in (iris, binary):
        m = train(data, ml.SVMClassifier(kernel, C=2))
        P = np.asarray(m.predict_proba(data[2]))
        assert np.allclose(P.sum(axis=1), 1)
        assert (np.asarray(m.classes, dtype=object)[P.argmax(axis=1)] == np.asarray(m.predict(data[2]))).all()
        assert np.mean(m.predict(data[2]) == data[3].to_numpy()) > 0.8
    assert hasattr(m.estimator, "coef_") == (kernel == "linear")
    assert not hasattr(ml.SVMClassifier(probability=False), "predict_proba")


# --------------------------------------------------------------------------- trees
def test_tree_rules_original_units(binary):
    m = ml.model_train(*binary[:2], DecisionTreeClassifier(max_depth=3, random_state=0),
                       preprocessor=ml.make_preprocessor(binary[0]), show=False)
    raw = ml.tree_rules(m, show=False)
    rules = ml.tree_rules(m, binary[0], show=False)
    assert rules["Cases"].sum() == len(binary[0])
    assert list(raw["Cases"]) == list(rules["Cases"])
    # each rule in the original units selects exactly the cases of its leaf
    for _, row in rules.iterrows():
        mask = np.ones(len(binary[0]), dtype=bool)
        for cond in row["Rule"].split(" AND "):
            mask &= binary[0].eval(cond).to_numpy()
        assert abs(mask.sum() - row["Cases"]) <= 2


def test_tree_path_and_drawing(binary, regression, ridge):
    m = train(binary, "dt")
    p = ml.tree_path(m, binary[2].iloc[:2], X=binary[0], show=False)
    last = p.groupby(level=0).tail(1)["Answer"].tolist()
    assert last == list(map(str, m.predict(binary[2].iloc[:2])))
    assert ml.draw_tree(m, binary[0], max_depth=2, show=False) is not None
    assert ml.draw_tree(train(regression, "dt"), max_depth=2, show=False) is not None
    with pytest.raises(ValueError, match="not a decision tree"):
        ml.draw_tree(ridge, show=False)


def test_draw_tree_without_graphviz(iris, monkeypatch):
    monkeypatch.setattr("ml4legos.trees._graphviz", lambda *a: None)
    assert ml.draw_tree(train(iris, "dt"), iris[0], show=False) is not None


# --------------------------------------------------------------------------- summary
def test_summarize_models(binary, ridge, regression):
    t = ml.summarize_models({"Basic": ridge, "Thr": (ridge, 0.3)}, *binary, show=False)
    assert t.loc["Thr", ("Recall", "Test")] >= t.loc["Basic", ("Recall", "Test")]
    assert t.loc["Thr", ("Threshold", "")] == 0.3
    assert ("Threshold", "") not in ml.summarize_models([ridge], *binary, show=False)
    assert len(ml.summarize_models([ridge, (ridge.rename("Other"), 0.4)], *binary, show=False)) == 2
    assert ("RMSE", "Test") in ml.summarize_models(train(regression, "ridge"), *regression, show=False)


def test_review_model(binary, ridge, iris, regression, capsys):
    r = ml.review_model(ridge, *binary, repeats=2, learning_curve=False)
    assert r.coefficients is not None and r.permutation is not None and r.profiles is not None
    X2 = [iris[0][["pl", "pw"]], iris[1], iris[2][["pl", "pw"]], iris[3]]
    r = ml.review_model(train(X2, "nb"), *X2, repeats=2, learning_curve=False, show=False)
    assert r.regions is not None and r.coefficients is None
    ml.review_model(train(regression, "ridge"), *regression, repeats=2, learning_curve=False, show=False)


# --------------------------------------------------------------------------- committees
def test_bagging(binary, regression, iris):
    m = ml.model_ensemble([train(binary, "dt")], binary[0], binary[1], method="bagging", n_estimators=15, show=False)
    assert m.id == "bagging" and len(m.members) == 1 and hasattr(m.pipeline[-1], "oob_score_")
    ml.oob_curve(m, binary[0], binary[1], values=(20, 40), show=False)
    assert len(ml.variable_permutation(m, binary[2], binary[3], repeats=2, show=False).table) == 5
    ml.evaluate_predict(m, *binary, learning_curve=False, show=False)
    ml.model_ensemble(["dt"], regression[0], regression[1], method="bagging", n_estimators=10, show=False)
    s = ml.model_ensemble([train(iris, "dt", balance="ros")], iris[0], iris[1], method="bagging", n_estimators=5,
                          show=False)
    assert len(s.predict(iris[2])) == len(iris[2])
    with pytest.raises(ValueError, match="only one"):
        ml.model_ensemble(["dt", "nb"], binary[0], binary[1], method="bagging", show=False)


def test_bagging_uses_sample_weights():
    X, y = make_classification(300, 5, weights=[0.8], class_sep=0.4, flip_y=0.1, random_state=2)
    X = pd.DataFrame(X, columns=list("abcde"))
    binary = X[:200], y[:200], X[200:], y[200:]
    m = ml.model_ensemble([train(binary, "gbc")], binary[0], binary[1], method="bagging", n_estimators=3, show=False)
    plain = ml.model_ensemble([train(binary, "gbc", class_weight=False)], binary[0], binary[1], method="bagging",
                              n_estimators=3, show=False)
    assert np.asarray(m.predict_proba(binary[2]))[:, 1].mean() > np.asarray(plain.predict_proba(binary[2]))[:, 1].mean()


def test_diversity_and_selection(binary, regression, ridge):
    models = {"L": ridge, "T": train(binary, "dt"), "N": train(binary, "nb")}
    d = ml.model_diversity(models, binary[0], binary[1], folds=4, show=False)
    assert np.allclose(np.diag(d.table[["L", "T", "N"]]), 1)
    r = ml.select_ensemble(models, binary[0], binary[1], folds=4, show=False)
    assert set(r.selected) <= set(models) and len(r.table) == 3
    assert len(r.model.predict(binary[2])) == len(binary[2])
    s = ml.select_ensemble(models, binary[0], binary[1], folds=4, rule="one_se", show=False)
    assert len(s.selected) <= len(r.selected)
    regs = [train(regression, i) for i in ("ridge", "dt", "knn")]
    ml.model_diversity(regs, *regression[:2], folds=4, show=False)
    assert ml.select_ensemble(regs, *regression[:2], folds=4, show=False).selected


# --------------------------------------------------------------------------- discriminant
def test_check_discriminant(iris):
    t = ml.check_discriminant(iris[0], iris[1], show=False).table
    assert len(t) == 4 and t.iloc[-1]["Holds"] == "no"  # the covariances of iris are different
    rng = np.random.default_rng(3)
    X = pd.DataFrame(rng.normal(size=(600, 3)), columns=list("abc"))
    t = ml.check_discriminant(X, np.repeat(["u", "v"], 300), show=False).table
    assert (t["Holds"] == "yes").all()


def test_canonical_and_contributions(iris, lda, binary):
    r = ml.canonical_plot(lda, iris[0], iris[1], show=False)
    assert r.scores.shape == (105, 2) and r.separation.sum() == pytest.approx(1, abs=1e-3)
    assert r.table["LD1"].abs().max() > 0.9
    c = ml.discriminant_contributions(lda, show=False).table
    assert c["Contribution (%)"].sum().round(0).eq(100).all()
    b = train(binary, LinearDiscriminantAnalysis(), class_weight=False)
    ml.canonical_plot(b, binary[0], binary[1], show=False)
    assert ml.discriminant_contributions(b, show=False).figure is None
    with pytest.raises(ValueError):
        ml.canonical_plot(train(iris, "nb"), iris[0], iris[1], show=False)


def test_rda_extremes(iris):
    from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis

    X, y = iris[0].to_numpy(), iris[1].to_numpy()
    low = ml.RegularizedDiscriminantAnalysis(lam=0, gamma=0).fit(X, y).predict_proba(X)
    high = ml.RegularizedDiscriminantAnalysis(lam=1, gamma=0).fit(X, y).predict_proba(X)
    qda = QuadraticDiscriminantAnalysis().fit(X, y).predict_proba(X)
    fits = LinearDiscriminantAnalysis().fit(X, y).predict_proba(X)
    assert np.abs(low - qda).max() < 0.05 and np.abs(high - fits).max() < 0.05


# --------------------------------------------------------------------------- anomalies
@pytest.fixture(scope="module")
def odd():
    rng = np.random.default_rng(0)
    far = 7 * np.vstack([np.eye(4), -np.eye(4)[:2]])  # six cases far away in different directions
    X = pd.DataFrame(np.vstack([rng.normal(size=(200, 4)), far]), columns=list("abcd"))
    return X, np.r_[np.zeros(200), np.ones(6)].astype(int)


@pytest.mark.parametrize("method", list(ml.ANOMALY_METHODS))
def test_detect_anomalies(odd, method):
    X, y = odd
    params = {"nu": 0.2} if method == "ocsvm" else None
    r = ml.detect_anomalies(X, method, contamination=0.03, params=params, show=False)
    assert set(r.table.index[:6]) == set(range(200, 206))
    new = r.score(X.iloc[[0, 203]] + 0.01)
    assert list(new["Anomaly"]) == [False, True]
    assert r.plot_case() is not None
    m = ml.model_train(X, y, ml.AnomalyDetector(method, contamination=0.03, **(params or {})), class_weight=False, show=False)
    assert ml.summarize_models(m, X, y, X, y, metrics=["AUC"], show=False).iloc[0][("AUC", "Test")] > 0.95


def test_gain_curve(odd):
    X, y = odd
    t = ml.gain_curve(y, {"good": y + 0.0, "bad": -y}, top=[6, 20], show=False).table
    assert t.loc[("good", 6), "% of the positives"] == 100 and t.loc[("bad", 20), "Found"] == 0


# --------------------------------------------------------------------------- balancing and class weights
@pytest.mark.parametrize("balance", ["ros", "smote", "rus", "nearmiss"])
def test_balance(binary, balance):
    m = train(binary, "ridge", balance=balance)
    assert m.balance and "weights" not in (m.weighting or "")
    ml.evaluate_predict(m, *binary, learning_curve=False, show=False)
    assert len(ml.variable_importance(m, show=False).table) == 5
    assert len(ml.variable_permutation(m, binary[2], binary[3], repeats=2, show=False).table) == 5


def test_balance_in_selection_and_cv(binary, ridge):
    m = train(binary, "ridge", balance="ros")
    s = ml.variable_selection(m, binary[0], binary[1], folds=4, show=False)
    assert s.model.balance == m.balance
    t = ml.cv_models(binary[0], binary[1], {"Plain": ridge, "ROS": m}, folds=4, show=False)
    assert t is not None
    with pytest.raises(ValueError):
        train(binary, "ridge", balance="nope")


def test_equal_priors_lda(binary):
    w = np.asarray(train(binary, "lda", class_weight="balanced").predict_proba(binary[2]))[:, 1].mean()
    p = np.asarray(train(binary, "lda", class_weight=False).predict_proba(binary[2]))[:, 1].mean()
    assert w > p + 0.01


def test_equal_prior_classifier(iris):
    m = train(iris, ml.EqualPriorClassifier(LinearDiscriminantAnalysis()))
    assert np.allclose(np.asarray(m.predict_proba(iris[2])).sum(axis=1), 1)


def test_multiclass_class_weight(iris):
    with pytest.raises(ValueError, match="balanced"):
        train(iris, "ridge", class_weight=True)
    train(iris, "ridge", class_weight="balanced")


def test_forward_selection(binary):
    m = train(binary, "knn")
    s = ml.variable_selection(m, binary[0], binary[1], method="forward", folds=4, show=False)
    assert 1 <= len(s.selected) <= 5


def test_grid_list_and_plot(binary):
    m = train(binary, "svm_rbf")
    o = ml.optimize_model(m, binary[0], binary[1], params=[{"C": [0.1, 1], "gamma": [0.1, 1]}, {"C": [10]}], method="grid",
                          folds=3, show=False)
    assert len(o.search) == 5
    o2 = ml.optimize_model(m, binary[0], binary[1], params={"C": [0.1, 1], "gamma": [0.1, 1]}, method="grid", folds=3,
                           show=False)
    assert o2.plot("C", "gamma") is not None
