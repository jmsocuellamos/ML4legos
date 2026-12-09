import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import load_diabetes, load_iris, make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from ml4legos import (
    Leaderboard,
    compare_task_models,
    infer_column_types,
    list_models,
    make_preprocessor,
    register_metric,
    register_model,
)
from ml4legos.contrib import MyTransformer


@pytest.fixture
def df_binary():
    X, y = make_classification(n_samples=200, n_features=5, random_state=0)
    df = pd.DataFrame(X, columns=[f"x{i}" for i in range(5)])
    df["color"] = np.random.default_rng(0).choice(["red", "green", None], size=200)
    df.loc[::17, "x0"] = np.nan
    df["y"] = y
    return df


@pytest.fixture
def split_binary(df_binary):
    X, y = df_binary.drop(columns="y"), df_binary["y"]
    return train_test_split(X, y, train_size=0.7, stratify=y, random_state=1)


@pytest.fixture
def df_regression():
    return load_diabetes(as_frame=True).frame


def test_infer_column_types(df_binary):
    num, cat = infer_column_types(df_binary.drop(columns="y"), ignore_features=["x4"])
    assert "color" in cat
    assert "x0" in num
    assert "x4" not in num + cat


def test_compare_models_classification(split_binary):
    X_train, X_test, y_train, _ = split_binary
    res = compare_task_models(X_train, y_train, "classification",
                         preprocessor=make_preprocessor(X_train),
                         include=["lr", "dt", "rf"], folds=3, seed=1)
    assert isinstance(res, Leaderboard)
    table = res.table()
    assert set(table.index) == {"lr", "dt", "rf"}
    assert {"Accuracy", "AUC", "F1", "Time (s)"} <= set(table.columns)
    assert table["Accuracy"].is_monotonic_decreasing
    assert res.best.predict(X_test).shape == (len(X_test),)


def test_compare_models_multiclass():
    df = load_iris(as_frame=True).frame
    X, y = df.drop(columns="target"), df["target"]
    res = compare_task_models(X, y, "classification", preprocessor=make_preprocessor(X),
                         include=["lr", "knn"], folds=3, seed=0)
    assert res.table()["AUC"].between(0, 1).all()


def test_regression_sorts_by_error(df_regression):
    X, y = df_regression.drop(columns="target"), df_regression["target"]
    res = compare_task_models(X, y, "regression", preprocessor=make_preprocessor(X),
                         exclude=["gbr", "rf"], sort="RMSE", n_select=2, folds=3, seed=0)
    table = res.table()
    assert len(res.top) == 2
    assert table["RMSE"].is_monotonic_increasing
    assert (table["RMSE"] > 0).all()


def test_without_preprocessor(df_regression):
    X, y = df_regression.drop(columns="target"), df_regression["target"]
    res = compare_task_models(X, y, "regression", include=["lr", "ridge"], folds=3, seed=0)
    assert set(res.table().index) == {"lr", "ridge"}


def test_custom_model_metric_and_step(split_binary):
    X_train, _, y_train, _ = split_binary
    register_model("lr_c01", "LR C=0.1", lambda s: LogisticRegression(C=0.1),
                   "classification", overwrite=True)
    register_metric("Error", lambda yt, yp: float(np.mean(yt != yp)), "classification",
                    greater_is_better=False, overwrite=True)
    prep = make_preprocessor(X_train, custom_steps=[("mine", MyTransformer())])
    table = compare_task_models(X_train, y_train, "classification", preprocessor=prep,
                           include=["lr_c01"], folds=3, seed=1).table()
    assert table.loc["lr_c01", "Error"] == pytest.approx(
        1 - table.loc["lr_c01", "Accuracy"], abs=1e-3
    )
    assert "lr_c01" in list_models("classification").index


def test_clear_errors(split_binary):
    X_train, _, y_train, _ = split_binary
    with pytest.raises(ValueError, match="classification"):
        list_models("clasificacion")
    with pytest.raises(ValueError, match="Modelos desconocidos"):
        compare_task_models(X_train, y_train, "classification", include=["no_model"])
    with pytest.raises(ValueError, match="no está disponible"):
        compare_task_models(X_train, y_train, "classification", sort="RMSE")


def test_workflow_classification(df_binary):
    from ml4legos import Classification

    clf = Classification(target="y", seed=1, folds=3).setup(df_binary)
    assert "color" in clf.categorical_columns
    assert len(clf.X_train) == 140
    assert clf.summary().loc["Task", "Value"] == "classification"
    board = clf.compare_models(include=["lr", "dt"])
    assert set(board.table().index) == {"lr", "dt"}
    assert board.best.predict(clf.X_test).shape == (len(clf.X_test),)


def test_workflow_regression_and_errors(df_regression, df_binary):
    from ml4legos import Classification, Regression

    reg = Regression(target="target", seed=0, folds=3).setup(df_regression)
    assert reg.compare_models(include=["lr"], sort="RMSE").metric == "RMSE"
    with pytest.raises(RuntimeError, match="setup"):
        Classification(target="y").compare_models()
    with pytest.raises(KeyError, match="does_not_exist"):
        Classification(target="does_not_exist").setup(df_binary)
