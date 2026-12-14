import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import load_iris, make_blobs

from ml4legos import Clustering, DimensionalityReduction, TimeSeries, list_models, make_preprocessor
from ml4legos.clustering import choose_k, compare_clusterings
from ml4legos.decomposition import compare_embeddings
from ml4legos.timeseries import LagForecaster, NaiveForecaster, backtest, compare_forecasters, make_lags


@pytest.fixture
def blobs():
    X, y = make_blobs(n_samples=150, centers=3, n_features=4, random_state=0)
    df = pd.DataFrame(X, columns=[f"x{i}" for i in range(4)])
    df["group"] = np.where(df["x0"] > 0, "a", "b")
    return df, y


@pytest.fixture
def series():
    t = np.arange(120)
    rng = np.random.default_rng(0)
    return pd.Series(10 + 0.1 * t + 3 * np.sin(2 * np.pi * t / 12) + rng.normal(0, 0.3, 120))


# --- Clustering ---------------------------------------------------------------------

def test_catalogs_registered():
    assert {"kmeans", "dbscan", "gmm"} <= set(list_models("clustering").index)
    assert {"pca", "tsne", "isomap"} <= set(list_models("dimensionality_reduction").index)
    assert {"naive", "snaive", "ridge"} <= set(list_models("timeseries").index)


def test_compare_clusterings_finds_blobs(blobs):
    df, y = blobs
    board = compare_clusterings(df, make_preprocessor(df), n_clusters=3, y=y,
                                include=["kmeans", "ward", "gmm", "dbscan"], seed=0)
    table = board.table()
    assert {"Silhouette", "Calinski-Harabasz", "Davies-Bouldin", "ARI"} <= set(table.columns)
    assert table["Silhouette"].dropna().is_monotonic_decreasing
    assert table.loc["kmeans", "ARI"] > 0.9


def test_choose_k_and_workflow(blobs):
    df, _ = blobs
    table = choose_k(df, make_preprocessor(df), k_range=range(2, 6), seed=0)
    assert list(table.index) == [2, 3, 4, 5]
    assert "Inertia" in table.columns
    clu = Clustering(n_clusters=3, seed=0).setup(df)
    board = clu.compare_models(include=["kmeans", "birch"])
    profile = clu.profile(board.best)
    assert profile["Size"].sum() == len(df)
    assert clu.summary().loc["Task", "Value"] == "clustering"


# --- Reducción de la dimensión ------------------------------------------------------

def test_compare_embeddings():
    X = load_iris(as_frame=True).data
    board = compare_embeddings(X, make_preprocessor(X), include=["pca", "isomap", "tsne"], seed=0)
    table = board.table()
    assert table["Trustworthiness"].between(0, 1).all()
    assert table.loc["pca", "Linear"]
    assert np.isnan(table.loc["tsne", "Explained variance"])
    assert board.best.fit_transform(X).shape == (150, 2)


def test_dimensionality_reduction_workflow():
    X = load_iris(as_frame=True).data
    dr = DimensionalityReduction(n_components=3, seed=0).setup(X)
    board = dr.compare_models(include=["pca", "fa"])
    proj = dr.project(board.best)
    assert proj.shape == (150, 3)


# --- Series temporales --------------------------------------------------------------

def test_make_lags_and_forecasters(series):
    lags = make_lags(series, 3)
    assert list(lags.columns) == ["y", "lag_1", "lag_2", "lag_3"]
    assert lags.iloc[0]["lag_1"] == pytest.approx(series.iloc[2])
    assert len(NaiveForecaster("seasonal", sp=12).fit(series).predict(5)) == 5
    pred = LagForecaster(lags=12).fit(series).predict(12)
    assert pred.shape == (12,)
    assert backtest(NaiveForecaster(), series, horizon=6, folds=4).shape[0] == 4


def test_compare_forecasters_beats_naive(series):
    board = compare_forecasters(series, horizon=12, folds=3, sp=12,
                                include=["naive", "snaive", "ridge"], seed=0)
    table = board.table()
    assert table["RMSE"].is_monotonic_increasing
    assert table.loc["ridge", "RMSE"] < table.loc["naive", "RMSE"]
    assert board.best.predict(12).shape == (12,)


def test_timeseries_workflow(series):
    df = pd.DataFrame({"date": pd.date_range("2015-01-01", periods=120, freq="MS"), "sales": series})
    ts = TimeSeries(target="sales", horizon=12, time_column="date", sp=12, seed=0).setup(df.sample(frac=1, random_state=0))
    assert len(ts.y_test) == 12 and ts.y_train.index.is_monotonic_increasing
    board = ts.compare_models(include=["snaive", "ridge"])
    assert set(ts.evaluate(board.best).columns) == {"MAE", "RMSE", "MAPE (%)"}


def test_errors(series):
    from ml4legos import compare_task_models

    with pytest.raises(ValueError, match="compare_clusterings"):
        compare_task_models(pd.DataFrame({"a": [1, 2]}), [0, 1], "clustering")
    with pytest.raises(ValueError, match="too short"):
        backtest(NaiveForecaster(), series[:10], horizon=6, folds=3)
    with pytest.raises(RuntimeError, match="setup"):
        Clustering().compare_models()
