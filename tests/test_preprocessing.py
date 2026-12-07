import numpy as np
import pandas as pd
import pytest

from ml4legos import preproces_df, split_sample
from ml4legos.preprocessing import ENCODINGS, NUMERIC_IMPUTATIONS, SCALINGS


@pytest.fixture
def data():
    rng = np.random.default_rng(0)
    n = 200
    df = pd.DataFrame({
        "a": rng.normal(10, 3, n),
        "b": rng.exponential(2, n) + 0.1,
        "c": pd.Categorical(rng.choice(["x", "y", "z"], n)),
        "d": rng.choice([True, False], n),
        "id": np.arange(n),
        "y": rng.choice([0, 1], n),
    })
    df.loc[:9, "a"] = np.nan
    df.loc[5:14, "c"] = np.nan
    return split_sample(df, "y", seed=1)


def test_defaults_no_leakage(data):
    train, test = data
    X_tr, X_te, y_tr, y_te, pipe = preproces_df(train, test, "y", ignore_features=["id"])
    assert y_tr.equals(train["y"]) and y_te.equals(test["y"])
    assert X_tr.index.equals(train.index) and X_te.index.equals(test.index)
    assert not X_tr.isna().any().any() and not X_te.isna().any().any()
    # estandarización con media y DT del train
    assert X_tr["a"].mean() == pytest.approx(0, abs=1e-9)
    assert X_tr["a"].std(ddof=0) == pytest.approx(1, abs=1e-9)
    assert X_te["a"].mean() != pytest.approx(0, abs=1e-6)
    med = train["a"].median()
    sd, mu = train["a"].std(ddof=0), train["a"].mean()
    # mediana del train imputada, luego escalada con media/DT del train (con lo imputado)
    imputed = train["a"].fillna(med)
    i = test.index[test["a"].isna()]
    if len(i):
        assert X_te.loc[i[0], "a"] == pytest.approx((med - imputed.mean()) / imputed.std(ddof=0))
    # one-hot sin la primera categoría y booleana como factor
    assert "c_x" not in X_tr.columns and {"c_y", "c_z", "d_True"} <= set(X_tr.columns)
    assert "id" not in X_tr.columns
    assert list(X_tr.columns) == list(X_te.columns)
    assert pipe.transform(test.drop(columns="y")).equals(X_te)


@pytest.mark.parametrize("imp", [k for k in NUMERIC_IMPUTATIONS if k != "none"])
def test_numeric_imputations(data, imp):
    train, test = data
    r = preproces_df(train, test, "y", numeric_imputation=imp, numeric_fill_value=-1, seed=0)
    assert not r.X_train["a"].isna().any()


def test_no_imputation_keeps_nan(data):
    train, test = data
    r = preproces_df(train, test, "y", numeric_imputation="none", scaling="none")
    assert r.X_train["a"].isna().sum() == train["a"].isna().sum()


@pytest.mark.parametrize("sc", list(SCALINGS))
def test_scalings(data, sc):
    train, test = data
    r = preproces_df(train, test, "y", scaling=sc, ignore_features=["a", "id"], seed=0)
    b = r.X_train["b"]
    if sc == "minmax":
        assert b.min() == pytest.approx(0) and b.max() == pytest.approx(1)
    if sc == "none":
        assert b.equals(train["b"])


def test_box_cox_negative_message(data):
    train, test = data
    train = train.assign(b=train["b"] - 5)
    with pytest.raises(ValueError, match="yeo-johnson"):
        preproces_df(train, test, "y", scaling="box-cox", ignore_features=["a"])


@pytest.mark.parametrize("enc", list(ENCODINGS))
def test_encodings(data, enc):
    train, test = data
    r = preproces_df(train, test, "y", encoding=enc, seed=0)
    assert all(pd.api.types.is_numeric_dtype(t) for t in r.X_train.dtypes)


def test_constant_category_and_options(data):
    train, test = data
    r = preproces_df(train, test, "y", categorical_imputation="constant", onehot_drop=None,
                     missing_indicator=True, ignore_features=["id"])
    assert "c_missing" in r.X_train.columns and "c_x" in r.X_train.columns
    assert "missingindicator_a" in r.X_train.columns
    r2 = preproces_df(train, test, "y", categorical_features=["id"], max_categories=4)
    assert "id_infrequent_sklearn" in r2.X_train.columns


def test_test_without_target_and_none(data):
    train, test = data
    r = preproces_df(train, test.drop(columns="y"), "y")
    assert r.y_test is None and len(r.X_test) == len(test)
    r2 = preproces_df(train, None, "y")
    assert r2.X_test is None


def test_errors(data):
    train, test = data
    with pytest.raises(KeyError):
        preproces_df(train, test, "nope")
    with pytest.raises(ValueError, match="no válid"):
        preproces_df(train, test, "y", scaling="zscore")
    with pytest.raises(ValueError, match="no válid"):
        preproces_df(train, test, "y", encoding="dummy")
    with pytest.raises(KeyError):
        preproces_df(train, test.drop(columns="a"), "y")
