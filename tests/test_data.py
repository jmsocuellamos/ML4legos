import warnings

import numpy as np
import pandas as pd
import pytest

from ml4legos import split_sample


@pytest.fixture
def df_clf():
    rng = np.random.default_rng(0)
    n = 1000
    return pd.DataFrame({
        "x1": rng.normal(size=n),
        "x2": rng.choice(["a", "b", "c"], size=n),
        "y": rng.choice([0, 1], size=n, p=[0.9, 0.1]),
    })


@pytest.fixture
def df_reg():
    rng = np.random.default_rng(1)
    n = 500
    return pd.DataFrame({"x1": rng.normal(size=n), "y": rng.normal(size=n) * 100})


def test_train_test_sizes_and_stratification(df_clf):
    train, test = split_sample(df_clf, "y", train_size=0.8, seed=42)
    assert len(train) == 800 and len(test) == 200
    assert "y" in train.columns and "y" in test.columns
    assert train["y"].mean() == pytest.approx(df_clf["y"].mean(), abs=0.005)
    assert test["y"].mean() == pytest.approx(df_clf["y"].mean(), abs=0.01)
    # índices originales conservados, sin solaparse
    assert set(train.index).isdisjoint(test.index)
    assert set(train.index) | set(test.index) == set(df_clf.index)


def test_validation_split(df_clf):
    train, val, test = split_sample(df_clf, "y", train_size=0.7, validation_size=0.15, seed=1)
    assert (len(train), len(val), len(test)) == (700, 150, 150)


def test_return_xy(df_clf):
    res = split_sample(df_clf, "y", seed=0, return_xy=True)
    X_train, X_test, y_train, y_test = res
    assert "y" not in X_train.columns
    assert res.y_test.equals(y_test)
    res3 = split_sample(df_clf, "y", validation_size=0.1, seed=0, return_xy=True)
    assert len(res3) == 6 and len(res3.X_val) == 100


def test_reproducible(df_clf):
    a, _ = split_sample(df_clf, "y", seed=7)
    b, _ = split_sample(df_clf, "y", seed=7)
    c, _ = split_sample(df_clf, "y", seed=8)
    assert a.index.equals(b.index)
    assert not a.index.equals(c.index)


def test_continuous_target_warns(df_reg):
    with pytest.warns(UserWarning, match="continuo"):
        train, test = split_sample(df_reg, "y", seed=0)
    assert len(train) == 400
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        split_sample(df_reg, "y", stratify=False, seed=0)


def test_errors(df_clf):
    with pytest.raises(KeyError):
        split_sample(df_clf, "nope")
    with pytest.raises(ValueError):
        split_sample(df_clf, "y", train_size=1.2)
    with pytest.raises(ValueError):
        split_sample(df_clf, "y", train_size=0.8, validation_size=0.3)
    bad = df_clf.astype({"y": float})
    bad.loc[0, "y"] = np.nan
    with pytest.raises(ValueError, match="perdidos"):
        split_sample(bad, "y")


def test_verbose(df_clf, capsys):
    split_sample(df_clf, "y", seed=0, verbose=True)
    out = capsys.readouterr().out
    assert "Estratificado" in out and "Entrenamiento" in out
