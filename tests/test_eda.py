import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest

from ml4legos import dea_df


@pytest.fixture
def df():
    rng = np.random.default_rng(0)
    n = 300
    x = rng.normal(size=n)
    g = pd.Categorical(rng.choice(["a", "b", "c"], size=n))
    d = pd.DataFrame({
        "x": x,
        "z": rng.normal(size=n),
        "g": g,
        "y_num": 2 * x + rng.normal(size=n),
        "y_cat": pd.Categorical(np.where(x > 0, "yes", "no")),
        "id": [f"id{i}" for i in range(n)],
    })
    d.loc[:9, "z"] = np.nan
    d.loc[:4, "y_cat"] = np.nan
    return d


def test_factor_target(df, capsys):
    r = dea_df(df.drop(columns="y_num"), "y_cat", ignore=["id"])
    out = capsys.readouterr().out
    for title in ("1. TARGET ANALYSIS", "2. MISSING VALUES ANALYSIS", "3. RELATIONAL ANALYSIS"):
        assert title in out
    assert r.target_type == "factor"
    assert "Missing" in r.target_table.index
    assert r.target_table.loc["Missing", "Count"] == 5
    assert r.target_table.loc["Total", "Count"] == 300
    assert r.missing.loc["z", "Missing"] == 10
    assert r.missing.loc["z", "Missing (%)"] == pytest.approx(3.33, abs=0.01)
    assert r.relations["x"].kind == "numeric-factor"
    assert r.relations["g"].kind == "factor-factor"
    assert "Pearson chi-square" in r.relations["g"].tests["Test"].values
    assert r.relations["x"].tests.loc[0, "p-value"] < 0.001
    assert r.target_figure is not None and r.relations["g"].figure is not None


def test_numeric_target(df):
    r = dea_df(df.drop(columns="y_cat"), "y_num", ignore=["id"], show=False)
    assert r.target_type == "numeric"
    assert {"Mean", "Median", "Std. deviation", "IQR"} <= set(r.target_table.index)
    rel = r.relations["x"]
    assert rel.kind == "numeric-numeric"
    assert rel.tests.loc[0, "Value"] > 0.8
    assert r.relations["g"].kind == "numeric-factor"
    assert list(r.relations["g"].table.index) == ["a", "b", "c"]


def test_skips_and_errors(df):
    r = dea_df(df, "y_num", predictors=["x", "id"], show=False, plots=False, max_levels=10)
    assert "id" in r.skipped and r.relations["x"].figure is None
    with pytest.raises(KeyError):
        dea_df(df, "nope", show=False)
    with pytest.raises(KeyError):
        dea_df(df, "y_num", predictors=["nope"], show=False)
