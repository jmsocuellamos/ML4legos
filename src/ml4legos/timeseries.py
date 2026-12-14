"""Univariate time series: forecasters, backtesting and comparison.

All forecasters follow the same interface, simple for teaching::

    f = LagForecaster(Ridge(), lags=12).fit(y)   # y: series (pd.Series or array)
    f.predict(horizon=6)                          # the next 6 observations

Evaluation uses *backtesting* with an expanding window: the model is trained on
the past and the next block of ``horizon`` observations is predicted, several
times. Information from the future is never used.

ASSUMPTION: this first version works with univariate series without exogenous
variables. The classical models (ETS, ARIMA) need statsmodels ('timeseries'
extra).
"""

from __future__ import annotations

import time
import warnings

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.neighbors import KNeighborsRegressor

from .clustering import _select
from .compare import Leaderboard
from .models import get_models, register_model

TASK = "timeseries"


def _as_array(y) -> np.ndarray:
    arr = np.asarray(y, dtype=float).ravel()
    if np.isnan(arr).any():
        raise ValueError("The series has missing values. Impute or interpolate before forecasting.")
    return arr


def make_lags(y, lags: int = 12) -> pd.DataFrame:
    """Table with the ``lags`` previous values of each observation (lag_1 = previous).

    Useful to show in class how a series becomes a regression problem.
    The first ``lags`` rows are dropped because they do not have enough past.
    """
    arr = _as_array(y)
    if len(arr) <= lags:
        raise ValueError(f"The series has {len(arr)} observations; more than {lags} are needed.")
    data = {f"lag_{k}": arr[lags - k: len(arr) - k] for k in range(1, lags + 1)}
    df = pd.DataFrame(data)
    df.insert(0, "y", arr[lags:])
    return df


class NaiveForecaster(BaseEstimator):
    """Baseline forecasters.

    strategy="last": repeats the last value. "mean": the historical mean.
    "seasonal": repeats the last cycle of length ``sp`` (for example 12 for monthly data).
    """

    def __init__(self, strategy: str = "last", sp: int = 12):
        self.strategy = strategy
        self.sp = sp

    def fit(self, y):
        arr = _as_array(y)
        if self.strategy not in ("last", "mean", "seasonal"):
            raise ValueError("strategy must be 'last', 'mean' or 'seasonal'.")
        if self.strategy == "seasonal" and len(arr) < self.sp:
            raise ValueError(f"'seasonal' needs at least sp={self.sp} observations.")
        self.history_ = arr
        return self

    def predict(self, horizon: int) -> np.ndarray:
        h = self.history_
        if self.strategy == "last":
            return np.repeat(h[-1], horizon)
        if self.strategy == "mean":
            return np.repeat(h.mean(), horizon)
        cycle = h[-self.sp:]
        return np.resize(cycle, horizon)


class LagForecaster(BaseEstimator):
    """Recursive forecasting with any scikit-learn regressor.

    It learns to predict each value from the ``lags`` previous ones and, to
    forecast several steps ahead, uses its own predictions as new past.
    """

    def __init__(self, estimator=None, lags: int = 12):
        self.estimator = estimator
        self.lags = lags

    def fit(self, y):
        table = make_lags(y, self.lags)
        self.estimator_ = clone(self.estimator if self.estimator is not None else Ridge())
        self.estimator_.fit(table.drop(columns="y").to_numpy(), table["y"].to_numpy())
        self.window_ = _as_array(y)[-self.lags:]
        return self

    def predict(self, horizon: int) -> np.ndarray:
        window = list(self.window_)
        preds = []
        for _ in range(horizon):
            x = np.array(window[::-1][: self.lags]).reshape(1, -1)  # lag_1 primero
            value = float(self.estimator_.predict(x)[0])
            preds.append(value)
            window.append(value)
        return np.array(preds)


class StatsmodelsForecaster(BaseEstimator):
    """Classical statsmodels models: "ets" (Holt-Winters) or "arima".

    Requires ``pip install ml4legos[timeseries]``.
    """

    def __init__(self, method: str = "ets", sp: int | None = None, order=(1, 1, 1)):
        self.method = method
        self.sp = sp
        self.order = order

    def fit(self, y):
        arr = _as_array(y)
        try:
            from statsmodels.tsa.arima.model import ARIMA
            from statsmodels.tsa.holtwinters import ExponentialSmoothing
        except ImportError as exc:
            raise ImportError(
                "This forecaster needs statsmodels: pip install ml4legos[timeseries]"
            ) from exc
        if self.method == "ets":
            seasonal = "add" if self.sp and len(arr) >= 2 * self.sp else None
            model = ExponentialSmoothing(arr, trend="add", seasonal=seasonal,
                                         seasonal_periods=self.sp if seasonal else None)
        elif self.method == "arima":
            model = ARIMA(arr, order=self.order)
        else:
            raise ValueError("method must be 'ets' or 'arima'.")
        self.result_ = model.fit()
        return self

    def predict(self, horizon: int) -> np.ndarray:
        return np.asarray(self.result_.forecast(horizon))


# --- Catálogo ------------------------------------------------------------------

_t = TASK
register_model("naive", "Naive (last value)", lambda s: NaiveForecaster("last"), _t)
register_model("mean", "Historical mean", lambda s: NaiveForecaster("mean"), _t)
register_model("snaive", "Seasonal naive", lambda s: NaiveForecaster("seasonal"), _t)
register_model("lr", "Lags + Linear Regression", lambda s: LagForecaster(LinearRegression()), _t)
register_model("ridge", "Lags + Ridge", lambda s: LagForecaster(Ridge()), _t)
register_model("knn", "Lags + K Neighbors", lambda s: LagForecaster(KNeighborsRegressor()), _t)
register_model("rf", "Lags + Random Forest", lambda s: LagForecaster(RandomForestRegressor(random_state=s, n_jobs=-1)), _t)
register_model("gbr", "Lags + Gradient Boosting", lambda s: LagForecaster(GradientBoostingRegressor(random_state=s)), _t)


def _register_optional() -> None:
    try:
        import statsmodels  # noqa: F401

        register_model("ets", "Exponential Smoothing (ETS)", lambda s: StatsmodelsForecaster("ets"), _t)
        register_model("arima", "ARIMA(1,1,1)", lambda s: StatsmodelsForecaster("arima"), _t)
    except ImportError:
        pass


_register_optional()


# --- Evaluación ----------------------------------------------------------------

_METRICS = {"MAE": False, "RMSE": False, "MAPE (%)": False}


def forecast_metrics(y_true, y_pred) -> dict[str, float]:
    """MAE, RMSE and MAPE. MAPE ignores true values equal to zero."""
    yt, yp = np.asarray(y_true, float), np.asarray(y_pred, float)
    err = yt - yp
    nonzero = yt != 0
    mape = float(np.mean(np.abs(err[nonzero] / yt[nonzero])) * 100) if nonzero.any() else np.nan
    return {"MAE": float(np.mean(np.abs(err))), "RMSE": float(np.sqrt(np.mean(err**2))), "MAPE (%)": mape}


def backtest(forecaster, y, horizon: int, folds: int = 3) -> pd.DataFrame:
    """Evaluate a forecaster with an expanding window.

    In each fold it is trained on everything before and the next ``horizon``
    observations are predicted. Returns the metrics of each fold.
    """
    arr = _as_array(y)
    n = len(arr)
    first_cut = n - horizon * folds
    if first_cut < 2:
        raise ValueError(
            f"The series ({n} observations) is too short for {folds} folds of {horizon}. "
            "Reduce folds or horizon."
        )
    rows = []
    for i in range(folds):
        cut = first_cut + i * horizon
        model = clone(forecaster).fit(arr[:cut])
        pred = model.predict(horizon)
        rows.append({"Fold": i + 1, "Train size": cut, **forecast_metrics(arr[cut: cut + horizon], pred)})
    return pd.DataFrame(rows).set_index("Fold")


def compare_forecasters(
    y,
    horizon: int = 12,
    folds: int = 3,
    lags: int | None = None,
    sp: int | None = None,
    include: list[str] | None = None,
    exclude: list[str] | None = None,
    sort: str = "RMSE",
    n_select: int = 1,
    seed: int | None = 42,
    errors: str = "ignore",
    verbose: bool = False,
) -> Leaderboard:
    """Compare the forecasters in the catalogue with backtesting.

    The forecasters in ``top`` are returned already trained on the whole series,
    ready for ``predict(horizon)``.

    Parameters
    ----------
    y
        Time series ordered in time.
    horizon
        How many observations ahead to forecast.
    folds
        Number of backtesting blocks.
    lags
        Lags of the regression-based forecasters (12 by default).
    sp
        Seasonal period (12 monthly, 7 daily with weekly cycle...). Affects
        "snaive" and ETS.
    sort
        "MAE", "RMSE" or "MAPE (%)" (lower is better).
    """
    if errors not in ("ignore", "raise"):
        raise ValueError("errors must be 'ignore' or 'raise'.")
    if sort not in _METRICS:
        raise ValueError(f"Metric '{sort}' is not available. Use one of: {list(_METRICS)}.")
    arr = _as_array(y)

    catalog = _select(get_models(TASK), include, exclude)
    rows, models, failures = [], {}, {}
    for model_id, spec in catalog.items():
        model = spec.factory(seed)
        params = model.get_params()
        if lags is not None and "lags" in params:
            model.set_params(lags=lags)
        if sp is not None and "sp" in params:
            model.set_params(sp=sp)
        start = time.perf_counter()
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                scores = backtest(model, arr, horizon, folds).mean()
        except Exception as exc:  # noqa: BLE001
            if errors == "raise":
                raise
            failures[model_id] = str(exc)
            if verbose:
                print(f"[ml4legos] {spec.name} failed: {exc}")
            continue
        rows.append({"ID": model_id, "Model": spec.name,
                     **{m: float(scores[m]) for m in _METRICS},
                     "Time (s)": round(time.perf_counter() - start, 3)})
        models[model_id] = model

    if not rows:
        raise RuntimeError(
            "No forecaster could be evaluated. Run again with errors='raise' to see the error."
        )
    table = pd.DataFrame(rows).set_index("ID").sort_values(sort, na_position="last").round(4)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        top = [clone(models[i]).fit(arr) for i in table.index[:n_select]]
    return Leaderboard(table, top, sort, False, failures)
