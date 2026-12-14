"""Task workflows: they store the configuration, the data and the preprocessing.

There is no global state: each object is independent. They are shortcuts over the
standalone functions (``make_preprocessor``, ``compare_models``), which can also
be used separately.
"""

from __future__ import annotations

import pandas as pd

from . import compare
from .data import split_sample
from .preprocessing import build_preprocessor, infer_column_types


class _Workflow:
    """Common base. Use ``Classification`` or ``Regression``."""

    task: str = ""

    def __init__(
        self,
        target: str,
        train_size: float = 0.7,
        folds: int = 10,
        seed: int | None = 42,
        numeric_features: list[str] | None = None,
        categorical_features: list[str] | None = None,
        ignore_features: list[str] | None = None,
        numeric_imputation: str = "median",
        categorical_imputation: str = "mode",
        normalize: bool = True,
        custom_steps: list[tuple[str, object]] | None = None,
    ) -> None:
        """Configure the workflow (the data are passed later to ``setup``).

        Parameters
        ----------
        target
            Name of the column to predict.
        train_size
            Proportion for training; the rest is kept for the final test.
        folds
            Number of cross-validation folds.
        seed
            Seed so that everything is reproducible.
        numeric_features, categorical_features, ignore_features
            Lists of columns to force their type or exclude them.
        numeric_imputation, categorical_imputation
            "mean", "median" or "mode".
        custom_steps
            Custom transformers ``[(name, transformer)]`` added at the end of
            the preprocessing.
        """
        self.target = target
        self.train_size = train_size
        self.folds = folds
        self.seed = seed
        self.numeric_features = numeric_features
        self.categorical_features = categorical_features
        self.ignore_features = ignore_features
        self.numeric_imputation = numeric_imputation
        self.categorical_imputation = categorical_imputation
        self.normalize = normalize
        self.custom_steps = custom_steps
        self._is_setup = False

    # ------------------------------------------------------------------ setup
    def setup(self, data: pd.DataFrame):
        """Split into training and test and build the preprocessing. Returns the object itself."""
        if self.target not in data.columns:
            raise KeyError(
                f"The target column '{self.target}' is not in the data. "
                f"Available columns: {list(data.columns)}."
            )
        # SUPOSICIÓN: las filas sin valor en el objetivo se descartan.
        data = data.dropna(subset=[self.target])
        X = data.drop(columns=[self.target])
        y = data[self.target]

        self.numeric_columns, self.categorical_columns = infer_column_types(
            X, self.numeric_features, self.categorical_features, self.ignore_features
        )
        X = X[self.numeric_columns + self.categorical_columns]

        self.X_train, self.X_test, self.y_train, self.y_test = split_sample(
            pd.concat([X, y], axis=1), self.target, train_size=self.train_size,
            stratify=self.task == "classification", seed=self.seed, return_xy=True,
        )
        self.preprocessor = build_preprocessor(
            self.numeric_columns,
            self.categorical_columns,
            numeric_imputation=self.numeric_imputation,
            categorical_imputation=self.categorical_imputation,
            normalize=self.normalize,
            custom_steps=self.custom_steps,
        )
        self._is_setup = True
        return self

    def summary(self) -> pd.DataFrame:
        """Summary of the preparation, similar to the table PyCaret shows."""
        self._check_setup()
        rows = {
            "Target": self.target,
            "Task": self.task,
            "Train rows": len(self.X_train),
            "Test rows": len(self.X_test),
            "Numeric features": len(self.numeric_columns),
            "Categorical features": len(self.categorical_columns),
            "Folds": self.folds,
            "Seed": self.seed,
        }
        return pd.DataFrame.from_dict(rows, orient="index", columns=["Value"])

    # --------------------------------------------------------- compare_models
    def compare_models(
        self,
        include: list[str] | None = None,
        exclude: list[str] | None = None,
        sort: str | None = None,
        n_select: int = 1,
        n_jobs: int | None = None,
        errors: str = "ignore",
        verbose: bool = False,
    ) -> compare.Leaderboard:
        """Compare the catalogue models with cross-validation.

        Returns a ``Leaderboard``: ``.table()`` with the metrics,
        ``.best`` with the best Pipeline already trained, and ``.plot()``.
        """
        self._check_setup()
        return compare.compare_task_models(
            self.X_train, self.y_train, self.task,
            preprocessor=self.preprocessor,
            include=include, exclude=exclude, sort=sort,
            n_select=n_select, folds=self.folds, seed=self.seed,
            n_jobs=n_jobs, errors=errors, verbose=verbose,
        )

    def _check_setup(self) -> None:
        if not self._is_setup:
            raise RuntimeError("Run setup(data) before this step.")


class Classification(_Workflow):
    """Classification workflow (target with classes)."""

    task = "classification"


class Regression(_Workflow):
    """Regression workflow (continuous numeric target)."""

    task = "regression"


# --- Tareas sin variable objetivo ------------------------------------------------


class _Unsupervised:
    """Base for clustering and dimensionality reduction: uses all the data."""

    def __init__(
        self,
        seed: int | None = 42,
        numeric_features: list[str] | None = None,
        categorical_features: list[str] | None = None,
        ignore_features: list[str] | None = None,
        numeric_imputation: str = "median",
        categorical_imputation: str = "mode",
        normalize: bool = True,
        custom_steps: list[tuple[str, object]] | None = None,
    ) -> None:
        self.seed = seed
        self.numeric_features = numeric_features
        self.categorical_features = categorical_features
        self.ignore_features = ignore_features
        self.numeric_imputation = numeric_imputation
        self.categorical_imputation = categorical_imputation
        self.normalize = normalize
        self.custom_steps = custom_steps
        self._is_setup = False

    def setup(self, data: pd.DataFrame):
        """Infer the column types and build the preprocessing. Returns the object itself."""
        self.numeric_columns, self.categorical_columns = infer_column_types(
            data, self.numeric_features, self.categorical_features, self.ignore_features
        )
        self.X = data[self.numeric_columns + self.categorical_columns]
        self.preprocessor = build_preprocessor(
            self.numeric_columns,
            self.categorical_columns,
            numeric_imputation=self.numeric_imputation,
            categorical_imputation=self.categorical_imputation,
            normalize=self.normalize,
            custom_steps=self.custom_steps,
        )
        self._is_setup = True
        return self

    def summary(self) -> pd.DataFrame:
        self._check_setup()
        rows = {
            "Task": self.task,
            "Rows": len(self.X),
            "Numeric features": len(self.numeric_columns),
            "Categorical features": len(self.categorical_columns),
            "Seed": self.seed,
        }
        return pd.DataFrame.from_dict(rows, orient="index", columns=["Value"])

    def _check_setup(self) -> None:
        if not self._is_setup:
            raise RuntimeError("Run setup(data) before this step.")


class Clustering(_Unsupervised):
    """Clustering workflow: compares models and helps choose the number of clusters."""

    task = "clustering"

    def __init__(self, n_clusters: int = 3, **kwargs) -> None:
        """``n_clusters``: default number of clusters. The rest, as in ``Classification``
        (except ``target``, ``train_size`` and ``folds``, which do not exist here)."""
        super().__init__(**kwargs)
        self.n_clusters = n_clusters

    def compare_models(self, y=None, **kwargs):
        """Call ``ml4legos.clustering.compare_clusterings`` with the prepared data.

        ``y`` (optional) are true labels used only for evaluation (ARI, NMI).
        """
        from .clustering import compare_clusterings

        self._check_setup()
        kwargs.setdefault("n_clusters", self.n_clusters)
        kwargs.setdefault("seed", self.seed)
        return compare_clusterings(self.X, preprocessor=self.preprocessor, y=y, **kwargs)

    def choose_k(self, k_range=range(2, 11), model: str = "kmeans") -> pd.DataFrame:
        """Metrics per number of clusters (see ``ml4legos.clustering.choose_k``)."""
        from .clustering import choose_k

        self._check_setup()
        return choose_k(self.X, self.preprocessor, k_range=k_range, model=model, seed=self.seed)

    def profile(self, pipeline) -> pd.DataFrame:
        """Means of the numeric variables per cluster for a fitted pipeline."""
        from .clustering import _fit_labels, cluster_profile

        self._check_setup()
        model = pipeline.steps[-1][1]
        labels = getattr(model, "labels_", None)
        if labels is None or len(labels) != len(self.X):
            labels = _fit_labels(pipeline, self.X)
        return cluster_profile(self.X, labels)


class DimensionalityReduction(_Unsupervised):
    """Dimensionality reduction workflow: linear methods and manifold learning."""

    task = "dimensionality_reduction"

    def __init__(self, n_components: int = 2, **kwargs) -> None:
        """``n_components``: dimension of the projection. The rest, as in ``Clustering``."""
        super().__init__(**kwargs)
        self.n_components = n_components

    def compare_models(self, **kwargs):
        """Call ``ml4legos.decomposition.compare_embeddings`` with the prepared data."""
        from .decomposition import compare_embeddings

        self._check_setup()
        kwargs.setdefault("n_components", self.n_components)
        kwargs.setdefault("seed", self.seed)
        return compare_embeddings(self.X, preprocessor=self.preprocessor, **kwargs)

    def project(self, pipeline) -> pd.DataFrame:
        """Projection of the prepared data with a pipeline from the ``Leaderboard``."""
        self._check_setup()
        emb = pipeline.fit_transform(self.X)
        cols = [f"Component {i + 1}" for i in range(emb.shape[1])]
        return pd.DataFrame(emb, columns=cols, index=self.X.index)


# --- Series temporales -----------------------------------------------------------


class TimeSeries:
    """Univariate time series workflow.

    ``setup`` sorts by the time column (if given) and holds out the last
    ``horizon`` observations as the final test.
    """

    task = "timeseries"

    def __init__(
        self,
        target: str,
        horizon: int = 12,
        folds: int = 3,
        time_column: str | None = None,
        lags: int | None = None,
        sp: int | None = None,
        seed: int | None = 42,
    ) -> None:
        self.target = target
        self.horizon = horizon
        self.folds = folds
        self.time_column = time_column
        self.lags = lags
        self.sp = sp
        self.seed = seed
        self._is_setup = False

    def setup(self, data: pd.DataFrame):
        """Prepare the series and hold out the final test. Returns the object itself."""
        if self.target not in data.columns:
            raise KeyError(
                f"The target column '{self.target}' is not in the data. "
                f"Available columns: {list(data.columns)}."
            )
        df = data
        if self.time_column is not None:
            if self.time_column not in data.columns:
                raise KeyError(f"The time column '{self.time_column}' is not in the data.")
            df = data.sort_values(self.time_column).set_index(self.time_column)
        y = df[self.target]
        if y.isna().any():
            raise ValueError("The series has missing values. Impute or interpolate before setup.")
        if len(y) <= 2 * self.horizon:
            raise ValueError(f"The series ({len(y)} observations) is too short for horizon={self.horizon}.")
        self.y = y
        self.y_train, self.y_test = y.iloc[: -self.horizon], y.iloc[-self.horizon:]
        self._is_setup = True
        return self

    def summary(self) -> pd.DataFrame:
        self._check_setup()
        rows = {
            "Target": self.target,
            "Task": self.task,
            "Train observations": len(self.y_train),
            "Test observations": len(self.y_test),
            "Horizon": self.horizon,
            "Backtest folds": self.folds,
            "Seed": self.seed,
        }
        return pd.DataFrame.from_dict(rows, orient="index", columns=["Value"])

    def compare_models(self, **kwargs):
        """Call ``ml4legos.timeseries.compare_forecasters`` on the training part."""
        from .timeseries import compare_forecasters

        self._check_setup()
        for key in ("horizon", "folds", "lags", "sp", "seed"):
            kwargs.setdefault(key, getattr(self, key))
        return compare_forecasters(self.y_train, **kwargs)

    def evaluate(self, forecaster) -> pd.DataFrame:
        """Metrics of the forecaster (already trained with ``y_train``) on the final test."""
        from .timeseries import forecast_metrics

        self._check_setup()
        pred = forecaster.predict(len(self.y_test))
        return pd.DataFrame(forecast_metrics(self.y_test, pred), index=["Test"])

    def _check_setup(self) -> None:
        if not self._is_setup:
            raise RuntimeError("Run setup(data) before this step.")
