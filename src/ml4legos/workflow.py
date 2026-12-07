"""Flujos de trabajo por tarea: guardan la configuración, los datos y el preprocesado.

No hay estado global: cada objeto es independiente. Son atajos sobre las
funciones libres (``make_preprocessor``, ``compare_models``), que se pueden
usar también por separado.
"""

from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split

from . import compare
from .preprocessing import build_preprocessor, infer_column_types


class _Workflow:
    """Base común. Usa ``Classification`` o ``Regression``."""

    task: str = ""

    def __init__(
        self,
        target: str,
        train_size: float = 0.7,
        folds: int = 10,
        seed: int | None = None,
        numeric_features: list[str] | None = None,
        categorical_features: list[str] | None = None,
        ignore_features: list[str] | None = None,
        numeric_imputation: str = "mean",
        categorical_imputation: str = "mode",
        normalize: bool = True,
        custom_steps: list[tuple[str, object]] | None = None,
    ) -> None:
        """Configura el flujo (los datos se pasan después a ``setup``).

        Parámetros
        ----------
        target
            Nombre de la columna que se quiere predecir.
        train_size
            Proporción para entrenamiento; el resto queda para la prueba final.
        folds
            Número de pliegues de la validación cruzada.
        seed
            Semilla para que todo sea reproducible.
        numeric_features, categorical_features, ignore_features
            Listas de columnas para forzar su tipo o excluirlas.
        numeric_imputation, categorical_imputation
            "mean", "median" o "mode".
        custom_steps
            Transformadores propios ``[(nombre, transformador)]`` que se añaden
            al final del preprocesado.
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
        """Divide en entrenamiento y prueba y monta el preprocesado. Devuelve el propio objeto."""
        if self.target not in data.columns:
            raise KeyError(
                f"La columna objetivo '{self.target}' no está en los datos. "
                f"Columnas disponibles: {list(data.columns)}."
            )
        # SUPOSICIÓN: las filas sin valor en el objetivo se descartan.
        data = data.dropna(subset=[self.target])
        X = data.drop(columns=[self.target])
        y = data[self.target]

        self.numeric_columns, self.categorical_columns = infer_column_types(
            X, self.numeric_features, self.categorical_features, self.ignore_features
        )
        X = X[self.numeric_columns + self.categorical_columns]

        stratify = y if self.task == "classification" else None
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, train_size=self.train_size, random_state=self.seed, stratify=stratify,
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
        """Resumen de la preparación, parecido a la tabla que muestra PyCaret."""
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
        """Compara los modelos del catálogo con validación cruzada.

        Devuelve un ``Leaderboard``: ``.table()`` con las métricas,
        ``.best`` con el mejor Pipeline ya entrenado y ``.plot()``.
        """
        self._check_setup()
        return compare.compare_models(
            self.X_train, self.y_train, self.task,
            preprocessor=self.preprocessor,
            include=include, exclude=exclude, sort=sort,
            n_select=n_select, folds=self.folds, seed=self.seed,
            n_jobs=n_jobs, errors=errors, verbose=verbose,
        )

    def _check_setup(self) -> None:
        if not self._is_setup:
            raise RuntimeError("Antes de este paso ejecuta setup(data).")


class Classification(_Workflow):
    """Flujo de clasificación (objetivo con clases)."""

    task = "classification"


class Regression(_Workflow):
    """Flujo de regresión (objetivo numérico continuo)."""

    task = "regression"


# --- Tareas sin variable objetivo ------------------------------------------------


class _Unsupervised:
    """Base para clustering y reducción de la dimensión: usa todos los datos."""

    def __init__(
        self,
        seed: int | None = None,
        numeric_features: list[str] | None = None,
        categorical_features: list[str] | None = None,
        ignore_features: list[str] | None = None,
        numeric_imputation: str = "mean",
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
        """Infiere los tipos de columna y monta el preprocesado. Devuelve el propio objeto."""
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
            raise RuntimeError("Antes de este paso ejecuta setup(data).")


class Clustering(_Unsupervised):
    """Flujo de clustering: compara modelos y ayuda a elegir el número de grupos."""

    task = "clustering"

    def __init__(self, n_clusters: int = 3, **kwargs) -> None:
        """``n_clusters``: número de grupos por defecto. El resto, como en ``Classification``
        (salvo ``target``, ``train_size`` y ``folds``, que aquí no existen)."""
        super().__init__(**kwargs)
        self.n_clusters = n_clusters

    def compare_models(self, y=None, **kwargs):
        """Llama a ``ml4legos.clustering.compare_clusterings`` con los datos preparados.

        ``y`` (opcional) son etiquetas reales solo para evaluar (ARI, NMI).
        """
        from .clustering import compare_clusterings

        self._check_setup()
        kwargs.setdefault("n_clusters", self.n_clusters)
        kwargs.setdefault("seed", self.seed)
        return compare_clusterings(self.X, preprocessor=self.preprocessor, y=y, **kwargs)

    def choose_k(self, k_range=range(2, 11), model: str = "kmeans") -> pd.DataFrame:
        """Métricas por número de grupos (ver ``ml4legos.clustering.choose_k``)."""
        from .clustering import choose_k

        self._check_setup()
        return choose_k(self.X, self.preprocessor, k_range=k_range, model=model, seed=self.seed)

    def profile(self, pipeline) -> pd.DataFrame:
        """Medias de las variables numéricas por grupo para un pipeline ajustado."""
        from .clustering import _fit_labels, cluster_profile

        self._check_setup()
        model = pipeline.steps[-1][1]
        labels = getattr(model, "labels_", None)
        if labels is None or len(labels) != len(self.X):
            labels = _fit_labels(pipeline, self.X)
        return cluster_profile(self.X, labels)


class DimensionalityReduction(_Unsupervised):
    """Flujo de reducción de la dimensión: métodos lineales y manifold learning."""

    task = "dimensionality_reduction"

    def __init__(self, n_components: int = 2, **kwargs) -> None:
        """``n_components``: dimensión de la proyección. El resto, como en ``Clustering``."""
        super().__init__(**kwargs)
        self.n_components = n_components

    def compare_models(self, **kwargs):
        """Llama a ``ml4legos.decomposition.compare_embeddings`` con los datos preparados."""
        from .decomposition import compare_embeddings

        self._check_setup()
        kwargs.setdefault("n_components", self.n_components)
        kwargs.setdefault("seed", self.seed)
        return compare_embeddings(self.X, preprocessor=self.preprocessor, **kwargs)

    def project(self, pipeline) -> pd.DataFrame:
        """Proyección de los datos preparados con un pipeline del ``Leaderboard``."""
        self._check_setup()
        emb = pipeline.fit_transform(self.X)
        cols = [f"Component {i + 1}" for i in range(emb.shape[1])]
        return pd.DataFrame(emb, columns=cols, index=self.X.index)


# --- Series temporales -----------------------------------------------------------


class TimeSeries:
    """Flujo de series temporales univariantes.

    ``setup`` ordena por la columna de tiempo (si se indica) y reserva las
    últimas ``horizon`` observaciones como prueba final.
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
        seed: int | None = None,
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
        """Prepara la serie y separa la prueba final. Devuelve el propio objeto."""
        if self.target not in data.columns:
            raise KeyError(
                f"La columna objetivo '{self.target}' no está en los datos. "
                f"Columnas disponibles: {list(data.columns)}."
            )
        df = data
        if self.time_column is not None:
            if self.time_column not in data.columns:
                raise KeyError(f"La columna de tiempo '{self.time_column}' no está en los datos.")
            df = data.sort_values(self.time_column).set_index(self.time_column)
        y = df[self.target]
        if y.isna().any():
            raise ValueError("La serie tiene valores perdidos. Imputa o interpola antes de setup.")
        if len(y) <= 2 * self.horizon:
            raise ValueError(f"La serie ({len(y)} observaciones) es corta para horizon={self.horizon}.")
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
        """Llama a ``ml4legos.timeseries.compare_forecasters`` sobre la parte de entrenamiento."""
        from .timeseries import compare_forecasters

        self._check_setup()
        for key in ("horizon", "folds", "lags", "sp", "seed"):
            kwargs.setdefault(key, getattr(self, key))
        return compare_forecasters(self.y_train, **kwargs)

    def evaluate(self, forecaster) -> pd.DataFrame:
        """Métricas del previsor (ya entrenado con ``y_train``) sobre la prueba final."""
        from .timeseries import forecast_metrics

        self._check_setup()
        pred = forecaster.predict(len(self.y_test))
        return pd.DataFrame(forecast_metrics(self.y_test, pred), index=["Test"])

    def _check_setup(self) -> None:
        if not self._is_setup:
            raise RuntimeError("Antes de este paso ejecuta setup(data).")
