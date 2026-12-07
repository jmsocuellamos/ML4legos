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
