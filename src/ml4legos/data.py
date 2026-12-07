"""Utilidades de datos: división en entrenamiento, validación y test.

Adaptado de ``split_sample`` (github.com/ia4legos/MachineLearning, preprocesar.py).
La división se hace siempre ANTES de preprocesar: el preprocesado se ajusta
después solo con el conjunto de entrenamiento (por ejemplo con
``make_preprocessor(X_train)``), así no hay fuga de información del test.
"""

from __future__ import annotations

import warnings
from typing import NamedTuple

import pandas as pd
from sklearn.model_selection import train_test_split


class SplitResult(NamedTuple):
    """Resultado de ``split_sample`` con ``return_xy=True``.

    Se puede desempaquetar como una tupla::

        X_train, X_test, y_train, y_test = split_sample(df, "y", return_xy=True)

    Con ``validation_size`` hay además ``X_val`` e ``y_val`` (ver ``split_sample``).
    """

    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series


class SplitResultWithValidation(NamedTuple):
    X_train: pd.DataFrame
    X_val: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_val: pd.Series
    y_test: pd.Series


def _is_continuous(y: pd.Series) -> bool:
    """Objetivo numérico con más de 20 valores distintos: se trata como continuo."""
    return (
        pd.api.types.is_numeric_dtype(y) and not pd.api.types.is_bool_dtype(y) and y.nunique() > 20
    )


def _can_stratify(y: pd.Series, n_parts: int) -> tuple[bool, str]:
    """Indica si se puede estratificar por ``y`` y, si no, por qué."""
    if _is_continuous(y):
        return False, "el objetivo es continuo, propio de regresión"
    counts = y.value_counts()
    if (counts < n_parts).any():
        rare = list(counts[counts < n_parts].index[:5])
        return False, f"hay clases con menos de {n_parts} casos: {rare}"
    return True, ""


def split_sample(
    df: pd.DataFrame,
    target: str,
    train_size: float = 0.8,
    stratify: bool = True,
    seed: int | None = None,
    validation_size: float = 0.0,
    return_xy: bool = False,
    verbose: bool = False,
):
    """Divide un DataFrame en entrenamiento y test (y, opcionalmente, validación).

    Los índices originales de las filas se conservan, para poder localizar cada
    caso en ``df``.

    Parameters
    ----------
    df
        Datos completos, con la columna objetivo.
    target
        Nombre de la columna objetivo.
    train_size
        Proporción para entrenamiento (entre 0 y 1). El resto es test, o
        validación + test si se indica ``validation_size``.
    stratify
        Si es True, mantiene la proporción de cada clase del objetivo en todos los
        conjuntos. Si no se puede (objetivo continuo o clases con muy pocos casos),
        avisa y divide sin estratificar.
    seed
        Semilla para que la división sea reproducible.
    validation_size
        Proporción del total para validación, que se toma de la parte que no es
        entrenamiento. Por ejemplo ``train_size=0.7, validation_size=0.15`` da
        70 % / 15 % / 15 %. Con 0 (por defecto) no hay validación.
    return_xy
        False (por defecto): devuelve DataFrames con la columna objetivo,
        ``(train, test)`` o ``(train, val, test)``.
        True: devuelve los predictores y el objetivo por separado,
        ``X_train, X_test, y_train, y_test`` (o con ``X_val`` e ``y_val``).
    verbose
        Si es True, imprime el tamaño de cada conjunto y la distribución del objetivo.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df debe ser un DataFrame de pandas.")
    if target not in df.columns:
        raise KeyError(
            f"La columna objetivo '{target}' no está en los datos. Columnas disponibles: {list(df.columns)}."
        )
    if not 0 < train_size < 1:
        raise ValueError(f"train_size debe estar entre 0 y 1 (recibido: {train_size}).")
    if not 0 <= validation_size < 1 - train_size:
        raise ValueError(
            f"validation_size debe estar entre 0 y {1 - train_size:.2f} (1 - train_size); "
            f"recibido: {validation_size}."
        )
    if df[target].isna().any():
        raise ValueError(
            f"La columna objetivo '{target}' tiene {int(df[target].isna().sum())} valores perdidos. "
            "Elimina esas filas antes de dividir, por ejemplo con df.dropna(subset=[target])."
        )

    X = df.drop(columns=[target])
    y = df[target]
    with_val = validation_size > 0
    n_parts = 3 if with_val else 2

    use_strata = stratify
    if stratify:
        ok, reason = _can_stratify(y, n_parts)
        if not ok:
            warnings.warn(
                f"No se puede estratificar por '{target}' ({reason}). Se divide sin estratificar.",
                stacklevel=2,
            )
            use_strata = False

    X_train, X_rest, y_train, y_rest = train_test_split(
        X, y, train_size=train_size, random_state=seed, stratify=y if use_strata else None
    )
    if with_val:
        # Número de filas exacto para evitar errores de redondeo (0.15 / 0.3 = 0.4999...).
        n_val = round(validation_size * len(df))
        if not 0 < n_val < len(y_rest):
            raise ValueError("validation_size deja un conjunto de validación o de test vacío.")
        X_val, X_test, y_val, y_test = train_test_split(
            X_rest, y_rest, train_size=n_val, random_state=seed,
            stratify=y_rest if use_strata else None,
        )
    else:
        X_val = y_val = None
        X_test, y_test = X_rest, y_rest

    if verbose:
        _print_summary(target, use_strata, y, y_train, y_val, y_test)

    if return_xy:
        if with_val:
            return SplitResultWithValidation(X_train, X_val, X_test, y_train, y_val, y_test)
        return SplitResult(X_train, X_test, y_train, y_test)

    train = pd.concat([X_train, y_train], axis=1)
    test = pd.concat([X_test, y_test], axis=1)
    if with_val:
        return train, pd.concat([X_val, y_val], axis=1), test
    return train, test


def _print_summary(target, stratified, y, y_train, y_val, y_test) -> None:
    parts = [("Entrenamiento", y_train)] + ([("Validación", y_val)] if y_val is not None else []) + [("Test", y_test)]
    n = len(y)
    print(f"{'Estratificado' if stratified else 'Sin estratificar'} por '{target}'.")
    for name, part in parts:
        print(f"  {name:<13} {len(part):>7} filas ({100 * len(part) / n:.1f} %)")
    is_classes = not _is_continuous(y)
    if is_classes and y.nunique() <= 10:
        table = pd.DataFrame({name: part.value_counts(normalize=True) for name, part in parts})
        print("  Proporción de cada clase:")
        print((100 * table).round(1).to_string().replace("\n", "\n    ").join(["    ", ""]))
