"""Data utilities: split into training, validation and test.

Adapted from ``split_sample`` (github.com/ia4legos/MachineLearning, preprocesar.py).
The split is always done BEFORE preprocessing: the preprocessing is then fitted
on the training set only (for example with ``make_preprocessor(X_train)``), so
there is no information leakage from the test set.
"""

from __future__ import annotations

import warnings
from typing import NamedTuple

import pandas as pd
from sklearn.model_selection import train_test_split


class SplitResult(NamedTuple):
    """Result of ``split_sample`` with ``return_xy=True``.

    It can be unpacked as a tuple::

        X_train, X_test, y_train, y_test = split_sample(df, "y", return_xy=True)

    With ``validation_size`` there are also ``X_val`` and ``y_val`` (see ``split_sample``).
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
    """Numeric target with more than 20 distinct values: treated as continuous."""
    return (
        pd.api.types.is_numeric_dtype(y) and not pd.api.types.is_bool_dtype(y) and y.nunique() > 20
    )


def _can_stratify(y: pd.Series, n_parts: int) -> tuple[bool, str]:
    """Say whether stratifying by ``y`` is possible and, if not, why."""
    if _is_continuous(y):
        return False, "the target is continuous, typical of regression"
    counts = y.value_counts()
    if (counts < n_parts).any():
        rare = list(counts[counts < n_parts].index[:5])
        return False, f"some classes have fewer than {n_parts} cases: {rare}"
    return True, ""


def split_sample(
    df: pd.DataFrame,
    target: str,
    train_size: float = 0.8,
    stratify: bool = True,
    seed: int | None = 42,
    validation_size: float = 0.0,
    return_xy: bool = False,
    verbose: bool = False,
):
    """Split a DataFrame into training and test (and, optionally, validation).

    The original row indices are kept, so each case can be located in ``df``.

    Parameters
    ----------
    df
        Full data, with the target column.
    target
        Name of the target column.
    train_size
        Proportion for training (between 0 and 1). The rest is test, or
        validation + test if ``validation_size`` is given.
    stratify
        If True, keeps the proportion of each target class in every set. If that
        is not possible (continuous target or classes with very few cases), it
        warns and splits without stratifying.
    seed
        Seed so that the split is reproducible.
    validation_size
        Proportion of the total for validation, taken from the non-training part.
        For example ``train_size=0.7, validation_size=0.15`` gives
        70 % / 15 % / 15 %. With 0 (default) there is no validation set.
    return_xy
        False (default): returns DataFrames with the target column,
        ``(train, test)`` or ``(train, val, test)``.
        True: returns the predictors and the target separately,
        ``X_train, X_test, y_train, y_test`` (or with ``X_val`` and ``y_val``).
    verbose
        If True, prints the size of each set and the distribution of the target.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame.")
    if target not in df.columns:
        raise KeyError(
            f"The target column '{target}' is not in the data. Available columns: {list(df.columns)}."
        )
    if not 0 < train_size < 1:
        raise ValueError(f"train_size must be between 0 and 1 (got: {train_size}).")
    if not 0 <= validation_size < 1 - train_size:
        raise ValueError(
            f"validation_size must be between 0 and {1 - train_size:.2f} (1 - train_size); "
            f"got: {validation_size}."
        )
    if df[target].isna().any():
        raise ValueError(
            f"The target column '{target}' has {int(df[target].isna().sum())} missing values. "
            "Remove those rows before splitting, for example with df.dropna(subset=[target])."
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
                f"Cannot stratify by '{target}' ({reason}). Splitting without stratification.",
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
            raise ValueError("validation_size leaves an empty validation or test set.")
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
    parts = [("Train", y_train)] + ([("Validation", y_val)] if y_val is not None else []) + [("Test", y_test)]
    n = len(y)
    print(f"{'Stratified' if stratified else 'Not stratified'} by '{target}'.")
    for name, part in parts:
        print(f"  {name:<13} {len(part):>7} rows ({100 * len(part) / n:.1f} %)")
    is_classes = not _is_continuous(y)
    if is_classes and y.nunique() <= 10:
        table = pd.DataFrame({name: part.value_counts(normalize=True) for name, part in parts})
        print("  Share of each class (%):")
        print((100 * table).round(1).to_string().replace("\n", "\n    ").join(["    ", ""]))
