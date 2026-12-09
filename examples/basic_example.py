"""Ejemplo mínimo de ML4legos.

Ejecuta:  python examples/basic_example.py
"""

from sklearn.datasets import load_breast_cancer, load_diabetes
from sklearn.model_selection import train_test_split

from ml4legos import compare_task_models, list_models, make_preprocessor

# --- Clasificación ---------------------------------------------------------------
df = load_breast_cancer(as_frame=True).frame
X, y = df.drop(columns="target"), df["target"]
X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, random_state=123)

board = compare_task_models(X_train, y_train, "classification",
                       preprocessor=make_preprocessor(X_train), folds=5, seed=123)
print("Clasificación: métricas medias de la validación cruzada (5 pliegues)")
print(board.table(), "\n")
print("Mejor modelo:", board.best.named_steps["model"])
print("Accuracy en test:", round(board.best.score(X_test, y_test), 4), "\n")

# --- Regresión -------------------------------------------------------------------
df = load_diabetes(as_frame=True).frame
X, y = df.drop(columns="target"), df["target"]
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=123)

board = compare_task_models(X_train, y_train, "regression",
                       preprocessor=make_preprocessor(X_train),
                       sort="RMSE", n_select=3, folds=5, seed=123)
print("Regresión: métricas medias de la validación cruzada")
print(board.table(), "\n")

print("Modelos disponibles para regresión:")
print(list_models("regression"))

# --- Lo mismo con el flujo por tarea ----------------------------------------------
from ml4legos import Classification

df = load_breast_cancer(as_frame=True).frame
clf = Classification(target="target", folds=5, seed=123).setup(df)
print(clf.summary(), "\n")
print(clf.compare_models(include=["lr", "rf"]).table())
