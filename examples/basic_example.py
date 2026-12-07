"""Ejemplo mínimo de ML4legos.

Ejecuta:  python examples/basic_example.py
"""

from sklearn.datasets import load_breast_cancer, load_diabetes

from ml4legos import ClassificationExperiment, RegressionExperiment, list_models

# --- Clasificación ---------------------------------------------------------------
df = load_breast_cancer(as_frame=True).frame
exp = ClassificationExperiment(target="target", folds=5, seed=123)
exp.setup(df)
board = exp.compare_models()
print("Clasificación: métricas medias de la validación cruzada (5 pliegues)")
print(board.table(), "\n")
print("Mejor modelo:", board.best.named_steps["model"], "\n")

# --- Regresión -------------------------------------------------------------------
df = load_diabetes(as_frame=True).frame
exp = RegressionExperiment(target="target", folds=5, seed=123).setup(df)
print(exp.summary(), "\n")
board = exp.compare_models(sort="RMSE", n_select=3)
print("Regresión: métricas medias de la validación cruzada")
print(board.table(), "\n")

print("Modelos disponibles para regresión:")
print(list_models("regression"))
