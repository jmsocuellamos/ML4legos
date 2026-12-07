"""Ejemplo mínimo de ML4legos.

Ejecuta:  python examples/ejemplo_basico.py
"""

from sklearn.datasets import load_breast_cancer, load_diabetes

from ml4legos import ExperimentoClasificacion, ExperimentoRegresion, listar_modelos

# --- Clasificación ---------------------------------------------------------------
df = load_breast_cancer(as_frame=True).frame
exp = ExperimentoClasificacion(objetivo="target", pliegues=5, semilla=123)
exp.preparar(df)
resultado = exp.comparar_modelos()
print("Clasificación: métricas medias de la validación cruzada (5 pliegues)")
print(resultado.tabla(), "\n")
print("Mejor modelo:", resultado.mejor.named_steps["modelo"], "\n")

# --- Regresión -------------------------------------------------------------------
df = load_diabetes(as_frame=True).frame
exp = ExperimentoRegresion(objetivo="target", pliegues=5, semilla=123).preparar(df)
print(exp.resumen(), "\n")
resultado = exp.comparar_modelos(ordenar_por="RMSE", mejores=3)
print("Regresión: métricas medias de la validación cruzada")
print(resultado.tabla(), "\n")

print("Modelos disponibles para regresión:")
print(listar_modelos("regresion"))
