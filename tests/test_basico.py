import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import load_diabetes, load_iris, make_classification
from sklearn.linear_model import LogisticRegression

from ml4legos import (
    ExperimentoClasificacion,
    ExperimentoRegresion,
    TablaComparacion,
    comparar_modelos,
    listar_modelos,
    registrar_metrica,
    registrar_modelo,
)
from ml4legos.propias import MiTransformador


@pytest.fixture
def df_binario():
    X, y = make_classification(n_samples=200, n_features=5, random_state=0)
    df = pd.DataFrame(X, columns=[f"x{i}" for i in range(5)])
    df["color"] = np.random.default_rng(0).choice(["rojo", "verde", None], size=200)
    df.loc[::17, "x0"] = np.nan
    df["y"] = y
    return df


@pytest.fixture
def df_regresion():
    return load_diabetes(as_frame=True).frame


def test_preparar_infiere_tipos(df_binario):
    exp = ExperimentoClasificacion(objetivo="y", semilla=1, pliegues=3).preparar(df_binario)
    assert "color" in exp.columnas_categoricas
    assert "x0" in exp.columnas_numericas
    assert len(exp.X_entrenamiento) == 140
    assert exp.resumen().loc["Tarea", "Valor"] == "clasificacion"


def test_comparar_modelos_clasificacion(df_binario):
    exp = ExperimentoClasificacion(objetivo="y", semilla=1, pliegues=3).preparar(df_binario)
    res = exp.comparar_modelos(incluir=["lr", "dt", "rf"])
    assert isinstance(res, TablaComparacion)
    tabla = res.tabla()
    assert set(tabla.index) == {"lr", "dt", "rf"}
    assert {"Accuracy", "AUC", "F1", "Tiempo (s)"} <= set(tabla.columns)
    assert tabla["Accuracy"].is_monotonic_decreasing
    assert res.mejor.predict(exp.X_prueba).shape == (len(exp.X_prueba),)


def test_comparar_modelos_multiclase():
    df = load_iris(as_frame=True).frame
    exp = ExperimentoClasificacion(objetivo="target", semilla=0, pliegues=3).preparar(df)
    res = exp.comparar_modelos(incluir=["lr", "knn"])
    assert res.tabla()["AUC"].between(0, 1).all()


def test_regresion_ordena_por_error(df_regresion):
    exp = ExperimentoRegresion(objetivo="target", semilla=0, pliegues=3).preparar(df_regresion)
    res = exp.comparar_modelos(excluir=["gbr", "rf"], ordenar_por="RMSE", mejores=2)
    tabla = res.tabla()
    assert len(res.mejores) == 2
    assert tabla["RMSE"].is_monotonic_increasing
    assert (tabla["RMSE"] > 0).all()


def test_funcion_libre_sin_experimento(df_regresion):
    X, y = df_regresion.drop(columns="target"), df_regresion["target"]
    res = comparar_modelos(X, y, "regresion", incluir=["lr", "ridge"], pliegues=3, semilla=0)
    assert set(res.tabla().index) == {"lr", "ridge"}


def test_modelo_y_metrica_propios(df_binario):
    registrar_modelo("lr_c01", "LR C=0.1", lambda s: LogisticRegression(C=0.1),
                     "clasificacion", sobrescribir=True)
    registrar_metrica("Error", lambda yr, yp: float(np.mean(yr != yp)), "clasificacion",
                      mayor_es_mejor=False, sobrescribir=True)
    exp = ExperimentoClasificacion(
        objetivo="y", semilla=1, pliegues=3, pasos_propios=[("mio", MiTransformador())]
    ).preparar(df_binario)
    tabla = exp.comparar_modelos(incluir=["lr_c01"]).tabla()
    assert tabla.loc["lr_c01", "Error"] == pytest.approx(
        1 - tabla.loc["lr_c01", "Accuracy"], abs=1e-3
    )
    assert "lr_c01" in listar_modelos("clasificacion").index


def test_errores_claros(df_binario):
    with pytest.raises(RuntimeError, match="preparar"):
        ExperimentoClasificacion(objetivo="y").comparar_modelos()
    with pytest.raises(KeyError, match="no_existe"):
        ExperimentoClasificacion(objetivo="no_existe").preparar(df_binario)
    with pytest.raises(ValueError, match="clasificacion"):
        listar_modelos("classification")
