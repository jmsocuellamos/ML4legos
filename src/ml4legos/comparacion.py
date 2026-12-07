"""Comparación de modelos con validación cruzada.

``comparar_modelos`` es una función libre que se puede usar sin experimento;
los experimentos solo la llaman con sus datos y su preprocesado.
"""

from __future__ import annotations

import time
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import KFold, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline

from .evaluacion import obtener_metricas
from .modelos import obtener_modelos

_ORDEN_POR_DEFECTO = {"clasificacion": "Accuracy", "regresion": "R2"}


@dataclass
class TablaComparacion:
    """Resultado de ``comparar_modelos``.

    Atributos
    ---------
    mejor
        Pipeline del mejor modelo, ya entrenado con todo el conjunto de entrenamiento.
    mejores
        Lista con los ``mejores`` Pipelines entrenados, en orden.
    metrica
        Métrica por la que se ha ordenado.
    """

    datos: pd.DataFrame
    mejores: list[Pipeline]
    metrica: str
    mayor_es_mejor: bool = True
    errores: dict[str, str] = field(default_factory=dict)

    @property
    def mejor(self) -> Pipeline:
        return self.mejores[0]

    def tabla(self) -> pd.DataFrame:
        """Tabla de métricas medias de la validación cruzada, ordenada."""
        return self.datos.copy()

    def grafico(self, ax=None):
        """Gráfico de barras de la métrica de orden. Devuelve la figura."""
        try:
            import matplotlib.pyplot as plt
        except ImportError as exc:
            raise ImportError(
                "Para dibujar hace falta matplotlib: pip install matplotlib"
            ) from exc
        if ax is None:
            _, ax = plt.subplots(figsize=(6, 0.4 * len(self.datos) + 1))
        valores = self.datos[self.metrica][::-1]
        ax.barh(self.datos["Modelo"][::-1], valores)
        ax.set_xlabel(self.metrica)
        ax.set_title("Comparación de modelos (validación cruzada)")
        return ax.figure

    def __repr__(self) -> str:
        return repr(self.datos)

    def _repr_html_(self) -> str:
        return self.datos._repr_html_()


def comparar_modelos(
    X: pd.DataFrame,
    y: pd.Series,
    tarea: str,
    preprocesador=None,
    incluir: list[str] | None = None,
    excluir: list[str] | None = None,
    ordenar_por: str | None = None,
    mejores: int = 1,
    pliegues: int = 10,
    semilla: int | None = None,
    validacion=None,
    n_jobs: int | None = None,
    errores: str = "ignorar",
    detallado: bool = False,
) -> TablaComparacion:
    """Evalúa con validación cruzada cada modelo del catálogo de ``tarea``.

    Parámetros
    ----------
    X, y
        Datos de entrenamiento.
    tarea
        "clasificacion" o "regresion".
    preprocesador
        Transformador que se pone delante de cada modelo (opcional).
    incluir, excluir
        Identificadores de modelos (ver ``listar_modelos``).
    ordenar_por
        Métrica para ordenar. Por defecto Accuracy (clasificación) o R2 (regresión).
    mejores
        Cuántos de los mejores modelos se reentrenan y devuelven.
    pliegues, semilla
        Validación cruzada estratificada (clasificación) o KFold (regresión).
    validacion
        Objeto de validación de sklearn que sustituye a ``pliegues``.
    errores
        "ignorar" salta los modelos que fallan; "lanzar" detiene la ejecución.
    """
    if errores not in ("ignorar", "lanzar"):
        raise ValueError("errores debe ser 'ignorar' o 'lanzar'.")

    catalogo = obtener_modelos(tarea)
    if incluir is not None:
        desconocidos = set(incluir) - set(catalogo)
        if desconocidos:
            raise ValueError(
                f"Modelos desconocidos: {sorted(desconocidos)}. "
                f"Disponibles: {sorted(catalogo)}."
            )
        catalogo = {k: catalogo[k] for k in incluir}
    if excluir:
        catalogo = {k: v for k, v in catalogo.items() if k not in excluir}

    binaria = tarea == "clasificacion" and pd.Series(y).nunique() == 2
    metricas = obtener_metricas(tarea, binaria=binaria)
    ordenar_por = ordenar_por or _ORDEN_POR_DEFECTO[tarea]
    if ordenar_por not in metricas:
        raise ValueError(
            f"La métrica '{ordenar_por}' no está disponible. Usa una de estas: {list(metricas)}."
        )

    if validacion is None:
        clase = StratifiedKFold if tarea == "clasificacion" else KFold
        validacion = clase(n_splits=pliegues, shuffle=True, random_state=semilla)

    puntuadores = {nombre: m.puntuador for nombre, m in metricas.items()}
    filas, pipelines, fallos = [], {}, {}
    for id_modelo, espec in catalogo.items():
        pasos = [("modelo", espec.fabrica(semilla))]
        if preprocesador is not None:
            pasos.insert(0, ("preprocesado", clone(preprocesador)))
        pipe = Pipeline(pasos)

        inicio = time.perf_counter()
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res = cross_validate(
                    pipe, X, y, cv=validacion, scoring=puntuadores,
                    n_jobs=n_jobs, error_score="raise",
                )
        except Exception as exc:  # noqa: BLE001
            if errores == "lanzar":
                raise
            fallos[id_modelo] = str(exc)
            if detallado:
                print(f"[ml4legos] {espec.nombre} ha fallado: {exc}")
            continue

        fila = {"ID": id_modelo, "Modelo": espec.nombre}
        for nombre, m in metricas.items():
            valores = res[f"test_{nombre}"]
            fila[nombre] = float(np.mean(valores if m.mayor_es_mejor else -valores))
        fila["Tiempo (s)"] = round(time.perf_counter() - inicio, 3)
        filas.append(fila)
        pipelines[id_modelo] = pipe
        if detallado:
            print(f"[ml4legos] {espec.nombre}: {ordenar_por}={fila[ordenar_por]:.4f}")

    if not filas:
        raise RuntimeError(
            "No se ha podido evaluar ningún modelo. Repite con errores='lanzar' para ver el fallo."
        )

    mayor_es_mejor = metricas[ordenar_por].mayor_es_mejor
    tabla = (
        pd.DataFrame(filas).set_index("ID")
        .sort_values(ordenar_por, ascending=not mayor_es_mejor)
        .round(4)
    )
    entrenados = [clone(pipelines[i]).fit(X, y) for i in tabla.index[:mejores]]
    return TablaComparacion(tabla, entrenados, ordenar_por, mayor_es_mejor, fallos)
