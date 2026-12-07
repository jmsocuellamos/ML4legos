"""Experimentos: guardan la configuración, los datos y el preprocesado.

No hay estado global: cada experimento es un objeto independiente.
"""

from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split

from . import comparacion
from .preprocesado import construir_preprocesador, inferir_tipos_columnas


class _Experimento:
    """Base común. Usa ``ExperimentoClasificacion`` o ``ExperimentoRegresion``."""

    tarea: str = ""

    def __init__(
        self,
        objetivo: str,
        tamano_entrenamiento: float = 0.7,
        pliegues: int = 10,
        semilla: int | None = None,
        numericas: list[str] | None = None,
        categoricas: list[str] | None = None,
        ignorar: list[str] | None = None,
        imputacion_numerica: str = "media",
        imputacion_categorica: str = "moda",
        normalizar: bool = True,
        pasos_propios: list[tuple[str, object]] | None = None,
    ) -> None:
        """Configura el experimento (los datos se pasan después a ``preparar``).

        Parámetros
        ----------
        objetivo
            Nombre de la columna que se quiere predecir.
        tamano_entrenamiento
            Proporción para entrenamiento; el resto queda para la prueba final.
        pliegues
            Número de pliegues de la validación cruzada.
        semilla
            Semilla para que todo sea reproducible.
        numericas, categoricas, ignorar
            Listas de columnas para forzar su tipo o excluirlas.
        imputacion_numerica, imputacion_categorica
            "media", "mediana" o "moda".
        pasos_propios
            Transformadores propios ``[(nombre, transformador)]`` que se añaden
            al final del preprocesado.
        """
        self.objetivo = objetivo
        self.tamano_entrenamiento = tamano_entrenamiento
        self.pliegues = pliegues
        self.semilla = semilla
        self.numericas = numericas
        self.categoricas = categoricas
        self.ignorar = ignorar
        self.imputacion_numerica = imputacion_numerica
        self.imputacion_categorica = imputacion_categorica
        self.normalizar = normalizar
        self.pasos_propios = pasos_propios
        self._preparado = False

    # --------------------------------------------------------------- preparar
    def preparar(self, datos: pd.DataFrame):
        """Divide en entrenamiento y prueba y monta el preprocesado. Devuelve el experimento."""
        if self.objetivo not in datos.columns:
            raise KeyError(
                f"La columna objetivo '{self.objetivo}' no está en los datos. "
                f"Columnas disponibles: {list(datos.columns)}."
            )
        # SUPOSICIÓN: las filas sin valor en el objetivo se descartan.
        datos = datos.dropna(subset=[self.objetivo])
        X = datos.drop(columns=[self.objetivo])
        y = datos[self.objetivo]

        self.columnas_numericas, self.columnas_categoricas = inferir_tipos_columnas(
            X, self.numericas, self.categoricas, self.ignorar
        )
        X = X[self.columnas_numericas + self.columnas_categoricas]

        estratificar = y if self.tarea == "clasificacion" else None
        self.X_entrenamiento, self.X_prueba, self.y_entrenamiento, self.y_prueba = train_test_split(
            X, y, train_size=self.tamano_entrenamiento,
            random_state=self.semilla, stratify=estratificar,
        )
        self.preprocesador = construir_preprocesador(
            self.columnas_numericas,
            self.columnas_categoricas,
            imputacion_numerica=self.imputacion_numerica,
            imputacion_categorica=self.imputacion_categorica,
            normalizar=self.normalizar,
            pasos_propios=self.pasos_propios,
        )
        self._preparado = True
        return self

    def resumen(self) -> pd.DataFrame:
        """Resumen de la preparación, parecido a la tabla que muestra PyCaret."""
        self._comprobar_preparado()
        filas = {
            "Objetivo": self.objetivo,
            "Tarea": self.tarea,
            "Filas entrenamiento": len(self.X_entrenamiento),
            "Filas prueba": len(self.X_prueba),
            "Variables numéricas": len(self.columnas_numericas),
            "Variables categóricas": len(self.columnas_categoricas),
            "Pliegues": self.pliegues,
            "Semilla": self.semilla,
        }
        return pd.DataFrame.from_dict(filas, orient="index", columns=["Valor"])

    # ------------------------------------------------------- comparar_modelos
    def comparar_modelos(
        self,
        incluir: list[str] | None = None,
        excluir: list[str] | None = None,
        ordenar_por: str | None = None,
        mejores: int = 1,
        n_jobs: int | None = None,
        errores: str = "ignorar",
        detallado: bool = False,
    ) -> comparacion.TablaComparacion:
        """Compara los modelos del catálogo con validación cruzada.

        Devuelve una ``TablaComparacion``: ``.tabla()`` con las métricas,
        ``.mejor`` con el mejor Pipeline ya entrenado y ``.grafico()``.
        """
        self._comprobar_preparado()
        return comparacion.comparar_modelos(
            self.X_entrenamiento, self.y_entrenamiento, self.tarea,
            preprocesador=self.preprocesador,
            incluir=incluir, excluir=excluir, ordenar_por=ordenar_por,
            mejores=mejores, pliegues=self.pliegues, semilla=self.semilla,
            n_jobs=n_jobs, errores=errores, detallado=detallado,
        )

    def _comprobar_preparado(self) -> None:
        if not self._preparado:
            raise RuntimeError("Antes de este paso ejecuta preparar(datos).")


class ExperimentoClasificacion(_Experimento):
    """Experimento de clasificación (objetivo con clases)."""

    tarea = "clasificacion"


class ExperimentoRegresion(_Experimento):
    """Experimento de regresión (objetivo numérico continuo)."""

    tarea = "regresion"
