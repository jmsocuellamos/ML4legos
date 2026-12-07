# Novedades

Registro de las funciones que se van incorporando a la librería, de la más reciente a la más antigua.

## 2026-12-07

- **Nueva** [`dea_df`](referencia/eda.md): análisis descriptivo en tres apartados (target, valores
  perdidos y análisis relacional con cada predictora). El target va siempre en el eje y; en numérica
  frente a factor se usa el diagrama de cajas.
- **Nueva** [`split_sample`](referencia/datos.md): división en entrenamiento, validación y test con
  estratificación, semilla y salida como DataFrames o como `X`/`y`. Adaptada de `preprocesar.py`.
  `Classification` y `Regression` la usan por dentro.
- Documentación de ayuda (esta web).
- Cuadernos de Colab `01_instalacion_y_split_sample` y `02_analisis_descriptivo_dea_df`.

## Versión inicial (0.1.0)

- Flujos `Classification`, `Regression`, `Clustering`, `DimensionalityReduction` y `TimeSeries`.
- `make_preprocessor`, `compare_models` y catálogo ampliable de modelos y métricas.
- Clustering, reducción de dimensión (lineal y *manifold*) y series temporales.
