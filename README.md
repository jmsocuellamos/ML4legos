# ML4legos

Librería para construir modelos de machine learning **por piezas** sobre
scikit-learn, con un flujo inspirado en PyCaret (`preparar` → `comparar_modelos`).

> Prototipo 0.1.0. Las piezas propias del autor irán en `src/ml4legos/propias/`.

## Instalación (modo desarrollo)

```bash
pip install -e ".[dev]"          # base + pytest
pip install -e ".[dev,boosting]" # añade XGBoost y LightGBM si se quieren
```

## Uso rápido

```python
from ml4legos import ExperimentoClasificacion

exp = ExperimentoClasificacion(objetivo="y", pliegues=5, semilla=123)
exp.preparar(df)
resultado = exp.comparar_modelos(mejores=3)
resultado.tabla()   # métricas ordenadas
resultado.mejor     # mejor Pipeline, ya entrenado
resultado.grafico() # necesita matplotlib
```

La API está en castellano y sin tildes. Los métodos que exige scikit-learn
(`fit`, `transform`, `predict`...) siguen en inglés para mantener la
compatibilidad. `comparar_modelos` también existe como función libre en
`ml4legos.comparacion`, para usarla sin experimento.

## Estructura

```
src/ml4legos/
  experimento.py    # ExperimentoClasificacion, ExperimentoRegresion
  comparacion.py    # comparar_modelos y TablaComparacion
  preprocesado.py   # imputación, escalado y one-hot
  modelos.py        # catálogo de modelos + registrar_modelo
  evaluacion.py     # catálogo de métricas + registrar_metrica
  propias/          # HUECOS para las funciones propias
examples/ejemplo_basico.py
tests/test_basico.py
```

## Cómo añadir piezas propias

* **Modelo**: `registrar_modelo("id", "Nombre", lambda semilla: Estimador(), "clasificacion")`
* **Métrica**: `registrar_metrica("Nombre", funcion, "regresion", mayor_es_mejor=False)`
* **Transformador**: `ExperimentoRegresion(objetivo="y", pasos_propios=[("mio", MiTransformador())])`

Las plantillas están en `src/ml4legos/propias/plantillas.py`.

## Tests

```bash
pytest
```

## Licencia

BSD-3-Clause, la misma que scikit-learn. Ver `LICENSE`.

## Estructura del repositorio

- `src/ml4legos/`: código de la librería (lo único que se publica en PyPI).
- `tests/`: pruebas con pytest.
- `examples/`: ejemplos de uso.
- `datos/`: conjuntos de datos de ejemplo y su catálogo (ver `datos/README.md`).
- `herramientas/`: utilidades de mantenimiento, como regenerar el catálogo de datos.
