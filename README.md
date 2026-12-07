# ML4legos

Librería para construir modelos de machine learning **por piezas** sobre
scikit-learn, con un flujo inspirado en PyCaret (`setup` → `compare_models`).

> Prototipo 0.1.0. Las piezas propias del autor irán en `src/ml4legos/contrib/`.

## Instalación (modo desarrollo)

```bash
pip install -e ".[dev]"          # base + pytest
pip install -e ".[dev,boosting]" # añade XGBoost y LightGBM si se quieren
```

## Uso rápido

```python
from ml4legos import ClassificationExperiment

exp = ClassificationExperiment(target="y", folds=5, seed=123)
exp.setup(df)
board = exp.compare_models(n_select=3)
board.table()   # métricas ordenadas
board.best      # mejor Pipeline, ya entrenado
board.plot()    # necesita matplotlib
```

La API está en inglés; la documentación y los mensajes de error, en castellano.
`compare_models` también existe como función libre en `ml4legos.compare`, para
usarla sin experimento.

## Estructura

```
src/ml4legos/
  experiment.py     # ClassificationExperiment, RegressionExperiment
  compare.py        # compare_models y Leaderboard
  preprocessing.py  # imputación, escalado y one-hot
  models.py         # catálogo de modelos + register_model
  evaluation.py     # catálogo de métricas + register_metric
  contrib/          # HUECOS para las funciones propias
examples/basic_example.py
tests/test_basic.py
```

## Cómo añadir piezas propias

* **Modelo**: `register_model("id", "Name", lambda seed: Estimator(), "classification")`
* **Métrica**: `register_metric("Name", func, "regression", greater_is_better=False)`
* **Transformador**: `RegressionExperiment(target="y", custom_steps=[("mine", MyTransformer())])`

Las plantillas están en `src/ml4legos/contrib/templates.py`.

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
