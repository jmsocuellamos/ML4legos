# ML4legos

Librería para construir modelos de machine learning **por piezas** sobre
scikit-learn, con funciones inspiradas en PyCaret como `compare_models`.

> Prototipo 0.1.0. Las piezas propias del autor irán en `src/ml4legos/contrib/`.

## Instalación (modo desarrollo)

```bash
pip install -e ".[dev]"          # base + pytest
pip install -e ".[dev,boosting]" # añade XGBoost y LightGBM si se quieren
```

## Uso rápido

Con el flujo por tarea, al estilo PyCaret:

```python
from ml4legos import Classification

clf = Classification(target="y", folds=5, seed=123).setup(df)
board = clf.compare_models(n_select=3)
board.table()   # métricas ordenadas
board.best      # mejor Pipeline, ya entrenado
clf.X_test      # conjunto de prueba reservado
```

O con las funciones sueltas, si prefieres controlar cada paso:

```python
from sklearn.model_selection import train_test_split
from ml4legos import compare_models, make_preprocessor

X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, random_state=123)
prep = make_preprocessor(X_train)        # infiere tipos: imputación, escalado y one-hot
board = compare_models(X_train, y_train, "classification", preprocessor=prep, n_select=3)
board.table()   # métricas ordenadas
board.best      # mejor Pipeline, ya entrenado
board.plot()    # necesita matplotlib
```

La API está en inglés. `Classification` y `Regression` son atajos sobre las
funciones `make_preprocessor` y `compare_models`, y no hay estado global. La documentación y los mensajes de
error están en castellano.

## Estructura

```
src/ml4legos/
  workflow.py       # Classification, Regression (flujo por tarea)
  compare.py        # compare_models y Leaderboard
  preprocessing.py  # make_preprocessor: imputación, escalado y one-hot
  models.py         # catálogo de modelos + register_model
  evaluation.py     # catálogo de métricas + register_metric
  contrib/          # HUECOS para las funciones propias
examples/basic_example.py
tests/test_basic.py
```

## Cómo añadir piezas propias

* **Modelo**: `register_model("id", "Name", lambda seed: Estimator(), "classification")`
* **Métrica**: `register_metric("Name", func, "regression", greater_is_better=False)`
* **Transformador**: `make_preprocessor(X, custom_steps=[("mine", MyTransformer())])`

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
