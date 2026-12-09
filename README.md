# ML4legos

Librería para construir modelos de machine learning **por piezas** sobre
scikit-learn, con funciones inspiradas en PyCaret como `compare_models`.

> Prototipo 0.1.0. Las piezas propias del autor irán en `src/ml4legos/contrib/`.

## Documentación

Ayuda completa (instalación, guía y referencia de todas las funciones): https://jmsocuellamos.github.io/ML4legos/
(se genera desde la carpeta `docs/` y las descripciones de las funciones; en local: `pip install -e ".[docs]"` y `mkdocs serve`).

## Instalación

```bash
pip install git+https://github.com/jmsocuellamos/ML4legos.git
```

En Colab, igual con `!pip install ...`. Ejemplos completos (instalación, carga de datos, análisis
descriptivo, división y preprocesado):
[ictus · clasificación](https://colab.research.google.com/github/jmsocuellamos/ML4legos/blob/main/notebooks/ejemplo_ictus_clasificacion.ipynb),
[viviendas · regresión](https://colab.research.google.com/github/jmsocuellamos/ML4legos/blob/main/notebooks/ejemplo_viviendas_regresion.ipynb).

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
from ml4legos import compare_task_models, make_preprocessor, split_sample

# 80 % entrenamiento / 20 % test, estratificado por el objetivo
X_train, X_test, y_train, y_test = split_sample(df, "y", train_size=0.8, seed=123, return_xy=True)
prep = make_preprocessor(X_train)        # infiere tipos: imputación, escalado y one-hot
board = compare_task_models(X_train, y_train, "classification", preprocessor=prep, n_select=3)
board.table()   # métricas ordenadas
board.best      # mejor Pipeline, ya entrenado
board.plot()    # necesita matplotlib
```

La API está en inglés. `Classification` y `Regression` son atajos sobre las
funciones `make_preprocessor` y `compare_task_models`, y no hay estado global. La documentación y los mensajes de
error están en castellano.

## Otras tareas

```python
from ml4legos import Clustering, DimensionalityReduction, TimeSeries

clu = Clustering(n_clusters=3, seed=0).setup(df)
clu.choose_k(range(2, 9))          # silueta, Calinski-Harabasz, Davies-Bouldin, inercia por k
board = clu.compare_models()       # K-Means, jerárquico, Birch, GMM, DBSCAN, HDBSCAN
clu.profile(board.best)            # medias por grupo

dr = DimensionalityReduction(n_components=2, seed=0).setup(df)
board = dr.compare_models()        # PCA, SVD, FA, ICA, Kernel PCA, Isomap, LLE, MDS, t-SNE (+ UMAP)
dr.project(board.best)             # coordenadas de la proyección

ts = TimeSeries(target="sales", horizon=12, time_column="date", sp=12).setup(df)
board = ts.compare_models()        # naive, estacional, retardos + regresores (+ ETS, ARIMA)
ts.evaluate(board.best)            # métricas en las últimas 12 observaciones
```

Cada clase tiene su función suelta equivalente: `ml4legos.clustering.compare_clusterings`,
`ml4legos.decomposition.compare_embeddings` y `ml4legos.timeseries.compare_forecasters`.
UMAP necesita `pip install ml4legos[manifold]`; ETS y ARIMA, `pip install ml4legos[timeseries]`.

## Estructura

```
src/ml4legos/
  workflow.py       # Classification, Regression, Clustering, DimensionalityReduction, TimeSeries
  clustering.py     # compare_clusterings, choose_k, cluster_profile
  decomposition.py  # compare_embeddings, plot_embedding (lineales y manifold)
  timeseries.py     # compare_forecasters, backtest, LagForecaster, NaiveForecaster
  compare.py        # compare_task_models y Leaderboard
  binary.py         # compare_models y cv_models (clasificación binaria)
  preprocessing.py  # make_preprocessor: imputación, escalado y one-hot
  models.py         # catálogo de modelos + register_model
  evaluation.py     # catálogo de métricas + register_metric
  contrib/          # HUECOS para las funciones propias
examples/basic_example.py
tests/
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
- `docs/` y `mkdocs.yml`: documentación de ayuda (se publica sola en GitHub Pages).
- `notebooks/`: cuadernos de ejemplo para Colab (un ejemplo completo por conjunto de datos).
- `datos/`: conjuntos de datos de ejemplo y su catálogo (ver `datos/README.md`).
- `herramientas/`: utilidades de mantenimiento, como regenerar el catálogo de datos.
