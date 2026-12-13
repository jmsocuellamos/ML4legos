# ML4legos

<!-- Insignia del DOI: Zenodo lo asigna al archivar la primera release (v0.1.0).
     Cuando exista, sustituir XXXXXXX por el número del DOI "concepto" (todas las versiones) y descomentar:
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.XXXXXXX.svg)](https://doi.org/10.5281/zenodo.XXXXXXX)
-->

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

En Colab, igual con `!pip install ...`. Ejemplos completos, de la carga de datos a la interpretación del
modelo (análisis descriptivo, división, preprocesado, comparación, entrenamiento y combinación,
optimización, predicción, selección de predictoras, importancia, Shapley y patrones de predicción):
[ictus · clasificación binaria](https://colab.research.google.com/github/jmsocuellamos/ML4legos/blob/main/notebooks/ejemplo_ictus_clasificacion.ipynb),
[vehículos · clasificación multiclase](https://colab.research.google.com/github/jmsocuellamos/ML4legos/blob/main/notebooks/ejemplo_vehiculos_multiclase.ipynb),
[viviendas · regresión](https://colab.research.google.com/github/jmsocuellamos/ML4legos/blob/main/notebooks/ejemplo_viviendas_regresion.ipynb).

## Instalación (modo desarrollo)

```bash
pip install -e ".[dev]"          # base + pytest
pip install -e ".[dev,boosting]" # añade XGBoost y LightGBM si se quieren
```

## Flujo completo con funciones sueltas

```python
import pandas as pd
from ml4legos import (dea_df, split_sample, preproces_df, compare_models, cv_models, model_train,
                      model_ensemble, optimize_model, prune_tree, predict_model, evaluate_predict,
                      variable_selection, variable_importance, shapley_values, predict_pattern,
                      predict_subject)

df = pd.read_csv("datos.csv")
df["clase"] = df["clase"].astype("category")                 # 1. asignar los tipos
informe = dea_df(df, target="clase")                         # 2. análisis descriptivo
train, test = split_sample(df, "clase", train_size=0.8, seed=42)   # 3. dividir ANTES de preprocesar
r = preproces_df(train, test, "clase")                       # 4. preprocesado (se ajusta solo con train)
X_tr, y_tr = train.drop(columns="clase"), train["clase"]
X_te, y_te = test.drop(columns="clase"), test["clase"]

comp = compare_models(r.X_train, r.y_train)                  # 5. todos los modelos con el 80 % de train
cv = cv_models(X_tr, y_tr, preprocessor=r.pipeline, metric="Recall")   #    validación cruzada

modelo = model_train(X_tr, y_tr, "gbc", preprocessor=r.pipeline)       # 6. entrenar el elegido
apilado = model_ensemble([modelo, "ridge", "svm_linear"], X_tr, y_tr,  #    o combinar varios
                         method="stacking", preprocessor=r.pipeline)
opt = optimize_model(modelo, X_tr, y_tr, method="random")    # 7. optimizar hiperparámetros
arbol = model_train(X_tr, y_tr, "dt", preprocessor=r.pipeline)
poda = prune_tree(arbol, X_tr, y_tr, rule="one_se")          #    poda por coste-complejidad (árboles)

pred = predict_model(opt, X_te, y_te)                        # 8. predecir y evaluar en test
ev = evaluate_predict(opt, X_tr, y_tr, X_te, y_te)

sel = variable_selection(opt, X_tr, y_tr)                    # 9. selección de predictoras (RFE)
imp = variable_importance(opt)                               #    importancia del propio modelo
sh = shapley_values(opt, X_te)                               #    valores de Shapley
pat = predict_pattern(opt, X_te, X_tr)                       # 10. patrones de predicción (radar)
suj = predict_subject(opt, X_te, X_tr, n=9, y_test=y_te)
```

Toda la secuencia sirve para clasificación binaria, multiclase y regresión (las funciones detectan el
tipo de problema). La referencia de cada función está en la [documentación](https://jmsocuellamos.github.io/ML4legos/referencia/).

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

Agrupación con K-medias o jerárquica, sin variable respuesta (la clase conocida solo se usa para validar):

```python
from ml4legos import (Kmeans_selected_k, silhouette_plot, validate_clusters,
                      Hclust_selected_k, plot_dendrogram)

sk = Kmeans_selected_k(X, k_values=range(2, 11))   # codo, silueta, CH y DB por k; k propuesto en sk.k
sil = silhouette_plot(X, k=sk.k)                   # silueta de cada observación por grupo
val = validate_clusters(y, sil.labels, X)          # emparejamiento, Accuracy/ARI/NMI y radares con IC

# cluster jerárquico: mismos criterios, dendrograma, y la misma silueta y validación
hk = Hclust_selected_k(X, k_values=range(2, 11), linkage="ward")
den = plot_dendrogram(hk.models[hk.k], X)          # dendrograma con el corte en k grupos
val_h = validate_clusters(y, hk.labels[hk.k], X)
```

## Estructura

```
src/ml4legos/
  data.py           # split_sample (división de la muestra)
  eda.py            # dea_df (análisis descriptivo preliminar)
  preprocessing.py  # preproces_df, make_preprocessor, build_preprocessor
  binary.py         # compare_models y cv_models (clasificación binaria y multiclase)
  regression.py     # modelos y métricas de regresión para compare_models y cv_models
  training.py       # model_train, model_ensemble (votación y stacking)
  tuning.py         # optimize_model, search_space, list_search_spaces
  pruning.py        # prune_tree (poda por coste-complejidad de árboles)
  prediction.py     # predict_model, evaluate_predict
  selection.py      # variable_selection (RFE con validación cruzada)
  importance.py     # variable_importance, shapley_values
  profiles.py       # predict_pattern, predict_subject (radares de predicción)
  projection.py     # dimred y gráficos de componentes principales y manifold
  mds.py            # escalado multidimensional (métrico y no métrico)
  workflow.py       # Classification, Regression, Clustering, DimensionalityReduction, TimeSeries
  clustering.py     # compare_clusterings, choose_k, cluster_profile
  kmeans.py         # Kmeans_selected_k, silhouette_plot, validate_clusters
  hierarchical.py   # Hclust_selected_k, plot_dendrogram, linkage_matrix
  decomposition.py  # compare_embeddings, plot_embedding (lineales y manifold)
  timeseries.py     # compare_forecasters, backtest, LagForecaster, NaiveForecaster
  compare.py        # compare_task_models y Leaderboard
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

## Cómo citar

Si usas ML4legos en un trabajo o en tu docencia, cítalo. Los metadatos están en
[`CITATION.cff`](CITATION.cff) (botón **Cite this repository** de GitHub, en formatos APA y BibTeX) y
cada release se archiva en [Zenodo](https://zenodo.org) con un DOI propio.

> El DOI estará disponible tras la primera release archivada en Zenodo (v0.1.0).

```bibtex
@software{ml4legos,
  author  = {Javier},
  title   = {{ML4legos: machine learning por piezas sobre scikit-learn}},
  version = {0.1.0},
  year    = {2026},
  url     = {https://github.com/jmsocuellamos/ML4legos},
  license = {BSD-3-Clause}
}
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
