# ML4legos

<!-- DOI badge: Zenodo assigns it when archiving a release.
     Once it exists, replace XXXXXXX with the "concept" DOI number (all versions) and uncomment:
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.XXXXXXX.svg)](https://doi.org/10.5281/zenodo.XXXXXXX)
-->

Library for building machine learning models **piece by piece** on top of
scikit-learn, with functions inspired by PyCaret such as `compare_models`.

> Version 0.1.4. The author's own pieces will go in `src/ml4legos/contrib/`.

## Documentation

Full help (installation, guide and reference of every function): https://jmsocuellamos.github.io/ML4legos/
(built from the `docs/` folder and the function docstrings; locally: `pip install -e ".[docs]"` and `mkdocs serve`).

## Installation

```bash
pip install ML4legos
```

In Colab, the same with `!pip install ML4legos`. Complete examples, from loading the data to interpreting
the model (exploratory analysis, splitting, preprocessing, comparison, training and ensembling,
optimisation, prediction, predictor selection, importance, Shapley values and prediction patterns):
[stroke · binary classification](https://colab.research.google.com/github/jmsocuellamos/ML4legos/blob/main/notebooks/ejemplo_ictus_clasificacion.ipynb),
[vehicles · multiclass classification](https://colab.research.google.com/github/jmsocuellamos/ML4legos/blob/main/notebooks/ejemplo_vehiculos_multiclase.ipynb),
[housing · regression](https://colab.research.google.com/github/jmsocuellamos/ML4legos/blob/main/notebooks/ejemplo_viviendas_regresion.ipynb).

## Installation (development mode)

```bash
pip install -e ".[dev]"          # base + pytest
pip install -e ".[dev,boosting]" # adds XGBoost, LightGBM and CatBoost if wanted
```

## Complete workflow with standalone functions

```python
import pandas as pd
from ml4legos import (dea_df, split_sample, preproces_df, compare_models, cv_models, model_train,
                      model_ensemble, optimize_model, prune_tree, predict_model, evaluate_predict,
                      variable_selection, variable_importance, shapley_values, predict_pattern,
                      predict_subject)

df = pd.read_csv("data.csv")
df["label"] = df["label"].astype("category")                 # 1. set the types
report = dea_df(df, target="label")                          # 2. exploratory analysis
train, test = split_sample(df, "label", train_size=0.8, seed=42)   # 3. split BEFORE preprocessing
r = preproces_df(train, test, "label")                       # 4. preprocessing (fitted on train only)
X_tr, y_tr = train.drop(columns="label"), train["label"]
X_te, y_te = test.drop(columns="label"), test["label"]

comp = compare_models(r.X_train, r.y_train)                  # 5. all models with 80 % of train
cv = cv_models(X_tr, y_tr, preprocessor=r.pipeline, metric="Recall")   #    cross-validation

model = model_train(X_tr, y_tr, "gbc", preprocessor=r.pipeline)        # 6. train the chosen one
stacked = model_ensemble([model, "ridge", "svm_linear"], X_tr, y_tr,   #    or combine several
                         method="stacking", preprocessor=r.pipeline)
opt = optimize_model(model, X_tr, y_tr, method="random")     # 7. optimise hyperparameters
tree = model_train(X_tr, y_tr, "dt", preprocessor=r.pipeline)
pr = prune_tree(tree, X_tr, y_tr, rule="one_se")             #    cost-complexity pruning (trees)

pred = predict_model(opt, X_te, y_te)                        # 8. predict and evaluate on test
ev = evaluate_predict(opt, X_tr, y_tr, X_te, y_te)

sel = variable_selection(opt, X_tr, y_tr)                    # 9. predictor selection (RFE)
imp = variable_importance(opt)                               #    the model's own importance
sh = shapley_values(opt, X_te)                               #    Shapley values
pat = predict_pattern(opt, X_te, X_tr)                       # 10. prediction patterns (radar)
subj = predict_subject(opt, X_te, X_tr, n=9, y_test=y_te)
```

The whole sequence works for binary classification, multiclass classification and regression (the
functions detect the type of problem). The reference of each function is in the
[documentation](https://jmsocuellamos.github.io/ML4legos/referencia/).

## Quick start

With the task workflow, PyCaret style:

```python
from ml4legos import Classification

clf = Classification(target="y", folds=5, seed=123).setup(df)
board = clf.compare_models(n_select=3)
board.table()   # sorted metrics
board.best      # best Pipeline, already trained
clf.X_test      # held-out test set
```

Or with the standalone functions, if you prefer to control each step:

```python
from ml4legos import compare_task_models, make_preprocessor, split_sample

# 80 % training / 20 % test, stratified by the target
X_train, X_test, y_train, y_test = split_sample(df, "y", train_size=0.8, seed=123, return_xy=True)
prep = make_preprocessor(X_train)        # infers types: imputation, scaling and one-hot
board = compare_task_models(X_train, y_train, "classification", preprocessor=prep, n_select=3)
board.table()   # sorted metrics
board.best      # best Pipeline, already trained
board.plot()    # needs matplotlib
```

The API is in English. `Classification` and `Regression` are shortcuts over the functions
`make_preprocessor` and `compare_task_models`, and there is no global state. The documentation and the
messages are in English.

## Other tasks

```python
from ml4legos import Clustering, DimensionalityReduction, TimeSeries

clu = Clustering(n_clusters=3, seed=0).setup(df)
clu.choose_k(range(2, 9))          # silhouette, Calinski-Harabasz, Davies-Bouldin, inertia per k
board = clu.compare_models()       # K-Means, hierarchical, Birch, GMM, DBSCAN, HDBSCAN
clu.profile(board.best)            # means per cluster

dr = DimensionalityReduction(n_components=2, seed=0).setup(df)
board = dr.compare_models()        # PCA, SVD, FA, ICA, Kernel PCA, Isomap, LLE, MDS, t-SNE (+ UMAP)
dr.project(board.best)             # projection coordinates

ts = TimeSeries(target="sales", horizon=12, time_column="date", sp=12).setup(df)
board = ts.compare_models()        # naive, seasonal, lags + regressors (+ ETS, ARIMA)
ts.evaluate(board.best)            # metrics on the last 12 observations
```

Each class has its equivalent standalone function: `ml4legos.clustering.compare_clusterings`,
`ml4legos.decomposition.compare_embeddings` and `ml4legos.timeseries.compare_forecasters`.
UMAP needs `pip install ml4legos[manifold]`; ETS and ARIMA, `pip install ml4legos[timeseries]`.

Clustering with K-means or hierarchical methods, without a response variable (the known class is only
used for validation):

```python
from ml4legos import (Kmeans_selected_k, silhouette_plot, validate_clusters,
                      Hclust_selected_k, plot_dendrogram)

sk = Kmeans_selected_k(X, k_values=range(2, 11))   # elbow, silhouette, CH and DB per k; proposed k in sk.k
sil = silhouette_plot(X, k=sk.k)                   # silhouette of each observation by cluster
val = validate_clusters(y, sil.labels, X)          # matching, Accuracy/ARI/NMI and radars with CI

# hierarchical clustering: same criteria, dendrogram, and the same silhouette and validation
hk = Hclust_selected_k(X, k_values=range(2, 11), linkage="ward")
den = plot_dendrogram(hk.models[hk.k], X)          # dendrogram with the cut at k clusters
val_h = validate_clusters(y, hk.labels[hk.k], X)
```

## Structure

```
src/ml4legos/
  data.py           # split_sample (sample splitting)
  eda.py            # dea_df (preliminary exploratory analysis)
  preprocessing.py  # preproces_df, make_preprocessor, build_preprocessor
  binary.py         # compare_models and cv_models (binary and multiclass classification)
  regression.py     # regression models and metrics for compare_models and cv_models
  training.py       # model_train, model_ensemble (voting and stacking)
  tuning.py         # optimize_model, search_space, list_search_spaces
  pruning.py        # prune_tree (cost-complexity pruning of trees)
  prediction.py     # predict_model, evaluate_predict
  selection.py      # variable_selection (RFE with cross-validation)
  importance.py     # variable_importance, shapley_values
  profiles.py       # predict_pattern, predict_subject (prediction radars)
  projection.py     # dimred and principal component and manifold plots
  mds.py            # multidimensional scaling (metric and non-metric)
  workflow.py       # Classification, Regression, Clustering, DimensionalityReduction, TimeSeries
  clustering.py     # compare_clusterings, choose_k, cluster_profile
  kmeans.py         # Kmeans_selected_k, silhouette_plot, validate_clusters
  hierarchical.py   # Hclust_selected_k, plot_dendrogram, linkage_matrix
  decomposition.py  # compare_embeddings, plot_embedding (linear and manifold)
  timeseries.py     # compare_forecasters, backtest, LagForecaster, NaiveForecaster
  compare.py        # compare_task_models and Leaderboard
  models.py         # model catalogue + register_model
  evaluation.py     # metric catalogue + register_metric
  contrib/          # SLOTS for custom functions
examples/basic_example.py
tests/
```

## How to add your own pieces

* **Model**: `register_model("id", "Name", lambda seed: Estimator(), "classification")`
* **Metric**: `register_metric("Name", func, "regression", greater_is_better=False)`
* **Transformer**: `make_preprocessor(X, custom_steps=[("mine", MyTransformer())])`

The templates are in `src/ml4legos/contrib/templates.py`.

## Tests

```bash
pytest
```

## How to cite

If you use ML4legos in your work or teaching, please cite it. The metadata are in
[`CITATION.cff`](CITATION.cff) (GitHub's **Cite this repository** button, in APA and BibTeX formats) and
each release is archived in [Zenodo](https://zenodo.org) with its own DOI.

```bibtex
@software{ml4legos,
  author  = {Javier},
  title   = {{ML4legos: machine learning in pieces on top of scikit-learn}},
  version = {0.1.4},
  year    = {2026},
  url     = {https://github.com/jmsocuellamos/ML4legos},
  license = {BSD-3-Clause}
}
```

## License

BSD-3-Clause, the same as scikit-learn. See `LICENSE`.

## Repository layout

- `src/ml4legos/`: library code (the only part published on PyPI).
- `tests/`: pytest tests.
- `examples/`: usage examples.
- `docs/` and `mkdocs.yml`: help documentation (published automatically on GitHub Pages).
- `notebooks/`: example notebooks for Colab (one complete example per data set).
- `datos/`: example data sets and their catalogue (see `datos/README.md`).
- `herramientas/`: maintenance utilities, such as regenerating the data catalogue.
