# What's new

Log of the functions added to the library, from the most recent to the oldest.

## 2026-12-22 · version 0.1.6

New functions, so that an analysis needs hardly any code of its own:

- **Class balancing** ([page](referencia/equilibrado.md)): `balance=` in `model_train`, `compare_models` and `cv_models`
  (`"ros"`, `"smote"`, `"rus"`, `"nearmiss"`... new `balance` extra), `EqualPriorClassifier` and
  `cv_threshold`, which chooses the threshold by cross-validation.
- **Star plots** ([page](referencia/estrellas.md)): `class_profiles`, `actual_vs_predicted` and `coefficient_star`.
- **Review of models**: `summarize_models` (training and test metrics of several models side by side) and
  `review_model` (full review with one call).
- **Permutation importance** for any model: [`variable_permutation`](referencia/importancia.md).
- **Curves** ([page](referencia/curvas.md)): `hyperparameter_curve`, `calibration_curves`,
  `staged_curves`, `oob_curve`; and `decision_regions` for models with two predictors.
- **Discriminant analysis** ([page](referencia/discriminante.md)): `check_discriminant` (Mardia and Box's M),
  `canonical_plot`, `discriminant_contributions` and the `RegularizedDiscriminantAnalysis` model (`"rda"`).
- **Trees and SVM** ([page](referencia/arboles.md)): `draw_tree`, `tree_rules`, `tree_path`, `SVMClassifier` (with
  probabilities) and `svm_margin`.
- **Ensembles** ([page](referencia/entrenamiento.md)): `method="bagging"` in `model_ensemble`, `"bag"` in
  the catalogue, `model_diversity` and `select_ensemble`.
- **Anomaly detection** ([page](referencia/anomalias.md)): `detect_anomalies`, `AnomalyDetector` and `gain_curve`.

Improvements:

- `optimize_model`: `method="grid"`, a list of spaces in `params=` and `plot("C", "gamma")` with a heat map.
- `variable_selection`: `method="forward"`, for models without their own importance.
- `variable_selection` and `variable_importance` accept models with imbalanced-learn pipelines.
- `class_weight="balanced"` works in multiclass problems, and gives equal priors to LDA, QDA, RDA and Naive Bayes.
- **Log-loss** in the binary and multiclass metrics.
- `evaluate_predict` in multiclass problems: ROC curve of each class and `plot_true_class()`.
- `cv_models` accepts a dictionary `{name: model}`; `model_train(name=)` and `model.rename()`.
- `model.classes` and `model.estimator` give the names of the classes and the trained estimator.
- The library can be imported again with Python 3.11 (a line of `dea_df` needed 3.12).

Changes in the results:

- The learning curve of `evaluate_predict` uses **Balanced Accuracy** by default in binary problems (it was
  Recall). For the previous curve: `learning_metric="Recall"`.
- `compare_models` and `cv_models` include `"rda"` and `"bag"` when no list of models is given.
- The header of the tables no longer says that class weights are applied when the model (LDA, QDA, Naive Bayes) does not use them.

## 2026-12-15 · version 0.1.5

- [`dimred`](referencia/proyecciones.md): new argument **`model_params`** for the estimator parameters whose
  names clash with those of `dimred`. Before, the neighbours of the graph in Isomap, LLE, Spectral Embedding
  or UMAP could not be chosen (`n_neighbors` only changed the trustworthiness) and neither could the LLE
  variant (`method`). Now: `dimred(X, "isomap", model_params={"n_neighbors": 10})` or
  `dimred(X, "lle", model_params={"n_neighbors": 12, "method": "modified"})`.
- `dimred` stores the **fitting time** in `quality["Fit time (s)"]`.
- [`plot_projections`](referencia/proyecciones.md): `methods` can be a dict `{title: method}` to compare
  **one method with different settings** side by side, for example several numbers of neighbours in Isomap
  or several perplexities in t-SNE.

## 2026-12-14 · version 0.1.4

- **All the documentation is now in English**: this website, the help of every function
  (*docstrings*, also shown by `help()` in Python), the README, the data description and the example
  notebooks. Together with version 0.1.3, the whole library is now in English.

## 2026-12-14 · version 0.1.3

- **All the messages shown by the library are now in English**: the summaries printed by
  `split_sample` and `preproces_df`, the descriptions in the catalogues (`list_models`, class weights,
  `list_binary_metrics`, `list_multiclass_metrics`, `list_regression_metrics`, imputation,
  scaling and encoding methods, pruning and selection rules, search and combination methods),
  the reasons why `dea_df` does not analyse a predictor, and the error and warning messages. The plots
  and tables were already in English.

## 2026-12-14 · version 0.1.2

- [`dimred`](referencia/proyecciones.md): by default it computes the **largest possible number of components**,
  `min(n, p)` (n individuals, p variables), in PCA, Incremental PCA, Kernel PCA, Sparse PCA and factor
  analysis (`min(n, p - 1)` in Truncated SVD). Before, it asked for as many as variables and failed with data
  having more variables than individuals, such as gene expression data.
- The **trustworthiness** of `dimred` and `compare_embeddings` is computed on a random sample of
  5,000 individuals when there are more (new parameter `trust_samples` in `dimred`; `None` uses all of them). It compares
  every pair of individuals, and with 20,000 rows it needed about 10 GB of memory.

## 2026-12-13 · version 0.1.1

- First version archived in Zenodo with a DOI (0.1.0 was already on PyPI and cannot be uploaded again).
- **New** page [How to cite](citar.md), with the `CITATION.cff` file and the metadata to archive
  each release in Zenodo with a DOI.

## 2026-12-11

- **New** [`Hclust_selected_k`](referencia/jerarquico.md): choice of the number of clusters in hierarchical
  clustering with the four criteria of `Kmeans_selected_k`. `silhouette_plot` accepts
  `method="hierarchical"` (with `linkage` and `metric`), and `validate_clusters` works the same for hierarchical clustering.

- **New** [`plot_dendrogram`](referencia/jerarquico.md) (and `linkage_matrix`): dendrogram of a hierarchical
  clustering from an `AgglomerativeClustering` (fitted or not, with or without distances, inside a
  Pipeline) or from a scipy linkage matrix; automatic truncation with many observations, cut into k
  clusters or at a height with the branches of each cluster coloured, and a table of the heights of the last
  merges with the k of the largest jump.

- **New** [`Kmeans_selected_k`, `silhouette_plot` and `validate_clusters`](referencia/kmedias.md): choice
  of the number of K-means clusters with four criteria and a report of the optimum of each one, silhouette
  plot, and validation of a clustering solution against the known class (matching of clusters
  and classes, confusion matrix, Accuracy, ARI and NMI) with the description of the clusters (means, SD,
  confidence intervals and a grid of radar charts, one per cluster, with the mean and its interval). Example in
  section 12 of the vehicles notebook.

- **New** [`prune_tree`](referencia/optimizacion.md#cost-complexity-pruning-of-trees-prune_tree):
  cost-complexity pruning (post-pruning) of decision trees, in classification and regression.
  It computes the sequence of effective alphas of the full tree, assesses each subtree by cross-validation
  and chooses alpha with the optimal criterion and with the one-standard-error rule (1-SE); plots of the
  CV curve (mean ± SE), of the pruning sequence and of the pruned tree.

- **New** [`predict_pattern` and `predict_subject`](referencia/patrones.md): radar charts to see
  what the subjects that receive each prediction look like. `predict_pattern` draws one radar per prediction
  group (probability bands, predicted class or quartiles of the response) with the median
  percentile of the test subjects and bars for the factors; `predict_subject`, one radar per test subject
  with its prediction, its group and its factors. Section 11 of the notebooks.
- `predict_pattern` and `predict_subject` accept the model from `variable_selection` and show only the
  selected predictors; the notebooks compare both patterns (section 11.3).

## 2026-12-10

- **New** [`variable_importance` and `shapley_values`](referencia/importancia.md): importance of the
  predictors according to the model itself and Shapley values with the `shap` library (exact for tree
  models and by permutations for the rest, including ensembles), with importance, swarm,
  dependence and single-observation plots. New `explain` extra (shap).
- **New** [`variable_selection`](referencia/seleccion.md): predictor selection by recursive feature
  elimination (RFE) with cross-validation, with a simple or a tuned model. It shows the metric as
  the predictors are added in order of relevance, compares the model with all and with the selected ones and
  returns the model trained with the selected ones. `list_selection_models` tells which models support
  the method. Includes the [theoretical background](referencia/seleccion.md#theoretical-background-of-recursive-elimination).
- `evaluate_predict` shows the confusion matrix plots as a percentage of each actual class
  (shades of blue), in training and test, before the classification report; the values are in
  `confusion` and the plot in `plot_confusion()`.
- **New** [`predict_model` and `evaluate_predict`](referencia/prediccion.md): prediction of the test
  sample or of new profiles with a train/test comparison of metrics, classification report, ROC curve,
  learning curve and sensitivity and specificity curve to choose the threshold.
- `optimize_model` no longer draws plots: it shows the comparison, hyperparameter and
  best-combination tables. New `search_table()` (replaces `plot()` and `plot_search()`).
- `optimize_model` keeps random, successive-halving and Bayesian search; grid search
  (`method="grid"`) is removed. The lists of categorical values are extended where possible (`p` of K
  neighbours, `max_features` of the forests).
- All functions use `seed=42` by default; `optimize_model` also sets the seed of the model.

## 2026-12-09

- **New** [`optimize_model`](referencia/optimizacion.md): tunes the hyperparameters of a trained model
  by cross-validation with random, successive-halving or Bayesian search
  (Optuna), and compares the base model with the tuned one. `model_train` accepts `params=` to
  train the model with the hyperparameters found. New `tuning` extra (Optuna).

- **New** [`model_train` and `model_ensemble`](referencia/entrenamiento.md): train the chosen model
  (from the catalogue or your own estimator) and combine models by voting or stacking, with the metrics of
  each model and of the combination. `cv_models` now accepts trained models and ensembles.
  Includes the [theoretical background](referencia/entrenamiento.md#theoretical-background-of-model-combination) of voting and stacking.
- **Regression** ([reference](referencia/regresion.md)): `compare_models` and `cv_models` accept continuous
  numeric responses, with 17 models (`list_regression_models`) and 7 metrics (`list_regression_metrics`,
  with SMAPE and adjusted R2); SMAPE by default. The housing notebook includes step 6.
- The output of `compare_models` and `cv_models` starts by stating the metric used.
- **Multiclass classification**: `compare_models` and `cv_models` accept responses with more than two classes,
  with *macro*-averaged metrics (`list_multiclass_metrics`), **no class weights** and
  **Balanced Accuracy** as the default metric in `compare_models` and `cv_models`;
  `register_multiclass_metric` for your own metrics. New notebook `ejemplo_vehiculos_multiclase`.
- **Binary classification** ([reference](referencia/binaria.md)), in two functions:
    - `compare_models`: trains 19 models (or a list) with their default hyperparameters on the whole
      training sample, without folds, with class weights 1 / (n majority / n minority); table
      with 11 metrics sorted by Recall (or the chosen one).
    - `cv_models`: stratified cross-validation (10 folds by default) of one metric with the
      preprocessing fitted in each fold; mean, standard deviation, confidence interval and plot.
    - New `list_binary_models`, `list_binary_metrics`, `binary_class_weights`,
      `register_binary_model` and `register_binary_metric`. The `boosting` extra includes CatBoost.
    - **Change**: the old `compare_models(X, y, task)` is renamed `compare_task_models`.
- Notebooks 01, 02 and 03 are replaced by **one complete example per dataset**
  (`ejemplo_ictus_clasificacion` and `ejemplo_viviendas_regresion`) with the whole process: installation,
  loading, descriptive analysis, splitting and preprocessing.

## 2026-12-07

- **Multidimensional scaling**: `dimred` accepts `cmds` (classical), `mds` (metric) and `nmds` (non-metric),
  with any dissimilarity or a precomputed matrix; Kruskal's Stress-1, RSQ and
  GOF measures; new `stress_table`, `plot_stress`, `plot_shepard` and `plot_point_stress`.
- **Change**: loadings, contributions (`kind="contribution"`, in %) and biplot only for linear methods;
  for nonlinear ones, new `plot_variable_map`. `project` is renamed `dimred`.
- Fixed the *X has feature names* warning when projecting new data.

- **New module** [`projection`](referencia/proyecciones.md), adapted from `cpl_lib.py`: `dimred`
  fits PCA and its variants (Incremental, Kernel, Sparse, Truncated SVD), factor analysis, ICA, NMF
  and manifold methods (Isomap, LLE, Spectral, MDS, t-SNE, UMAP) with a common output; `variance_table`,
  `plot_variance`, `choose_n_components`, `plot_loadings`, `plot_variables` (correlation
  circle), `plot_scores`, `biplot` and `plot_projections` work with all of them.
- **New** [`preproces_df`](referencia/preprocesado.md): preprocesses training and test in a single
  call without information leakage and returns `X_train, X_test, y_train, y_test` and the fitted pipeline.
  Imputation options (median by default, mean, mode, constant, KNN, iterative),
  scaling options (mean 0 and SD 1 by default, min-max, max-abs, robust, quantiles, Yeo-Johnson,
  Box-Cox) and factor encoding options (one-hot by default, ordinal, target). Adapted from
  `preprocesar_datos`.
- **Change**: `make_preprocessor`, `build_preprocessor` and the task workflows accept the same
  options and impute with the **median** by default (before, the mean). One-hot drops the
  first category by default, as in `preprocesar_datos`, and booleans are treated as factors.

- **New** [`dea_df`](referencia/eda.md): descriptive analysis in three sections (target, missing
  values and relational analysis with each predictor). The target always goes on the y axis; for numeric
  vs factor, the box plot is used.
- **New** [`split_sample`](referencia/datos.md): split into training, validation and test with
  stratification, seed and output as DataFrames or as `X`/`y`. Adapted from `preprocesar.py`.
  `Classification` and `Regression` use it internally.
- Help documentation (this website).
- Colab notebooks `01_instalacion_y_split_sample` and `02_analisis_descriptivo_dea_df`.

## Initial version (0.1.0)

- `Classification`, `Regression`, `Clustering`, `DimensionalityReduction` and `TimeSeries` workflows.
- `make_preprocessor`, `compare_models` and an extensible catalogue of models and metrics.
- Clustering, dimensionality reduction (linear and *manifold*) and time series.
