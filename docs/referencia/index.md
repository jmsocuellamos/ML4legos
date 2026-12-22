# Function reference

Everything listed here is imported directly from `ml4legos`, for example
`from ml4legos import split_sample, dea_df`.

| Function or class | What it is for | Page |
|---|---|---|
| `split_sample` | Split into training, validation and test, with stratification and seed | [Data splitting](datos.md) |
| `dea_df` | Descriptive analysis of the target, of the missing values and of the relationships with each predictor | [Descriptive analysis](eda.md) |
| `preproces_df` | Preprocess train and test in one call (without leakage): separate `X`/`y` and fitted pipeline | [Preprocessing](preprocesado.md) |
| `make_preprocessor` | Automatic preprocessing (imputation, scaling, one-hot) as a `Pipeline` | [Preprocessing](preprocesado.md) |
| `build_preprocessor`, `infer_column_types` | Preprocessing with columns given by hand; type detection | [Preprocessing](preprocesado.md) |
| `compare_models` | Classification (binary or multiclass) and [regression](regresion.md): train all the models (or a list) on the training sample and compare their metrics | [Classification](binaria.md) |
| `cv_models` | Classification (binary or multiclass) and [regression](regresion.md): cross-validation of one metric with preprocessing in each fold; confidence intervals and plot | [Classification](binaria.md) |
| `list_binary_models`, `list_binary_metrics` | Models and metrics available for binary classification | [Classification](binaria.md) |
| `model_train`, `TrainedModel` | Train the chosen model (catalogue or your own estimator) to predict and tune hyperparameters | [Train and combine](entrenamiento.md) |
| `model_ensemble` | Combine models by voting, bagging or stacking (binary, multiclass and regression) with all their metrics | [Train and combine](entrenamiento.md) |
| `optimize_model`, `search_space`, `list_search_spaces` | Tune the hyperparameters of a trained model by cross-validation (random, grid, halving or Bayesian) and compare it with the base model | [Tune hyperparameters](optimizacion.md) |
| `prune_tree`, `PruningResult` | Cost-complexity pruning (post-pruning) of a decision tree: sequence of subtrees, cross-validation and choice of alpha with the optimal criterion and the 1-SE rule | [Tune hyperparameters](optimizacion.md#cost-complexity-pruning-of-trees-prune_tree) |
| `predict_model`, `PredictionResult` | Predict the test sample or the profile of a new observation and compare the training and test metrics | [Predict and evaluate](prediccion.md) |
| `evaluate_predict`, `EvaluationReport` | Evaluate on training and test: metrics, classification report, ROC curve, learning curve and classification threshold | [Predict and evaluate](prediccion.md) |
| `variable_selection`, `list_selection_models`, `SelectionResult` | Select predictors by recursive feature elimination (RFE) or forward selection with cross-validation and compare the model with all and with the selected ones | [Predictor selection](seleccion.md) |
| `variable_importance`, `list_importance_models`, `ImportanceResult` | Importance of each predictor according to the model itself (coefficients or feature importances), with a sorted plot | [Importance and Shapley](importancia.md) |
| `shapley_values`, `list_shap_models`, `ShapResult` | Shapley values (SHAP) of each predictor for each observation, for any model | [Importance and Shapley](importancia.md) |
| `predict_pattern`, `PatternResult` | Prediction pattern: radar with the median profile of the test subjects of each prediction group and bars for the factors | [Prediction patterns](patrones.md) |
| `predict_subject`, `SubjectResult` | Radar of the profile of test subjects (random or chosen) with their prediction and group | [Prediction patterns](patrones.md) |
| `variable_permutation`, `PermutationResult` | Permutation importance of each predictor, for any model, as a star and a table | [Importance and Shapley](importancia.md) |
| `list_balance_methods`, `EqualPriorClassifier` | Resampling methods for `balance=`; classifier with the same prior for every class | [Class balancing](equilibrado.md) |
| `cv_threshold`, `ThresholdResult` | Choose the threshold of a binary model by cross-validation | [Class balancing](equilibrado.md) |
| `class_profiles`, `actual_vs_predicted`, `coefficient_star` | Star plots: profile of each class, actual against assigned class, and weight of the predictors | [Star plots](estrellas.md) |
| `summarize_models`, `review_model`, `ModelReview` | Training and test metrics of several models side by side; full review of one model | [Star plots and review](estrellas.md) |
| `hyperparameter_curve`, `CurveResult`, `calibration_curves`, `staged_curves`, `oob_curve` | Curves by hyperparameter, calibration, number of trees (boosting and out-of-bag) | [Curves](curvas.md) |
| `decision_regions` | Decision regions of one or several classifiers with two predictors | [Curves and regions](curvas.md) |
| `check_discriminant`, `canonical_plot`, `CanonicalResult`, `discriminant_contributions`, `RegularizedDiscriminantAnalysis` | Assumptions, canonical plane and contributions of discriminant analysis; RDA | [Discriminant analysis](discriminante.md) |
| `draw_tree`, `tree_rules`, `tree_path` | Drawing, rules and path of a case in a decision tree | [Trees and SVM](arboles.md) |
| `SVMClassifier`, `svm_margin` | SVM with probabilities; border, margin and support vectors | [Trees and SVM](arboles.md) |
| `model_diversity`, `select_ensemble`, `CommitteeResult` | Correlation between the errors of several models; choice of the members of an ensemble | [Train and combine](entrenamiento.md) |
| `detect_anomalies`, `AnomalyDetector`, `AnomalyResult`, `gain_curve` | Anomaly detection and gain curve | [Anomaly detection](anomalias.md) |
| `list_regression_models`, `list_regression_metrics`, `register_regression_model`, `register_regression_metric` | Regression models and metrics for `compare_models` and `cv_models` | [Regression](regresion.md) |
| `list_multiclass_metrics` | Metrics available for multiclass classification | [Classification](binaria.md) |
| `class_weights`, `binary_class_weights`, `register_binary_model`, `register_binary_metric`, `register_multiclass_metric` | Class weights; adding models and metrics | [Classification](binaria.md) |
| `compare_task_models` | Compare models for any supervised task by cross-validation (used by `Classification` and `Regression`) | [Compare models](comparar.md) |
| `Leaderboard` | Result of a comparison: table, best model, plot | [Compare models](comparar.md) |
| `register_model`, `list_models` | Add models to the catalogue and list them | [Models and metrics](catalogo.md) |
| `register_metric` | Add your own metrics | [Models and metrics](catalogo.md) |
| `Classification`, `Regression` | Complete workflow for supervised problems | [Task workflows](flujos.md) |
| `Clustering`, `DimensionalityReduction`, `TimeSeries` | Workflows for the other tasks | [Task workflows](flujos.md) |
| `compare_clusterings`, `choose_k`, `cluster_profile` | Clustering | [Clustering](clustering.md) |
| `Kmeans_selected_k`, `KSelectionResult` | K-means: choose the number of clusters with the elbow, the silhouette, Calinski-Harabasz and Davies-Bouldin | [K-means](kmedias.md) |
| `silhouette_plot`, `SilhouetteResult` | Silhouette plot of a clustering solution | [K-means](kmedias.md) |
| `validate_clusters`, `ClusterValidation` | Validate a clustering solution against the known class (confusion, Accuracy, ARI, NMI) and describe the clusters (means, confidence intervals and a radar per cluster) | [K-means](kmedias.md) |
| `plot_dendrogram`, `DendrogramResult` | Dendrogram of a hierarchical clustering (`AgglomerativeClustering`, Pipeline or scipy matrix), with truncation, cut and merge heights | [Hierarchical clustering](jerarquico.md) |
| `Hclust_selected_k` | Hierarchical clustering: choose the number of clusters with the same criteria as K-means | [Hierarchical clustering](jerarquico.md) |
| `linkage_matrix` | scipy linkage matrix from an `AgglomerativeClustering` | [Hierarchical clustering](jerarquico.md) |
| `dimred` | Fit PCA, Kernel PCA, factor analysis, ICA, NMF, Isomap, t-SNE, UMAP, MDS... with a common output | [Principal components and manifold](proyecciones.md) |
| `variance_table`, `plot_variance`, `choose_n_components` | Explained variance, scree plot and number of components | [Principal components and manifold](proyecciones.md) |
| `plot_loadings`, `plot_variables`, `plot_scores`, `biplot` | Loadings, correlation circle, individuals and biplot | [Principal components and manifold](proyecciones.md) |
| `plot_projections`, `plot_variable_map` | Several methods side by side; projection coloured by each variable | [Principal components and manifold](proyecciones.md) |
| `stress_table`, `plot_stress`, `plot_shepard`, `plot_point_stress` | Fit of multidimensional scaling (Stress-1, RSQ, GOF) | [Principal components and manifold](proyecciones.md) |
| `compare_embeddings`, `plot_embedding` | Dimensionality reduction and *manifold learning* | [Dimensionality reduction](reduccion.md) |
| `compare_forecasters`, `backtest`, forecasters | Time series | [Time series](series.md) |
