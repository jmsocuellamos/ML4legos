# Binary and multiclass classification

Training and comparison of classification models, in two steps. Both functions work
for responses with two classes (binary) or more (multiclass): they detect the number of classes and use
the matching metrics. Module
`ml4legos.binary`.

1. **`compare_models`**: trains all the models (or those in a list) with their default
   hyperparameters on **the whole training sample**, without folds, and gives a table with the models in the
   rows and the metrics in the columns, sorted by Recall in binary problems and Balanced Accuracy in multiclass ones
   (or the chosen metric). The metrics are
   computed on the training sample itself: they are goodness-of-fit measures, optimistic for models
   that memorize the data (an unpruned tree is 100 % accurate).
2. **`cv_models`**: stratified cross-validation (10 folds by default) of **a single metric**,
   with the preprocessing fitted inside each fold. It gives the mean, standard deviation and confidence
   interval of each model and a sorted plot with the intervals.

```python
from ml4legos import compare_models, cv_models, list_binary_models, list_binary_metrics

list_binary_models()      # available models and how class weights are applied
list_binary_metrics()     # available metrics

r = preproces_df(train, test, "stroke")
comp = compare_models(r.X_train, r.y_train)                       # all of them, sorted by Recall
comp = compare_models(r.X_train, r.y_train, models=["lr", "rf", "xgboost"], sort="AUC")

cv = cv_models(train.drop(columns="stroke"), train["stroke"],
               preprocessor=r.pipeline)                           # all of them, Recall, 10 folds
cv = cv_models(train.drop(columns="stroke"), train["stroke"], preprocessor=r.pipeline,
               models=comp.top(5), metric="AUC", folds=5)
cv.table           # mean, SD and confidence interval by model
cv.folds           # value of each fold
cv.plot()          # sorted plot with intervals
```

## Models

They all use their default hyperparameters. Lasso needs the `liblinear` *solver* and Elastic-Net
`saga` with `l1_ratio=0.5`; that is the only change.

| ID | Model | Class weights |
|---|---|---|
| `lr` | Unpenalized logistic regression | `class_weight` |
| `ridge` | Ridge (L2) logistic regression | `class_weight` |
| `lasso` | Lasso (L1) logistic regression | `class_weight` |
| `enet` | Elastic-Net logistic regression | `class_weight` |
| `lda` | Linear discriminant analysis | priors = proportions (equal with `"balanced"`) |
| `qda` | Quadratic discriminant analysis | priors = proportions (equal with `"balanced"`) |
| `rda` | Regularized discriminant analysis, between LDA and QDA | priors = proportions (equal with `"balanced"`) |
| `nb` | Gaussian Naive Bayes | priors = proportions (equal with `"balanced"`) |
| `knn` | K nearest neighbours | does not support weights |
| `svm_linear` | Linear SVM (`LinearSVC`) | `class_weight` |
| `svm_rbf` | SVM with RBF kernel (`SVC`) | `class_weight` |
| `dt` | Decision tree | `class_weight` |
| `rf` | Random Forest | `class_weight` |
| `et` | Extra Trees | `class_weight` |
| `bag` | Bagging of trees | `sample_weight` |
| `ada` | AdaBoost | `sample_weight` |
| `gbc` | Gradient Boosting | `sample_weight` |
| `hgb` | Histogram Gradient Boosting | `class_weight` |
| `xgboost` | XGBoost (`boosting` extra) | `sample_weight` |
| `lightgbm` | LightGBM (`boosting` extra) | `class_weight` |
| `catboost` | CatBoost (`boosting` extra) | `sample_weight` |

XGBoost, LightGBM and CatBoost are installed with `pip install "ml4legos[boosting]"`.

## Class weights

Binary classification only. With `class_weight=True` (default) the majority class gets weight 1 and the minority class
$a = n_{\text{majority}} / n_{\text{minority}}$ (function `binary_class_weights`). LDA, QDA and
Naive Bayes, which do not support weights, use the proportion of each class in the
training sample as prior probabilities. K neighbours is trained without weights.

## Metrics

The positive class is the minority class unless `pos_label` is given. The metrics can be requested by
their name or by the scikit-learn one (`"roc_auc"`, `"balanced_accuracy"`, `"average_precision"`...).

| Metric | What it measures |
|---|---|
| Accuracy | Share of correct predictions |
| Balanced Accuracy | Mean of sensitivity and specificity |
| Recall | Sensitivity: positives detected (sorts the table by default) |
| Specificity | Negatives correctly identified |
| Precision | Positive predictive value |
| NPV | Negative predictive value |
| F1 | Harmonic mean of precision and sensitivity |
| Kappa | Cohen's kappa |
| AUC | Area under the ROC curve |
| PR-AUC | Area under the precision-recall curve |
| Brier | Squared error of the probability (lower is better) |

SVMs do not compute probabilities: AUC and PR-AUC use their `decision_function` and Brier is left as NaN. `register_binary_metric` adds your own metrics.

## Multiclass classification

With more than two classes the same models are used (with `liblinear` changed to `saga` in Lasso, because
`liblinear` only supports two classes), **without class weights**, and the default metric, in both
`compare_models` and `cv_models`, is **Balanced Accuracy**: the mean of the sensitivity of each class,
which already gives the same weight to all classes whatever their size. Available metrics
(`list_multiclass_metrics()`):

| Metric | What it measures |
|---|---|
| Accuracy | Share of correct predictions |
| Balanced Accuracy | Mean of the sensitivity of each class (default: it sorts the table and is used in `cv_models`) |
| Recall | Mean sensitivity over the classes (*macro*); equal to Balanced Accuracy |
| Specificity | Mean specificity over the classes (*macro*) |
| Precision | Mean precision over the classes (*macro*) |
| NPV | Mean negative predictive value (*macro*) |
| F1 | Mean F1 over the classes (*macro*) |
| Kappa | Cohen's kappa |
| AUC | Area under the ROC curve of each class against the rest, averaged (*macro*) |
| PR-AUC | Area under the precision-recall curve of each class against the rest (*macro*) |
| Brier | Sum of squared errors of the probabilities of all classes, from 0 to 2 (lower is better) |

Each per-class metric is computed for that class against the rest and then averaged without weighting
(*macro*): all classes count the same, whatever their size. SVMs do not compute probabilities,
so AUC, PR-AUC and Brier are left as NaN. Passing `class_weight=True` with more than two classes raises an
error. The `class_weights` function is still available to compute the weights $n_{\text{majority}} / n_k$
if you want to use them outside these functions. The models predict codes `0, ..., K-1`; the corresponding labels are in `.classes`.

## Confidence intervals

In `cv_models`, for each model, with the $k$ fold values:

$$\bar{m} \pm t_{k-1,\,1-\alpha/2}\,\frac{s}{\sqrt{k}}$$

clipped to the possible range of the metric. The interval is only a guide: the folds
share training cases and their values are not independent.

## Preprocessing inside each fold

`cv_models` receives the **unpreprocessed** data and the `preproces_df` pipeline in `preprocessor=`: it is
cloned without what it learned and fitted in each fold with the training data of that fold only. If
it is given already preprocessed data (without `preprocessor`), the scaling would have seen the validation fold.

::: ml4legos.binary.compare_models

::: ml4legos.binary.ModelComparison

::: ml4legos.binary.cv_models

::: ml4legos.binary.CVResult

::: ml4legos.binary.list_binary_models

::: ml4legos.binary.list_binary_metrics

::: ml4legos.binary.class_weights

::: ml4legos.binary.binary_class_weights

::: ml4legos.binary.list_multiclass_metrics

::: ml4legos.binary.register_binary_model

::: ml4legos.binary.register_binary_metric

::: ml4legos.binary.register_multiclass_metric
