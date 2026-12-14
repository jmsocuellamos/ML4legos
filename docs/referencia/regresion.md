# Regression

Training and comparison of regression models with the **same functions** as in classification,
`compare_models` and `cv_models`. They detect that the problem is a regression when the response is
numeric with more than 20 distinct values (it can be forced with `task="regression"`). Catalogues in the
module `ml4legos.regression`.

1. **`compare_models`**: trains all the models (or a list) with their default hyperparameters on
   **the whole training sample**, without folds. Table with the models in the rows and the metrics in
   the columns, sorted by **SMAPE** (or the chosen metric). They are goodness-of-fit measures on the same sample.
2. **`cv_models`**: cross-validation (10 folds by default, shuffled `KFold`) of **a single
   metric** (SMAPE by default), with the preprocessing fitted inside each fold. Mean, standard
   deviation, confidence interval and sorted plot.

```python
from ml4legos import compare_models, cv_models, list_regression_models, list_regression_metrics

list_regression_models()
list_regression_metrics()

r = preproces_df(train, test, "median_house_value")
comp = compare_models(r.X_train, r.y_train)                        # all of them, sorted by SMAPE
cv = cv_models(train.drop(columns="median_house_value"), train["median_house_value"],
               preprocessor=r.pipeline, metric="RMSE", models=["lr", "rf", "hgb"])
```

In regression there are no class weights and no `pos_label`.

## Models

| ID | Model | Family |
|---|---|---|
| `lr` | Linear regression (least squares) | Linear |
| `ridge`, `lasso`, `enet` | Ridge, Lasso, Elastic-Net | Penalized linear |
| `ransac` | RANSAC | Robust linear |
| `knn` | K neighbours | Neighbours |
| `svr_linear`, `svr_rbf` | Linear SVR and SVR with RBF kernel | SVM |
| `dt` | Decision tree | Tree |
| `rf`, `et` | Random Forest, Extra Trees | Bagging |
| `ada`, `gbr`, `hgb` | AdaBoost, Gradient Boosting, Histogram Gradient Boosting | Boosting |
| `xgboost`, `lightgbm`, `catboost` | XGBoost, LightGBM, CatBoost (`boosting` extra) | Boosting |

They all use the scikit-learn default hyperparameters. SVR (`epsilon=0.1`, `C=1`) is designed
for responses with a scale close to 1 and works badly with large values (for example, prices in
dollars) unless its hyperparameters are tuned.

## Metrics

| Metric | What it measures | Better |
|---|---|---|
| MAE | Mean absolute error | lower |
| MSE | Mean squared error | lower |
| RMSE | Root of the MSE, in the units of the response | lower |
| MAPE | Mean absolute error relative to $y$ (0.1 = 10 %) | lower |
| SMAPE | Symmetric mean absolute percentage error (default) | lower |
| R2 | Coefficient of determination (1 = perfect; it can be negative) | higher |
| Adjusted R2 | R2 adjusted for the number of predictors | higher |

**SMAPE** (*symmetric mean absolute percentage error*) compares the error with the mean of the actual
and predicted values, so it treats over- and under-predictions alike and does not blow up
when $y$ is close to 0, as MAPE does:

$$\text{SMAPE} = \frac{1}{n}\sum_{i=1}^{n}\frac{2\,|y_i-\hat y_i|}{|y_i|+|\hat y_i|}$$

It goes from 0 (perfect) to 2; 0.1 is equivalent to a 10 % error. If $y_i = \hat y_i = 0$ the term is 0.

**Adjusted R2** penalizes the number of predictors $p$ used by the model (the columns after
preprocessing, for example after one-hot encoding):

$$R^2_{\text{adj}} = 1 - (1-R^2)\,\frac{n-1}{n-p-1}$$

They can also be requested with the scikit-learn names (`"neg_root_mean_squared_error"`, `"r2"`...).
`register_regression_metric` and `register_regression_model` add your own metrics and models.

::: ml4legos.regression.list_regression_models

::: ml4legos.regression.list_regression_metrics

::: ml4legos.regression.register_regression_model

::: ml4legos.regression.register_regression_metric
