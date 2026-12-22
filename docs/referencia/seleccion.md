# Predictor selection

Module `ml4legos.selection`. `variable_selection` chooses the best set of predictors for a model by
**recursive feature elimination** (RFE) with cross-validation on the training sample. It works for
binary classification, multiclass classification and regression.

```python
from ml4legos import list_selection_models, model_train, optimize_model, variable_selection

X, y = train.drop(columns="stroke"), train["stroke"]
model = model_train(X, y, "ridge", preprocessor=r.pipeline, seed=42)

list_selection_models("classification")     # which models support RFE
sel = variable_selection(model, X, y)       # Recall, 10 folds, rule "best"
sel.selected                                # selected predictors, from most to least relevant
sel.table                                   # metric as predictors are added in order of relevance
sel.comparison                              # all predictors vs. the selected ones (same folds)
sel.metrics                                 # all metrics on the training sample
sel.model                                   # model trained only with the selected predictors
sel.plot()                                  # evolution of the metric

# also with the optimised model
opt = optimize_model(model, X, y)
sel = variable_selection(opt, X, y, metric="AUC", rule="one_se")

# models without their own importance (K neighbours, QDA, SVM with kernel...)
sel = variable_selection(knn, X, y, method="forward")
```

The model in `sel.model` is a `TrainedModel` like those returned by `model_train`: it receives the
full data set (it keeps only the selected predictors) and can be passed directly to `predict_model`,
`evaluate_predict`, `cv_models` or `optimize_model`.

The output shows:

1. which catalogue models support the method and which do not;
2. the metric table (mean, SD and confidence interval over the folds) as predictors are added in order
   of relevance, with the chosen number marked with `*`;
3. the list of selected predictors;
4. the comparison, with the same folds, of the model with all predictors and with the selected ones;
5. all the metrics of both models on the training sample;
6. the plot of the evolution of the metric, with its confidence interval.

## Methods

- `method="rfe"` (default): recursive feature elimination, guided by the importance given by the model.
- `method="forward"`: forward selection. It starts without predictors and at each step adds the one
  that most improves the metric in an inner cross-validation (`inner_folds`). It works with **any
  model**, but it trains many more models.

## Models it can be used with

RFE needs the model to say how much each predictor contributes. It uses:

| Models | Importance |
|---|---|
| Linear: linear and logistic regression (with or without penalty), LDA, linear SVM | absolute value of the coefficients (`coef_`); in multiclass, summed over the classes |
| RANSAC | absolute value of the coefficients of the model fitted to the inliers |
| Trees, random forests, Extra Trees, AdaBoost, gradient boosting, XGBoost, LightGBM, CatBoost | feature importances (`feature_importances_`) |

Models that provide neither are not supported: K nearest neighbours, SVM with radial kernel, QDA,
Naive Bayes and histogram-based boosting (`hgb`): use `method="forward"` with them. Nor does it apply to combinations of several models
(voting or stacking): each model in the combination would rank the predictors differently.
`list_selection_models(task)` gives the full list.

## Theoretical background of recursive elimination

### The problem

With $p$ predictors there are $2^p - 1$ possible subsets, too many to try them all as soon as $p$
exceeds a few dozen. Selection methods explore only some of them following a strategy. RFE (Guyon et
al., 2002) is a **backward elimination guided by the model itself**: instead of trying to remove each
predictor (which requires training $p$ models at each step), it removes the one the model considers
least important.

### The algorithm

Let $S_p$ be the set of the $p$ predictors.

1. Train the model with $S_k$ (initially $k = p$).
2. Compute the importance $I_j$ of each predictor $j \in S_k$.
3. Remove the least important one: $S_{k-1} = S_k \setminus \{\arg\min_j I_j\}$.
4. Repeat until the minimum number of predictors (`min_features`) is reached.

The reverse order of elimination is the **order of relevance**: the last predictor left is the most
relevant. Because the model is retrained after each elimination, the importance is recomputed without
the removed predictor; this accounts for two correlated predictors sharing importance, so that when one
is removed the other recovers it.

### Importance of each predictor

- **Linear models.** The importance is $|\hat\beta_j|$. It is only comparable across predictors if they
  are on the same scale: that is why the `preproces_df` preprocessing, which standardises the numeric
  variables, is recommended. In multiclass classification there is one coefficient per class and the
  sum $\sum_c |\hat\beta_{cj}|$ is used.
- **Trees and their ensembles.** The importance is the total reduction in impurity (Gini, entropy or
  squared error) achieved by the splits on that predictor, averaged over the trees (or the number of
  times it is used, or the gain, depending on the boosting library).

### Categorical predictors

A factor with $L$ levels enters the model as $L-1$ dummy columns. `variable_selection` works with the
**original** predictors: the importance of a factor is the sum of that of its columns, and the factor
enters or leaves as a whole. In this way the selection says which variables must be collected, not
which levels. The sum slightly favours factors with many levels; keep this in mind when interpreting
the order.

### How many predictors: cross-validation

The order of relevance does not say how many predictors to keep. To choose it, as scikit-learn's
`RFECV` does, the elimination is repeated **within each fold** of the cross-validation:

1. In fold $f$ the full elimination is carried out on its training part and each intermediate model
   (with $k = p, p-1, \dots, 1$ predictors) is evaluated on the held-out part: $M_f(k)$.
2. For each $k$, the mean $\bar M(k)$ and the standard deviation $s(k)$ over the $K$ folds give the
   confidence interval $\bar M(k) \pm t_{K-1}\, s(k)/\sqrt{K}$.
3. Rule `"best"`: $k^* = \arg\max_k \bar M(k)$ (or the minimum, if the metric is an error).
   Rule `"one_se"`: the smallest $k$ with $\bar M(k) \ge \bar M(k_{\text{best}}) - s(k_{\text{best}})/\sqrt{K}$,
   that is, the simplest model whose metric is within one standard error of the best
   (Breiman et al., 1984; Hastie et al., 2009).

Finally, the elimination with the **whole** training sample gives the order of relevance, and the
first $k^*$ predictors are selected. Evaluating each $k$ within the folds means the held-out part does
not take part in the elimination, so $\bar M(k)$ is not biased by the selection itself.

### Why can the metric drop when a predictor is added?

RFE ranks predictors by their **importance within the model** (coefficients or impurity reduction), not by how much each one improves the metric. Moreover, the metric for each number of predictors is computed on the observations held out in each fold: a predictor that the model uses (and therefore has importance) may contribute nothing to new data, or contribute noise, and then the metric drops. On the training data the fit almost always improves when variables are added; out of sample it need not. That is why the curve is not monotonic and the selection uses its maximum (or the standard-error rule), not the last predictor.

### Final comparison

The model with all predictors and the model with the selected ones are evaluated on **the same
folds**, so the difference in means is due to the predictors and not to how the data were split. The
comparison with the selected predictors is somewhat optimistic (they were chosen with the whole
training sample): the honest evaluation is the one on the test sample with `evaluate_predict`.

Removing predictors usually keeps or slightly improves the metric (less variance) and gives a model
that is easier to interpret and cheaper to apply, because fewer variables need to be collected. If the
intervals of the two models overlap a lot, the `"one_se"` rule lets you keep the simpler one.

### Limitations

- Importance depends on the model: a linear model does not see non-linear relationships that a forest
  does detect, so the two may rank the predictors differently.
- With highly correlated predictors the order may change from one fold to another; the per-fold metric
  table (`folds`) helps to see that variability.
- Impurity-based tree importance favours predictors with many distinct values. Permutation importance
  and Shapley analysis, covered later, do not have that bias.

### References

- Guyon, I., Weston, J., Barnhill, S. and Vapnik, V. (2002). Gene selection for cancer classification
  using support vector machines. *Machine Learning*, 46, 389-422.
- Breiman, L., Friedman, J., Olshen, R. and Stone, C. (1984). *Classification and Regression Trees*.
  Wadsworth.
- Hastie, T., Tibshirani, R. and Friedman, J. (2009). *The Elements of Statistical Learning* (2nd ed.),
  section 7.10. Springer.
- Kuhn, M. and Johnson, K. (2019). *Feature Engineering and Selection*, chapter 11. CRC Press.

## Reference

::: ml4legos.selection.variable_selection

::: ml4legos.selection.SelectionResult

::: ml4legos.selection.list_selection_models

::: ml4legos.selection.SELECTION_METHODS

::: ml4legos.selection.SELECTION_RULES
