# Train and combine models

Module `ml4legos.training`. It works for binary classification, multiclass classification and regression, with the same
class weights, metrics and preprocessing as `compare_models` and `cv_models`.

## Train the chosen model: `model_train`

Trains the model chosen by the user on the training sample. The model can be a
catalogue identifier (`list_binary_models()`, `list_regression_models()`) or any untrained
scikit-learn estimator, with the hyperparameters you want.

```python
from ml4legos import model_train

r = preproces_df(train, test, "stroke")
X, y = train.drop(columns="stroke"), train["stroke"]

model = model_train(X, y, "ridge", preprocessor=r.pipeline, seed=42)
model.metrics           # metrics on the training sample
model.get_params()      # hyperparameters (to tune them later)
model.unfitted()        # untrained pipeline with the same configuration
model.predict(X_new)    # original labels (or values, in regression)
model.predict_proba(X_new)

from sklearn.ensemble import RandomForestClassifier
custom = model_train(X, y, RandomForestClassifier(n_estimators=500), preprocessor=r.pipeline)
```

With `preprocessor=` the preprocessing stays inside the model, which receives unpreprocessed data
directly; this is the recommended way to predict and to cross-validate.

`class_weight="balanced"` weighs the classes by the inverse of their size in **any** classification
problem, also multiclass, where no weights are used by default. The models without weights that have
prior probabilities (LDA, QDA, RDA, Naive Bayes) then use the same prior for every class.
`balance=` resamples the training sample instead, see [Class balancing](equilibrado.md).

`name=` gives the model its own name, and `model.rename("Without weights")` returns a renamed copy, so that several
versions of the same model can be told apart in `cv_models`; a dictionary `{name: model}` also works.
`model.classes` has the names of the classes and `model.estimator` the trained scikit-learn estimator,
which works with the codes 0, 1, 2...

## Combine models: `model_ensemble`

Combines two or more models (results of `model_train` or catalogue identifiers) with the scikit-learn
methods and trains the combination on the training sample:

| Method | scikit-learn | How it combines |
|---|---|---|
| `"voting"` | `VotingClassifier`, `VotingRegressor` | Classification: mean of the probabilities (`voting="soft"`, the default if all of them compute probabilities) or most voted class (`"hard"`). Regression: mean of the predictions. `weights=` gives more weight to some models. |
| `"bagging"` | `BaggingClassifier`, `BaggingRegressor` | `n_estimators` copies of **one** model, each trained with a bootstrap sample of the cases; their predictions are averaged. It gives the out-of-bag estimate. |
| `"stacking"` | `StackingClassifier`, `StackingRegressor` | A final model learns to combine the predictions of the models, obtained by cross-validation (`folds=5`). By default, logistic regression (with the class weights in binary problems) or `RidgeCV` in regression. |

```python
m1 = model_train(X, y, "ridge", preprocessor=r.pipeline, seed=42, show=False)
m2 = model_train(X, y, "gbc", preprocessor=r.pipeline, seed=42, show=False)

vote = model_ensemble([m1, m2, "ada"], X, y, preprocessor=r.pipeline, seed=42)
stacked = model_ensemble([m1, m2], X, y, method="stacking", seed=42)
bagged = model_ensemble(["dt"], X, y, method="bagging", n_estimators=200, preprocessor=r.pipeline)
vote.metrics            # one row per model and the last one with the combination

cv_models(X, y, models=[m1, m2, vote, stacked], seed=42)   # comparison by cross-validation
```

The `model_ensemble` table gives all the metrics on the training sample for each model and
for the combination. To find out whether the combination beats the models on unseen data, pass
all of them to `cv_models`, which accepts trained models and ensembles alongside catalogue identifiers.

Models that receive the class weights as `sample_weight` (AdaBoost, Gradient Boosting, XGBoost,
CatBoost) keep them inside the combination.

### Which models to combine

An ensemble improves on its members only if they fail in different cases. `model_diversity` gives the
correlation between their errors, and `select_ensemble` builds a voting ensemble adding, at each
step, the model that most improves the cross-validation metric.

```python
models = {"Ridge": m1, "GBC": m2, "Trees": bagged}
model_diversity(models, X, y)             # correlation between the errors
com = select_ensemble(models, X, y)       # forward selection of the members
com.selected                              # names of the models chosen
com.model                                 # trained ensemble, ready for evaluate_predict
```

## Theoretical background of model combination

**General idea.** Start from $M$ base models $f_1,\dots,f_M$ trained on the same sample and build a joint predictor from their predictions. The combination improves when the models are good on their own and **make mistakes on different observations**: their errors cancel out. In regression, if the errors of the $M$ models have the same variance $\sigma^2$ and a mean correlation $\rho$, the variance of the error of their mean is

$$
\operatorname{Var}\Big(\frac{1}{M}\sum_{m=1}^{M} e_m\Big) = \rho\,\sigma^2 + \frac{1-\rho}{M}\,\sigma^2 .
$$

If the models are very similar ($\rho \approx 1$), combining them reduces nothing; the more different they are (small $\rho$), the more the variance is reduced. Combination mainly reduces the **variance**, not the bias, and mixing a good model with clearly worse ones can make it worse. That is why it is advisable to combine models from different families (linear, neighbours, trees, *boosting*) with similar performance.

### Voting (`method="voting"`)

The models are combined with **weights set in advance** $w_1,\dots,w_M$ (equal unless `weights=` is given). Each model is trained independently on the whole training sample and there is no learning stage for the combination.

- **Majority vote** (`voting="hard"`): each model votes for a class and the class with the most weighted votes wins,
  $\hat y(x) = \arg\max_k \sum_{m} w_m\, I\big(\hat y_m(x) = k\big)$.
  Ties are broken in favour of the class that comes first in order. It gives no probabilities, so AUC, PR-AUC and Brier are not computed. The classic justification is Condorcet's jury theorem: if $M$ **independent** classifiers are each correct with probability $p > 0.5$, the probability that the majority is correct tends to 1 as $M$ grows. In practice the models are not independent and the improvement is much smaller.
- **Soft vote** (`voting="soft"`, the default if all models give probabilities): the estimated probabilities of each class are averaged,
  $\hat p_k(x) = \sum_{m} w_m\, \hat p_{mk}(x) \big/ \sum_{m} w_m$, and the class with the highest mean probability is chosen. It takes advantage of the confidence of each model (a 0.95 weighs more than a 0.55), but requires well-calibrated probabilities: a model with extreme probabilities dominates the mean.
- **Regression**: the prediction is the weighted mean $\hat y(x) = \sum_{m} w_m\, \hat y_m(x) \big/ \sum_{m} w_m$.

### Stacking (`method="stacking"`)

Proposed by Wolpert (1992) and Breiman (1996). Instead of setting the weights, **a second model, the meta-model $g$, learns to combine** the predictions of the base models. Training has three stages:

1. **Out-of-fold predictions.** The sample is split into $K$ folds (`folds=5`, stratified in classification). For each fold, each base model is trained on the other $K-1$ and predicts the fold left out. This way each observation $i$ receives a prediction $z_{im}$ from each model $m$ made **without having seen it**.
2. **Training the meta-model.** These predictions form a new predictor matrix $Z$ and $g$ is trained with $(Z, y)$. In classification the probabilities are used (in binary problems, only that of the positive class; in multiclass, one column per class and model); if a model does not give them, its decision function or its prediction. By default $g$ is a logistic regression (with the class weights in binary problems) in classification and `RidgeCV` (ridge regression with the penalty chosen by cross-validation) in regression. Its coefficients show how much each base model weighs.
3. **Final model.** Each base model is retrained on the whole sample. For a new observation, $\hat y(x) = g\big(f_1(x), \dots, f_M(x)\big)$.

Out-of-fold predictions are the key to the method. If $g$ were trained with the predictions of the models on their own training sample, it would give all the weight to the most overfitted model (the one that is 100 % accurate on training) and would fail on new data. The meta-model must be simple and regularized, because the predictions of the base models are usually highly correlated with each other.

### Comparison

| | Voting | Stacking |
|---|---|---|
| Model weights | Fixed (equal or those in `weights=`) | Learned by the meta-model |
| Trainings of each base model | 1 | $K + 1$ (6 with `folds=5`) |
| Risk | A bad model drags the mean down | Overfitting of the meta-model if there are few data |
| When to use it | Models of similar quality | Models of different quality or complementary models |

**How to evaluate the combination.** The `model_ensemble` metrics are computed on the same training sample and are optimistic, especially if some base model is overfitted. To find out whether the combination beats the separate models, pass all of them to `cv_models`. For stacking this means a nested cross-validation: 10 outer folds and, inside each one, the $K$ folds of the meta-model. That is why it takes much longer than the separate models.

*References*: Wolpert, D. H. (1992). Stacked generalization. *Neural Networks*, 5(2), 241-259. Breiman, L. (1996). Stacked regressions. *Machine Learning*, 24, 49-64. Hastie, Tibshirani and Friedman (2009). *The Elements of Statistical Learning*, 2nd ed., section 8.8. Kuncheva, L. I. (2014). *Combining Pattern Classifiers*, 2nd ed. Wiley.

::: ml4legos.training.model_train

::: ml4legos.training.model_ensemble

::: ml4legos.committees.model_diversity

::: ml4legos.committees.select_ensemble

::: ml4legos.committees.CommitteeResult

::: ml4legos.training.TrainedModel
