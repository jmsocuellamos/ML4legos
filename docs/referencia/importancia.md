# Predictor importance and Shapley values

Module `ml4legos.importance`. Two functions to analyse how a model uses its predictors:

- `variable_importance`: the importance computed by the **model itself** (coefficients or feature
  importances), only for the models that have it.
- `shapley_values`: the **Shapley values** (SHAP) of each predictor for each observation, with the
  [`shap`](https://shap.readthedocs.io) library. They can be computed for **all** models.

Both work with the original predictors: for a factor, its *dummy* columns are added up.
`shapley_values` needs the `explain` extra (`pip install "ml4legos[explain]"`).

```python
from ml4legos import (list_importance_models, list_shap_models, model_train, shapley_values,
                      variable_importance)

model = model_train(X_tr, y_tr, "gbc", preprocessor=r.pipeline, seed=42)

list_importance_models("classification")   # models with their own importance
imp = variable_importance(model)            # table and bar chart, from highest to lowest
imp.table                                   # importance, % of the total and cumulative %
imp.detail                                  # importance of each model column (each dummy)

list_shap_models("classification")         # how the Shapley values are computed for each model
sh = shapley_values(model, X_te)            # 100 test observations, 50 as background
sh.importance                               # mean absolute Shapley value of each predictor
sh.plot_summary()                           # swarm: one point per observation and predictor
sh.plot_dependence("age")                   # Shapley value against the value of the predictor
sh.plot_observation(0)                      # contributions to the prediction of one observation
```

Both accept the result of `model_train`, `optimize_model` or `variable_selection`;
`shapley_values` also accepts the ensembles from `model_ensemble`.

## Permutation importance: `variable_permutation`

It works with **any** model, on the test sample: the values of a predictor are shuffled and the drop in
the metric is measured. If the metric gets much worse, the model needs that predictor; if it does not
change, the model does not use it. It is given as a star (green, the metric gets worse; red, it
improves, so the predictor only adds noise) and as a table.

```python
perm = variable_permutation(model, X_te, y_te, metric="Balanced Accuracy", repeats=20)
perm.table
```

With correlated predictors the importance is shared out: shuffling one of them does little harm,
because the model finds the same information in the others.

## Which models support each analysis

| Models | `variable_importance` | `shapley_values` |
|---|---|---|
| Linear: linear and logistic regression, LDA, linear SVM, RANSAC | absolute value of the coefficients | permutations |
| Trees, forests, Extra Trees, *gradient boosting*, XGBoost, LightGBM, CatBoost | feature importances | `TreeExplainer` (exact) |
| AdaBoost | feature importances | permutations |
| Histogram boosting (HGB) | no | `TreeExplainer` (exact) |
| QDA, Naive Bayes, K neighbours, SVM with radial kernel | no | permutations |
| Ensembles (voting, *stacking*) | no | permutations |

`TreeExplainer` takes less than a second; permutations, from one to about 60 seconds with the default
values (100 observations), depending on how long the model takes to predict (SVMs and K neighbours are
the slowest).

## Theoretical background

### The model's own importance

- **Linear models.** The importance of a column is $|\hat\beta_j|$. It measures how much the output
  (the *logit* in logistic regression) changes when the predictor increases by one unit; it is only comparable
  between predictors because the preprocessing standardizes the numeric ones (one unit = one standard
  deviation). `detail` also gives the coefficient with its sign: if positive, the predictor increases the
  probability of the positive class (or the prediction).
- **Trees.** The importance of a predictor is the total reduction of impurity (Gini or entropy
  in classification, squared error in regression) achieved by the splits that use it, weighted
  by the number of observations in the node, added over all the trees and normalized to add up to 1. In
  XGBoost and LightGBM it is the gain or the number of splits, depending on the library.

This importance is computed on the training sample and is **global**: it does not say in which direction
the predictor acts or whether its effect changes from one observation to another. In trees, moreover,
it favours predictors with many distinct values (more possible splits).

### Shapley values

Shapley values come from cooperative game theory (Shapley, 1953): they share out the payoff of
a game among the players according to what each one contributes. Lundberg and Lee (2017) applied them to
*machine learning* models: the "game" is the prediction for an observation $x$ and the "players",
its predictors.

Let $f$ be the model output (probability of a class or prediction) and $P$ the set of the $p$
predictors. For a subset $S \subseteq P$, $f_S(x)$ is the expected output when only the predictors in $S$
are known; the others are replaced by the values of some **background data**
(`background`). The Shapley value of predictor $j$ for observation $x$ is the mean of what it
contributes when added to every possible subset:

$$
\phi_j(x) = \sum_{S \subseteq P \setminus \{j\}} \frac{|S|!\,(p-|S|-1)!}{p!}
\left[ f_{S \cup \{j\}}(x) - f_S(x) \right].
$$

It is the only allocation that satisfies at the same time:

- **efficiency (additivity)**: $f(x) = \phi_0 + \sum_j \phi_j(x)$, where $\phi_0$ (`base_value`) is the
  mean output on the background data; the prediction is decomposed exactly into the contribution
  of each predictor;
- **symmetry**: two predictors that contribute the same receive the same value;
- **null predictor**: a predictor that does not change the output receives 0;
- **linearity**: for a combination of models, the values are the combination of those of each model.

**Computation.** The formula has $2^{p-1}$ terms.

- For tree models, `TreeExplainer` (Lundberg et al., 2020) computes them **exactly** in
  polynomial time by traversing the trees.
- For the rest the **permutation method** is used: the predictors are traversed in a random order
  and the change in the output as they are added is recorded; the mean over several permutations (here, 10,
  traversed in both directions) approximates $\phi_j$. It only needs the model predictions, so
  it works for any model, including ensembles.

**Reading the plots.**

- *Importance* (`plot_importance`): mean of $|\phi_j|$ over the observations; how much, on
  average, each predictor moves the model output, in the same units (probability points or
  units of the response).
- *Swarm* (`plot_summary`): each point is an observation; to the right of 0 the predictor raises the
  output and to the left it lowers it. The colour is the value of the predictor (light = low, dark = high):
  if the dark points are on the right, high values of the predictor increase the probability or the
  prediction.
- *Dependence* (`plot_dependence`): $\phi_j$ against the value of the predictor; it shows the shape of the
  effect (linear, threshold, saturation...). For factors, a box plot per level.
- *Observation* (`plot_observation`): breakdown of an individual prediction, from the base value
  to the prediction.

**Differences with the model's own importance.** Shapley values are **local** (one per observation),
have a **sign**, are in the units of the output and can be compared between different models.
They depend on the background data and, with highly correlated predictors, the method replaces values
of one predictor without changing those of the others, which can create unrealistic combinations. They explain
the **model**, not the causal relationship between predictors and response.

### References

- Shapley, L. S. (1953). A value for n-person games. In *Contributions to the Theory of Games II*,
  307-317. Princeton University Press.
- Lundberg, S. M. and Lee, S.-I. (2017). A unified approach to interpreting model predictions.
  *Advances in Neural Information Processing Systems*, 30.
- Lundberg, S. M. et al. (2020). From local explanations to global understanding with explainable AI
  for trees. *Nature Machine Intelligence*, 2, 56-67.
- Molnar, C. (2022). *Interpretable Machine Learning* (2nd ed.), chapters 8.5 and 9.6.
  https://christophm.github.io/interpretable-ml-book/
- Breiman, L. (2001). Random forests. *Machine Learning*, 45, 5-32.

## Reference

::: ml4legos.importance.variable_importance

::: ml4legos.importance.ImportanceResult

::: ml4legos.importance.list_importance_models

::: ml4legos.permutation.variable_permutation

::: ml4legos.permutation.PermutationResult

::: ml4legos.importance.shapley_values

::: ml4legos.importance.ShapResult

::: ml4legos.importance.list_shap_models
