# Hyperparameter optimisation

Module `ml4legos.tuning`. `optimize_model` searches for the hyperparameters that improve the chosen
metric of a model trained with `model_train` (or `model_ensemble`), by cross-validation with the same
training sample, the same preprocessing and the same class weights. It works for binary
classification, multiclass classification and regression.

```python
from ml4legos import model_train, optimize_model, search_space

X, y = train.drop(columns="stroke"), train["stroke"]
model = model_train(X, y, "gbc", preprocessor=r.pipeline, seed=42)

search_space("gbc")                    # default search space
opt = optimize_model(model, X, y)      # random search, 50 combinations, 10 folds, Recall
opt.table                              # untuned vs. optimised model (mean, SD, CI)
opt.hyperparameters                    # value of each hyperparameter before and after
opt.params                             # optimal hyperparameters
opt.model                              # optimised model, trained on the whole sample
opt.search_table()                     # combinations from best to worst, with their hyperparameters

# the same optimised model, trained again
new = model_train(X, y, "gbc", preprocessor=r.pipeline, seed=42, params=opt.params)
```

The output shows three tables: the comparison of the starting model with the optimised one, the
hyperparameters before and after, and the best combinations of the search (`show_top=10`).
`search_table()` gives all of them: one row per combination (the model and its number), the mean and
SD of the metric and the hyperparameter values, from best to worst (largest to smallest for metrics
such as Recall and smallest to largest for errors such as SMAPE).

## Search methods

| `method=` | scikit-learn / library | Combinations |
|---|---|---|
| `"random"` (default) | `RandomizedSearchCV` | `n_iter` at random |
| `"grid"` | `GridSearchCV` | all the combinations of the lists of values |
| `"halving"` | `HalvingRandomSearchCV` | `n_iter` at the start, with growing subsamples |
| `"bayes"` | Optuna (TPE) | `n_iter`, each chosen from the previous ones (optional `timeout=`) |

## Search spaces

`search_space(id, task)` gives the default space for each catalogue model and `list_search_spaces(task)`
shows them all, with the interval (or list of values) the search explores. Each hyperparameter is given as:

- `(min, max)`: uniform interval (of integers if both ends are integers);
- `(min, max, "log")`: interval on a logarithmic scale;
- `[v1, v2, ...]`: specific values;
- with `method="random"`, also a `scipy.stats` distribution.

```python
space = search_space("rf")
space["n_estimators"] = (200, 1000)
opt = optimize_model(model, X, y, method="bayes", params=space, n_iter=40)
```

With `method="grid"` every value is given as a list. `params=` can also be a **list of spaces**, for
combinations that are only valid together, such as the solver and the shrinkage of LDA:

```python
opt = optimize_model(lda, X, y, method="grid",
                     params=[{"solver": ["svd"]}, {"solver": ["lsqr"], "shrinkage": [0.1, 0.5, "auto"]}])
opt = optimize_model(svm, X, y, method="grid", params={"C": [0.1, 1, 10], "gamma": [0.01, 0.1, 1]})
opt.plot("C", "gamma")                # heat map of the search
```

To see how a single hyperparameter acts, use [`hyperparameter_curve`](curvas.md).

Custom models (`model_train` with an estimator) and ensembles need `params=`. In ensembles the names
are prefixed with the model, for example `{"gbc__model__max_depth": (2, 6)}`.
Unpenalised regression (`lr`) has no hyperparameters to optimise.

## Reproducibility

All library functions use `seed=42` by default. In `optimize_model` the seed fixes the folds, the
sampling of combinations (`RandomizedSearchCV`, `HalvingRandomSearchCV` and Optuna's TPE sampler) and
the seed of the model itself if it had none, so two runs with the same data give exactly the same result.

## Theoretical background of hyperparameter optimisation

**Parameters and hyperparameters.** *Parameters* are estimated by the algorithm itself during training (the coefficients of a logistic regression, the splits of a tree). *Hyperparameters* are set before training and control the complexity of the model: the penalty $C$ or $\alpha$, the depth of the trees, the number of neighbours, the learning rate of boosting. scikit-learn's defaults are generally reasonable, but they are not tailored to each data set.

**The problem.** Given a search space $\Theta$ (the possible values of each hyperparameter), we seek

$$
\theta^{*} = \arg\max_{\theta \in \Theta} \; \widehat{M}_{CV}(\theta) = \arg\max_{\theta \in \Theta} \; \frac{1}{K}\sum_{k=1}^{K} M\big(y_{(k)}, \hat f_{\theta}^{(-k)}(X_{(k)})\big),
$$

where $\hat f_{\theta}^{(-k)}$ is the model with hyperparameters $\theta$ trained without fold $k$ and $M$ is the metric (minimised if it is an error, such as SMAPE or RMSE). Cross-validation is used because the metric on the training sample itself always rewards the most complex model. `optimize_model` uses **the same $K$ folds for all combinations**, so the differences between them are not due to the partition. The preprocessing and class weights are fitted within each fold, as in `cv_models`.

**Logarithmic scale.** Hyperparameters such as $C$, $\alpha$, `gamma` or `learning_rate` act in orders of magnitude: going from 0.001 to 0.01 matters as much as going from 10 to 100. That is why they are sampled on a logarithmic scale (in the search spaces, `(min, max, "log")`).

### Search methods (`method=`)

- **Random** (`"random"`, `RandomizedSearchCV`, default method). `n_iter` combinations drawn at random from the space are tried, at a cost of $K \cdot n_{iter}$ fits that does not depend on the number of hyperparameters. The classical alternative, grid search, tries every combination of a few fixed values of each hyperparameter: with $m$ values of $p$ hyperparameters there are $m^{p}$ combinations, a number that grows exponentially. Bergstra and Bengio (2012) showed that random search is more efficient: almost always only a few hyperparameters really matter, and with $n$ random combinations $n$ different values of each are tried (only $m$ in the grid). Moreover, the probability that at least one of $n$ combinations falls in the best 5 % of the space is $1 - 0.95^{n}$: with $n = 60$ it is already 95 %. That is why it is the default method; the grid (`method="grid"`) is useful with one or two hyperparameters, to see the whole picture.
- **Successive halving** (`"halving"`, `HalvingRandomSearchCV`; Jamieson and Talwalkar, 2016). It starts with many combinations evaluated on a small subsample. In each round it keeps the best third and triples the sample size, until the last ones are evaluated with all the data. It spends little on bad combinations, so it is the fastest with large samples. Its risk is that the first rounds, with little data, are noisy: with highly imbalanced classes and metrics such as Recall it may discard good combinations.
- **Bayesian** (`"bayes"`, Optuna with the TPE sampler; Bergstra et al., 2011; Akiba et al., 2019). Each new combination is chosen **from the results of the previous ones**. TPE splits the combinations tried into good and bad, estimates the density of each group, $\ell(\theta)$ and $g(\theta)$, and proposes the combination that maximises $\ell(\theta)/g(\theta)$, that is, the one that resembles the good ones and not the bad ones. It concentrates evaluations in promising regions and usually reaches a good result with fewer combinations than random search. Combinations are tried one after another (the folds do run in parallel). It requires `pip install ml4legos[tuning]`.

| Method | Cost (fits) | When to use it |
|---|---|---|
| `"random"` | $K \cdot n_{iter}$ | General option, no extra dependencies and parallel |
| `"halving"` | much lower than `"random"` with the same `n_iter` | Large samples and slow models |
| `"bayes"` | $K \cdot n_{iter}$, with fewer `n_iter` for the same result | Expensive models with 3 or more hyperparameters |

**Optimism of the best result.** When the best of many combinations is chosen by its cross-validation mean, part of its advantage may be due to the randomness of the folds: its mean is an **optimistic** estimate, and more so the more combinations are tried (Cawley and Talbot, 2010). The `optimize_model` table compares the starting and the optimised model on the same folds. For an honest estimate of the final model use the test sample, which has played no part in the search.

*References*: Bergstra, J. and Bengio, Y. (2012). Random search for hyper-parameter optimization. *Journal of Machine Learning Research*, 13, 281-305. Bergstra, J., Bardenet, R., Bengio, Y. and Kégl, B. (2011). Algorithms for hyper-parameter optimization. *NeurIPS 24*. Jamieson, K. and Talwalkar, A. (2016). Non-stochastic best arm identification and hyperparameter optimization. *AISTATS*. Akiba, T. et al. (2019). Optuna: A next-generation hyperparameter optimization framework. *KDD*. Cawley, G. C. and Talbot, N. L. C. (2010). On over-fitting in model selection and subsequent selection bias in performance evaluation. *Journal of Machine Learning Research*, 11, 2079-2107.

## Cost-complexity pruning of trees: `prune_tree`

Module `ml4legos.pruning`. It completes the optimisation of **decision trees** (`"dt"`, in binary
classification, multiclass classification and regression) with cost-complexity **post-pruning**: it
estimates the sequence of subtrees, scores them by cross-validation and plots the curve with the two
selection criteria (optimum and 1-SE rule).

```python
from ml4legos import model_train, prune_tree

tree = model_train(X_tr, y_tr, "dt", preprocessor=r.pipeline, seed=42)
pr = prune_tree(tree, X_tr, y_tr)                  # default metric of the task, 10 folds
pr = prune_tree(tree, X_tr, y_tr, metric="AUC", rule="one_se")
pr.table                                           # alpha, leaves, depth and CV (mean, SD, SE) of each subtree
pr.alpha_best, pr.alpha_1se                        # alpha of each criterion
pr.comparison                                      # full and pruned trees on the same folds
pr.model                                           # pruned tree (according to rule), ready for predict_model
pr.plot()                                          # CV curve (mean ± SE) with both criteria
pr.plot_path()                                     # leaf impurity vs. effective alpha
pr.plot_tree("one_se")                             # the pruned tree (first levels)
```

It also accepts the tree optimised with `optimize_model` (`prune_tree(opt, X_tr, y_tr)`): with
`full_tree=True` (default) the full tree is grown by cancelling the pre-pruning (`max_depth`,
`min_samples_leaf`...) and the other hyperparameters (criterion, class weights) are kept; with
`full_tree=False` the tree is pruned as configured.

### Theoretical background of cost-complexity pruning

**Pre-pruning** (limiting the depth, the minimum leaf size...) stops the tree *during* growth, with
the risk of stopping too early. **Post-pruning** reverses the order: it first grows the **full tree**
$T_0$ (which overfits on purpose) and **then cuts it back** from the leaves towards the root, keeping
the part that really generalises. The question is **how much** to cut.

**Penalising size.** For a value $\alpha \ge 0$ the **cost-complexity** of a subtree $T$ is defined as

$$R_\alpha(T) = R(T) + \alpha\,|T|,$$

where $R(T)$ is the total error (impurity) of the leaves and $|T|$ their number. The two terms pull in
opposite directions: $R(T)$ falls when leaves are added, but $\alpha\,|T|$ rises (each leaf pays a
"toll" $\alpha$). With $\alpha = 0$ the full tree $T_0$ wins; as $\alpha$ increases, each leaf must
reduce the error considerably to stay and the trees become smaller and smaller; with a very large
$\alpha$ only the **root** remains. $\alpha$ is a **simplicity knob**.

**Weakest-link pruning.** There is no need to try every subtree. For each internal node $t$ we measure

$$g(t) = \frac{R(t) - R(T_t)}{|T_t| - 1},$$

how much the error increases per leaf removed if the branch $T_t$ hanging from $t$ is collapsed. The
branch with the smallest $g(t)$ is the **weakest link** and is collapsed first ($g(t)$ is the value of
$\alpha$ beyond which keeping it no longer pays off). Repeating the process gives a sequence of
**nested** subtrees

$$T_0 \supset T_1 \supset \dots \supset \{\text{root}\},$$

each optimal on an interval of $\alpha$. The values where the optimal subtree changes form a finite
list, the **effective alphas** (`ccp_alphas` from `cost_complexity_pruning_path`, with the impurity of
each subtree in `impurities`): only those candidates need to be evaluated.

**Choosing $\alpha$.** Each subtree in the sequence is scored by **cross-validation** (the
preprocessing is fitted within each fold) and the final tree is trained on the whole training sample
with the chosen $\alpha$ (`ccp_alpha`). There are two criteria:

* **Optimum** (`rule="best"`): the $\alpha$ with the best CV mean. It may give an unnecessarily large
  tree, because the CV curve usually has a **plateau** at its top.
* **Parsimonious, 1-SE rule** (`rule="one_se"`): the CV mean is uncertain; its **standard error** is
  $\text{SE} = \text{SD}/\sqrt{K}$ with $K$ folds. The **smallest** tree (largest $\alpha$) whose mean
  is still within one standard error of the best is chosen:
  $$\alpha_{\text{1-SE}} = \max\{\alpha : \text{CV}(\alpha) \ge \text{CV}_{\max} - \text{SE}\}$$
  (with $\le \text{CV}_{\min} + \text{SE}$ for metrics where lower is better, such as SMAPE or Brier).
  If two trees are statistically indistinguishable, the simpler one is preferred: more interpretable,
  more robust and less prone to overfitting.

**Implementation details.**

* If the sequence has more than `max_alphas` (60) effective alphas, a subset that is denser near the
  small trees is evaluated (always including the full tree and the root).
* In each fold **a single** full tree is trained and the predictions of each subtree are obtained from
  it: for each node the $\alpha$ beyond which it collapses is computed and each observation goes down
  the tree to the first collapsed node. This gives the same subtrees as training with `ccp_alpha`,
  without retraining for each $\alpha$ (with 16,000 observations, a few seconds instead of several
  minutes).
* Subtree $T_k$ is optimal on $[\alpha_k, \alpha_{k+1})$; it is trained with an $\alpha$ one millionth
  larger than $\alpha_k$ so that rounding ties do not change the subtree.
* In the tree plot (`plot_tree`) the thresholds of numeric variables are on the preprocessing scale
  (for example, standardised).

::: ml4legos.tuning.optimize_model

::: ml4legos.tuning.OptimizationResult

::: ml4legos.tuning.search_space

::: ml4legos.tuning.list_search_spaces

::: ml4legos.pruning.prune_tree

::: ml4legos.pruning.PruningResult
