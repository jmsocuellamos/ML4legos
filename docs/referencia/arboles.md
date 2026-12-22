# Trees and support vector machines

## Decision trees

```python
from ml4legos import draw_tree, model_train, tree_path, tree_rules

tree = model_train(X, y, "dt", preprocessor=prep, params={"max_depth": 4})
draw_tree(tree, X)                   # drawing, with the thresholds in the original units
tree_rules(tree, X)                  # one rule per leaf
tree_path(tree, X_te.iloc[[0]], X)   # path of a case, question by question
```

The preprocessing usually standardises the predictors, so the thresholds of the tree are in
standard deviations. If the training predictors (`X`) are given, the thresholds are written in the original units.
To prune a tree, see [`prune_tree`](optimizacion.md#cost-complexity-pruning-of-trees-prune_tree).

## Support vector machines with probabilities

The catalogue models `"svm_linear"` and `"svm_rbf"` do not give probabilities. `SVMClassifier` adds them with
Platt's method: a logistic regression fitted on the decision function obtained by cross-validation. With
them the threshold, the log-loss, soft voting or the calibration can be used.

```python
from ml4legos import SVMClassifier, svm_margin

svm = model_train(X, y, SVMClassifier(kernel="rbf", C=10, class_weight="balanced"), preprocessor=prep)
svm.predict_proba(X_te)

svm2 = model_train(X[["age", "bmi"]], y, SVMClassifier(kernel="linear"), preprocessor=prep2)
svm_margin(svm2, X[["age", "bmi"]], y)       # border, margin and support vectors
```

Reference: Platt, J. (1999). Probabilistic outputs for support vector machines and comparisons to
regularized likelihood methods. *Advances in Large Margin Classifiers*, 61-74.

## Reference

::: ml4legos.trees.draw_tree

::: ml4legos.trees.tree_rules

::: ml4legos.trees.tree_path

::: ml4legos.svm.SVMClassifier

::: ml4legos.regions.svm_margin
