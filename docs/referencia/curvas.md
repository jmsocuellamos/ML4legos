# Curves and decision regions

| Function | Question it answers |
|---|---|
| `hyperparameter_curve` | Which value of a hyperparameter is best? When does the model overfit? |
| `decision_regions` | How does the model split the plane of two predictors? |
| `calibration_curves` | Can the predicted probabilities be trusted? |
| `staged_curves` | How many trees does a boosting model need? |
| `oob_curve` | How many trees does a forest or a bagging need? |

```python
from ml4legos import (calibration_curves, decision_regions, hyperparameter_curve, oob_curve,
                      staged_curves)

c = hyperparameter_curve(knn, X, y, "n_neighbors", [1, 3, 5, 11, 21, 51])
c.best, c.one_se                     # best value, and simplest one within one standard error

two = X[["age", "bmi"]]
decision_regions({"LDA": lda2, "k-NN": knn2}, two, y, points={"age": 60, "bmi": 31})

calibration_curves({"Ridge": ridge, "Naive Bayes": nb}, X_te, y_te)
staged_curves({"GBC": gbc, "XGBoost": xgb}, X_tr, y_tr, X_te, y_te)
oob_curve(forest, X, y)
```

**One standard error rule.** The means of the cross-validation are estimates with their own error. Among
the values whose mean is within one standard error of the best, the rule chooses the one that gives the simplest
model. The function knows which end is the simplest for the usual hyperparameters; for the others,
give `simpler="low"` or `simpler="high"`.

**Calibration.** The cases are put in groups by their predicted probability $\hat p$. In a calibrated
model, the share of cases of the class in each group coincides with the mean of $\hat p$. The Brier score,
$\frac{1}{n}\sum_i (\hat p_i - y_i)^2$, and the log-loss summarise the quality of the probabilities.

**Out-of-bag estimate.** A bootstrap sample leaves out each case with probability $(1-1/n)^n \approx 0.37$.
Predicting each case only with the models that have not seen it gives an honest estimate without
cross-validation.

## Reference

::: ml4legos.curves.hyperparameter_curve

::: ml4legos.curves.CurveResult

::: ml4legos.regions.decision_regions

::: ml4legos.curves.calibration_curves

::: ml4legos.curves.staged_curves

::: ml4legos.curves.oob_curve
