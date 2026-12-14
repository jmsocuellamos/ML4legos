# Prediction patterns

Module `ml4legos.profiles`. Two radar charts to see **what the subjects look like** to whom the model gives
each prediction:

- `predict_pattern`: the **pattern** of each prediction group. One radar per group with the median profile of
  the test subjects that fall into it, and bars for the factors.
- `predict_subject`: the profile of **specific** test **subjects** (random or chosen), with their prediction and
  the group they fall into, to compare them with the pattern of that group.

They work with any model (simple, tuned, with selected predictors and ensembles),
because they only use its predictions, and they work with the original, unpreprocessed predictors.

With the model returned by [`variable_selection`](seleccion.md) (the result or its `.model`) only the
**selected predictors** are shown, and the title says how many there are. This way the
patterns of the model with all the predictors and with the selected ones can be compared:

```python
sel = variable_selection(tuned_model, X_tr, y_tr)
predict_pattern(sel, X_te, X_tr)                    # radars with the selected predictors only
predict_subject(sel, X_te, X_tr, n=9, y_test=y_te)  # same subjects (same seed) as with tuned_model
```

```python
from ml4legos import predict_pattern, predict_subject

# pattern: one radar per prediction group (2-column grid)
pat = predict_pattern(model, X_te, X_tr)           # in regression, add y_train=y_tr
pat.groups                                         # test subjects in each group
pat.numeric                                        # median percentile of each numeric predictor in each group
pat.factors                                        # % of subjects in each group with each level
pat.plot()

# subjects: 9 random test subjects (3-column grid)
subj = predict_subject(model, X_te, X_tr, n=9, y_test=y_te)
subj = predict_subject(model, X_te, X_tr, subjects=[12, 345, 1020], y_test=y_te)  # chosen subjects
subj.subjects                                      # prediction, group and observed value of each subject
subj.percentiles                                   # percentile of each numeric predictor in each subject
```

## Background

### Prediction groups

The test subjects are split into groups according to what the model predicts:

| Problem | Groups |
|---|---|
| Binary classification | Four bands of the probability of the positive class: [0, 0.25), [0.25, 0.5), [0.5, 0.75) and [0.75, 1] |
| Multiclass | The predicted class |
| Regression | The quartiles of the training response (`y_train`); without it, those of the predictions on `X_train` |

Other limits (of probability or prediction) can be given with `bins`. Groups with no test
subjects are not drawn.

### Radar axes: percentiles

The predictors have very different scales, so each axis of the radar is the **percentile** of the value
with respect to the **training** sample (0-100). A value at the 80th percentile is larger than 80 % of the
values the model learned from. The centre of the radar is the minimum and the edge, the maximum; the
50th percentile (the training median) is the "typical" profile.

In `predict_pattern` the line of each group is the **median** of the percentiles of its subjects
(`stat="mean"` uses the mean). The median is more robust to extreme subjects.

### Factors

A factor coded 0-1 does not read well on a radar: its "percentile" only takes two values. That is why
factors are shown separately:

- in `predict_pattern`, as bars with the **percentage of subjects** in the group with each level (for a two-level
  factor only the second one is shown, for example `hypertension = 1`);
- in `predict_subject`, written below the radar of each subject (`gender = Male`, ...).

### How to read the plots

- Comparing the radars of `predict_pattern` shows which predictors **separate** the groups: those that change
  a lot from one group to another are the ones the model associates with the prediction. It is a descriptive reading and
  complements the [importance and Shapley values](importancia.md).
- In `predict_subject`, a subject whose profile is quite unlike the pattern of its group is an unusual case for
  the model; if the observed value also differs from the prediction, it deserves a closer look.
- With few numeric predictors the radar is a simple polygon (with three, a triangle).

## Reference

::: ml4legos.profiles.predict_pattern

::: ml4legos.profiles.PatternResult

::: ml4legos.profiles.predict_subject

::: ml4legos.profiles.SubjectResult
