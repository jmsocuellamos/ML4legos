# Anomaly detection

`detect_anomalies` gives each case an anomaly score, without labels: the higher, the more unusual.

```python
from ml4legos import AnomalyDetector, detect_anomalies, gain_curve

an = detect_anomalies(X, "iforest", contamination=0.02)
an.table                       # most anomalous cases
an.scores; an.anomalies        # score of each case, and whether it exceeds the threshold
an.plot_case()                 # profile of the most anomalous case
an.score(X_new)                # new cases
```

| `method=` | Detector | A case is anomalous if... |
|---|---|---|
| `"iforest"` | Isolation Forest | a few random cuts are enough to isolate it |
| `"lof"` | Local Outlier Factor | its surroundings are less dense than those of its neighbours |
| `"ocsvm"` | One-Class SVM | it is outside the border that surrounds most of the cases |
| `"elliptic"` | Robust covariance | its robust Mahalanobis distance to the centre is large |

The score ranks the cases; `contamination` only sets the threshold, the share of cases marked. In the
One-Class SVM, `params={"nu": ...}` should exceed the share of anomalies expected: with a small `nu` the border also surrounds them.

## When the actual anomalies are known

`AnomalyDetector` has the form of a classifier (1 = anomaly) and is trained without looking at the
response, so it can be evaluated and compared like any other model:

```python
det = model_train(X_tr, y_tr, AnomalyDetector("iforest"), preprocessor=prep, class_weight=False)
evaluate_predict(det, X_tr, y_tr, X_te, y_te)
gain_curve(y_te, {"Isolation Forest": det.predict_proba(X_te).iloc[:, 1]}, top=[50, 100])
```

`gain_curve` answers the practical question: if only $K$ cases can be reviewed, how many of the anomalies
are among those with the highest scores?

## Reference

::: ml4legos.anomaly.detect_anomalies

::: ml4legos.anomaly.AnomalyResult

::: ml4legos.anomaly.AnomalyDetector

::: ml4legos.anomaly.gain_curve
