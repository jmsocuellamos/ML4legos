"""Helpers to look inside the pipelines (nested pipelines and resampling steps)."""

from __future__ import annotations

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline


class NestedPipeline(TransformerMixin, BaseEstimator):
    """Pipeline of transformers used as a single step.

    The imbalanced-learn pipelines do not accept a pipeline as an intermediate
    step; wrapped in this class, they do.
    """

    def __init__(self, pipeline):
        self.pipeline = pipeline

    def fit(self, X, y=None):
        self.pipeline.fit(X, y)
        return self

    def transform(self, X):
        return self.pipeline.transform(X)

    def get_feature_names_out(self, input_features=None):
        return self.pipeline.get_feature_names_out(input_features)


def is_sampler(step) -> bool:
    """True if the step resamples the data (imbalanced-learn); it only acts while training."""
    return hasattr(step, "fit_resample")


def flat_steps(pipe) -> list:
    """Steps of a pipeline, opening the pipelines nested inside it."""
    out = []
    for name, step in pipe.steps:
        step = step.pipeline if isinstance(step, NestedPipeline) else step
        if hasattr(step, "steps"):
            out.extend((f"{name}__{n}", s) for n, s in flat_steps(step))
        else:
            out.append((name, step))
    return out


def transformers(pipe) -> Pipeline:
    """Trained transformers applied before the final estimator when predicting.

    The resampling steps are left out, because they do nothing when predicting.
    """
    steps = [(n, s) for n, s in flat_steps(pipe)[:-1]
             if not is_sampler(s) and s is not None and s != "passthrough"]
    return Pipeline(steps + [("model", None)])[:-1]


def final_estimator(pipe):
    """Last estimator of a pipeline, also when it is inside a nested pipeline."""
    while hasattr(pipe, "steps"):
        pipe = pipe.steps[-1][1]
    return pipe
