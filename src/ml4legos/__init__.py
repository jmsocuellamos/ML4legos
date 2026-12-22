"""ML4legos: machine learning models built piece by piece on top of scikit-learn.

Usage with the task workflow::

    from ml4legos import Classification

    clf = Classification(target="y", folds=5, seed=42).setup(df)
    board = clf.compare_models(n_select=3)
    board.table()   # metrics
    board.best      # best Pipeline, already trained

Or with the standalone functions::

    from ml4legos import compare_task_models, make_preprocessor, split_sample

    X_train, X_test, y_train, y_test = split_sample(df, "y", train_size=0.8, seed=42, return_xy=True)
    prep = make_preprocessor(X_train)
    board = compare_task_models(X_train, y_train, "classification", preprocessor=prep, folds=5)
    board.table()   # metrics
    board.best      # best Pipeline, already trained
"""

from . import clustering, decomposition, timeseries  # register their model catalogues
from .compare import Leaderboard, compare_task_models
from .data import split_sample
from .eda import dea_df
from .evaluation import register_metric
from .models import list_models, register_model
from .mds import plot_point_stress, plot_shepard, plot_stress, stress_table
from .balancing import BALANCE_METHODS, EqualPriorClassifier, list_balance_methods
from .binary import (
    CVResult,
    ModelComparison,
    binary_class_weights,
    class_weights,
    list_multiclass_metrics,
    register_multiclass_metric,
    compare_models,
    cv_models,
    list_binary_metrics,
    list_binary_models,
    register_binary_metric,
    register_binary_model,
)
from .regression import (
    list_regression_metrics,
    list_regression_models,
    register_regression_metric,
    register_regression_model,
)
from .training import ENSEMBLE_METHODS, TrainedModel, model_ensemble, model_train
from .prediction import EvaluationReport, PredictionResult, evaluate_predict, predict_model
from .importance import (
    ImportanceResult,
    ShapResult,
    list_importance_models,
    list_shap_models,
    shapley_values,
    variable_importance,
)
from .hierarchical import DendrogramResult, Hclust_selected_k, hclust_selected_k, linkage_matrix, plot_dendrogram
from .kmeans import (ClusterValidation, KSelectionResult, Kmeans_selected_k, SilhouetteResult,
                     kmeans_selected_k, silhouette_plot, validate_clusters)
from .pruning import PRUNING_RULES, PruningResult, prune_tree
from .profiles import PatternResult, SubjectResult, predict_pattern, predict_subject
from .selection import SELECTION_METHODS, SELECTION_RULES, SelectionResult, list_selection_models, variable_selection
from .tuning import (
    SEARCH_METHODS,
    OptimizationResult,
    list_search_spaces,
    optimize_model,
    search_space,
)
from .projection import (
    Projection,
    biplot,
    choose_n_components,
    plot_loadings,
    plot_projections,
    plot_variable_map,
    plot_scores,
    plot_variables,
    plot_variance,
    dimred,
    variance_table,
)
from .preprocessing import build_preprocessor, infer_column_types, make_preprocessor, preproces_df
from ._result import PlotResult
from .anomaly import ANOMALY_METHODS, AnomalyDetector, AnomalyResult, detect_anomalies, gain_curve
from .committees import CommitteeResult, model_diversity, select_ensemble
from .curves import CurveResult, calibration_curves, hyperparameter_curve, oob_curve, staged_curves
from .discriminant import (
    CanonicalResult,
    RegularizedDiscriminantAnalysis,
    canonical_plot,
    check_discriminant,
    discriminant_contributions,
)
from .permutation import PermutationResult, variable_permutation
from .regions import decision_regions, svm_margin
from .stars import actual_vs_predicted, class_profiles, coefficient_star
from .summary import ModelReview, review_model, summarize_models
from .svm import SVMClassifier
from .thresholds import ThresholdResult, cv_threshold
from .trees import draw_tree, tree_path, tree_rules
from .workflow import Classification, Clustering, DimensionalityReduction, Regression, TimeSeries

__version__ = "0.1.6"

__all__ = [
    "PlotResult",
    "ANOMALY_METHODS",
    "AnomalyDetector",
    "AnomalyResult",
    "detect_anomalies",
    "gain_curve",
    "CommitteeResult",
    "model_diversity",
    "select_ensemble",
    "CurveResult",
    "calibration_curves",
    "hyperparameter_curve",
    "oob_curve",
    "staged_curves",
    "CanonicalResult",
    "RegularizedDiscriminantAnalysis",
    "canonical_plot",
    "check_discriminant",
    "discriminant_contributions",
    "PermutationResult",
    "variable_permutation",
    "decision_regions",
    "svm_margin",
    "actual_vs_predicted",
    "class_profiles",
    "coefficient_star",
    "ModelReview",
    "review_model",
    "summarize_models",
    "SVMClassifier",
    "ThresholdResult",
    "cv_threshold",
    "draw_tree",
    "tree_path",
    "tree_rules",
    "SELECTION_METHODS",
    "BALANCE_METHODS",
    "EqualPriorClassifier",
    "list_balance_methods",
    "PatternResult",
    "ClusterValidation",
    "KSelectionResult",
    "Kmeans_selected_k",
    "plot_dendrogram",
    "Hclust_selected_k",
    "hclust_selected_k",
    "linkage_matrix",
    "DendrogramResult",
    "kmeans_selected_k",
    "SilhouetteResult",
    "silhouette_plot",
    "validate_clusters",
    "PRUNING_RULES",
    "PruningResult",
    "prune_tree",
    "SubjectResult",
    "predict_pattern",
    "predict_subject",
    "ImportanceResult",
    "ShapResult",
    "list_importance_models",
    "list_shap_models",
    "shapley_values",
    "variable_importance",
    "SELECTION_RULES",
    "SelectionResult",
    "list_selection_models",
    "variable_selection",
    "EvaluationReport",
    "PredictionResult",
    "evaluate_predict",
    "predict_model",
    "SEARCH_METHODS",
    "OptimizationResult",
    "list_search_spaces",
    "optimize_model",
    "search_space",
    "ENSEMBLE_METHODS",
    "TrainedModel",
    "model_ensemble",
    "model_train",
    "list_regression_metrics",
    "list_regression_models",
    "register_regression_metric",
    "register_regression_model",
    "CVResult",
    "ModelComparison",
    "binary_class_weights",
    "class_weights",
    "list_multiclass_metrics",
    "register_multiclass_metric",
    "cv_models",
    "compare_task_models",
    "list_binary_metrics",
    "list_binary_models",
    "register_binary_metric",
    "register_binary_model",
    "Classification",
    "Regression",
    "Clustering",
    "DimensionalityReduction",
    "TimeSeries",
    "Leaderboard",
    "split_sample",
    "dea_df",
    "compare_models",
    "dimred",
    "Projection",
    "variance_table",
    "choose_n_components",
    "plot_variance",
    "plot_loadings",
    "plot_variables",
    "plot_scores",
    "biplot",
    "plot_projections",
    "plot_variable_map",
    "stress_table",
    "plot_stress",
    "plot_shepard",
    "plot_point_stress",
    "preproces_df",
    "make_preprocessor",
    "build_preprocessor",
    "infer_column_types",
    "register_model",
    "register_metric",
    "list_models",
]
