"""Evaluation module for ODA-GAIN."""
from src.evaluation.cross_scenario import evaluate_cross_scenario_matrix
from src.evaluation.evaluator import (
    evaluate_learned_baseline_on_test_windows,
    evaluate_model_on_test_windows,
)
from src.evaluation.loso import run_loso_fold
from src.evaluation.metrics import (
    compute_evaluation_metrics,
    compute_metrics_for_variable,
    stratify_metrics_by_duration_and_depth,
)

from src.evaluation.statistics import (
    compute_cohens_d,
    holm_bonferroni_correction,
    paired_bootstrap_test,
    run_statistical_comparison_panel,
)

__all__ = [
    "compute_metrics_for_variable",
    "compute_evaluation_metrics",
    "stratify_metrics_by_duration_and_depth",
    "evaluate_model_on_test_windows",
    "evaluate_learned_baseline_on_test_windows",
    "evaluate_cross_scenario_matrix",
    "run_loso_fold",
    "paired_bootstrap_test",
    "compute_cohens_d",
    "holm_bonferroni_correction",
    "run_statistical_comparison_panel",
]
