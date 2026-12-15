"""Camada `controllers/`: Orquestração do protocolo LOSO, barreiras contra Data Leakage e métricas."""

from emg_loso.controllers.hls_export_controller import (
    find_clean_test_segment,
    standardize_like_hls,
    step_by_step_golden,
)
from emg_loso.controllers.loso_controller import (
    FeatureStandardizer,
    FoldEvaluationResult,
    LosoController,
    LosoSummaryResult,
)
from emg_loso.controllers.metrics import (
    FingerMetrics,
    RegressionMetrics,
    compute_regression_metrics,
)
from emg_loso.controllers.temporal_loso_controller import (
    eval_uda_fold_both_models,
    fit_ridge_temporal_chunked,
    load_split_subjects,
    run_temporal_fold,
    select_calibration_mask,
    summarize_study_rows,
)

__all__ = [
    "FeatureStandardizer",
    "FingerMetrics",
    "FoldEvaluationResult",
    "LosoController",
    "LosoSummaryResult",
    "RegressionMetrics",
    "compute_regression_metrics",
    "eval_uda_fold_both_models",
    "find_clean_test_segment",
    "fit_ridge_temporal_chunked",
    "load_split_subjects",
    "run_temporal_fold",
    "select_calibration_mask",
    "standardize_like_hls",
    "step_by_step_golden",
    "summarize_study_rows",
]
