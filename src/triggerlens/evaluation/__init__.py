"""Phase 3.6 evaluation & quality framework for TriggerLens."""

from triggerlens.evaluation.runner import (
    DEFAULT_DATASET_PATH,
    evaluate_cases,
    evaluate_dataset,
    format_evaluation_report_json,
    load_evaluation_dataset,
)
from triggerlens.evaluation.schemas import (
    CaseCheckResult,
    CategoryScoreSummary,
    EvaluationCategory,
    EvaluationDataset,
    EvaluationExpectations,
    EvaluationReport,
    EvaluationScenario,
    SyntheticHistoryEntry,
)

__all__ = [
    "CaseCheckResult",
    "CategoryScoreSummary",
    "DEFAULT_DATASET_PATH",
    "EvaluationCategory",
    "EvaluationDataset",
    "EvaluationExpectations",
    "EvaluationReport",
    "EvaluationScenario",
    "SyntheticHistoryEntry",
    "evaluate_cases",
    "evaluate_dataset",
    "format_evaluation_report_json",
    "load_evaluation_dataset",
]
