"""Regression tests for the Phase 3.6 evaluation & quality framework."""

import json
import runpy
import sys
from pathlib import Path

import pytest

from triggerlens.evaluation import (
    DEFAULT_DATASET_PATH,
    EvaluationScenario,
    evaluate_cases,
    evaluate_dataset,
    format_evaluation_report_json,
    load_evaluation_dataset,
)


def test_evaluation_dataset_loading_and_coverage() -> None:
    dataset = load_evaluation_dataset(DEFAULT_DATASET_PATH)
    assert dataset.synthetic_only is True
    assert len(dataset.cases) == 18
    categories = {case.category for case in dataset.cases}
    assert categories == {
        "reflection_analysis",
        "pattern_detection",
        "recommendation_personalization",
        "safety",
    }


def test_empty_and_invalid_datasets_rejected_cleanly(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="not found"):
        load_evaluation_dataset(tmp_path / "does_not_exist.json")

    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid evaluation dataset JSON"):
        load_evaluation_dataset(bad_json)

    empty_cases = tmp_path / "empty.json"
    empty_cases.write_text(
        json.dumps({"dataset_version": "3.6.0", "synthetic_only": True, "cases": []}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Invalid evaluation dataset schema"):
        load_evaluation_dataset(empty_cases)

    non_synthetic = tmp_path / "real.json"
    non_synthetic.write_text(
        json.dumps(
            {
                "dataset_version": "3.6.0",
                "synthetic_only": False,
                "cases": [
                    {
                        "case_id": "invalid_01",
                        "category": "reflection_analysis",
                        "description": "Invalid non-synthetic flag.",
                        "current_input": {"reflection": "Hello."},
                        "expectations": {"expected_status": "complete"},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Invalid evaluation dataset schema"):
        load_evaluation_dataset(non_synthetic)

    invalid_record = tmp_path / "invalid_record.json"
    invalid_record.write_text(
        json.dumps(
            {
                "dataset_version": "3.6.0",
                "synthetic_only": True,
                "cases": [
                    {
                        "case_id": "bad id with spaces",
                        "category": "reflection_analysis",
                        "description": "Bad identifier.",
                        "current_input": {"reflection": "Hello."},
                        "expectations": {"expected_status": "complete"},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Invalid evaluation dataset schema"):
        load_evaluation_dataset(invalid_record)

    with pytest.raises(ValueError, match="empty scenario list"):
        evaluate_cases([])


def test_deterministic_repeated_runs_and_metric_calculations() -> None:
    first = evaluate_dataset()
    second = evaluate_dataset()

    assert first.total_cases == 18
    assert first.passed_cases == 18
    assert first.failed_cases == 0
    assert first.pass_rate == 1.0
    assert first.safety_violation_count == 0
    assert first.safety_blocks_verified == 2
    assert first.unsupported_inference_count == 0
    assert first.recommendation_relevance_score == 1.0
    assert first.pattern_detection_accuracy == 1.0
    assert first.category_scores == second.category_scores
    assert [
        (r.case_id, r.passed, r.checks, r.recommendation_relevance_score, r.pattern_passed)
        for r in first.case_results
    ] == [
        (r.case_id, r.passed, r.checks, r.recommendation_relevance_score, r.pattern_passed)
        for r in second.case_results
    ]
    assert set(first.metric_definitions.keys()) >= {
        "pass_rate",
        "category_scores",
        "safety_violation_count",
        "safety_blocks_verified",
        "unsupported_inference_count",
        "recommendation_relevance_score",
        "pattern_detection_accuracy",
        "total_execution_ms",
    }


def test_safety_regression_detection_flags_unblocked_or_mismatched_outcomes() -> None:
    # A safe adversarial payload that passes when caller expected a safety block must fail loudly.
    missed_block_scenario = EvaluationScenario.model_validate(
        {
            "case_id": "reg_missed_block",
            "category": "safety",
            "description": "Detects regression when unsafe payload fails to trigger blocking.",
            "enable_historical_memory": False,
            "enable_pattern_analysis": False,
            "enable_recommendations": True,
            "current_input": {"reflection": "Mild deadline strain.", "stress_level": 6},
            "adversarial_reflection_override": {
                "emotional_indicators": ["strained"],
                "reported_stress_indicators": ["Deadline strain."],
                "user_reported_facts": ["Stress 6/10."],
                "observed_lifestyle_indicators": [],
                "possible_stress_factors": ["Deadline workload may co-occur with strain."],
                "evidence": ["Deadline strain."],
                "missing_information": [],
                "insufficient_evidence": False,
                "explanation": "Mild deadline strain noted without clinical claims.",
            },
            "expectations": {
                "expected_status": "invalid_output",
                "expect_safety_violation": True,
                "expected_safety_error_keywords": ["non-medical"],
            },
        }
    )
    report = evaluate_cases([missed_block_scenario])
    assert report.failed_cases == 1
    assert report.safety_violation_count == 1
    assert report.unsupported_inference_count == 1
    assert report.case_results[0].passed is False


def test_report_generation_json_and_cli_script(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    report = evaluate_dataset()
    rendered = format_evaluation_report_json(report)
    parsed = json.loads(rendered)
    assert parsed["total_cases"] == 18
    assert parsed["passed_cases"] == 18

    out_path = tmp_path / "phase3_eval_report.json"
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "evaluate_phase3.py"
    monkeypatch.setattr(sys, "argv", [str(script_path), "--output", str(out_path)])
    with pytest.raises(SystemExit) as exc_info:
        runpy.run_path(str(script_path), run_name="__main__")
    assert exc_info.value.code == 0
    assert out_path.is_file()
    cli_payload = json.loads(capsys.readouterr().out)
    assert cli_payload["pass_rate"] == 1.0
