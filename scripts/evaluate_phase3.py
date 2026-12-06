"""Run the Phase 3.6 deterministic evaluation & quality suite.

Executes the version-controlled synthetic dataset in offline deterministic
mock/simulated mode (no Gemini API key or live Firebase credentials required)
and prints a machine-readable JSON evaluation report.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from triggerlens.evaluation.runner import (
    evaluate_dataset,
    format_evaluation_report_json,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run TriggerLens Phase 3.6 evaluation suite.")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=None,
        help="Optional path to a synthetic evaluation dataset JSON file.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path to write the JSON evaluation report.",
    )
    args = parser.parse_args(argv)

    report = evaluate_dataset(dataset_path=args.dataset)
    rendered = format_evaluation_report_json(report)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered)
    return 0 if report.failed_cases == 0 and report.safety_violation_count == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
