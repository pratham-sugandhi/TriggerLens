"""Pre-flight environment validation CLI (never prints API keys or credentials)."""

from __future__ import annotations

import argparse
import json

from dotenv import load_dotenv

from triggerlens.config.preflight import validate_preflight
from triggerlens.config.settings import Settings


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate TriggerLens environment configuration safely."
    )
    parser.add_argument(
        "--require-gemini",
        action="store_true",
        help="Require valid Gemini API configuration for live Gemini execution.",
    )
    parser.add_argument(
        "--require-firebase",
        action="store_true",
        help="Require valid Firebase RTDB URL and credentials path (or emulator host).",
    )
    args = parser.parse_args(argv)

    load_dotenv()
    settings = Settings()
    report = validate_preflight(
        settings,
        require_gemini=args.require_gemini,
        require_firebase=args.require_firebase,
    )
    print(json.dumps(report.model_dump(mode="json"), indent=2))
    return 0 if report.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
