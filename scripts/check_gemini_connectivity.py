"""Standalone Gemini API connectivity check for Phase 2.1.

Reads GEMINI_API_KEY and GEMINI_MODEL from the environment or `.env` file via
TriggerLens settings and performs one lightweight text request.
"""

import json
import logging
import sys

from dotenv import load_dotenv

from triggerlens.config.settings import get_settings
from triggerlens.services.gemini_client import GeminiClient, GeminiClientError


def main() -> int:
    """Verify Gemini configuration and run a single connectivity prompt."""
    load_dotenv()
    settings = get_settings()
    logging.basicConfig(level=settings.log_level)

    try:
        client = GeminiClient(settings=settings)
        reply = client.check_connectivity()
    except GeminiClientError as exc:
        print(
            json.dumps(
                {
                    "ok": False,
                    "model": settings.gemini_model,
                    "error": str(exc),
                },
                indent=2,
            ),
            file=sys.stderr,
        )
        return 1

    print(
        json.dumps(
            {
                "ok": True,
                "model": client.model,
                "response": reply,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
