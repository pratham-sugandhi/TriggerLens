"""Run one sample check-in through the Phase 1 graph.

The analysis printed by this script comes from a deterministic mock, not from
a language model.
"""

import json
import logging

from dotenv import load_dotenv

from triggerlens.agents.orchestrator import TriggerLensOrchestrator
from triggerlens.config.settings import get_settings

SAMPLE_CHECKIN = {
    "reflection": ("I felt overwhelmed after a day of deadlines and only slept about five hours."),
    "lifestyle": {
        "sleep_hours": 5,
        "screen_time_hours": 8,
        "workload": "high",
    },
}


def main() -> None:
    load_dotenv()
    settings = get_settings()
    logging.basicConfig(level=settings.log_level)
    result = TriggerLensOrchestrator().run(SAMPLE_CHECKIN)
    print(json.dumps(result.model_dump(), indent=2))


if __name__ == "__main__":
    main()
