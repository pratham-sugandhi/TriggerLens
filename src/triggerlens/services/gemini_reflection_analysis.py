"""Gemini-powered structured reflection analysis service for Phase 2.2."""

from triggerlens.config.settings import Settings, get_settings
from triggerlens.schemas.analysis import (
    DISCLAIMER,
    GeminiReflectionOutput,
    ReflectionAnalysis,
)
from triggerlens.schemas.checkin import CheckInInput
from triggerlens.services.gemini_client import GeminiClient

DEFAULT_SAFETY_NOTE = "TriggerLens does not diagnose conditions or recommend treatment."

GEMINI_REFLECTION_SYSTEM_INSTRUCTION = (
    "You are TriggerLens, a non-medical stress-awareness reflection analyzer.\n"
    "Analyze a single user check-in and return structured JSON matching the requested schema.\n\n"
    "Strict rules:\n"
    "1. Do NOT diagnose mental health or medical conditions.\n"
    "2. Do NOT give treatment, clinical, therapy, or medication advice.\n"
    "3. Do NOT claim a lifestyle factor caused stress based on one observation; "
    "describe possible factors tentatively as potential associations only.\n"
    "4. Clearly distinguish user-reported facts from AI interpretations:\n"
    "   - Put direct quotes or exact user-reported details in `evidence`.\n"
    "   - In `explanation`, explicitly separate what the user reported from "
    "tentative interpretation.\n"
    "5. Never invent historical data, past check-ins, or longitudinal trends.\n"
    "6. If the input lacks enough detail to support conclusions, set "
    "`insufficient_evidence` to true, explicitly state in `explanation` that evidence is "
    "insufficient, and list helpful gaps in `missing_information`.\n"
    "7. Do NOT include recommendations or action plans; focus strictly on extracting "
    "indicators, tentative factors, evidence, and missing information.\n"
)


def build_reflection_prompt(checkin: CheckInInput) -> str:
    """Build a structured single-check-in prompt from validated input."""
    lifestyle = checkin.lifestyle
    stress_level = (
        f"{checkin.stress_level}/10" if checkin.stress_level is not None else "not provided"
    )
    sleep_hours = (
        f"{lifestyle.sleep_hours} hours"
        if lifestyle.sleep_hours is not None
        else "not provided"
    )
    screen_time = (
        f"{lifestyle.screen_time_hours} hours"
        if lifestyle.screen_time_hours is not None
        else "not provided"
    )
    workload = lifestyle.workload if lifestyle.workload is not None else "not provided"

    return (
        "Analyze this single daily stress-awareness check-in.\n\n"
        f"User reflection:\n{checkin.reflection}\n\n"
        "Reported lifestyle and context fields:\n"
        f"- Stress level: {stress_level}\n"
        f"- Sleep duration: {sleep_hours}\n"
        f"- Screen time: {screen_time}\n"
        f"- Workload: {workload}\n\n"
        "Extract:\n"
        "1. emotional_indicators: main emotional indicators stated or implied in the reflection.\n"
        "2. reported_stress_indicators: stress indicators reported by the user.\n"
        "3. possible_stress_factors: tentative, non-causal factors that may relate to stress.\n"
        "4. evidence: specific user-reported facts/phrases supporting the indicators.\n"
        "5. missing_information: details not provided that would help future analysis.\n"
        "6. insufficient_evidence: true if the check-in lacks enough evidence for clear "
        "conclusions.\n"
        "7. explanation: concise summary separating user-reported facts from tentative "
        "interpretation."
    )


def _to_reflection_analysis(output: GeminiReflectionOutput) -> ReflectionAnalysis:
    """Map validated Gemini output onto the shared `ReflectionAnalysis` contract."""
    stress_signals = output.reported_stress_indicators or [
        "Insufficient evidence to identify specific stress indicators from this check-in."
    ]
    themes = (
        output.possible_stress_factors
        or output.emotional_indicators
        or ["insufficient evidence" if output.insufficient_evidence else "general reflection"]
    )
    return ReflectionAnalysis(
        stress_signals=stress_signals,
        themes=themes,
        emotional_indicators=output.emotional_indicators,
        possible_stress_factors=output.possible_stress_factors,
        evidence=output.evidence,
        missing_information=output.missing_information,
        insufficient_evidence=output.insufficient_evidence,
        explanation=output.explanation,
        suggestions=[],
        safety_notes=[DEFAULT_SAFETY_NOTE],
        disclaimer=DISCLAIMER,
        is_mock=False,
        source="gemini",
    )


def analyze_reflection_with_gemini(
    checkin: CheckInInput,
    *,
    client: GeminiClient | None = None,
    settings: Settings | None = None,
) -> ReflectionAnalysis:
    """Analyze one validated check-in using Gemini structured output."""
    resolved_settings = settings if settings is not None else get_settings()
    resolved_client = client if client is not None else GeminiClient(settings=resolved_settings)
    prompt = build_reflection_prompt(checkin)
    structured_output = resolved_client.generate_structured(
        prompt=prompt,
        response_schema=GeminiReflectionOutput,
        system_instruction=GEMINI_REFLECTION_SYSTEM_INSTRUCTION,
    )
    return _to_reflection_analysis(structured_output)
