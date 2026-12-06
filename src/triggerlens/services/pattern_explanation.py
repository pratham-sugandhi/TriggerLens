"""Optional Gemini plain-language explanation of deterministic `PatternAnalysisResult`."""

from pydantic import BaseModel, ConfigDict, Field, field_validator

from triggerlens.config.settings import Settings, get_settings
from triggerlens.memory.prompt_context import format_pattern_analysis_for_prompt
from triggerlens.schemas.patterns import PatternAnalysisResult
from triggerlens.services.gemini_client import GeminiClient

PATTERN_EXPLANATION_SYSTEM_INSTRUCTION = (
    "You are TriggerLens, a non-medical stress-awareness companion.\n"
    "Summarize the Python-computed pattern and trend analysis in plain, accessible language.\n\n"
    "Strict rules:\n"
    "1. Use ONLY observations present in `<pattern_analysis_data>`; NEVER fabricate patterns, "
    "confidence ratings, or statistical significance.\n"
    "2. Distinguish recorded facts from tentative co-occurring associations.\n"
    "3. Explicitly mention contradictory observations, missing data, and limitations.\n"
    "4. Avoid medical diagnoses, treatment claims, and causal certainty.\n"
    "5. Do NOT override Python confidence levels.\n"
)


class PatternExplanationOutput(BaseModel):
    """Structured Gemini explanation grounded in Python-computed pattern results."""

    model_config = ConfigDict(extra="forbid")

    plain_language_summary: str = Field(min_length=1)
    key_facts: list[str] = Field(default_factory=list)
    tentative_associations: list[str] = Field(default_factory=list)
    contradictions_and_limitations: list[str] = Field(default_factory=list)

    @field_validator("plain_language_summary")
    @classmethod
    def check_summary(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("plain_language_summary must not be blank")
        return cleaned


def explain_pattern_analysis_with_gemini(
    pattern_result: PatternAnalysisResult,
    *,
    client: GeminiClient | None = None,
    settings: Settings | None = None,
) -> PatternExplanationOutput:
    """Ask Gemini to explain a deterministic `PatternAnalysisResult` in simple language."""
    resolved_settings = settings if settings is not None else get_settings()
    resolved_client = client if client is not None else GeminiClient(settings=resolved_settings)
    block = format_pattern_analysis_for_prompt(
        pattern_result,
        max_patterns=resolved_settings.history_prompt_max_items,
    )
    prompt = (
        "Explain these deterministic historical findings clearly for the user.\n\n"
        f"{block}\n\n"
        "Return a concise plain_language_summary, key_facts, tentative_associations, "
        "and contradictions_and_limitations."
    )
    return resolved_client.generate_structured(
        prompt=prompt,
        response_schema=PatternExplanationOutput,
        system_instruction=PATTERN_EXPLANATION_SYSTEM_INSTRUCTION,
    )
