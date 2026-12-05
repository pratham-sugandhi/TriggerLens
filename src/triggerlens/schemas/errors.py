"""Helpers for turning Pydantic errors into stable messages."""

from pydantic import ValidationError


def format_validation_errors(exc: ValidationError) -> list[str]:
    """Return `location: message` lines for a validation error."""
    messages: list[str] = []
    for error in exc.errors():
        location = ".".join(str(part) for part in error["loc"]) or "input"
        messages.append(f"{location}: {error['msg']}")
    return messages
