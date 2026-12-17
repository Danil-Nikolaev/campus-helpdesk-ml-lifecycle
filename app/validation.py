"""Shared input validation for API requests and offline evaluation."""

from __future__ import annotations

import re
from dataclasses import dataclass

MIN_TEXT_LENGTH = 5
DEFAULT_MAX_TEXT_LENGTH = 1000

_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_LETTERS_RE = re.compile(r"[A-Za-zА-Яа-яЁё]")
_SUSPICIOUS_RE = re.compile(
    r"(<\s*script\b|javascript:|drop\s+table\b|union\s+select\b|--\s*!|;\s*delete\s+from\b)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ValidationResult:
    is_valid: bool
    cleaned_text: str
    error_code: str | None = None
    error_message: str | None = None


def validate_ticket_text(
    raw_text: object,
    max_length: int = DEFAULT_MAX_TEXT_LENGTH,
) -> ValidationResult:
    """Validate and normalize ticket text before invoking the ML model."""
    if not isinstance(raw_text, str):
        return ValidationResult(
            is_valid=False,
            cleaned_text="",
            error_code="invalid_type",
            error_message="Поле text должно быть строкой",
        )

    if _CONTROL_CHARS_RE.search(raw_text):
        return ValidationResult(
            is_valid=False,
            cleaned_text="",
            error_code="control_characters",
            error_message="Текст содержит недопустимые управляющие символы",
        )

    cleaned = " ".join(raw_text.strip().split())
    if not cleaned:
        return ValidationResult(
            is_valid=False,
            cleaned_text="",
            error_code="empty_text",
            error_message="Текст обращения не может быть пустым",
        )

    if len(cleaned) < MIN_TEXT_LENGTH:
        return ValidationResult(
            is_valid=False,
            cleaned_text="",
            error_code="text_too_short",
            error_message=f"Текст слишком короткий (минимум {MIN_TEXT_LENGTH} символов)",
        )

    if len(cleaned) > max_length:
        return ValidationResult(
            is_valid=False,
            cleaned_text="",
            error_code="text_too_long",
            error_message=f"Превышен лимит длины текста ({max_length} символов)",
        )

    if _SUSPICIOUS_RE.search(cleaned):
        return ValidationResult(
            is_valid=False,
            cleaned_text="",
            error_code="suspicious_input",
            error_message="Текст содержит недопустимые управляющие конструкции",
        )

    letters = _LETTERS_RE.findall(cleaned)
    if len(letters) < 3:
        return ValidationResult(
            is_valid=False,
            cleaned_text="",
            error_code="non_text_input",
            error_message="Обращение должно содержать осмысленный текст",
        )

    return ValidationResult(is_valid=True, cleaned_text=cleaned)
