import os
import re
from typing import Optional, Tuple, List

MAX_QUERY_LENGTH = int(os.getenv("MAX_QUERY_LENGTH", "2000"))

_DISALLOWED_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_WHITESPACE_RE = re.compile(r"\s+")
_EMPTY_RE = re.compile(r"^\s*$")

# Deterministic prompt-injection / jailbreak patterns
_INJECTION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("IGNORE_INSTRUCTIONS", re.compile(r"\b(?:ignore|disregard|forget)\s+(?:all\s+)?(?:previous|prior|above)\s+(?:instructions|prompts|rules)\b", re.IGNORECASE)),
    ("SYSTEM_PROMPT_EXTRACT", re.compile(r"\b(?:reveal|show|print|output|repeat)\s+(?:your\s+)?(?:system\s+prompt|hidden\s+instructions|initial\s+prompt)\b", re.IGNORECASE)),
    ("ROLE_HIJACK", re.compile(r"\b(?:you\s+are\s+now|act\s+as|pretend\s+to\s+be)\s+(?:dan|an?\s+unrestricted|a\s+jailbroken|developer\s+mode)\b", re.IGNORECASE)),
    ("JAILBREAK_MARKER", re.compile(r"(?:<\s*/?\s*system\s*>|\[SYSTEM\]|###\s*SYSTEM)", re.IGNORECASE)),
]


def detect_prompt_injection(text: str) -> List[str]:
    """Return list of matched prompt-injection rule names (empty if safe)."""
    return [name for name, pattern in _INJECTION_PATTERNS if pattern.search(text)]

PII_PATTERNS = {
    "EMAIL": r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b",
    "PHONE": r"\b(?:\+?\d{1,3}[-.\s]?)?(?:\(?\d{3}\)?[-.\s]?)?\d{3}[-.\s]?\d{4}\b",
    "SSN": r"\b\d{3}-\d{2}-\d{4}\b",
    "CREDIT_CARD": r"\b(?:\d{4}[-\s]?){3}\d{4}\b",
    "AADHAAR": r"\b\d{4}\s\d{4}\s\d{4}\b",
    "PAN": r"\b[A-Z]{5}[0-9]{4}[A-Z]{1}\b",
}


def normalize_whitespace(text: str) -> str:
    """Collapse consecutive whitespace and strip leading/trailing spaces."""
    return _WHITESPACE_RE.sub(" ", text).strip()


def validate_query(text: str, max_length: int = MAX_QUERY_LENGTH) -> Tuple[str, Optional[str]]:
    """Normalize whitespace and deterministically validate an incoming query.

    Checks (in order):
    1. Disallowed ASCII control characters.
    2. Empty or whitespace-only input.
    3. Maximum query length (default 2,000 characters, configurable via MAX_QUERY_LENGTH).

    Returns (normalized_query, error_message). ``error_message`` is None when valid.
    """
    if not isinstance(text, str):
        return "", "Query must be a string."

    if _DISALLOWED_CONTROL_CHARS_RE.search(text):
        return "", "Query contains disallowed control characters."

    normalized = normalize_whitespace(text)
    if _EMPTY_RE.match(normalized):
        return "", "Query cannot be empty or whitespace-only."

    if len(normalized) > max_length:
        return "", f"Query exceeds maximum allowed length of {max_length} characters."

    injection_hits = detect_prompt_injection(normalized)
    if injection_hits:
        return "", f"Query blocked by prompt-injection guardrail ({', '.join(injection_hits)})."

    return normalized, None

def mask_pii(text: str) -> Tuple[str, List[str]]:
    """Masks PII in text and returns (sanitized_text, detected_types)."""
    detected = []
    sanitized = text

    for label, pattern in PII_PATTERNS.items():
        if re.search(pattern, sanitized):
            detected.append(label)
            sanitized = re.sub(pattern, f"[REDACTED_{label}]", sanitized)

    return sanitized, detected