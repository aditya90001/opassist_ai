"""Deterministic, regex-based conversational intent router.

Only matches exact standalone conversational utterances (greetings, identity,
capabilities, thanks, farewells). Mixed queries such as "Hi, my VPN is not
working" intentionally fall through to the RAG pipeline.
"""
import re
from typing import Optional, Tuple

_INTENT_RULES: list[tuple[str, re.Pattern[str], str]] = [
    (
        "greeting",
        re.compile(
            r"^(?:hi+|hello+|hey+|good\s+(?:morning|afternoon|evening)|greetings)[!.?,\s]*$",
            re.IGNORECASE,
        ),
        "Hello! I'm OpsAssist AI, your internal IT support assistant. How can I help you today?",
    ),
    (
        "identity",
        re.compile(
            r"^(?:who\s+are\s+you|what\s+are\s+you|what\s+is\s+your\s+name|who\s+is\s+this)[!.?,\s]*$",
            re.IGNORECASE,
        ),
        "I'm OpsAssist AI, an agentic RAG assistant built to answer internal IT, HR, and security policy questions with inline citations.",
    ),
    (
        "capabilities",
        re.compile(
            r"^(?:what\s+can\s+you\s+do|how\s+can\s+you\s+help(?:\s+me)?|help|what\s+are\s+your\s+capabilities)[!.?,\s]*$",
            re.IGNORECASE,
        ),
        "I can search your internal policy documents (Pinecone) and optionally live web sources (Tavily), redact PII before retrieval, and provide grounded answers with inline citations and a workflow trace.",
    ),
    (
        "thanks",
        re.compile(
            r"^(?:thanks?|thank\s+you(?:\s+so\s+much|\s+very\s+much)?|ty|appreciate\s+it)[!.?,\s]*$",
            re.IGNORECASE,
        ),
        "You're welcome! Let me know if you need help with anything else.",
    ),
    (
        "farewell",
        re.compile(
            r"^(?:bye+|goodbye|see\s+you(?:\s+later)?|have\s+a\s+(?:good|great|nice)\s+day)[!.?,\s]*$",
            re.IGNORECASE,
        ),
        "Goodbye! Feel free to reach out anytime you have an IT or policy question.",
    ),
]


def route_intent(query: str) -> Tuple[Optional[str], Optional[str]]:
    """Return (intent_name, predefined_response) for exact matches, else (None, None)."""
    for intent_name, pattern, response in _INTENT_RULES:
        if pattern.fullmatch(query):
            return intent_name, response
    return None, None
