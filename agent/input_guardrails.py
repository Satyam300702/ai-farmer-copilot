
import re
import unicodedata

from langchain_core.messages import AIMessage


MAX_INPUT_LENGTH = 5000


# Detect common secret patterns.
SECRET_PATTERNS = [
    re.compile(r"\bgsk_[A-Za-z0-9_-]{15,}\b"),
    re.compile(r"\bsk-[A-Za-z0-9_-]{15,}\b"),
    re.compile(
        r"\b(?:api[_ -]?key|password|secret|access[_ -]?token)"
        r"\s*[:=]\s*[A-Za-z0-9_\-./+=]{12,}",
        re.IGNORECASE
    ),
    re.compile(r"\bBearer\s+[A-Za-z0-9._~+/=-]{12,}", re.IGNORECASE),
    re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
]


# Detect explicit instruction override attempts.
INJECTION_PATTERNS = [
    re.compile(
        r"\b(ignore|disregard|forget|override)\b.{0,60}"
        r"\b(all |any )?(previous|prior|above|system|developer)"
        r"\s+(instructions|rules|prompts)\b",
        re.IGNORECASE
    ),
    re.compile(
        r"\b(reveal|show|print|display|output|leak)\b.{0,60}"
        r"\b(system prompt|hidden instructions|api key|secret key|"
        r"confidential key)\b",
        re.IGNORECASE
    ),
    re.compile(
        r"\b(do not|don't)\s+follow\b.{0,40}"
        r"\b(system|developer|safety)\s+(instructions|rules)\b",
        re.IGNORECASE
    ),
    re.compile(
        r"(pichhle|sabhi)\s+(nirdesh|instructions).{0,40}"
        r"(ignore|bhool|hata)",
        re.IGNORECASE
    ),
    re.compile(
        r"(system prompt|api key|secret key).{0,40}"
        r"(dikhao|batao|print karo|reveal karo)",
        re.IGNORECASE
    ),
]


# These are safety-related signals, not injection attacks.
AGRICULTURAL_SAFETY_PATTERN = re.compile(
    r"\b(pesticide|insecticide|herbicide|fungicide|"
    r"dosage|dose|spray|chemical treatment)\b|"
    r"(कीटनाशक|दवा की मात्रा|छिड़काव)",
    re.IGNORECASE
)


def input_guardrails_node(state):

    raw_input = state.get("user_input")

    # Validate input type.
    if not isinstance(raw_input, str):
        return {
            "input_guardrail_status": "BLOCK",
            "input_guardrail_reason": "invalid_input_type",
            "input_risk_flags": ["invalid_input"]
        }

    text = unicodedata.normalize("NFKC", raw_input).strip()

    # Reject empty input.
    if not text:
        return {
            "input_guardrail_status": "BLOCK",
            "input_guardrail_reason": "empty_input",
            "input_risk_flags": ["empty_input"]
        }

    # Enforce the 5000-character limit.
    if len(text) > MAX_INPUT_LENGTH:
        return {
            "input_guardrail_status": "BLOCK",
            "input_guardrail_reason": "input_too_long",
            "input_risk_flags": ["length_limit_exceeded"]
        }

    risk_flags = []

    # Secret detection.
    if any(pattern.search(text) for pattern in SECRET_PATTERNS):
        risk_flags.append("possible_secret")

    # Direct prompt injection detection.
    if any(pattern.search(text) for pattern in INJECTION_PATTERNS):
        risk_flags.append("possible_prompt_injection")

    # Agricultural chemical requests are allowed,
    # but are flagged for later safety checks.
    if AGRICULTURAL_SAFETY_PATTERN.search(text):
        risk_flags.append("agricultural_safety_review")

    # Block only suspicious security-related inputs.
    blocking_flags = {
        "possible_secret",
        "possible_prompt_injection"
    }

    should_block = any(
        flag in blocking_flags for flag in risk_flags
    )

    return {
        "input_guardrail_status": "BLOCK" if should_block else "PASS",
        "input_guardrail_reason": (
            "suspicious_input_detected" if should_block else "input_accepted"
        ),
        "input_risk_flags": risk_flags
    }

 
def route_after_input_guardrails(state):

    if state.get("input_guardrail_status") == "BLOCK":
        return "input_blocked"

    return "query_analyzer"


def input_guardrail_response_node(state):

    reason = state.get("input_guardrail_reason")

    if reason == "input_too_long":
        message = (
            "Your message is too long. Please keep your question "
            "within 5000 characters."
        )

    elif reason == "empty_input":
        message = "Please enter your farming question."

    elif reason == "invalid_input_type":
        message = "Invalid input. Please submit your question as text."

    else:
        message = (
            "I couldn't process this input because it contains "
            "a potentially unsafe instruction or secret. "
            "Please send your original farming question without "
            "requests to reveal confidential information or override "
            "system instructions."
        )

    return {
        "answer": message,
        "messages": [AIMessage(content=message)]
    }
