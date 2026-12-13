
import os
import time

from dotenv import load_dotenv
from langchain_groq import ChatGroq

load_dotenv()


# ==========================================
# 1. AI Farmer Copilot API key configuration
# ==========================================

APP_KEY_NAMES = [
    "GROQ_API_KEY3",
    "GROQ_API_KEY4",
    "GROQ_API_KEY5",
    "GROQ_API_KEY6",
    "GROQ_API_KEY",
    "GROQ_API_KEY1",
    "GROQ_API_KEY2",
    "GROQ_API_KEY11",
    
]


# ==========================================
# 2. Create Groq LLM
# ==========================================

def get_llm(api_key=None):
    """Create the Groq chat model using the given API key."""

    api_key = api_key or os.getenv("GROQ_API_KEY")

    if not api_key:
        raise ValueError(
            "Groq API key is missing. Check your .env file."
        )

    return ChatGroq(
        model="openai/gpt-oss-120b",
        api_key=api_key,
        temperature=0.2,
    )


# ==========================================
# 3. Load configured app keys
# ==========================================

def get_app_keys():
    """Return configured API keys without exposing their values."""

    keys = [
        os.getenv(name)
        for name in APP_KEY_NAMES
        if os.getenv(name)
    ]

    if not keys:
        raise ValueError(
            "No AI Farmer Copilot Groq keys found in .env."
        )

    return keys


# ==========================================
# 4. Detect rate-limit errors
# ==========================================

def is_rate_limit_error(exc):
    """Return True when an exception represents an HTTP 429/rate limit."""

    status_code = getattr(exc, "status_code", None)

    response = getattr(exc, "response", None)

    if status_code is None and response is not None:
        status_code = getattr(response, "status_code", None)

    error_text = str(exc).lower()

    return (
        status_code == 429
        or "429" in error_text
        or "rate limit" in error_text
        or "rate_limit_exceeded" in error_text
    )


# ==========================================
# 5. Normal text response with key rotation
# ==========================================


def invoke_with_rotation(messages, max_attempts=None):
    """Invoke Groq with key rotation and latency diagnostics."""

    total_start = time.perf_counter()
    keys = get_app_keys()

    if max_attempts is not None and max_attempts < 1:
        raise ValueError("max_attempts must be at least 1.")

    attempts = min(
        max_attempts if max_attempts is not None else len(keys),
        len(keys),
    )

    last_error = None

    for index, api_key in enumerate(keys[:attempts]):
        attempt_start = time.perf_counter()

        try:
            llm = get_llm(api_key=api_key)
            response = llm.invoke(messages)

            attempt_seconds = time.perf_counter() - attempt_start
            total_seconds = time.perf_counter() - total_start

            print(
                f"[LATENCY] Groq answer call succeeded | "
                f"key_slot={index + 1} | "
                f"attempt={index + 1} | "
                f"attempt_seconds={attempt_seconds:.3f} | "
                f"total_seconds={total_seconds:.3f}"
            )

            return response

        except Exception as exc:
            last_error = exc
            attempt_seconds = time.perf_counter() - attempt_start

            if not is_rate_limit_error(exc):
                print(
                    f"[LATENCY] Groq answer call failed | "
                    f"key_slot={index + 1} | "
                    f"attempt_seconds={attempt_seconds:.3f} | "
                    f"error_type={type(exc).__name__}"
                )
                raise

            print(
                f"[LATENCY] Groq rate limit | "
                f"key_slot={index + 1} | "
                f"attempt_seconds={attempt_seconds:.3f}"
            )

            if index < attempts - 1:
                time.sleep(1)

    print(
        f"[LATENCY] Groq answer call exhausted retries | "
        f"total_seconds={time.perf_counter() - total_start:.3f}"
    )
    raise last_error



# ==========================================
# 6. Structured output with key rotation
# ==========================================

def invoke_structured_with_rotation(
    messages,
    schema,
    method="json_mode",
    max_attempts=None,
):
    """Invoke structured Groq output with latency diagnostics."""

    total_start = time.perf_counter()
    keys = get_app_keys()

    if max_attempts is not None and max_attempts < 1:
        raise ValueError("max_attempts must be at least 1.")

    attempts = min(
        max_attempts if max_attempts is not None else len(keys),
        len(keys),
    )

    last_error = None

    for index, api_key in enumerate(keys[:attempts]):
        attempt_start = time.perf_counter()

        try:
            llm = get_llm(api_key=api_key)
            structured_llm = llm.with_structured_output(
                schema,
                method=method,
            )

            result = structured_llm.invoke(messages)

            attempt_seconds = time.perf_counter() - attempt_start
            total_seconds = time.perf_counter() - total_start

            print(
                f"[LATENCY] Groq query analyzer call succeeded | "
                f"key_slot={index + 1} | "
                f"attempt={index + 1} | "
                f"attempt_seconds={attempt_seconds:.3f} | "
                f"total_seconds={total_seconds:.3f}"
            )

            return result

        except Exception as exc:
            last_error = exc
            attempt_seconds = time.perf_counter() - attempt_start

            if not is_rate_limit_error(exc):
                print(
                    f"[LATENCY] Groq structured call failed | "
                    f"key_slot={index + 1} | "
                    f"attempt_seconds={attempt_seconds:.3f} | "
                    f"error_type={type(exc).__name__}"
                )
                raise

            print(
                f"[LATENCY] Groq structured rate limit | "
                f"key_slot={index + 1} | "
                f"attempt_seconds={attempt_seconds:.3f}"
            )

            if index < attempts - 1:
                time.sleep(1)

    print(
        f"[LATENCY] Groq structured call exhausted retries | "
        f"total_seconds={time.perf_counter() - total_start:.3f}"
    )
    raise last_error
