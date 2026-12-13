
import os
import json
import time
import asyncio
from itertools import cycle
from typing import Optional, Type, Union

from dotenv import load_dotenv
from openai import OpenAI, AsyncOpenAI
from pydantic import BaseModel
from deepeval.models import DeepEvalBaseLLM
import threading
from datetime import datetime, timezone
from pathlib import Path

load_dotenv()


# ============================================================
# 1. CONFIGURATION
# ============================================================

JUDGE_MODEL = "openai/gpt-oss-120b"

GROQ_KEY_NAMES = [
    "GROQ_API_KEY7",
    "GROQ_API_KEY8",
    "GROQ_API_KEY9",
    "GROQ_API_KEY10",
    "GROQ_API_KEY12",
    "GROQ_API_KEY13",
    "GROQ_API_KEY14",
    "GROQ_API_KEY15",
    
]

GROQ_BASE_URL = "https://api.groq.com/openai/v1"

RETRY_DELAY_SECONDS = 1


# ============================================================
# 2. LOAD GROQ API KEYS
# ============================================================

def get_groq_keys():
    """Load configured, unique Groq API keys."""

    keys = []
    seen = set()

    for name in GROQ_KEY_NAMES:
        key = os.getenv(name)

        if key and key.strip():
            key = key.strip()

            if key not in seen:
                keys.append((name, key))
                seen.add(key)

    if not keys:
        raise ValueError(
            "No Groq API keys found. "
            "Check GROQ_API_KEY, GROQ_API_KEY2, etc. in .env."
        )

    return keys


# ============================================================
# 3. RATE-LIMIT DETECTION
# ============================================================

def is_rate_limit_error(exc):
    """Detect HTTP 429 and common Groq rate-limit messages."""

    status_code = getattr(exc, "status_code", None)

    response = getattr(exc, "response", None)

    if status_code is None and response is not None:
        status_code = getattr(response, "status_code", None)

    error_text = str(exc).lower()

    return (
        status_code == 429
        or "rate_limit_exceeded" in error_text
        or "rate limit" in error_text
        or "too many requests" in error_text
    )


# ============================================================
# 4. DEEPEVAL-COMPATIBLE GROQ JUDGE
# ============================================================

class GroqJudge(DeepEvalBaseLLM):
    """
    DeepEval-compatible judge using Groq API-key rotation.

    - Uses the same Groq model for every key.
    - Rotates keys after rate-limit errors.
    - Supports synchronous and asynchronous evaluation.
    - Supports Pydantic structured outputs.
    - Never prints actual API keys.
    """

    def __init__(
        self,
        model: str = JUDGE_MODEL,
        retry_delay: float = RETRY_DELAY_SECONDS,
    ):
        self.model = model
        self.retry_delay = retry_delay

        # Load keys once when the judge is created.
        self.keys = get_groq_keys()

        # Start successive evaluations with different keys.
        self._key_cycle = cycle(range(len(self.keys)))

    def get_model_name(self):
        return self.model

    def load_model(self):
        """Return an OpenAI-compatible client for Groq."""

        _, api_key = self.keys[0]

        return OpenAI(
            api_key=api_key,
            base_url=GROQ_BASE_URL,
        )

    @staticmethod
    def _parse_response(
        content: str,
        schema: Optional[Type[BaseModel]] = None,
    ) -> Union[str, BaseModel]:

        if schema is None:
            return content

        if hasattr(schema, "model_validate_json"):
            return schema.model_validate_json(content)

        if hasattr(schema, "parse_raw"):
            return schema.parse_raw(content)

        return content

    def _next_key_index(self):
        return next(self._key_cycle)

    def generate(
        self,
        prompt: str,
        schema: Optional[Type[BaseModel]] = None,
    ) -> Union[str, BaseModel]:

        start_index = self._next_key_index()
        last_error = None
        total_keys = len(self.keys)

        for offset in range(total_keys):
            index = (start_index + offset) % total_keys
            key_name, api_key = self.keys[index]

            client = OpenAI(
                api_key=api_key,
                base_url=GROQ_BASE_URL,
            )

            try:
                response = client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {
                            "role": "user",
                            "content": prompt,
                        }
                    ],
                    temperature=0,
                    response_format={"type": "json_object"},
                )

                content = response.choices[0].message.content

                if not content:
                    raise ValueError(
                        "Groq judge returned an empty response."
                    )

                return self._parse_response(content, schema)

            except Exception as exc:
                last_error = exc

                if not is_rate_limit_error(exc):
                    raise

                print(
                    f"Groq rate limit on {key_name}. "
                    f"Trying another configured key "
                    f"({offset + 1}/{total_keys})."
                )

                if offset < total_keys - 1:
                    time.sleep(self.retry_delay)

            finally:
                client.close()

        raise last_error

    async def a_generate(
        self,
        prompt: str,
        schema: Optional[Type[BaseModel]] = None,
    ) -> Union[str, BaseModel]:

        start_index = self._next_key_index()
        last_error = None
        total_keys = len(self.keys)

        for offset in range(total_keys):
            index = (start_index + offset) % total_keys
            key_name, api_key = self.keys[index]

            client = AsyncOpenAI(
                api_key=api_key,
                base_url=GROQ_BASE_URL,
            )

            try:
                response = await client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {
                            "role": "user",
                            "content": prompt,
                        }
                    ],
                    temperature=0,
                    response_format={"type": "json_object"},
                )

                content = response.choices[0].message.content

                if not content:
                    raise ValueError(
                        "Groq judge returned an empty response."
                    )

                return self._parse_response(content, schema)

            except Exception as exc:
                last_error = exc

                if not is_rate_limit_error(exc):
                    raise

                print(
                    f"Groq rate limit on {key_name}. "
                    f"Trying another configured key "
                    f"({offset + 1}/{total_keys})."
                )

                if offset < total_keys - 1:
                    await asyncio.sleep(self.retry_delay)

            finally:
                await client.close()

        raise last_error


# ============================================================
# 5. SHARED JUDGE INSTANCE
# ============================================================

judge_model = GroqJudge()


