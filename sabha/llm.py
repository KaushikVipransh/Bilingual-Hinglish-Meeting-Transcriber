"""Groq chat client (OpenAI-compatible API) with rate-limit retries."""

import os
import time
from typing import Callable

import httpx

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
DEFAULT_MODEL = "openai/gpt-oss-120b"


class LLMError(Exception):
    """The LLM call failed; the message is shown to the user."""


class GroqClient:
    def __init__(
        self,
        api_key: str | None = None,
        model: str = DEFAULT_MODEL,
        max_retries: int = 3,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
        timeout: float = 120.0,
    ):
        self.api_key = api_key
        self.model = model
        self.max_retries = max_retries
        self.sleep = sleep
        self._http = httpx.Client(transport=transport, timeout=timeout)

    def complete(self, system: str, user: str, json_mode: bool = True) -> str:
        key = self.api_key or os.environ.get("GROQ_API_KEY")
        if not key:
            raise LLMError("No Groq API key: set the GROQ_API_KEY environment variable.")

        body = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "temperature": 0.2,
            # gpt-oss is a reasoning model: at default effort ~70% of output tokens went on hidden
            # reasoning and long Devanagari minutes hit the limit. Low effort cut usage about 4x.
            "reasoning_effort": "low",
            "max_completion_tokens": 4096,
        }
        if json_mode:
            body["response_format"] = {"type": "json_object"}

        for attempt in range(self.max_retries + 1):
            try:
                resp = self._http.post(GROQ_URL, json=body, headers={"Authorization": f"Bearer {key}"})
            except httpx.HTTPError as exc:
                raise LLMError(f"Could not reach Groq: {exc}") from exc

            if resp.status_code == 429:
                if attempt == self.max_retries:
                    break
                self.sleep(_retry_delay(resp.headers.get("retry-after"), attempt))
                continue
            if resp.status_code in (401, 403):
                raise LLMError("Groq rejected the API key. Check GROQ_API_KEY.")
            if resp.status_code == 400 and "json_validate_failed" in resp.text:
                return ""  # no valid JSON produced: the caller treats it as a bad reply and retries
            if resp.status_code >= 400:
                raise LLMError(f"Groq returned error {resp.status_code}: {resp.text[:300]}")
            try:
                content = resp.json()["choices"][0]["message"]["content"]
            except (ValueError, KeyError, IndexError, TypeError) as exc:
                raise LLMError("Groq sent an unexpected response. Please try again.") from exc
            return content or ""

        raise LLMError("Groq rate limit reached. Wait a minute and try again.")


def _retry_delay(header: str | None, attempt: int) -> float:
    """Seconds to wait: the server's retry-after if it is a number, else 1, 2, 4..."""
    try:
        return float(header)
    except (TypeError, ValueError):
        return float(2 ** attempt)
