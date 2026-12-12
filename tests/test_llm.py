import json

import httpx
import pytest

from sabha.llm import GroqClient, LLMError


def ok_response(content: str) -> httpx.Response:
    return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})


def client_with(handler, sleeps=None, **kw) -> GroqClient:
    return GroqClient(
        api_key="test-key",
        transport=httpx.MockTransport(handler),
        sleep=(sleeps.append if sleeps is not None else (lambda s: None)),
        **kw,
    )


def test_success_returns_message_content_and_sends_key_and_json_mode():
    seen = {}

    def handler(request):
        seen["auth"] = request.headers["authorization"]
        seen["body"] = json.loads(request.content)
        return ok_response('{"summary": "ok"}')

    out = client_with(handler).complete("system text", "user text")
    assert out == '{"summary": "ok"}'
    assert seen["auth"] == "Bearer test-key"
    assert seen["body"]["response_format"] == {"type": "json_object"}
    assert seen["body"]["model"] == "openai/gpt-oss-120b"
    assert [m["role"] for m in seen["body"]["messages"]] == ["system", "user"]


def test_rate_limit_is_retried_after_server_given_delay():
    calls, sleeps = [], []

    def handler(request):
        calls.append(1)
        if len(calls) == 1:
            return httpx.Response(429, headers={"retry-after": "2"}, json={})
        return ok_response("done")

    assert client_with(handler, sleeps).complete("s", "u") == "done"
    assert sleeps == [2.0]


def test_persistent_rate_limit_raises_clear_error():
    def handler(request):
        return httpx.Response(429, headers={"retry-after": "1"}, json={})

    with pytest.raises(LLMError, match="rate limit"):
        client_with(handler, max_retries=3).complete("s", "u")


def test_bad_key_raises_error_mentioning_key():
    def handler(request):
        return httpx.Response(401, json={"error": {"message": "Invalid API Key"}})

    with pytest.raises(LLMError, match="key"):
        client_with(handler).complete("s", "u")


def test_missing_key_names_the_environment_variable(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(LLMError, match="GROQ_API_KEY"):
        GroqClient().complete("s", "u")


def test_null_content_becomes_empty_string_so_caller_can_retry():
    def handler(request):
        return httpx.Response(200, json={"choices": [{"message": {"content": None}}]})

    assert client_with(handler).complete("s", "u") == ""


def test_unexpected_response_shape_raises_llm_error():
    def handler(request):
        return httpx.Response(200, json={"unexpected": True})

    with pytest.raises(LLMError, match="unexpected"):
        client_with(handler).complete("s", "u")


def test_non_numeric_retry_after_falls_back_to_backoff():
    calls, sleeps = [], []

    def handler(request):
        calls.append(1)
        if len(calls) == 1:
            return httpx.Response(429, headers={"retry-after": "Wed, 21 Oct 2026 07:28:00 GMT"}, json={})
        return ok_response("done")

    assert client_with(handler, sleeps).complete("s", "u") == "done"
    assert sleeps == [1.0]


def test_requests_low_reasoning_effort_and_sets_output_limit():
    seen = {}

    def handler(request):
        seen["body"] = json.loads(request.content)
        return ok_response("{}")

    client_with(handler).complete("s", "u")
    assert seen["body"]["reasoning_effort"] == "low"
    assert seen["body"]["max_completion_tokens"] == 4096


def test_groq_json_generation_failure_returns_empty_so_caller_retries():
    def handler(request):
        return httpx.Response(
            400,
            json={"error": {"code": "json_validate_failed", "message": "Failed to generate JSON."}},
        )

    assert client_with(handler).complete("s", "u") == ""
