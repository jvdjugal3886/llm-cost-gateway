import asyncio

import pytest

from app.providers import (
    AllProvidersFailedError,
    LLMProvider,
    ProviderError,
    ProviderResult,
    execute_with_fallback,
)
from app.schemas import ChatCompletionRequest, ChatMessage, Tier


class _ScriptedProvider(LLMProvider):
    """Test double returning scripted errors or successes per model call."""

    def __init__(self, script: dict[str, list[ProviderError | ProviderResult]]) -> None:
        self._script = script
        self.calls: list[str] = []

    async def generate(
        self,
        request: ChatCompletionRequest,
        *,
        model: str,
        tier: Tier,
    ) -> ProviderResult:
        self.calls.append(model)
        outcome = self._script[model].pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def _request() -> ChatCompletionRequest:
    return ChatCompletionRequest(messages=[ChatMessage(role="user", content="Ping")])


def test_retries_transient_error_and_succeeds_same_model() -> None:
    provider = _ScriptedProvider(
        {
            "cheap-model": [
                ProviderError("rate limited", retryable=True, status_code=429),
                ProviderResult(
                    content="ok",
                    model="cheap-model",
                    tier="cheap",
                    prompt_tokens=10,
                    completion_tokens=5,
                ),
            ]
        }
    )

    outcome = asyncio.run(
        execute_with_fallback(
            provider,
            _request(),
            (("cheap", "cheap-model"), ("mid", "mid-model")),
            max_retries=2,
            retry_base_seconds=0.0,
        )
    )

    assert outcome.result.model == "cheap-model"
    assert outcome.attempts == 2
    assert outcome.fallback_used is False
    assert provider.calls == ["cheap-model", "cheap-model"]


def test_non_retryable_error_falls_back_immediately() -> None:
    provider = _ScriptedProvider(
        {
            "cheap-model": [
                ProviderError("bad model", retryable=False, status_code=400),
            ],
            "mid-model": [
                ProviderResult(
                    content="recovered",
                    model="mid-model",
                    tier="mid",
                    prompt_tokens=10,
                    completion_tokens=8,
                ),
            ],
        }
    )

    outcome = asyncio.run(
        execute_with_fallback(
            provider,
            _request(),
            (("cheap", "cheap-model"), ("mid", "mid-model")),
            max_retries=2,
            retry_base_seconds=0.0,
        )
    )

    assert outcome.result.model == "mid-model"
    assert outcome.fallback_used is True
    assert outcome.attempts == 2
    assert provider.calls == ["cheap-model", "mid-model"]


def test_raises_when_entire_fallback_chain_fails() -> None:
    provider = _ScriptedProvider(
        {
            "cheap-model": [ProviderError("down", retryable=True, status_code=503)] * 2,
            "mid-model": [ProviderError("down", retryable=False, status_code=401)],
        }
    )

    with pytest.raises(AllProvidersFailedError) as exc_info:
        asyncio.run(
            execute_with_fallback(
                provider,
                _request(),
                (("cheap", "cheap-model"), ("mid", "mid-model")),
                max_retries=1,
                retry_base_seconds=0.0,
            )
        )

    assert exc_info.value.attempts == 3
