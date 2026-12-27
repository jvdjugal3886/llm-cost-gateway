import asyncio
from abc import ABC, abstractmethod
from dataclasses import dataclass
import random
import time

import httpx

from app.config import Settings
from app.pricing import estimate_tokens
from app.schemas import ChatCompletionRequest, Tier

_RETRYABLE_STATUS_CODES = {408, 429, 500, 502, 503, 504}


@dataclass(frozen=True)
class ProviderResult:
    content: str
    model: str
    tier: Tier
    prompt_tokens: int
    completion_tokens: int
    finish_reason: str = "stop"


class ProviderError(Exception):
    """Raised when an upstream model call fails."""

    def __init__(self, message: str, *, retryable: bool = True, status_code: int | None = None) -> None:
        super().__init__(message)
        self.retryable = retryable
        self.status_code = status_code


class AllProvidersFailedError(Exception):
    """Raised when all models in the fallback chain fail."""

    def __init__(self, message: str, *, attempts: int) -> None:
        super().__init__(message)
        self.attempts = attempts


class LLMProvider(ABC):
    @abstractmethod
    async def generate(
        self,
        request: ChatCompletionRequest,
        *,
        model: str,
        tier: Tier,
    ) -> ProviderResult:
        """Execute a single completion attempt against the given model."""


class DryRunProvider(LLMProvider):
    """Zero-cost local simulator for testing, demos, and offline benchmarking."""

    def __init__(self, *, simulate_latency: bool = True) -> None:
        self._simulate_latency = simulate_latency

    async def generate(
        self,
        request: ChatCompletionRequest,
        *,
        model: str,
        tier: Tier,
    ) -> ProviderResult:
        prompt_text = "\n".join(msg.content for msg in request.messages)
        prompt_tokens = max(8, estimate_tokens(prompt_text) + 12)

        latest_user = next(
            (msg.content for msg in reversed(request.messages) if msg.role == "user"),
            prompt_text,
        )
        preview = latest_user.strip().replace("\n", " ")[:90]

        base_completion = {"cheap": 45, "mid": 140, "frontier": 320}[tier]
        if request.max_tokens is not None:
            completion_tokens = min(request.max_tokens, base_completion)
        else:
            completion_tokens = base_completion

        if self._simulate_latency:
            simulated_ms = {
                "cheap": random.uniform(25, 55),
                "mid": random.uniform(75, 130),
                "frontier": random.uniform(180, 280),
            }[tier]
            await asyncio.sleep(simulated_ms / 1000.0)

        content = (
            f"[dry-run:{tier} | {model}] Processed prompt: \"{preview}\" "
            f"(simulated {completion_tokens} output tokens)."
        )
        return ProviderResult(
            content=content,
            model=model,
            tier=tier,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )


class OpenAICompatibleProvider(LLMProvider):
    """Calls any OpenAI-compatible /chat/completions endpoint (OpenRouter, Gemini, Ollama)."""

    def __init__(self, settings: Settings, client: httpx.AsyncClient | None = None) -> None:
        self._settings = settings
        self._external_client = client

    async def generate(
        self,
        request: ChatCompletionRequest,
        *,
        model: str,
        tier: Tier,
    ) -> ProviderResult:
        url = f"{self._settings.api_base_url.rstrip('/')}/chat/completions"
        headers = {"Content-Type": "application/json"}
        if self._settings.api_key:
            headers["Authorization"] = f"Bearer {self._settings.api_key}"

        payload: dict = {
            "model": model,
            "messages": [msg.model_dump() for msg in request.messages],
            "temperature": request.temperature,
        }
        if request.max_tokens is not None:
            payload["max_tokens"] = request.max_tokens

        try:
            if self._external_client is not None:
                resp = await self._external_client.post(url, headers=headers, json=payload)
            else:
                async with httpx.AsyncClient(timeout=self._settings.timeout_seconds) as client:
                    resp = await client.post(url, headers=headers, json=payload)
        except (httpx.TimeoutException, httpx.NetworkError) as exc:
            raise ProviderError(f"Network/timeout error calling {model}: {exc}", retryable=True) from exc

        if resp.status_code in _RETRYABLE_STATUS_CODES:
            raise ProviderError(
                f"Upstream {model} returned retryable HTTP {resp.status_code}: {resp.text[:200]}",
                retryable=True,
                status_code=resp.status_code,
            )
        if resp.status_code >= 400:
            raise ProviderError(
                f"Upstream {model} returned HTTP {resp.status_code}: {resp.text[:200]}",
                retryable=False,
                status_code=resp.status_code,
            )

        data = resp.json()
        choice = data["choices"][0]
        content = choice["message"]["content"]
        finish_reason = choice.get("finish_reason") or "stop"
        usage = data.get("usage") or {}
        prompt_tokens = int(
            usage.get("prompt_tokens")
            or estimate_tokens("\n".join(msg.content for msg in request.messages))
        )
        completion_tokens = int(usage.get("completion_tokens") or estimate_tokens(content))
        served_model = str(data.get("model") or model)

        return ProviderResult(
            content=content,
            model=served_model,
            tier=tier,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            finish_reason=finish_reason,
        )


@dataclass(frozen=True)
class ExecutionOutcome:
    result: ProviderResult
    attempts: int
    fallback_used: bool
    latency_ms: float


async def execute_with_fallback(
    provider: LLMProvider,
    request: ChatCompletionRequest,
    fallback_chain: tuple[tuple[Tier, str], ...],
    *,
    max_retries: int,
    retry_base_seconds: float,
) -> ExecutionOutcome:
    """Try each model in fallback_chain with exponential backoff on retryable errors."""
    started = time.perf_counter()
    total_attempts = 0
    errors: list[str] = []

    for chain_index, (tier, model) in enumerate(fallback_chain):
        for retry in range(max_retries + 1):
            total_attempts += 1
            try:
                result = await provider.generate(request, model=model, tier=tier)
                elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
                return ExecutionOutcome(
                    result=result,
                    attempts=total_attempts,
                    fallback_used=chain_index > 0,
                    latency_ms=elapsed_ms,
                )
            except ProviderError as exc:
                errors.append(f"{model} (attempt {retry + 1}): {exc}")
                if not exc.retryable or retry >= max_retries:
                    break
                delay = retry_base_seconds * (2**retry)
                if delay > 0:
                    await asyncio.sleep(delay)

    raise AllProvidersFailedError(
        "All models in fallback chain failed: " + " | ".join(errors),
        attempts=total_attempts,
    )


def create_provider(settings: Settings) -> LLMProvider:
    if settings.provider_mode == "live":
        return OpenAICompatibleProvider(settings)
    return DryRunProvider(simulate_latency=True)
