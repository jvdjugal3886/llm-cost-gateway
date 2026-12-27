import time
import uuid

from app.cache import SemanticCache
from app.config import Settings
from app.pricing import calculate_cost_usd
from app.prompt_optimizer import PromptPrefixOptimizer
from app.providers import AllProvidersFailedError, LLMProvider, execute_with_fallback
from app.router import ComplexityRouter
from app.schemas import (
    ChatChoice,
    ChatChoiceMessage,
    ChatCompletionRequest,
    ChatCompletionResponse,
    GatewayMetadata,
    Tier,
    Usage,
)
from app.telemetry import TelemetryStore


class GatewayService:
    """Orchestrates prompt optimization -> semantic cache -> router -> provider -> telemetry."""

    def __init__(
        self,
        *,
        settings: Settings,
        router: ComplexityRouter,
        provider: LLMProvider,
        telemetry: TelemetryStore,
        cache: SemanticCache | None = None,
        prompt_optimizer: PromptPrefixOptimizer | None = None,
    ) -> None:
        self._settings = settings
        self._router = router
        self._provider = provider
        self._telemetry = telemetry
        self._cache = cache
        self._prompt_optimizer = prompt_optimizer

    async def handle_chat_completion(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
        request_id = f"req_{uuid.uuid4().hex[:16]}"
        baseline_model = self._settings.model_frontier

        # 1. Canonicalize message ordering so static system prefixes come first.
        if self._prompt_optimizer is not None:
            optimized = self._prompt_optimizer.optimize(request.messages)
            effective_request = request.model_copy(update={"messages": optimized.messages})
            system_prefix = optimized.system_prefix
            user_payload = optimized.user_payload
            prompt_cache_hit = optimized.prompt_cache_hit
            cached_prefix_tokens = optimized.cached_prefix_tokens
        else:
            effective_request = request
            system_prefix = ""
            user_payload = "\n".join(f"{m.role}: {m.content}" for m in request.messages)
            prompt_cache_hit = False
            cached_prefix_tokens = 0

        # 2. Check exact + semantic cache unless bypassed or high-temperature creative request.
        cache_eligible = (
            self._cache is not None
            and not request.bypass_cache
            and request.temperature <= self._settings.cache_max_temperature
        )
        if cache_eligible and self._cache is not None:
            lookup_started = time.perf_counter()
            lookup = await self._cache.lookup(
                system_prefix=system_prefix,
                user_payload=user_payload,
            )
            lookup_ms = round((time.perf_counter() - lookup_started) * 1000.0, 2)
            if lookup.hit and lookup.content is not None and lookup.served_model is not None:
                routed_tier_str = lookup.routed_tier or "cheap"
                routed_tier: Tier = (
                    routed_tier_str if routed_tier_str in ("cheap", "mid", "frontier") else "cheap"
                )
                baseline_cost = calculate_cost_usd(
                    baseline_model,
                    lookup.prompt_tokens,
                    lookup.completion_tokens,
                    tier="frontier",
                )
                savings_usd = baseline_cost
                savings_pct = 100.0 if baseline_cost > 0 else 0.0
                reason = (
                    f"{lookup.hit_type} cache hit"
                    + (f" (sim={lookup.similarity:.3f})" if lookup.similarity is not None else "")
                )

                self._telemetry.record_request(
                    request_id=request_id,
                    provider_mode=self._settings.provider_mode,
                    requested_model=request.model,
                    routed_tier=routed_tier,
                    served_model=lookup.served_model,
                    complexity_score=0.0,
                    routing_reason=reason,
                    prompt_tokens=lookup.prompt_tokens,
                    completion_tokens=lookup.completion_tokens,
                    estimated_cost_usd=0.0,
                    baseline_cost_usd=baseline_cost,
                    savings_usd=savings_usd,
                    latency_ms=lookup_ms,
                    attempts=0,
                    fallback_used=False,
                    cache_hit=True,
                    cache_hit_type=lookup.hit_type,
                    cache_similarity=lookup.similarity,
                    prompt_cache_hit=False,
                    cached_prefix_tokens=0,
                    status="ok",
                    request_tag=request.request_tag,
                )

                return ChatCompletionResponse(
                    id=f"chatcmpl-{request_id}",
                    created=int(time.time()),
                    model=lookup.served_model,
                    choices=[
                        ChatChoice(
                            index=0,
                            message=ChatChoiceMessage(content=lookup.content),
                            finish_reason="stop",
                        )
                    ],
                    usage=Usage(
                        prompt_tokens=lookup.prompt_tokens,
                        completion_tokens=lookup.completion_tokens,
                        total_tokens=lookup.prompt_tokens + lookup.completion_tokens,
                    ),
                    gateway=GatewayMetadata(
                        request_id=request_id,
                        provider_mode=self._settings.provider_mode,
                        routed_tier=routed_tier,
                        requested_model=request.model,
                        served_model=lookup.served_model,
                        baseline_model=baseline_model,
                        complexity_score=0.0,
                        routing_reason=reason,
                        attempts=0,
                        fallback_used=False,
                        latency_ms=lookup_ms,
                        estimated_cost_usd=0.0,
                        baseline_cost_usd=baseline_cost,
                        savings_usd=savings_usd,
                        savings_pct=savings_pct,
                        cache_hit=True,
                        cache_hit_type=lookup.hit_type,
                        cache_similarity=lookup.similarity,
                        prompt_cache_hit=False,
                        cached_prefix_tokens=0,
                    ),
                )

        # 3. Route request and invoke provider with retry/backoff + fallback chain.
        decision = self._router.route(effective_request)

        try:
            outcome = await execute_with_fallback(
                self._provider,
                effective_request,
                decision.fallback_chain,
                max_retries=self._settings.max_retries,
                retry_base_seconds=self._settings.retry_base_seconds,
            )
        except AllProvidersFailedError as exc:
            self._telemetry.record_request(
                request_id=request_id,
                provider_mode=self._settings.provider_mode,
                requested_model=request.model,
                routed_tier=decision.tier,
                served_model=decision.model,
                complexity_score=decision.complexity_score,
                routing_reason=decision.reason,
                prompt_tokens=0,
                completion_tokens=0,
                estimated_cost_usd=0.0,
                baseline_cost_usd=0.0,
                savings_usd=0.0,
                latency_ms=0.0,
                attempts=exc.attempts,
                fallback_used=exc.attempts > 1,
                cache_hit=False,
                cache_hit_type="none",
                cache_similarity=None,
                prompt_cache_hit=prompt_cache_hit,
                cached_prefix_tokens=cached_prefix_tokens,
                status="error",
                error_message=str(exc),
                request_tag=request.request_tag,
            )
            raise

        result = outcome.result
        applied_cached_prefix = min(cached_prefix_tokens, result.prompt_tokens) if prompt_cache_hit else 0
        estimated_cost = calculate_cost_usd(
            result.model,
            result.prompt_tokens,
            result.completion_tokens,
            tier=result.tier,
            cached_prefix_tokens=applied_cached_prefix,
            prefix_discount=self._settings.prompt_cache_input_discount,
        )
        baseline_cost = calculate_cost_usd(
            baseline_model,
            result.prompt_tokens,
            result.completion_tokens,
            tier="frontier",
        )
        savings_usd = round(baseline_cost - estimated_cost, 8)
        savings_pct = round((savings_usd / baseline_cost * 100.0) if baseline_cost > 0 else 0.0, 2)

        # 4. Populate semantic cache for future identical or paraphrased queries.
        if cache_eligible and self._cache is not None:
            await self._cache.store(
                system_prefix=system_prefix,
                user_payload=user_payload,
                response_content=result.content,
                served_model=result.model,
                routed_tier=result.tier,
                prompt_tokens=result.prompt_tokens,
                completion_tokens=result.completion_tokens,
            )

        self._telemetry.record_request(
            request_id=request_id,
            provider_mode=self._settings.provider_mode,
            requested_model=request.model,
            routed_tier=result.tier,
            served_model=result.model,
            complexity_score=decision.complexity_score,
            routing_reason=decision.reason,
            prompt_tokens=result.prompt_tokens,
            completion_tokens=result.completion_tokens,
            estimated_cost_usd=estimated_cost,
            baseline_cost_usd=baseline_cost,
            savings_usd=savings_usd,
            latency_ms=outcome.latency_ms,
            attempts=outcome.attempts,
            fallback_used=outcome.fallback_used,
            cache_hit=False,
            cache_hit_type="none",
            cache_similarity=None,
            prompt_cache_hit=prompt_cache_hit,
            cached_prefix_tokens=applied_cached_prefix,
            status="ok",
            request_tag=request.request_tag,
        )

        return ChatCompletionResponse(
            id=f"chatcmpl-{request_id}",
            created=int(time.time()),
            model=result.model,
            choices=[
                ChatChoice(
                    index=0,
                    message=ChatChoiceMessage(content=result.content),
                    finish_reason=result.finish_reason,
                )
            ],
            usage=Usage(
                prompt_tokens=result.prompt_tokens,
                completion_tokens=result.completion_tokens,
                total_tokens=result.prompt_tokens + result.completion_tokens,
            ),
            gateway=GatewayMetadata(
                request_id=request_id,
                provider_mode=self._settings.provider_mode,
                routed_tier=result.tier,
                requested_model=request.model,
                served_model=result.model,
                baseline_model=baseline_model,
                complexity_score=decision.complexity_score,
                routing_reason=decision.reason,
                attempts=outcome.attempts,
                fallback_used=outcome.fallback_used,
                latency_ms=outcome.latency_ms,
                estimated_cost_usd=estimated_cost,
                baseline_cost_usd=baseline_cost,
                savings_usd=savings_usd,
                savings_pct=savings_pct,
                cache_hit=False,
                cache_hit_type="none",
                cache_similarity=None,
                prompt_cache_hit=prompt_cache_hit,
                cached_prefix_tokens=applied_cached_prefix,
            ),
        )
