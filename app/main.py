from fastapi import FastAPI, HTTPException, Query, Response
from fastapi.responses import HTMLResponse

from app.batch import BatchNotFoundError, BatchQueueManager
from app.cache import EmbeddingProvider, SemanticCache, create_embedder
from app.config import Settings, get_settings
from app.dashboard import DASHBOARD_HTML
from app.prompt_optimizer import PromptPrefixOptimizer
from app.providers import AllProvidersFailedError, LLMProvider, create_provider
from app.router import ComplexityRouter
from app.schemas import (
    BatchCreateRequest,
    BatchDetailResponse,
    BatchItemResponse,
    BatchRequeueResponse,
    BatchSummaryResponse,
    CacheClearResponse,
    CacheStatsResponse,
    ChatCompletionRequest,
    ChatCompletionResponse,
    HealthResponse,
    MetricsSummary,
    RequestLogEntry,
)
from app.service import GatewayService
from app.telemetry import TelemetryStore


def create_app(
    *,
    settings: Settings | None = None,
    provider: LLMProvider | None = None,
    embedder: EmbeddingProvider | None = None,
) -> FastAPI:
    active_settings = settings or get_settings()
    active_provider = provider or create_provider(active_settings)
    active_embedder = embedder or create_embedder(active_settings)
    router = ComplexityRouter(active_settings)
    telemetry = TelemetryStore(active_settings.db_path)
    cache = SemanticCache(
        db_path=active_settings.db_path,
        embedder=active_embedder,
        enabled=active_settings.cache_enabled,
        similarity_threshold=active_settings.cache_similarity_threshold,
        ttl_seconds=active_settings.cache_ttl_seconds,
        max_entries=active_settings.cache_max_entries,
        embedding_mode=active_settings.embedding_mode,
    )
    prompt_optimizer = PromptPrefixOptimizer(
        enabled=active_settings.prompt_cache_enabled,
        min_prefix_tokens=active_settings.prompt_cache_min_tokens,
        ttl_seconds=active_settings.prompt_cache_ttl_seconds,
    )
    service = GatewayService(
        settings=active_settings,
        router=router,
        provider=active_provider,
        telemetry=telemetry,
        cache=cache,
        prompt_optimizer=prompt_optimizer,
    )
    batch_manager = BatchQueueManager(
        db_path=active_settings.db_path,
        service=service,
        max_concurrency=active_settings.batch_max_concurrency,
    )

    app = FastAPI(
        title="Smart LLM Cost & Latency Gateway",
        version="0.4.0",
        description=(
            "OpenAI-compatible LLM gateway with exact + semantic caching, "
            "prompt-prefix cache layout, complexity-based model routing, "
            "retries/backoff, fallback chains, async batch queue with DLQ, "
            "SQLite telemetry, and a live dashboard."
        ),
    )
    app.state.settings = active_settings
    app.state.telemetry = telemetry
    app.state.cache = cache
    app.state.prompt_optimizer = prompt_optimizer
    app.state.service = service
    app.state.batch_manager = batch_manager

    @app.get("/", include_in_schema=False)
    async def root() -> dict[str, str]:
        return {
            "service": "Smart LLM Cost & Latency Gateway",
            "version": "0.4.0",
            "dashboard": "/dashboard",
            "docs": "/docs",
        }

    @app.get("/dashboard", response_class=HTMLResponse, tags=["observability"])
    async def dashboard() -> HTMLResponse:
        return HTMLResponse(content=DASHBOARD_HTML)

    @app.get("/health", response_model=HealthResponse, tags=["system"])
    async def health() -> HealthResponse:
        return HealthResponse(
            provider_mode=active_settings.provider_mode,
            models={
                "cheap": active_settings.model_cheap,
                "mid": active_settings.model_mid,
                "frontier": active_settings.model_frontier,
            },
        )

    @app.post(
        "/v1/chat/completions",
        response_model=ChatCompletionResponse,
        tags=["gateway"],
    )
    async def chat_completions(request: ChatCompletionRequest) -> ChatCompletionResponse:
        if request.stream:
            raise HTTPException(
                status_code=400,
                detail="Streaming responses are not yet supported.",
            )
        try:
            return await service.handle_chat_completion(request)
        except AllProvidersFailedError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

    @app.get("/v1/metrics", response_model=MetricsSummary, tags=["observability"])
    async def metrics() -> MetricsSummary:
        return telemetry.get_metrics()

    @app.get("/v1/requests", response_model=list[RequestLogEntry], tags=["observability"])
    async def recent_requests(limit: int = Query(default=25, ge=1, le=200)) -> list[RequestLogEntry]:
        return telemetry.list_recent_requests(limit=limit)

    @app.get("/v1/cache/stats", response_model=CacheStatsResponse, tags=["cache"])
    async def cache_stats() -> CacheStatsResponse:
        stats = cache.stats()
        return CacheStatsResponse(
            enabled=stats.enabled,
            entries=stats.entries,
            expired_entries=stats.expired_entries,
            total_hits=stats.total_hits,
            exact_hits=stats.exact_hits,
            semantic_hits=stats.semantic_hits,
            similarity_threshold=stats.similarity_threshold,
            ttl_seconds=stats.ttl_seconds,
            max_entries=stats.max_entries,
            embedding_mode=stats.embedding_mode,
        )

    @app.delete("/v1/cache", response_model=CacheClearResponse, tags=["cache"])
    async def clear_cache() -> CacheClearResponse:
        cleared = cache.clear()
        prompt_optimizer.reset()
        return CacheClearResponse(cleared_entries=cleared)

    @app.post(
        "/v1/batch",
        response_model=BatchSummaryResponse,
        status_code=202,
        tags=["batch"],
    )
    async def create_batch(
        payload: BatchCreateRequest,
        response: Response,
        wait: bool = Query(default=False, description="Process synchronously before returning."),
    ) -> BatchSummaryResponse:
        if len(payload.items) > active_settings.batch_max_items:
            raise HTTPException(
                status_code=400,
                detail=f"Batch exceeds max allowed items ({active_settings.batch_max_items}).",
            )
        summary, created = batch_manager.create_batch(payload)
        if not created:
            response.status_code = 200
            return summary

        if wait:
            detail = await batch_manager.process_batch(summary.batch_id)
            response.status_code = 200
            return BatchSummaryResponse(
                **{k: v for k, v in detail.model_dump().items() if k != "items"}
            )

        batch_manager.schedule_batch(summary.batch_id)
        return summary

    @app.get("/v1/batch", response_model=list[BatchSummaryResponse], tags=["batch"])
    async def list_batches(limit: int = Query(default=20, ge=1, le=100)) -> list[BatchSummaryResponse]:
        return batch_manager.list_batches(limit=limit)

    @app.get("/v1/batch/{batch_id}", response_model=BatchDetailResponse, tags=["batch"])
    async def get_batch(batch_id: str) -> BatchDetailResponse:
        try:
            return batch_manager.get_batch_detail(batch_id)
        except BatchNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/v1/batch/{batch_id}/dlq", response_model=list[BatchItemResponse], tags=["batch"])
    async def get_batch_dlq(batch_id: str) -> list[BatchItemResponse]:
        try:
            return batch_manager.get_dead_letters(batch_id)
        except BatchNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post(
        "/v1/batch/{batch_id}/dlq/requeue",
        response_model=BatchRequeueResponse,
        tags=["batch"],
    )
    async def requeue_batch_dlq(
        batch_id: str,
        wait: bool = Query(default=False, description="Replay dead-letter items synchronously."),
    ) -> BatchRequeueResponse:
        try:
            result = batch_manager.requeue_dead_letters(batch_id)
        except BatchNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        if result.requeued_items > 0:
            if wait:
                detail = await batch_manager.process_batch(batch_id)
                return BatchRequeueResponse(
                    batch_id=batch_id,
                    requeued_items=result.requeued_items,
                    status=detail.status,
                )
            batch_manager.schedule_batch(batch_id)
        return result

    return app


app = create_app()
