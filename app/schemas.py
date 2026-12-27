from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

Tier = Literal["cheap", "mid", "frontier"]
Role = Literal["system", "user", "assistant", "tool"]
CacheHitType = Literal["none", "exact", "semantic"]


class ChatMessage(BaseModel):
    role: Role
    content: str = Field(min_length=1)


class ChatCompletionRequest(BaseModel):
    """OpenAI-compatible chat completion request with optional gateway hints."""

    model_config = ConfigDict(extra="allow")

    model: str = "auto"
    messages: list[ChatMessage] = Field(min_length=1)
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    max_tokens: int | None = Field(default=None, ge=1)
    stream: bool = False

    # Optional gateway metadata (ignored by upstream providers)
    tier_override: Tier | None = None
    request_tag: str | None = None
    bypass_cache: bool = False


class ChatChoiceMessage(BaseModel):
    role: Literal["assistant"] = "assistant"
    content: str


class ChatChoice(BaseModel):
    index: int = 0
    message: ChatChoiceMessage
    finish_reason: str = "stop"


class Usage(BaseModel):
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


class GatewayMetadata(BaseModel):
    """Routing, reliability, and cost-savings metadata attached to responses."""

    request_id: str
    provider_mode: Literal["dry_run", "live"]
    routed_tier: Tier
    requested_model: str
    served_model: str
    baseline_model: str
    complexity_score: float
    routing_reason: str
    attempts: int
    fallback_used: bool
    latency_ms: float
    estimated_cost_usd: float
    baseline_cost_usd: float
    savings_usd: float
    savings_pct: float
    cache_hit: bool = False
    cache_hit_type: CacheHitType = "none"
    cache_similarity: float | None = None
    prompt_cache_hit: bool = False
    cached_prefix_tokens: int = 0


class ChatCompletionResponse(BaseModel):
    id: str
    object: Literal["chat.completion"] = "chat.completion"
    created: int
    model: str
    choices: list[ChatChoice]
    usage: Usage
    gateway: GatewayMetadata


class TierBreakdown(BaseModel):
    tier: str
    requests: int
    avg_latency_ms: float
    total_cost_usd: float
    share_pct: float


class MetricsSummary(BaseModel):
    total_requests: int
    error_requests: int
    cache_hits: int
    exact_cache_hits: int
    semantic_cache_hits: int
    cache_hit_rate_pct: float
    prompt_cache_hits: int
    prompt_cache_hit_rate_pct: float
    total_cached_prefix_tokens: int
    fallback_count: int
    fallback_rate_pct: float
    total_cost_usd: float
    baseline_cost_usd: float
    total_savings_usd: float
    savings_pct: float
    avg_latency_ms: float
    p95_latency_ms: float
    tier_breakdown: list[TierBreakdown]


class RequestLogEntry(BaseModel):
    request_id: str
    created_at: str
    provider_mode: str
    requested_model: str
    routed_tier: str
    served_model: str
    complexity_score: float
    routing_reason: str
    prompt_tokens: int
    completion_tokens: int
    estimated_cost_usd: float
    baseline_cost_usd: float
    savings_usd: float
    latency_ms: float
    attempts: int
    fallback_used: bool
    cache_hit: bool
    cache_hit_type: str = "none"
    cache_similarity: float | None = None
    prompt_cache_hit: bool = False
    cached_prefix_tokens: int = 0
    status: str
    error_message: str | None = None
    request_tag: str | None = None


class CacheStatsResponse(BaseModel):
    enabled: bool
    entries: int
    expired_entries: int
    total_hits: int
    exact_hits: int
    semantic_hits: int
    similarity_threshold: float
    ttl_seconds: int
    max_entries: int
    embedding_mode: str


class CacheClearResponse(BaseModel):
    cleared_entries: int


BatchStatus = Literal["queued", "processing", "completed", "completed_with_errors", "failed"]
BatchItemStatus = Literal["pending", "completed", "dead_letter"]


class BatchItemInput(BaseModel):
    custom_id: str = Field(min_length=1, max_length=128)
    request: ChatCompletionRequest


class BatchCreateRequest(BaseModel):
    items: list[BatchItemInput] = Field(min_length=1, max_length=500)
    idempotency_key: str | None = Field(default=None, max_length=128)
    description: str | None = Field(default=None, max_length=256)


class BatchItemResponse(BaseModel):
    item_id: int
    custom_id: str
    status: BatchItemStatus
    attempts: int
    routed_tier: str | None = None
    served_model: str | None = None
    cache_hit: bool = False
    estimated_cost_usd: float = 0.0
    baseline_cost_usd: float = 0.0
    savings_usd: float = 0.0
    response_content: str | None = None
    error_message: str | None = None
    updated_at: str


class BatchSummaryResponse(BaseModel):
    batch_id: str
    idempotency_key: str | None = None
    description: str | None = None
    status: BatchStatus
    total_items: int
    completed_items: int
    dead_letter_items: int
    pending_items: int
    total_cost_usd: float
    baseline_cost_usd: float
    total_savings_usd: float
    created_at: str
    updated_at: str
    completed_at: str | None = None


class BatchDetailResponse(BatchSummaryResponse):
    items: list[BatchItemResponse]


class BatchRequeueResponse(BaseModel):
    batch_id: str
    requeued_items: int
    status: BatchStatus


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    provider_mode: Literal["dry_run", "live"]
    models: dict[str, Any]
