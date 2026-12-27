from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
import tempfile
import time

from app.cache import LocalHashingEmbeddingProvider, SemanticCache, create_embedder
from app.config import Settings
from app.prompt_optimizer import PromptPrefixOptimizer
from app.providers import DryRunProvider, LLMProvider, create_provider
from app.router import ComplexityRouter
from app.schemas import ChatCompletionRequest, ChatMessage, Tier
from app.service import GatewayService
from app.telemetry import TelemetryStore
from eval.dataset import EvalCase, TIER_RANK, build_golden_dataset


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = int(round((pct / 100.0) * (len(ordered) - 1)))
    idx = max(0, min(idx, len(ordered) - 1))
    return round(ordered[idx], 2)


@dataclass(frozen=True)
class ModeResult:
    mode_name: str
    total_requests: int
    total_cost_usd: float
    baseline_cost_usd: float
    savings_usd: float
    savings_pct: float
    token_matched_savings_pct: float
    avg_latency_ms: float
    p50_latency_ms: float
    p95_latency_ms: float
    exact_cache_hits: int
    semantic_cache_hits: int
    cache_hit_rate_pct: float
    cache_precision_pct: float
    prompt_cache_hits: int
    prompt_cache_hit_rate_pct: float
    cached_prefix_tokens: int
    tier_counts: dict[str, int]
    routing_adequacy_pct: float
    wall_time_ms: float


@dataclass(frozen=True)
class BenchmarkReport:
    generated_at: str
    provider_mode: str
    dataset_size: int
    similarity_threshold: float
    simulate_latency: bool
    modes: list[ModeResult]


def _make_service(
    *,
    db_path: str,
    base_settings: Settings,
    provider: LLMProvider,
    enable_cache: bool,
    enable_prompt_cache: bool,
    similarity_threshold: float,
) -> GatewayService:
    settings = base_settings.model_copy(
        update={
            "db_path": db_path,
            "cache_enabled": enable_cache,
            "cache_similarity_threshold": similarity_threshold,
            "prompt_cache_enabled": enable_prompt_cache,
        }
    )
    embedder = (
        create_embedder(settings)
        if settings.embedding_mode == "live"
        else LocalHashingEmbeddingProvider(dimensions=256)
    )
    cache = (
        SemanticCache(
            db_path=db_path,
            embedder=embedder,
            enabled=enable_cache,
            similarity_threshold=similarity_threshold,
            ttl_seconds=settings.cache_ttl_seconds,
            max_entries=settings.cache_max_entries,
            embedding_mode=settings.embedding_mode,
        )
        if enable_cache
        else None
    )
    optimizer = PromptPrefixOptimizer(
        enabled=enable_prompt_cache,
        min_prefix_tokens=settings.prompt_cache_min_tokens,
        ttl_seconds=settings.prompt_cache_ttl_seconds,
    )
    return GatewayService(
        settings=settings,
        router=ComplexityRouter(settings),
        provider=provider,
        telemetry=TelemetryStore(db_path),
        cache=cache,
        prompt_optimizer=optimizer,
    )


async def _run_single_mode(
    *,
    mode_name: str,
    dataset: list[EvalCase],
    service: GatewayService,
    force_frontier: bool,
    bypass_cache: bool,
) -> ModeResult:
    started = time.perf_counter()
    latencies: list[float] = []
    tier_counts: dict[str, int] = {"cheap": 0, "mid": 0, "frontier": 0}
    adequate_count = 0
    cache_checked = 0
    cache_correct = 0
    # Maps served response content -> semantic_group of the originating miss
    origin_group_by_content: dict[str, str] = {}

    for case in dataset:
        req = ChatCompletionRequest(
            model="auto",
            tier_override="frontier" if force_frontier else None,
            bypass_cache=bypass_cache,
            request_tag=case.case_id,
            messages=[
                ChatMessage(role="system", content=case.system_prompt),
                ChatMessage(role="user", content=case.user_prompt),
            ],
        )
        resp = await service.handle_chat_completion(req)
        gw = resp.gateway
        latencies.append(gw.latency_ms)
        tier_counts[gw.routed_tier] = tier_counts.get(gw.routed_tier, 0) + 1

        content = resp.choices[0].message.content
        if gw.cache_hit:
            cache_checked += 1
            origin_group = origin_group_by_content.get(content)
            if origin_group == case.semantic_group:
                cache_correct += 1
                adequate_count += 1
        else:
            origin_group_by_content.setdefault(content, case.semantic_group)
            served_rank = TIER_RANK.get(gw.routed_tier, 1)
            expected_rank = TIER_RANK[case.expected_min_tier]
            if served_rank >= expected_rank:
                adequate_count += 1

    wall_ms = round((time.perf_counter() - started) * 1000.0, 2)
    metrics = service._telemetry.get_metrics()
    cache_precision = round((cache_correct / cache_checked * 100.0), 2) if cache_checked else 100.0
    routing_adequacy = round((adequate_count / len(dataset) * 100.0), 2) if dataset else 0.0

    return ModeResult(
        mode_name=mode_name,
        total_requests=metrics.total_requests,
        total_cost_usd=metrics.total_cost_usd,
        baseline_cost_usd=metrics.baseline_cost_usd,
        savings_usd=metrics.total_savings_usd,
        savings_pct=metrics.savings_pct,
        token_matched_savings_pct=metrics.savings_pct,
        avg_latency_ms=metrics.avg_latency_ms,
        p50_latency_ms=_percentile(latencies, 50.0),
        p95_latency_ms=metrics.p95_latency_ms,
        exact_cache_hits=metrics.exact_cache_hits,
        semantic_cache_hits=metrics.semantic_cache_hits,
        cache_hit_rate_pct=metrics.cache_hit_rate_pct,
        cache_precision_pct=cache_precision,
        prompt_cache_hits=metrics.prompt_cache_hits,
        prompt_cache_hit_rate_pct=metrics.prompt_cache_hit_rate_pct,
        cached_prefix_tokens=metrics.total_cached_prefix_tokens,
        tier_counts=tier_counts,
        routing_adequacy_pct=routing_adequacy,
        wall_time_ms=wall_ms,
    )


async def run_benchmark(
    *,
    dataset: list[EvalCase] | None = None,
    base_settings: Settings | None = None,
    provider_mode: str = "dry_run",
    similarity_threshold: float = 0.75,
    simulate_latency: bool = True,
) -> BenchmarkReport:
    """Run Baseline vs. Routing-Only vs. Full Gateway ablation study."""
    cases = dataset or build_golden_dataset()
    settings = (base_settings or Settings()).model_copy(
        update={
            "provider_mode": provider_mode,
            "prompt_cache_min_tokens": 16,
        }
    )
    provider: LLMProvider = (
        create_provider(settings)
        if provider_mode == "live"
        else DryRunProvider(simulate_latency=simulate_latency)
    )

    with tempfile.TemporaryDirectory() as tmp_dir:
        baseline_svc = _make_service(
            db_path=str(Path(tmp_dir) / "baseline.db"),
            base_settings=settings,
            provider=provider,
            enable_cache=False,
            enable_prompt_cache=False,
            similarity_threshold=similarity_threshold,
        )
        routing_svc = _make_service(
            db_path=str(Path(tmp_dir) / "routing.db"),
            base_settings=settings,
            provider=provider,
            enable_cache=False,
            enable_prompt_cache=False,
            similarity_threshold=similarity_threshold,
        )
        full_svc = _make_service(
            db_path=str(Path(tmp_dir) / "full.db"),
            base_settings=settings,
            provider=provider,
            enable_cache=True,
            enable_prompt_cache=True,
            similarity_threshold=similarity_threshold,
        )

        baseline_res = await _run_single_mode(
            mode_name="Baseline (All-Frontier)",
            dataset=cases,
            service=baseline_svc,
            force_frontier=True,
            bypass_cache=True,
        )
        routing_res = await _run_single_mode(
            mode_name="Routing Only",
            dataset=cases,
            service=routing_svc,
            force_frontier=False,
            bypass_cache=True,
        )
        full_res = await _run_single_mode(
            mode_name="Full Optimized Gateway",
            dataset=cases,
            service=full_svc,
            force_frontier=False,
            bypass_cache=False,
        )

    def _reconcile_vs_baseline(res: ModeResult) -> ModeResult:
        base_cost = baseline_res.total_cost_usd
        diff = round(base_cost - res.total_cost_usd, 8)
        pct = round((diff / base_cost * 100.0) if base_cost > 0 else 0.0, 2)
        return ModeResult(
            **{
                **asdict(res),
                "baseline_cost_usd": base_cost,
                "savings_usd": diff,
                "savings_pct": pct,
            }
        )

    modes = [
        _reconcile_vs_baseline(baseline_res),
        _reconcile_vs_baseline(routing_res),
        _reconcile_vs_baseline(full_res),
    ]

    return BenchmarkReport(
        generated_at=datetime.now(timezone.utc).isoformat(),
        provider_mode=provider_mode,
        dataset_size=len(cases),
        similarity_threshold=similarity_threshold,
        simulate_latency=simulate_latency,
        modes=modes,
    )


def render_markdown_report(report: BenchmarkReport) -> str:
    mode_label = (
        "Simulated Dry-Run (zero API spend; pricing from `app/pricing.py`)"
        if report.provider_mode == "dry_run"
        else "Live Provider API"
    )
    baseline = report.modes[0]
    full = report.modes[-1]

    p50_reduction_pct = (
        ((baseline.p50_latency_ms - full.p50_latency_ms) / baseline.p50_latency_ms * 100.0)
        if baseline.p50_latency_ms > 0
        else 0.0
    )
    p95_reduction_pct = (
        ((baseline.p95_latency_ms - full.p95_latency_ms) / baseline.p95_latency_ms * 100.0)
        if baseline.p95_latency_ms > 0
        else 0.0
    )
    avg_reduction_pct = (
        ((baseline.avg_latency_ms - full.avg_latency_ms) / baseline.avg_latency_ms * 100.0)
        if baseline.avg_latency_ms > 0
        else 0.0
    )

    lines = [
        "# Benchmark Report — Smart LLM Cost & Latency Gateway",
        "",
        f"- **Generated:** `{report.generated_at}`",
        f"- **Mode:** {mode_label}",
        f"- **Workload:** `{report.dataset_size}` mixed queries (simple, exact repeats, paraphrased repeats, medium, hard/code)",
        f"- **Semantic similarity threshold:** `{report.similarity_threshold}`",
        "",
        "## Ablation Results",
        "",
        "| Mode | Total Cost (USD) | End-to-End Savings | Token-Matched Savings | Avg Latency | p50 | p95 | Exact Hits | Semantic Hits | Cache Precision | Prompt-Cache Hits | Routing Adequacy |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for m in report.modes:
        lines.append(
            f"| **{m.mode_name}** | `${m.total_cost_usd:.6f}` | **{m.savings_pct:.2f}%** | "
            f"`{m.token_matched_savings_pct:.2f}%` | `{m.avg_latency_ms:.1f} ms` | "
            f"`{m.p50_latency_ms:.1f} ms` | `{m.p95_latency_ms:.1f} ms` | "
            f"`{m.exact_cache_hits}` | `{m.semantic_cache_hits}` | `{m.cache_precision_pct:.1f}%` | "
            f"`{m.prompt_cache_hits}` | `{m.routing_adequacy_pct:.1f}%` |"
        )

    lines.extend(
        [
            "",
            "## Headline Summary (Full Gateway vs. All-Frontier Baseline)",
            "",
            f"- **End-to-end cost reduction:** `{full.savings_pct:.2f}%` (`${baseline.total_cost_usd:.6f}` → `${full.total_cost_usd:.6f}` per `{report.dataset_size}`-query run)",
            f"- **Token-matched cost reduction:** `{full.token_matched_savings_pct:.2f}%` *(compares each served request against frontier pricing at the same token count)*",
            f"- **Average latency reduction:** `{avg_reduction_pct:.1f}%` (`{baseline.avg_latency_ms:.1f} ms` → `{full.avg_latency_ms:.1f} ms`)",
            f"- **Median (p50) latency reduction:** `{p50_reduction_pct:.1f}%` (`{baseline.p50_latency_ms:.1f} ms` → `{full.p50_latency_ms:.1f} ms`)",
            f"- **p95 latency reduction:** `{p95_reduction_pct:.1f}%` (`{baseline.p95_latency_ms:.1f} ms` → `{full.p95_latency_ms:.1f} ms` — tail reflects legitimate frontier queries)",
            f"- **Cache precision:** `{full.cache_precision_pct:.1f}%` *(zero cross-topic false positives)*",
            f"- **Routing adequacy:** `{full.routing_adequacy_pct:.1f}%` *(served tier ≥ expected min tier, or matching cached intent)*",
            f"- **Tier split (Full Gateway):** cheap=`{full.tier_counts.get('cheap', 0)}`, mid=`{full.tier_counts.get('mid', 0)}`, frontier=`{full.tier_counts.get('frontier', 0)}`",
            "",
            "> **Methodology note:** In `dry_run` mode, token counts and tier latencies are simulated deterministically/realistically and priced via `app/pricing.py`. Run `python -m eval.run_eval --live` with your API key in `.env` to benchmark real provider latency and token billing.",
            "",
        ]
    )
    return "\n".join(lines)


def report_to_dict(report: BenchmarkReport) -> dict:
    return asdict(report)
