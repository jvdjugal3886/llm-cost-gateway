from pathlib import Path

from app.telemetry import TelemetryStore


def test_metrics_aggregation_and_baseline_savings(tmp_path: Path) -> None:
    store = TelemetryStore(str(tmp_path / "telemetry.db"))

    store.record_request(
        request_id="req_1",
        provider_mode="dry_run",
        requested_model="auto",
        routed_tier="cheap",
        served_model="google/gemini-2.5-flash-lite",
        complexity_score=0.1,
        routing_reason="simple intent",
        prompt_tokens=100,
        completion_tokens=50,
        estimated_cost_usd=0.00003,
        baseline_cost_usd=0.00105,
        savings_usd=0.00102,
        latency_ms=40.0,
        attempts=1,
        fallback_used=False,
        cache_hit=False,
        status="ok",
    )
    store.record_request(
        request_id="req_2",
        provider_mode="dry_run",
        requested_model="auto",
        routed_tier="frontier",
        served_model="anthropic/claude-sonnet-4.5",
        complexity_score=0.9,
        routing_reason="architecture",
        prompt_tokens=200,
        completion_tokens=300,
        estimated_cost_usd=0.0051,
        baseline_cost_usd=0.0051,
        savings_usd=0.0,
        latency_ms=220.0,
        attempts=2,
        fallback_used=True,
        cache_hit=False,
        status="ok",
    )
    store.record_request(
        request_id="req_3",
        provider_mode="dry_run",
        requested_model="auto",
        routed_tier="mid",
        served_model="google/gemini-2.5-flash",
        complexity_score=0.5,
        routing_reason="summary",
        prompt_tokens=0,
        completion_tokens=0,
        estimated_cost_usd=0.0,
        baseline_cost_usd=0.0,
        savings_usd=0.0,
        latency_ms=0.0,
        attempts=3,
        fallback_used=True,
        cache_hit=False,
        status="error",
        error_message="upstream down",
    )

    metrics = store.get_metrics()
    assert metrics.total_requests == 3
    assert metrics.error_requests == 1
    assert metrics.fallback_count == 1
    assert metrics.fallback_rate_pct == 50.0
    assert metrics.total_savings_usd > 0
    assert metrics.avg_latency_ms == 130.0
    assert metrics.p95_latency_ms == 220.0
    assert len(metrics.tier_breakdown) == 2

    recent = store.list_recent_requests(limit=2)
    assert len(recent) == 2
