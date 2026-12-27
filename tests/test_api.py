from pathlib import Path

from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.providers import DryRunProvider


def _client(tmp_path: Path) -> TestClient:
    settings = Settings(
        provider_mode="dry_run",
        db_path=str(tmp_path / "api_test.db"),
        retry_base_seconds=0.0,
    )
    app = create_app(settings=settings, provider=DryRunProvider(simulate_latency=False))
    return TestClient(app)


def test_health_endpoint(tmp_path: Path) -> None:
    client = _client(tmp_path)
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["provider_mode"] == "dry_run"
    assert set(body["models"].keys()) == {"cheap", "mid", "frontier"}


def test_chat_completions_routes_and_logs_metrics(tmp_path: Path) -> None:
    client = _client(tmp_path)

    simple = client.post(
        "/v1/chat/completions",
        json={
            "model": "auto",
            "messages": [{"role": "user", "content": "Classify sentiment: Great service!"}],
            "request_tag": "smoke-simple",
        },
    )
    assert simple.status_code == 200
    simple_body = simple.json()
    assert simple_body["object"] == "chat.completion"
    assert simple_body["gateway"]["routed_tier"] == "cheap"
    assert simple_body["gateway"]["savings_usd"] > 0

    hard = client.post(
        "/v1/chat/completions",
        json={
            "model": "auto",
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "Architect a distributed retry pipeline with deadlock recovery.\n"
                        "```python\ndef handle(): pass\n```"
                    ),
                }
            ],
        },
    )
    assert hard.status_code == 200
    assert hard.json()["gateway"]["routed_tier"] == "frontier"

    metrics = client.get("/v1/metrics")
    assert metrics.status_code == 200
    summary = metrics.json()
    assert summary["total_requests"] == 2
    assert summary["error_requests"] == 0
    assert summary["savings_pct"] > 0

    recent = client.get("/v1/requests?limit=5")
    assert recent.status_code == 200
    assert len(recent.json()) == 2


def test_stream_mode_rejected_in_milestone_1(tmp_path: Path) -> None:
    client = _client(tmp_path)
    resp = client.post(
        "/v1/chat/completions",
        json={
            "model": "auto",
            "stream": True,
            "messages": [{"role": "user", "content": "Hi"}],
        },
    )
    assert resp.status_code == 400


def test_semantic_cache_and_prompt_prefix_cache_endpoints(tmp_path: Path) -> None:
    settings = Settings(
        provider_mode="dry_run",
        db_path=str(tmp_path / "cache_api.db"),
        retry_base_seconds=0.0,
        cache_similarity_threshold=0.75,
        prompt_cache_min_tokens=16,
    )
    client = TestClient(create_app(settings=settings, provider=DryRunProvider(simulate_latency=False)))

    system_prompt = (
        "You are a concise technical assistant specializing in cloud infrastructure, "
        "API design, distributed reliability patterns, and SQL performance optimization."
    )

    # First call: cold miss on both semantic & prompt-prefix cache
    first = client.post(
        "/v1/chat/completions",
        json={
            "model": "auto",
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": "How do I reset my account password?"},
            ],
        },
    )
    assert first.status_code == 200
    assert first.json()["gateway"]["cache_hit"] is False
    assert first.json()["gateway"]["prompt_cache_hit"] is False

    # Identical call -> exact semantic cache hit ($0 cost, 100% savings, 0 attempts)
    exact = client.post(
        "/v1/chat/completions",
        json={
            "model": "auto",
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": "how do I reset my account password"},
            ],
        },
    )
    assert exact.status_code == 200
    exact_gw = exact.json()["gateway"]
    assert exact_gw["cache_hit"] is True
    assert exact_gw["cache_hit_type"] == "exact"
    assert exact_gw["estimated_cost_usd"] == 0.0
    assert exact_gw["savings_pct"] == 100.0
    assert exact_gw["attempts"] == 0

    # Paraphrased call -> semantic cache hit
    semantic = client.post(
        "/v1/chat/completions",
        json={
            "model": "auto",
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": "How can I reset my account password quickly?"},
            ],
        },
    )
    assert semantic.status_code == 200
    assert semantic.json()["gateway"]["cache_hit"] is True
    assert semantic.json()["gateway"]["cache_hit_type"] == "semantic"

    # Different query with same long system prompt -> semantic miss, prompt-prefix cache HIT
    prefix_reuse = client.post(
        "/v1/chat/completions",
        json={
            "model": "auto",
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": "Summarize MongoDB compound index trade-offs."},
            ],
        },
    )
    assert prefix_reuse.status_code == 200
    prefix_gw = prefix_reuse.json()["gateway"]
    assert prefix_gw["cache_hit"] is False
    assert prefix_gw["prompt_cache_hit"] is True
    assert prefix_gw["cached_prefix_tokens"] > 0

    # bypass_cache=True skips semantic cache even for identical query
    bypassed = client.post(
        "/v1/chat/completions",
        json={
            "model": "auto",
            "bypass_cache": True,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": "How do I reset my account password?"},
            ],
        },
    )
    assert bypassed.status_code == 200
    assert bypassed.json()["gateway"]["cache_hit"] is False

    # High temperature skips caching
    creative = client.post(
        "/v1/chat/completions",
        json={
            "model": "auto",
            "temperature": 1.2,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": "How do I reset my account password?"},
            ],
        },
    )
    assert creative.status_code == 200
    assert creative.json()["gateway"]["cache_hit"] is False

    # Verify metrics & cache endpoints
    metrics = client.get("/v1/metrics").json()
    assert metrics["exact_cache_hits"] == 1
    assert metrics["semantic_cache_hits"] == 1
    assert metrics["prompt_cache_hits"] == 3
    assert metrics["total_cached_prefix_tokens"] > 0

    cache_stats = client.get("/v1/cache/stats").json()
    assert cache_stats["entries"] == 2
    assert cache_stats["exact_hits"] == 1
    assert cache_stats["semantic_hits"] == 1

    cleared = client.delete("/v1/cache").json()
    assert cleared["cleared_entries"] == 2
    assert client.get("/v1/cache/stats").json()["entries"] == 0
