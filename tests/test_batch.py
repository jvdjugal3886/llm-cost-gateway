from pathlib import Path

from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.providers import DryRunProvider, LLMProvider, ProviderError, ProviderResult
from app.schemas import ChatCompletionRequest, ChatMessage, Tier


class _FlakyBatchProvider(LLMProvider):
    """Fails items containing 'FAIL_ONCE' on the first batch run, then succeeds on replay."""

    def __init__(self) -> None:
        self.fail_enabled = True

    async def generate(
        self,
        request: ChatCompletionRequest,
        *,
        model: str,
        tier: Tier,
    ) -> ProviderResult:
        text = " ".join(m.content for m in request.messages)
        if self.fail_enabled and "FAIL_ONCE" in text:
            raise ProviderError("simulated upstream outage", retryable=False, status_code=503)
        return ProviderResult(
            content=f"ok: {text}",
            model=model,
            tier=tier,
            prompt_tokens=20,
            completion_tokens=15,
        )


def test_batch_idempotency_dlq_isolation_and_requeue(tmp_path: Path) -> None:
    provider = _FlakyBatchProvider()
    settings = Settings(
        provider_mode="dry_run",
        db_path=str(tmp_path / "batch.db"),
        retry_base_seconds=0.0,
        batch_max_concurrency=2,
    )
    client = TestClient(create_app(settings=settings, provider=provider))

    payload = {
        "idempotency_key": "nightly-run-2026-12-28",
        "description": "Mixed batch with one transient failure",
        "items": [
            {
                "custom_id": "item-1",
                "request": {
                    "model": "auto",
                    "messages": [{"role": "user", "content": "Classify sentiment: Great product!"}],
                },
            },
            {
                "custom_id": "item-2",
                "request": {
                    "model": "auto",
                    "messages": [{"role": "user", "content": "FAIL_ONCE process this item"}],
                },
            },
        ],
    }

    first = client.post("/v1/batch?wait=true", json=payload)
    assert first.status_code == 200
    body = first.json()
    batch_id = body["batch_id"]
    assert body["status"] == "completed_with_errors"
    assert body["completed_items"] == 1
    assert body["dead_letter_items"] == 1

    # Duplicate submission with same idempotency key returns the same batch
    duplicate = client.post("/v1/batch?wait=true", json=payload)
    assert duplicate.status_code == 200
    assert duplicate.json()["batch_id"] == batch_id

    # Inspect DLQ
    dlq = client.get(f"/v1/batch/{batch_id}/dlq")
    assert dlq.status_code == 200
    dlq_items = dlq.json()
    assert len(dlq_items) == 1
    assert dlq_items[0]["custom_id"] == "item-2"
    assert dlq_items[0]["status"] == "dead_letter"

    # Heal upstream and replay DLQ
    provider.fail_enabled = False
    requeued = client.post(f"/v1/batch/{batch_id}/dlq/requeue?wait=true")
    assert requeued.status_code == 200
    assert requeued.json()["requeued_items"] == 1
    assert requeued.json()["status"] == "completed"

    detail = client.get(f"/v1/batch/{batch_id}").json()
    assert detail["completed_items"] == 2
    assert detail["dead_letter_items"] == 0
    assert detail["total_savings_usd"] > 0

    batches = client.get("/v1/batch").json()
    assert len(batches) == 1


def test_dashboard_and_root_routes(tmp_path: Path) -> None:
    settings = Settings(
        provider_mode="dry_run",
        db_path=str(tmp_path / "dash.db"),
        retry_base_seconds=0.0,
    )
    client = TestClient(create_app(settings=settings, provider=DryRunProvider(simulate_latency=False)))

    root = client.get("/")
    assert root.status_code == 200
    assert root.json()["dashboard"] == "/dashboard"

    dash = client.get("/dashboard")
    assert dash.status_code == 200
    assert "text/html" in dash.headers["content-type"]
    assert "Smart LLM Cost" in dash.text
    assert "/v1/metrics" in dash.text


def test_batch_not_found_returns_404(tmp_path: Path) -> None:
    settings = Settings(
        provider_mode="dry_run",
        db_path=str(tmp_path / "batch404.db"),
    )
    client = TestClient(create_app(settings=settings, provider=DryRunProvider(simulate_latency=False)))
    assert client.get("/v1/batch/batch_missing").status_code == 404
    assert client.get("/v1/batch/batch_missing/dlq").status_code == 404
    assert client.post("/v1/batch/batch_missing/dlq/requeue").status_code == 404
