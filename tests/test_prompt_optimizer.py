from app.prompt_optimizer import PromptPrefixOptimizer
from app.schemas import ChatMessage


def test_reorders_system_messages_first_and_detects_prefix_reuse() -> None:
    optimizer = PromptPrefixOptimizer(enabled=True, min_prefix_tokens=16, ttl_seconds=300)
    long_system = (
        "You are a senior distributed systems engineer reviewing microservice designs. "
        "Always check idempotency, retries with exponential backoff, dead-letter queues, "
        "observability metrics, and security boundaries before recommending changes.   "
    )

    first = optimizer.optimize(
        [
            ChatMessage(role="user", content="Check my Kafka consumer design."),
            ChatMessage(role="system", content=long_system),
        ]
    )
    assert first.messages[0].role == "system"
    assert first.messages[1].role == "user"
    assert first.cache_control_applied is True
    assert first.prompt_cache_hit is False
    assert first.cached_prefix_tokens == 0

    second = optimizer.optimize(
        [
            ChatMessage(role="system", content=long_system.strip()),
            ChatMessage(role="user", content="Now check my SQS retry queue."),
        ]
    )
    assert second.prompt_cache_hit is True
    assert second.cached_prefix_tokens == first.prefix_tokens
    assert second.prefix_hash == first.prefix_hash

    optimizer.reset()
    after_reset = optimizer.optimize(
        [
            ChatMessage(role="system", content=long_system),
            ChatMessage(role="user", content="After cache clear."),
        ]
    )
    assert after_reset.prompt_cache_hit is False


def test_short_prefix_does_not_trigger_prompt_cache_hint() -> None:
    optimizer = PromptPrefixOptimizer(enabled=True, min_prefix_tokens=32, ttl_seconds=300)
    result = optimizer.optimize(
        [
            ChatMessage(role="system", content="Be brief."),
            ChatMessage(role="user", content="Hello"),
        ]
    )
    assert result.cache_control_applied is False
    assert result.prompt_cache_hit is False
