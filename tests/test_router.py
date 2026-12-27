from app.config import Settings
from app.router import ComplexityRouter
from app.schemas import ChatCompletionRequest, ChatMessage


def _router() -> ComplexityRouter:
    return ComplexityRouter(Settings(provider_mode="dry_run", db_path=":memory:"))


def test_routes_simple_query_to_cheap_tier() -> None:
    router = _router()
    req = ChatCompletionRequest(
        messages=[ChatMessage(role="user", content="Classify sentiment: I love this product!")]
    )
    decision = router.route(req)
    assert decision.tier == "cheap"
    assert decision.model == router._settings.model_cheap
    assert decision.fallback_chain[0][0] == "cheap"
    assert decision.fallback_chain[-1][0] == "frontier"


def test_routes_summary_request_to_mid_tier() -> None:
    router = _router()
    req = ChatCompletionRequest(
        messages=[
            ChatMessage(
                role="user",
                content="Summarize this article and list the pros and cons in a table.",
            )
        ]
    )
    decision = router.route(req)
    assert decision.tier == "mid"


def test_routes_architecture_and_code_to_frontier_tier() -> None:
    router = _router()
    req = ChatCompletionRequest(
        messages=[
            ChatMessage(
                role="user",
                content=(
                    "Debug a distributed deadlock and optimize the microservice architecture.\n"
                    "```python\nasync def worker(): pass\n```"
                ),
            )
        ]
    )
    decision = router.route(req)
    assert decision.tier == "frontier"
    assert decision.complexity_score >= 0.65
    assert "code detected" in decision.reason


def test_respects_explicit_tier_override() -> None:
    router = _router()
    req = ChatCompletionRequest(
        tier_override="cheap",
        messages=[ChatMessage(role="user", content="Design a distributed consensus algorithm")],
    )
    decision = router.route(req)
    assert decision.tier == "cheap"
    assert "tier_override" in decision.reason


def test_respects_explicit_model_pinning() -> None:
    router = _router()
    req = ChatCompletionRequest(
        model="openai/gpt-4o-mini",
        messages=[ChatMessage(role="user", content="Hello")],
    )
    decision = router.route(req)
    assert decision.model == "openai/gpt-4o-mini"
    assert decision.tier == "cheap"
    assert decision.fallback_chain[0] == ("cheap", "openai/gpt-4o-mini")
