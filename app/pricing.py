from dataclasses import dataclass

from app.schemas import Tier


@dataclass(frozen=True)
class ModelPrice:
    """USD price per 1,000,000 tokens."""

    input_per_million: float
    output_per_million: float


# Approximate reference rates (USD / 1M tokens) for cost estimation & benchmarking.
# Override or extend as provider pricing changes.
MODEL_PRICING: dict[str, ModelPrice] = {
    "google/gemini-2.5-flash-lite": ModelPrice(input_per_million=0.10, output_per_million=0.40),
    "google/gemini-2.5-flash": ModelPrice(input_per_million=0.30, output_per_million=2.50),
    "anthropic/claude-sonnet-4.5": ModelPrice(input_per_million=3.00, output_per_million=15.00),
    "openai/gpt-4o-mini": ModelPrice(input_per_million=0.15, output_per_million=0.60),
    "openai/gpt-4o": ModelPrice(input_per_million=2.50, output_per_million=10.00),
    "deepseek/deepseek-chat": ModelPrice(input_per_million=0.27, output_per_million=1.10),
    "meta-llama/llama-3.3-70b-instruct": ModelPrice(input_per_million=0.12, output_per_million=0.30),
}

DEFAULT_TIER_PRICING: dict[Tier, ModelPrice] = {
    "cheap": ModelPrice(input_per_million=0.10, output_per_million=0.40),
    "mid": ModelPrice(input_per_million=0.30, output_per_million=2.50),
    "frontier": ModelPrice(input_per_million=3.00, output_per_million=15.00),
}


def get_model_price(model: str, tier: Tier = "mid") -> ModelPrice:
    return MODEL_PRICING.get(model, DEFAULT_TIER_PRICING[tier])


def calculate_cost_usd(
    model: str,
    prompt_tokens: int,
    completion_tokens: int,
    tier: Tier = "mid",
    *,
    cached_prefix_tokens: int = 0,
    prefix_discount: float = 0.75,
) -> float:
    price = get_model_price(model, tier)
    safe_prompt = max(prompt_tokens, 0)
    safe_cached = max(0, min(cached_prefix_tokens, safe_prompt))
    uncached_prompt = safe_prompt - safe_cached
    discount = max(0.0, min(1.0, prefix_discount))

    input_cost = (uncached_prompt / 1_000_000) * price.input_per_million
    cached_input_cost = (safe_cached / 1_000_000) * price.input_per_million * (1.0 - discount)
    output_cost = (max(completion_tokens, 0) / 1_000_000) * price.output_per_million
    return round(input_cost + cached_input_cost + output_cost, 8)


def estimate_tokens(text: str) -> int:
    """Fast heuristic (~4 chars/token) used for routing and dry-run simulation."""
    stripped = text.strip()
    if not stripped:
        return 0
    return max(1, (len(stripped) + 3) // 4)
