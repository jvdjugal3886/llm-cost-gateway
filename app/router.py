import re
from dataclasses import dataclass

from app.config import Settings
from app.pricing import estimate_tokens
from app.schemas import ChatCompletionRequest, Tier

# High-complexity signals -> push toward frontier reasoning / coding models
_HARD_KEYWORDS = re.compile(
    r"\b("
    r"architect(?:ure)?|system design|refactor|debug|root cause|race condition|"
    r"deadlock|concurrency|distributed|algorithm|time complexity|big-?o|"
    r"prove|proof|theorem|optimize|trade-?offs?|security audit|vulnerability|"
    r"sql query plan|migration plan|microservice|consensus|terraform|kubernetes|"
    r"step[- ]by[- ]step reasoning|multi-step|implement"
    r")\b",
    re.IGNORECASE,
)

# Medium-complexity signals -> mid-tier models handle these well
_MID_KEYWORDS = re.compile(
    r"\b("
    r"summarize|summary|compare|contrast|draft|rewrite|email|outline|"
    r"explain|analyze|review|extract|json schema|table|pros and cons|translate|"
    r"blog post|documentation|readme|test case"
    r")\b",
    re.IGNORECASE,
)

# Simple/low-complexity signals -> cheap fast models excel here
_SIMPLE_KEYWORDS = re.compile(
    r"\b("
    r"classify|sentiment|yes or no|true or false|one word|tag this|"
    r"fix typo|spell check|grammar|define|what is|who is|when was|hello|hi|hey|"
    r"capital of|convert|greeting"
    r")\b",
    re.IGNORECASE,
)

_CODE_BLOCK_RE = re.compile(r"```|\b(def |class |function |SELECT |INSERT |UPDATE |public static)\b")


@dataclass(frozen=True)
class RoutingDecision:
    tier: Tier
    model: str
    complexity_score: float
    reason: str
    fallback_chain: tuple[tuple[Tier, str], ...]


def build_fallback_chain(primary_tier: Tier, settings: Settings) -> tuple[tuple[Tier, str], ...]:
    """Ordered reliability chain starting with the routed tier.

    Cheap/mid failures escalate upward for capability; frontier failures fall back
    downward to preserve availability.
    """
    order_map: dict[Tier, tuple[Tier, ...]] = {
        "cheap": ("cheap", "mid", "frontier"),
        "mid": ("mid", "frontier", "cheap"),
        "frontier": ("frontier", "mid", "cheap"),
    }
    return tuple((tier, settings.model_for_tier(tier)) for tier in order_map[primary_tier])


def _infer_tier_for_model(model: str, settings: Settings) -> Tier:
    if model == settings.model_cheap:
        return "cheap"
    if model == settings.model_frontier:
        return "frontier"
    if model == settings.model_mid:
        return "mid"
    lowered = model.lower()
    if any(token in lowered for token in ("flash-lite", "mini", "nano", "haiku", "8b")):
        return "cheap"
    if any(token in lowered for token in ("opus", "sonnet", "gpt-4o", "o1", "o3", "pro", "r1")):
        if "mini" not in lowered:
            return "frontier"
    return "mid"


class ComplexityRouter:
    """Fast deterministic router (<1 ms) with transparent scoring reasons."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    def route(self, request: ChatCompletionRequest) -> RoutingDecision:
        if request.tier_override is not None:
            tier = request.tier_override
            score = {"cheap": 0.15, "mid": 0.50, "frontier": 0.90}[tier]
            return RoutingDecision(
                tier=tier,
                model=self._settings.model_for_tier(tier),
                complexity_score=score,
                reason=f"Explicit tier_override='{tier}'",
                fallback_chain=build_fallback_chain(tier, self._settings),
            )

        if request.model and request.model.lower() != "auto":
            tier = _infer_tier_for_model(request.model, self._settings)
            chain = ((tier, request.model),) + tuple(
                item for item in build_fallback_chain(tier, self._settings) if item[1] != request.model
            )
            return RoutingDecision(
                tier=tier,
                model=request.model,
                complexity_score={"cheap": 0.15, "mid": 0.50, "frontier": 0.90}[tier],
                reason=f"Explicit model pinned: '{request.model}'",
                fallback_chain=chain,
            )

        combined_text = "\n".join(msg.content for msg in request.messages)
        latest_user_text = next(
            (msg.content for msg in reversed(request.messages) if msg.role == "user"),
            combined_text,
        )
        token_estimate = estimate_tokens(combined_text)
        user_turns = sum(1 for msg in request.messages if msg.role == "user")

        score = 0.25
        reasons: list[str] = []

        if _SIMPLE_KEYWORDS.search(latest_user_text) and token_estimate < 120:
            score -= 0.18
            reasons.append("simple intent")

        hard_matches = len(_HARD_KEYWORDS.findall(latest_user_text))
        if hard_matches > 0:
            boost = min(0.55, 0.30 + (hard_matches - 1) * 0.12)
            score += boost
            reasons.append(f"hard keywords ({hard_matches})")

        mid_matches = len(_MID_KEYWORDS.findall(latest_user_text))
        if mid_matches > 0:
            boost = min(0.30, 0.18 + (mid_matches - 1) * 0.06)
            score += boost
            reasons.append(f"medium task keywords ({mid_matches})")

        if _CODE_BLOCK_RE.search(combined_text):
            score += 0.28
            reasons.append("code detected")

        if token_estimate >= 600:
            score += 0.25
            reasons.append(f"long context (~{token_estimate} tok)")
        elif token_estimate >= 200:
            score += 0.12
            reasons.append(f"moderate context (~{token_estimate} tok)")

        if user_turns >= 4:
            score += 0.12
            reasons.append(f"multi-turn ({user_turns} user turns)")

        score = round(min(1.0, max(0.0, score)), 2)

        if score >= 0.65:
            tier: Tier = "frontier"
        elif score >= 0.35:
            tier = "mid"
        else:
            tier = "cheap"

        reason = ", ".join(reasons) if reasons else "default short query"
        return RoutingDecision(
            tier=tier,
            model=self._settings.model_for_tier(tier),
            complexity_score=score,
            reason=f"score={score:.2f} [{reason}]",
            fallback_chain=build_fallback_chain(tier, self._settings),
        )
