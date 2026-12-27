from dataclasses import dataclass
import hashlib
import time

from app.pricing import estimate_tokens
from app.schemas import ChatMessage


@dataclass(frozen=True)
class OptimizedPrompt:
    """Canonicalized prompt ordering designed to maximize provider prefix-cache hits."""

    messages: list[ChatMessage]
    system_prefix: str
    user_payload: str
    prefix_hash: str | None
    prefix_tokens: int
    prompt_cache_hit: bool
    cached_prefix_tokens: int
    cache_control_applied: bool


def _canonicalize_whitespace(text: str) -> str:
    lines = [line.rstrip() for line in text.strip().splitlines()]
    return "\n".join(lines)


class PromptPrefixOptimizer:
    """Places stable system instructions first and tracks repeated prefixes.

    Most LLM providers (Anthropic, OpenAI, Gemini) cache matching input prefixes
    and discount repeated system/instruction tokens by ~50–90%. Reordering system
    messages deterministically ahead of dynamic conversation turns maximizes hit rate.
    """

    def __init__(
        self,
        *,
        enabled: bool = True,
        min_prefix_tokens: int = 32,
        ttl_seconds: int = 300,
    ) -> None:
        self._enabled = enabled
        self._min_prefix_tokens = min_prefix_tokens
        self._ttl_seconds = ttl_seconds
        self._seen_prefixes: dict[str, float] = {}

    def optimize(self, messages: list[ChatMessage]) -> OptimizedPrompt:
        system_messages = [m for m in messages if m.role == "system"]
        dynamic_messages = [m for m in messages if m.role != "system"]

        canonical_system_parts = [_canonicalize_whitespace(m.content) for m in system_messages if m.content.strip()]
        system_prefix = "\n\n".join(canonical_system_parts)

        reordered: list[ChatMessage] = []
        if system_prefix:
            reordered.append(ChatMessage(role="system", content=system_prefix))
        for msg in dynamic_messages:
            reordered.append(ChatMessage(role=msg.role, content=msg.content.strip()))

        user_payload = "\n".join(f"{m.role}: {m.content}" for m in dynamic_messages)
        if not system_prefix:
            return OptimizedPrompt(
                messages=reordered if self._enabled else list(messages),
                system_prefix="",
                user_payload=user_payload,
                prefix_hash=None,
                prefix_tokens=0,
                prompt_cache_hit=False,
                cached_prefix_tokens=0,
                cache_control_applied=False,
            )

        prefix_tokens = estimate_tokens(system_prefix)
        prefix_hash = hashlib.sha256(system_prefix.encode("utf-8")).hexdigest()[:24]
        cache_control_applied = self._enabled and prefix_tokens >= self._min_prefix_tokens

        now = time.monotonic()
        self._evict_expired(now)

        prompt_cache_hit = False
        cached_prefix_tokens = 0
        if cache_control_applied:
            last_seen = self._seen_prefixes.get(prefix_hash)
            if last_seen is not None and (now - last_seen) <= self._ttl_seconds:
                prompt_cache_hit = True
                cached_prefix_tokens = prefix_tokens
            self._seen_prefixes[prefix_hash] = now

        return OptimizedPrompt(
            messages=reordered if self._enabled else list(messages),
            system_prefix=system_prefix,
            user_payload=user_payload,
            prefix_hash=prefix_hash,
            prefix_tokens=prefix_tokens,
            prompt_cache_hit=prompt_cache_hit,
            cached_prefix_tokens=cached_prefix_tokens,
            cache_control_applied=cache_control_applied,
        )

    def reset(self) -> None:
        self._seen_prefixes.clear()

    def _evict_expired(self, now: float) -> None:
        expired = [k for k, seen_at in self._seen_prefixes.items() if (now - seen_at) > self._ttl_seconds]
        for key in expired:
            del self._seen_prefixes[key]
