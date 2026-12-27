import asyncio
from pathlib import Path
import sqlite3
import time

from app.cache import LocalHashingEmbeddingProvider, SemanticCache, cosine_similarity


def test_exact_and_semantic_cache_hits(tmp_path: Path) -> None:
    cache = SemanticCache(
        db_path=str(tmp_path / "cache.db"),
        embedder=LocalHashingEmbeddingProvider(dimensions=256),
        similarity_threshold=0.75,
        ttl_seconds=3600,
    )

    system_prefix = "You are a concise customer support assistant."
    original_query = "user: How do I reset my account password?"

    # Cold miss
    miss = asyncio.run(cache.lookup(system_prefix=system_prefix, user_payload=original_query))
    assert miss.hit is False

    # Populate cache
    asyncio.run(
        cache.store(
            system_prefix=system_prefix,
            user_payload=original_query,
            response_content="Click 'Forgot password' on the sign-in screen.",
            served_model="google/gemini-2.5-flash-lite",
            routed_tier="cheap",
            prompt_tokens=40,
            completion_tokens=15,
        )
    )

    # Exact hit (punctuation/casing normalized)
    exact = asyncio.run(
        cache.lookup(
            system_prefix=system_prefix,
            user_payload="USER: how do I reset my account password",
        )
    )
    assert exact.hit is True
    assert exact.hit_type == "exact"
    assert exact.similarity == 1.0

    # Semantic hit on paraphrased query
    semantic = asyncio.run(
        cache.lookup(
            system_prefix=system_prefix,
            user_payload="user: How can I reset my account password quickly?",
        )
    )
    assert semantic.hit is True
    assert semantic.hit_type == "semantic"
    assert semantic.similarity is not None and semantic.similarity >= 0.75

    # Completely different system prompt must NOT collide
    isolated = asyncio.run(
        cache.lookup(
            system_prefix="You are a SQL database administrator.",
            user_payload=original_query,
        )
    )
    assert isolated.hit is False

    # Unrelated question must miss
    unrelated = asyncio.run(
        cache.lookup(
            system_prefix=system_prefix,
            user_payload="user: Compare PostgreSQL vs MongoDB indexing strategies",
        )
    )
    assert unrelated.hit is False

    stats = cache.stats()
    assert stats.entries == 1
    assert stats.exact_hits == 1
    assert stats.semantic_hits == 1
    assert stats.total_hits == 2


def test_ttl_expiration_and_lru_eviction(tmp_path: Path) -> None:
    db_file = str(tmp_path / "evict.db")
    cache = SemanticCache(
        db_path=db_file,
        embedder=LocalHashingEmbeddingProvider(dimensions=128),
        similarity_threshold=0.95,
        ttl_seconds=60,
        max_entries=2,
    )

    asyncio.run(
        cache.store(
            system_prefix="sys",
            user_payload="user: first query alpha",
            response_content="r1",
            served_model="m",
            routed_tier="cheap",
            prompt_tokens=10,
            completion_tokens=10,
        )
    )
    asyncio.run(
        cache.store(
            system_prefix="sys",
            user_payload="user: second query beta",
            response_content="r2",
            served_model="m",
            routed_tier="cheap",
            prompt_tokens=10,
            completion_tokens=10,
        )
    )
    # Touch first entry so second becomes LRU
    asyncio.run(cache.lookup(system_prefix="sys", user_payload="user: first query alpha"))

    asyncio.run(
        cache.store(
            system_prefix="sys",
            user_payload="user: third query gamma",
            response_content="r3",
            served_model="m",
            routed_tier="cheap",
            prompt_tokens=10,
            completion_tokens=10,
        )
    )
    assert cache.stats().entries == 2
    assert asyncio.run(cache.lookup(system_prefix="sys", user_payload="user: second query beta")).hit is False
    assert asyncio.run(cache.lookup(system_prefix="sys", user_payload="user: first query alpha")).hit is True

    # Force expiration by backdating timestamps
    conn = sqlite3.connect(db_file)
    conn.execute("UPDATE semantic_cache SET created_at_ts = ?", (time.time() - 120,))
    conn.commit()
    conn.close()

    assert cache.stats().expired_entries == 2
    assert asyncio.run(cache.lookup(system_prefix="sys", user_payload="user: first query alpha")).hit is False
    assert cache.clear() == 0


def test_cosine_similarity_handles_zero_vectors() -> None:
    assert cosine_similarity([0.0, 0.0], [1.0, 0.0]) == 0.0
    assert cosine_similarity([1.0, 0.0], [1.0, 0.0]) == 1.0
