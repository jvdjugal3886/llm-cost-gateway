from abc import ABC, abstractmethod
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import sqlite3
from typing import Iterator, Literal

import httpx

from app.config import Settings

CacheHitType = Literal["none", "exact", "semantic"]

_WORD_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "the",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "of",
        "to",
        "in",
        "on",
        "at",
        "for",
        "with",
        "and",
        "or",
        "by",
        "it",
        "this",
        "that",
        "these",
        "those",
        "me",
        "my",
        "you",
        "your",
        "can",
        "could",
        "please",
    }
)


def normalize_text(text: str) -> str:
    """Lowercase, strip punctuation noise, and collapse whitespace."""
    return " ".join(_WORD_RE.findall(text.lower()))


def compute_exact_key(system_prefix: str, user_payload: str) -> str:
    digest = hashlib.sha256()
    digest.update(normalize_text(system_prefix).encode("utf-8"))
    digest.update(b"\x1f")
    digest.update(normalize_text(user_payload).encode("utf-8"))
    return digest.hexdigest()


def compute_prefix_hash(system_prefix: str) -> str:
    return hashlib.sha256(normalize_text(system_prefix).encode("utf-8")).hexdigest()[:24]


def cosine_similarity(a: list[float], b: list[float]) -> float:
    if len(a) != len(b) or not a:
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return max(-1.0, min(1.0, dot / (norm_a * norm_b)))


class EmbeddingProvider(ABC):
    @abstractmethod
    async def embed(self, text: str) -> list[float]:
        """Return a normalized dense vector for semantic similarity search."""


class LocalHashingEmbeddingProvider(EmbeddingProvider):
    """Fast, zero-dependency feature-hashing embedder for offline/local semantic caching.

    Combines stemmed-like content tokens, word bigrams, and character trigrams into a
    fixed-dimension L2-normalized vector so paraphrases and minor wording changes
    score high cosine similarity without external API calls or model downloads.
    """

    def __init__(self, dimensions: int = 256) -> None:
        self._dimensions = dimensions

    async def embed(self, text: str) -> list[float]:
        raw_tokens = _WORD_RE.findall(text.lower())
        tokens = [t for t in raw_tokens if t not in _STOPWORDS] or raw_tokens
        if not tokens:
            return [0.0] * self._dimensions

        features: Counter[tuple[str, str]] = Counter()
        for tok in tokens:
            features[("w", tok)] += 2
            # Light prefix stemming helps match singular/plural & verb variants
            if len(tok) >= 5:
                features[("s", tok[:5])] += 1
        for i in range(len(tokens) - 1):
            features[("bg", f"{tokens[i]}_{tokens[i + 1]}")] += 2

        joined = " ".join(tokens)
        if len(joined) >= 3:
            for i in range(len(joined) - 2):
                features[("c3", joined[i : i + 3])] += 1

        vec = [0.0] * self._dimensions
        for (kind, value), weight in features.items():
            h = hashlib.blake2b(f"{kind}:{value}".encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(h[:4], "big") % self._dimensions
            sign = 1.0 if (h[4] & 1) == 0 else -1.0
            vec[idx] += sign * float(weight)

        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0.0:
            vec = [round(v / norm, 6) for v in vec]
        return vec


class OpenAICompatibleEmbeddingProvider(EmbeddingProvider):
    """Calls any OpenAI-compatible /embeddings endpoint (OpenRouter, OpenAI, Ollama)."""

    def __init__(self, settings: Settings, client: httpx.AsyncClient | None = None) -> None:
        self._settings = settings
        self._external_client = client

    async def embed(self, text: str) -> list[float]:
        url = f"{self._settings.api_base_url.rstrip('/')}/embeddings"
        headers = {"Content-Type": "application/json"}
        if self._settings.api_key:
            headers["Authorization"] = f"Bearer {self._settings.api_key}"

        payload = {"model": self._settings.embedding_model, "input": text}
        if self._external_client is not None:
            resp = await self._external_client.post(url, headers=headers, json=payload)
        else:
            async with httpx.AsyncClient(timeout=self._settings.timeout_seconds) as client:
                resp = await client.post(url, headers=headers, json=payload)
        resp.raise_for_status()
        data = resp.json()
        return [float(x) for x in data["data"][0]["embedding"]]


@dataclass(frozen=True)
class CacheLookupResult:
    hit: bool
    hit_type: CacheHitType
    similarity: float | None
    content: str | None = None
    served_model: str | None = None
    routed_tier: str | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cache_key: str | None = None


@dataclass(frozen=True)
class CacheStats:
    enabled: bool
    entries: int
    expired_entries: int
    total_hits: int
    exact_hits: int
    semantic_hits: int
    similarity_threshold: float
    ttl_seconds: int
    max_entries: int
    embedding_mode: str


class SemanticCache:
    """SQLite-backed two-stage cache: O(1) exact match + cosine-similarity match."""

    def __init__(
        self,
        *,
        db_path: str,
        embedder: EmbeddingProvider,
        enabled: bool = True,
        similarity_threshold: float = 0.85,
        ttl_seconds: int = 3600,
        max_entries: int = 1000,
        embedding_mode: str = "local",
    ) -> None:
        self._db_path = db_path
        self._embedder = embedder
        self._enabled = enabled
        self._similarity_threshold = similarity_threshold
        self._ttl_seconds = ttl_seconds
        self._max_entries = max_entries
        self._embedding_mode = embedding_mode
        self._exact_hits = 0
        self._semantic_hits = 0

        parent = Path(db_path).parent
        if str(parent) not in ("", "."):
            parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self._db_path, timeout=10.0)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS semantic_cache (
                    cache_key TEXT PRIMARY KEY,
                    prefix_hash TEXT NOT NULL,
                    normalized_query TEXT NOT NULL,
                    embedding_json TEXT NOT NULL,
                    response_content TEXT NOT NULL,
                    served_model TEXT NOT NULL,
                    routed_tier TEXT NOT NULL,
                    prompt_tokens INTEGER NOT NULL,
                    completion_tokens INTEGER NOT NULL,
                    created_at_ts REAL NOT NULL,
                    last_accessed_ts REAL NOT NULL,
                    hit_count INTEGER NOT NULL DEFAULT 0
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_semantic_cache_prefix ON semantic_cache(prefix_hash)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_semantic_cache_created ON semantic_cache(created_at_ts DESC)"
            )

    def _now_ts(self) -> float:
        return datetime.now(timezone.utc).timestamp()

    def _purge_expired(self, conn: sqlite3.Connection, now_ts: float) -> None:
        cutoff = now_ts - self._ttl_seconds
        conn.execute("DELETE FROM semantic_cache WHERE created_at_ts < ?", (cutoff,))

    async def lookup(self, *, system_prefix: str, user_payload: str) -> CacheLookupResult:
        if not self._enabled:
            return CacheLookupResult(hit=False, hit_type="none", similarity=None)

        now_ts = self._now_ts()
        exact_key = compute_exact_key(system_prefix, user_payload)
        prefix_hash = compute_prefix_hash(system_prefix)

        with self._connect() as conn:
            self._purge_expired(conn, now_ts)
            exact_row = conn.execute(
                "SELECT * FROM semantic_cache WHERE cache_key = ?",
                (exact_key,),
            ).fetchone()
            if exact_row is not None:
                conn.execute(
                    "UPDATE semantic_cache SET hit_count = hit_count + 1, last_accessed_ts = ? WHERE cache_key = ?",
                    (now_ts, exact_key),
                )
                self._exact_hits += 1
                return CacheLookupResult(
                    hit=True,
                    hit_type="exact",
                    similarity=1.0,
                    content=str(exact_row["response_content"]),
                    served_model=str(exact_row["served_model"]),
                    routed_tier=str(exact_row["routed_tier"]),
                    prompt_tokens=int(exact_row["prompt_tokens"]),
                    completion_tokens=int(exact_row["completion_tokens"]),
                    cache_key=exact_key,
                )

            candidates = conn.execute(
                "SELECT * FROM semantic_cache WHERE prefix_hash = ? ORDER BY last_accessed_ts DESC LIMIT 200",
                (prefix_hash,),
            ).fetchall()

        if not candidates:
            return CacheLookupResult(hit=False, hit_type="none", similarity=None)

        query_vec = await self._embedder.embed(user_payload)
        best_row: sqlite3.Row | None = None
        best_sim = -1.0

        for row in candidates:
            candidate_vec = json.loads(row["embedding_json"])
            sim = cosine_similarity(query_vec, candidate_vec)
            if sim > best_sim:
                best_sim = sim
                best_row = row

        if best_row is not None and best_sim >= self._similarity_threshold:
            matched_key = str(best_row["cache_key"])
            with self._connect() as conn:
                conn.execute(
                    "UPDATE semantic_cache SET hit_count = hit_count + 1, last_accessed_ts = ? WHERE cache_key = ?",
                    (now_ts, matched_key),
                )
            self._semantic_hits += 1
            return CacheLookupResult(
                hit=True,
                hit_type="semantic",
                similarity=round(best_sim, 4),
                content=str(best_row["response_content"]),
                served_model=str(best_row["served_model"]),
                routed_tier=str(best_row["routed_tier"]),
                prompt_tokens=int(best_row["prompt_tokens"]),
                completion_tokens=int(best_row["completion_tokens"]),
                cache_key=matched_key,
            )

        return CacheLookupResult(
            hit=False,
            hit_type="none",
            similarity=round(best_sim, 4) if best_sim >= 0 else None,
        )

    async def store(
        self,
        *,
        system_prefix: str,
        user_payload: str,
        response_content: str,
        served_model: str,
        routed_tier: str,
        prompt_tokens: int,
        completion_tokens: int,
    ) -> str | None:
        if not self._enabled:
            return None

        now_ts = self._now_ts()
        exact_key = compute_exact_key(system_prefix, user_payload)
        prefix_hash = compute_prefix_hash(system_prefix)
        embedding = await self._embedder.embed(user_payload)

        with self._connect() as conn:
            self._purge_expired(conn, now_ts)
            conn.execute(
                """
                INSERT INTO semantic_cache (
                    cache_key, prefix_hash, normalized_query, embedding_json,
                    response_content, served_model, routed_tier, prompt_tokens,
                    completion_tokens, created_at_ts, last_accessed_ts, hit_count
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0)
                ON CONFLICT(cache_key) DO UPDATE SET
                    embedding_json = excluded.embedding_json,
                    response_content = excluded.response_content,
                    served_model = excluded.served_model,
                    routed_tier = excluded.routed_tier,
                    prompt_tokens = excluded.prompt_tokens,
                    completion_tokens = excluded.completion_tokens,
                    created_at_ts = excluded.created_at_ts,
                    last_accessed_ts = excluded.last_accessed_ts
                """,
                (
                    exact_key,
                    prefix_hash,
                    normalize_text(user_payload),
                    json.dumps(embedding),
                    response_content,
                    served_model,
                    routed_tier,
                    prompt_tokens,
                    completion_tokens,
                    now_ts,
                    now_ts,
                ),
            )
            # Evict least-recently-used entries if above cap
            count = conn.execute("SELECT COUNT(*) FROM semantic_cache").fetchone()[0]
            if count > self._max_entries:
                excess = count - self._max_entries
                conn.execute(
                    """
                    DELETE FROM semantic_cache
                    WHERE cache_key IN (
                        SELECT cache_key FROM semantic_cache
                        ORDER BY last_accessed_ts ASC
                        LIMIT ?
                    )
                    """,
                    (excess,),
                )
        return exact_key

    def clear(self) -> int:
        with self._connect() as conn:
            cursor = conn.execute("DELETE FROM semantic_cache")
            deleted = cursor.rowcount if cursor.rowcount is not None else 0
        self._exact_hits = 0
        self._semantic_hits = 0
        return deleted

    def stats(self) -> CacheStats:
        now_ts = self._now_ts()
        cutoff = now_ts - self._ttl_seconds
        with self._connect() as conn:
            total_entries = conn.execute("SELECT COUNT(*) FROM semantic_cache").fetchone()[0]
            expired_entries = conn.execute(
                "SELECT COUNT(*) FROM semantic_cache WHERE created_at_ts < ?",
                (cutoff,),
            ).fetchone()[0]
            total_hits = conn.execute(
                "SELECT COALESCE(SUM(hit_count), 0) FROM semantic_cache"
            ).fetchone()[0]

        return CacheStats(
            enabled=self._enabled,
            entries=int(total_entries),
            expired_entries=int(expired_entries),
            total_hits=int(total_hits),
            exact_hits=self._exact_hits,
            semantic_hits=self._semantic_hits,
            similarity_threshold=self._similarity_threshold,
            ttl_seconds=self._ttl_seconds,
            max_entries=self._max_entries,
            embedding_mode=self._embedding_mode,
        )


def create_embedder(settings: Settings) -> EmbeddingProvider:
    if settings.embedding_mode == "live":
        return OpenAICompatibleEmbeddingProvider(settings)
    return LocalHashingEmbeddingProvider(dimensions=256)
