from collections import defaultdict
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
import sqlite3
from typing import Iterator

from app.schemas import MetricsSummary, RequestLogEntry, TierBreakdown


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = int(round((pct / 100.0) * (len(ordered) - 1)))
    index = max(0, min(index, len(ordered) - 1))
    return round(ordered[index], 2)


class TelemetryStore:
    """SQLite telemetry repository for per-request logs and cost-savings rollups."""

    def __init__(self, db_path: str) -> None:
        self._db_path = db_path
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
                CREATE TABLE IF NOT EXISTS request_logs (
                    request_id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    provider_mode TEXT NOT NULL,
                    requested_model TEXT NOT NULL,
                    routed_tier TEXT NOT NULL,
                    served_model TEXT NOT NULL,
                    complexity_score REAL NOT NULL,
                    routing_reason TEXT NOT NULL,
                    prompt_tokens INTEGER NOT NULL,
                    completion_tokens INTEGER NOT NULL,
                    estimated_cost_usd REAL NOT NULL,
                    baseline_cost_usd REAL NOT NULL,
                    savings_usd REAL NOT NULL,
                    latency_ms REAL NOT NULL,
                    attempts INTEGER NOT NULL,
                    fallback_used INTEGER NOT NULL,
                    cache_hit INTEGER NOT NULL,
                    cache_hit_type TEXT NOT NULL DEFAULT 'none',
                    cache_similarity REAL,
                    prompt_cache_hit INTEGER NOT NULL DEFAULT 0,
                    cached_prefix_tokens INTEGER NOT NULL DEFAULT 0,
                    status TEXT NOT NULL,
                    error_message TEXT,
                    request_tag TEXT
                )
                """
            )
            # Safe additive migrations for existing Milestone 1 SQLite databases.
            existing_cols = {
                row["name"] for row in conn.execute("PRAGMA table_info(request_logs)").fetchall()
            }
            migrations = {
                "cache_hit_type": "TEXT NOT NULL DEFAULT 'none'",
                "cache_similarity": "REAL",
                "prompt_cache_hit": "INTEGER NOT NULL DEFAULT 0",
                "cached_prefix_tokens": "INTEGER NOT NULL DEFAULT 0",
            }
            for col_name, col_def in migrations.items():
                if col_name not in existing_cols:
                    conn.execute(f"ALTER TABLE request_logs ADD COLUMN {col_name} {col_def}")
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_request_logs_created_at ON request_logs(created_at DESC)"
            )

    def record_request(
        self,
        *,
        request_id: str,
        provider_mode: str,
        requested_model: str,
        routed_tier: str,
        served_model: str,
        complexity_score: float,
        routing_reason: str,
        prompt_tokens: int,
        completion_tokens: int,
        estimated_cost_usd: float,
        baseline_cost_usd: float,
        savings_usd: float,
        latency_ms: float,
        attempts: int,
        fallback_used: bool,
        cache_hit: bool,
        cache_hit_type: str = "none",
        cache_similarity: float | None = None,
        prompt_cache_hit: bool = False,
        cached_prefix_tokens: int = 0,
        status: str,
        error_message: str | None = None,
        request_tag: str | None = None,
    ) -> None:
        created_at = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO request_logs (
                    request_id, created_at, provider_mode, requested_model,
                    routed_tier, served_model, complexity_score, routing_reason,
                    prompt_tokens, completion_tokens, estimated_cost_usd,
                    baseline_cost_usd, savings_usd, latency_ms, attempts,
                    fallback_used, cache_hit, cache_hit_type, cache_similarity,
                    prompt_cache_hit, cached_prefix_tokens,
                    status, error_message, request_tag
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    request_id,
                    created_at,
                    provider_mode,
                    requested_model,
                    routed_tier,
                    served_model,
                    complexity_score,
                    routing_reason,
                    prompt_tokens,
                    completion_tokens,
                    estimated_cost_usd,
                    baseline_cost_usd,
                    savings_usd,
                    latency_ms,
                    attempts,
                    int(fallback_used),
                    int(cache_hit),
                    cache_hit_type,
                    cache_similarity,
                    int(prompt_cache_hit),
                    int(cached_prefix_tokens),
                    status,
                    error_message,
                    request_tag,
                ),
            )

    def get_metrics(self) -> MetricsSummary:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM request_logs").fetchall()

        total = len(rows)
        if total == 0:
            return MetricsSummary(
                total_requests=0,
                error_requests=0,
                cache_hits=0,
                exact_cache_hits=0,
                semantic_cache_hits=0,
                cache_hit_rate_pct=0.0,
                prompt_cache_hits=0,
                prompt_cache_hit_rate_pct=0.0,
                total_cached_prefix_tokens=0,
                fallback_count=0,
                fallback_rate_pct=0.0,
                total_cost_usd=0.0,
                baseline_cost_usd=0.0,
                total_savings_usd=0.0,
                savings_pct=0.0,
                avg_latency_ms=0.0,
                p95_latency_ms=0.0,
                tier_breakdown=[],
            )

        error_count = sum(1 for r in rows if r["status"] != "ok")
        ok_rows = [r for r in rows if r["status"] == "ok"]
        cache_hits = sum(1 for r in ok_rows if r["cache_hit"])
        exact_cache_hits = sum(1 for r in ok_rows if r["cache_hit_type"] == "exact")
        semantic_cache_hits = sum(1 for r in ok_rows if r["cache_hit_type"] == "semantic")
        prompt_cache_hits = sum(1 for r in ok_rows if r["prompt_cache_hit"])
        total_cached_prefix_tokens = sum(int(r["cached_prefix_tokens"] or 0) for r in ok_rows)
        fallback_count = sum(1 for r in ok_rows if r["fallback_used"])

        total_cost = sum(float(r["estimated_cost_usd"]) for r in ok_rows)
        baseline_cost = sum(float(r["baseline_cost_usd"]) for r in ok_rows)
        total_savings = baseline_cost - total_cost
        savings_pct = (total_savings / baseline_cost * 100.0) if baseline_cost > 0 else 0.0

        latencies = [float(r["latency_ms"]) for r in ok_rows]
        avg_latency = (sum(latencies) / len(latencies)) if latencies else 0.0
        p95_latency = _percentile(latencies, 95.0)

        tier_buckets: dict[str, list[sqlite3.Row]] = defaultdict(list)
        for r in ok_rows:
            tier_buckets[str(r["routed_tier"])].append(r)

        ok_total = len(ok_rows)
        tier_breakdown = [
            TierBreakdown(
                tier=tier,
                requests=len(items),
                avg_latency_ms=round(sum(float(i["latency_ms"]) for i in items) / len(items), 2),
                total_cost_usd=round(sum(float(i["estimated_cost_usd"]) for i in items), 8),
                share_pct=round((len(items) / ok_total * 100.0) if ok_total else 0.0, 2),
            )
            for tier, items in sorted(tier_buckets.items())
        ]

        return MetricsSummary(
            total_requests=total,
            error_requests=error_count,
            cache_hits=cache_hits,
            exact_cache_hits=exact_cache_hits,
            semantic_cache_hits=semantic_cache_hits,
            cache_hit_rate_pct=round((cache_hits / ok_total * 100.0) if ok_total else 0.0, 2),
            prompt_cache_hits=prompt_cache_hits,
            prompt_cache_hit_rate_pct=round(
                (prompt_cache_hits / ok_total * 100.0) if ok_total else 0.0, 2
            ),
            total_cached_prefix_tokens=total_cached_prefix_tokens,
            fallback_count=fallback_count,
            fallback_rate_pct=round((fallback_count / ok_total * 100.0) if ok_total else 0.0, 2),
            total_cost_usd=round(total_cost, 8),
            baseline_cost_usd=round(baseline_cost, 8),
            total_savings_usd=round(total_savings, 8),
            savings_pct=round(savings_pct, 2),
            avg_latency_ms=round(avg_latency, 2),
            p95_latency_ms=p95_latency,
            tier_breakdown=tier_breakdown,
        )

    def list_recent_requests(self, limit: int = 25) -> list[RequestLogEntry]:
        safe_limit = max(1, min(limit, 200))
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM request_logs ORDER BY created_at DESC LIMIT ?",
                (safe_limit,),
            ).fetchall()

        return [
            RequestLogEntry(
                request_id=r["request_id"],
                created_at=r["created_at"],
                provider_mode=r["provider_mode"],
                requested_model=r["requested_model"],
                routed_tier=r["routed_tier"],
                served_model=r["served_model"],
                complexity_score=float(r["complexity_score"]),
                routing_reason=r["routing_reason"],
                prompt_tokens=int(r["prompt_tokens"]),
                completion_tokens=int(r["completion_tokens"]),
                estimated_cost_usd=float(r["estimated_cost_usd"]),
                baseline_cost_usd=float(r["baseline_cost_usd"]),
                savings_usd=float(r["savings_usd"]),
                latency_ms=float(r["latency_ms"]),
                attempts=int(r["attempts"]),
                fallback_used=bool(r["fallback_used"]),
                cache_hit=bool(r["cache_hit"]),
                cache_hit_type=str(r["cache_hit_type"] or "none"),
                cache_similarity=(
                    float(r["cache_similarity"]) if r["cache_similarity"] is not None else None
                ),
                prompt_cache_hit=bool(r["prompt_cache_hit"]),
                cached_prefix_tokens=int(r["cached_prefix_tokens"] or 0),
                status=r["status"],
                error_message=r["error_message"],
                request_tag=r["request_tag"],
            )
            for r in rows
        ]
