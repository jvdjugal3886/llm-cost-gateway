import asyncio
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
import sqlite3
from typing import Iterator
import uuid

from app.providers import AllProvidersFailedError
from app.schemas import (
    BatchCreateRequest,
    BatchDetailResponse,
    BatchItemResponse,
    BatchRequeueResponse,
    BatchStatus,
    BatchSummaryResponse,
    ChatCompletionRequest,
)
from app.service import GatewayService


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class BatchNotFoundError(Exception):
    """Raised when a batch ID does not exist."""


class BatchQueueManager:
    """SQLite-backed async batch processor with idempotency keys, bounded concurrency, and DLQ."""

    def __init__(
        self,
        *,
        db_path: str,
        service: GatewayService,
        max_concurrency: int = 4,
    ) -> None:
        self._db_path = db_path
        self._service = service
        self._max_concurrency = max(1, max_concurrency)
        self._tasks: set[asyncio.Task[None]] = set()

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
                CREATE TABLE IF NOT EXISTS batch_jobs (
                    batch_id TEXT PRIMARY KEY,
                    idempotency_key TEXT UNIQUE,
                    description TEXT,
                    status TEXT NOT NULL,
                    total_items INTEGER NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    completed_at TEXT
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS batch_items (
                    item_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    batch_id TEXT NOT NULL,
                    custom_id TEXT NOT NULL,
                    request_json TEXT NOT NULL,
                    status TEXT NOT NULL,
                    attempts INTEGER NOT NULL DEFAULT 0,
                    routed_tier TEXT,
                    served_model TEXT,
                    cache_hit INTEGER NOT NULL DEFAULT 0,
                    estimated_cost_usd REAL NOT NULL DEFAULT 0.0,
                    baseline_cost_usd REAL NOT NULL DEFAULT 0.0,
                    savings_usd REAL NOT NULL DEFAULT 0.0,
                    response_content TEXT,
                    error_message TEXT,
                    updated_at TEXT NOT NULL,
                    FOREIGN KEY(batch_id) REFERENCES batch_jobs(batch_id) ON DELETE CASCADE
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_batch_items_batch ON batch_items(batch_id, status)"
            )

    def create_batch(self, payload: BatchCreateRequest) -> tuple[BatchSummaryResponse, bool]:
        """Persist a batch job idempotently. Returns (summary, created_new)."""
        if payload.idempotency_key:
            with self._connect() as conn:
                existing = conn.execute(
                    "SELECT batch_id FROM batch_jobs WHERE idempotency_key = ?",
                    (payload.idempotency_key,),
                ).fetchone()
                if existing is not None:
                    return self.get_batch_summary(str(existing["batch_id"])), False

        batch_id = f"batch_{uuid.uuid4().hex[:14]}"
        now = _utc_now()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO batch_jobs (
                    batch_id, idempotency_key, description, status,
                    total_items, created_at, updated_at, completed_at
                ) VALUES (?, ?, ?, 'queued', ?, ?, ?, NULL)
                """,
                (batch_id, payload.idempotency_key, payload.description, len(payload.items), now, now),
            )
            conn.executemany(
                """
                INSERT INTO batch_items (
                    batch_id, custom_id, request_json, status, attempts, updated_at
                ) VALUES (?, ?, ?, 'pending', 0, ?)
                """,
                [
                    (batch_id, item.custom_id, item.request.model_dump_json(), now)
                    for item in payload.items
                ],
            )

        return self.get_batch_summary(batch_id), True

    def schedule_batch(self, batch_id: str) -> None:
        """Kick off background processing on the running event loop."""
        task = asyncio.create_task(self.process_batch(batch_id))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def process_batch(self, batch_id: str) -> BatchDetailResponse:
        """Process all pending items in a batch with bounded concurrency and DLQ isolation."""
        with self._connect() as conn:
            job = conn.execute(
                "SELECT batch_id FROM batch_jobs WHERE batch_id = ?",
                (batch_id,),
            ).fetchone()
            if job is None:
                raise BatchNotFoundError(f"Batch '{batch_id}' not found.")

            conn.execute(
                "UPDATE batch_jobs SET status = 'processing', updated_at = ?, completed_at = NULL WHERE batch_id = ?",
                (_utc_now(), batch_id),
            )
            pending_rows = conn.execute(
                "SELECT item_id, request_json, attempts FROM batch_items WHERE batch_id = ? AND status = 'pending' ORDER BY item_id ASC",
                (batch_id,),
            ).fetchall()

        semaphore = asyncio.Semaphore(self._max_concurrency)

        async def _run_item(row: sqlite3.Row) -> None:
            item_id = int(row["item_id"])
            prev_attempts = int(row["attempts"])
            async with semaphore:
                try:
                    req = ChatCompletionRequest.model_validate_json(row["request_json"])
                    if req.stream:
                        raise ValueError("Streaming is not supported in batch mode.")
                    resp = await self._service.handle_chat_completion(req)
                    gw = resp.gateway
                    content = resp.choices[0].message.content
                    with self._connect() as conn:
                        conn.execute(
                            """
                            UPDATE batch_items
                            SET status = 'completed',
                                attempts = ?,
                                routed_tier = ?,
                                served_model = ?,
                                cache_hit = ?,
                                estimated_cost_usd = ?,
                                baseline_cost_usd = ?,
                                savings_usd = ?,
                                response_content = ?,
                                error_message = NULL,
                                updated_at = ?
                            WHERE item_id = ?
                            """,
                            (
                                prev_attempts + max(1, gw.attempts),
                                gw.routed_tier,
                                gw.served_model,
                                int(gw.cache_hit),
                                gw.estimated_cost_usd,
                                gw.baseline_cost_usd,
                                gw.savings_usd,
                                content,
                                _utc_now(),
                                item_id,
                            ),
                        )
                except AllProvidersFailedError as exc:
                    with self._connect() as conn:
                        conn.execute(
                            """
                            UPDATE batch_items
                            SET status = 'dead_letter',
                                attempts = ?,
                                error_message = ?,
                                updated_at = ?
                            WHERE item_id = ?
                            """,
                            (prev_attempts + exc.attempts, str(exc)[:500], _utc_now(), item_id),
                        )
                except Exception as exc:  # noqa: BLE001 — isolate bad items into DLQ
                    with self._connect() as conn:
                        conn.execute(
                            """
                            UPDATE batch_items
                            SET status = 'dead_letter',
                                attempts = ?,
                                error_message = ?,
                                updated_at = ?
                            WHERE item_id = ?
                            """,
                            (prev_attempts + 1, str(exc)[:500], _utc_now(), item_id),
                        )

        if pending_rows:
            await asyncio.gather(*(_run_item(row) for row in pending_rows))

        summary = self.get_batch_summary(batch_id)
        if summary.dead_letter_items == 0:
            final_status: BatchStatus = "completed"
        elif summary.completed_items == 0:
            final_status = "failed"
        else:
            final_status = "completed_with_errors"

        finished_at = _utc_now()
        with self._connect() as conn:
            conn.execute(
                "UPDATE batch_jobs SET status = ?, updated_at = ?, completed_at = ? WHERE batch_id = ?",
                (final_status, finished_at, finished_at, batch_id),
            )

        return self.get_batch_detail(batch_id)

    def requeue_dead_letters(self, batch_id: str) -> BatchRequeueResponse:
        with self._connect() as conn:
            job = conn.execute(
                "SELECT batch_id FROM batch_jobs WHERE batch_id = ?",
                (batch_id,),
            ).fetchone()
            if job is None:
                raise BatchNotFoundError(f"Batch '{batch_id}' not found.")

            cursor = conn.execute(
                """
                UPDATE batch_items
                SET status = 'pending', error_message = NULL, updated_at = ?
                WHERE batch_id = ? AND status = 'dead_letter'
                """,
                (_utc_now(), batch_id),
            )
            requeued = int(cursor.rowcount or 0)
            if requeued > 0:
                conn.execute(
                    "UPDATE batch_jobs SET status = 'queued', updated_at = ?, completed_at = NULL WHERE batch_id = ?",
                    (_utc_now(), batch_id),
                )
        summary = self.get_batch_summary(batch_id)
        return BatchRequeueResponse(
            batch_id=batch_id,
            requeued_items=requeued,
            status=summary.status,
        )

    def get_dead_letters(self, batch_id: str) -> list[BatchItemResponse]:
        detail = self.get_batch_detail(batch_id)
        return [item for item in detail.items if item.status == "dead_letter"]

    def get_batch_summary(self, batch_id: str) -> BatchSummaryResponse:
        with self._connect() as conn:
            job = conn.execute(
                "SELECT * FROM batch_jobs WHERE batch_id = ?",
                (batch_id,),
            ).fetchone()
            if job is None:
                raise BatchNotFoundError(f"Batch '{batch_id}' not found.")
            agg = conn.execute(
                """
                SELECT
                    SUM(CASE WHEN status = 'completed' THEN 1 ELSE 0 END) AS completed_items,
                    SUM(CASE WHEN status = 'dead_letter' THEN 1 ELSE 0 END) AS dead_letter_items,
                    SUM(CASE WHEN status = 'pending' THEN 1 ELSE 0 END) AS pending_items,
                    COALESCE(SUM(estimated_cost_usd), 0.0) AS total_cost,
                    COALESCE(SUM(baseline_cost_usd), 0.0) AS baseline_cost,
                    COALESCE(SUM(savings_usd), 0.0) AS total_savings
                FROM batch_items
                WHERE batch_id = ?
                """,
                (batch_id,),
            ).fetchone()

        return BatchSummaryResponse(
            batch_id=str(job["batch_id"]),
            idempotency_key=job["idempotency_key"],
            description=job["description"],
            status=job["status"],
            total_items=int(job["total_items"]),
            completed_items=int(agg["completed_items"] or 0),
            dead_letter_items=int(agg["dead_letter_items"] or 0),
            pending_items=int(agg["pending_items"] or 0),
            total_cost_usd=round(float(agg["total_cost"] or 0.0), 8),
            baseline_cost_usd=round(float(agg["baseline_cost"] or 0.0), 8),
            total_savings_usd=round(float(agg["total_savings"] or 0.0), 8),
            created_at=str(job["created_at"]),
            updated_at=str(job["updated_at"]),
            completed_at=job["completed_at"],
        )

    def get_batch_detail(self, batch_id: str) -> BatchDetailResponse:
        summary = self.get_batch_summary(batch_id)
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM batch_items WHERE batch_id = ? ORDER BY item_id ASC",
                (batch_id,),
            ).fetchall()

        items = [
            BatchItemResponse(
                item_id=int(r["item_id"]),
                custom_id=str(r["custom_id"]),
                status=r["status"],
                attempts=int(r["attempts"]),
                routed_tier=r["routed_tier"],
                served_model=r["served_model"],
                cache_hit=bool(r["cache_hit"]),
                estimated_cost_usd=float(r["estimated_cost_usd"]),
                baseline_cost_usd=float(r["baseline_cost_usd"]),
                savings_usd=float(r["savings_usd"]),
                response_content=r["response_content"],
                error_message=r["error_message"],
                updated_at=str(r["updated_at"]),
            )
            for r in rows
        ]
        return BatchDetailResponse(**summary.model_dump(), items=items)

    def list_batches(self, limit: int = 20) -> list[BatchSummaryResponse]:
        safe_limit = max(1, min(limit, 100))
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT batch_id FROM batch_jobs ORDER BY created_at DESC LIMIT ?",
                (safe_limit,),
            ).fetchall()
        return [self.get_batch_summary(str(r["batch_id"])) for r in rows]
