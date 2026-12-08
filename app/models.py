from __future__ import annotations

import hashlib
import sqlite3
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass
class VideoRecord:
    video_key: str
    stremio_id: str | None = None
    media_type: str | None = None
    video_hash: str | None = None
    video_size: int | None = None
    filename: str | None = None
    source_url: str | None = None
    updated_at: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class JobRecord:
    job_key: str         # f"{video_key}:{lang}"
    video_key: str
    lang: str            # "fr" | "en" | "he"
    status: str          # "queued" | "running" | "done" | "error"
    stage: str           # Human-readable current step
    progress: float      # 0.0 .. 100.0
    source_url: str | None = None
    filename: str | None = None
    audio_stream_index: int | None = None
    model: str | None = None
    srt_path: str | None = None
    error: str | None = None
    created_at: float = 0.0
    updated_at: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def make_video_key(
    *,
    video_hash: str | None = None,
    filename: str | None = None,
    stremio_id: str | None = None,
    source_url: str | None = None,
) -> str:
    """Create a stable, filesystem-safe cache key for a video."""
    if video_hash:
        clean = "".join(ch for ch in video_hash.lower() if ch.isalnum())
        if len(clean) >= 8:
            return f"vh_{clean}"

    seed = filename or stremio_id or source_url or str(time.time())
    digest = hashlib.sha256(seed.encode("utf-8")).hexdigest()[:16]
    return f"id_{digest}"


class StateStore:
    """Thread-safe SQLite store for video metadata and subtitle generation jobs."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self._lock = threading.Lock()
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS videos (
                    video_key TEXT PRIMARY KEY,
                    stremio_id TEXT,
                    media_type TEXT,
                    video_hash TEXT,
                    video_size INTEGER,
                    filename TEXT,
                    source_url TEXT,
                    updated_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS jobs (
                    job_key TEXT PRIMARY KEY,
                    video_key TEXT NOT NULL,
                    lang TEXT NOT NULL,
                    status TEXT NOT NULL,
                    stage TEXT NOT NULL,
                    progress REAL NOT NULL DEFAULT 0.0,
                    source_url TEXT,
                    filename TEXT,
                    audio_stream_index INTEGER,
                    model TEXT,
                    srt_path TEXT,
                    error TEXT,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                );
                """
            )
            # Reset any orphaned running/queued jobs from a previous crash/restart
            conn.execute(
                """
                UPDATE jobs
                SET status = 'error',
                    stage = 'Interrupted by restart — re-select to retry',
                    error = 'Server restarted while job was in progress',
                    updated_at = ?
                WHERE status IN ('queued', 'running')
                """,
                (time.time(),),
            )

    def upsert_video(self, record: VideoRecord) -> VideoRecord:
        now = time.time()
        with self._lock, self._connect() as conn:
            existing = conn.execute(
                "SELECT * FROM videos WHERE video_key = ?", (record.video_key,)
            ).fetchone()
            merged = VideoRecord(
                video_key=record.video_key,
                stremio_id=record.stremio_id or (existing["stremio_id"] if existing else None),
                media_type=record.media_type or (existing["media_type"] if existing else None),
                video_hash=record.video_hash or (existing["video_hash"] if existing else None),
                video_size=record.video_size or (existing["video_size"] if existing else None),
                filename=record.filename or (existing["filename"] if existing else None),
                source_url=record.source_url or (existing["source_url"] if existing else None),
                updated_at=now,
            )
            conn.execute(
                """
                INSERT INTO videos (
                    video_key, stremio_id, media_type, video_hash,
                    video_size, filename, source_url, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(video_key) DO UPDATE SET
                    stremio_id = excluded.stremio_id,
                    media_type = excluded.media_type,
                    video_hash = excluded.video_hash,
                    video_size = excluded.video_size,
                    filename = excluded.filename,
                    source_url = excluded.source_url,
                    updated_at = excluded.updated_at
                """,
                (
                    merged.video_key,
                    merged.stremio_id,
                    merged.media_type,
                    merged.video_hash,
                    merged.video_size,
                    merged.filename,
                    merged.source_url,
                    merged.updated_at,
                ),
            )
            return merged

    def get_video(self, video_key: str) -> VideoRecord | None:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM videos WHERE video_key = ?", (video_key,)
            ).fetchone()
            return VideoRecord(**dict(row)) if row else None

    def upsert_job(self, job: JobRecord) -> JobRecord:
        now = time.time()
        if not job.created_at:
            job.created_at = now
        job.updated_at = now
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO jobs (
                    job_key, video_key, lang, status, stage, progress,
                    source_url, filename, audio_stream_index, model,
                    srt_path, error, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(job_key) DO UPDATE SET
                    status = excluded.status,
                    stage = excluded.stage,
                    progress = excluded.progress,
                    source_url = COALESCE(excluded.source_url, jobs.source_url),
                    filename = COALESCE(excluded.filename, jobs.filename),
                    audio_stream_index = COALESCE(excluded.audio_stream_index, jobs.audio_stream_index),
                    model = COALESCE(excluded.model, jobs.model),
                    srt_path = COALESCE(excluded.srt_path, jobs.srt_path),
                    error = excluded.error,
                    updated_at = excluded.updated_at
                """,
                (
                    job.job_key,
                    job.video_key,
                    job.lang,
                    job.status,
                    job.stage,
                    job.progress,
                    job.source_url,
                    job.filename,
                    job.audio_stream_index,
                    job.model,
                    job.srt_path,
                    job.error,
                    job.created_at,
                    job.updated_at,
                ),
            )
            return job

    def update_job_progress(
        self,
        job_key: str,
        *,
        status: str | None = None,
        stage: str | None = None,
        progress: float | None = None,
        srt_path: str | None = None,
        error: str | None = None,
    ) -> None:
        now = time.time()
        fields: list[str] = ["updated_at = ?"]
        values: list[Any] = [now]
        if status is not None:
            fields.append("status = ?")
            values.append(status)
        if stage is not None:
            fields.append("stage = ?")
            values.append(stage)
        if progress is not None:
            fields.append("progress = ?")
            values.append(round(float(progress), 1))
        if srt_path is not None:
            fields.append("srt_path = ?")
            values.append(srt_path)
        if error is not None or status in ("running", "done"):
            fields.append("error = ?")
            values.append(error)
        values.append(job_key)
        with self._lock, self._connect() as conn:
            conn.execute(f"UPDATE jobs SET {', '.join(fields)} WHERE job_key = ?", values)

    def get_job(self, job_key: str) -> JobRecord | None:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM jobs WHERE job_key = ?", (job_key,)
            ).fetchone()
            return JobRecord(**dict(row)) if row else None

    def list_jobs(self, limit: int = 50) -> list[JobRecord]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM jobs ORDER BY updated_at DESC LIMIT ?", (limit,)
            ).fetchall()
            return [JobRecord(**dict(r)) for r in rows]

    def delete_job(self, job_key: str) -> bool:
        with self._lock, self._connect() as conn:
            cur = conn.execute("DELETE FROM jobs WHERE job_key = ?", (job_key,))
            return cur.rowcount > 0
