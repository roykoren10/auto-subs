from __future__ import annotations

import logging
import queue
import threading
import time
from pathlib import Path

from app.audio import extract_audio_wav, pick_audio_track, probe_media
from app.config import SUPPORTED_LANGUAGES, settings
from app.models import JobRecord, StateStore
from app.stremio import resolve_stream_source
from app.transcriber import transcribe_to_srt

logger = logging.getLogger("auto_subs.worker")


class SubtitleWorker:
    """Single-GPU FIFO background worker that extracts audio and runs mlx-whisper."""

    def __init__(self, store: StateStore) -> None:
        self.store = store
        self._queue: queue.Queue[str] = queue.Queue()
        self._active_keys: set[str] = set()
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._run_loop, name="subtitle-worker", daemon=True)
        self._thread.start()

    def srt_path_for(self, video_key: str, lang: str) -> Path:
        return settings.cache_dir / video_key / f"{lang}.srt"

    def get_cached_srt(self, video_key: str, lang: str) -> Path | None:
        path = self.srt_path_for(video_key, lang)
        if path.exists() and path.stat().st_size > 0:
            return path
        return None

    def enqueue(
        self,
        *,
        video_key: str,
        lang: str,
        source_url: str | None = None,
        filename: str | None = None,
        audio_stream_index: int | None = None,
        model: str | None = None,
        force: bool = False,
    ) -> JobRecord:
        if lang not in SUPPORTED_LANGUAGES:
            raise ValueError(f"Unsupported language: {lang}")

        job_key = f"{video_key}:{lang}"
        cached = self.get_cached_srt(video_key, lang)
        if cached and not force:
            existing = self.store.get_job(job_key)
            if existing and existing.status == "done":
                return existing
            return self.store.upsert_job(
                JobRecord(
                    job_key=job_key,
                    video_key=video_key,
                    lang=lang,
                    status="done",
                    stage="Ready (cached)",
                    progress=100.0,
                    source_url=source_url,
                    filename=filename,
                    model=model or settings.whisper_model,
                    srt_path=str(cached),
                )
            )

        with self._lock:
            existing = self.store.get_job(job_key)
            if job_key in self._active_keys and existing and existing.status in ("queued", "running"):
                return existing

            lang_name = SUPPORTED_LANGUAGES[lang].name
            job = self.store.upsert_job(
                JobRecord(
                    job_key=job_key,
                    video_key=video_key,
                    lang=lang,
                    status="queued",
                    stage=f"Queued for {lang_name} transcription",
                    progress=0.0,
                    source_url=source_url,
                    filename=filename,
                    audio_stream_index=audio_stream_index,
                    model=model or settings.whisper_model,
                    srt_path=None,
                    error=None,
                    created_at=time.time(),
                )
            )
            self._active_keys.add(job_key)
            self._queue.put(job_key)
            return job

    def shutdown(self) -> None:
        self._stop_event.set()
        self._queue.put("__STOP__")

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            job_key = self._queue.get()
            if job_key == "__STOP__":
                break
            try:
                self._process_job(job_key)
            except Exception as exc:
                logger.exception("Unhandled error while processing %s", job_key)
                self.store.update_job_progress(
                    job_key,
                    status="error",
                    stage="Failed",
                    error=str(exc),
                )
            finally:
                with self._lock:
                    self._active_keys.discard(job_key)
                self._queue.task_done()

    def _process_job(self, job_key: str) -> None:
        job = self.store.get_job(job_key)
        if not job:
            return

        lang_cfg = SUPPORTED_LANGUAGES[job.lang]
        video = self.store.get_video(job.video_key)
        source_url = job.source_url or (video.source_url if video else None)
        filename = job.filename or (video.filename if video else None)

        self.store.update_job_progress(
            job_key,
            status="running",
            stage="Locating video stream...",
            progress=2.0,
        )

        # If we don't yet have a concrete stream URL/path, query Stremio's local server
        if not source_url:
            resolved_url, resolved_name = resolve_stream_source(
                settings.stremio_server_url,
                filename=filename,
                video_size=video.video_size if video else None,
                video_hash=video.video_hash if video else None,
                media_dir=settings.media_dir,
            )
            source_url = resolved_url
            if resolved_name and not filename:
                filename = resolved_name

        if not source_url:
            self.store.update_job_progress(
                job_key,
                status="error",
                stage="Could not find active stream in Stremio (127.0.0.1:11470)",
                error=(
                    "No matching stream was found on Stremio's local streaming server. "
                    "Make sure the video is actively playing in Stremio Desktop, or start "
                    "transcription manually from the dashboard."
                ),
            )
            return

        # Persist resolved source URL/filename back to job & video
        job.source_url = source_url
        job.filename = filename
        self.store.upsert_job(job)

        # Step 1: Probe media to find duration & best matching audio track
        self.store.update_job_progress(
            job_key,
            stage=f"Inspecting audio tracks for {lang_cfg.name}...",
            progress=5.0,
        )
        media_info = probe_media(source_url)
        selected_track = pick_audio_track(
            media_info.audio_tracks,
            job.lang,
            override_audio_index=job.audio_stream_index,
        )
        audio_idx = selected_track.audio_index if selected_track else 0
        track_desc = (
            f"track #{audio_idx} ({selected_track.language})"
            if selected_track
            else "default track"
        )

        # Step 2: Extract 16kHz mono WAV via ffmpeg
        wav_path = settings.tmp_dir / f"{job.video_key}_{job.lang}.wav"
        try:
            self.store.update_job_progress(
                job_key,
                stage=f"Extracting {lang_cfg.name} audio ({track_desc})...",
                progress=10.0,
            )

            def _on_extract_progress(pct: float) -> None:
                # Map extraction 0..100 -> overall 10..45
                overall = 10.0 + (pct * 0.35)
                self.store.update_job_progress(
                    job_key,
                    stage=f"Extracting {lang_cfg.name} audio ({int(pct)}%)...",
                    progress=overall,
                )

            extract_audio_wav(
                source_url,
                wav_path,
                audio_index=audio_idx,
                duration=media_info.duration,
                on_progress=_on_extract_progress,
            )

            # Step 3: Transcribe with mlx-whisper on Apple Silicon GPU
            self.store.update_job_progress(
                job_key,
                stage=f"Transcribing {lang_cfg.name} with Whisper on Apple Silicon...",
                progress=50.0,
            )
            output_srt = self.srt_path_for(job.video_key, job.lang)
            transcribe_to_srt(
                wav_path,
                output_srt,
                language=job.lang,
                model_name=job.model or settings.whisper_model,
            )

            self.store.update_job_progress(
                job_key,
                status="done",
                stage=f"Ready ({lang_cfg.name})",
                progress=100.0,
                srt_path=str(output_srt),
                error=None,
            )
            logger.info("Finished %s -> %s", job_key, output_srt)
        finally:
            # Always clean up temporary WAV audio
            if wav_path.exists():
                try:
                    wav_path.unlink()
                except OSError:
                    pass
