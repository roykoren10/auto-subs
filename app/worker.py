from __future__ import annotations

import logging
import queue
import threading
import time
from pathlib import Path

from app.audio import pick_audio_track, probe_media, stream_audio_wav_chunks
from app.config import SUPPORTED_LANGUAGES, settings
from app.models import JobRecord, StateStore
from app.stremio import resolve_stream_source
from app.transcriber import transcribe_wav_to_cues, write_cues_to_srt

logger = logging.getLogger("auto_subs.worker")


def _fmt_mmss(seconds: float) -> str:
    secs = max(0, int(seconds))
    mins, rem = divmod(secs, 60)
    hrs, mins = divmod(mins, 60)
    if hrs:
        return f"{hrs}:{mins:02d}:{rem:02d}"
    return f"{mins:02d}:{rem:02d}"


class SubtitleWorker:
    """
    Single-GPU FIFO background worker with progressive chunked transcription,
    clean cancellation, and Stremio latest-selection preemption.
    """

    def __init__(self, store: StateStore) -> None:
        self.store = store
        self._queue: queue.Queue[str] = queue.Queue()
        self._active_keys: set[str] = set()
        self._stremio_keys: set[str] = set()
        self._cancel_events: dict[str, threading.Event] = {}
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._run_loop, name="subtitle-worker", daemon=True)
        self._thread.start()

    def srt_path_for(self, video_key: str, lang: str) -> Path:
        return settings.cache_dir / video_key / f"{lang}.srt"

    def get_cached_srt(self, video_key: str, lang: str) -> Path | None:
        """Return a completed cached SRT, or None if not yet finished."""
        path = self.srt_path_for(video_key, lang)
        job = self.store.get_job(f"{video_key}:{lang}")
        if path.exists() and path.stat().st_size > 0:
            # If job exists and is still running, treat as partial (use get_any_srt)
            if job and job.status in ("queued", "running"):
                return None
            return path
        return None

    def get_any_srt(self, video_key: str, lang: str) -> Path | None:
        """Return either a completed OR progressively-generated partial SRT."""
        path = self.srt_path_for(video_key, lang)
        if path.exists() and path.stat().st_size > 0:
            return path
        return None

    def find_existing_srt_by_source(self, source_url: str | None, lang: str) -> Path | None:
        """Reuse an already-generated SRT if another video_key points to the same stream URL."""
        if not source_url:
            return None
        for job in self.store.list_jobs(limit=100):
            if job.lang == lang and job.source_url == source_url and job.srt_path:
                p = Path(job.srt_path)
                if p.exists() and p.stat().st_size > 0:
                    return p
        return None

    def cancel_job(self, job_key: str, reason: str = "Cancelled") -> bool:
        with self._lock:
            ev = self._cancel_events.get(job_key)
            if ev:
                ev.set()
            was_active = job_key in self._active_keys
            self._stremio_keys.discard(job_key)
        job = self.store.get_job(job_key)
        if job and job.status in ("queued", "running"):
            self.store.update_job_progress(
                job_key,
                status="cancelled",
                stage=reason,
                error=None,
            )
            return True
        return was_active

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
        from_stremio: bool = False,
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

            # When Stremio switches to a new video/track, cancel stale earlier Stremio jobs
            # so the track you actually have selected right now starts immediately.
            if from_stremio:
                stale = [k for k in list(self._stremio_keys) if k != job_key]
                for stale_key in stale:
                    ev = self._cancel_events.get(stale_key)
                    if ev:
                        ev.set()
                    self._stremio_keys.discard(stale_key)
                    self.store.update_job_progress(
                        stale_key,
                        status="cancelled",
                        stage="Superseded by newer Stremio selection",
                        error=None,
                    )

            cancel_ev = threading.Event()
            self._cancel_events[job_key] = cancel_ev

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
            if from_stremio:
                self._stremio_keys.add(job_key)
            self._queue.put(job_key)
            return job

    def shutdown(self) -> None:
        self._stop_event.set()
        with self._lock:
            for ev in self._cancel_events.values():
                ev.set()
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
                    self._stremio_keys.discard(job_key)
                    self._cancel_events.pop(job_key, None)
                self._queue.task_done()

    def _process_job(self, job_key: str) -> None:
        with self._lock:
            cancel_ev = self._cancel_events.get(job_key) or threading.Event()

        if cancel_ev.is_set():
            return

        job = self.store.get_job(job_key)
        if not job or job.status == "cancelled":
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

        # Retry briefly if Stremio's EngineFS is still initializing the torrent in stats.json
        if not source_url:
            for attempt in range(4):
                if cancel_ev.is_set():
                    return
                resolved_url, resolved_name = resolve_stream_source(
                    settings.stremio_server_url,
                    filename=filename,
                    video_size=video.video_size if video else None,
                    video_hash=video.video_hash if video else None,
                    media_dir=settings.media_dir,
                )
                if resolved_url:
                    source_url = resolved_url
                    if resolved_name and not filename:
                        filename = resolved_name
                    break
                if attempt < 3:
                    time.sleep(1.0)

        if not source_url:
            self.store.update_job_progress(
                job_key,
                status="error",
                stage="Could not find matching stream in Stremio (127.0.0.1:11470)",
                error=(
                    "No matching stream was found on Stremio's local streaming server. "
                    "Make sure the video is actively playing in Stremio Desktop, or click "
                    "a language button next to the stream on the dashboard."
                ),
            )
            return

        # Persist resolved source URL & filename without clobbering running status!
        job.status = "running"
        job.stage = f"Inspecting audio tracks for {lang_cfg.name}..."
        job.progress = 5.0
        job.source_url = source_url
        job.filename = filename
        self.store.upsert_job(job)

        # Probe media to discover duration & pick best matching audio track
        media_info = probe_media(source_url)
        if cancel_ev.is_set():
            return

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

        duration = media_info.duration
        output_srt = self.srt_path_for(job.video_key, job.lang)
        all_cues: list[tuple[float, float, str]] = []
        model_name = job.model or settings.whisper_model

        self.store.update_job_progress(
            job_key,
            status="running",
            stage=f"Buffering first 45s of {lang_cfg.name} audio ({track_desc})...",
            progress=8.0,
        )

        # Progressive streaming: transcribe chunks as ffmpeg extracts them!
        for chunk_idx, start_sec, end_sec, wav_path in stream_audio_wav_chunks(
            source_url,
            settings.tmp_dir,
            prefix=f"{job.video_key}_{job.lang}",
            audio_index=audio_idx,
            first_chunk_seconds=45.0,
            chunk_seconds=90.0,
            cancel_event=cancel_ev,
        ):
            try:
                if cancel_ev.is_set():
                    return

                pct = (
                    min(96.0, max(10.0, (end_sec / duration) * 95.0))
                    if duration > 0
                    else min(95.0, 15.0 + chunk_idx * 10.0)
                )
                self.store.update_job_progress(
                    job_key,
                    status="running",
                    stage=f"Transcribing {lang_cfg.name} ({_fmt_mmss(start_sec)}–{_fmt_mmss(end_sec)})...",
                    progress=pct,
                )

                chunk_cues = transcribe_wav_to_cues(
                    wav_path,
                    language=job.lang,
                    time_offset=start_sec,
                    model_name=model_name,
                )
                all_cues.extend(chunk_cues)

                if cancel_ev.is_set():
                    return

                # Atomically update partial .srt so user can watch immediately!
                notice = (
                    end_sec + 0.5,
                    f"Auto-Subs: {lang_cfg.name} ready through {_fmt_mmss(end_sec)} ({int(pct)}%)\n"
                    f"Re-select this track in a moment for the next part.",
                )
                write_cues_to_srt(all_cues, output_srt, trailing_notice=notice)

                self.store.update_job_progress(
                    job_key,
                    status="running",
                    stage=f"Partial {lang_cfg.name} ready through {_fmt_mmss(end_sec)} ({int(pct)}%)...",
                    progress=pct,
                    srt_path=str(output_srt),
                )
            finally:
                if wav_path.exists():
                    try:
                        wav_path.unlink()
                    except OSError:
                        pass

        if cancel_ev.is_set():
            # Clean up incomplete partial file if cancelled early
            if output_srt.exists():
                try:
                    output_srt.unlink()
                except OSError:
                    pass
            return

        # Write final clean .srt with no trailing status notice
        write_cues_to_srt(all_cues, output_srt, trailing_notice=None)
        self.store.update_job_progress(
            job_key,
            status="done",
            stage=f"Ready ({lang_cfg.name}, {len(all_cues)} lines)",
            progress=100.0,
            srt_path=str(output_srt),
            error=None,
        )
        logger.info("Finished %s -> %s (%d cues)", job_key, output_srt, len(all_cues))
