from __future__ import annotations

import json
import subprocess
import threading
import wave
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Iterator

from app.config import SUPPORTED_LANGUAGES


@dataclass
class AudioTrack:
    index: int            # Absolute ffprobe stream index
    audio_index: int      # 0-based index among audio streams (0:a:<audio_index>)
    codec: str
    language: str
    title: str
    channels: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class MediaInfo:
    duration: float
    audio_tracks: list[AudioTrack]


def probe_media(source: str) -> MediaInfo:
    """Inspect a local file or HTTP stream with ffprobe to find duration and audio tracks."""
    cmd = [
        "ffprobe",
        "-v", "error",
        "-print_format", "json",
        "-show_format",
        "-show_streams",
        "-select_streams", "a",
        source,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    if proc.returncode != 0:
        raise RuntimeError(f"ffprobe failed: {proc.stderr.strip() or 'unknown error'}")

    data = json.loads(proc.stdout or "{}")
    duration = float((data.get("format") or {}).get("duration") or 0.0)
    tracks: list[AudioTrack] = []
    for audio_idx, s in enumerate(data.get("streams") or []):
        tags = {k.lower(): str(v) for k, v in (s.get("tags") or {}).items()}
        tracks.append(
            AudioTrack(
                index=int(s.get("index", audio_idx)),
                audio_index=audio_idx,
                codec=str(s.get("codec_name") or "unknown"),
                language=tags.get("language", "und").lower(),
                title=tags.get("title", ""),
                channels=int(s.get("channels") or 0),
            )
        )
    return MediaInfo(duration=duration, audio_tracks=tracks)


def pick_audio_track(
    tracks: list[AudioTrack],
    target_lang: str,
    override_audio_index: int | None = None,
) -> AudioTrack | None:
    """Choose the best audio track matching target_lang ('fr' | 'en' | 'he')."""
    if not tracks:
        return None

    if override_audio_index is not None:
        for t in tracks:
            if t.audio_index == override_audio_index or t.index == override_audio_index:
                return t

    cfg = SUPPORTED_LANGUAGES.get(target_lang)
    if cfg:
        # 1. Exact language tag match (excluding commentary/audio description if possible)
        lang_matches = [
            t for t in tracks
            if t.language.lower() in cfg.audio_tags
            or any(tag in t.title.lower() for tag in cfg.audio_tags)
        ]
        if lang_matches:
            non_commentary = [
                t for t in lang_matches
                if not any(
                    word in t.title.lower()
                    for word in ("commentary", "description", "audio desc", "ad ")
                )
            ]
            return (non_commentary or lang_matches)[0]

    # Fallback: first audio track
    return tracks[0]


def extract_audio_wav(
    source: str,
    output_wav: Path,
    *,
    audio_index: int = 0,
    duration: float = 0.0,
    on_progress: Callable[[float], None] | None = None,
) -> Path:
    """Extract a 16kHz mono PCM WAV from a file or HTTP stream with progress updates."""
    output_wav.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-nostdin",
        "-v", "error",
        "-progress", "pipe:1",
        "-i", source,
        "-map", f"0:a:{audio_index}?",
        "-vn",
        "-ac", "1",
        "-ar", "16000",
        "-c:a", "pcm_s16le",
        str(output_wav),
    ]

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )

    assert proc.stdout is not None
    for line in proc.stdout:
        line = line.strip()
        if line.startswith("out_time_us=") and duration > 0 and on_progress:
            try:
                out_us = int(line.split("=", 1)[1])
                pct = min(99.0, max(0.0, (out_us / 1_000_000.0) / duration * 100.0))
                on_progress(pct)
            except ValueError:
                pass

    stderr = proc.stderr.read() if proc.stderr else ""
    ret = proc.wait()
    if ret != 0 or not output_wav.exists() or output_wav.stat().st_size == 0:
        raise RuntimeError(f"ffmpeg audio extraction failed (code {ret}): {stderr.strip()}")

    if on_progress:
        on_progress(100.0)
    return output_wav


SAMPLE_RATE = 16000
BYTES_PER_SAMPLE = 2  # 16-bit PCM mono


def stream_audio_wav_chunks(
    source: str,
    tmp_dir: Path,
    prefix: str,
    *,
    audio_index: int = 0,
    first_chunk_seconds: float = 45.0,
    chunk_seconds: float = 90.0,
    cancel_event: threading.Event | None = None,
) -> Iterator[tuple[int, float, float, Path]]:
    """
    Stream 16kHz mono PCM directly from ffmpeg and yield temporary WAV chunks
    as they arrive: (chunk_idx, start_sec, end_sec, wav_path).
    Supports instant cancellation via cancel_event.
    """
    tmp_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-v", "error",
        "-i", source,
        "-map", f"0:a:{audio_index}?",
        "-vn",
        "-ac", "1",
        "-ar", str(SAMPLE_RATE),
        "-f", "s16le",
        "pipe:1",
    ]

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )

    assert proc.stdout is not None
    read_block = 32768
    chunk_idx = 0
    total_bytes_emitted = 0
    buf = bytearray()

    def _target_bytes(idx: int) -> int:
        secs = first_chunk_seconds if idx == 0 else chunk_seconds
        # Ensure even byte count (16-bit samples)
        return int(secs * SAMPLE_RATE) * BYTES_PER_SAMPLE

    def _write_wav(pcm: bytes, idx: int) -> Path:
        wav_path = tmp_dir / f"{prefix}_chunk_{idx:04d}.wav"
        with wave.open(str(wav_path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(BYTES_PER_SAMPLE)
            wf.setframerate(SAMPLE_RATE)
            wf.writeframes(pcm)
        return wav_path

    try:
        while True:
            if cancel_event and cancel_event.is_set():
                proc.terminate()
                break

            data = proc.stdout.read(read_block)
            if not data:
                break
            buf.extend(data)

            needed = _target_bytes(chunk_idx)
            while len(buf) >= needed:
                pcm_slice = bytes(buf[:needed])
                del buf[:needed]
                start_sec = total_bytes_emitted / (SAMPLE_RATE * BYTES_PER_SAMPLE)
                total_bytes_emitted += len(pcm_slice)
                end_sec = total_bytes_emitted / (SAMPLE_RATE * BYTES_PER_SAMPLE)
                wav_path = _write_wav(pcm_slice, chunk_idx)
                yield chunk_idx, start_sec, end_sec, wav_path
                chunk_idx += 1
                needed = _target_bytes(chunk_idx)

        # Flush remainder if not cancelled
        if buf and not (cancel_event and cancel_event.is_set()):
            # Align to sample boundary
            if len(buf) % BYTES_PER_SAMPLE == 1:
                buf.pop()
            if buf:
                start_sec = total_bytes_emitted / (SAMPLE_RATE * BYTES_PER_SAMPLE)
                total_bytes_emitted += len(buf)
                end_sec = total_bytes_emitted / (SAMPLE_RATE * BYTES_PER_SAMPLE)
                wav_path = _write_wav(bytes(buf), chunk_idx)
                yield chunk_idx, start_sec, end_sec, wav_path

        if cancel_event and cancel_event.is_set():
            try:
                proc.terminate()
                proc.wait(timeout=3)
            except Exception:
                proc.kill()
            return

        stderr = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        ret = proc.wait()
        if ret != 0 and total_bytes_emitted == 0:
            raise RuntimeError(f"ffmpeg stream extraction failed (code {ret}): {stderr.strip()}")
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
