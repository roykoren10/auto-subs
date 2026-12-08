from __future__ import annotations

import json
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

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
