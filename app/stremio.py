from __future__ import annotations

import os
import struct
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import httpx

VIDEO_EXTENSIONS = {".mkv", ".mp4", ".avi", ".mov", ".m4v", ".webm", ".ts", ".wmv"}


@dataclass
class ActiveStream:
    info_hash: str
    file_idx: int
    filename: str
    length: int
    stream_url: str
    downloaded: int = 0
    progress: float = 0.0
    peers: int = 0
    paused: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_opensubtitles_hash(file_path: Path) -> str:
    """Compute the standard 64-bit OpenSubtitles hash for a local video file."""
    longlong_format = "<q"
    bytesize = struct.calcsize(longlong_format)
    file_size = file_path.stat().st_size
    if file_size < 65536 * 2:
        raise ValueError(f"File too small for OpenSubtitles hash: {file_path}")

    file_hash = file_size
    with file_path.open("rb") as f:
        for _ in range(65536 // bytesize):
            (val,) = struct.unpack(longlong_format, f.read(bytesize))
            file_hash = (file_hash + val) & 0xFFFFFFFFFFFFFFFF
        f.seek(max(0, file_size - 65536), os.SEEK_SET)
        for _ in range(65536 // bytesize):
            (val,) = struct.unpack(longlong_format, f.read(bytesize))
            file_hash = (file_hash + val) & 0xFFFFFFFFFFFFFFFF

    return f"{file_hash:016x}"


def _extract_streams_from_stats(stats: dict[str, Any], server_url: str) -> list[ActiveStream]:
    streams: list[ActiveStream] = []
    if not isinstance(stats, dict):
        return streams

    for info_hash, entry in stats.items():
        if not isinstance(entry, dict):
            continue
        files = entry.get("files") or []
        downloaded = int(entry.get("downloaded") or 0)
        peers = int(entry.get("peers") or 0)
        paused = bool(entry.get("swarmPaused", False))
        stream_name = entry.get("streamName") or entry.get("name") or ""
        stream_len = int(entry.get("streamLen") or 0)

        if files and isinstance(files, list):
            for idx, f in enumerate(files):
                if not isinstance(f, dict):
                    continue
                fname = str(f.get("name") or f.get("path") or f"file_{idx}")
                ext = Path(fname).suffix.lower()
                flen = int(f.get("length") or 0)
                if ext and ext not in VIDEO_EXTENSIONS and len(files) > 1:
                    continue
                prog = float(entry.get("progress") or 0.0)
                if prog <= 1.0 and prog > 0:
                    prog = round(prog * 100.0, 1)
                streams.append(
                    ActiveStream(
                        info_hash=info_hash,
                        file_idx=idx,
                        filename=Path(fname).name,
                        length=flen,
                        stream_url=f"{server_url}/{info_hash}/{idx}",
                        downloaded=downloaded,
                        progress=prog,
                        peers=peers,
                        paused=paused,
                    )
                )
        elif stream_name or stream_len:
            streams.append(
                ActiveStream(
                    info_hash=info_hash,
                    file_idx=0,
                    filename=Path(str(stream_name or info_hash)).name,
                    length=stream_len,
                    stream_url=f"{server_url}/{info_hash}/0",
                    downloaded=downloaded,
                    progress=float(entry.get("progress") or 0.0),
                    peers=peers,
                    paused=paused,
                )
            )

    return streams


def fetch_active_streams(stremio_server_url: str, timeout: float = 2.0) -> list[ActiveStream]:
    """Query Stremio's local EngineFS streaming server (default 127.0.0.1:11470/stats.json)."""
    url = f"{stremio_server_url.rstrip('/')}/stats.json"
    try:
        resp = httpx.get(url, timeout=timeout)
        resp.raise_for_status()
        data = resp.json()
        return _extract_streams_from_stats(data, stremio_server_url.rstrip("/"))
    except Exception:
        return []


def resolve_stream_source(
    stremio_server_url: str,
    *,
    filename: str | None = None,
    video_size: int | None = None,
    video_hash: str | None = None,
    media_dir: Path | None = None,
) -> tuple[str | None, str | None]:
    """
    Resolve a playable audio/video source (HTTP URL or local file path) for a Stremio request.
    Returns (source_url_or_path, resolved_filename).
    """
    # 1. Check optional local media directory first (fastest: direct disk read!)
    if media_dir and media_dir.exists():
        local_match = _find_in_media_dir(
            media_dir, filename=filename, video_size=video_size, video_hash=video_hash
        )
        if local_match:
            return str(local_match), local_match.name

    # 2. Check active streams on Stremio's local streaming server (127.0.0.1:11470)
    streams = fetch_active_streams(stremio_server_url)
    if not streams:
        return None, filename

    target_name = Path(filename).name.lower() if filename else None

    # Exact filename match
    if target_name:
        for s in streams:
            if s.filename.lower() == target_name:
                return s.stream_url, s.filename

    # Exact file size match
    if video_size:
        for s in streams:
            if s.length == video_size:
                return s.stream_url, s.filename

    # Partial filename match
    if target_name:
        stem = Path(target_name).stem
        for s in streams:
            if stem and stem in s.filename.lower():
                return s.stream_url, s.filename

    # If the caller gave us a specific filename or size and NOTHING matched,
    # do NOT silently attach an unrelated movie from an earlier session.
    if target_name or video_size:
        return None, filename

    # Fallback when no filename/size was provided: prefer unpaused active stream
    best = max(streams, key=lambda s: (not s.paused, s.downloaded > 0, s.downloaded, s.length))
    return best.stream_url, best.filename


def _find_in_media_dir(
    media_dir: Path,
    *,
    filename: str | None,
    video_size: int | None,
    video_hash: str | None,
) -> Path | None:
    target_name = Path(filename).name.lower() if filename else None
    size_candidates: list[Path] = []

    for path in media_dir.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in VIDEO_EXTENSIONS:
            continue
        if target_name and path.name.lower() == target_name:
            return path
        if video_size and path.stat().st_size == video_size:
            size_candidates.append(path)

    if len(size_candidates) == 1:
        return size_candidates[0]

    if video_hash and size_candidates:
        for path in size_candidates:
            try:
                if compute_opensubtitles_hash(path).lower() == video_hash.lower():
                    return path
            except OSError:
                continue

    return None
