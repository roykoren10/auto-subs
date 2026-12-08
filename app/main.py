from __future__ import annotations

import logging
import shutil
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, PlainTextResponse
from pydantic import BaseModel

from app.audio import probe_media
from app.config import SUPPORTED_LANGUAGES, settings
from app.models import StateStore, VideoRecord, make_video_key
from app.stremio import (
    compute_opensubtitles_hash,
    fetch_active_streams,
    resolve_stream_source,
)
from app.transcriber import build_status_srt
from app.worker import SubtitleWorker

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("auto_subs")

settings.ensure_dirs()
store = StateStore(settings.db_path)
worker = SubtitleWorker(store)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    settings.ensure_dirs()
    yield
    worker.shutdown()


app = FastAPI(
    title="Auto-Subs — Local Stremio Whisper Subtitle Addon",
    version="0.1.0",
    lifespan=lifespan,
)

# Stremio requires permissive CORS on all addon & subtitle endpoints
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def always_allow_cors(request: Request, call_next):
    response = await call_next(request)
    response.headers.setdefault("Access-Control-Allow-Origin", "*")
    return response

STATIC_DIR = Path(__file__).resolve().parent / "static"


def _base_url(request: Request) -> str:
    if settings.public_base_url:
        return settings.public_base_url.rstrip("/")
    return str(request.base_url).rstrip("/")


def _parse_stremio_extra(extra: str | None) -> dict[str, str]:
    if not extra:
        return {}
    # Stremio passes extra params like "videoHash=abc&videoSize=123&filename=foo.mkv"
    parsed = parse_qs(unquote(extra), keep_blank_values=False)
    return {k: v[0] for k, v in parsed.items() if v}


# ---------------------------------------------------------------------------
# Stremio Addon Protocol Endpoints
# ---------------------------------------------------------------------------


@app.get("/manifest.json")
def manifest() -> JSONResponse:
    return JSONResponse(
        {
            "id": "org.roykoren.autosubs",
            "version": "0.1.0",
            "name": "Auto-Subs (Local Whisper)",
            "description": (
                "Generates verbatim English, French, and Hebrew subtitles locally "
                "using mlx-whisper on Apple Silicon."
            ),
            "resources": ["subtitles"],
            "types": ["movie", "series", "other"],
            "catalogs": [],
            "idPrefixes": ["tt", "kitsu", "local"],
        }
    )


def _handle_subtitles(
    request: Request,
    media_type: str,
    video_id: str,
    extra_raw: str | None = None,
) -> JSONResponse:
    extra = _parse_stremio_extra(extra_raw)
    video_hash = extra.get("videoHash")
    filename = extra.get("filename")
    video_size_str = extra.get("videoSize")
    video_size = int(video_size_str) if video_size_str and video_size_str.isdigit() else None

    # Best-effort snapshot of the active stream right when playback opens
    resolved_url, resolved_name = resolve_stream_source(
        settings.stremio_server_url,
        filename=filename,
        video_size=video_size,
        video_hash=video_hash,
        media_dir=settings.media_dir,
    )
    effective_filename = filename or resolved_name

    video_key = make_video_key(
        video_hash=video_hash,
        filename=effective_filename,
        stremio_id=video_id,
        source_url=resolved_url,
    )
    store.upsert_video(
        VideoRecord(
            video_key=video_key,
            stremio_id=video_id,
            media_type=media_type,
            video_hash=video_hash,
            video_size=video_size,
            filename=effective_filename,
            source_url=resolved_url,
        )
    )

    base = _base_url(request)
    subtitles: list[dict[str, Any]] = []
    for lang_code, cfg in SUPPORTED_LANGUAGES.items():
        # Use a stable per-language ID so Stremio deduplicates when it queries
        # /subtitles twice (once before videoHash is ready, and once after).
        subtitles.append(
            {
                "id": f"auto-subs-{cfg.stremio_code}",
                "lang": cfg.stremio_code,
                "url": f"{base}/subs/{video_key}/{lang_code}.srt",
            }
        )

    return JSONResponse(
        {"subtitles": subtitles},
        headers={"Cache-Control": "no-store, no-cache, must-revalidate"},
    )


@app.get("/subtitles/{media_type}/{video_id}.json")
def subtitles_no_extra(request: Request, media_type: str, video_id: str) -> JSONResponse:
    return _handle_subtitles(request, media_type, video_id, None)


@app.get("/subtitles/{media_type}/{video_id}/{extra:path}.json")
def subtitles_with_extra(
    request: Request, media_type: str, video_id: str, extra: str
) -> JSONResponse:
    return _handle_subtitles(request, media_type, video_id, extra)


@app.get("/subs/{video_key}/{lang}.srt")
def serve_or_generate_srt(request: Request, video_key: str, lang: str):
    if lang not in SUPPORTED_LANGUAGES:
        raise HTTPException(status_code=404, detail=f"Unsupported language: {lang}")

    no_cache_headers = {
        "Cache-Control": "no-store, no-cache, must-revalidate",
        "Pragma": "no-cache",
        "Expires": "0",
    }

    # 1. Serve immediately if completed OR progressively available (partial .srt ready!)
    existing_srt = worker.get_any_srt(video_key, lang)
    if existing_srt:
        return PlainTextResponse(
            existing_srt.read_text(encoding="utf-8"),
            media_type="application/x-subrip; charset=utf-8",
            headers=no_cache_headers,
        )

    # 2. Check if another key for the exact same stream URL already generated this language
    video = store.get_video(video_key)
    reused = worker.find_existing_srt_by_source(video.source_url if video else None, lang)
    if reused:
        return PlainTextResponse(
            reused.read_text(encoding="utf-8"),
            media_type="application/x-subrip; charset=utf-8",
            headers=no_cache_headers,
        )

    # 3. Otherwise enqueue (preempting stale earlier Stremio jobs)
    job = worker.enqueue(
        video_key=video_key,
        lang=lang,
        source_url=video.source_url if video else None,
        filename=video.filename if video else None,
        from_stremio=True,
    )

    lang_name = SUPPORTED_LANGUAGES[lang].name
    base = _base_url(request)

    if job.status == "error":
        msg = (
            f"Auto-Subs ({lang_name}) error: {job.error or 'unknown error'}\n"
            f"Check {base} for details."
        )
    else:
        pct = int(job.progress)
        msg = (
            f"Auto-Subs: {job.stage} ({pct}%)\n"
            f"First lines ready in ~15-30s — re-select this {lang_name} track • {base}"
        )

    return PlainTextResponse(
        build_status_srt(msg),
        media_type="application/x-subrip; charset=utf-8",
        headers=no_cache_headers,
    )


# ---------------------------------------------------------------------------
# Dashboard & Management API
# ---------------------------------------------------------------------------


class TranscribeRequest(BaseModel):
    source: str
    lang: str = "fr"
    filename: str | None = None
    audio_stream_index: int | None = None
    model: str | None = None
    force: bool = False


@app.get("/", response_class=HTMLResponse)
def dashboard() -> HTMLResponse:
    index_file = STATIC_DIR / "index.html"
    return HTMLResponse(index_file.read_text(encoding="utf-8"))


@app.get("/api/status")
def api_status(request: Request) -> JSONResponse:
    streams = fetch_active_streams(settings.stremio_server_url)
    base = _base_url(request)
    return JSONResponse(
        {
            "manifest_url": f"{base}/manifest.json",
            "stremio_install_url": f"stremio://{base.replace('http://', '').replace('https://', '')}/manifest.json",
            "stremio_server_url": settings.stremio_server_url,
            "stremio_connected": len(streams) > 0,
            "whisper_model": settings.whisper_model,
            "languages": [
                {"code": c.code, "stremio_code": c.stremio_code, "name": c.name}
                for c in SUPPORTED_LANGUAGES.values()
            ],
            "active_streams": [s.to_dict() for s in streams],
            "jobs": [j.to_dict() for j in store.list_jobs(limit=50)],
        }
    )


@app.post("/api/probe")
def api_probe(payload: dict[str, str]) -> JSONResponse:
    source = (payload.get("source") or "").strip()
    if not source:
        raise HTTPException(status_code=400, detail="Missing 'source'")
    try:
        info = probe_media(source)
        return JSONResponse(
            {
                "duration": info.duration,
                "audio_tracks": [t.to_dict() for t in info.audio_tracks],
            }
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/transcribe")
def api_transcribe(req: TranscribeRequest) -> JSONResponse:
    source = req.source.strip()
    if not source:
        raise HTTPException(status_code=400, detail="Source path or URL is required")
    if req.lang not in SUPPORTED_LANGUAGES:
        raise HTTPException(status_code=400, detail=f"Unsupported language: {req.lang}")

    video_hash: str | None = None
    video_size: int | None = None
    filename = req.filename

    local_path = Path(source).expanduser()
    if not source.startswith(("http://", "https://")) and local_path.exists() and local_path.is_file():
        source = str(local_path.resolve())
        filename = filename or local_path.name
        video_size = local_path.stat().st_size
        try:
            video_hash = compute_opensubtitles_hash(local_path)
        except ValueError:
            video_hash = None
    else:
        filename = filename or Path(source.split("?")[0]).name or "stream"

    video_key = make_video_key(
        video_hash=video_hash,
        filename=filename,
        source_url=source,
    )
    store.upsert_video(
        VideoRecord(
            video_key=video_key,
            video_hash=video_hash,
            video_size=video_size,
            filename=filename,
            source_url=source,
        )
    )
    job = worker.enqueue(
        video_key=video_key,
        lang=req.lang,
        source_url=source,
        filename=filename,
        audio_stream_index=req.audio_stream_index,
        model=req.model,
        force=req.force,
    )
    return JSONResponse(job.to_dict())


@app.post("/api/upload")
async def api_upload(
    file: UploadFile = File(...),
    lang: str = Form("fr"),
) -> JSONResponse:
    if lang not in SUPPORTED_LANGUAGES:
        raise HTTPException(status_code=400, detail=f"Unsupported language: {lang}")

    filename = Path(file.filename or "upload.mp4").name
    dest = settings.tmp_dir / f"upload_{filename}"
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("wb") as out:
        shutil.copyfileobj(file.file, out)

    video_hash: str | None = None
    try:
        video_hash = compute_opensubtitles_hash(dest)
    except ValueError:
        pass

    video_key = make_video_key(video_hash=video_hash, filename=filename, source_url=str(dest))
    store.upsert_video(
        VideoRecord(
            video_key=video_key,
            video_hash=video_hash,
            video_size=dest.stat().st_size,
            filename=filename,
            source_url=str(dest),
        )
    )
    job = worker.enqueue(
        video_key=video_key,
        lang=lang,
        source_url=str(dest),
        filename=filename,
        force=True,
    )
    return JSONResponse(job.to_dict())


@app.get("/api/srt/{video_key}/{lang}")
def api_download_srt(video_key: str, lang: str):
    if lang not in SUPPORTED_LANGUAGES:
        raise HTTPException(status_code=404, detail="Unsupported language")
    cached = worker.get_any_srt(video_key, lang)
    if not cached:
        raise HTTPException(status_code=404, detail="Subtitle not found")
    video = store.get_video(video_key)
    stem = Path(video.filename).stem if video and video.filename else video_key
    return FileResponse(
        cached,
        media_type="application/x-subrip; charset=utf-8",
        filename=f"{stem}.{lang}.srt",
    )


@app.post("/api/jobs/{video_key}/{lang}/cancel")
def api_cancel_job(video_key: str, lang: str) -> JSONResponse:
    job_key = f"{video_key}:{lang}"
    cancelled = worker.cancel_job(job_key, reason="Cancelled by user")
    return JSONResponse({"cancelled": cancelled, "job_key": job_key})


@app.delete("/api/jobs/{video_key}/{lang}")
def api_delete_job(video_key: str, lang: str) -> JSONResponse:
    job_key = f"{video_key}:{lang}"
    worker.cancel_job(job_key, reason="Deleted by user")
    cached = worker.get_any_srt(video_key, lang)
    if cached and cached.exists():
        cached.unlink()
    store.delete_job(job_key)
    return JSONResponse({"deleted": job_key})
