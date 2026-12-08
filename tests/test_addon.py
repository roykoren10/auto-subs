from __future__ import annotations

import tempfile
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from app.audio import AudioTrack, pick_audio_track
from app.main import app, worker
from app.stremio import _extract_streams_from_stats, compute_opensubtitles_hash
from app.transcriber import _words_to_cues


def test_manifest_and_cors() -> None:
    client = TestClient(app)
    resp = client.get("/manifest.json", headers={"Origin": "https://web.stremio.com"})
    assert resp.status_code == 200
    data = resp.json()
    assert data["id"] == "org.roykoren.autosubs"
    assert "subtitles" in data["resources"]
    assert resp.headers.get("access-control-allow-origin") == "*"

    resp_no_origin = client.get("/manifest.json")
    assert resp_no_origin.headers.get("access-control-allow-origin") == "*"


def test_subtitles_route_returns_en_fr_he() -> None:
    client = TestClient(app)
    with patch("app.main.resolve_stream_source", return_value=(None, "Lupin.S01E01.mkv")):
        resp = client.get(
            "/subtitles/series/tt2531336:1:1/videoHash=abcdef1234567890&videoSize=500000&filename=Lupin.S01E01.mkv.json"
        )
    assert resp.status_code == 200
    subs = resp.json()["subtitles"]
    langs = {s["lang"] for s in subs}
    assert langs == {"fra", "eng", "heb"}
    assert all(s["url"].endswith((".srt",)) for s in subs)


def test_stats_stream_extraction() -> None:
    sample_stats = {
        "deadbeef123456": {
            "downloaded": 102400,
            "peers": 12,
            "progress": 0.45,
            "files": [
                {"name": "readme.txt", "length": 100},
                {"name": "Lupin.S01E01.FRENCH.mkv", "length": 987654321},
            ],
        }
    }
    streams = _extract_streams_from_stats(sample_stats, "http://127.0.0.1:11470")
    assert len(streams) == 1
    assert streams[0].filename == "Lupin.S01E01.FRENCH.mkv"
    assert streams[0].stream_url == "http://127.0.0.1:11470/deadbeef123456/1"
    assert streams[0].progress == 45.0


def test_pick_audio_track() -> None:
    tracks = [
        AudioTrack(index=1, audio_index=0, codec="aac", language="eng", title="English", channels=2),
        AudioTrack(index=2, audio_index=1, codec="eac3", language="fre", title="French", channels=6),
        AudioTrack(index=3, audio_index=2, codec="aac", language="heb", title="Hebrew", channels=2),
    ]
    assert pick_audio_track(tracks, "fr").audio_index == 1
    assert pick_audio_track(tracks, "en").audio_index == 0
    assert pick_audio_track(tracks, "he").audio_index == 2


def test_opensubtitles_hash() -> None:
    with tempfile.NamedTemporaryFile(delete=False) as tmp:
        tmp.write(b"\x01\x02\x03\x04" * 40000)
        p = Path(tmp.name)
    try:
        h = compute_opensubtitles_hash(p)
        assert len(h) == 16
    finally:
        p.unlink(missing_ok=True)


def test_words_to_cues_splits_cleanly() -> None:
    words = [
        {"word": " Bonjour", "start": 0.0, "end": 0.5},
        {"word": " tout", "start": 0.5, "end": 0.8},
        {"word": " le", "start": 0.8, "end": 0.9},
        {"word": " monde.", "start": 0.9, "end": 1.3},
        {"word": " Les", "start": 2.5, "end": 2.7},
        {"word": " sous", "start": 2.7, "end": 2.9},
        {"word": "-titres", "start": 2.9, "end": 3.2},
        {"word": " marchent!", "start": 3.2, "end": 3.6},
    ]
    cues = _words_to_cues(words, max_chars_per_cue=80, max_duration=5.5)
    assert len(cues) == 2
    assert cues[0][2] == "Bonjour tout le monde."
    assert cues[1][2] == "Les sous-titres marchent!"


def test_status_endpoint() -> None:
    client = TestClient(app)
    resp = client.get("/api/status")
    assert resp.status_code == 200
    body = resp.json()
    assert len(body["languages"]) == 3
    assert body["manifest_url"].endswith("/manifest.json")
    assert worker is not None
