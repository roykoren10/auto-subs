# Auto-Subs

A local **Stremio subtitle addon** powered by **`mlx-whisper`** on Apple Silicon that generates **verbatim, tightly synced subtitles** in **French, English, and Hebrew** directly from a video's audio track.

Built to solve a common language-learning problem: official subtitles on movies and dubbed shows rarely match what is actually spoken. Auto-Subs transcribes the real spoken audio locally on your Mac, caches the `.srt` by `videoHash`, and serves it natively inside Stremio.

---

## Features

- **Native Stremio Addon** — Adds **French (`fra`)**, **English (`eng`)**, and **Hebrew (`heb`)** subtitle tracks directly inside Stremio's subtitle menu.
- **On-Demand Active Stream Discovery** — Automatically inspects Stremio's local streaming server (`http://127.0.0.1:11470/stats.json`) to find the active stream, extracts the matching audio track via `ffmpeg`, and transcribes it locally.
- **Fast on Apple Silicon** — Uses `mlx-whisper` (`mlx-community/whisper-large-v3-turbo` by default) running on Apple Metal GPU (~1 min for a 45-min episode on M4 Pro).
- **Smart Audio Track Selection** — Automatically picks the French, English, or Hebrew audio track using `ffprobe` when a video has multiple audio streams.
- **Permanent Local Cache** — Generated `.srt` files are cached by `videoHash` / `filename` so rewatches load instantly.
- **Local Web Dashboard** (`http://127.0.0.1:7000`) — Monitor live extraction/transcription progress, view active Stremio streams, download `.srt` files, or manually transcribe local video files and URLs.

---

## Requirements

- **macOS on Apple Silicon** (M1/M2/M3/M4)
- **Python 3.11+**
- **FFmpeg** (`brew install ffmpeg`)
- **Stremio Desktop** (running its local streaming server on `127.0.0.1:11470`)

---

## Quick Start

```bash
git clone https://github.com/roykoren10/auto-subs.git
cd auto-subs

# Install ffmpeg if you don't have it yet
brew install ffmpeg

# Create virtual environment and install dependencies
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Start the addon & dashboard
python run.py
```

Then open **`http://127.0.0.1:7000`** in your browser and click **Install in Stremio** (or paste `http://127.0.0.1:7000/manifest.json` into Stremio's Addons search bar).

---

## How to Use in Stremio

1. Start playing a video in Stremio Desktop.
2. Open the **Subtitles** menu and pick **French**, **English**, or **Hebrew** under **Auto-Subs**.
3. **First time for that video:** Auto-Subs starts extracting the audio and transcribing it in the background (progress is visible at `http://127.0.0.1:7000`) and displays a short status notice in the player.
4. Once finished (~1–2 minutes for an episode), toggle/re-select the subtitle track — the verbatim `.srt` loads immediately and stays cached for future playback.

> **Tip (Local Media Folder):** If your videos already live on disk on your Mac/server, set `AUTO_SUBS_MEDIA_DIR=/path/to/videos` before starting `run.py` so Auto-Subs reads directly from disk even faster.

---

## Configuration (Environment Variables)

| Variable | Default | Description |
| :--- | :--- | :--- |
| `AUTO_SUBS_HOST` | `0.0.0.0` | Bind host (`0.0.0.0` lets Stremio on your TV/LAN connect too) |
| `AUTO_SUBS_PORT` | `7000` | HTTP server port |
| `STREMIO_SERVER_URL` | `http://127.0.0.1:11470` | Stremio local streaming server URL |
| `WHISPER_MODEL` | `mlx-community/whisper-large-v3-turbo` | Hugging Face MLX Whisper model repo |
| `AUTO_SUBS_DATA_DIR` | `./data` | Directory for SQLite state and cached `.srt` files |
| `AUTO_SUBS_MEDIA_DIR` | *(unset)* | Optional local folder to match files directly on disk |
| `PUBLIC_BASE_URL` | *(auto-detected)* | Override base URL returned in subtitle responses (e.g. LAN IP) |
| `AUTO_SUBS_MAX_LINE_CHARS` | `42` | Max characters per subtitle line |
| `AUTO_SUBS_MAX_LINES` | `2` | Max lines per subtitle cue |
| `AUTO_SUBS_MAX_CUE_DURATION` | `5.5` | Max seconds per subtitle cue |

---

## Project Structure

```text
auto-subs/
├── app/
│   ├── config.py        # Settings and supported languages (fr, en, he)
│   ├── models.py        # SQLite state store for videos and jobs
│   ├── stremio.py       # 127.0.0.1:11470 stream discovery + OpenSubtitles videoHash
│   ├── audio.py         # ffprobe track selection + ffmpeg 16kHz mono WAV extraction
│   ├── transcriber.py   # mlx-whisper transcription + clean word-aligned SRT builder
│   ├── worker.py        # Deduplicated FIFO background worker
│   ├── main.py          # FastAPI Stremio addon routes + Dashboard API
│   └── static/
│       └── index.html   # Local web dashboard
├── tests/
│   └── test_addon.py    # Automated tests for addon routes, matching, and formatting
├── run.py               # Entrypoint
└── requirements.txt
```
