from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class LanguageConfig:
    code: str            # ISO 639-1 used by Whisper ("fr", "en", "he")
    stremio_code: str    # ISO 639-2 used by Stremio ("fra", "eng", "heb")
    name: str            # Display name
    audio_tags: frozenset[str] = field(default_factory=frozenset)


SUPPORTED_LANGUAGES: dict[str, LanguageConfig] = {
    "fr": LanguageConfig(
        code="fr",
        stremio_code="fra",
        name="French",
        audio_tags=frozenset({"fr", "fra", "fre", "french", "français", "francais"}),
    ),
    "en": LanguageConfig(
        code="en",
        stremio_code="eng",
        name="English",
        audio_tags=frozenset({"en", "eng", "english"}),
    ),
    "he": LanguageConfig(
        code="he",
        stremio_code="heb",
        name="Hebrew",
        audio_tags=frozenset({"he", "heb", "iw", "hebrew", "עברית"}),
    ),
}

# Reverse lookup from Stremio 3-letter code to 2-letter code
STREMIO_TO_LANG: dict[str, str] = {
    cfg.stremio_code: code for code, cfg in SUPPORTED_LANGUAGES.items()
}


@dataclass
class Settings:
    host: str = os.getenv("AUTO_SUBS_HOST", "0.0.0.0")
    port: int = int(os.getenv("AUTO_SUBS_PORT", "7123"))
    stremio_server_url: str = os.getenv("STREMIO_SERVER_URL", "http://127.0.0.1:11470").rstrip("/")
    whisper_model: str = os.getenv("WHISPER_MODEL", "mlx-community/whisper-large-v3-turbo")
    data_dir: Path = Path(os.getenv("AUTO_SUBS_DATA_DIR", str(Path(__file__).resolve().parent.parent / "data")))
    media_dir: Path | None = (
        Path(os.getenv("AUTO_SUBS_MEDIA_DIR")) if os.getenv("AUTO_SUBS_MEDIA_DIR") else None
    )
    public_base_url: str | None = os.getenv("PUBLIC_BASE_URL")
    max_line_chars: int = int(os.getenv("AUTO_SUBS_MAX_LINE_CHARS", "42"))
    max_lines_per_cue: int = int(os.getenv("AUTO_SUBS_MAX_LINES", "2"))
    max_cue_duration: float = float(os.getenv("AUTO_SUBS_MAX_CUE_DURATION", "5.5"))

    @property
    def cache_dir(self) -> Path:
        return self.data_dir / "subs"

    @property
    def tmp_dir(self) -> Path:
        return self.data_dir / "tmp"

    @property
    def db_path(self) -> Path:
        return self.data_dir / "state.db"

    def ensure_dirs(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.tmp_dir.mkdir(parents=True, exist_ok=True)


settings = Settings()
