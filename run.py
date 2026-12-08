from __future__ import annotations

import uvicorn

from app.config import settings


def main() -> None:
    print(f"Auto-Subs starting on http://127.0.0.1:{settings.port}")
    print(f"Stremio manifest URL: http://127.0.0.1:{settings.port}/manifest.json")
    print(f"Whisper model:        {settings.whisper_model}")
    uvicorn.run(
        "app.main:app",
        host=settings.host,
        port=settings.port,
        reload=False,
        log_level="info",
    )


if __name__ == "__main__":
    main()
