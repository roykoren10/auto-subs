from __future__ import annotations

import re
import textwrap
from pathlib import Path
from typing import Any

import mlx_whisper
import pysubs2

from app.config import settings

# Common Whisper hallucination artifacts during silence / credits / music
_HALLUCINATION_PATTERNS = [
    re.compile(r"^\s*sous[- ]?titrag?e.*$", re.IGNORECASE),
    re.compile(r"^\s*merci d['’]avoir regard[ée].*$", re.IGNORECASE),
    re.compile(r"^\s*thank you for watching\.?\s*$", re.IGNORECASE),
    re.compile(r"^\s*thanks for watching\.?\s*$", re.IGNORECASE),
    re.compile(r"^\s*amara\.org.*$", re.IGNORECASE),
    re.compile(r"^\s*[\[\(♪♫🎵🎶\s\.\-\*]+\s*$"),
]

_SENTENCE_END_RE = re.compile(r"[.!?…»\"']$")
_SOFT_BREAK_RE = re.compile(r"[,;:—–]$")


def _is_hallucination(text: str) -> bool:
    clean = text.strip()
    if not clean:
        return True
    return any(p.match(clean) for p in _HALLUCINATION_PATTERNS)


def _wrap_lines(text: str, max_chars: int, max_lines: int) -> str:
    wrapped = textwrap.wrap(text.strip(), width=max_chars, break_long_words=False)
    if not wrapped:
        return ""
    if len(wrapped) <= max_lines:
        return "\n".join(wrapped)
    # Merge overflow onto the last line rather than dropping words
    head = wrapped[: max_lines - 1]
    tail = " ".join(wrapped[max_lines - 1 :])
    return "\n".join([*head, tail])


def _words_to_cues(
    words: list[dict[str, Any]],
    *,
    max_chars_per_cue: int,
    max_duration: float,
) -> list[tuple[float, float, str]]:
    """Group word-level timestamps into readable subtitle cues aligned to speech."""
    cues: list[tuple[float, float, str]] = []
    buf_words: list[str] = []
    cue_start: float | None = None
    cue_end: float = 0.0

    def flush() -> None:
        nonlocal buf_words, cue_start, cue_end
        if not buf_words or cue_start is None:
            buf_words = []
            cue_start = None
            return
        text = " ".join(buf_words).strip()
        # Normalize spaces before French punctuation slightly while keeping readability
        text = re.sub(r"\s+", " ", text)
        if text and not _is_hallucination(text):
            start = max(0.0, cue_start)
            end = max(start + 0.35, cue_end)
            cues.append((start, end, text))
        buf_words = []
        cue_start = None

    for w in words:
        raw_token = str(w.get("word") or "")
        token = raw_token.strip()
        if not token:
            continue
        w_start = float(w.get("start") or 0.0)
        w_end = float(w.get("end") or w_start + 0.1)

        # Attach punctuation/hyphen continuations directly to the preceding word
        is_continuation = bool(buf_words) and (
            (not raw_token[:1].isspace() and raw_token[:1] in "-'’.,!?;:")
            or token.startswith("-")
        )
        if is_continuation:
            buf_words[-1] = buf_words[-1] + token
            cue_end = w_end
            if _SENTENCE_END_RE.search(token) and len(" ".join(buf_words)) >= 18:
                flush()
            continue

        if cue_start is None:
            cue_start = w_start

        # Flush on a noticeable speech pause (>0.8s)
        if buf_words and (w_start - cue_end) > 0.8:
            flush()
            cue_start = w_start

        candidate_text = " ".join([*buf_words, token])
        candidate_dur = w_end - cue_start

        # Break before overflowing length or duration
        if buf_words and (
            len(candidate_text) > max_chars_per_cue or candidate_dur > max_duration
        ):
            flush()
            cue_start = w_start

        buf_words.append(token)
        cue_end = w_end

        # Prefer breaking right after sentence-ending punctuation
        if _SENTENCE_END_RE.search(token) and len(" ".join(buf_words)) >= 18:
            flush()
        elif (
            _SOFT_BREAK_RE.search(token)
            and len(" ".join(buf_words)) >= int(max_chars_per_cue * 0.65)
        ):
            flush()

    flush()
    return cues


def transcribe_wav_to_cues(
    wav_path: Path,
    *,
    language: str,
    time_offset: float = 0.0,
    model_name: str | None = None,
) -> list[tuple[float, float, str]]:
    """Transcribe a 16kHz mono WAV file and return offset subtitle cues (start, end, text)."""
    model = model_name or settings.whisper_model
    result = mlx_whisper.transcribe(
        str(wav_path),
        path_or_hf_repo=model,
        language=language,
        task="transcribe",
        word_timestamps=True,
        condition_on_previous_text=False,
        no_speech_threshold=0.6,
        compression_ratio_threshold=2.2,
        logprob_threshold=-1.0,
        verbose=False,
    )

    max_chars_per_cue = settings.max_line_chars * settings.max_lines_per_cue
    all_words: list[dict[str, Any]] = []
    fallback_segments: list[tuple[float, float, str]] = []

    for seg in result.get("segments") or []:
        seg_words = seg.get("words") or []
        if seg_words:
            all_words.extend(seg_words)
        else:
            text = str(seg.get("text") or "").strip()
            if text and not _is_hallucination(text):
                fallback_segments.append(
                    (float(seg.get("start") or 0.0), float(seg.get("end") or 0.0), text)
                )

    cues = (
        _words_to_cues(
            all_words,
            max_chars_per_cue=max_chars_per_cue,
            max_duration=settings.max_cue_duration,
        )
        if all_words
        else fallback_segments
    )

    return [(start + time_offset, end + time_offset, text) for start, end, text in cues]


def write_cues_to_srt(
    cues: list[tuple[float, float, str]],
    output_srt: Path,
    *,
    trailing_notice: tuple[float, str] | None = None,
) -> Path:
    """Atomically write subtitle cues (and an optional trailing progress notice) to an .srt file."""
    subs = pysubs2.SSAFile()

    for idx, (start, end, text) in enumerate(cues):
        if idx + 1 < len(cues):
            next_start = cues[idx + 1][0]
            if end > next_start:
                end = max(start + 0.25, next_start - 0.02)

        formatted = _wrap_lines(text, settings.max_line_chars, settings.max_lines_per_cue)
        if not formatted:
            continue

        subs.append(
            pysubs2.SSAEvent(
                start=int(round(start * 1000)),
                end=int(round(end * 1000)),
                text=formatted.replace("\n", r"\N"),
            )
        )

    if trailing_notice is not None:
        notice_start, notice_text = trailing_notice
        subs.append(
            pysubs2.SSAEvent(
                start=int(round(max(0.0, notice_start) * 1000)),
                end=int(round(5 * 3600 * 1000)),
                text=notice_text.replace("\n", r"\N"),
            )
        )

    output_srt.parent.mkdir(parents=True, exist_ok=True)
    tmp_srt = output_srt.with_suffix(".srt.tmp")
    subs.save(str(tmp_srt), format_="srt", encoding="utf-8")
    tmp_srt.replace(output_srt)
    return output_srt


def transcribe_to_srt(
    wav_path: Path,
    output_srt: Path,
    *,
    language: str,
    model_name: str | None = None,
) -> Path:
    """Transcribe a 16kHz mono WAV file using mlx-whisper and write a cleanly formatted .srt."""
    cues = transcribe_wav_to_cues(wav_path, language=language, model_name=model_name)
    return write_cues_to_srt(cues, output_srt)


def build_status_srt(message: str) -> str:
    """Return a valid SRT showing a status notice at any timestamp in the video."""
    return f"1\n00:00:00,000 --> 05:00:00,000\n{message}\n"
