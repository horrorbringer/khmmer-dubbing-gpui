"""Speech-to-text transcription using local faster-whisper or cloud ASR APIs."""

from __future__ import annotations

import base64
from collections.abc import Callable
from functools import lru_cache
import inspect
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import time
from typing import Any

import numpy as np

from pipeline.audio import get_wav_duration, load_pcm16_mono_wav, run_ffmpeg
from pipeline.device import resolve_ctranslate2_device

ASR_BACKENDS: tuple[str, ...] = ("local", "groq", "openai", "gemini")

ASR_BACKEND_DEFAULTS: dict[str, dict[str, str]] = {
    "local": {"model": "base", "base_url": ""},
    "groq": {
        "model": "whisper-large-v3-turbo",
        "base_url": "https://api.groq.com/openai/v1",
    },
    "openai": {
        "model": "whisper-1",
        "base_url": "https://api.openai.com/v1",
    },
    "gemini": {
        "model": "gemini-2.5-flash",
        "base_url": "https://generativelanguage.googleapis.com/v1beta",
    },
}

MAX_CLOUD_UPLOAD_BYTES = 24 * 1024 * 1024
MAX_GEMINI_INLINE_BYTES = 14 * 1024 * 1024
DEFAULT_GEMINI_ASR_MODEL = "gemini-2.5-flash"
_TRANSIENT_HTTP_STATUS_CODES = {429, 500, 502, 503, 504}

_AUDIO_MIME_TYPES: dict[str, str] = {
    ".wav": "audio/wav",
    ".mp3": "audio/mpeg",
    ".m4a": "audio/mp4",
    ".ogg": "audio/ogg",
    ".flac": "audio/flac",
    ".webm": "audio/webm",
}

_LANGUAGE_NAME_TO_CODE: dict[str, str] = {
    "english": "en",
    "khmer": "km",
    "central khmer": "km",
    "chinese": "zh",
    "mandarin": "zh",
    "cantonese": "zh",
    "japanese": "ja",
    "korean": "ko",
    "thai": "th",
    "vietnamese": "vi",
    "french": "fr",
    "spanish": "es",
    "german": "de",
    "indonesian": "id",
    "malay": "ms",
    "lao": "lo",
    "burmese": "my",
    "russian": "ru",
}


def normalize_asr_backend(backend: str | None) -> str:
    """Validate and normalize an ASR backend identifier."""
    normalized = (backend or "local").strip().lower()
    if normalized not in ASR_BACKENDS:
        raise ValueError(
            f"Unsupported ASR backend '{backend}'. "
            f"Expected one of: {', '.join(ASR_BACKENDS)}."
        )
    return normalized


def resolve_asr_model(backend: str | None, model_size: str | None = None) -> str:
    """Resolve the effective model name for the selected ASR backend."""
    resolved_backend = normalize_asr_backend(backend)
    cleaned = (model_size or "").strip()
    if cleaned:
        return cleaned
    return ASR_BACKEND_DEFAULTS[resolved_backend]["model"]


def _normalize_detected_language(
    raw_language: Any,
    fallback: str | None = None,
) -> str | None:
    """Normalize verbose language names (e.g. 'english') to short ISO codes."""
    cleaned = str(raw_language or "").strip()
    if not cleaned:
        return fallback
    lowered = cleaned.lower()
    if lowered in _LANGUAGE_NAME_TO_CODE:
        return _LANGUAGE_NAME_TO_CODE[lowered]
    if "-" in lowered and len(lowered.split("-", 1)[0]) in (2, 3):
        return lowered.split("-", 1)[0]
    return lowered


def _parse_timestamp_seconds(value: Any) -> float:
    """Parse numeric seconds or MM:SS / HH:MM:SS timestamp strings."""
    if isinstance(value, (int, float)):
        return max(0.0, float(value))
    text = str(value or "").strip()
    if not text:
        raise ValueError("Empty timestamp value.")
    if ":" not in text:
        return max(0.0, float(text))
    parts = [float(p) for p in text.split(":")]
    if len(parts) == 2:
        return max(0.0, parts[0] * 60.0 + parts[1])
    if len(parts) == 3:
        return max(0.0, parts[0] * 3600.0 + parts[1] * 60.0 + parts[2])
    raise ValueError(f"Unrecognized timestamp format: {value!r}")


def _extract_gemini_key_from_llm_env() -> str:
    """Reuse Gemini API key from KHMER_DUB_LLM_CONFIG when configured for Gemini."""
    raw = os.environ.get("KHMER_DUB_LLM_CONFIG", "").strip()
    if not raw:
        return ""
    try:
        parsed = json.loads(raw)
    except Exception:
        return ""
    if not isinstance(parsed, dict):
        return ""
    provider = str(parsed.get("provider") or "gemini").strip().lower()
    if provider != "gemini":
        return ""
    return str(parsed.get("api_key") or parsed.get("apiKey") or "").strip()


def _resolve_cloud_asr_config(
    backend: str,
    model: str | None = None,
    base_url: str | None = None,
    asr_config: dict[str, Any] | None = None,
) -> dict[str, str]:
    """Resolve cloud ASR endpoint, model, and API key from args + environment."""
    resolved_backend = normalize_asr_backend(backend)
    if resolved_backend == "local":
        raise ValueError("Cloud ASR config requested for local backend.")

    merged: dict[str, Any] = {}
    env_raw = os.environ.get("KHMER_DUB_ASR_CONFIG", "").strip()
    if env_raw:
        try:
            parsed_env = json.loads(env_raw)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid KHMER_DUB_ASR_CONFIG JSON: {exc}") from exc
        if isinstance(parsed_env, dict):
            env_backend = str(parsed_env.get("backend") or "").strip().lower()
            if not env_backend or env_backend == resolved_backend:
                merged.update(parsed_env)

    if asr_config:
        cfg_backend = str(asr_config.get("backend") or "").strip().lower()
        if not cfg_backend or cfg_backend == resolved_backend:
            merged.update({k: v for k, v in asr_config.items() if v is not None})

    defaults = ASR_BACKEND_DEFAULTS[resolved_backend]
    resolved_model = (
        (model or "").strip()
        or str(merged.get("model") or "").strip()
        or defaults["model"]
    )
    resolved_base_url = (
        (base_url or "").strip()
        or str(merged.get("base_url") or merged.get("baseUrl") or "").strip()
        or defaults["base_url"]
    ).rstrip("/")

    api_key = str(
        merged.get("api_key")
        or merged.get("apiKey")
        or os.environ.get("KHMER_DUB_ASR_API_KEY")
        or ""
    ).strip()
    if not api_key:
        if resolved_backend == "groq":
            api_key = os.environ.get("GROQ_API_KEY", "").strip()
        elif resolved_backend == "openai":
            api_key = os.environ.get("OPENAI_API_KEY", "").strip()
        elif resolved_backend == "gemini":
            api_key = (
                os.environ.get("GEMINI_API_KEY", "").strip()
                or _extract_gemini_key_from_llm_env()
            )

    if resolved_backend == "groq" and not api_key and resolved_base_url.startswith(
        "https://api.groq.com"
    ):
        raise ValueError(
            "Groq ASR requires an API key (set GROQ_API_KEY or configure Cloud ASR in Settings)."
        )
    if resolved_backend == "openai" and not api_key and resolved_base_url.startswith(
        "https://api.openai.com"
    ):
        raise ValueError(
            "OpenAI ASR requires an API key (set OPENAI_API_KEY or configure Cloud ASR in Settings)."
        )
    if resolved_backend == "gemini" and not api_key:
        raise ValueError(
            "Gemini ASR requires an API key (set GEMINI_API_KEY or configure Gemini in Settings)."
        )

    return {
        "backend": resolved_backend,
        "model": resolved_model,
        "base_url": resolved_base_url,
        "api_key": api_key,
    }


def _prepare_upload_audio(
    audio_path: Path,
    max_bytes: int,
    tmp_dir: Path,
) -> tuple[Path, str]:
    """Return an audio file under max_bytes, compressing to mono MP3 via FFmpeg if needed."""
    suffix = audio_path.suffix.lower()
    file_size = audio_path.stat().st_size
    if suffix in _AUDIO_MIME_TYPES and file_size <= max_bytes:
        return audio_path, _AUDIO_MIME_TYPES[suffix]

    print(
        f"[asr] Audio size ({file_size / (1024 * 1024):.1f} MB) exceeds "
        f"{max_bytes / (1024 * 1024):.1f} MB limit; compressing to MP3 via FFmpeg...",
        file=sys.stderr,
        flush=True,
    )
    for bitrate in ("64k", "32k", "24k"):
        mp3_path = tmp_dir / f"upload_{bitrate}.mp3"
        cmd = [
            "ffmpeg",
            "-y",
            "-i",
            str(audio_path),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-c:a",
            "libmp3lame",
            "-b:a",
            bitrate,
            str(mp3_path),
        ]
        run_ffmpeg(cmd, f"compressing '{audio_path.name}' to {bitrate} MP3 for cloud ASR")
        if mp3_path.is_file() and mp3_path.stat().st_size <= max_bytes:
            return mp3_path, "audio/mpeg"

    raise RuntimeError(
        f"Audio file '{audio_path.name}' still exceeds the "
        f"{max_bytes / (1024 * 1024):.1f} MB upload limit after MP3 compression."
    )


def _probe_audio_duration(audio_path: Path) -> float:
    """Return WAV duration in seconds when available, else 0.0."""
    if audio_path.suffix.lower() == ".wav":
        try:
            return get_wav_duration(audio_path)
        except Exception:
            return 0.0
    return 0.0


_ASR_RETRY_IN_RE = re.compile(r"retry\s+in\s+([0-9]+(?:\.[0-9]+)?)\s*(ms|s)\b", re.IGNORECASE)
_ASR_RETRY_DELAY_RE = re.compile(r"^([0-9]+(?:\.[0-9]+)?)s$", re.IGNORECASE)


def _retry_delay_seconds(attempt: int, resp: Any | None = None) -> float:
    """Compute bounded exponential backoff, honoring Retry-After and Gemini RetryInfo."""
    is_rate_limit = getattr(resp, "status_code", None) == 429
    max_wait = 65.0 if is_rate_limit else 15.0
    if resp is not None:
        headers = getattr(resp, "headers", None)
        if headers:
            raw_after = headers.get("retry-after") or headers.get("Retry-After")
            if raw_after is not None:
                try:
                    return max(0.5, min(max_wait, float(str(raw_after).strip())))
                except ValueError:
                    pass
        if is_rate_limit:
            try:
                data = resp.json()
            except Exception:
                data = None
            if isinstance(data, dict):
                err = data.get("error")
                if isinstance(err, dict):
                    details = err.get("details")
                    if isinstance(details, list):
                        for item in details:
                            raw_delay = item.get("retryDelay") if isinstance(item, dict) else None
                            if isinstance(raw_delay, str):
                                m = _ASR_RETRY_DELAY_RE.match(raw_delay.strip())
                                if m:
                                    return max(1.0, min(max_wait, float(m.group(1)) + 0.5))
                    m = _ASR_RETRY_IN_RE.search(str(err.get("message") or ""))
                    if m:
                        val = float(m.group(1))
                        secs = val / 1000.0 if m.group(2).lower() == "ms" else val
                        return max(1.0, min(max_wait, secs + 0.5))
    return min(max_wait, 2.0 * (2**attempt))


def _extract_http_error(resp: Any) -> str:
    """Extract a concise error message from a failed HTTP response."""
    try:
        data = resp.json()
        err = data.get("error")
        if isinstance(err, dict) and err.get("message"):
            return str(err["message"])
        if err:
            return str(err)
        if data.get("message"):
            return str(data["message"])
    except Exception:
        pass
    return (getattr(resp, "text", "") or f"HTTP {resp.status_code}").strip()[:300]


def _request_with_retries(
    send_fn: Callable[[], Any],
    label: str,
    retries: int = 3,
) -> Any:
    """Execute an httpx request with retries on timeouts and transient HTTP errors."""
    import httpx

    for attempt in range(retries + 1):
        try:
            resp = send_fn()
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            if attempt < retries:
                print(
                    f"[asr] {label} request retry {attempt + 1}/{retries} ({exc})...",
                    file=sys.stderr,
                    flush=True,
                )
                time.sleep(_retry_delay_seconds(attempt))
                continue
            raise RuntimeError(f"{label} request failed after retries: {exc}") from exc

        if resp.status_code in _TRANSIENT_HTTP_STATUS_CODES and attempt < retries:
            print(
                f"[asr] {label} HTTP {resp.status_code}; retry {attempt + 1}/{retries}...",
                file=sys.stderr,
                flush=True,
            )
            time.sleep(_retry_delay_seconds(attempt, resp=resp))
            continue
        return resp

    raise RuntimeError(f"{label} request failed without a response.")  # pragma: no cover


_ASR_NORM_STRIP_RE = re.compile(
    r"[\s\.,!?;:\-–—…~\"'()\[\]{}。！？，、：「」『』《》〈〉«»“”។៕៖]+"
)
_INTRA_SEGMENT_LOOP_RE = re.compile(
    r"(.{2,32}?)(?:[\s,，.。!！?？、;；\-–—]*\1){3,}"
)


def _norm_asr_key(text: str) -> str:
    """Normalize ASR segment text for repetition-loop detection."""
    return _ASR_NORM_STRIP_RE.sub("", (text or "").strip().lower())


def _collapse_intra_segment_loop(text: str) -> str:
    """Collapse degenerate 4x+ phrase loops occurring inside a single ASR segment."""
    cleaned = (text or "").strip()
    if len(cleaned) < 8:
        return cleaned
    collapsed = _INTRA_SEGMENT_LOOP_RE.sub(lambda m: m.group(1).strip(), cleaned)
    return re.sub(r"[ \t]{2,}", " ", collapsed).strip()


def _is_low_confidence_hallucination(
    no_speech_prob: Any,
    avg_logprob: Any,
    compression_ratio: Any,
) -> bool:
    """Return True if Whisper segment confidence metrics indicate a silence/loop hallucination."""
    try:
        nsp = float(no_speech_prob) if no_speech_prob is not None else None
    except (TypeError, ValueError):
        nsp = None
    try:
        alp = float(avg_logprob) if avg_logprob is not None else None
    except (TypeError, ValueError):
        alp = None
    try:
        cr = float(compression_ratio) if compression_ratio is not None else None
    except (TypeError, ValueError):
        cr = None

    if cr is not None and cr >= 2.6:
        return True
    if nsp is not None and nsp >= 0.92:
        return True
    if nsp is not None and alp is not None:
        # Whisper computes no_speech_prob per 30s window, so dramatic speech over
        # loud BGM routinely hits nsp 0.82-0.90 with strong logprob (-0.4 to -0.95).
        if nsp >= 0.85 and alp <= -1.05:
            return True
        if nsp >= 0.50 and alp <= -1.35:
            return True
    return False


def _is_low_confidence_gap_segment(
    text: str,
    no_speech_prob: Any,
    avg_logprob: Any,
    compression_ratio: Any,
) -> bool:
    """Stricter quality gate for vad_filter=False gap-recovery segments."""
    if _is_hallucinated_gap_text(text):
        return True
    try:
        nsp = float(no_speech_prob) if no_speech_prob is not None else None
    except (TypeError, ValueError):
        nsp = None
    try:
        alp = float(avg_logprob) if avg_logprob is not None else None
    except (TypeError, ValueError):
        alp = None
    try:
        cr = float(compression_ratio) if compression_ratio is not None else None
    except (TypeError, ValueError):
        cr = None

    if cr is not None and cr >= 2.4:
        return True
    if nsp is not None and nsp >= 0.92:
        return True
    # Reject BGM singing / garbled noise recovered from non-dialogue gaps.
    if alp is not None and alp <= -1.30:
        return True
    if nsp is not None and alp is not None and nsp >= 0.50 and alp <= -1.05:
        return True
    # Reject uncertain single-character grunts/sighs (e.g. "嗯", "好", "噢", "6").
    cleaned = _ASR_NORM_STRIP_RE.sub("", text or "")
    if len(cleaned) <= 1 and (
        (nsp is not None and nsp >= 0.40) or (alp is not None and alp <= -0.75)
    ):
        return True
    return False


def dedupe_hallucinated_repetitions(
    segments: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Collapse Whisper/ASR repetition loops across consecutive and alternating segments.

    Removes classic non-speech / BGM hallucination loops:
    - Single-phrase runs (``A, A, A, ...``): 3+ consecutive identical lines collapse to 1
      (or 2 back-to-back identical longer sentences within <= 1.0s gap).
    - Alternating 2-line / 3-line ping-pong loops (``A, B, A, B, A, B, ...``): collapses
      repeated cycles down to the first single cycle.
    - Degenerate 4x+ repeated phrases inside a single segment.
    """
    if not segments:
        return segments

    # Pass 0: collapse 4x+ phrase loops inside any single segment.
    working: list[dict[str, Any]] = []
    for seg in segments:
        item = dict(seg)
        item["text"] = _collapse_intra_segment_loop(str(item.get("text") or ""))
        if item["text"]:
            working.append(item)

    def _collapse_consecutive(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        n = len(items)
        i = 0
        while i < n:
            key = _norm_asr_key(items[i].get("text", ""))
            if not key:
                out.append(items[i])
                i += 1
                continue
            j = i + 1
            while j < n and _norm_asr_key(items[j].get("text", "")) == key:
                j += 1
            run_len = j - i
            if run_len >= 3:
                # 3+ identical lines in a row -> ASR repetition loop; keep only the first.
                out.append(items[i])
            elif run_len == 2:
                gap = float(items[i + 1].get("start", 0.0)) - float(items[i].get("end", 0.0))
                if len(key) >= 6 and gap <= 1.0:
                    # Back-to-back duplicate sentence (chunk/VAD boundary overlap).
                    out.append(items[i])
                else:
                    out.append(items[i])
                    out.append(items[i + 1])
            else:
                out.append(items[i])
            i = j
        return out

    def _collapse_cycles(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        keys = [_norm_asr_key(seg.get("text", "")) for seg in items]
        n = len(items)
        i = 0
        while i < n:
            matched_cycle = False
            for period in (2, 3):
                if i + period * 2 >= n:
                    continue
                pattern = keys[i : i + period]
                if not all(pattern) or len(set(pattern)) < 2:
                    continue
                j = i + period
                while j < n and keys[j] == pattern[(j - i) % period]:
                    j += 1
                span = j - i
                # Require at least 2.5 cycles for period=2 (>=5 lines: A,B,A,B,A)
                # or 2.33 cycles for period=3 (>=7 lines: A,B,C,A,B,C,A).
                min_span = 5 if period == 2 else 7
                if span >= min_span:
                    out.extend(items[i : i + period])
                    i = j
                    matched_cycle = True
                    break
            if not matched_cycle:
                out.append(items[i])
                i += 1
        return out

    before = len(working)
    cleaned = _collapse_consecutive(working)
    cleaned = _collapse_cycles(cleaned)
    cleaned = _collapse_consecutive(cleaned)
    removed = before - len(cleaned)
    if removed > 0:
        print(
            f"[asr] Removed {removed} hallucinated duplicate/loop segment(s).",
            file=sys.stderr,
            flush=True,
        )
    return cleaned


def _normalize_segments(
    raw_segments: list[dict[str, Any]],
    duration: float,
    speaker_label: str,
) -> list[dict[str, Any]]:
    """Normalize raw timestamped segments into the M1 transcript schema."""
    segments: list[dict[str, Any]] = []
    for seg in raw_segments:
        if not isinstance(seg, dict):
            continue
        text = str(seg.get("text") or "").strip()
        if not text:
            continue
        if _is_low_confidence_hallucination(
            seg.get("no_speech_prob"),
            seg.get("avg_logprob"),
            seg.get("compression_ratio"),
        ):
            continue
        start = _parse_timestamp_seconds(seg.get("start", 0.0))
        end = _parse_timestamp_seconds(seg.get("end", start))
        if duration > 0:
            end = min(end, duration)
        segments.append(
            {
                "start": round(start, 3),
                "end": round(max(start, end), 3),
                "speaker": speaker_label,
                "text": text,
            }
        )
    return dedupe_hallucinated_repetitions(segments)


def _transcribe_openai_compatible(
    audio_path: Path,
    cfg: dict[str, str],
    language: str | None,
    speaker_label: str,
) -> dict[str, Any]:
    """Transcribe audio via an OpenAI-compatible /audio/transcriptions endpoint."""
    import httpx

    url = f"{cfg['base_url']}/audio/transcriptions"
    headers: dict[str, str] = {}
    if cfg["api_key"]:
        headers["Authorization"] = f"Bearer {cfg['api_key']}"

    form_data: dict[str, str] = {
        "model": cfg["model"],
        "response_format": "verbose_json",
        "timestamp_granularities[]": "segment",
    }
    if language:
        form_data["language"] = language

    fallback_duration = _probe_audio_duration(audio_path)
    label = f"{cfg['backend'].upper()} ASR"

    with tempfile.TemporaryDirectory(prefix="khmer_dub_asr_") as tmp_dir:
        upload_path, mime_type = _prepare_upload_audio(
            audio_path, MAX_CLOUD_UPLOAD_BYTES, Path(tmp_dir)
        )
        print(
            f"[asr] Uploading {upload_path.name} "
            f"({upload_path.stat().st_size / 1024:.0f} KB) to {cfg['backend']} "
            f"({cfg['model']})...",
            file=sys.stderr,
            flush=True,
        )
        timeout = httpx.Timeout(300.0, connect=20.0)

        def _send() -> Any:
            with upload_path.open("rb") as fh:
                return httpx.post(
                    url,
                    headers=headers,
                    data=form_data,
                    files={"file": (upload_path.name, fh, mime_type)},
                    timeout=timeout,
                )

        resp = _request_with_retries(_send, label=label)

    if resp.status_code >= 400:
        raise RuntimeError(
            f"{label} error ({resp.status_code}): {_extract_http_error(resp)}"
        )

    data = resp.json()
    duration = float(data.get("duration") or fallback_duration or 0.0)
    raw_segments = data.get("segments")
    segments: list[dict[str, Any]] = []
    if isinstance(raw_segments, list) and raw_segments:
        segments = _normalize_segments(raw_segments, duration, speaker_label)
    else:
        full_text = str(data.get("text") or "").strip()
        if full_text:
            seg_end = round(max(duration, 0.1), 3)
            segments = [
                {
                    "start": 0.0,
                    "end": seg_end,
                    "speaker": speaker_label,
                    "text": full_text,
                }
            ]

    if duration <= 0.0 and segments:
        duration = segments[-1]["end"]

    detected_language = _normalize_detected_language(
        data.get("language"), fallback=language
    )
    print(
        f"[asr] {label} finished: {len(segments)} segment(s) "
        f"(language={detected_language}, duration={duration:.1f}s).",
        file=sys.stderr,
        flush=True,
    )
    return {
        "language": detected_language,
        "language_probability": 1.0 if detected_language else 0.0,
        "duration": round(duration, 3),
        "model": cfg["model"],
        "backend": cfg["backend"],
        "segments": segments,
    }


def _parse_gemini_asr_json(raw_text: str) -> tuple[str | None, list[dict[str, Any]]]:
    """Parse structured JSON segments returned by Gemini ASR."""
    cleaned = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    parsed = json.loads(cleaned)
    detected_language: str | None = None
    if isinstance(parsed, dict):
        raw_lang = parsed.get("language")
        if raw_lang:
            detected_language = _normalize_detected_language(raw_lang)
        items = parsed.get("segments")
    elif isinstance(parsed, list):
        items = parsed
    else:
        raise ValueError("Gemini ASR response JSON must be an object or array.")

    if not isinstance(items, list):
        raise ValueError("Gemini ASR response missing 'segments' array.")
    return detected_language, items


def _transcribe_gemini(
    audio_path: Path,
    cfg: dict[str, str],
    language: str | None,
    speaker_label: str,
) -> dict[str, Any]:
    """Transcribe audio into timestamped JSON segments via the Gemini REST API."""
    import httpx

    fallback_duration = _probe_audio_duration(audio_path)
    raw_keys = [
        k.strip()
        for k in re.split(r"[\n\r,;]+", str(cfg.get("api_key") or ""))
        if k.strip()
    ]
    active_key = raw_keys[0] if raw_keys else str(cfg.get("api_key") or "").strip()
    headers = {
        "x-goog-api-key": active_key,
        "Content-Type": "application/json",
    }

    lang_hint = (
        f"The spoken language is '{language}'. "
        if language
        else "Detect the spoken language automatically. "
    )
    prompt = (
        "Transcribe ALL spoken dialogue in this audio verbatim in its original language "
        "(do not translate). "
        f"{lang_hint}"
        "Do NOT skip quiet dialogue, short exclamations, fast speech, or lines spoken "
        "over background music — cover the entire audio timeline from start to finish. "
        "NEVER repeat or loop the same phrase over silence, music, or non-speech sounds. "
        "Split the transcription into natural sentence/phrase segments with accurate "
        "`start` and `end` timestamps in seconds (numbers). "
        'Return JSON only matching {"language": "<iso-code>", '
        '"segments": [{"start": 0.0, "end": 2.5, "text": "..."}]}. '
        "If there is no speech, return an empty segments array."
    )

    with tempfile.TemporaryDirectory(prefix="khmer_dub_asr_gemini_") as tmp_dir:
        upload_path, mime_type = _prepare_upload_audio(
            audio_path, MAX_GEMINI_INLINE_BYTES, Path(tmp_dir)
        )
        print(
            f"[asr] Uploading {upload_path.name} "
            f"({upload_path.stat().st_size / 1024:.0f} KB) to Gemini "
            f"({cfg['model']})...",
            file=sys.stderr,
            flush=True,
        )
        audio_b64 = base64.b64encode(upload_path.read_bytes()).decode("ascii")

    payload = {
        "contents": [
            {
                "role": "user",
                "parts": [
                    {"text": prompt},
                    {"inlineData": {"mimeType": mime_type, "data": audio_b64}},
                ],
            }
        ],
        "generationConfig": {
            "responseMimeType": "application/json",
            "responseSchema": {
                "type": "OBJECT",
                "properties": {
                    "language": {"type": "STRING"},
                    "segments": {
                        "type": "ARRAY",
                        "items": {
                            "type": "OBJECT",
                            "properties": {
                                "start": {"type": "NUMBER"},
                                "end": {"type": "NUMBER"},
                                "text": {"type": "STRING"},
                            },
                            "required": ["start", "end", "text"],
                        },
                    },
                },
                "required": ["segments"],
            },
            "temperature": 0.1,
        },
    }

    timeout = httpx.Timeout(300.0, connect=20.0)
    used_model = cfg["model"]
    url = f"{cfg['base_url']}/models/{used_model}:generateContent"
    resp = _request_with_retries(
        lambda: httpx.post(url, headers=headers, json=payload, timeout=timeout),
        label="Gemini ASR",
    )
    if resp.status_code in {429, 503} and used_model != DEFAULT_GEMINI_ASR_MODEL:
        print(
            f"[asr] Gemini model '{used_model}' overloaded (HTTP {resp.status_code}); "
            f"falling back to '{DEFAULT_GEMINI_ASR_MODEL}'...",
            file=sys.stderr,
            flush=True,
        )
        used_model = DEFAULT_GEMINI_ASR_MODEL
        fallback_url = f"{cfg['base_url']}/models/{used_model}:generateContent"
        resp = _request_with_retries(
            lambda: httpx.post(
                fallback_url, headers=headers, json=payload, timeout=timeout
            ),
            label="Gemini ASR",
            retries=1,
        )

    if resp.status_code >= 400:
        raise RuntimeError(
            f"Gemini ASR error ({resp.status_code}): {_extract_http_error(resp)}"
        )

    data = resp.json()
    candidates = data.get("candidates") or []
    parts = ((candidates[0].get("content") or {}).get("parts") or []) if candidates else []
    raw_text = "".join(str(p.get("text") or "") for p in parts).strip()
    if not raw_text:
        raise RuntimeError("Gemini ASR returned an empty response.")

    parsed_lang, raw_segments = _parse_gemini_asr_json(raw_text)
    duration = fallback_duration
    segments = _normalize_segments(raw_segments, duration, speaker_label)
    if duration <= 0.0 and segments:
        duration = segments[-1]["end"]

    detected_language = parsed_lang or language
    print(
        f"[asr] Gemini ASR finished: {len(segments)} segment(s) "
        f"(language={detected_language}, duration={duration:.1f}s).",
        file=sys.stderr,
        flush=True,
    )
    return {
        "language": detected_language,
        "language_probability": 1.0 if detected_language else 0.0,
        "duration": round(duration, 3),
        "model": used_model,
        "backend": "gemini",
        "segments": segments,
    }


@lru_cache(maxsize=2)
def _load_whisper_model(
    model_size: str,
    device: str,
    compute_type: str,
    cpu_threads: int,
) -> Any:
    from faster_whisper import WhisperModel

    return WhisperModel(
        model_size,
        device=device,
        compute_type=compute_type,
        cpu_threads=cpu_threads,
    )


def _create_whisper_model(
    model_size: str,
    device: str,
    compute_type: str,
    cpu_threads: int | None = None,
) -> Any:
    """Instantiate a faster-whisper WhisperModel lazily with tuned CPU threads."""
    if device == "cpu":
        if cpu_threads is not None and cpu_threads > 0:
            resolved_threads = int(cpu_threads)
        else:
            cores = os.cpu_count() or 4
            resolved_threads = 2 if cores <= 4 else min(4, cores)
    else:
        resolved_threads = 0
    return _load_whisper_model(model_size, device, compute_type, resolved_threads)


DEFAULT_VAD_PARAMETERS: dict[str, Any] = {
    "threshold": 0.24,
    "min_speech_duration_ms": 120,
    "min_silence_duration_ms": 400,
    "speech_pad_ms": 200,
}

_WHISPER_HALLUCINATION_PHRASES: tuple[str, ...] = (
    "thank you for watching",
    "thanks for watching",
    "please subscribe",
    "like and subscribe",
    "subtitles by",
    "captioned by",
    "transcribed by",
    "谢谢观看",
    "謝謝觀看",
    "感谢观看",
    "感謝觀看",
    "谢谢收看",
    "謝謝收看",
    "谢谢大家观看",
    "謝謝大家觀看",
    "我们下次再见",
    "我們下次再見",
    "请不吝点赞",
    "請不吝點讚",
    "请订阅",
    "請訂閱",
    "字幕由",
    "字幕组",
    "字幕組",
    "中文字幕",
    "优优独播剧场",
    "amara.org",
    "字幕by",
    "索兰娅",
    "索蘭婭",
    "未经许可",
    "不得翻唱",
)


def _is_hallucinated_gap_text(text: str) -> bool:
    """Return True if recovered gap text looks like a classic Whisper silence hallucination."""
    cleaned = re.sub(r"[\s\.,!?;:\-–—…~\"'()\[\]{}。！？，、：「」『』]+", "", text or "").strip()
    if not cleaned:
        return True
    # Single repeated character (e.g. "あああ", "......", "哈哈哈" > 6x same char)
    if len(cleaned) >= 4 and len(set(cleaned)) == 1:
        return True
    lowered = (text or "").strip().lower()
    return any(phrase in lowered for phrase in _WHISPER_HALLUCINATION_PHRASES)


def _peak_window_rms(audio: np.ndarray, sample_rate: int = 16000, window_sec: float = 0.25) -> float:
    """Compute the peak short-window RMS energy of a mono float32 waveform."""
    if audio.size == 0:
        return 0.0
    win = max(1, int(sample_rate * window_sec))
    if audio.size <= win:
        return float(np.sqrt(np.mean(np.square(audio, dtype=np.float64))))
    step = max(1, win // 2)
    sq = np.square(audio, dtype=np.float64)
    cs = np.empty(sq.size + 1, dtype=np.float64)
    cs[0] = 0.0
    np.cumsum(sq, out=cs[1:])
    starts = np.arange(0, audio.size - win + 1, step)
    max_mean = float(np.max((cs[starts + win] - cs[starts]) / win))
    return float(np.sqrt(max(0.0, max_mean)))


def _compute_uncovered_timeline_gaps(
    segments: list[dict[str, Any]],
    audio_duration: float,
    min_gap_sec: float,
) -> list[tuple[float, float]]:
    """Return chronological timeline gaps >= min_gap_sec not covered by segments."""
    if audio_duration < min_gap_sec:
        return []
    ordered = sorted(
        (
            (max(0.0, float(seg["start"])), min(audio_duration, float(seg["end"])))
            for seg in segments
            if float(seg["end"]) > float(seg["start"])
        ),
        key=lambda item: item[0],
    )
    raw_gaps: list[tuple[float, float]] = []
    cursor = 0.0
    for seg_start, seg_end in ordered:
        if seg_start - cursor >= min_gap_sec:
            raw_gaps.append((cursor, seg_start))
        if seg_end > cursor:
            cursor = seg_end
    if audio_duration - cursor >= min_gap_sec:
        raw_gaps.append((cursor, audio_duration))
    return raw_gaps


def find_audible_speech_gaps(
    audio: np.ndarray,
    segments: list[dict[str, Any]],
    duration: float,
    sample_rate: int = 16000,
    min_gap_sec: float = 1.4,
    min_peak_rms: float = 0.015,
    max_gaps: int | None = None,
) -> list[tuple[float, float]]:
    """Find uncovered timeline gaps that still contain audible audio energy."""
    if audio.size == 0 or duration <= 0.0:
        return []

    audio_duration = min(duration, audio.size / float(sample_rate))
    raw_gaps = _compute_uncovered_timeline_gaps(segments, audio_duration, min_gap_sec)
    if not raw_gaps:
        return []

    default_cap = (
        min(14, max(6, int(audio_duration / 40.0)))
        if device == "cpu"
        else min(24, max(8, int(audio_duration / 25.0)))
    )
    limit = max(1, int(max_gaps)) if max_gaps is not None else default_cap

    scored_gaps: list[tuple[float, float, float]] = []
    for gap_start, gap_end in raw_gaps:
        # Split very long gaps into <=25s windows so Whisper stays accurate.
        win_start = gap_start
        while win_start < gap_end:
            win_end = min(gap_end, win_start + 25.0)
            if win_end - win_start >= min_gap_sec:
                s_idx = max(0, int(round(win_start * sample_rate)))
                e_idx = min(audio.size, int(round(win_end * sample_rate)))
                peak_rms = _peak_window_rms(audio[s_idx:e_idx], sample_rate=sample_rate)
                if peak_rms >= min_peak_rms:
                    scored_gaps.append((peak_rms, round(win_start, 3), round(win_end, 3)))
            win_start = win_end

    if not scored_gaps:
        return []

    # Prioritize the loudest gaps if there are many, then return in chronological order.
    scored_gaps.sort(key=lambda item: item[0], reverse=True)
    selected = [(s, e) for _, s, e in scored_gaps[:limit]]
    selected.sort(key=lambda item: item[0])
    return selected


def _find_vad_speech_recovery_windows(
    audio: np.ndarray,
    segments: list[dict[str, Any]],
    duration: float,
    sample_rate: int = 16000,
    min_gap_sec: float = 1.4,
    min_speech_sec: float = 0.65,
    min_peak_rms: float = 0.012,
    max_gaps: int | None = None,
    device: str = "cpu",
) -> list[tuple[float, float]] | None:
    """Locate uncovered human-speech islands using a single full-audio Silero VAD pass.

    Returns ``None`` if Silero VAD is unavailable (caller falls back to RMS gaps).
    Tightly trimming recovery windows around real VAD speech islands eliminates
    wasted retries on BGM/explosions and avoids leading-silence Whisper drift.
    """
    if audio.size == 0 or duration <= 0.0:
        return []
    if sample_rate != 16000:
        return None

    audio_duration = min(duration, audio.size / float(sample_rate))
    raw_gaps = _compute_uncovered_timeline_gaps(segments, audio_duration, min_gap_sec)
    if not raw_gaps:
        return []

    try:
        from faster_whisper import vad

        ts = vad.get_speech_timestamps(
            np.asarray(audio, dtype=np.float32),
            vad.VadOptions(
                threshold=0.20,
                min_speech_duration_ms=120,
                min_silence_duration_ms=350,
                speech_pad_ms=200,
            ),
        )
    except Exception:
        return None

    if not ts:
        return []

    vad_spans = [
        (float(item["start"]) / float(sample_rate), float(item["end"]) / float(sample_rate))
        for item in ts
        if float(item["end"]) > float(item["start"])
    ]
    default_cap = (
        min(14, max(6, int(audio_duration / 40.0)))
        if device == "cpu"
        else min(24, max(8, int(audio_duration / 25.0)))
    )
    limit = max(1, int(max_gaps)) if max_gaps is not None else default_cap

    candidates: list[tuple[float, float, float]] = []
    for gap_start, gap_end in raw_gaps:
        # Collect Silero VAD speech pieces falling inside this uncovered gap.
        clipped: list[tuple[float, float]] = []
        for vs, ve in vad_spans:
            if ve <= gap_start:
                continue
            if vs >= gap_end:
                break
            cs = max(gap_start, vs)
            ce = min(gap_end, ve)
            if ce - cs >= 0.30:
                clipped.append((cs, ce))
        if not clipped:
            continue

        # Merge nearby speech islands (pause <= 1.8s) into <=24s Whisper windows.
        groups: list[tuple[float, float, float]] = []
        cur_s, cur_e = clipped[0]
        cur_speech = cur_e - cur_s
        for cs, ce in clipped[1:]:
            if cs - cur_e <= 1.8 and (ce - cur_s) <= 24.0:
                cur_e = max(cur_e, ce)
                cur_speech += ce - cs
            else:
                groups.append((cur_s, cur_e, cur_speech))
                cur_s, cur_e, cur_speech = cs, ce, ce - cs
        groups.append((cur_s, cur_e, cur_speech))

        for gs, ge, speech_sec in groups:
            if speech_sec < min_speech_sec:
                continue
            pad_s = max(gap_start, gs - 0.25)
            pad_e = min(gap_end, ge + 0.25)
            win_s = pad_s
            while win_s < pad_e:
                win_e = min(pad_e, win_s + 24.0)
                if win_e - win_s >= 0.45:
                    s_idx = max(0, int(round(win_s * sample_rate)))
                    e_idx = min(audio.size, int(round(win_e * sample_rate)))
                    if _peak_window_rms(audio[s_idx:e_idx], sample_rate=sample_rate) >= min_peak_rms:
                        chunk_speech = min(speech_sec, win_e - win_s)
                        candidates.append((chunk_speech, round(win_s, 3), round(win_e, 3)))
                win_s = win_e

    if not candidates:
        return []

    # Rank by detected speech duration (not BGM volume), then sort chronologically.
    candidates.sort(key=lambda item: item[0], reverse=True)
    selected = [(s, e) for _, s, e in candidates[:limit]]
    selected.sort(key=lambda item: item[0])
    return selected


def _extract_whisper_segments(
    raw_segment_list: list[Any],
    duration: float,
    speaker_label: str,
    offset_sec: float = 0.0,
    max_end_sec: float | None = None,
    filter_hallucinations: bool = False,
) -> list[dict[str, Any]]:
    """Convert raw faster-whisper segment objects into normalized M1 dicts."""
    segments: list[dict[str, Any]] = []
    ceiling = duration if max_end_sec is None else min(duration, max_end_sec) if duration > 0 else max_end_sec
    for seg in raw_segment_list:
        text = str(getattr(seg, "text", "") or "").strip()
        if not text:
            continue
        if filter_hallucinations:
            if _is_low_confidence_gap_segment(
                text,
                getattr(seg, "no_speech_prob", None),
                getattr(seg, "avg_logprob", None),
                getattr(seg, "compression_ratio", None),
            ):
                continue
        elif _is_low_confidence_hallucination(
            getattr(seg, "no_speech_prob", None),
            getattr(seg, "avg_logprob", None),
            getattr(seg, "compression_ratio", None),
        ):
            continue
        words = getattr(seg, "words", None) or []
        valid_words = [
            (
                float(w.start),
                float(w.end),
                str(getattr(w, "word", "") or "").strip(),
            )
            for w in words
            if getattr(w, "start", None) is not None and getattr(w, "end", None) is not None
        ]
        if valid_words:
            # Guard against faster-whisper DTW stretching the first/last token
            # across 5-25s of leading/trailing music or silence.
            first_s, first_e, first_txt = valid_words[0]
            max_first = max(1.4, min(2.8, len(first_txt) * 0.45 + 0.7))
            if first_e - first_s > max_first:
                first_s = max(first_s, first_e - max_first)
            last_s, last_e, last_txt = valid_words[-1]
            max_last = max(1.4, min(2.8, len(last_txt) * 0.45 + 0.7))
            if last_e - last_s > max_last:
                last_e = min(last_e, last_s + max_last)
            local_start = max(0.0, first_s)
            local_end = max(local_start, last_e)
        else:
            local_start = max(0.0, float(seg.start))
            local_end = max(local_start, float(seg.end))
        start = max(0.0, offset_sec + local_start)
        end = max(start, offset_sec + local_end)
        if ceiling is not None and ceiling > 0:
            end = min(end, ceiling)
            if start >= ceiling:
                continue
        segments.append(
            {
                "start": round(start, 3),
                "end": round(max(start, end), 3),
                "speaker": speaker_label,
                "text": text,
            }
        )
    return segments


def _has_vad_speech(
    audio: np.ndarray,
    sample_rate: int = 16000,
    threshold: float = 0.15,
    min_speech_sec: float = 0.5,
) -> bool:
    """Pre-gate gap audio with Silero VAD to skip pure music/noise gaps quickly."""
    if audio.size == 0:
        return False
    if sample_rate != 16000:
        return True
    try:
        from faster_whisper import vad

        ts = vad.get_speech_timestamps(
            np.asarray(audio, dtype=np.float32),
            vad.VadOptions(
                threshold=threshold,
                min_speech_duration_ms=100,
                min_silence_duration_ms=300,
                speech_pad_ms=250,
            ),
        )
        speech_sec = sum((item["end"] - item["start"]) / float(sample_rate) for item in ts)
        return speech_sec >= min_speech_sec
    except Exception:
        return True


def _overlaps_existing_segment(
    seg_start: float,
    seg_end: float,
    existing: list[dict[str, Any]],
    max_overlap_ratio: float = 0.40,
) -> bool:
    """Return True if a recovered segment substantially overlaps an existing Pass-1 line."""
    dur = max(1e-6, seg_end - seg_start)
    for item in existing:
        es = float(item.get("start", 0.0))
        ee = float(item.get("end", es))
        ov = max(0.0, min(seg_end, ee) - max(seg_start, es))
        if ov / dur > max_overlap_ratio:
            return True
    return False


def _recover_missing_speech_gaps(
    model: Any,
    audio_input: np.ndarray,
    segments: list[dict[str, Any]],
    duration: float,
    language: str | None,
    speaker_label: str,
    sample_rate: int = 16000,
    device: str = "cpu",
) -> list[dict[str, Any]]:
    """Re-transcribe uncovered speech islands dropped by Pass-1 VAD using vad_filter=False."""
    vad_windows = _find_vad_speech_recovery_windows(
        audio=audio_input,
        segments=segments,
        duration=duration,
        sample_rate=sample_rate,
        device=device,
    )
    used_vad_windows = vad_windows is not None
    gaps = (
        vad_windows
        if vad_windows is not None
        else find_audible_speech_gaps(
            audio=audio_input,
            segments=segments,
            duration=duration,
            sample_rate=sample_rate,
        )
    )
    if not gaps:
        return segments

    print(
        f"[asr] Checking {len(gaps)} uncovered speech gap(s) for missed dialogue...",
        file=sys.stderr,
        flush=True,
    )
    recovered: list[dict[str, Any]] = []
    try:
        sig_params = inspect.signature(model.transcribe).parameters
    except (TypeError, ValueError):
        sig_params = {}

    for gap_start, gap_end in gaps:
        s_idx = max(0, int(round(gap_start * sample_rate)))
        e_idx = min(audio_input.size, int(round(gap_end * sample_rate)))
        if e_idx <= s_idx:
            continue
        slice_audio = audio_input[s_idx:e_idx]
        if not used_vad_windows and not _has_vad_speech(slice_audio, sample_rate=sample_rate):
            continue
        kwargs: dict[str, Any] = {
            "language": language,
            "vad_filter": False,
        }
        if "beam_size" in sig_params:
            kwargs["beam_size"] = 1 if device == "cpu" else 2
        if "word_timestamps" in sig_params:
            kwargs["word_timestamps"] = True
        if "condition_on_previous_text" in sig_params:
            kwargs["condition_on_previous_text"] = False
        if "no_speech_threshold" in sig_params:
            kwargs["no_speech_threshold"] = 0.80
        if "compression_ratio_threshold" in sig_params:
            kwargs["compression_ratio_threshold"] = 2.4
        if "repetition_penalty" in sig_params:
            kwargs["repetition_penalty"] = 1.05
        if "no_repeat_ngram_size" in sig_params:
            kwargs["no_repeat_ngram_size"] = 3
        if "temperature" in sig_params:
            kwargs["temperature"] = [0.0, 0.2]
        try:
            gap_raw, _gap_info = model.transcribe(slice_audio, **kwargs)
            gap_list = list(gap_raw)
        except Exception:
            continue
        gap_segs = _extract_whisper_segments(
            gap_list,
            duration=duration,
            speaker_label=speaker_label,
            offset_sec=gap_start,
            max_end_sec=gap_end,
            filter_hallucinations=True,
        )
        raw_count = len(gap_segs)
        if raw_count == 0:
            continue
        gap_segs = dedupe_hallucinated_repetitions(gap_segs)
        # If >=60% of a multi-segment gap collapsed as a repetition loop
        # (e.g. BGM singing/chant hallucinations), discard the entire loop.
        if raw_count >= 3 and len(gap_segs) <= raw_count * 0.4:
            continue
        for seg in gap_segs:
            if not _overlaps_existing_segment(
                float(seg["start"]), float(seg["end"]), segments
            ):
                recovered.append(seg)

    if not recovered:
        return segments

    print(
        f"[asr] Recovered {len(recovered)} missed segment(s) from {len(gaps)} speech gap(s).",
        file=sys.stderr,
        flush=True,
    )
    merged = list(segments) + recovered
    merged.sort(key=lambda item: (float(item["start"]), float(item["end"])))
    return merged


def _run_whisper_transcribe(
    model_size: str,
    audio_input: np.ndarray | str,
    language: str | None,
    device: str,
    compute_type: str,
    cpu_threads: int | None = None,
) -> tuple[list[Any], Any, Any]:
    """Load WhisperModel on the target device and run transcription."""
    print(
        f"[asr] Loading Whisper '{model_size}' on {device} ({compute_type})...",
        file=sys.stderr,
        flush=True,
    )
    create_kwargs: dict[str, Any] = {
        "model_size": model_size,
        "device": device,
        "compute_type": compute_type,
    }
    try:
        if cpu_threads is not None and "cpu_threads" in inspect.signature(_create_whisper_model).parameters:
            create_kwargs["cpu_threads"] = cpu_threads
    except (TypeError, ValueError):
        pass
    model = _create_whisper_model(**create_kwargs)
    print(
        f"[asr] Whisper '{model_size}' ready on {device}. Detecting speech...",
        file=sys.stderr,
        flush=True,
    )
    transcribe_kwargs: dict[str, Any] = {
        "language": language,
        "vad_filter": True,
    }
    try:
        sig_params = inspect.signature(model.transcribe).parameters
        if "beam_size" in sig_params:
            transcribe_kwargs["beam_size"] = 1 if device == "cpu" else 2
        if "word_timestamps" in sig_params:
            transcribe_kwargs["word_timestamps"] = True
        if "vad_parameters" in sig_params:
            transcribe_kwargs["vad_parameters"] = dict(DEFAULT_VAD_PARAMETERS)
        if "condition_on_previous_text" in sig_params:
            transcribe_kwargs["condition_on_previous_text"] = False
        if "no_speech_threshold" in sig_params:
            transcribe_kwargs["no_speech_threshold"] = 0.80
        if "compression_ratio_threshold" in sig_params:
            transcribe_kwargs["compression_ratio_threshold"] = 2.4
        if "repetition_penalty" in sig_params:
            transcribe_kwargs["repetition_penalty"] = 1.05
        if "no_repeat_ngram_size" in sig_params:
            transcribe_kwargs["no_repeat_ngram_size"] = 3
        if "temperature" in sig_params:
            transcribe_kwargs["temperature"] = [0.0, 0.2] if device == "cpu" else [0.0, 0.2, 0.4]
    except (TypeError, ValueError):
        pass

    raw_segments, info = model.transcribe(audio_input, **transcribe_kwargs)
    duration_total = float(getattr(info, "duration", 0.0) or 0.0)
    detected_lang = getattr(info, "language", language) or (language or "auto")
    print(
        f"[asr] Language={detected_lang}, duration={duration_total:.1f}s. Transcribing segments...",
        file=sys.stderr,
        flush=True,
    )
    raw_segment_list: list[Any] = []
    for seg in raw_segments:
        raw_segment_list.append(seg)
        count = len(raw_segment_list)
        if count == 1 or count % 5 == 0:
            preview = str(getattr(seg, "text", "")).strip().replace("\n", " ")[:48]
            print(
                f"[asr] Segment {count} ({float(seg.start):.1f}s-{float(seg.end):.1f}s): {preview}",
                file=sys.stderr,
                flush=True,
            )
    return raw_segment_list, info, model


def transcribe_audio(
    audio_path: Path,
    model_size: str | None = None,
    language: str | None = None,
    device: str = "auto",
    compute_type: str = "auto",
    speaker_label: str = "SPEAKER_00",
    backend: str = "local",
    base_url: str | None = None,
    asr_config: dict[str, Any] | None = None,
    audio_samples: np.ndarray | None = None,
    cpu_threads: int | None = None,
) -> dict[str, Any]:
    """Transcribe an audio file into timestamped segments with speaker placeholders."""
    resolved_backend = normalize_asr_backend(backend)
    if (audio_samples is None or resolved_backend != "local") and not audio_path.is_file():
        raise FileNotFoundError(f"Input audio file not found: {audio_path}")

    if resolved_backend in {"groq", "openai"}:
        cfg = _resolve_cloud_asr_config(
            resolved_backend,
            model=model_size,
            base_url=base_url,
            asr_config=asr_config,
        )
        return _transcribe_openai_compatible(
            audio_path=audio_path,
            cfg=cfg,
            language=language,
            speaker_label=speaker_label,
        )
    if resolved_backend == "gemini":
        cfg = _resolve_cloud_asr_config(
            resolved_backend,
            model=model_size,
            base_url=base_url,
            asr_config=asr_config,
        )
        return _transcribe_gemini(
            audio_path=audio_path,
            cfg=cfg,
            language=language,
            speaker_label=speaker_label,
        )

    resolved_model = resolve_asr_model("local", model_size)
    audio_input: np.ndarray | str
    if audio_samples is not None:
        audio_input = np.asarray(audio_samples, dtype=np.float32)
    elif audio_path.suffix.lower() == ".wav":
        audio_input = load_pcm16_mono_wav(audio_path)
    else:
        audio_input = str(audio_path)

    resolved_device, resolved_compute = resolve_ctranslate2_device(
        device, compute_type
    )
    try:
        raw_segment_list, info, whisper_model = _run_whisper_transcribe(
            model_size=resolved_model,
            audio_input=audio_input,
            language=language,
            device=resolved_device,
            compute_type=resolved_compute,
            cpu_threads=cpu_threads,
        )
    except Exception as exc:
        if resolved_device == "cuda":
            print(
                f"[asr] CUDA transcription unavailable ({exc}); falling back to CPU (int8)...",
                file=sys.stderr,
                flush=True,
            )
            raw_segment_list, info, whisper_model = _run_whisper_transcribe(
                model_size=resolved_model,
                audio_input=audio_input,
                language=language,
                device="cpu",
                compute_type="int8",
                cpu_threads=cpu_threads,
            )
        else:
            raise

    duration = float(getattr(info, "duration", 0.0))
    segments = _extract_whisper_segments(
        raw_segment_list,
        duration=duration,
        speaker_label=speaker_label,
    )
    detected_language = getattr(info, "language", language)
    if isinstance(audio_input, np.ndarray) and duration > 0.0:
        segments = _recover_missing_speech_gaps(
            model=whisper_model,
            audio_input=audio_input,
            segments=segments,
            duration=duration,
            language=detected_language or language,
            speaker_label=speaker_label,
            device=resolved_device,
        )
    segments = dedupe_hallucinated_repetitions(segments)
    print(
        f"[asr] Transcription finished: {len(segments)} segment(s) "
        f"(language={detected_language}, duration={duration:.1f}s).",
        file=sys.stderr,
        flush=True,
    )
    return {
        "language": detected_language,
        "language_probability": round(
            float(getattr(info, "language_probability", 0.0)), 4
        ),
        "duration": round(duration, 3),
        "model": resolved_model,
        "backend": "local",
        "segments": segments,
    }


_CJK_CHAR_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af]")


def _max_plausible_speech_duration(text: str) -> float:
    """Generous upper bound (seconds) on how long a spoken line can naturally last."""
    cleaned = re.sub(
        r"[\s\.,!?;:\-–—…~\"'()\[\]{}。！？，、：「」『』]+", "", text or ""
    )
    if not cleaned:
        return 3.0
    cjk_count = len(_CJK_CHAR_RE.findall(cleaned))
    if cjk_count >= len(cleaned) * 0.4:
        return max(2.2, min(12.0, cjk_count * 0.42 + 1.3))
    words = len((text or "").split())
    if words >= 2:
        return max(2.5, min(14.0, words * 0.70 + 1.4))
    return max(2.5, min(12.0, len(cleaned) * 0.22 + 1.4))


def _tighten_stretched_segments(
    segments: list[dict[str, Any]],
    samples: np.ndarray,
    *,
    sample_rate: int = 16000,
) -> tuple[list[dict[str, Any]], int]:
    """Shrink segments grossly stretched across leading silence/BGM (e.g. 15-25s for 3 words).

    Whisper's DTW alignment sometimes pins `start` right after the previous line
    while the actual utterance occurs right before `end`, causing TTS to fire
    10-20s early and pulling unrelated audio into diarization & gender detection.
    """
    if not segments or samples.size < 1024:
        return segments, 0

    vad_mod: Any = None
    if sample_rate == 16000:
        try:
            from faster_whisper import vad as _fw_vad

            vad_mod = _fw_vad
        except Exception:
            vad_mod = None

    total_dur = float(samples.size) / float(sample_rate)
    tightened: list[dict[str, Any]] = []
    fixed = 0

    for seg in segments:
        orig_s = max(0.0, float(seg.get("start", 0.0)))
        orig_e = min(total_dur, max(orig_s, float(seg.get("end", orig_s))))
        dur = orig_e - orig_s
        txt = str(seg.get("text") or seg.get("source_text") or "").strip()
        max_dur = _max_plausible_speech_duration(txt)

        if dur >= 4.5 and dur > max_dur * 1.45:
            new_s = max(orig_s, orig_e - max_dur)
            s_idx = max(0, int(round(orig_s * sample_rate)))
            e_idx = min(samples.size, int(round(orig_e * sample_rate)))
            chunk = samples[s_idx:e_idx]
            if vad_mod is not None and chunk.size >= 1600:
                try:
                    ts = vad_mod.get_speech_timestamps(
                        np.asarray(chunk, dtype=np.float32),
                        vad_mod.VadOptions(
                            threshold=0.35,
                            min_speech_duration_ms=100,
                            min_silence_duration_ms=300,
                        ),
                    )
                    if ts:
                        last_end = orig_s + float(ts[-1]["end"]) / float(sample_rate)
                        if orig_e - last_end <= 1.2:
                            grp_s = orig_s + float(ts[-1]["start"]) / float(sample_rate)
                            for item in reversed(ts[:-1]):
                                cand_s = orig_s + float(item["start"]) / float(sample_rate)
                                cand_e = orig_s + float(item["end"]) / float(sample_rate)
                                if grp_s - cand_e <= 0.65 and (orig_e - cand_s) <= max_dur:
                                    grp_s = cand_s
                                else:
                                    break
                            new_s = max(orig_s, min(orig_e - 0.25, grp_s - 0.05))
                except Exception:
                    pass
            if new_s > orig_s + 0.5:
                fixed += 1
                tightened.append({**seg, "start": round(new_s, 3)})
                continue
        tightened.append(dict(seg))

    return tightened, fixed


def align_segments_to_speech_onset(
    segments: list[dict[str, Any]],
    audio_path: Path,
    *,
    backend: str = "local",
    sample_rate: int = 16000,
) -> list[dict[str, Any]]:
    """Snap ASR segment start/end boundaries to actual vocal energy onset/offset.

    Fixes three common dubbing sync issues without altering noisy/constant-music tracks:
    1. Shrinks Whisper segments stretched across long leading silence/BGM (5-25s).
    2. Trims leading/trailing dead silence padded by VAD or cloud ASR.
    3. Recovers slightly clipped word starts/tails (especially for LLM-estimated
       timestamps like Gemini ASR) while strictly preventing segment overlaps.
    """
    if not segments or not audio_path.is_file():
        return segments

    try:
        samples = load_pcm16_mono_wav(audio_path, expected_rate=sample_rate)
    except Exception:
        return segments

    segments, stretched_fixed = _tighten_stretched_segments(
        segments, samples, sample_rate=sample_rate
    )
    if stretched_fixed > 0:
        print(
            f"[asr] Tightened {stretched_fixed} stretched segment(s) to actual speech window.",
            file=sys.stderr,
            flush=True,
        )

    hop = max(1, int(round(0.010 * sample_rate)))  # 10 ms frame step
    num_frames = samples.size // hop
    if num_frames < 10:
        return segments

    # Zero-phase vocal-bandpass (220 Hz - 3400 Hz) strips sub-bass BGM drums and
    # high-frequency SFX hiss so speech-onset energy locks onto human voices.
    try:
        spec = np.fft.rfft(samples)
        freqs = np.fft.rfftfreq(samples.size, d=1.0 / float(sample_rate))
        band_mask = (freqs >= 220.0) & (freqs <= 3400.0)
        vocal_samples = np.fft.irfft(spec * band_mask, n=samples.size).astype(np.float32)
    except Exception:
        vocal_samples = samples

    frames = vocal_samples[: num_frames * hop].reshape(num_frames, hop)
    rms = np.sqrt(np.mean(frames * frames, axis=1))
    total_dur = float(samples.size) / float(sample_rate)

    global_peak = float(np.percentile(rms, 98))
    if global_peak < 0.008:
        return segments
    global_floor = float(np.percentile(rms, 20))

    # Cloud LLM timestamps (Gemini) have coarser boundaries than acoustic Whisper models.
    if backend == "gemini":
        early_search = 0.50
        late_search = 0.60
        end_back_search = 0.55
        end_fwd_search = 0.35
    else:
        early_search = 0.20
        late_search = 0.45
        end_back_search = 0.45
        end_fwd_search = 0.18

    frame_sec = float(hop) / float(sample_rate)
    pre_roll = 0.020
    tail_pad = 0.045
    min_seg_dur = 0.20

    def _to_frame(t: float) -> int:
        return max(0, min(num_frames - 1, int(round(t / frame_sec))))

    def _is_sustained(idx: int, thresh: float) -> bool:
        hi = min(num_frames, idx + 3)
        lo = max(0, hi - 3)
        return int(np.sum(rms[lo:hi] >= thresh)) >= 2

    aligned: list[dict[str, Any]] = [dict(seg) for seg in segments]
    adjusted = 0

    for i, seg in enumerate(aligned):
        orig_s = max(0.0, float(seg.get("start", 0.0)))
        orig_e = min(total_dur, max(orig_s, float(seg.get("end", orig_s))))
        if orig_e - orig_s < min_seg_dur:
            continue

        prev_bound = (
            max(0.0, float(aligned[i - 1].get("end", 0.0)) + 0.015)
            if i > 0
            else 0.0
        )
        next_bound = (
            min(total_dur, float(aligned[i + 1].get("start", total_dur)) - 0.015)
            if i + 1 < len(aligned)
            else total_dur
        )

        win_lo = _to_frame(max(prev_bound, orig_s - early_search))
        win_hi = _to_frame(min(next_bound, orig_e + end_fwd_search)) + 1
        seg_lo = _to_frame(orig_s)
        seg_hi = min(num_frames, _to_frame(orig_e) + 1)
        if win_hi <= win_lo + 3 or seg_hi <= seg_lo + 2:
            continue

        win_rms = rms[win_lo:win_hi]
        seg_rms = rms[seg_lo:seg_hi]
        local_peak = max(
            float(np.percentile(seg_rms, 95)),
            float(np.percentile(win_rms, 95)) * 0.85,
        )
        local_floor = min(global_floor, float(np.percentile(win_rms, 15)))
        # Skip segments drowned in steady music/noise where onset isn't separable.
        if local_peak < max(0.012, local_floor * 2.5):
            continue

        thresh = max(local_floor * 2.2, local_peak * 0.16, 0.008)
        soft_thresh = max(local_floor * 1.6, thresh * 0.72, 0.006)

        new_s = orig_s
        new_e = orig_e

        # --- Align speech onset (start) ---
        if not _is_sustained(seg_lo, thresh):
            # Leading silence inside segment -> advance start to actual vocal onset.
            scan_end = _to_frame(min(orig_e - min_seg_dur, orig_s + late_search))
            found_onset: int | None = None
            for f in range(seg_lo, scan_end + 1):
                if _is_sustained(f, thresh):
                    found_onset = f
                    break
            if found_onset is not None:
                cand_s = max(prev_bound, found_onset * frame_sec - pre_roll)
                if cand_s > orig_s + 0.025 and orig_e - cand_s >= min_seg_dur:
                    new_s = cand_s
        else:
            # Voice already active right at orig_s -> pull start back to true onset.
            scan_start = _to_frame(max(prev_bound, orig_s - early_search))
            f = seg_lo
            while f > scan_start and rms[f - 1] >= soft_thresh:
                f -= 1
            cand_s = max(prev_bound, f * frame_sec - pre_roll)
            if cand_s < orig_s - 0.025:
                new_s = cand_s

        # --- Align speech offset (end) ---
        end_idx = max(seg_lo, seg_hi - 1)
        if not _is_sustained(max(0, end_idx - 2), thresh):
            # Trailing dead silence -> tighten end closer to when actor stops talking.
            scan_min = _to_frame(max(new_s + min_seg_dur, orig_e - end_back_search))
            found_offset: int | None = None
            for f in range(end_idx, scan_min - 1, -1):
                if _is_sustained(max(0, f - 2), thresh):
                    found_offset = f
                    break
            if found_offset is not None:
                cand_e = min(next_bound, found_offset * frame_sec + tail_pad)
                if cand_e < orig_e - 0.035 and cand_e - new_s >= min_seg_dur:
                    new_e = cand_e
        else:
            # Voice still active at orig_e -> extend slightly so final syllable isn't clipped.
            scan_max = _to_frame(min(next_bound, orig_e + end_fwd_search))
            f = end_idx
            while f < scan_max and rms[f + 1] >= soft_thresh:
                f += 1
            cand_e = min(next_bound, f * frame_sec + 0.035)
            if cand_e > orig_e + 0.025:
                new_e = cand_e

        new_s = round(max(prev_bound, min(new_s, new_e - min_seg_dur)), 3)
        new_e = round(min(next_bound, max(new_e, new_s + min_seg_dur)), 3)
        if abs(new_s - orig_s) >= 0.02 or abs(new_e - orig_e) >= 0.02:
            seg["start"] = new_s
            seg["end"] = new_e
            adjusted += 1

    if adjusted > 0:
        print(
            f"[asr] Acoustic sync refined timing on {adjusted}/{len(aligned)} segment(s).",
            file=sys.stderr,
            flush=True,
        )
    return aligned
