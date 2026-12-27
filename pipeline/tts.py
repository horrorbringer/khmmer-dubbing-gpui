"""Khmer text-to-speech backends and segment-aligned dubbing synthesis."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import itertools
import json
import os
import re
import shutil
import sys
import tempfile
import threading
import time
import uuid
import wave
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from pipeline.audio import (
    assemble_timeline_wav,
    compress_internal_silences,
    convert_to_wav,
    get_wav_duration,
    trim_wav_silence,
    write_pcm16_mono_wav,
)
from pipeline.khmer_text import has_speakable_text, normalize_khmer_tts_text

DEFAULT_EDGE_VOICE = "km-KH-SreymomNeural"
DEFAULT_GEMINI_VOICE = "Kore"
DEFAULT_GEMINI_TTS_MODEL = "gemini-3.8-flash-tts"
DEFAULT_GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
_GEMINI_TTS_FALLBACK_MODELS: tuple[str, ...] = (
    "gemini-3.8-flash-tts",
    "gemini-3.8-flash-lite-tts",
    "gemini-2.5-flash-preview-tts",
)
_DEFAULT_GEMINI_STYLE = "natural, expressive conversational Khmer"
_EDGE_TO_GEMINI_VOICE_MAP: dict[str, str] = {
    "km-KH-SreymomNeural": "Kore",
    "km-KH-SreymomNeural:bright": "Zephyr",
    "km-KH-PisethNeural": "Orus",
    "km-KH-PisethNeural:energetic": "Fenrir",
}
_GEMINI_GENDER_ROUTING_PROFILES: dict[str, dict[str, Any]] = {
    "male": {
        "base": "Orus",
        "center_hz": 120.0,
        "deep_hz": 112.0,
        "high_hz": 135.0,
        "deep_preset": "Charon",
        "high_preset": "Puck",
        "palette": ["Algenib", "Charon", "Enceladus", "Orus", "Puck", "Fenrir"],
        "ranks": {
            3: [1, 3, 4],
            4: [0, 1, 3, 5],
            5: [0, 1, 2, 3, 5],
            6: [0, 1, 2, 3, 4, 5],
        },
    },
    "female": {
        "base": "Kore",
        "center_hz": 210.0,
        "deep_hz": 198.0,
        "high_hz": 225.0,
        "deep_preset": "Sulafat",
        "high_preset": "Zephyr",
        "palette": ["Achernar", "Sulafat", "Kore", "Aoede", "Zephyr", "Leda"],
        "ranks": {
            3: [1, 2, 4],
            4: [0, 1, 2, 5],
            5: [0, 1, 2, 4, 5],
            6: [0, 1, 2, 3, 4, 5],
        },
    },
}
EDGE_VOICE_BY_GENDER: dict[str, str] = {
    "male": "km-KH-PisethNeural",
    "female": "km-KH-SreymomNeural",
}
_GENDER_ROUTING_PROFILES: dict[str, dict[str, Any]] = {
    "male": {
        "base": "km-KH-PisethNeural",
        "center_hz": 120.0,
        "deep_hz": 112.0,
        "high_hz": 135.0,
        "deep_preset": "km-KH-PisethNeural",
        "high_preset": "km-KH-PisethNeural:energetic",
        "palette": [
            "km-KH-PisethNeural",
            "km-KH-PisethNeural:energetic",
        ],
        "ranks": {},
    },
    "female": {
        "base": "km-KH-SreymomNeural",
        "center_hz": 210.0,
        "deep_hz": 198.0,
        "high_hz": 225.0,
        "deep_preset": "km-KH-SreymomNeural",
        "high_preset": "km-KH-SreymomNeural:bright",
        "palette": [
            "km-KH-SreymomNeural",
            "km-KH-SreymomNeural:bright",
        ],
        "ranks": {},
    },
}
# Natural default prosody lift for Edge's base Khmer voices so plain Sreymom/Piseth
# sound livelier and warmer instead of stiff newsreader 0Hz/0%.
EDGE_BASE_VOICE_TUNING: dict[str, tuple[int, int]] = {
    "km-KH-SreymomNeural": (5, 5),
    "km-KH-PisethNeural": (5, 5),
}
# Curated natural-sounding Edge TTS presets (mild pitch/rate deltas only so
# voices stay clear and avoid robotic/chipmunk artifacts).
EDGE_VOICE_PRESETS: dict[str, tuple[str, int, int]] = {
    "km-KH-SreymomNeural:bright": ("km-KH-SreymomNeural", 10, 4),
    "km-KH-PisethNeural:energetic": ("km-KH-PisethNeural", 10, 5),
}
# Fallback mapping so older saved sessions referencing retired presets still
# resolve cleanly to the nearest natural voice.
_LEGACY_EDGE_VOICE_ALIASES: dict[str, str] = {
    "km-KH-SreymomNeural:cheerful": "km-KH-SreymomNeural:bright",
    "km-KH-SreymomNeural:soft": "km-KH-SreymomNeural",
    "km-KH-SreymomNeural:calm": "km-KH-SreymomNeural",
    "km-KH-SreymomNeural:storyteller": "km-KH-SreymomNeural",
    "km-KH-SreymomNeural:documentary": "km-KH-SreymomNeural",
    "km-KH-SreymomNeural:newsreader": "km-KH-SreymomNeural",
    "km-KH-PisethNeural:narrator": "km-KH-PisethNeural",
    "km-KH-PisethNeural:deep": "km-KH-PisethNeural",
    "km-KH-PisethNeural:calm": "km-KH-PisethNeural",
    "km-KH-PisethNeural:storyteller": "km-KH-PisethNeural",
    "km-KH-PisethNeural:newsreader": "km-KH-PisethNeural",
    "km-KH-PisethNeural:youthful": "km-KH-PisethNeural:energetic",
}


_EDGE_PITCH_MIN_HZ = -16
_EDGE_PITCH_MAX_HZ = 16
_EDGE_RATE_MIN_PCT = -25
_EDGE_RATE_MAX_PCT = 50
_MAX_TOTAL_COMBINED_SPEED = 1.95


def resolve_edge_voice_preset(
    voice: str,
    pitch_hz: int = 0,
    rate_pct: int = 0,
) -> tuple[str, int, int]:
    """Resolve virtual Edge voice presets into safely clamped (base_voice, pitch_hz, rate_pct)."""
    cleaned = str(voice or DEFAULT_EDGE_VOICE).strip() or DEFAULT_EDGE_VOICE
    cleaned = _LEGACY_EDGE_VOICE_ALIASES.get(cleaned, cleaned)
    preset = EDGE_VOICE_PRESETS.get(cleaned)
    if preset is None:
        base_voice = cleaned
        base_pitch, base_rate = EDGE_BASE_VOICE_TUNING.get(cleaned, (0, 0))
        total_pitch = base_pitch + int(round(pitch_hz))
        total_rate = base_rate + int(round(rate_pct))
    else:
        base_voice, preset_pitch, preset_rate = preset
        total_pitch = preset_pitch + int(round(pitch_hz))
        total_rate = preset_rate + int(round(rate_pct))
    clamped_pitch = max(_EDGE_PITCH_MIN_HZ, min(_EDGE_PITCH_MAX_HZ, total_pitch))
    clamped_rate = max(_EDGE_RATE_MIN_PCT, min(_EDGE_RATE_MAX_PCT, total_rate))
    return base_voice, clamped_pitch, clamped_rate


def _select_pitch_ranked_presets(
    gender: str,
    ranked_speakers: list[tuple[str, float | None]],
    *,
    profiles: dict[str, dict[str, Any]] | None = None,
) -> list[str]:
    """Choose distinct voice presets ordered from lowest to highest speaker pitch."""
    profile = (profiles or _GENDER_ROUTING_PROFILES)[gender]
    base: str = profile["base"]
    count = len(ranked_speakers)
    if count <= 0:
        return []
    if count == 1:
        return [base]
    if count == 2:
        p0, p1 = ranked_speakers[0][1], ranked_speakers[1][1]
        if p0 is not None and p1 is not None:
            is_deep = p0 < profile["deep_hz"]
            is_high = p1 >= profile["high_hz"]
            if is_deep and is_high:
                return [
                    profile["deep_preset"],
                    profile.get("extreme_high_preset", profile["high_preset"]),
                ]
            if is_deep:
                return [profile["deep_preset"], base]
        return [base, profile["high_preset"]]

    palette: list[str] = profile["palette"]
    indices = profile["ranks"].get(count)
    if indices is not None:
        return [palette[idx] for idx in indices]
    return [palette[idx % len(palette)] for idx in range(count)]


def resolve_speaker_voices_from_genders(
    speaker_genders: dict[str, Any] | None,
    explicit_voices: dict[str, str] | None = None,
    speaker_pitches: dict[str, Any] | None = None,
    backend: str = "edge",
) -> dict[str, str] | None:
    """Build speaker->voice mapping using detected genders and pitch-ranked presets."""
    profiles = (
        _GEMINI_GENDER_ROUTING_PROFILES
        if backend == "gemini"
        else _GENDER_ROUTING_PROFILES
    )
    resolved: dict[str, str] = {}
    if isinstance(speaker_genders, dict):
        grouped: dict[str, list[tuple[str, float | None]]] = {}
        for speaker, raw_gender in speaker_genders.items():
            gender = str(raw_gender or "").strip().lower()
            if gender not in profiles:
                continue
            spk = str(speaker)
            raw_pitch = (
                speaker_pitches.get(spk)
                if isinstance(speaker_pitches, dict)
                else None
            )
            try:
                pitch_val = float(raw_pitch) if raw_pitch is not None else None
            except (TypeError, ValueError):
                pitch_val = None
            grouped.setdefault(gender, []).append((spk, pitch_val))

        for gender, entries in grouped.items():
            center_hz = profiles[gender]["center_hz"]
            ranked = sorted(
                entries,
                key=lambda item: (
                    item[1] if item[1] is not None else center_hz,
                    item[0],
                ),
            )
            presets = _select_pitch_ranked_presets(gender, ranked, profiles=profiles)
            for (spk, _pitch), preset_id in zip(ranked, presets):
                resolved[spk] = preset_id

    if explicit_voices:
        for speaker, voice_id in explicit_voices.items():
            if str(voice_id or "").strip():
                resolved[str(speaker)] = str(voice_id).strip()
    return resolved or None
DEFAULT_SAMPLE_RATE = 24000
_EDGE_CALL_LOCK = threading.Lock()
_EDGE_MIN_INTERVAL_SEC = 0.25
_LAST_EDGE_CALL_AT = 0.0


def _format_edge_delta(value: int | float, unit: str) -> str:
    """Format signed Edge TTS prosody delta string (e.g. '+15%', '-5Hz')."""
    rounded = int(round(float(value or 0)))
    return f"{rounded:+d}{unit}"


async def _edge_save_async(
    text: str,
    voice: str,
    out_mp3: Path,
    rate_pct: int = 0,
    pitch_hz: int = 0,
) -> None:
    import edge_tts

    communicate = edge_tts.Communicate(
        text,
        voice,
        rate=_format_edge_delta(rate_pct, "%"),
        pitch=_format_edge_delta(pitch_hz, "Hz"),
        max_retries=2,
        retry_delay=0.8,
    )
    await asyncio.wait_for(communicate.save(str(out_mp3)), timeout=18.0)


def _decode_audio_to_wav_fast(
    src_audio: Path,
    out_wav: Path,
    sample_rate: int,
) -> Path:
    """Decode MP3/audio to mono PCM16 WAV in-process via PyAV (~1ms), falling back to FFmpeg."""
    try:
        import av

        resampler = av.audio.resampler.AudioResampler(
            format="s16",
            layout="mono",
            rate=sample_rate,
        )
        chunks: list[np.ndarray] = []
        with av.open(str(src_audio)) as container:
            for frame in container.decode(audio=0):
                for resampled in resampler.resample(frame):
                    arr = resampled.to_ndarray()
                    chunks.append(arr.reshape(-1))
            for resampled in resampler.resample(None):
                arr = resampled.to_ndarray()
                chunks.append(arr.reshape(-1))
        if chunks:
            pcm = np.concatenate(chunks).astype(np.int16, copy=False)
            if pcm.size > 0:
                write_pcm16_mono_wav(pcm, out_wav, sample_rate=sample_rate)
                return out_wav
    except Exception:
        pass
    return convert_to_wav(src_audio, out_wav, sample_rate=sample_rate)


def _synthesize_edge(
    text: str,
    out_wav: Path,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    voice: str = DEFAULT_EDGE_VOICE,
    rate_pct: int = 0,
    pitch_hz: int = 0,
    style: str = "",
    **_kwargs: Any,
) -> Path:
    global _LAST_EDGE_CALL_AT
    last_exc: Exception | None = None

    for attempt in range(3):
        wait_sec = 0.0
        with _EDGE_CALL_LOCK:
            now = time.monotonic()
            if _LAST_EDGE_CALL_AT > 0.0 and (now - _LAST_EDGE_CALL_AT) < _EDGE_MIN_INTERVAL_SEC:
                wait_sec = _EDGE_MIN_INTERVAL_SEC - (now - _LAST_EDGE_CALL_AT)
                _LAST_EDGE_CALL_AT = now + wait_sec
            else:
                _LAST_EDGE_CALL_AT = now
        if wait_sec > 0.0:
            time.sleep(wait_sec)

        try:
            resolved_voice, resolved_pitch, resolved_rate = resolve_edge_voice_preset(
                voice, pitch_hz=pitch_hz, rate_pct=rate_pct
            )
            with tempfile.TemporaryDirectory(prefix="khmer_edge_") as tmp_dir:
                mp3_path = Path(tmp_dir) / "seg.mp3"
                asyncio.run(
                    asyncio.wait_for(
                        _edge_save_async(
                            text,
                            resolved_voice,
                            mp3_path,
                            rate_pct=resolved_rate,
                            pitch_hz=resolved_pitch,
                        ),
                        timeout=18.0,
                    )
                )
                return _decode_audio_to_wav_fast(mp3_path, out_wav, sample_rate=sample_rate)
        except Exception as exc:
            last_exc = exc
            if attempt < 2:
                time.sleep(0.8 * (attempt + 1))

    # If Edge TTS is temporarily unreachable and Gemini is configured, fall back cleanly.
    try:
        _resolve_gemini_tts_config()
    except Exception:
        assert last_exc is not None
        raise last_exc

    print(
        f"[tts] Edge TTS unavailable ({last_exc}); falling back to Gemini Neural TTS for this segment.",
        file=sys.stderr,
        flush=True,
    )
    try:
        return _synthesize_gemini(
            text,
            out_wav,
            sample_rate=sample_rate,
            voice=voice,
            style=style,
        )
    except Exception as fb_exc:
        print(
            f"[tts] Fallback 'gemini' failed: {fb_exc}",
            file=sys.stderr,
            flush=True,
        )

    assert last_exc is not None
    raise last_exc


_GEMINI_KEY_LOCK = threading.Lock()
_GEMINI_KEY_COUNTER = itertools.count()
_GEMINI_RATE_RE = re.compile(r"rate=(\d+)", re.IGNORECASE)
_GEMINI_CHANNELS_RE = re.compile(r"channels=(\d+)", re.IGNORECASE)
_GEMINI_RETRY_IN_RE = re.compile(r"retry\s+in\s+([0-9]+(?:\.[0-9]+)?)\s*(ms|s)\b", re.IGNORECASE)


def _parse_api_keys(raw: str | None) -> list[str]:
    """Split comma/semicolon/newline-separated Gemini API keys for rotation."""
    if not raw:
        return []
    seen: set[str] = set()
    keys: list[str] = []
    for part in re.split(r"[\n\r,;]+", str(raw)):
        cleaned = part.strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            keys.append(cleaned)
    return keys


def resolve_gemini_voice(voice: str | None) -> str:
    """Resolve a voice ID (Gemini name, Voice Replication ID, or Edge fallback) to Gemini."""
    from pipeline.voice_match import GEMINI_VOICE_GENDER

    cleaned = str(voice or "").strip()
    if not cleaned:
        return DEFAULT_GEMINI_VOICE
    if cleaned.startswith(("voice_", "voicekey_")):
        return cleaned
    if cleaned in GEMINI_VOICE_GENDER:
        return cleaned
    lower = cleaned.lower()
    for name in GEMINI_VOICE_GENDER:
        if name.lower() == lower:
            return name
    canonical = _LEGACY_EDGE_VOICE_ALIASES.get(cleaned, cleaned)
    if canonical in _EDGE_TO_GEMINI_VOICE_MAP:
        return _EDGE_TO_GEMINI_VOICE_MAP[canonical]
    base, _p, _r = resolve_edge_voice_preset(canonical)
    if base in _EDGE_TO_GEMINI_VOICE_MAP:
        return _EDGE_TO_GEMINI_VOICE_MAP[base]
    return DEFAULT_GEMINI_VOICE


def _resolve_gemini_tts_config(tts_config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Resolve Gemini TTS endpoint, model, and API key pool from config + env."""
    keys: list[str] = []
    base_url = ""
    model = ""

    def _absorb(obj: Any, *, accept_model: bool = False) -> None:
        nonlocal base_url, model
        if not isinstance(obj, dict):
            return
        prov = str(obj.get("provider") or obj.get("backend") or "").strip().lower()
        if prov and prov != "gemini":
            for fb in obj.get("fallbacks") or []:
                _absorb(fb, accept_model=False)
            for entry in obj.get("providers") or []:
                _absorb(entry, accept_model=False)
            return
        raw_key = obj.get("api_key") or obj.get("apiKey") or ""
        for k in _parse_api_keys(str(raw_key)):
            if k not in keys:
                keys.append(k)
        if not base_url:
            candidate_url = str(obj.get("base_url") or obj.get("baseUrl") or "").strip().rstrip("/")
            if candidate_url:
                base_url = candidate_url
        if accept_model and not model:
            candidate_model = str(obj.get("model") or "").strip()
            if candidate_model:
                model = candidate_model

    if tts_config:
        _absorb(tts_config, accept_model=True)

    for env_name, accept_model in (
        ("KHMER_DUB_TTS_CONFIG", True),
        ("KHMER_DUB_LLM_CONFIG", False),
        ("KHMER_DUB_ASR_CONFIG", False),
    ):
        raw_env = os.environ.get(env_name, "").strip()
        if not raw_env:
            continue
        try:
            _absorb(json.loads(raw_env), accept_model=accept_model)
        except Exception:
            pass

    for k in _parse_api_keys(os.environ.get("GEMINI_API_KEY", "")):
        if k not in keys:
            keys.append(k)

    env_model = os.environ.get("KHMER_DUB_GEMINI_TTS_MODEL", "").strip()
    if env_model:
        model = env_model
    resolved_model = model or DEFAULT_GEMINI_TTS_MODEL
    resolved_base_url = (base_url or DEFAULT_GEMINI_BASE_URL).rstrip("/")

    if not keys and resolved_base_url.startswith("https://generativelanguage.googleapis.com"):
        raise ValueError(
            "Gemini Neural TTS requires a Gemini API key "
            "(configure Gemini in Settings -> AI LLM Translation, or set GEMINI_API_KEY)."
        )

    return {
        "keys": keys or [""],
        "base_url": resolved_base_url,
        "model": resolved_model,
    }


def _extract_gemini_error(resp: Any) -> str:
    try:
        data = resp.json()
        err = data.get("error")
        if isinstance(err, dict) and err.get("message"):
            return str(err["message"])
        if err:
            return str(err)
    except Exception:
        pass
    return (getattr(resp, "text", "") or f"HTTP {getattr(resp, 'status_code', '?')}").strip()[:280]


def _gemini_retry_delay(attempt: int, resp: Any | None = None) -> float:
    if resp is not None:
        headers = getattr(resp, "headers", None) or {}
        raw_after = headers.get("retry-after") or headers.get("Retry-After")
        if raw_after is not None:
            try:
                return max(0.5, min(20.0, float(str(raw_after).strip())))
            except ValueError:
                pass
        msg = _extract_gemini_error(resp)
        m = _GEMINI_RETRY_IN_RE.search(msg)
        if m:
            val = float(m.group(1))
            if m.group(2).lower() == "ms":
                val /= 1000.0
            return max(0.5, min(20.0, val + 0.3))
    return min(10.0, 1.2 * (2**attempt))


def _decode_gemini_audio_to_wav(
    raw_bytes: bytes,
    mime_type: str,
    out_wav: Path,
    sample_rate: int,
) -> Path:
    """Decode Gemini TTS inlineData (PCM16 L16 or WAV/MP3) into mono PCM16 WAV."""
    if not raw_bytes:
        raise RuntimeError("Gemini TTS returned empty audio bytes.")

    mime_low = str(mime_type or "").strip().lower()
    is_container = raw_bytes[:4] == b"RIFF" or any(
        tok in mime_low for tok in ("wav", "mpeg", "mp3", "ogg", "flac", "mp4", "webm")
    )
    if is_container:
        ext = ".wav" if (raw_bytes[:4] == b"RIFF" or "wav" in mime_low) else ".mp3"
        with tempfile.TemporaryDirectory(prefix="khmer_gemini_dec_") as tmp_dir:
            src = Path(tmp_dir) / f"seg{ext}"
            src.write_bytes(raw_bytes)
            return _decode_audio_to_wav_fast(src, out_wav, sample_rate=sample_rate)

    rate_m = _GEMINI_RATE_RE.search(mime_low)
    ch_m = _GEMINI_CHANNELS_RE.search(mime_low)
    src_rate = int(rate_m.group(1)) if rate_m else 24000
    channels = max(1, int(ch_m.group(1)) if ch_m else 1)

    usable = len(raw_bytes) - (len(raw_bytes) % (2 * channels))
    if usable <= 0:
        raise RuntimeError("Gemini TTS returned truncated PCM audio.")
    pcm = np.frombuffer(raw_bytes[:usable], dtype="<i2")
    if channels > 1:
        pcm = np.rint(pcm.reshape(-1, channels).astype(np.float32).mean(axis=1)).astype(np.int16)

    if src_rate == sample_rate:
        return write_pcm16_mono_wav(pcm, out_wav, sample_rate=sample_rate)

    with tempfile.TemporaryDirectory(prefix="khmer_gemini_pcm_") as tmp_dir:
        raw_wav = Path(tmp_dir) / "raw.wav"
        write_pcm16_mono_wav(pcm, raw_wav, sample_rate=src_rate)
        return _decode_audio_to_wav_fast(raw_wav, out_wav, sample_rate=sample_rate)


def _synthesize_gemini(
    text: str,
    out_wav: Path,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    voice: str = DEFAULT_GEMINI_VOICE,
    style: str = "",
    tts_config: dict[str, Any] | None = None,
    **_kwargs: Any,
) -> Path:
    """Synthesize expressive Khmer speech using Gemini Native TTS (with multi-key rotation)."""
    import httpx

    cfg = _resolve_gemini_tts_config(tts_config)
    keys: list[str] = cfg["keys"]
    base_url: str = cfg["base_url"]
    resolved_voice = resolve_gemini_voice(voice)
    effective_style = str(style or "").strip() or _DEFAULT_GEMINI_STYLE

    model_chain: list[str] = [cfg["model"]]
    for fb in _GEMINI_TTS_FALLBACK_MODELS:
        if fb not in model_chain:
            model_chain.append(fb)

    with _GEMINI_KEY_LOCK:
        start_key_idx = next(_GEMINI_KEY_COUNTER) % len(keys)

    last_error = "Gemini TTS request failed."
    timeout = httpx.Timeout(45.0, connect=15.0)

    for model_name in model_chain:
        url = f"{base_url}/models/{model_name}:generateContent"
        use_metadata = bool(effective_style) and not model_name.startswith("gemini-2.5-")
        max_attempts = max(3, min(6, len(keys) * 2))

        for attempt in range(max_attempts):
            api_key = keys[(start_key_idx + attempt) % len(keys)]
            headers = {"Content-Type": "application/json"}
            if api_key:
                headers["x-goog-api-key"] = api_key

            part: dict[str, Any] = {"text": text}
            if use_metadata and effective_style:
                part["speechMetadata"] = {"style": effective_style}

            payload = {
                "contents": [{"role": "user", "parts": [part]}],
                "generationConfig": {
                    "responseModalities": ["AUDIO"],
                    "speechConfig": {
                        "voiceConfig": {
                            "prebuiltVoiceConfig": {
                                "voiceName": resolved_voice,
                            }
                        }
                    },
                },
            }

            try:
                resp = httpx.post(url, headers=headers, json=payload, timeout=timeout)
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_error = f"Gemini TTS network error: {exc}"
                if attempt + 1 < max_attempts:
                    time.sleep(min(4.0, 0.8 * (attempt + 1)))
                    continue
                break

            if resp.status_code == 200:
                data = resp.json()
                candidates = data.get("candidates") or []
                parts = (
                    ((candidates[0].get("content") or {}).get("parts") or [])
                    if candidates
                    else []
                )
                for resp_part in parts:
                    inline = resp_part.get("inlineData") or resp_part.get("inline_data")
                    if isinstance(inline, dict) and inline.get("data"):
                        raw_bytes = base64.b64decode(inline["data"])
                        mime = str(inline.get("mimeType") or inline.get("mime_type") or "")
                        return _decode_gemini_audio_to_wav(
                            raw_bytes, mime, out_wav, sample_rate=sample_rate
                        )
                last_error = f"Gemini TTS ({model_name}) returned no audio payload."
                if attempt + 1 < max_attempts:
                    time.sleep(0.5)
                    continue
                break

            err_msg = _extract_gemini_error(resp)
            last_error = f"Gemini TTS ({model_name}, HTTP {resp.status_code}): {err_msg}"

            # Older Gemini TTS models/proxies reject speechMetadata -> retry cleanly without it.
            if (
                resp.status_code == 400
                and use_metadata
                and any(tok in err_msg.lower() for tok in ("speechmetadata", "speech_metadata", "unknown name"))
            ):
                use_metadata = False
                continue

            # Model unavailable on this key/proxy -> try next fallback model immediately.
            if resp.status_code == 404 or "not found" in err_msg.lower() or "not supported" in err_msg.lower():
                break

            # Rate-limit / transient overload -> rotate key immediately if pool has >1 key, else backoff.
            if resp.status_code in {429, 500, 502, 503, 504}:
                if attempt + 1 < max_attempts:
                    if resp.status_code == 429 and len(keys) > 1 and (attempt + 1) < len(keys):
                        time.sleep(0.15)
                    else:
                        time.sleep(_gemini_retry_delay(attempt, resp=resp))
                    continue
                break

            # Non-retryable 4xx (invalid key, bad request) -> stop immediately.
            raise RuntimeError(last_error)

    raise RuntimeError(last_error)


TTS_BACKENDS: dict[str, Callable[..., Path]] = {
    "edge": _synthesize_edge,
    "gemini": _synthesize_gemini,
}


def get_tts_synthesizer(backend: str) -> Callable[..., Path]:
    """Return the synthesis function for a supported TTS backend."""
    fn = TTS_BACKENDS.get(backend)
    if fn is None:
        supported = ", ".join(sorted(TTS_BACKENDS))
        raise ValueError(
            f"Unsupported TTS backend '{backend}'. Supported: {supported}."
        )
    return fn


def _find_next_spoken_start(
    segments: list[dict[str, Any]],
    index: int,
    start_sec: float,
    end_sec: float,
) -> float | None:
    """Return the start timestamp of the next non-empty Khmer segment."""
    for later in segments[index + 1 :]:
        if str(later.get("km_text", "")).strip():
            return max(start_sec, float(later.get("start", end_sec)))
    return None


def _compute_gap_aware_max_slot(
    segments: list[dict[str, Any]],
    index: int,
    start_sec: float,
    end_sec: float,
    total_duration: float,
    min_pause: float = 0.12,
    max_borrow_sec: float = 0.62,
) -> float:
    """Compute max available slot duration by borrowing bounded trailing silence safely."""
    next_spoken_start = _find_next_spoken_start(segments, index, start_sec, end_sec)

    if next_spoken_start is not None:
        raw_available_end = max(end_sec, next_spoken_start - min_pause)
        gap_borrow = max(0.0, raw_available_end - end_sec)
        # Borrow at most 65% of the silence gap (capped at max_borrow_sec) so dubbed
        # speech finishes close to on-screen mouth closure and leaves a crisp breath.
        available_end = end_sec + min(max(0.0, max_borrow_sec), gap_borrow * 0.65)
    elif total_duration > end_sec:
        available_end = min(
            max(end_sec, total_duration - 0.05),
            end_sec + max(0.0, max_borrow_sec),
        )
    else:
        available_end = end_sec

    return max(0.0, available_end - start_sec)


def _compute_segment_cache_key(payload: dict[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def default_tts_cache_dir() -> Path:
    """Return shared persistent cache directory for synthesized TTS segment WAVs."""
    cache_dir = Path(tempfile.gettempdir()) / "khmer_dub_mix_cache" / "tts_segments"
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir


def _is_matching_pcm16_mono_wav(wav_path: Path, sample_rate: int) -> bool:
    try:
        with wave.open(str(wav_path), "rb") as wf:
            return (
                wf.getnchannels() == 1
                and wf.getsampwidth() == 2
                and wf.getframerate() == sample_rate
            )
    except Exception:
        return False


def _is_usable_cached_wav(wav_path: Path | None, sample_rate: int) -> bool:
    """Return True if wav_path exists, has PCM audio bytes, and matches sample_rate."""
    return (
        wav_path is not None
        and wav_path.is_file()
        and wav_path.stat().st_size > 44
        and _is_matching_pcm16_mono_wav(wav_path, sample_rate)
    )


def _atomic_save_wav(
    src_audio: Path,
    dst_wav: Path,
    sample_rate: int,
    *,
    copy_only: bool = False,
) -> Path:
    """Convert or copy audio into dst_wav via a same-directory temp file + atomic replace."""
    dst_wav.parent.mkdir(parents=True, exist_ok=True)
    part_wav = dst_wav.parent / f".{dst_wav.stem}.{uuid.uuid4().hex[:8]}.part.wav"
    try:
        if copy_only:
            shutil.copy2(src_audio, part_wav)
        else:
            _decode_audio_to_wav_fast(src_audio, part_wav, sample_rate=sample_rate)
        if not _is_usable_cached_wav(part_wav, sample_rate):
            raise RuntimeError(f"Generated invalid WAV audio for '{dst_wav.name}'.")
        part_wav.replace(dst_wav)
        return dst_wav
    finally:
        part_wav.unlink(missing_ok=True)


async def _fetch_edge_batch_async(
    requests: list[tuple[tuple[str, str, int, int], Path, Path]],
    sample_rate: int,
    persistent_cache: bool,
    max_concurrency: int = 6,
    stagger_sec: float = 0.08,
    timeout_sec: float = 18.0,
) -> set[tuple[str, str, int, int]]:
    """Fetch Edge TTS clips concurrently in 2 waves (fast wave + gentle retry wave)."""
    succeeded: set[tuple[str, str, int, int]] = set()
    conv_workers = min(4, max(1, os.cpu_count() or 2), max(1, len(requests)))
    conv_sem = asyncio.Semaphore(conv_workers)
    status_word = "saved" if persistent_cache else "ok"

    async def _run_wave(
        wave_reqs: list[tuple[tuple[str, str, int, int], Path, Path]],
        wave_concurrency: int,
        wave_stagger: float,
        wave_timeout: float,
        wave_label: str,
    ) -> list[tuple[tuple[str, str, int, int], Path, Path]]:
        net_sem = asyncio.Semaphore(max(1, wave_concurrency))
        failed: list[tuple[tuple[str, str, int, int], Path, Path]] = []
        total = len(wave_reqs)
        completed = 0

        async def _run_one(
            order_pos: int,
            req_key: tuple[str, str, int, int],
            out_mp3: Path,
            dst_wav: Path,
        ) -> None:
            nonlocal completed
            text, voice, rate_pct, pitch_hz = req_key
            resolved_voice, resolved_pitch, resolved_rate = resolve_edge_voice_preset(
                voice, pitch_hz=pitch_hz, rate_pct=rate_pct
            )
            if order_pos > 0 and wave_stagger > 0:
                await asyncio.sleep(min(order_pos * wave_stagger, 0.8))
            ok = False
            try:
                async with net_sem:
                    await asyncio.wait_for(
                        _edge_save_async(
                            text,
                            resolved_voice,
                            out_mp3,
                            rate_pct=resolved_rate,
                            pitch_hz=resolved_pitch,
                        ),
                        timeout=wave_timeout,
                    )
                if out_mp3.is_file() and out_mp3.stat().st_size > 0:
                    async with conv_sem:
                        await asyncio.to_thread(
                            _atomic_save_wav,
                            out_mp3,
                            dst_wav,
                            sample_rate,
                            copy_only=False,
                        )
                    if _is_usable_cached_wav(dst_wav, sample_rate):
                        succeeded.add(req_key)
                        ok = True
            except Exception:
                pass
            finally:
                out_mp3.unlink(missing_ok=True)
                if not ok:
                    failed.append((req_key, out_mp3, dst_wav))
                completed += 1
                if total >= 5 and (completed == 1 or completed % 10 == 0 or completed == total):
                    print(
                        f"[tts] {wave_label} Edge audio {completed}/{total} ({len(succeeded)} {status_word})...",
                        file=sys.stderr,
                        flush=True,
                    )

        await asyncio.gather(
            *(
                _run_one(pos, req_key, out_mp3, dst_wav)
                for pos, (req_key, out_mp3, dst_wav) in enumerate(wave_reqs)
            )
        )
        return failed

    remaining = await _run_wave(
        requests,
        wave_concurrency=max_concurrency,
        wave_stagger=stagger_sec,
        wave_timeout=timeout_sec,
        wave_label="Downloaded",
    )
    if remaining:
        # Cooldown then retry only failed clips concurrently at gentler rate so
        # transient Edge WebSocket drops don't fall back to slow sequential synthesis.
        await asyncio.sleep(1.2)
        await _run_wave(
            remaining,
            wave_concurrency=max(1, min(3, max_concurrency)),
            wave_stagger=max(0.18, stagger_sec * 2.0),
            wave_timeout=max(22.0, timeout_sec + 4.0),
            wave_label="Retried",
        )
    return succeeded


def _prefetch_edge_raw_wavs(
    jobs: list[tuple[int, str, str, int, int, Path | None]],
    tmp_dir: Path,
    sample_rate: int,
) -> dict[int, Path]:
    """Download uncached Edge clips concurrently, saving each WAV immediately on completion."""
    if len(jobs) <= 1:
        return {}

    raw_wavs: dict[int, Path] = {}
    unique_by_key: dict[tuple[str, str, int, int], Path] = {}
    job_keys: list[tuple[int, tuple[str, str, int, int]]] = []
    requests: list[tuple[tuple[str, str, int, int], Path, Path]] = []
    persistent_cache = False

    for job_idx, text, voice, rate_pct, pitch_hz, raw_cache_path in jobs:
        req_key = (text, voice, rate_pct, pitch_hz)
        job_keys.append((job_idx, req_key))
        if req_key in unique_by_key:
            continue
        if raw_cache_path is not None:
            persistent_cache = True
            dst_wav = raw_cache_path
        else:
            dst_wav = tmp_dir / f"edge_prefetch_{job_idx}.wav"
        unique_by_key[req_key] = dst_wav
        if _is_usable_cached_wav(dst_wav, sample_rate):
            continue
        out_mp3 = tmp_dir / f"edge_prefetch_{len(requests)}.mp3"
        requests.append((req_key, out_mp3, dst_wav))

    # Populate any duplicate/cache-hit jobs immediately.
    succeeded_keys: set[tuple[str, str, int, int]] = {
        req_key
        for req_key, dst_wav in unique_by_key.items()
        if _is_usable_cached_wav(dst_wav, sample_rate)
    }

    if requests:
        print(
            f"[tts] Prefetching {len(requests)} uncached Edge clip(s) concurrently...",
            file=sys.stderr,
            flush=True,
        )
        try:
            newly_succeeded = asyncio.run(
                _fetch_edge_batch_async(
                    requests,
                    sample_rate=sample_rate,
                    persistent_cache=persistent_cache,
                )
            )
            succeeded_keys.update(newly_succeeded)
        except Exception:
            pass

    for job_idx, req_key in job_keys:
        dst_wav = unique_by_key[req_key]
        if req_key in succeeded_keys and _is_usable_cached_wav(dst_wav, sample_rate):
            raw_wavs[job_idx] = dst_wav
    return raw_wavs


def _prefetch_gemini_raw_wavs(
    jobs: list[tuple[int, str, str, str, Path | None]],
    tmp_dir: Path,
    sample_rate: int,
) -> dict[int, Path]:
    """Synthesize uncached Gemini TTS clips with bounded concurrency and atomic caching."""
    if len(jobs) <= 1:
        return {}

    try:
        cfg = _resolve_gemini_tts_config()
    except Exception:
        return {}

    raw_wavs: dict[int, Path] = {}
    unique_by_key: dict[tuple[str, str, str], Path] = {}
    job_keys: list[tuple[int, tuple[str, str, str]]] = []
    requests: list[tuple[tuple[str, str, str], Path]] = []

    for job_idx, text, voice, style, raw_cache_path in jobs:
        resolved_voice = resolve_gemini_voice(voice)
        req_key = (text, resolved_voice, style)
        job_keys.append((job_idx, req_key))
        if req_key in unique_by_key:
            continue
        dst_wav = raw_cache_path if raw_cache_path is not None else (tmp_dir / f"gemini_prefetch_{job_idx}.wav")
        unique_by_key[req_key] = dst_wav
        if _is_usable_cached_wav(dst_wav, sample_rate):
            continue
        requests.append((req_key, dst_wav))

    succeeded: set[tuple[str, str, str]] = {
        req_key
        for req_key, dst_wav in unique_by_key.items()
        if _is_usable_cached_wav(dst_wav, sample_rate)
    }

    if requests:
        workers = min(4, max(2, len(cfg["keys"]) * 2), len(requests))
        print(
            f"[tts] Synthesizing {len(requests)} uncached Gemini clip(s) "
            f"({len(cfg['keys'])} key(s), {workers} worker(s))...",
            file=sys.stderr,
            flush=True,
        )
        completed = 0
        total = len(requests)
        lock = threading.Lock()

        def _run_one(item: tuple[tuple[str, str, str], Path]) -> None:
            nonlocal completed
            req_key, dst_wav = item
            text, voice_name, style_hint = req_key
            part_wav = tmp_dir / f"gemini_raw_{uuid.uuid4().hex[:8]}.wav"
            try:
                _synthesize_gemini(
                    text,
                    part_wav,
                    sample_rate=sample_rate,
                    voice=voice_name,
                    style=style_hint,
                )
                if _is_usable_cached_wav(part_wav, sample_rate):
                    _atomic_save_wav(part_wav, dst_wav, sample_rate, copy_only=True)
                    with lock:
                        succeeded.add(req_key)
            except Exception:
                pass
            finally:
                part_wav.unlink(missing_ok=True)
                with lock:
                    completed += 1
                    if total >= 4 and (completed == 1 or completed % 5 == 0 or completed == total):
                        print(
                            f"[tts] Gemini audio {completed}/{total} ({len(succeeded)} ready)...",
                            file=sys.stderr,
                            flush=True,
                        )

        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(_run_one, requests))

    for job_idx, req_key in job_keys:
        dst_wav = unique_by_key[req_key]
        if req_key in succeeded and _is_usable_cached_wav(dst_wav, sample_rate):
            raw_wavs[job_idx] = dst_wav
    return raw_wavs


def _build_cache_paths(
    cache_dir: Path | None,
    spoken_text: str,
    backend: str,
    voice: str,
    slot_duration: float,
    max_slot_duration: float | None,
    hard_slot_limit: float | None,
    max_speed: float,
    effective_cap: float,
    rate_pct: int,
    pitch_hz: int,
    sample_rate: int,
    style: str = "",
) -> tuple[Path, Path] | None:
    if cache_dir is None:
        return None
    cache_dir.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "v": 6,
        "text": spoken_text,
        "backend": backend,
        "voice": voice,
        "slot": round(slot_duration, 3),
        "max_slot": round(max_slot_duration or slot_duration, 3),
        "hard_limit": round(hard_slot_limit, 3) if hard_slot_limit else None,
        "max_speed": round(max_speed, 3),
        "effective_cap": round(effective_cap, 3),
        "rate": rate_pct,
        "pitch": pitch_hz,
        "sr": sample_rate,
    }
    if style:
        payload["style"] = style
    digest = _compute_segment_cache_key(payload)
    return cache_dir / f"{digest}.wav", cache_dir / f"{digest}.json"


def _build_raw_cache_path(
    cache_dir: Path | None,
    spoken_text: str,
    backend: str,
    voice: str,
    rate_pct: int,
    pitch_hz: int,
    sample_rate: int,
    style: str = "",
) -> Path | None:
    """Return persistent cache path for raw unfitted TTS audio before silence trim/atempo."""
    if cache_dir is None:
        return None
    raw_dir = cache_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "v": 3,
        "text": spoken_text,
        "backend": backend,
        "voice": voice,
        "rate": rate_pct,
        "pitch": pitch_hz,
        "sr": sample_rate,
    }
    if style:
        payload["style"] = style
    digest = _compute_segment_cache_key(payload)
    return raw_dir / f"{digest}.wav"


def _compute_effective_speed_cap(
    max_speed: float,
    hard_slot_limit: float | None,
    prevent_drift: bool,
) -> float:
    """Compute effective speed-up cap, allowing extra headroom to prevent cross-line drift."""
    if prevent_drift and hard_slot_limit is not None and hard_slot_limit > 0.0:
        return max(max_speed, min(1.85, max_speed + 0.50))
    return max_speed


def _synthesize_fitted_segment(
    km_text: str,
    out_wav: Path,
    slot_duration: float,
    synth: Callable[..., Path],
    voice: str,
    max_speed: float,
    sample_rate: int,
    max_slot_duration: float | None = None,
    backend: str = "edge",
    rate_pct: int = 0,
    pitch_hz: int = 0,
    style: str = "",
    hard_slot_limit: float | None = None,
    prevent_drift: bool = True,
    cache_dir: Path | None = None,
    prefetched_raw_wav: Path | None = None,
) -> tuple[float, float, float, float, bool]:
    """Synthesize one segment, normalize Khmer text, trim silence, and fit slot timing."""
    spoken_text = normalize_khmer_tts_text(km_text)
    if not has_speakable_text(spoken_text):
        silent_len = max(1, int(round(0.2 * sample_rate)))
        write_pcm16_mono_wav(
            np.zeros(silent_len, dtype=np.int16),
            out_wav,
            sample_rate=sample_rate,
        )
        dur = get_wav_duration(out_wav)
        return dur, dur, 1.0, slot_duration, False

    effective_cap = _compute_effective_speed_cap(
        max_speed, hard_slot_limit, prevent_drift
    )

    cache_paths = _build_cache_paths(
        cache_dir=cache_dir,
        spoken_text=spoken_text,
        backend=backend,
        voice=voice,
        slot_duration=slot_duration,
        max_slot_duration=max_slot_duration,
        hard_slot_limit=hard_slot_limit,
        max_speed=max_speed,
        effective_cap=effective_cap,
        rate_pct=rate_pct,
        pitch_hz=pitch_hz,
        sample_rate=sample_rate,
        style=style,
    )
    cache_file: Path | None = None
    if cache_paths is not None:
        cache_file, meta_file = cache_paths
        if cache_file.is_file() and cache_file.stat().st_size > 44 and meta_file.is_file():
            try:
                cached_meta = json.loads(meta_file.read_text(encoding="utf-8"))
                out_wav.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(cache_file, out_wav)
                return (
                    float(cached_meta["raw_duration"]),
                    get_wav_duration(out_wav),
                    float(cached_meta["applied_tempo"]),
                    float(cached_meta["effective_slot"]),
                    True,
                )
            except Exception:
                pass

    raw_cache_path = _build_raw_cache_path(
        cache_dir=cache_dir,
        spoken_text=spoken_text,
        backend=backend,
        voice=voice,
        rate_pct=rate_pct,
        pitch_hz=pitch_hz,
        sample_rate=sample_rate,
        style=style,
    )

    with tempfile.TemporaryDirectory(prefix="khmer_seg_") as tmp_dir:
        raw_seg_wav = Path(tmp_dir) / "raw.wav"
        if _is_usable_cached_wav(prefetched_raw_wav, sample_rate):
            shutil.copy2(prefetched_raw_wav, raw_seg_wav)
        elif _is_usable_cached_wav(raw_cache_path, sample_rate):
            assert raw_cache_path is not None
            shutil.copy2(raw_cache_path, raw_seg_wav)
        else:
            # Let _synthesize_edge resolve Edge presets/base tuning once so base
            # tuning is never double-applied; custom synth callables receive
            # already-resolved (voice, pitch_hz, rate_pct).
            if backend == "edge" and synth is not _synthesize_edge:
                synth_voice, synth_pitch, synth_rate = resolve_edge_voice_preset(
                    voice, pitch_hz=pitch_hz, rate_pct=rate_pct
                )
            else:
                synth_voice, synth_pitch, synth_rate = voice, pitch_hz, rate_pct
            synth(
                spoken_text,
                raw_seg_wav,
                sample_rate=sample_rate,
                voice=synth_voice,
                rate_pct=synth_rate,
                pitch_hz=synth_pitch,
                style=style,
            )
            if raw_cache_path is not None and _is_usable_cached_wav(
                raw_seg_wav, sample_rate
            ):
                try:
                    _atomic_save_wav(
                        raw_seg_wav,
                        raw_cache_path,
                        sample_rate,
                        copy_only=True,
                    )
                except Exception:
                    pass
        trim_wav_silence(raw_seg_wav, pad_ms=10.0)
        raw_duration = get_wav_duration(raw_seg_wav)
        max_slot = max(slot_duration, max_slot_duration or slot_duration)

        base_tempo = 1.0
        if backend != "edge" and rate_pct != 0:
            base_tempo = max(0.65, min(1.6, 1.0 + (rate_pct / 100.0)))

        # First gently compress overly long internal TTS pauses (e.g., at Khmer
        # punctuation) so speech fits the video slot with less artificial speed-up.
        fit_source_duration = raw_duration
        if slot_duration > 0.0 and (fit_source_duration / base_tempo) > slot_duration * 1.03:
            fit_source_duration = compress_internal_silences(
                raw_seg_wav,
                target_duration=slot_duration * base_tempo,
            )

        effective_slot = slot_duration
        if (
            max_slot > slot_duration
            and (fit_source_duration / base_tempo) > slot_duration * 1.05
        ):
            comfortable_slot = (fit_source_duration / base_tempo) / 1.08
            effective_slot = min(max_slot, max(slot_duration, comfortable_slot))

        # Native Edge Neural speaking-rate adaptation: for extreme overflows
        # (>1.45x, where even formant-preserving rubberband would sound rushed),
        # re-synthesize ONCE with Edge TTS's native neural prosody rate so fast
        # dialogue sounds like a natural Khmer voice actor. Track the measured
        # native speedup so subsequent FFmpeg atempo stays capped to a clear,
        # intelligible combined speed instead of stacking to garbled speech.
        native_speed_factor = 1.0
        if (
            backend == "edge"
            and synth is _synthesize_edge
            and effective_slot > 0.25
        ):
            target_natural_slot = effective_slot
            if prevent_drift and hard_slot_limit is not None and hard_slot_limit > 0.25:
                target_natural_slot = min(target_natural_slot, hard_slot_limit)
            needed_ratio = fit_source_duration / max(target_natural_slot, 0.25)
            if needed_ratio > 1.45:
                boost_pct = min(45, max(18, int(round((needed_ratio - 1.0) * 80.0))))
                adaptive_rate = max(-25, min(50, int(round(rate_pct)) + boost_pct))
                if adaptive_rate >= int(round(rate_pct)) + 6:
                    fast_raw_wav = Path(tmp_dir) / "raw_fast.wav"
                    fast_cache_path = _build_raw_cache_path(
                        cache_dir=cache_dir,
                        spoken_text=spoken_text,
                        backend=backend,
                        voice=voice,
                        rate_pct=adaptive_rate,
                        pitch_hz=pitch_hz,
                        sample_rate=sample_rate,
                    )
                    try:
                        if _is_usable_cached_wav(fast_cache_path, sample_rate):
                            assert fast_cache_path is not None
                            shutil.copy2(fast_cache_path, fast_raw_wav)
                        else:
                            synth(
                                spoken_text,
                                fast_raw_wav,
                                sample_rate=sample_rate,
                                voice=voice,
                                rate_pct=adaptive_rate,
                                pitch_hz=pitch_hz,
                            )
                            if fast_cache_path is not None and _is_usable_cached_wav(
                                fast_raw_wav, sample_rate
                            ):
                                try:
                                    _atomic_save_wav(
                                        fast_raw_wav,
                                        fast_cache_path,
                                        sample_rate,
                                        copy_only=True,
                                    )
                                except Exception:
                                    pass
                        if _is_usable_cached_wav(fast_raw_wav, sample_rate):
                            trim_wav_silence(fast_raw_wav, pad_ms=10.0)
                            fast_dur = get_wav_duration(fast_raw_wav)
                            if slot_duration > 0.0 and fast_dur > slot_duration * 1.03:
                                fast_dur = compress_internal_silences(
                                    fast_raw_wav,
                                    target_duration=slot_duration,
                                )
                            if 0.1 < fast_dur < fit_source_duration * 0.96:
                                native_speed_factor = fit_source_duration / fast_dur
                                shutil.copy2(fast_raw_wav, raw_seg_wav)
                                fit_source_duration = fast_dur
                                # Recompute comfortable gap borrow for the faster native clip
                                effective_slot = slot_duration
                                if (
                                    max_slot > slot_duration
                                    and fit_source_duration > slot_duration * 1.05
                                ):
                                    effective_slot = min(
                                        max_slot,
                                        max(slot_duration, fit_source_duration / 1.06),
                                    )
                    except Exception:
                        pass

        # Account for any native neural speedup already baked into raw_seg_wav so
        # FFmpeg atempo never stacks on top into unintelligible >2x speech.
        if native_speed_factor > 1.0:
            total_soft_cap = max(max_speed, min(1.55, max_speed + 0.20))
            total_drift_cap = max(
                effective_cap, min(_MAX_TOTAL_COMBINED_SPEED, effective_cap + 0.10)
            )
            remaining_max_speed = max(1.0, total_soft_cap / native_speed_factor)
            remaining_effective_cap = max(1.0, total_drift_cap / native_speed_factor)
        else:
            total_drift_cap = max(effective_cap, _MAX_TOTAL_COMBINED_SPEED)
            remaining_max_speed = max_speed
            remaining_effective_cap = effective_cap

        applied_tempo = base_tempo
        expected_duration = (
            fit_source_duration / base_tempo if base_tempo > 0 else fit_source_duration
        )
        if (
            remaining_max_speed > 1.0
            and effective_slot > 0.0
            and expected_duration > effective_slot * 1.03
        ):
            fit_tempo = fit_source_duration / effective_slot
            applied_tempo = min(
                max(remaining_max_speed, base_tempo), max(base_tempo, fit_tempo)
            )

        if (
            prevent_drift
            and hard_slot_limit is not None
            and hard_slot_limit > 0.0
            and (fit_source_duration / max(applied_tempo, 1e-3)) > hard_slot_limit
        ):
            drift_tempo = fit_source_duration / hard_slot_limit
            applied_tempo = min(
                max(remaining_effective_cap, applied_tempo),
                max(applied_tempo, drift_tempo),
            )

        out_wav.parent.mkdir(parents=True, exist_ok=True)
        if abs(applied_tempo - 1.0) <= 1e-3 and _is_matching_pcm16_mono_wav(
            raw_seg_wav, sample_rate
        ):
            shutil.copy2(raw_seg_wav, out_wav)
        else:
            convert_to_wav(
                raw_seg_wav,
                out_wav,
                sample_rate=sample_rate,
                tempo=applied_tempo,
            )
            # Remove WSOLA/atempo trailing padding so clip stays tightly inside slot
            trim_wav_silence(out_wav, pad_ms=8.0)
            # Guard against WSOLA frame-rounding overshoot past hard_slot_limit
            if (
                prevent_drift
                and hard_slot_limit is not None
                and hard_slot_limit > 0.25
            ):
                post_dur = get_wav_duration(out_wav)
                if post_dur > hard_slot_limit + 0.015:
                    combined_now = max(applied_tempo * native_speed_factor, 1.0)
                    nudge = min(
                        post_dur / hard_slot_limit,
                        max(1.0, total_drift_cap / combined_now),
                    )
                    if nudge > 1.015:
                        tmp_nudge = Path(tmp_dir) / "nudge.wav"
                        try:
                            convert_to_wav(
                                out_wav,
                                tmp_nudge,
                                sample_rate=sample_rate,
                                tempo=nudge,
                            )
                            trim_wav_silence(tmp_nudge, pad_ms=6.0)
                            shutil.copy2(tmp_nudge, out_wav)
                            applied_tempo = round(applied_tempo * nudge, 3)
                        except Exception:
                            pass
    reported_tempo = round(applied_tempo * native_speed_factor, 3)
    final_duration = get_wav_duration(out_wav)
    if cache_file is not None:
        try:
            shutil.copy2(out_wav, cache_file)
            (cache_file.with_suffix(".json")).write_text(
                json.dumps(
                    {
                        "raw_duration": raw_duration,
                        "applied_tempo": reported_tempo,
                        "effective_slot": effective_slot,
                    }
                ),
                encoding="utf-8",
            )
        except Exception:
            pass
    return raw_duration, final_duration, reported_tempo, effective_slot, False


def synthesize_preview(
    text: str,
    output_wav_path: Path,
    slot_duration: float = 0.0,
    backend: str = "edge",
    voice: str = DEFAULT_EDGE_VOICE,
    max_speed: float = 1.35,
    rate_pct: int = 0,
    pitch_hz: int = 0,
    style: str = "",
    emotion: str = "",
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    cache_dir: Path | None = None,
    synthesizer_fn: Callable[..., Path] | None = None,
) -> dict[str, Any]:
    """Synthesize a single Khmer text line to a WAV file for UI/CLI preview."""
    cleaned = text.strip()
    if not cleaned:
        raise ValueError("Preview text cannot be empty.")

    eff_rate = int(round(rate_pct))
    eff_pitch = int(round(pitch_hz))
    emo_gain_db = 0.0
    clean_emotion = str(emotion or "").strip().lower()
    if backend == "edge" and clean_emotion:
        from pipeline.voice_match import resolve_edge_emotion_preset

        emo_preset = resolve_edge_emotion_preset(clean_emotion)
        if emo_preset is not None:
            eff_rate += int(emo_preset["rate_pct"])
            eff_pitch += int(emo_preset["pitch_hz"])
            emo_gain_db = float(emo_preset["gain_db"])

    synth = synthesizer_fn or get_tts_synthesizer(backend)
    resolved_cache = cache_dir if cache_dir is not None else (
        default_tts_cache_dir() if synthesizer_fn is None else None
    )
    output_wav_path.parent.mkdir(parents=True, exist_ok=True)
    raw_duration, final_duration, applied_tempo, _, _ = _synthesize_fitted_segment(
        km_text=cleaned,
        out_wav=output_wav_path,
        slot_duration=max(0.0, float(slot_duration)),
        synth=synth,
        voice=voice,
        max_speed=max_speed,
        sample_rate=sample_rate,
        backend=backend,
        rate_pct=eff_rate,
        pitch_hz=eff_pitch,
        style=str(style or "").strip(),
        cache_dir=resolved_cache,
    )
    if backend == "edge" and clean_emotion:
        from pipeline.voice_match import apply_emotion_tone, apply_gain_db

        apply_emotion_tone(output_wav_path, clean_emotion, sample_rate=sample_rate)
        if emo_gain_db:
            apply_gain_db(output_wav_path, emo_gain_db, sample_rate)
    from pipeline.merge import polish_vocal_wav

    polish_vocal_wav(output_wav_path, sample_rate=sample_rate)
    final_duration = get_wav_duration(output_wav_path)
    return {
        "backend": backend,
        "voice": voice,
        "emotion": clean_emotion,
        "output_wav": str(output_wav_path),
        "raw_tts_duration": round(raw_duration, 3),
        "final_tts_duration": round(final_duration, 3),
        "tempo": round(applied_tempo, 3),
    }


def preview_segments_batch(
    items: list[dict[str, Any]],
    backend: str = "edge",
    default_voice: str = DEFAULT_EDGE_VOICE,
    max_speed: float = 1.35,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    cache_dir: Path | None = None,
    synthesizer_fn: Callable[..., Path] | None = None,
) -> list[dict[str, Any]]:
    """Measure/pre-cache TTS durations & tempos for many segments in one call."""
    synth = synthesizer_fn or get_tts_synthesizer(backend)
    resolved_cache = cache_dir if cache_dir is not None else default_tts_cache_dir()

    results: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="khmer_preview_batch_") as tmp_dir:
        tmp = Path(tmp_dir)
        prefetch_jobs: list[tuple[int, str, str, int, int, Path | None]] = []
        prepared: list[tuple[int, str, float, str, int, int]] = []

        for item in items:
            idx = int(item.get("index", 0))
            text = str(item.get("text", "")).strip()
            if not text:
                continue
            slot = max(0.0, float(item.get("slot_duration", 0.0) or 0.0))
            voice = str(item.get("voice") or default_voice)
            rate_pct = int(round(float(item.get("rate", 0) or 0)))
            pitch_hz = int(round(float(item.get("pitch", 0) or 0)))
            emotion = str(item.get("emotion") or "").strip().lower()
            if backend == "edge" and emotion:
                from pipeline.voice_match import resolve_edge_emotion_preset

                emo_preset = resolve_edge_emotion_preset(emotion)
                if emo_preset is not None:
                    rate_pct += int(emo_preset["rate_pct"])
                    pitch_hz += int(emo_preset["pitch_hz"])
            prepared.append((idx, text, slot, voice, rate_pct, pitch_hz))

            spoken = normalize_khmer_tts_text(text)
            if backend == "edge" and synth is _synthesize_edge and has_speakable_text(spoken):
                paths = _build_cache_paths(
                    cache_dir=resolved_cache,
                    spoken_text=spoken,
                    backend=backend,
                    voice=voice,
                    slot_duration=slot,
                    max_slot_duration=None,
                    hard_slot_limit=None,
                    max_speed=max_speed,
                    effective_cap=max_speed,
                    rate_pct=rate_pct,
                    pitch_hz=pitch_hz,
                    sample_rate=sample_rate,
                )
                if paths is None or not (paths[0].is_file() and paths[1].is_file()):
                    prefetch_jobs.append((idx, spoken, voice, rate_pct, pitch_hz, None))

        prefetched = (
            _prefetch_edge_raw_wavs(prefetch_jobs, tmp, sample_rate)
            if prefetch_jobs
            else {}
        )

        for idx, text, slot, voice, rate_pct, pitch_hz in prepared:
            out_wav = tmp / f"p_{idx}.wav"
            _, final_dur, tempo, _, cached = _synthesize_fitted_segment(
                km_text=text,
                out_wav=out_wav,
                slot_duration=slot,
                synth=synth,
                voice=voice,
                max_speed=max_speed,
                sample_rate=sample_rate,
                backend=backend,
                rate_pct=rate_pct,
                pitch_hz=pitch_hz,
                prevent_drift=False,
                cache_dir=resolved_cache,
                prefetched_raw_wav=prefetched.get(idx),
            )
            results.append(
                {
                    "index": idx,
                    "duration": round(final_dur, 3),
                    "tempo": round(tempo, 3),
                    "cached": cached,
                }
            )
    return results


_SHARED_VOICE_PROSODY_PRESETS: tuple[tuple[int, int], ...] = (
    (0, 0),
    (9, 4),
    (-9, -3),
    (11, 5),
    (-10, -4),
)


def _build_shared_voice_prosody_offsets(
    segments: list[dict[str, Any]],
    speaker_voices: dict[str, str] | None,
    default_voice: str,
) -> dict[str, tuple[int, int]]:
    """Assign subtle (pitch_hz, rate_pct) offsets when 2+ speakers share the same voice."""
    speakers_by_voice: dict[str, list[str]] = {}
    for seg in segments:
        if not str(seg.get("km_text", "")).strip():
            continue
        spk = str(seg.get("speaker", "SPEAKER_00"))
        resolved_voice = str(
            seg.get("voice")
            or (speaker_voices or {}).get(spk)
            or default_voice
        )
        group = speakers_by_voice.setdefault(resolved_voice, [])
        if spk not in group:
            group.append(spk)

    offsets: dict[str, tuple[int, int]] = {}
    for group in speakers_by_voice.values():
        if len(group) <= 1:
            continue
        for rank, spk in enumerate(group):
            offsets[spk] = _SHARED_VOICE_PROSODY_PRESETS[
                rank % len(_SHARED_VOICE_PROSODY_PRESETS)
            ]
    return offsets


def synthesize_segments(
    segments: list[dict[str, Any]],
    output_wav_path: Path,
    segments_dir: Path,
    total_duration: float = 0.0,
    backend: str = "edge",
    voice: str = DEFAULT_EDGE_VOICE,
    speaker_voices: dict[str, str] | None = None,
    max_speed: float = 1.35,
    fit_gaps: bool = False,
    prevent_drift: bool = True,
    cache_dir: Path | None = None,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    synthesizer_fn: Callable[..., Path] | None = None,
    delivery_plan: dict[int, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Synthesize translated Khmer segments and assemble dubbed_audio.wav.

    ``delivery_plan`` (see :mod:`pipeline.voice_match`) optionally maps segment
    indices to per-line voice swaps, pitch offsets and loudness gains that make
    the Khmer voice follow the original actor's delivery.
    """
    synth = synthesizer_fn or get_tts_synthesizer(backend)
    segments_dir.mkdir(parents=True, exist_ok=True)
    started_at = time.perf_counter()

    timeline_entries: list[tuple[float, Path]] = []
    segment_reports: list[dict[str, Any]] = []
    cursor_sec = 0.0
    cache_hits = 0
    max_drift_sec = 0.0

    shared_voice_offsets = (
        _build_shared_voice_prosody_offsets(segments, speaker_voices, voice)
        if backend == "edge"
        else {}
    )
    prepared_jobs: list[dict[str, Any]] = []
    prefetch_jobs: list[tuple[int, str, str, int, int, Path | None]] = []
    gemini_prefetch_jobs: list[tuple[int, str, str, str, Path | None]] = []
    pre_raw_cached: dict[int, Path] = {}
    pre_cached_count = 0
    pre_raw_count = 0
    for idx, seg in enumerate(segments):
        km_text = str(seg.get("km_text", "")).strip()
        if not km_text:
            continue

        start_sec = max(0.0, float(seg.get("start", 0.0)))
        end_sec = max(start_sec, float(seg.get("end", start_sec)))
        slot_duration = end_sec - start_sec
        next_spoken = _find_next_spoken_start(segments, idx, start_sec, end_sec)
        hard_slot_limit = (
            max(0.2, next_spoken - start_sec - 0.04)
            if next_spoken is not None
            else None
        )
        max_slot = (
            _compute_gap_aware_max_slot(
                segments, idx, start_sec, end_sec, total_duration
            )
            if fit_gaps
            else slot_duration
        )
        speaker = str(seg.get("speaker", "SPEAKER_00"))
        seg_voice = str(
            seg.get("voice")
            or (speaker_voices or {}).get(speaker)
            or voice
        )
        line_plan = (delivery_plan or {}).get(idx) or {}
        if line_plan.get("voice") and not seg.get("voice"):
            seg_voice = str(line_plan["voice"])
        # Do not inherit the original speaker's shared-voice prosody offset when
        # a line was gender-swapped to a different voice (prevents distorting the
        # swapped voice's pitch).
        if line_plan.get("swapped") and not seg.get("voice"):
            auto_pitch, auto_rate = (0, 0)
        else:
            auto_pitch, auto_rate = shared_voice_offsets.get(speaker, (0, 0))
        explicit_emotion = str(seg.get("emotion") or "").strip().lower()
        seg_emotion = explicit_emotion or str(line_plan.get("emotion") or "").strip().lower()
        emo_preset = None
        if backend == "edge" and explicit_emotion:
            from pipeline.voice_match import resolve_edge_emotion_preset

            emo_preset = resolve_edge_emotion_preset(explicit_emotion)

        seg_rate = int(
            round(float(seg["rate"] if seg.get("rate") is not None else auto_rate))
        )
        if emo_preset is not None:
            seg_rate += int(emo_preset["rate_pct"])
        elif seg.get("rate") is None and line_plan.get("rate_pct"):
            seg_rate += int(line_plan["rate_pct"])

        seg_pitch = int(
            round(float(seg["pitch"] if seg.get("pitch") is not None else auto_pitch))
        )
        if emo_preset is not None:
            seg_pitch += int(emo_preset["pitch_hz"])
        elif seg.get("pitch") is None and line_plan.get("pitch_hz"):
            seg_pitch += int(line_plan["pitch_hz"])

        seg_gain_db = (
            float(emo_preset["gain_db"])
            if emo_preset is not None
            else float(line_plan.get("gain_db") or 0.0)
        )
        seg_style = str(seg.get("style") or line_plan.get("style") or "").strip()
        spoken_text = normalize_khmer_tts_text(km_text)

        effective_cap = _compute_effective_speed_cap(
            max_speed, hard_slot_limit, prevent_drift
        )

        is_cached = False
        if cache_dir is not None:
            paths = _build_cache_paths(
                cache_dir=cache_dir,
                spoken_text=spoken_text,
                backend=backend,
                voice=seg_voice,
                slot_duration=slot_duration,
                max_slot_duration=max_slot,
                hard_slot_limit=hard_slot_limit,
                max_speed=max_speed,
                effective_cap=effective_cap,
                rate_pct=seg_rate,
                pitch_hz=seg_pitch,
                sample_rate=sample_rate,
                style=seg_style,
            )
            if paths is not None and paths[0].is_file() and paths[1].is_file():
                is_cached = True
                pre_cached_count += 1

        if not is_cached and has_speakable_text(spoken_text):
            raw_cache_path = _build_raw_cache_path(
                cache_dir=cache_dir,
                spoken_text=spoken_text,
                backend=backend,
                voice=seg_voice,
                rate_pct=seg_rate,
                pitch_hz=seg_pitch,
                sample_rate=sample_rate,
                style=seg_style,
            )
            if _is_usable_cached_wav(raw_cache_path, sample_rate):
                assert raw_cache_path is not None
                pre_raw_cached[idx] = raw_cache_path
                pre_raw_count += 1
            elif backend == "edge" and synth is _synthesize_edge:
                prefetch_jobs.append(
                    (idx, spoken_text, seg_voice, seg_rate, seg_pitch, raw_cache_path)
                )
            elif backend == "gemini" and synth is _synthesize_gemini:
                gemini_prefetch_jobs.append(
                    (idx, spoken_text, seg_voice, seg_style, raw_cache_path)
                )

        prepared_jobs.append(
            {
                "idx": idx,
                "km_text": km_text,
                "start_sec": start_sec,
                "end_sec": end_sec,
                "slot_duration": slot_duration,
                "max_slot": max_slot,
                "hard_slot_limit": hard_slot_limit,
                "speaker": speaker,
                "voice": seg_voice,
                "rate": seg_rate,
                "pitch": seg_pitch,
                "style": seg_style,
                "emotion": seg_emotion,
                "gain_db": seg_gain_db,
                "voice_swapped": bool(line_plan.get("swapped")),
            }
        )

    total_jobs = len(prepared_jobs)
    if total_jobs > 0:
        if pre_raw_count > 0:
            to_synth = max(0, total_jobs - pre_cached_count - pre_raw_count)
            print(
                f"[tts] Prepared {total_jobs} spoken segment(s) "
                f"({pre_cached_count} cached, {pre_raw_count} raw-cached, {to_synth} to synthesize).",
                file=sys.stderr,
                flush=True,
            )
        else:
            print(
                f"[tts] Prepared {total_jobs} spoken segment(s) "
                f"({pre_cached_count} cached, {total_jobs - pre_cached_count} to synthesize).",
                file=sys.stderr,
                flush=True,
            )

    with tempfile.TemporaryDirectory(prefix="khmer_edge_batch_") as prefetch_dir:
        prefetched_raw = {
            **pre_raw_cached,
            **(
                _prefetch_edge_raw_wavs(prefetch_jobs, Path(prefetch_dir), sample_rate)
                if prefetch_jobs
                else {}
            ),
            **(
                _prefetch_gemini_raw_wavs(gemini_prefetch_jobs, Path(prefetch_dir), sample_rate)
                if gemini_prefetch_jobs
                else {}
            ),
        }

        def _fit_one_job(
            job: dict[str, Any],
        ) -> tuple[dict[str, Any], Path, float, float, float, float, bool]:
            idx = job["idx"]
            seg_wav = segments_dir / f"seg_{idx:04d}.wav"
            raw_duration, final_seg_duration, applied_tempo, effective_slot, cached = (
                _synthesize_fitted_segment(
                    km_text=job["km_text"],
                    out_wav=seg_wav,
                    slot_duration=job["slot_duration"],
                    synth=synth,
                    voice=job["voice"],
                    max_speed=max_speed,
                    sample_rate=sample_rate,
                    max_slot_duration=job["max_slot"],
                    backend=backend,
                    rate_pct=job["rate"],
                    pitch_hz=job["pitch"],
                    style=job["style"],
                    hard_slot_limit=job["hard_slot_limit"],
                    prevent_drift=prevent_drift,
                    cache_dir=cache_dir,
                    prefetched_raw_wav=prefetched_raw.get(idx),
                )
            )
            return (
                job,
                seg_wav,
                raw_duration,
                final_seg_duration,
                applied_tempo,
                effective_slot,
                cached,
            )

        # Parallelize local silence-trim + FFmpeg atempo fitting when raw WAVs are ready.
        can_parallel_fit = (
            total_jobs >= 4
            and (
                (backend == "edge" and synth is _synthesize_edge)
                or (backend == "gemini" and synth is _synthesize_gemini and len(prefetched_raw) >= total_jobs // 2)
            )
        )
        if can_parallel_fit:
            fit_workers = min(4, max(2, os.cpu_count() or 2), total_jobs)
            with ThreadPoolExecutor(max_workers=fit_workers) as pool:
                fitted_results = list(pool.map(_fit_one_job, prepared_jobs))
        else:
            fitted_results = [_fit_one_job(job) for job in prepared_jobs]

        for pos, (
            job,
            seg_wav,
            raw_duration,
            final_seg_duration,
            applied_tempo,
            effective_slot,
            cached,
        ) in enumerate(fitted_results, start=1):
            idx = job["idx"]
            if cached:
                cache_hits += 1
            if total_jobs >= 5 and (pos == 1 or pos % 10 == 0 or pos == total_jobs):
                src_tag = "cached" if cached else f"tempo={applied_tempo:.2f}x"
                print(
                    f"[tts] Fitted segment {pos}/{total_jobs} ({src_tag})...",
                    file=sys.stderr,
                    flush=True,
                )

            start_sec = job["start_sec"]
            max_slot = job["max_slot"]
            hard_limit = job["hard_slot_limit"]
            placed_start = max(cursor_sec, start_sec)
            drift_sec = max(0.0, round(placed_start - start_sec, 3))

            # Active drift recovery: if an earlier segment pushed this line late
            # (or FFmpeg atempo overshot slightly), tighten this segment so the
            # timeline catches back up to zero drift instead of snowballing.
            if (
                prevent_drift
                and hard_limit is not None
                and final_seg_duration > 0.25
            ):
                hard_end = start_sec + hard_limit
                remaining_budget = max(0.25, hard_end - placed_start)
                if final_seg_duration > remaining_budget + 0.015:
                    # Try tightening any remaining internal pauses first before extra tempo.
                    final_seg_duration = compress_internal_silences(
                        seg_wav,
                        target_duration=remaining_budget,
                    )
                if final_seg_duration > remaining_budget + 0.015:
                    extra_tempo = final_seg_duration / remaining_budget
                    max_extra = max(
                        1.0, _MAX_TOTAL_COMBINED_SPEED / max(applied_tempo, 1.0)
                    )
                    needed = min(extra_tempo, max_extra)
                    if needed > 1.02:
                        tmp_tight = seg_wav.with_suffix(".tight.wav")
                        try:
                            convert_to_wav(
                                seg_wav,
                                tmp_tight,
                                sample_rate=sample_rate,
                                tempo=needed,
                            )
                            trim_wav_silence(tmp_tight, pad_ms=8.0)
                            tmp_tight.replace(seg_wav)
                            final_seg_duration = get_wav_duration(seg_wav)
                            applied_tempo = round(applied_tempo * needed, 3)
                        except Exception:
                            tmp_tight.unlink(missing_ok=True)

            if drift_sec > max_drift_sec:
                max_drift_sec = drift_sec

            # When a short Khmer exclamation has plenty of room inside a longer
            # dialogue slot, gently center it inside the actor's speech window
            # (up to +140ms) instead of firing early at the leading edge.
            slot_dur = job["slot_duration"]
            timeline_start = start_sec
            if (
                placed_start <= start_sec + 0.005
                and slot_dur >= 1.2
                and 0.15 < final_seg_duration < slot_dur * 0.65
            ):
                slack = slot_dur - final_seg_duration
                nudge = min(0.14, slack * 0.18)
                max_safe_end = (
                    start_sec + hard_limit
                    if hard_limit is not None
                    else job["end_sec"]
                )
                if start_sec + nudge + final_seg_duration <= max_safe_end:
                    timeline_start = round(start_sec + nudge, 3)

            if backend == "edge" and job["emotion"]:
                try:
                    from pipeline.voice_match import apply_emotion_tone

                    apply_emotion_tone(seg_wav, job["emotion"], sample_rate=sample_rate)
                except Exception:
                    pass

            applied_gain_db = 0.0
            if job["gain_db"]:
                try:
                    from pipeline.voice_match import apply_gain_db

                    applied_gain_db = apply_gain_db(seg_wav, job["gain_db"], sample_rate)
                except Exception:
                    applied_gain_db = 0.0

            cursor_sec = max(placed_start, timeline_start) + final_seg_duration

            overflow_sec = max(0.0, round(final_seg_duration - max_slot, 3)) if max_slot > 0 else 0.0
            timeline_entries.append((timeline_start, seg_wav))
            segment_reports.append(
                {
                    "index": idx,
                    "start": start_sec,
                    "end": job["end_sec"],
                    "speaker": job["speaker"],
                    "voice": job["voice"],
                    "rate": job["rate"],
                    "pitch": job["pitch"],
                    "style": job["style"],
                    "emotion": job["emotion"],
                    "gain_db": applied_gain_db,
                    "voice_swapped": job["voice_swapped"],
                    "effective_slot": round(effective_slot, 3),
                    "raw_tts_duration": round(raw_duration, 3),
                    "final_tts_duration": round(final_seg_duration, 3),
                    "tempo": round(applied_tempo, 3),
                    "overflow_sec": overflow_sec,
                    "drift_sec": drift_sec,
                    "cached": cached,
                    "wav": str(seg_wav),
                }
            )

    print(
        f"[tts] Assembling timeline WAV ({len(timeline_entries)} clip(s))...",
        file=sys.stderr,
        flush=True,
    )
    assemble_timeline_wav(
        timeline_entries,
        output_wav_path,
        total_duration=total_duration,
        sample_rate=sample_rate,
    )
    elapsed_sec = time.perf_counter() - started_at
    print(
        f"[tts] Speech synthesis finished in {elapsed_sec:.1f}s "
        f"({len(segment_reports)} segment(s), {cache_hits} cache hit(s)).",
        file=sys.stderr,
        flush=True,
    )

    return {
        "backend": backend,
        "output_wav": str(output_wav_path),
        "segments_dir": str(segments_dir),
        "segment_count": len(segment_reports),
        "cache_hits": cache_hits,
        "max_drift_sec": max_drift_sec,
        "duration": round(get_wav_duration(output_wav_path), 3),
        "elapsed_sec": round(elapsed_sec, 2),
        "segments": segment_reports,
    }
