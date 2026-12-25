"""Khmer text-to-speech backends and segment-aligned dubbing synthesis."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import shutil
import sys
import tempfile
import time
import uuid
import wave
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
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
        "deep_preset": "km-KH-PisethNeural:narrator",
        "high_preset": "km-KH-PisethNeural:energetic",
        "palette": [
            "km-KH-PisethNeural:narrator",
            "km-KH-PisethNeural",
            "km-KH-PisethNeural:energetic",
        ],
        "ranks": {
            3: [0, 1, 2],
        },
    },
    "female": {
        "base": "km-KH-SreymomNeural",
        "center_hz": 210.0,
        "deep_hz": 198.0,
        "high_hz": 225.0,
        "deep_preset": "km-KH-SreymomNeural:soft",
        "high_preset": "km-KH-SreymomNeural:bright",
        "palette": [
            "km-KH-SreymomNeural:soft",
            "km-KH-SreymomNeural",
            "km-KH-SreymomNeural:bright",
        ],
        "ranks": {
            3: [0, 1, 2],
        },
    },
}
# Curated natural-sounding Edge TTS presets (mild pitch/rate deltas only so
# voices stay clear and avoid robotic/chipmunk artifacts).
EDGE_VOICE_PRESETS: dict[str, tuple[str, int, int]] = {
    "km-KH-SreymomNeural:bright": ("km-KH-SreymomNeural", 10, 4),
    "km-KH-SreymomNeural:soft": ("km-KH-SreymomNeural", -8, -4),
    "km-KH-PisethNeural:narrator": ("km-KH-PisethNeural", -10, -4),
    "km-KH-PisethNeural:energetic": ("km-KH-PisethNeural", 10, 5),
}
# Fallback mapping so older saved sessions referencing retired presets still
# resolve cleanly to the nearest natural voice.
_LEGACY_EDGE_VOICE_ALIASES: dict[str, str] = {
    "km-KH-SreymomNeural:cheerful": "km-KH-SreymomNeural:bright",
    "km-KH-SreymomNeural:calm": "km-KH-SreymomNeural:soft",
    "km-KH-SreymomNeural:storyteller": "km-KH-SreymomNeural:soft",
    "km-KH-SreymomNeural:documentary": "km-KH-SreymomNeural:soft",
    "km-KH-SreymomNeural:newsreader": "km-KH-SreymomNeural",
    "km-KH-PisethNeural:deep": "km-KH-PisethNeural:narrator",
    "km-KH-PisethNeural:calm": "km-KH-PisethNeural:narrator",
    "km-KH-PisethNeural:storyteller": "km-KH-PisethNeural:narrator",
    "km-KH-PisethNeural:newsreader": "km-KH-PisethNeural",
    "km-KH-PisethNeural:youthful": "km-KH-PisethNeural:energetic",
}


def resolve_edge_voice_preset(
    voice: str,
    pitch_hz: int = 0,
    rate_pct: int = 0,
) -> tuple[str, int, int]:
    """Resolve virtual Edge voice presets into (base_voice, pitch_hz, rate_pct)."""
    cleaned = str(voice or DEFAULT_EDGE_VOICE).strip() or DEFAULT_EDGE_VOICE
    cleaned = _LEGACY_EDGE_VOICE_ALIASES.get(cleaned, cleaned)
    preset = EDGE_VOICE_PRESETS.get(cleaned)
    if preset is None:
        return cleaned, int(round(pitch_hz)), int(round(rate_pct))
    base_voice, preset_pitch, preset_rate = preset
    return (
        base_voice,
        preset_pitch + int(round(pitch_hz)),
        preset_rate + int(round(rate_pct)),
    )


def _select_pitch_ranked_presets(
    gender: str,
    ranked_speakers: list[tuple[str, float | None]],
) -> list[str]:
    """Choose distinct Edge presets ordered from lowest to highest speaker pitch."""
    profile = _GENDER_ROUTING_PROFILES[gender]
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
) -> dict[str, str] | None:
    """Build speaker->voice mapping using detected genders and pitch-ranked presets."""
    resolved: dict[str, str] = {}
    if isinstance(speaker_genders, dict):
        grouped: dict[str, list[tuple[str, float | None]]] = {}
        for speaker, raw_gender in speaker_genders.items():
            gender = str(raw_gender or "").strip().lower()
            if gender not in _GENDER_ROUTING_PROFILES:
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
            center_hz = _GENDER_ROUTING_PROFILES[gender]["center_hz"]
            ranked = sorted(
                entries,
                key=lambda item: (
                    item[1] if item[1] is not None else center_hz,
                    item[0],
                ),
            )
            presets = _select_pitch_ranked_presets(gender, ranked)
            for (spk, _pitch), preset_id in zip(ranked, presets):
                resolved[spk] = preset_id

    if explicit_voices:
        for speaker, voice_id in explicit_voices.items():
            if str(voice_id or "").strip():
                resolved[str(speaker)] = str(voice_id).strip()
    return resolved or None
DEFAULT_MMS_MODEL = "facebook/mms-tts-khm"
DEFAULT_SAMPLE_RATE = 24000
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
    mms_model: str = DEFAULT_MMS_MODEL,
    **_kwargs: Any,
) -> Path:
    global _LAST_EDGE_CALL_AT
    last_exc: Exception | None = None

    for attempt in range(3):
        elapsed = time.monotonic() - _LAST_EDGE_CALL_AT
        if _LAST_EDGE_CALL_AT > 0.0 and elapsed < _EDGE_MIN_INTERVAL_SEC:
            time.sleep(_EDGE_MIN_INTERVAL_SEC - elapsed)
        _LAST_EDGE_CALL_AT = time.monotonic()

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

    # Edge TTS service rate-limit / 1006 / voice outage fallback -> try gTTS then offline MMS.
    print(
        f"[tts] Edge TTS unavailable ({last_exc}); falling back to gTTS/MMS for this segment.",
        file=sys.stderr,
        flush=True,
    )
    for fallback_name, fallback_fn in (
        ("gtts", _synthesize_gtts),
        ("mms", _synthesize_mms),
    ):
        try:
            return fallback_fn(
                text,
                out_wav,
                sample_rate=sample_rate,
                mms_model=mms_model,
            )
        except Exception as fb_exc:
            print(
                f"[tts] Fallback '{fallback_name}' failed: {fb_exc}",
                file=sys.stderr,
                flush=True,
            )

    assert last_exc is not None
    raise last_exc


def _synthesize_gtts(
    text: str,
    out_wav: Path,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    **_kwargs: Any,
) -> Path:
    from gtts import gTTS

    with tempfile.TemporaryDirectory(prefix="khmer_gtts_") as tmp_dir:
        mp3_path = Path(tmp_dir) / "seg.mp3"
        tts = gTTS(text=text, lang="km", slow=False)
        tts.save(str(mp3_path))
        return convert_to_wav(mp3_path, out_wav, sample_rate=sample_rate)


@lru_cache(maxsize=2)
def _load_mms_model(repo_id: str) -> tuple[Any, Any]:
    """Load and cache a Hugging Face VITS Khmer TTS model and tokenizer."""
    from transformers import AutoTokenizer, VitsModel
    from pipeline.device import resolve_torch_device

    tokenizer = AutoTokenizer.from_pretrained(repo_id)
    model = VitsModel.from_pretrained(repo_id)
    model.eval()
    device = resolve_torch_device()
    if device == "cuda":
        try:
            model = model.to("cuda")
        except Exception:
            model = model.to("cpu")
    return tokenizer, model


def _synthesize_mms(
    text: str,
    out_wav: Path,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    mms_model: str = DEFAULT_MMS_MODEL,
    **_kwargs: Any,
) -> Path:
    import torch

    tokenizer, model = _load_mms_model(mms_model)
    inputs = tokenizer(text, return_tensors="pt")
    try:
        model_device = next(model.parameters()).device
        inputs = {k: v.to(model_device) for k, v in inputs.items()}
    except Exception:
        pass
    with torch.no_grad():
        waveform = model(**inputs).waveform.squeeze().cpu().numpy()

    native_rate = int(getattr(model.config, "sampling_rate", 16000))
    with tempfile.TemporaryDirectory(prefix="khmer_mms_") as tmp_dir:
        raw_wav = Path(tmp_dir) / "raw.wav"
        write_pcm16_mono_wav(waveform, raw_wav, sample_rate=native_rate)
        return convert_to_wav(raw_wav, out_wav, sample_rate=sample_rate)


TTS_BACKENDS: dict[str, Callable[..., Path]] = {
    "edge": _synthesize_edge,
    "gtts": _synthesize_gtts,
    "mms": _synthesize_mms,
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


def _build_cache_paths(
    cache_dir: Path | None,
    spoken_text: str,
    backend: str,
    voice: str,
    mms_model: str,
    slot_duration: float,
    max_slot_duration: float | None,
    hard_slot_limit: float | None,
    max_speed: float,
    effective_cap: float,
    rate_pct: int,
    pitch_hz: int,
    sample_rate: int,
) -> tuple[Path, Path] | None:
    if cache_dir is None:
        return None
    cache_dir.mkdir(parents=True, exist_ok=True)
    digest = _compute_segment_cache_key(
        {
            "v": 4,
            "text": spoken_text,
            "backend": backend,
            "voice": voice,
            "mms_model": mms_model if backend == "mms" else "",
            "slot": round(slot_duration, 3),
            "max_slot": round(max_slot_duration or slot_duration, 3),
            "hard_limit": round(hard_slot_limit, 3) if hard_slot_limit else None,
            "max_speed": round(max_speed, 3),
            "effective_cap": round(effective_cap, 3),
            "rate": rate_pct,
            "pitch": pitch_hz,
            "sr": sample_rate,
        }
    )
    return cache_dir / f"{digest}.wav", cache_dir / f"{digest}.json"


def _build_raw_cache_path(
    cache_dir: Path | None,
    spoken_text: str,
    backend: str,
    voice: str,
    mms_model: str,
    rate_pct: int,
    pitch_hz: int,
    sample_rate: int,
) -> Path | None:
    """Return persistent cache path for raw unfitted TTS audio before silence trim/atempo."""
    if cache_dir is None:
        return None
    raw_dir = cache_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    digest = _compute_segment_cache_key(
        {
            "v": 2,
            "text": spoken_text,
            "backend": backend,
            "voice": voice,
            "mms_model": mms_model if backend == "mms" else "",
            "rate": rate_pct,
            "pitch": pitch_hz,
            "sr": sample_rate,
        }
    )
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
    mms_model: str,
    max_speed: float,
    sample_rate: int,
    max_slot_duration: float | None = None,
    backend: str = "edge",
    rate_pct: int = 0,
    pitch_hz: int = 0,
    hard_slot_limit: float | None = None,
    prevent_drift: bool = True,
    cache_dir: Path | None = None,
    prefetched_raw_wav: Path | None = None,
) -> tuple[float, float, float, float, bool]:
    """Synthesize one segment, normalize Khmer text, trim silence, and fit slot timing."""
    spoken_text = normalize_khmer_tts_text(km_text) or km_text.strip()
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
        mms_model=mms_model,
        slot_duration=slot_duration,
        max_slot_duration=max_slot_duration,
        hard_slot_limit=hard_slot_limit,
        max_speed=max_speed,
        effective_cap=effective_cap,
        rate_pct=rate_pct,
        pitch_hz=pitch_hz,
        sample_rate=sample_rate,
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
        mms_model=mms_model,
        rate_pct=rate_pct,
        pitch_hz=pitch_hz,
        sample_rate=sample_rate,
    )

    with tempfile.TemporaryDirectory(prefix="khmer_seg_") as tmp_dir:
        raw_seg_wav = Path(tmp_dir) / "raw.wav"
        if _is_usable_cached_wav(prefetched_raw_wav, sample_rate):
            shutil.copy2(prefetched_raw_wav, raw_seg_wav)
        elif _is_usable_cached_wav(raw_cache_path, sample_rate):
            assert raw_cache_path is not None
            shutil.copy2(raw_cache_path, raw_seg_wav)
        else:
            synth_voice, synth_pitch, synth_rate = (
                resolve_edge_voice_preset(voice, pitch_hz=pitch_hz, rate_pct=rate_pct)
                if backend == "edge"
                else (voice, pitch_hz, rate_pct)
            )
            synth(
                spoken_text,
                raw_seg_wav,
                sample_rate=sample_rate,
                voice=synth_voice,
                mms_model=mms_model,
                rate_pct=synth_rate,
                pitch_hz=synth_pitch,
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
        # dialogue sounds like a natural Khmer voice actor. Moderate fits (<=1.45x)
        # stay zero-extra-network via formant-preserving rubberband.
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
                        mms_model=mms_model,
                        rate_pct=adaptive_rate,
                        pitch_hz=pitch_hz,
                        sample_rate=sample_rate,
                    )
                    try:
                        if _is_usable_cached_wav(fast_cache_path, sample_rate):
                            assert fast_cache_path is not None
                            shutil.copy2(fast_cache_path, fast_raw_wav)
                        else:
                            fv, fp, fr = resolve_edge_voice_preset(
                                voice, pitch_hz=pitch_hz, rate_pct=adaptive_rate
                            )
                            synth(
                                spoken_text,
                                fast_raw_wav,
                                sample_rate=sample_rate,
                                voice=fv,
                                mms_model=mms_model,
                                rate_pct=fr,
                                pitch_hz=fp,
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

        applied_tempo = base_tempo
        expected_duration = (
            fit_source_duration / base_tempo if base_tempo > 0 else fit_source_duration
        )
        if (
            max_speed > 1.0
            and effective_slot > 0.0
            and expected_duration > effective_slot * 1.03
        ):
            fit_tempo = fit_source_duration / effective_slot
            applied_tempo = min(max(max_speed, base_tempo), max(base_tempo, fit_tempo))

        if (
            prevent_drift
            and hard_slot_limit is not None
            and hard_slot_limit > 0.0
            and (fit_source_duration / max(applied_tempo, 1e-3)) > hard_slot_limit
        ):
            drift_tempo = fit_source_duration / hard_slot_limit
            applied_tempo = min(
                max(effective_cap, applied_tempo),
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
                    nudge = min(post_dur / hard_slot_limit, max(1.0, 2.0 / max(applied_tempo, 1.0)))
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
    final_duration = get_wav_duration(out_wav)
    if cache_file is not None:
        try:
            shutil.copy2(out_wav, cache_file)
            (cache_file.with_suffix(".json")).write_text(
                json.dumps(
                    {
                        "raw_duration": raw_duration,
                        "applied_tempo": applied_tempo,
                        "effective_slot": effective_slot,
                    }
                ),
                encoding="utf-8",
            )
        except Exception:
            pass
    return raw_duration, final_duration, applied_tempo, effective_slot, False


def synthesize_preview(
    text: str,
    output_wav_path: Path,
    slot_duration: float = 0.0,
    backend: str = "edge",
    voice: str = DEFAULT_EDGE_VOICE,
    mms_model: str = DEFAULT_MMS_MODEL,
    max_speed: float = 1.35,
    rate_pct: int = 0,
    pitch_hz: int = 0,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    cache_dir: Path | None = None,
    synthesizer_fn: Callable[..., Path] | None = None,
) -> dict[str, Any]:
    """Synthesize a single Khmer text line to a WAV file for UI/CLI preview."""
    cleaned = text.strip()
    if not cleaned:
        raise ValueError("Preview text cannot be empty.")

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
        mms_model=mms_model,
        max_speed=max_speed,
        sample_rate=sample_rate,
        backend=backend,
        rate_pct=int(round(rate_pct)),
        pitch_hz=int(round(pitch_hz)),
        cache_dir=resolved_cache,
    )
    return {
        "backend": backend,
        "voice": voice,
        "output_wav": str(output_wav_path),
        "raw_tts_duration": round(raw_duration, 3),
        "final_tts_duration": round(final_duration, 3),
        "tempo": round(applied_tempo, 3),
    }


def preview_segments_batch(
    items: list[dict[str, Any]],
    backend: str = "edge",
    default_voice: str = DEFAULT_EDGE_VOICE,
    mms_model: str = DEFAULT_MMS_MODEL,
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
        prefetch_jobs: list[tuple[int, str, str, int, int]] = []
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
            prepared.append((idx, text, slot, voice, rate_pct, pitch_hz))

            spoken = normalize_khmer_tts_text(text) or text
            if backend == "edge" and synth is _synthesize_edge and has_speakable_text(spoken):
                paths = _build_cache_paths(
                    cache_dir=resolved_cache,
                    spoken_text=spoken,
                    backend=backend,
                    voice=voice,
                    mms_model=mms_model,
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
                mms_model=mms_model,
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
    (16, 6),
    (-15, -5),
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
    mms_model: str = DEFAULT_MMS_MODEL,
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
        auto_pitch, auto_rate = shared_voice_offsets.get(speaker, (0, 0))
        line_plan = (delivery_plan or {}).get(idx) or {}
        if line_plan.get("voice") and not seg.get("voice"):
            seg_voice = str(line_plan["voice"])
        seg_rate = int(
            round(float(seg["rate"] if seg.get("rate") is not None else auto_rate))
        )
        seg_pitch = int(
            round(float(seg["pitch"] if seg.get("pitch") is not None else auto_pitch))
        )
        if seg.get("pitch") is None and line_plan.get("pitch_hz"):
            seg_pitch += int(line_plan["pitch_hz"])
        spoken_text = normalize_khmer_tts_text(km_text) or km_text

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
                mms_model=mms_model,
                slot_duration=slot_duration,
                max_slot_duration=max_slot,
                hard_slot_limit=hard_slot_limit,
                max_speed=max_speed,
                effective_cap=effective_cap,
                rate_pct=seg_rate,
                pitch_hz=seg_pitch,
                sample_rate=sample_rate,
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
                mms_model=mms_model,
                rate_pct=seg_rate,
                pitch_hz=seg_pitch,
                sample_rate=sample_rate,
            )
            if _is_usable_cached_wav(raw_cache_path, sample_rate):
                assert raw_cache_path is not None
                pre_raw_cached[idx] = raw_cache_path
                pre_raw_count += 1
            elif backend == "edge" and synth is _synthesize_edge:
                prefetch_jobs.append(
                    (idx, spoken_text, seg_voice, seg_rate, seg_pitch, raw_cache_path)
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
                "gain_db": float(line_plan.get("gain_db") or 0.0),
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
                    mms_model=mms_model,
                    max_speed=max_speed,
                    sample_rate=sample_rate,
                    max_slot_duration=job["max_slot"],
                    backend=backend,
                    rate_pct=job["rate"],
                    pitch_hz=job["pitch"],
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
            and (backend == "edge" or pre_cached_count + pre_raw_count >= total_jobs // 2)
            and synth is _synthesize_edge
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
                    max_extra = max(1.0, 2.0 / max(applied_tempo, 1.0))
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
                    "pitch": job["pitch"],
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
