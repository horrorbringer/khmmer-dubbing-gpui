"""Match the Khmer dub voice to how each original line was actually spoken.

The dubbing pipeline assigns one Khmer voice per speaker label.  That leaves
three audible mismatches against the original actor:

1. **Gender per line** - when speaker detection is off (or clusters two people
   together) a man and a woman can share one label, so half of the lines get
   the wrong-gender voice.
2. **Intonation** - a shouted, excited line and a calm aside are synthesized
   at the exact same pitch.
3. **Energy** - whispers and shouts come out at the same loudness.

This module measures each source line (median F0 and vocal-band loudness) and
builds a conservative per-line *delivery plan* for the TTS stage: a gender
swap to the matching Khmer voice when the evidence is strong, a mild pitch
offset that follows the actor's intonation relative to their own baseline,
and a mild loudness gain that follows the actor's energy.
"""

from __future__ import annotations

import hashlib
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

SAMPLE_RATE = 16000

# Pitch evidence --------------------------------------------------------------
MIN_VOICED_FRAMES = 12          # YIN frames needed before a line's F0 is trusted
CONFIDENT_MALE_MAX_HZ = 145.0   # median F0 below this -> confidently male
CONFIDENT_FEMALE_MIN_HZ = 195.0 # median F0 above this -> confidently female

# Per-line gender swap guard rails -------------------------------------------
SWAP_MIN_LINES = 2              # need at least this many mismatching lines
SWAP_MIN_RATIO = 0.10           # ...and this share of the speaker's confident lines
SWAP_MAX_RATIO = 0.50           # above this the voice was chosen deliberately

# Expressive pitch following --------------------------------------------------
PITCH_DEADBAND_ST = 1.0         # ignore natural jitter under 1 semitone
PITCH_CLAMP_ST = 6.0
PITCH_FOLLOW = 0.5              # follow half of the actor's semitone movement
PITCH_LIMIT_HZ = {"male": 8, "female": 12, None: 8}
VOICE_CENTER_HZ = {"male": 120.0, "female": 210.0, None: 165.0}

# Energy following -----------------------------------------------------------
GAIN_FOLLOW = 0.4
GAIN_MAX_DB = 3.0
GAIN_MIN_DB = -4.0
GAIN_DEADBAND_DB = 0.75

_EDGE_VOICE_GENDER = {
    "km-KH-PisethNeural": "male",
    "km-KH-SreymomNeural": "female",
}
_OPPOSITE_GENDER_VOICE = {
    "km-KH-SreymomNeural": "km-KH-PisethNeural",
    "km-KH-PisethNeural": "km-KH-SreymomNeural",
    "km-KH-SreymomNeural:soft": "km-KH-PisethNeural:narrator",
    "km-KH-PisethNeural:narrator": "km-KH-SreymomNeural:soft",
    "km-KH-SreymomNeural:bright": "km-KH-PisethNeural:energetic",
    "km-KH-PisethNeural:energetic": "km-KH-SreymomNeural:bright",
}


# --------------------------------------------------------------------------- #
# Voice helpers
# --------------------------------------------------------------------------- #


def _canonical_voice(voice: str) -> str:
    from pipeline.tts import _LEGACY_EDGE_VOICE_ALIASES

    cleaned = str(voice or "").strip()
    return _LEGACY_EDGE_VOICE_ALIASES.get(cleaned, cleaned)


def edge_voice_gender(voice: str) -> str | None:
    """Return 'male'/'female' for a Khmer Edge voice or preset id, else None."""
    from pipeline.tts import resolve_edge_voice_preset

    base, _pitch, _rate = resolve_edge_voice_preset(_canonical_voice(voice))
    return _EDGE_VOICE_GENDER.get(base)


def opposite_gender_voice(voice: str) -> str | None:
    """Return the matching opposite-gender Khmer voice, keeping the preset style."""
    canonical = _canonical_voice(voice)
    if canonical in _OPPOSITE_GENDER_VOICE:
        return _OPPOSITE_GENDER_VOICE[canonical]
    from pipeline.tts import resolve_edge_voice_preset

    base, _pitch, _rate = resolve_edge_voice_preset(canonical)
    return _OPPOSITE_GENDER_VOICE.get(base)


def confident_gender(features: dict[str, Any] | None) -> str | None:
    """Classify a line as 'male'/'female' only when its pitch evidence is strong."""
    if not features:
        return None
    pitch = features.get("pitch_hz")
    if pitch is None or int(features.get("voiced_frames", 0)) < MIN_VOICED_FRAMES:
        return None
    if pitch <= CONFIDENT_MALE_MAX_HZ:
        return "male"
    if pitch >= CONFIDENT_FEMALE_MIN_HZ:
        return "female"
    return None


# --------------------------------------------------------------------------- #
# Source analysis
# --------------------------------------------------------------------------- #


def _vocal_band(x: np.ndarray, sample_rate: int) -> np.ndarray:
    """Zero-phase 200-3800 Hz band-pass so BGM rumble/hiss doesn't skew loudness."""
    if x.size < 64:
        return x
    spec = np.fft.rfft(x)
    freqs = np.fft.rfftfreq(x.size, d=1.0 / sample_rate)
    spec[(freqs < 200.0) | (freqs > 3800.0)] = 0.0
    return np.fft.irfft(spec, n=x.size).astype(np.float32, copy=False)


def _active_loudness_db(x: np.ndarray, sample_rate: int) -> float | None:
    """Loudness (dBFS) of the speech-active part of a line, robust to pauses."""
    window = int(0.03 * sample_rate)
    hop = window // 2
    if x.size < window * 3:
        return None
    frames = np.lib.stride_tricks.sliding_window_view(x, window)[::hop]
    rms = np.sqrt(np.mean(np.square(frames, dtype=np.float64), axis=1))
    peak = float(np.percentile(rms, 95))
    if peak < 1e-4:
        return None
    active = rms[rms >= max(1e-4, 0.25 * peak)]
    if active.size < 3:
        return None
    return float(20.0 * np.log10(float(np.percentile(active, 75)) + 1e-9))


def analyze_line_delivery(
    samples: np.ndarray,
    segments: list[dict[str, Any]],
    sample_rate: int = SAMPLE_RATE,
) -> dict[int, dict[str, Any]]:
    """Measure median F0 and vocal-band loudness of every spoken source line."""
    from pipeline.diarize import _robust_pitch_from_track, _yin_f0_track

    x_all = np.asarray(samples, dtype=np.float32)
    features: dict[int, dict[str, Any]] = {}
    for idx, seg in enumerate(segments):
        if not str(seg.get("km_text", "")).strip():
            continue
        try:
            start = float(seg.get("start", 0.0))
            end = float(seg.get("end", start))
        except (TypeError, ValueError):
            continue
        s_idx = max(0, int(round(start * sample_rate)))
        e_idx = min(x_all.size, int(round(end * sample_rate)))
        if e_idx - s_idx < int(0.25 * sample_rate):
            continue
        x = x_all[s_idx:e_idx]
        seconds = x.size / sample_rate
        track = _yin_f0_track(
            x,
            sample_rate=sample_rate,
            max_frames=max(40, int(seconds * 50)),
        )
        pitch = _robust_pitch_from_track(track) if track.size else None
        features[idx] = {
            "pitch_hz": round(pitch, 1) if pitch is not None else None,
            "voiced_frames": int(track.size),
            "loudness_db": _active_loudness_db(_vocal_band(x, sample_rate), sample_rate),
        }
    return features


def prepare_delivery_source(
    video_path: Path,
    cache_dir: Path | None = None,
) -> tuple[Path, bool] | None:
    """Return a cached 16 kHz mono WAV for delivery analysis and whether it is a clean vocal stem.

    Prefers the isolated vocal stem (already produced when Mute Source Vocals /
    vocal-isolated diarization ran) and falls back to the original mix.
    """
    from pipeline.audio import extract_audio
    from pipeline.vocals import get_cached_vocals_path

    resolved = video_path.resolve()
    if not resolved.is_file():
        return None
    stat = resolved.stat()
    key = hashlib.sha256(
        f"{resolved}|{stat.st_size}|{stat.st_mtime_ns}".encode("utf-8")
    ).hexdigest()[:16]
    base = cache_dir or (Path(tempfile.gettempdir()) / "khmer_dub_mix_cache" / "delivery")
    base.mkdir(parents=True, exist_ok=True)

    candidates: list[tuple[Path, Path, bool]] = []
    try:
        vocals = get_cached_vocals_path(resolved)
        if vocals.is_file() and vocals.stat().st_size > 44:
            candidates.append((vocals, base / f"{key}_vocals16k.wav", True))
    except Exception:
        pass
    candidates.append((resolved, base / f"{key}_mix16k.wav", False))

    for src, out, is_vocals in candidates:
        if out.is_file() and out.stat().st_size > 44:
            return out, is_vocals
        try:
            extract_audio(src, out, sample_rate=SAMPLE_RATE)
            return out, is_vocals
        except Exception:
            out.unlink(missing_ok=True)
    return None


def delivery_source_kwargs(video_path: Path, match_delivery: bool = True) -> dict[str, Any]:
    """Build ``run_m3`` keyword arguments for actor-delivery matching (never raises)."""
    kwargs: dict[str, Any] = {"match_delivery": bool(match_delivery)}
    if not match_delivery:
        return kwargs
    try:
        prepared = prepare_delivery_source(video_path)
    except Exception as exc:
        print(f"[tts] Voice match source unavailable ({exc}).", file=sys.stderr, flush=True)
        prepared = None
    if prepared is not None:
        kwargs["source_audio"], kwargs["source_is_vocals"] = prepared
    return kwargs


# --------------------------------------------------------------------------- #
# Planning
# --------------------------------------------------------------------------- #


def build_delivery_plan(
    segments: list[dict[str, Any]],
    features: dict[int, dict[str, Any]],
    speaker_voices: dict[str, str] | None,
    default_voice: str,
    backend: str = "edge",
    clean_vocals: bool = True,
) -> dict[int, dict[str, Any]]:
    """Build per-line voice/pitch/gain adjustments that follow the original actor.

    Returns ``{segment_index: {"voice"?: str, "pitch_hz": int, "gain_db": float,
    "source_pitch_hz": float | None, "swapped": bool}}`` for lines that need
    any adjustment.  User choices always win: lines with an explicit ``voice``
    are never swapped and lines with an explicit ``pitch`` keep their pitch.
    """
    is_edge = backend == "edge"
    lines: dict[int, dict[str, Any]] = {}
    for idx, feat in features.items():
        if idx < 0 or idx >= len(segments):
            continue
        seg = segments[idx]
        spk = str(seg.get("speaker", "SPEAKER_00"))
        explicit_voice = str(seg.get("voice") or "").strip()
        voice = explicit_voice or str((speaker_voices or {}).get(spk) or default_voice)
        lines[idx] = {
            "speaker": spk,
            "voice": voice,
            "explicit_voice": bool(explicit_voice),
            "voice_gender": edge_voice_gender(voice) if is_edge else None,
            "line_gender": confident_gender(feat),
            "feat": feat,
        }

    # 1. Per-line gender swap where a speaker label clearly holds two genders.
    swapped: set[int] = set()
    if is_edge:
        by_speaker: dict[str, list[int]] = {}
        for idx, info in lines.items():
            by_speaker.setdefault(info["speaker"], []).append(idx)
        for spk_lines in by_speaker.values():
            confident = [i for i in spk_lines if lines[i]["line_gender"] is not None]
            mismatched = [
                i
                for i in confident
                if lines[i]["voice_gender"] is not None
                and not lines[i]["explicit_voice"]
                and lines[i]["line_gender"] != lines[i]["voice_gender"]
            ]
            if not confident or len(mismatched) < SWAP_MIN_LINES:
                continue
            ratio = len(mismatched) / len(confident)
            if not (SWAP_MIN_RATIO <= ratio <= SWAP_MAX_RATIO):
                continue
            for i in mismatched:
                alt = opposite_gender_voice(lines[i]["voice"])
                if alt:
                    lines[i]["voice"] = alt
                    lines[i]["voice_gender"] = lines[i]["line_gender"]
                    swapped.add(i)

    # 2. Baselines per (speaker, effective voice gender) and per speaker loudness.
    pitch_pool: dict[tuple[str, str | None], list[float]] = {}
    loud_pool: dict[str, list[float]] = {}
    for info in lines.values():
        feat = info["feat"]
        pitch = feat.get("pitch_hz")
        if (
            pitch is not None
            and int(feat.get("voiced_frames", 0)) >= MIN_VOICED_FRAMES
            and not (
                info["line_gender"] is not None
                and info["voice_gender"] is not None
                and info["line_gender"] != info["voice_gender"]
            )
        ):
            pitch_pool.setdefault((info["speaker"], info["voice_gender"]), []).append(
                float(pitch)
            )
        if feat.get("loudness_db") is not None:
            loud_pool.setdefault(info["speaker"], []).append(float(feat["loudness_db"]))
    pitch_base = {k: float(np.median(v)) for k, v in pitch_pool.items() if len(v) >= 3}
    loud_base = {k: float(np.median(v)) for k, v in loud_pool.items() if len(v) >= 3}

    gain_scale = 1.0 if clean_vocals else 0.5
    plan: dict[int, dict[str, Any]] = {}
    for idx, info in lines.items():
        seg = segments[idx]
        feat = info["feat"]
        gender = info["voice_gender"]

        # 3. Intonation: follow the actor's pitch relative to their own baseline.
        pitch_delta = 0
        base = pitch_base.get((info["speaker"], gender))
        pitch = feat.get("pitch_hz")
        if (
            is_edge
            and seg.get("pitch") is None
            and base
            and pitch is not None
            and int(feat.get("voiced_frames", 0)) >= MIN_VOICED_FRAMES
            and (idx in swapped or info["line_gender"] in (None, gender))
        ):
            semitones = 12.0 * float(np.log2(float(pitch) / base))
            if abs(semitones) >= PITCH_DEADBAND_ST:
                semitones = float(np.clip(semitones, -PITCH_CLAMP_ST, PITCH_CLAMP_ST))
                follow = semitones * PITCH_FOLLOW
                hz = VOICE_CENTER_HZ[gender] * (2.0 ** (follow / 12.0) - 1.0)
                limit = PITCH_LIMIT_HZ[gender]
                pitch_delta = int(round(float(np.clip(hz, -limit, limit))))
                if abs(pitch_delta) < 2:
                    pitch_delta = 0

        # 4. Energy: follow shouts/whispers relative to the speaker's median.
        gain_db = 0.0
        loud = feat.get("loudness_db")
        spk_loud = loud_base.get(info["speaker"])
        if loud is not None and spk_loud is not None:
            raw = (float(loud) - spk_loud) * GAIN_FOLLOW * gain_scale
            gain_db = float(np.clip(raw, GAIN_MIN_DB, GAIN_MAX_DB))
            if abs(gain_db) < GAIN_DEADBAND_DB:
                gain_db = 0.0

        if idx in swapped or pitch_delta or gain_db:
            entry: dict[str, Any] = {
                "pitch_hz": pitch_delta,
                "gain_db": round(gain_db, 2),
                "source_pitch_hz": pitch,
                "swapped": idx in swapped,
            }
            if idx in swapped:
                entry["voice"] = info["voice"]
            plan[idx] = entry
    return plan


def summarize_delivery_plan(plan: dict[int, dict[str, Any]], total_lines: int) -> str:
    """Human readable one-line summary for pipeline logs."""
    swaps = sum(1 for p in plan.values() if p.get("swapped"))
    pitched = sum(1 for p in plan.values() if p.get("pitch_hz"))
    gained = sum(1 for p in plan.values() if p.get("gain_db"))
    return (
        f"[tts] Voice match: analysed {total_lines} line(s) - "
        f"{swaps} gender-matched voice swap(s), {pitched} intonation tweak(s), "
        f"{gained} energy tweak(s)."
    )


def compute_delivery_plan_for_source(
    segments: list[dict[str, Any]],
    source_audio: Path,
    speaker_voices: dict[str, str] | None,
    default_voice: str,
    backend: str = "edge",
    clean_vocals: bool = True,
) -> dict[int, dict[str, Any]]:
    """Load a 16 kHz mono source WAV, analyse it and return the delivery plan."""
    from pipeline.audio import load_pcm16_mono_wav

    samples = load_pcm16_mono_wav(source_audio, expected_rate=SAMPLE_RATE)
    features = analyze_line_delivery(samples, segments)
    plan = build_delivery_plan(
        segments,
        features,
        speaker_voices,
        default_voice,
        backend=backend,
        clean_vocals=clean_vocals,
    )
    print(summarize_delivery_plan(plan, len(features)), file=sys.stderr, flush=True)
    return plan


def apply_gain_db(wav_path: Path, gain_db: float, sample_rate: int) -> float:
    """Apply a peak-safe gain to a mono PCM16 WAV in place; return the gain actually applied."""
    from pipeline.audio import write_pcm16_mono_wav

    if abs(gain_db) < 0.05 or not wav_path.is_file():
        return 0.0
    import wave

    with wave.open(str(wav_path), "rb") as wf:
        if wf.getnchannels() != 1 or wf.getsampwidth() != 2:
            return 0.0
        rate = wf.getframerate()
        pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)
    if pcm.size == 0:
        return 0.0
    x = pcm.astype(np.float32) / 32768.0
    peak = float(np.max(np.abs(x)))
    factor = float(10.0 ** (gain_db / 20.0))
    if gain_db > 0 and peak > 0.0 and peak * factor > 0.97:
        # Never boost into clipping; a boost limited to 0 dB is simply skipped.
        factor = max(1.0, 0.97 / peak)
    applied = float(20.0 * np.log10(max(factor, 1e-6)))
    if abs(applied) < 0.05:
        return 0.0
    write_pcm16_mono_wav(np.clip(x * factor, -1.0, 1.0), wav_path, sample_rate=rate or sample_rate)
    return round(applied, 2)
