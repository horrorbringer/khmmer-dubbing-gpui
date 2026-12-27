"""Match the Khmer dub voice to how each original line was actually spoken.

This module analyses each source dialogue line (median F0, vocal-band SNR,
active speech density, and vocal-band loudness) and builds a per-line
*delivery plan* tailored to the active TTS backend:

1. **Gender per line** - when speaker detection is off (or clusters two people
   together), minority opposite-gender lines swap cleanly to the matching
   Khmer voice (Edge or Gemini) while respecting explicit user choices and
   requiring clean vocal evidence so BGM never triggers false voice flips.
2. **Acting delivery (Gemini TTS)** - derives concise emotional/acting style
   cues (e.g. hushed whisper, raised intense shout, excited, serious, brisk)
   passed via Gemini's structured ``speechMetadata.style``.
3. **Natural pacing (Edge TTS)** - avoids robotic per-line flat Hz pitch
   wobbling (keeping each character's timbre steady) and instead follows
   speaking pace gently via native Edge neural ``rate_pct`` deltas.
4. **Energy** - follows whispers and shouts with peak-safe loudness gain.
"""

from __future__ import annotations

import hashlib
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

SAMPLE_RATE = 16000

# Pitch & vocal purity evidence -----------------------------------------------
MIN_VOICED_FRAMES = 12          # YIN frames needed on clean vocals
MIN_VOICED_FRAMES_MIX = 16      # stricter frame floor on raw BGM mix
MIN_VOCAL_RATIO_MIX = 0.42      # vocal-band energy share required on raw mix
CONFIDENT_MALE_MAX_HZ = 148.0   # median F0 below this -> confidently male
CONFIDENT_FEMALE_MIN_HZ = 192.0 # median F0 above this -> confidently female
BORDERLINE_MALE_MAX_HZ = 162.0  # male when corroborated by spectral/embedding timbre
BORDERLINE_FEMALE_MIN_HZ = 176.0 # female when corroborated by spectral/embedding timbre

# Per-line gender swap guard rails -------------------------------------------
SWAP_MIN_LINES = 2              # >=2 mismatching lines always swap (even on 200-line episodes)
SWAP_MAX_RATIO = 0.50           # above this an explicit user voice choice is respected
CAMEO_MIN_VOICED_FRAMES = 22    # single-line cameo swap requires strong voiced speech
CAMEO_MALE_MAX_HZ = 135.0
CAMEO_FEMALE_MIN_HZ = 205.0
CAMEO_MIN_VOCAL_RATIO = 0.58

# Native speaking-pace following (Edge TTS) -----------------------------------
RATE_MIN_PCT = -10
RATE_MAX_PCT = 12
RATE_DEADBAND_PCT = 3

# Energy following ------------------------------------------------------------
GAIN_FOLLOW = 0.45
GAIN_MAX_DB = 3.5
GAIN_MIN_DB = -5.0
GAIN_DEADBAND_DB = 0.75

# Edge TTS per-line emotion presets:
# (pitch_hz_delta, rate_pct_delta, gain_db, optional FFmpeg tone-shaping filter).
# Pitch deltas stay tightly bounded ([-4, +3] Hz) so character voice identity
# remains steady while pace, loudness, and spectral character convey real mood.
EDGE_EMOTION_PRESETS: dict[str, dict[str, Any]] = {
    "excited": {
        "pitch_hz": 3,
        "rate_pct": 8,
        "gain_db": 1.5,
        "filter": "equalizer=f=2800:t=q:w=1.4:g=1.4,treble=g=1.2:f=5800:t=s:w=0.7",
    },
    "angry": {
        "pitch_hz": 3,
        "rate_pct": 10,
        "gain_db": 2.8,
        "filter": (
            "equalizer=f=2400:t=q:w=1.3:g=2.2,"
            "acompressor=threshold=-18dB:ratio=2.4:attack=8:release=120:makeup=1.5dB,"
            "alimiter=limit=0.95:attack=5:release=50"
        ),
    },
    "sad": {
        "pitch_hz": -3,
        "rate_pct": -8,
        "gain_db": -2.2,
        "filter": "equalizer=f=200:t=q:w=1.1:g=1.4,highshelf=g=-2.5:f=3600:t=s:w=0.7",
    },
    "whisper": {
        "pitch_hz": -2,
        "rate_pct": -8,
        "gain_db": -4.5,
        "filter": (
            "highpass=f=130,"
            "equalizer=f=220:t=q:w=1.2:g=1.8,"
            "highshelf=g=-4.5:f=3000:t=s:w=0.7"
        ),
    },
    "serious": {
        "pitch_hz": -4,
        "rate_pct": -5,
        "gain_db": -0.5,
        "filter": "equalizer=f=170:t=q:w=1.1:g=1.8,highshelf=g=-1.2:f=4200:t=s:w=0.7",
    },
}


def resolve_edge_emotion_preset(emotion: str | None) -> dict[str, Any] | None:
    """Return normalized Edge emotion preset dict for a known emotion ID, else None."""
    key = str(emotion or "").strip().lower()
    if not key or key == "auto":
        return None
    return EDGE_EMOTION_PRESETS.get(key)

_EDGE_VOICE_GENDER = {
    "km-KH-PisethNeural": "male",
    "km-KH-SreymomNeural": "female",
}
_EDGE_OPPOSITE_GENDER_VOICE = {
    "km-KH-SreymomNeural": "km-KH-PisethNeural",
    "km-KH-PisethNeural": "km-KH-SreymomNeural",
    "km-KH-SreymomNeural:bright": "km-KH-PisethNeural:energetic",
    "km-KH-PisethNeural:energetic": "km-KH-SreymomNeural:bright",
}

GEMINI_VOICE_GENDER: dict[str, str] = {
    # Curated primary cast (6 female, 6 male)
    "Kore": "female",
    "Zephyr": "female",
    "Sulafat": "female",
    "Leda": "female",
    "Aoede": "female",
    "Achernar": "female",
    "Puck": "male",
    "Charon": "male",
    "Orus": "male",
    "Fenrir": "male",
    "Algenib": "male",
    "Enceladus": "male",
    # Extended prebuilt Gemini voices
    "Autonoe": "female",
    "Callirrhoe": "female",
    "Despina": "female",
    "Erinome": "female",
    "Gacrux": "female",
    "Laomedeia": "female",
    "Pulcherrima": "female",
    "Vindemiatrix": "female",
    "Achird": "male",
    "Algieba": "male",
    "Alnilam": "male",
    "Iapetus": "male",
    "Rasalgethi": "male",
    "Sadachbia": "male",
    "Sadaltager": "male",
    "Schedar": "male",
    "Umbriel": "male",
    "Zubenelgenubi": "male",
}
_GEMINI_OPPOSITE_GENDER_VOICE: dict[str, str] = {
    "Kore": "Orus",
    "Orus": "Kore",
    "Zephyr": "Puck",
    "Puck": "Zephyr",
    "Sulafat": "Charon",
    "Charon": "Sulafat",
    "Leda": "Fenrir",
    "Fenrir": "Leda",
    "Aoede": "Enceladus",
    "Enceladus": "Aoede",
    "Achernar": "Algenib",
    "Algenib": "Achernar",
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


def gemini_voice_gender(voice: str) -> str | None:
    """Return 'male'/'female' for a Gemini prebuilt voice name, else None."""
    cleaned = str(voice or "").strip()
    if not cleaned:
        return None
    if cleaned in GEMINI_VOICE_GENDER:
        return GEMINI_VOICE_GENDER[cleaned]
    lower = cleaned.lower()
    for name, gender in GEMINI_VOICE_GENDER.items():
        if name.lower() == lower:
            return gender
    return None


def voice_gender(voice: str, backend: str = "edge") -> str | None:
    """Return 'male'/'female' for a voice ID under the given TTS backend."""
    if backend == "gemini":
        from pipeline.tts import resolve_gemini_voice

        return gemini_voice_gender(resolve_gemini_voice(voice))
    if backend == "edge":
        return edge_voice_gender(voice)
    return None


def opposite_gender_voice(voice: str, backend: str | None = None) -> str | None:
    """Return the matching opposite-gender voice, preserving persona style."""
    cleaned = str(voice or "").strip()
    if not cleaned:
        return None

    if backend == "gemini" or (backend is None and gemini_voice_gender(cleaned) is not None):
        if backend == "gemini":
            from pipeline.tts import resolve_gemini_voice

            cleaned = resolve_gemini_voice(cleaned)
        if cleaned in _GEMINI_OPPOSITE_GENDER_VOICE:
            return _GEMINI_OPPOSITE_GENDER_VOICE[cleaned]
        lower = cleaned.lower()
        for name, alt in _GEMINI_OPPOSITE_GENDER_VOICE.items():
            if name.lower() == lower:
                return alt
        g = gemini_voice_gender(cleaned)
        if g == "female":
            return "Orus"
        if g == "male":
            return "Kore"
        return None

    canonical = _canonical_voice(cleaned)
    if canonical in _EDGE_OPPOSITE_GENDER_VOICE:
        return _EDGE_OPPOSITE_GENDER_VOICE[canonical]
    from pipeline.tts import resolve_edge_voice_preset

    base, _pitch, _rate = resolve_edge_voice_preset(canonical)
    return _EDGE_OPPOSITE_GENDER_VOICE.get(base)


def confident_gender(
    features: dict[str, Any] | None,
    *,
    clean_vocals: bool = True,
) -> str | None:
    """Classify a line as 'male'/'female' when vocal pitch (+ optional timbre) is strong."""
    if not features:
        return None
    pitch = features.get("pitch_hz")
    voiced = int(features.get("voiced_frames", 0))
    min_frames = MIN_VOICED_FRAMES if clean_vocals else MIN_VOICED_FRAMES_MIX
    if pitch is None or voiced < min_frames:
        return None
    ratio = features.get("vocal_energy_ratio")
    if not clean_vocals and ratio is not None and float(ratio) < MIN_VOCAL_RATIO_MIX:
        return None

    emb_logit = features.get("emb_gender_logit")
    if pitch <= CONFIDENT_MALE_MAX_HZ:
        # Guard against bass-contaminated female lines when ERes2Net timbre says female.
        if emb_logit is not None and float(emb_logit) >= 0.45:
            return None
        return "male"
    if pitch >= CONFIDENT_FEMALE_MIN_HZ:
        # Guard against shouting/excited male lines (high F0, male timbre).
        if emb_logit is not None and float(emb_logit) <= -0.35:
            return None
        return "female"

    # Borderline pitch zone (148-192 Hz): resolve only when a self-trained
    # speaker embedding gender direction or clean spectral formant timbre agrees.
    if emb_logit is not None:
        el = float(emb_logit)
        if el <= -1.1 and pitch <= 182.0:
            return "male"
        if el >= 1.1 and pitch >= 156.0:
            return "female"

    timbre = features.get("timbre_gender_score")
    if timbre is not None:
        ts = float(timbre)
        purity_ok = clean_vocals or (ratio is not None and float(ratio) >= 0.55)
        if purity_ok:
            if pitch <= BORDERLINE_MALE_MAX_HZ and ts <= -0.55:
                return "male"
            if pitch >= BORDERLINE_FEMALE_MIN_HZ and ts >= 0.55:
                return "female"
    return None


def _is_strong_single_cameo(
    features: dict[str, Any] | None,
    gender: str | None,
    *,
    clean_vocals: bool = True,
) -> bool:
    """Return True when a single line has unmistakable opposite-gender vocal evidence."""
    if not features or gender not in ("male", "female"):
        return False
    pitch = features.get("pitch_hz")
    voiced = int(features.get("voiced_frames", 0))
    if pitch is None or voiced < CAMEO_MIN_VOICED_FRAMES:
        return False
    if not clean_vocals:
        ratio = features.get("vocal_energy_ratio")
        if ratio is not None and float(ratio) < CAMEO_MIN_VOCAL_RATIO:
            return False
    if gender == "male":
        return float(pitch) <= CAMEO_MALE_MAX_HZ
    return float(pitch) >= CAMEO_FEMALE_MIN_HZ


# --------------------------------------------------------------------------- #
# Source analysis
# --------------------------------------------------------------------------- #


def _vocal_band(
    x: np.ndarray,
    sample_rate: int,
    *,
    low_hz: float = 180.0,
    high_hz: float = 3800.0,
) -> np.ndarray:
    """Zero-phase vocal-band filter so BGM rumble/hiss doesn't skew loudness or purity."""
    if x.size < 64:
        return x
    spec = np.fft.rfft(x)
    freqs = np.fft.rfftfreq(x.size, d=1.0 / sample_rate)
    spec[(freqs < low_hz) | (freqs > high_hz)] = 0.0
    return np.fft.irfft(spec, n=x.size).astype(np.float32, copy=False)


def _vocal_band_energy_ratio(
    full_signal: np.ndarray,
    vocal_signal: np.ndarray,
) -> float | None:
    """Fraction of signal energy falling in the 100-3800 Hz speech band."""
    total_e = float(np.mean(np.square(full_signal, dtype=np.float64)))
    if total_e < 1e-8:
        return None
    vocal_e = float(np.mean(np.square(vocal_signal, dtype=np.float64)))
    return float(np.clip(vocal_e / total_e, 0.0, 1.0))


def _active_loudness_and_duty(
    x: np.ndarray,
    sample_rate: int,
) -> tuple[float | None, float | None]:
    """Return (active_loudness_dbfs, speech_duty_fraction) robust to pauses."""
    window = int(0.03 * sample_rate)
    hop = window // 2
    if x.size < window * 3:
        return None, None
    frames = np.lib.stride_tricks.sliding_window_view(x, window)[::hop]
    rms = np.sqrt(np.mean(np.square(frames, dtype=np.float64), axis=1))
    peak = float(np.percentile(rms, 95))
    if peak < 1e-4:
        return None, None
    active_mask = rms >= max(1e-4, 0.25 * peak)
    active = rms[active_mask]
    if active.size < 3:
        return None, None
    loud_db = float(20.0 * np.log10(float(np.percentile(active, 75)) + 1e-9))
    duty = float(np.mean(active_mask))
    return loud_db, round(duty, 3)


def _active_loudness_db(x: np.ndarray, sample_rate: int) -> float | None:
    """Loudness (dBFS) of the speech-active part of a line, robust to pauses."""
    loud_db, _duty = _active_loudness_and_duty(x, sample_rate)
    return loud_db


def analyze_line_delivery(
    samples: np.ndarray,
    segments: list[dict[str, Any]],
    sample_rate: int = SAMPLE_RATE,
    *,
    clean_vocals: bool = True,
    embed_fn: Any = None,
) -> dict[int, dict[str, Any]]:
    """Measure pitch, vocal purity, timbre, loudness, and speech density per spoken line."""
    from pipeline.diarize import (
        _normalize,
        _robust_pitch_from_track,
        _yin_f0_track,
        estimate_spectral_gender_score,
    )

    x_all = np.asarray(samples, dtype=np.float32)
    features: dict[int, dict[str, Any]] = {}
    embeddings: dict[int, np.ndarray] = {}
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
        pitch_range_st = 0.0
        if track.size >= 8:
            log_f0 = np.log2(track)
            pitch_range_st = round(
                float(12.0 * (np.percentile(log_f0, 90) - np.percentile(log_f0, 10))),
                2,
            )
        # Use 180-3800 Hz for pause-robust loudness and 100-3800 Hz for vocal
        # purity so deep male fundamentals (100-180 Hz) are counted as vocals.
        vocal_loud_x = _vocal_band(x, sample_rate, low_hz=180.0, high_hz=3800.0)
        vocal_purity_x = _vocal_band(x, sample_rate, low_hz=100.0, high_hz=3800.0)
        loud_db, duty = _active_loudness_and_duty(vocal_loud_x, sample_rate)
        vocal_ratio = _vocal_band_energy_ratio(x, vocal_purity_x)
        timbre_score = estimate_spectral_gender_score(
            x, sample_rate=sample_rate, clean_vocals=clean_vocals
        )
        features[idx] = {
            "pitch_hz": round(pitch, 1) if pitch is not None else None,
            "voiced_frames": int(track.size),
            "pitch_range_st": pitch_range_st,
            "loudness_db": loud_db,
            "speech_duty": duty,
            "vocal_energy_ratio": round(vocal_ratio, 3) if vocal_ratio is not None else None,
            "timbre_gender_score": timbre_score,
        }
        if embed_fn is not None and x.size >= int(0.35 * sample_rate):
            try:
                raw_emb = embed_fn(x)
                if raw_emb is not None:
                    normed = _normalize(np.asarray(raw_emb, dtype=np.float32))
                    if normed is not None:
                        embeddings[idx] = normed
            except Exception:
                pass

    # Self-calibrate a video-level embedding gender axis when both genders have
    # unambiguous pitch anchors (resolves borderline 148-192 Hz lines accurately).
    if len(embeddings) >= 4:
        min_frames = MIN_VOICED_FRAMES if clean_vocals else MIN_VOICED_FRAMES_MIX
        mal_embs: list[np.ndarray] = []
        fem_embs: list[np.ndarray] = []
        for idx, emb in embeddings.items():
            feat = features[idx]
            p = feat.get("pitch_hz")
            v = int(feat.get("voiced_frames", 0))
            vr = feat.get("vocal_energy_ratio")
            if p is None or v < min_frames:
                continue
            if not clean_vocals and vr is not None and float(vr) < MIN_VOCAL_RATIO_MIX:
                continue
            if p <= 142.0:
                mal_embs.append(emb)
            elif 196.0 <= p < 420.0:
                fem_embs.append(emb)
        if len(mal_embs) >= 2 and len(fem_embs) >= 2:
            mu_m = _normalize(np.mean(mal_embs, axis=0))
            mu_f = _normalize(np.mean(fem_embs, axis=0))
            if mu_m is not None and mu_f is not None and float(np.dot(mu_m, mu_f)) <= 0.85:
                for idx, emb in embeddings.items():
                    diff = float(np.dot(emb, mu_f) - np.dot(emb, mu_m))
                    features[idx]["emb_gender_logit"] = round(
                        float(np.clip(6.0 * diff, -3.5, 3.5)), 3
                    )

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
# Acting style & pacing inference
# --------------------------------------------------------------------------- #


def infer_acting_style(
    *,
    loud_delta_db: float | None,
    pitch_delta_st: float | None,
    pitch_range_st: float = 0.0,
    duty_delta: float | None = None,
    text: str = "",
) -> str | None:
    """Derive a concise Gemini TTS ``speechMetadata.style`` from acoustic + text cues."""
    ld = loud_delta_db if loud_delta_db is not None else 0.0
    ps = pitch_delta_st if pitch_delta_st is not None else 0.0
    dd = duty_delta if duty_delta is not None else 0.0
    has_exclaim = "!" in text or "！" in text
    has_question = "?" in text or "？" in text

    if ld <= -5.0:
        return "soft, hushed whisper"
    if ld >= 4.5 and (ps >= 1.5 or has_exclaim):
        return "intense, loud, shouting with urgency"
    if ld >= 3.2:
        return "emphatic, raised voice, passionate"
    if ld <= -3.0:
        if ps <= -1.2:
            return "quiet, gentle, somber tone"
        return "soft, gentle, intimate voice"
    if ps >= 2.0 and (has_exclaim or pitch_range_st >= 3.5 or ld >= 1.5):
        return "excited, energetic and expressive"
    if has_question and ps >= 1.5:
        return "curious, surprised questioning tone"
    if ps <= -2.0 and ld <= -0.8:
        return "low, calm, serious tone"
    if dd >= 0.14 or (has_exclaim and dd >= 0.08):
        return "brisk, urgent spoken pace"
    if has_exclaim and ld >= 1.5:
        return "firm, lively emphasis"
    return None


def _infer_edge_emotion(
    *,
    loud_delta_db: float | None,
    pitch_delta_st: float | None,
    pitch_range_st: float = 0.0,
    text: str = "",
    clean_vocals: bool = True,
    vocal_energy_ratio: float | None = None,
) -> str | None:
    """Detect clear dramatic moments for subtle Edge TTS tone + micro-pitch shaping.

    Returns None for normal conversational lines so everyday dialogue stays 100%
    steady with zero pitch wobble. On raw BGM mixes, requires high vocal purity
    and wider loudness margins so BGM swells never trigger erratic EQ/pitch shifts.
    """
    ld = loud_delta_db if loud_delta_db is not None else 0.0
    ps = pitch_delta_st if pitch_delta_st is not None else 0.0
    has_exclaim = "!" in text or "！" in text
    has_question = "?" in text or "？" in text

    if not clean_vocals and vocal_energy_ratio is not None and vocal_energy_ratio < 0.72:
        return None

    # Require stronger acoustic evidence when analysing an unseparated BGM mix.
    # Avoid firing 'excited'/'serious' from normal tonal-language pitch swings
    # (e.g. Mandarin tones) so character voice timbre stays steady across lines.
    loud_margin = 0.0 if clean_vocals else 2.5
    if ld <= -(4.5 + loud_margin):
        return "whisper"
    if ld >= (4.0 + loud_margin) and (ps >= 1.5 or has_exclaim):
        return "angry"
    if ld <= -(2.8 + loud_margin) and ps <= -1.2:
        return "sad"
    if (
        ps >= (2.2 if clean_vocals else 3.5)
        and ld >= (1.8 + loud_margin * 0.5)
        and (has_exclaim or has_question or pitch_range_st >= 5.0)
    ):
        return "excited"
    if ps <= -(2.5 if clean_vocals else 3.5) and ld <= -(1.8 + loud_margin * 0.6):
        return "serious"
    return None


def _infer_edge_rate_delta(
    *,
    loud_delta_db: float | None,
    pitch_delta_st: float | None,
    duty_delta: float | None,
    text: str,
    clean_vocals: bool,
) -> int:
    """Gentle Edge neural speaking-rate adjustment (no robotic pitch shifts)."""
    scale = 1.0 if clean_vocals else 0.55
    score = 0.0
    if duty_delta is not None and abs(duty_delta) >= 0.08:
        score += duty_delta * 38.0
    if loud_delta_db is not None:
        if loud_delta_db >= 2.5:
            score += min(7.0, (loud_delta_db - 2.0) * 1.5)
        elif loud_delta_db <= -3.0:
            score += max(-8.0, (loud_delta_db + 2.5) * 1.4)
    if pitch_delta_st is not None and pitch_delta_st >= 2.0 and ("!" in text or "！" in text):
        score += 3.0
    delta = int(round(float(np.clip(score * scale, RATE_MIN_PCT, RATE_MAX_PCT))))
    if abs(delta) < RATE_DEADBAND_PCT:
        return 0
    return delta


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
    auto_speakers: set[str] | None = None,
) -> dict[int, dict[str, Any]]:
    """Build per-line voice/style/rate/gain adjustments that follow the original actor.

    Returns ``{segment_index: {"voice"?: str, "pitch_hz": 0, "rate_pct": int,
    "gain_db": float, "style"?: str, "source_pitch_hz": float | None,
    "swapped": bool}}`` for lines that need any adjustment. User choices always
    win: explicit per-line ``voice``, ``rate``, ``pitch``, and ``style`` are
    never overridden. Speakers listed in ``auto_speakers`` had no explicit user
    voice override, so majority-gender mismatches (e.g. imported subtitles or
    fallback default voices) are also corrected automatically.
    """
    is_edge = backend == "edge"
    is_gemini = backend == "gemini"
    supports_gender_swap = is_edge or is_gemini
    auto_set = set(auto_speakers) if auto_speakers else set()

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
            "voice_gender": voice_gender(voice, backend=backend) if supports_gender_swap else None,
            "line_gender": confident_gender(feat, clean_vocals=clean_vocals),
            "feat": feat,
        }

    # 1. Per-line gender swap where a speaker label holds opposite-gender lines
    #    (or an auto-assigned/default speaker has the wrong overall gender).
    swapped: set[int] = set()
    if supports_gender_swap:
        by_speaker: dict[str, list[int]] = {}
        for idx, info in lines.items():
            by_speaker.setdefault(info["speaker"], []).append(idx)
        is_diarized = len(by_speaker) >= 2
        for spk, spk_lines in by_speaker.items():
            confident = [i for i in spk_lines if lines[i]["line_gender"] is not None]
            mismatched = [
                i
                for i in confident
                if lines[i]["voice_gender"] is not None
                and not lines[i]["explicit_voice"]
                and lines[i]["line_gender"] != lines[i]["voice_gender"]
            ]
            if not confident or not mismatched:
                continue
            ratio = len(mismatched) / len(confident)
            # If the user explicitly configured this speaker's voice (not in
            # auto_speakers) and >50% of lines mismatch, assume the user chose
            # the opposite-gender voice deliberately.
            if spk not in auto_set and ratio > SWAP_MAX_RATIO:
                continue
            mismatched_set = set(mismatched)
            filtered_mismatched: list[int] = []
            for i in mismatched:
                el = lines[i]["feat"].get("emb_gender_logit")
                lg = lines[i]["line_gender"]
                # On already-diarized multi-speaker tracks where ERes2Net timbre
                # is available, require timbre agreement (>=0.50 in the swapped
                # gender direction) so a shouting male hitting 300+ Hz with
                # neutral/male timbre never gets falsely swapped to female.
                if is_diarized and ratio <= SWAP_MAX_RATIO and el is not None:
                    el_f = float(el)
                    if lg == "female" and el_f < 0.50:
                        continue
                    if lg == "male" and el_f > -0.50:
                        continue
                # Avoid flipping an isolated clause tightly sandwiched inside a
                # same-speaker sentence whose neighbors confirm the original gender.
                if is_diarized and ratio <= SWAP_MAX_RATIO:
                    seg_i = segments[i]
                    s_i = float(seg_i.get("start", 0.0))
                    e_i = float(seg_i.get("end", s_i))
                    prev_confirms = (
                        i - 1 in lines
                        and lines[i - 1]["speaker"] == spk
                        and i - 1 not in mismatched_set
                        and lines[i - 1]["line_gender"] == lines[i]["voice_gender"]
                        and 0.0 <= (s_i - float(segments[i - 1].get("end", 0.0))) <= 0.35
                    )
                    next_confirms = (
                        i + 1 in lines
                        and lines[i + 1]["speaker"] == spk
                        and i + 1 not in mismatched_set
                        and lines[i + 1]["line_gender"] == lines[i]["voice_gender"]
                        and 0.0 <= (float(segments[i + 1].get("start", 0.0)) - e_i) <= 0.35
                    )
                    if prev_confirms and next_confirms:
                        strong_timbre = el is not None and (
                            (lg == "female" and float(el) >= 1.2)
                            or (lg == "male" and float(el) <= -1.2)
                        )
                        if not strong_timbre:
                            continue
                filtered_mismatched.append(i)

            if not filtered_mismatched:
                continue
            if len(filtered_mismatched) == 1:
                only_idx = filtered_mismatched[0]
                if not _is_strong_single_cameo(
                    lines[only_idx]["feat"],
                    lines[only_idx]["line_gender"],
                    clean_vocals=clean_vocals,
                ):
                    continue
            for i in filtered_mismatched:
                alt = opposite_gender_voice(lines[i]["voice"], backend=backend)
                if alt:
                    lines[i]["voice"] = alt
                    lines[i]["voice_gender"] = lines[i]["line_gender"]
                    swapped.add(i)

            # Sentence continuity fill: if a neutral-pitch clause (e.g. 170 Hz)
            # is tightly bridged (<=0.45s) on BOTH sides by lines of the same
            # speaker that swapped to the same opposite gender—and its timbre
            # does not contradict that gender—keep the whole sentence steady in
            # one voice instead of flip-flopping F->M->F mid-monologue.
            if swapped:
                for i in spk_lines:
                    if i in swapped or lines[i]["explicit_voice"] or lines[i]["line_gender"] is not None:
                        continue
                    if (i - 1) in swapped and (i + 1) in swapped:
                        g_prev = lines[i - 1]["voice_gender"]
                        g_next = lines[i + 1]["voice_gender"]
                        gap_prev = float(segments[i].get("start", 0.0)) - float(segments[i - 1].get("end", 0.0))
                        gap_next = float(segments[i + 1].get("start", 0.0)) - float(segments[i].get("end", 0.0))
                        el = lines[i]["feat"].get("emb_gender_logit")
                        timbre_ok = el is None or (
                            (g_prev == "female" and float(el) >= -0.15)
                            or (g_prev == "male" and float(el) <= 0.15)
                        )
                        if (
                            g_prev == g_next
                            and g_prev is not None
                            and g_prev != lines[i]["voice_gender"]
                            and timbre_ok
                            and 0.0 <= gap_prev <= 0.45
                            and 0.0 <= gap_next <= 0.45
                        ):
                            alt = opposite_gender_voice(lines[i]["voice"], backend=backend)
                            if alt:
                                lines[i]["voice"] = alt
                                lines[i]["voice_gender"] = g_prev
                                swapped.add(i)

    # 2. Baselines per (speaker, effective voice gender) and per speaker loudness/density.
    pitch_pool: dict[tuple[str, str | None], list[float]] = {}
    loud_pool: dict[str, list[float]] = {}
    duty_pool: dict[str, list[float]] = {}
    min_frames = MIN_VOICED_FRAMES if clean_vocals else MIN_VOICED_FRAMES_MIX
    for info in lines.values():
        feat = info["feat"]
        pitch = feat.get("pitch_hz")
        if (
            pitch is not None
            and int(feat.get("voiced_frames", 0)) >= min_frames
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
        if feat.get("speech_duty") is not None:
            duty_pool.setdefault(info["speaker"], []).append(float(feat["speech_duty"]))

    pitch_base = {k: float(np.median(v)) for k, v in pitch_pool.items() if len(v) >= 3}
    loud_base = {k: float(np.median(v)) for k, v in loud_pool.items() if len(v) >= 3}
    duty_base = {k: float(np.median(v)) for k, v in duty_pool.items() if len(v) >= 3}

    # Gemini acting already modulates loudness naturally, so keep gain gentler there.
    gain_scale = (1.0 if clean_vocals else 0.5) * (0.6 if is_gemini else 1.0)
    plan: dict[int, dict[str, Any]] = {}
    for idx, info in lines.items():
        seg = segments[idx]
        feat = info["feat"]
        gender = info["voice_gender"]
        text_for_cues = f"{seg.get('source_text', '')} {seg.get('km_text', '')}".strip()

        base_pitch = pitch_base.get((info["speaker"], gender))
        pitch = feat.get("pitch_hz")
        pitch_delta_st: float | None = None
        if (
            base_pitch
            and pitch is not None
            and int(feat.get("voiced_frames", 0)) >= min_frames
            and (idx in swapped or info["line_gender"] in (None, gender))
        ):
            pitch_delta_st = 12.0 * float(np.log2(float(pitch) / base_pitch))

        loud = feat.get("loudness_db")
        spk_loud = loud_base.get(info["speaker"])
        loud_delta_db = (float(loud) - spk_loud) if (loud is not None and spk_loud is not None) else None

        duty = feat.get("speech_duty")
        spk_duty = duty_base.get(info["speaker"])
        duty_delta = (float(duty) - spk_duty) if (duty is not None and spk_duty is not None) else None

        # 3. Acting style (Gemini) or gentle neural pace + peak emotion shaping (Edge).
        # Normal Edge lines stay at 0 Hz (no wobble); only clear dramatic moments
        # (whisper, angry shout, excited, sad, serious) apply tiny +/-2..3 Hz lift + tone EQ.
        style: str | None = None
        emotion: str | None = None
        pitch_hz = 0
        rate_pct = 0
        explicit_emotion = str(seg.get("emotion") or "").strip().lower()
        if is_gemini and not str(seg.get("style") or "").strip():
            style = infer_acting_style(
                loud_delta_db=loud_delta_db if clean_vocals else (
                    loud_delta_db * 0.7 if loud_delta_db is not None else None
                ),
                pitch_delta_st=pitch_delta_st,
                pitch_range_st=float(feat.get("pitch_range_st") or 0.0),
                duty_delta=duty_delta,
                text=text_for_cues,
            )
        elif is_edge:
            if not explicit_emotion:
                emotion = _infer_edge_emotion(
                    loud_delta_db=loud_delta_db,
                    pitch_delta_st=pitch_delta_st,
                    pitch_range_st=float(feat.get("pitch_range_st") or 0.0),
                    text=text_for_cues,
                    clean_vocals=clean_vocals,
                    vocal_energy_ratio=feat.get("vocal_energy_ratio"),
                )
                if emotion and seg.get("pitch") is None:
                    preset = EDGE_EMOTION_PRESETS[emotion]
                    # Keep auto micro-pitch tightly within [-3, +3] Hz so voice stays steady.
                    pitch_hz = int(max(-3, min(3, preset["pitch_hz"])))
            if seg.get("rate") is None and not explicit_emotion:
                rate_pct = _infer_edge_rate_delta(
                    loud_delta_db=loud_delta_db,
                    pitch_delta_st=pitch_delta_st,
                    duty_delta=duty_delta,
                    text=text_for_cues,
                    clean_vocals=clean_vocals,
                )

        # 4. Energy: follow shouts/whispers relative to the speaker's median.
        gain_db = 0.0
        if loud_delta_db is not None and not explicit_emotion:
            raw = loud_delta_db * GAIN_FOLLOW * gain_scale
            gain_db = float(np.clip(raw, GAIN_MIN_DB, GAIN_MAX_DB))
            if abs(gain_db) < GAIN_DEADBAND_DB:
                gain_db = 0.0

        if idx in swapped or pitch_hz or rate_pct or gain_db or style or emotion:
            entry: dict[str, Any] = {
                "pitch_hz": pitch_hz,
                "rate_pct": rate_pct,
                "gain_db": round(gain_db, 2),
                "source_pitch_hz": pitch,
                "swapped": idx in swapped,
            }
            if style:
                entry["style"] = style
            if emotion:
                entry["emotion"] = emotion
            if idx in swapped:
                entry["voice"] = info["voice"]
            plan[idx] = entry
    return plan


def summarize_delivery_plan(plan: dict[int, dict[str, Any]], total_lines: int) -> str:
    """Human readable one-line summary for pipeline logs."""
    swaps = sum(1 for p in plan.values() if p.get("swapped"))
    styled = sum(1 for p in plan.values() if p.get("style"))
    emotions = sum(1 for p in plan.values() if p.get("emotion"))
    paced = sum(1 for p in plan.values() if p.get("rate_pct"))
    gained = sum(1 for p in plan.values() if p.get("gain_db"))
    details = [f"{swaps} gender swap(s)"]
    if styled:
        details.append(f"{styled} acting style(s)")
    if emotions:
        details.append(f"{emotions} emotion cue(s)")
    if paced:
        details.append(f"{paced} pace tweak(s)")
    details.append(f"{gained} energy tweak(s)")
    return f"[tts] Voice match: analysed {total_lines} line(s) - {', '.join(details)}."


def compute_delivery_plan_for_source(
    segments: list[dict[str, Any]],
    source_audio: Path,
    speaker_voices: dict[str, str] | None,
    default_voice: str,
    backend: str = "edge",
    clean_vocals: bool = True,
    auto_speakers: set[str] | None = None,
) -> dict[int, dict[str, Any]]:
    """Load a 16 kHz mono source WAV, analyse it and return the delivery plan."""
    from pipeline.audio import load_pcm16_mono_wav
    from pipeline.diarize import try_load_local_embedder

    samples = load_pcm16_mono_wav(source_audio, expected_rate=SAMPLE_RATE)
    embed_fn = try_load_local_embedder()
    features = analyze_line_delivery(
        samples,
        segments,
        clean_vocals=clean_vocals,
        embed_fn=embed_fn,
    )
    plan = build_delivery_plan(
        segments,
        features,
        speaker_voices,
        default_voice,
        backend=backend,
        clean_vocals=clean_vocals,
        auto_speakers=auto_speakers,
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


def apply_emotion_tone(
    wav_path: Path,
    emotion: str | None,
    sample_rate: int = 24000,
) -> bool:
    """Apply subtle spectral/dynamic tone shaping for an Edge TTS emotion cue in place."""
    preset = resolve_edge_emotion_preset(emotion)
    if not preset or not wav_path.is_file() or wav_path.stat().st_size <= 44:
        return False
    filter_expr = str(preset.get("filter") or "").strip()
    if not filter_expr:
        return False

    import shutil
    from pipeline.audio import run_ffmpeg

    if shutil.which("ffmpeg") is None:
        return False

    tmp_out = wav_path.with_suffix(".emo.wav")
    try:
        run_ffmpeg(
            [
                "ffmpeg",
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(wav_path),
                "-af",
                filter_expr,
                "-acodec",
                "pcm_s16le",
                "-ar",
                str(sample_rate),
                "-ac",
                "1",
                str(tmp_out),
            ],
            f"shaping '{emotion}' emotion tone on '{wav_path.name}'",
        )
        if tmp_out.is_file() and tmp_out.stat().st_size > 44:
            tmp_out.replace(wav_path)
            return True
    except Exception:
        return False
    finally:
        tmp_out.unlink(missing_ok=True)
    return False
