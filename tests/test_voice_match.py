from __future__ import annotations

import wave
from pathlib import Path

import numpy as np

from pipeline import tts
from pipeline.audio import write_pcm16_mono_wav
from pipeline.voice_match import (
    analyze_line_delivery,
    apply_gain_db,
    build_delivery_plan,
    confident_gender,
    edge_voice_gender,
    opposite_gender_voice,
)

SR = 16000


def _voiced(f0: float, seconds: float, amp: float) -> np.ndarray:
    t = np.arange(int(seconds * SR)) / SR
    wave_ = sum(np.sin(2 * np.pi * f0 * k * t) / k for k in range(1, 6))
    return (amp * wave_ / np.max(np.abs(wave_))).astype(np.float32)


def _build_track(lines: list[tuple[float, float]]) -> tuple[np.ndarray, list[dict]]:
    """lines = [(f0, amp)], each 1.2s with 0.3s gaps."""
    chunks: list[np.ndarray] = []
    segments: list[dict] = []
    cursor = 0.0
    for i, (f0, amp) in enumerate(lines):
        gap = np.zeros(int(0.3 * SR), dtype=np.float32)
        chunks.append(gap)
        cursor += 0.3
        chunks.append(_voiced(f0, 1.2, amp))
        segments.append(
            {
                "start": round(cursor, 3),
                "end": round(cursor + 1.2, 3),
                "speaker": "SPEAKER_00",
                "km_text": f"line {i}",
            }
        )
        cursor += 1.2
    return np.concatenate(chunks), segments


def test_voice_gender_helpers() -> None:
    assert edge_voice_gender("km-KH-PisethNeural") == "male"
    assert edge_voice_gender("km-KH-SreymomNeural:bright") == "female"
    assert edge_voice_gender("km-KH-SreymomNeural:cheerful") == "female"  # legacy alias
    assert opposite_gender_voice("km-KH-SreymomNeural:soft") == "km-KH-PisethNeural:narrator"
    assert opposite_gender_voice("km-KH-PisethNeural") == "km-KH-SreymomNeural"
    assert confident_gender({"pitch_hz": 110.0, "voiced_frames": 40}) == "male"
    assert confident_gender({"pitch_hz": 230.0, "voiced_frames": 40}) == "female"
    assert confident_gender({"pitch_hz": 170.0, "voiced_frames": 40}) is None
    assert confident_gender({"pitch_hz": 110.0, "voiced_frames": 3}) is None


def test_analyze_line_delivery_measures_pitch_and_loudness() -> None:
    samples, segments = _build_track([(115.0, 0.3), (225.0, 0.05)])
    feats = analyze_line_delivery(samples, segments)
    assert abs(feats[0]["pitch_hz"] - 115.0) < 6.0
    assert abs(feats[1]["pitch_hz"] - 225.0) < 10.0
    assert feats[0]["loudness_db"] > feats[1]["loudness_db"] + 10.0


def test_plan_swaps_minority_gender_lines_in_single_speaker() -> None:
    # Diarization off: one label holding a woman (majority) and a man (3 lines).
    pitches = [220, 215, 230, 210, 225, 218, 112, 108, 118]
    samples, segments = _build_track([(f0, 0.2) for f0 in pitches])
    feats = analyze_line_delivery(samples, segments)
    plan = build_delivery_plan(
        segments, feats, {"SPEAKER_00": "km-KH-SreymomNeural"}, "km-KH-SreymomNeural"
    )
    swapped = sorted(i for i, p in plan.items() if p.get("swapped"))
    assert swapped == [6, 7, 8]
    assert all(plan[i]["voice"] == "km-KH-PisethNeural" for i in swapped)


def test_plan_respects_deliberate_voice_and_explicit_line_voice() -> None:
    # Mostly male actor deliberately voiced by a female voice -> no swaps.
    pitches = [110, 115, 108, 112, 118, 220]
    samples, segments = _build_track([(f0, 0.2) for f0 in pitches])
    feats = analyze_line_delivery(samples, segments)
    plan = build_delivery_plan(segments, feats, None, "km-KH-SreymomNeural")
    assert not any(p.get("swapped") for p in plan.values())

    # Explicit per-line voice is never swapped.
    pitches = [220, 215, 230, 210, 225, 112, 108]
    samples, segments = _build_track([(f0, 0.2) for f0 in pitches])
    segments[5]["voice"] = "km-KH-SreymomNeural:bright"
    segments[6]["voice"] = "km-KH-SreymomNeural:bright"
    feats = analyze_line_delivery(samples, segments)
    plan = build_delivery_plan(segments, feats, None, "km-KH-SreymomNeural")
    assert not any(p.get("swapped") for p in plan.values())


def test_plan_follows_intonation_and_energy() -> None:
    # Male speaker: calm lines ~120 Hz, one excited shout at ~165 Hz, one whisper.
    lines = [(120, 0.15), (118, 0.15), (122, 0.15), (121, 0.15), (165, 0.6), (119, 0.03)]
    samples, segments = _build_track(lines)
    feats = analyze_line_delivery(samples, segments)
    plan = build_delivery_plan(
        segments, feats, {"SPEAKER_00": "km-KH-PisethNeural"}, "km-KH-SreymomNeural"
    )
    shout = plan[4]
    assert 2 <= shout["pitch_hz"] <= 8  # higher, but clamped for natural Edge prosody
    assert shout["gain_db"] > 0.75
    assert plan[5]["gain_db"] < -0.75  # whisper stays softer
    assert plan[5]["pitch_hz"] == 0

    # Explicit per-line pitch from the user wins; non-edge backends get no pitch.
    segments[4]["pitch"] = -3
    plan = build_delivery_plan(segments, feats, None, "km-KH-PisethNeural")
    assert plan[4]["pitch_hz"] == 0
    plan = build_delivery_plan(segments, feats, None, "x", backend="mms")
    assert all(p["pitch_hz"] == 0 and not p["swapped"] for p in plan.values())


def test_apply_gain_db_is_peak_safe(tmp_path: Path) -> None:
    wav = tmp_path / "a.wav"
    write_pcm16_mono_wav(_voiced(200, 0.5, 0.9), wav, sample_rate=24000)
    # Peak 0.9 only has ~0.65 dB headroom below 0.97, so a +3 dB boost is limited.
    assert apply_gain_db(wav, 3.0, 24000) <= 0.7
    with wave.open(str(wav), "rb") as wf:
        peak = np.max(np.abs(np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)))
    assert peak / 32768.0 <= 0.975
    applied = apply_gain_db(wav, -3.0, 24000)
    assert abs(applied + 3.0) < 0.05
    with wave.open(str(wav), "rb") as wf:
        assert wf.getframerate() == 24000


def test_synthesize_segments_applies_delivery_plan(tmp_path: Path) -> None:
    calls: list[dict] = []

    def fake_synth(text: str, out_wav: Path, **kwargs) -> Path:
        calls.append({"text": text, **kwargs})
        write_pcm16_mono_wav(_voiced(200, 0.6, 0.3), out_wav, sample_rate=24000)
        return out_wav

    segments = [
        {"start": 0.0, "end": 1.0, "speaker": "SPEAKER_00", "km_text": "សួស្តី"},
        {"start": 1.5, "end": 2.5, "speaker": "SPEAKER_00", "km_text": "អរគុណ"},
    ]
    report = tts.synthesize_segments(
        segments=segments,
        output_wav_path=tmp_path / "out.wav",
        segments_dir=tmp_path / "segs",
        total_duration=3.0,
        backend="edge",
        voice="km-KH-SreymomNeural",
        synthesizer_fn=fake_synth,
        delivery_plan={
            1: {"voice": "km-KH-PisethNeural", "pitch_hz": 5, "gain_db": -2.0, "swapped": True}
        },
    )
    assert calls[0]["voice"] == "km-KH-SreymomNeural"
    assert calls[1]["voice"] == "km-KH-PisethNeural"
    assert calls[1]["pitch_hz"] == 5
    seg_reports = {s["index"]: s for s in report["segments"]}
    assert seg_reports[1]["voice_swapped"] is True
    assert abs(seg_reports[1]["gain_db"] + 2.0) < 0.05
    assert seg_reports[0]["gain_db"] == 0.0
