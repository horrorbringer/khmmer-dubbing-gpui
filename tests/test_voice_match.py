from __future__ import annotations

import base64
import io
import wave
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from pipeline import tts
from pipeline.audio import write_pcm16_mono_wav
from pipeline.voice_match import (
    analyze_line_delivery,
    apply_gain_db,
    build_delivery_plan,
    confident_gender,
    edge_voice_gender,
    gemini_voice_gender,
    infer_acting_style,
    opposite_gender_voice,
    voice_gender,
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
    assert opposite_gender_voice("km-KH-SreymomNeural:bright") == "km-KH-PisethNeural:energetic"
    assert opposite_gender_voice("km-KH-SreymomNeural:soft") == "km-KH-PisethNeural"
    assert opposite_gender_voice("km-KH-PisethNeural") == "km-KH-SreymomNeural"

    assert gemini_voice_gender("Kore") == "female"
    assert gemini_voice_gender("Orus") == "male"
    assert voice_gender("km-KH-PisethNeural", backend="gemini") == "male"
    assert opposite_gender_voice("Kore", backend="gemini") == "Orus"
    assert opposite_gender_voice("Zephyr") == "Puck"
    assert opposite_gender_voice("Charon") == "Sulafat"

    assert confident_gender({"pitch_hz": 110.0, "voiced_frames": 40}) == "male"
    assert confident_gender({"pitch_hz": 230.0, "voiced_frames": 40}) == "female"
    assert confident_gender({"pitch_hz": 170.0, "voiced_frames": 40}) is None
    assert confident_gender({"pitch_hz": 110.0, "voiced_frames": 3}) is None
    # On raw BGM mix, low vocal-band purity prevents false gender detection.
    assert (
        confident_gender(
            {"pitch_hz": 110.0, "voiced_frames": 40, "vocal_energy_ratio": 0.2},
            clean_vocals=False,
        )
        is None
    )
    assert (
        confident_gender(
            {"pitch_hz": 110.0, "voiced_frames": 40, "vocal_energy_ratio": 0.75},
            clean_vocals=False,
        )
        == "male"
    )


def test_analyze_line_delivery_measures_pitch_loudness_and_purity() -> None:
    samples, segments = _build_track([(115.0, 0.3), (225.0, 0.05)])
    feats = analyze_line_delivery(samples, segments)
    assert abs(feats[0]["pitch_hz"] - 115.0) < 6.0
    assert abs(feats[1]["pitch_hz"] - 225.0) < 10.0
    assert feats[0]["loudness_db"] > feats[1]["loudness_db"] + 10.0
    assert 0.0 < feats[0]["speech_duty"] <= 1.0
    assert feats[0]["vocal_energy_ratio"] is not None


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

    # Same gender swap works on Gemini voices too.
    gem_plan = build_delivery_plan(
        segments, feats, {"SPEAKER_00": "Kore"}, "Kore", backend="gemini"
    )
    gem_swapped = sorted(i for i, p in gem_plan.items() if p.get("swapped"))
    assert gem_swapped == [6, 7, 8]
    assert all(gem_plan[i]["voice"] == "Orus" for i in gem_swapped)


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


def test_edge_plan_avoids_pitch_wobble_and_follows_pace_and_energy() -> None:
    # Male speaker: calm lines ~120 Hz, one excited shout at ~165 Hz, one whisper.
    lines = [(120, 0.15), (118, 0.15), (122, 0.15), (121, 0.15), (165, 0.6), (119, 0.03)]
    samples, segments = _build_track(lines)
    segments[4]["km_text"] = "ឈប់ភ្លាម!"
    feats = analyze_line_delivery(samples, segments)
    plan = build_delivery_plan(
        segments, feats, {"SPEAKER_00": "km-KH-PisethNeural"}, "km-KH-SreymomNeural"
    )
    # Normal calm lines stay untouched (no wobble).
    for calm_idx in (0, 1, 2, 3):
        assert calm_idx not in plan or (
            plan[calm_idx]["pitch_hz"] == 0 and not plan[calm_idx].get("emotion")
        )
    # Clear dramatic shout & whisper get bounded micro-pitch (<= +/-3 Hz), tone cue, pace & gain.
    shout = plan[4]
    assert shout["emotion"] == "angry"
    assert 0 < shout["pitch_hz"] <= 3
    assert shout["rate_pct"] > 0
    assert shout["gain_db"] > 0.75
    whisper = plan[5]
    assert whisper["emotion"] == "whisper"
    assert -3 <= whisper["pitch_hz"] < 0
    assert whisper["gain_db"] < -0.75
    assert whisper["rate_pct"] < 0

    # Explicit per-line emotion / rate / pitch from the user wins; unknown backends get no swaps/rates.
    segments[4]["rate"] = -5
    segments[4]["pitch"] = 0
    plan = build_delivery_plan(segments, feats, None, "km-KH-PisethNeural")
    assert plan[4]["rate_pct"] == 0
    assert plan[4]["pitch_hz"] == 0

    segments[5]["emotion"] = "sad"
    plan = build_delivery_plan(segments, feats, None, "km-KH-PisethNeural")
    assert 5 not in plan or (
        not plan[5].get("emotion")
        and plan[5]["pitch_hz"] == 0
        and plan[5]["rate_pct"] == 0
        and plan[5]["gain_db"] == 0.0
    )

    plan = build_delivery_plan(segments, feats, None, "x", backend="custom")
    assert all(p["pitch_hz"] == 0 and p["rate_pct"] == 0 and not p["swapped"] for p in plan.values())


def test_gemini_plan_infers_acting_styles() -> None:
    assert "whisper" in (infer_acting_style(loud_delta_db=-6.0, pitch_delta_st=0.0) or "")
    assert "shout" in (
        infer_acting_style(loud_delta_db=6.0, pitch_delta_st=2.5, text="Run!") or ""
    )
    assert "question" in (
        infer_acting_style(loud_delta_db=0.0, pitch_delta_st=2.0, text="Really?") or ""
    )

    lines = [(120, 0.15), (118, 0.15), (122, 0.15), (121, 0.15), (165, 0.6), (119, 0.03)]
    samples, segments = _build_track(lines)
    segments[4]["km_text"] = "ឈប់ភ្លាម!"
    feats = analyze_line_delivery(samples, segments)
    plan = build_delivery_plan(
        segments, feats, {"SPEAKER_00": "Orus"}, "Kore", backend="gemini"
    )
    assert "shout" in plan[4]["style"]
    assert "whisper" in plan[5]["style"]
    assert plan[4]["pitch_hz"] == 0

    # Explicit user style is respected (not overridden by plan).
    segments[4]["style"] = "sarcastic and dry"
    plan = build_delivery_plan(
        segments, feats, {"SPEAKER_00": "Orus"}, "Kore", backend="gemini"
    )
    assert "style" not in plan[4]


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
        backend="gemini",
        voice="Kore",
        synthesizer_fn=fake_synth,
        delivery_plan={
            1: {
                "voice": "Orus",
                "pitch_hz": 0,
                "rate_pct": 0,
                "style": "soft, hushed whisper",
                "gain_db": -2.0,
                "swapped": True,
            }
        },
    )
    assert calls[0]["voice"] == "Kore"
    assert calls[1]["voice"] == "Orus"
    assert calls[1]["style"] == "soft, hushed whisper"
    seg_reports = {s["index"]: s for s in report["segments"]}
    assert seg_reports[1]["voice_swapped"] is True
    assert seg_reports[1]["style"] == "soft, hushed whisper"
    assert abs(seg_reports[1]["gain_db"] + 2.0) < 0.05
    assert seg_reports[0]["gain_db"] == 0.0


def test_gemini_voice_mapping_and_speaker_routing() -> None:
    assert tts.resolve_gemini_voice("km-KH-SreymomNeural") == "Kore"
    assert tts.resolve_gemini_voice("km-KH-PisethNeural:energetic") == "Fenrir"
    assert tts.resolve_gemini_voice("km-KH-PisethNeural") == "Orus"
    assert tts.resolve_gemini_voice("zephyr") == "Zephyr"
    assert tts.resolve_gemini_voice("voice_custom_123") == "voice_custom_123"

    routed = tts.resolve_speaker_voices_from_genders(
        {"SPEAKER_00": "male", "SPEAKER_01": "male", "SPEAKER_02": "male", "SPEAKER_03": "female"},
        speaker_pitches={"SPEAKER_00": 145.0, "SPEAKER_01": 98.0, "SPEAKER_02": 122.0, "SPEAKER_03": 215.0},
        backend="gemini",
    )
    assert routed is not None
    assert routed["SPEAKER_01"] == "Charon"
    assert routed["SPEAKER_02"] == "Orus"
    assert routed["SPEAKER_00"] == "Puck"
    assert routed["SPEAKER_03"] == "Kore"


def test_synthesize_gemini_pcm_rotation_and_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import httpx

    pcm_samples = (np.sin(2 * np.pi * 220 * np.arange(2400) / 24000) * 12000).astype("<i2")
    pcm_b64 = base64.b64encode(pcm_samples.tobytes()).decode("ascii")

    requests_seen: list[dict[str, Any]] = []

    class FakeResp:
        def __init__(self, status_code: int, payload: dict[str, Any]):
            self.status_code = status_code
            self._payload = payload
            self.headers: dict[str, str] = {}
            self.text = str(payload)

        def json(self) -> dict[str, Any]:
            return self._payload

    def fake_post(url: str, headers: dict[str, str], json: dict[str, Any], timeout: Any) -> FakeResp:
        requests_seen.append({"url": url, "headers": dict(headers), "json": json})
        # 1st call: 429 rate-limit on first key -> should rotate to second key immediately.
        if len(requests_seen) == 1:
            return FakeResp(429, {"error": {"message": "Quota exceeded"}})
        # 2nd call: 400 rejecting speechMetadata -> should retry without speechMetadata.
        if len(requests_seen) == 2:
            return FakeResp(400, {"error": {"message": "Unknown name speechMetadata"}})
        return FakeResp(
            200,
            {
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {
                                    "inlineData": {
                                        "mimeType": "audio/l16; rate=24000; channels=1",
                                        "data": pcm_b64,
                                    }
                                }
                            ]
                        }
                    }
                ]
            },
        )

    monkeypatch.setattr(httpx, "post", fake_post)
    monkeypatch.setenv(
        "KHMER_DUB_TTS_CONFIG",
        '{"provider":"gemini","api_key":"key_one, key_two","model":"gemini-3.8-flash-tts"}',
    )

    out_wav = tmp_path / "gemini_out.wav"
    tts._synthesize_gemini(
        "សួស្តី",
        out_wav,
        sample_rate=24000,
        voice="km-KH-PisethNeural:energetic",
        style="soft, hushed whisper",
    )
    assert out_wav.is_file()
    with wave.open(str(out_wav), "rb") as wf:
        assert wf.getframerate() == 24000
        assert wf.getnchannels() == 1
        assert wf.getnframes() == 2400

    assert len(requests_seen) == 3
    # Rotated across both keys on 429
    assert requests_seen[0]["headers"]["x-goog-api-key"] != requests_seen[1]["headers"]["x-goog-api-key"]
    # Mapped Edge voice to Fenrir and included speechMetadata initially, then stripped it after 400
    assert (
        requests_seen[0]["json"]["generationConfig"]["speechConfig"]["voiceConfig"][
            "prebuiltVoiceConfig"
        ]["voiceName"]
        == "Fenrir"
    )
    assert requests_seen[0]["json"]["contents"][0]["parts"][0]["speechMetadata"]["style"] == "soft, hushed whisper"
    assert "speechMetadata" not in requests_seen[2]["json"]["contents"][0]["parts"][0]


def test_decode_gemini_wav_container(tmp_path: Path) -> None:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(24000)
        wf.writeframes(np.zeros(2400, dtype="<i2").tobytes())
    out_wav = tmp_path / "container.wav"
    tts._decode_gemini_audio_to_wav(buf.getvalue(), "audio/wav", out_wav, sample_rate=24000)
    assert out_wav.is_file()
    with wave.open(str(out_wav), "rb") as wf:
        assert wf.getframerate() == 24000
        assert wf.getnchannels() == 1


def test_plan_swaps_low_ratio_minority_and_single_cameo_in_long_episode() -> None:
    # 30-line male episode with only 2 female lines (~6.7%, below the old 10% cutoff).
    pitches = [115.0] * 28 + [225.0, 230.0]
    samples, segments = _build_track([(f0, 0.25) for f0 in pitches])
    feats = analyze_line_delivery(samples, segments)
    plan = build_delivery_plan(
        segments, feats, {"SPEAKER_00": "km-KH-PisethNeural"}, "km-KH-PisethNeural"
    )
    swapped = sorted(i for i, p in plan.items() if p.get("swapped"))
    assert swapped == [28, 29]
    assert all(plan[i]["voice"] == "km-KH-SreymomNeural" for i in swapped)

    # Even a single unmistakable female cameo line (235 Hz, 1.2s) inside a male speaker swaps.
    pitches_cameo = [115.0] * 10 + [235.0]
    samples_c, segments_c = _build_track([(f0, 0.25) for f0 in pitches_cameo])
    feats_c = analyze_line_delivery(samples_c, segments_c)
    plan_c = build_delivery_plan(
        segments_c, feats_c, {"SPEAKER_00": "km-KH-PisethNeural"}, "km-KH-PisethNeural"
    )
    assert [i for i, p in plan_c.items() if p.get("swapped")] == [10]
    assert plan_c[10]["voice"] == "km-KH-SreymomNeural"


def test_plan_auto_speakers_corrects_majority_wrong_default_voice() -> None:
    # Simulates imported subtitles or unedited default (female Sreymom) on a mostly-male video.
    pitches = [110.0, 115.0, 108.0, 112.0, 118.0, 225.0]
    samples, segments = _build_track([(f0, 0.25) for f0 in pitches])
    feats = analyze_line_delivery(samples, segments)

    # Without auto_speakers (explicit user voice choice), majority mismatch is respected.
    explicit_plan = build_delivery_plan(segments, feats, None, "km-KH-SreymomNeural")
    assert not any(p.get("swapped") for p in explicit_plan.values())

    # With auto_speakers={"SPEAKER_00"}, all 5 male lines swap cleanly to Piseth while line 5 stays Sreymom.
    auto_plan = build_delivery_plan(
        segments,
        feats,
        None,
        "km-KH-SreymomNeural",
        auto_speakers={"SPEAKER_00"},
    )
    swapped = sorted(i for i, p in auto_plan.items() if p.get("swapped"))
    assert swapped == [0, 1, 2, 3, 4]
    assert all(auto_plan[i]["voice"] == "km-KH-PisethNeural" for i in swapped)
    assert not auto_plan.get(5, {}).get("swapped")


def test_plan_resolves_borderline_pitch_via_embeddings_and_skips_shared_pitch_on_swap(
    tmp_path: Path,
) -> None:
    # 2 clear male (112, 116), 2 clear female (222, 228), plus 1 borderline male (158 Hz)
    # and 1 borderline female (182 Hz) distinguished by speaker embeddings.
    pitches = [112.0, 116.0, 222.0, 228.0, 158.0, 182.0]
    samples, segments = _build_track([(f0, 0.25) for f0 in pitches])

    def fake_embed(chunk: np.ndarray) -> np.ndarray:
        from pipeline.diarize import estimate_pitch_hz

        p = estimate_pitch_hz(chunk) or 150.0
        # 158 Hz has male timbre; 182 Hz has female timbre.
        if p < 170.0:
            return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        return np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)

    feats = analyze_line_delivery(samples, segments, embed_fn=fake_embed)
    plan = build_delivery_plan(
        segments,
        feats,
        {"SPEAKER_00": "km-KH-PisethNeural"},
        "km-KH-PisethNeural",
        auto_speakers={"SPEAKER_00"},
    )
    swapped = sorted(i for i, p in plan.items() if p.get("swapped"))
    # Lines 2, 3 (clear female) AND line 5 (182 Hz borderline female) swap to Sreymom;
    # line 4 (158 Hz borderline male) stays Piseth!
    assert swapped == [2, 3, 5]

    # Swapped lines must NOT inherit another speaker's shared-voice pitch offset.
    seen: list[tuple[str, int, int]] = []

    def fake_synth(
        _text: str,
        wav_path: Path,
        sample_rate: int = 24000,
        voice: str = "",
        rate_pct: int = 0,
        pitch_hz: int = 0,
        **_kwargs: object,
    ) -> Path:
        seen.append((voice, pitch_hz, rate_pct))
        return write_pcm16_mono_wav(_voiced(200, 0.5, 0.3), wav_path, sample_rate=sample_rate)

    tts.synthesize_segments(
        segments=[
            {"start": 0.0, "end": 1.0, "speaker": "SPEAKER_00", "km_text": "សួស្តី"},
            {"start": 1.2, "end": 2.2, "speaker": "SPEAKER_01", "km_text": "បាទ"},
            {"start": 2.4, "end": 3.4, "speaker": "SPEAKER_01", "km_text": "អរគុណ"},
        ],
        output_wav_path=tmp_path / "swap_clean.wav",
        segments_dir=tmp_path / "segs_swap",
        backend="edge",
        speaker_voices={
            "SPEAKER_00": "km-KH-PisethNeural",
            "SPEAKER_01": "km-KH-PisethNeural",
        },
        synthesizer_fn=fake_synth,
        delivery_plan={
            2: {
                "voice": "km-KH-SreymomNeural",
                "pitch_hz": 0,
                "rate_pct": 0,
                "gain_db": 0.0,
                "swapped": True,
            }
        },
    )
    # SPEAKER_01 normally gets +9Hz/+4% shared offset on Piseth (14Hz, 9%),
    # but swapped line #2 gets clean base Sreymom (+5Hz, +5%), NOT (+14Hz, +9%)!
    assert seen == [
        ("km-KH-PisethNeural", 5, 5),
        ("km-KH-PisethNeural", 14, 9),
        ("km-KH-SreymomNeural", 5, 5),
    ]


def test_consistency_blocks_shouting_male_flip_and_fills_mid_sentence_clauses() -> None:
    # 1. Shouting male hitting 205 Hz with male ERes2Net timbre (-0.60) must NOT flip to female.
    assert (
        confident_gender(
            {
                "pitch_hz": 205.0,
                "voiced_frames": 30,
                "vocal_energy_ratio": 0.9,
                "emb_gender_logit": -0.60,
            },
            clean_vocals=False,
        )
        is None
    )

    # 2. Continuous female monologue misassigned to a male speaker where clause #3
    # dips to neutral 171 Hz (gap=0.20s on both sides): sentence continuity fill
    # keeps the entire monologue in one consistent female voice instead of F->M->F.
    segments = [
        {"start": 0.0, "end": 1.5, "speaker": "SPEAKER_01", "km_text": "m1"},
        {"start": 1.6, "end": 3.0, "speaker": "SPEAKER_01", "km_text": "m2"},
        {"start": 4.0, "end": 5.0, "speaker": "SPEAKER_01", "km_text": "f1"},
        {"start": 5.2, "end": 6.2, "speaker": "SPEAKER_01", "km_text": "f2_mid"},
        {"start": 6.4, "end": 7.4, "speaker": "SPEAKER_01", "km_text": "f3"},
        {"start": 9.0, "end": 10.5, "speaker": "SPEAKER_00", "km_text": "other_f"},
    ]
    features = {
        0: {"pitch_hz": 112.0, "voiced_frames": 30, "vocal_energy_ratio": 0.9, "emb_gender_logit": -1.8},
        1: {"pitch_hz": 115.0, "voiced_frames": 30, "vocal_energy_ratio": 0.9, "emb_gender_logit": -1.6},
        2: {"pitch_hz": 210.0, "voiced_frames": 30, "vocal_energy_ratio": 0.9, "emb_gender_logit": 1.2},
        3: {"pitch_hz": 171.0, "voiced_frames": 25, "vocal_energy_ratio": 0.9, "emb_gender_logit": 0.15},
        4: {"pitch_hz": 215.0, "voiced_frames": 30, "vocal_energy_ratio": 0.9, "emb_gender_logit": 1.1},
        5: {"pitch_hz": 230.0, "voiced_frames": 30, "vocal_energy_ratio": 0.9, "emb_gender_logit": 1.8},
    }
    plan = build_delivery_plan(
        segments,
        features,
        {"SPEAKER_00": "km-KH-SreymomNeural", "SPEAKER_01": "km-KH-PisethNeural"},
        "km-KH-SreymomNeural",
        clean_vocals=False,
        auto_speakers={"SPEAKER_00", "SPEAKER_01"},
    )
    swapped = sorted(i for i, p in plan.items() if p.get("swapped"))
    assert swapped == [2, 3, 4]
    assert all(plan[i]["voice"] == "km-KH-SreymomNeural" for i in swapped)
