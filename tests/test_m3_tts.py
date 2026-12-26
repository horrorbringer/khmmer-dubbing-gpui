"""Tests for Milestone 3 (translated_km.json -> Khmer speech WAVs)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from pipeline import audio, m3_tts, preview_tts, tts


def test_convert_to_wav_and_duration(tmp_path: Path) -> None:
    raw_wav = tmp_path / "raw.wav"
    out_wav = tmp_path / "converted.wav"
    samples = np.zeros(16000, dtype=np.int16)
    audio.write_pcm16_mono_wav(samples, raw_wav, sample_rate=16000)

    audio.convert_to_wav(raw_wav, out_wav, sample_rate=24000, tempo=1.25)
    assert out_wav.is_file()
    dur = audio.get_wav_duration(out_wav)
    assert 0.75 <= dur <= 0.85


def test_assemble_timeline_wav_respects_offsets(tmp_path: Path) -> None:
    seg0 = tmp_path / "seg0.wav"
    seg1 = tmp_path / "seg1.wav"
    audio.write_pcm16_mono_wav(
        np.full(12000, 1000, dtype=np.int16), seg0, sample_rate=24000
    )
    audio.write_pcm16_mono_wav(
        np.full(12000, 2000, dtype=np.int16), seg1, sample_rate=24000
    )

    out_wav = tmp_path / "dubbed.wav"
    audio.assemble_timeline_wav(
        [(0.0, seg0), (1.0, seg1)],
        out_wav,
        total_duration=2.0,
        sample_rate=24000,
    )
    assert out_wav.is_file()
    assert pytest.approx(audio.get_wav_duration(out_wav), abs=0.01) == 2.0


def test_get_tts_synthesizer_rejects_unknown_backend() -> None:
    with pytest.raises(ValueError, match="Unsupported TTS backend"):
        tts.get_tts_synthesizer("unknown")


def test_synthesize_segments_applies_speed_fit_and_skips_empty(tmp_path: Path) -> None:
    def fake_synth(
        _text: str, out_wav: Path, sample_rate: int = 24000, **_kwargs: object
    ) -> Path:
        samples = np.full(sample_rate * 2, 500, dtype=np.int16)
        return audio.write_pcm16_mono_wav(samples, out_wav, sample_rate=sample_rate)

    segments = [
        {"start": 0.0, "end": 1.6, "km_text": "សួស្តី"},
        {"start": 2.0, "end": 3.0, "km_text": "   "},
    ]
    out_wav = tmp_path / "dubbed.wav"
    seg_dir = tmp_path / "segs"

    report = tts.synthesize_segments(
        segments=segments,
        output_wav_path=out_wav,
        segments_dir=seg_dir,
        total_duration=3.0,
        backend="edge",
        max_speed=1.35,
        synthesizer_fn=fake_synth,
    )
    assert report["segment_count"] == 1
    assert report["segments"][0]["tempo"] == pytest.approx(1.25, abs=0.02)
    assert out_wav.is_file()
    assert (seg_dir / "seg_0000.wav").is_file()


def test_synthesize_segments_maps_speaker_voices(tmp_path: Path) -> None:
    seen_voices: list[str] = []

    def fake_synth(
        _text: str,
        out_wav: Path,
        sample_rate: int = 24000,
        voice: str = "",
        **_kwargs: object,
    ) -> Path:
        seen_voices.append(voice)
        samples = np.full(sample_rate // 2, 300, dtype=np.int16)
        return audio.write_pcm16_mono_wav(samples, out_wav, sample_rate=sample_rate)

    segments = [
        {"start": 0.0, "end": 1.0, "speaker": "SPEAKER_00", "km_text": "សួស្តី"},
        {"start": 1.0, "end": 2.0, "speaker": "SPEAKER_01", "km_text": "បាទ"},
        {
            "start": 2.0,
            "end": 3.0,
            "speaker": "SPEAKER_00",
            "voice": "km-KH-PisethNeural",
            "km_text": "អរគុណ",
        },
    ]

    report = tts.synthesize_segments(
        segments=segments,
        output_wav_path=tmp_path / "dubbed.wav",
        segments_dir=tmp_path / "segs",
        total_duration=3.0,
        voice="km-KH-SreymomNeural",
        speaker_voices={"SPEAKER_01": "km-KH-PisethNeural"},
        synthesizer_fn=fake_synth,
    )
    assert seen_voices == [
        "km-KH-SreymomNeural",
        "km-KH-PisethNeural",
        "km-KH-PisethNeural",
    ]
    assert [s["speaker"] for s in report["segments"]] == [
        "SPEAKER_00",
        "SPEAKER_01",
        "SPEAKER_00",
    ]


def test_m3_cli_all_handles_partial_backend_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    translated_json = tmp_path / "translated_km.json"
    translated_json.write_text(
        json.dumps(
            {
                "duration": 2.0,
                "segments": [{"start": 0.0, "end": 2.0, "km_text": "សួស្តី"}],
            }
        ),
        encoding="utf-8",
    )

    def fake_synthesize_segments(
        segments: list[dict[str, object]],
        output_wav_path: Path,
        segments_dir: Path,
        backend: str,
        **_kwargs: object,
    ) -> dict[str, object]:
        if backend == "gemini":
            raise RuntimeError("HTTP 429 rate limited")
        output_wav_path.parent.mkdir(parents=True, exist_ok=True)
        audio.write_pcm16_mono_wav(
            np.zeros(24000, dtype=np.int16), output_wav_path, sample_rate=24000
        )
        return {
            "backend": backend,
            "output_wav": str(output_wav_path),
            "segments_dir": str(segments_dir),
            "segment_count": len(segments),
            "duration": 1.0,
            "elapsed_sec": 0.1,
            "segments": [],
        }

    monkeypatch.setattr(m3_tts, "synthesize_segments", fake_synthesize_segments)

    code = m3_tts.main([str(translated_json), "--backend", "all"])
    assert code == 0

    captured = capsys.readouterr()
    assert "[edge] OK:" in captured.out
    assert "[gemini] FAILED: HTTP 429 rate limited" in captured.err


def test_synthesize_preview_and_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    out_wav = tmp_path / "preview.wav"

    def fake_synth(
        _text: str, wav_path: Path, sample_rate: int = 24000, **_kwargs: object
    ) -> Path:
        return audio.write_pcm16_mono_wav(
            np.full(sample_rate * 2, 250, dtype=np.int16),
            wav_path,
            sample_rate=sample_rate,
        )

    monkeypatch.setattr(tts, "get_tts_synthesizer", lambda _backend: fake_synth)

    code = preview_tts.main(
        [
            "--text",
            "សួស្តី ខ្មែរ",
            "-o",
            str(out_wav),
            "--slot-duration",
            "1.6",
            "--json",
        ]
    )
    assert code == 0
    assert out_wav.is_file()
    payload = json.loads(capsys.readouterr().out.strip())
    assert payload["tempo"] == pytest.approx(1.25, abs=0.02)
    assert 1.5 <= payload["final_tts_duration"] <= 1.7

    with pytest.raises(ValueError, match="cannot be empty"):
        tts.synthesize_preview("   ", out_wav, synthesizer_fn=fake_synth)


def test_synthesize_segments_fit_gaps_uses_trailing_silence(tmp_path: Path) -> None:
    def fake_synth(
        _text: str, out_wav: Path, sample_rate: int = 24000, **_kwargs: object
    ) -> Path:
        samples = np.full(int(sample_rate * 2.4), 500, dtype=np.int16)
        return audio.write_pcm16_mono_wav(samples, out_wav, sample_rate=sample_rate)

    segments = [
        {"start": 0.0, "end": 1.6, "km_text": "សួស្តី តើអ្នកសុខសប្បាយជាទេ"},
        {"start": 3.0, "end": 4.5, "km_text": "សុខសប្បាយ"},
    ]
    report = tts.synthesize_segments(
        segments=segments,
        output_wav_path=tmp_path / "dubbed_gaps.wav",
        segments_dir=tmp_path / "segs_gaps",
        total_duration=5.0,
        max_speed=1.35,
        fit_gaps=True,
        synthesizer_fn=fake_synth,
    )
    first = report["segments"][0]
    assert first["effective_slot"] > 1.6
    assert first["tempo"] <= 1.10
    assert first["overflow_sec"] == 0.0


def test_trim_wav_silence_and_edge_fades(tmp_path: Path) -> None:
    wav_path = tmp_path / "padded.wav"
    sr = 24000
    lead = np.zeros(sr // 2, dtype=np.int16)
    voice = np.full(sr // 2, 4000, dtype=np.int16)
    tail = np.zeros(sr // 2, dtype=np.int16)
    audio.write_pcm16_mono_wav(np.concatenate([lead, voice, tail]), wav_path, sample_rate=sr)

    audio.trim_wav_silence(wav_path, threshold_db=-48.0, pad_ms=25.0)
    trimmed_dur = audio.get_wav_duration(wav_path)
    assert 0.50 <= trimmed_dur <= 0.60

    timeline_wav = tmp_path / "faded_timeline.wav"
    audio.assemble_timeline_wav([(0.0, wav_path)], timeline_wav, total_duration=1.0, sample_rate=sr, fade_ms=12.0)
    samples = audio.load_pcm16_mono_wav(timeline_wav, expected_rate=sr)
    assert abs(samples[0]) < 0.005


def test_raised_cosine_fades_dc_removal_and_back_to_back_crossfade(tmp_path: Path) -> None:
    sr = 24000
    t = np.arange(sr // 2, dtype=np.float32) / sr
    # AC speech-like sine wave with a noticeable DC offset (+1500).
    biased = np.clip(
        np.rint(10000.0 * np.sin(2.0 * np.pi * 220.0 * t) + 1500.0), -32768, 32767
    ).astype(np.int16)
    seg_a = tmp_path / "a.wav"
    seg_b = tmp_path / "b.wav"
    audio.write_pcm16_mono_wav(biased, seg_a, sample_rate=sr)
    audio.write_pcm16_mono_wav(biased, seg_b, sample_rate=sr)

    # DC offset should be centered close to 0 after _apply_edge_fades.
    faded = audio._apply_edge_fades(biased, int(0.015 * sr))
    assert abs(float(np.mean(faded))) < 25.0
    assert faded[0] == 0 and faded[-1] == 0

    # Back-to-back segments (seg_b requested at 0.4s while seg_a ends at 0.5s)
    # should blend smoothly over a micro-crossfade without clipping or sudden jumps.
    out = tmp_path / "crossfade.wav"
    audio.assemble_timeline_wav(
        [(0.0, seg_a), (0.4, seg_b)], out, total_duration=1.1, sample_rate=sr, fade_ms=16.0
    )
    mixed = audio.load_pcm16_mono_wav(out, expected_rate=sr)
    assert float(np.max(np.abs(mixed))) <= 1.0
    # Max sample-to-sample jump across the seam stays smooth (no hard click).
    seam = mixed[sr // 2 - 400 : sr // 2 + 400]
    assert float(np.max(np.abs(np.diff(seam)))) < 0.08


def test_synthesize_segments_and_preview_pass_rate_and_pitch(tmp_path: Path) -> None:
    seen: list[tuple[int, int]] = []

    def fake_synth(
        _text: str,
        out_wav: Path,
        sample_rate: int = 24000,
        rate_pct: int = 0,
        pitch_hz: int = 0,
        **_kwargs: object,
    ) -> Path:
        seen.append((rate_pct, pitch_hz))
        return audio.write_pcm16_mono_wav(
            np.full(sample_rate, 600, dtype=np.int16), out_wav, sample_rate=sample_rate
        )

    assert tts._format_edge_delta(15, "%") == "+15%"
    assert tts._format_edge_delta(-6, "Hz") == "-6Hz"

    tts.synthesize_preview(
        "សួស្តី",
        tmp_path / "p.wav",
        rate_pct=15,
        pitch_hz=-4,
        synthesizer_fn=fake_synth,
    )
    tts.synthesize_segments(
        segments=[{"start": 0.0, "end": 1.2, "km_text": "សួស្តី", "rate": -10, "pitch": 6}],
        output_wav_path=tmp_path / "dub.wav",
        segments_dir=tmp_path / "segs",
        synthesizer_fn=fake_synth,
    )
    assert seen == [(20, 1), (-5, 11)]


def test_synthesize_segments_cache_hits_and_drift_protection(tmp_path: Path) -> None:
    synth_calls = 0
    seen_texts: list[str] = []

    def counting_synth(
        text: str, out_wav: Path, sample_rate: int = 24000, **_kwargs: object
    ) -> Path:
        nonlocal synth_calls
        synth_calls += 1
        seen_texts.append(text)
        samples = np.full(int(sample_rate * 2.0), 500, dtype=np.int16)
        return audio.write_pcm16_mono_wav(samples, out_wav, sample_rate=sample_rate)

    cache_dir = tmp_path / "cache"
    segments = [
        {"start": 0.0, "end": 1.0, "km_text": "ឆ្នាំ 2026"},
        {"start": 1.35, "end": 2.5, "km_text": "សួស្តី"},
    ]

    first = tts.synthesize_segments(
        segments=segments,
        output_wav_path=tmp_path / "dub1.wav",
        segments_dir=tmp_path / "segs1",
        max_speed=1.35,
        prevent_drift=True,
        cache_dir=cache_dir,
        synthesizer_fn=counting_synth,
    )
    assert synth_calls == 2
    assert "ពីរពាន់ម្ភៃប្រាំមួយ" in seen_texts[0]
    assert first["cache_hits"] == 0
    # First segment (2.0s raw) collides with next spoken start at 1.35s, so drift protection speeds it up (~1.53x)
    assert first["segments"][0]["tempo"] > 1.35
    assert first["max_drift_sec"] == pytest.approx(0.0, abs=0.05)

    second = tts.synthesize_segments(
        segments=segments,
        output_wav_path=tmp_path / "dub2.wav",
        segments_dir=tmp_path / "segs2",
        max_speed=1.35,
        prevent_drift=True,
        cache_dir=cache_dir,
        synthesizer_fn=counting_synth,
    )
    assert synth_calls == 2
    assert second["cache_hits"] == 2

    # Even a 1.75x overflow fits without cascading drift when prevent_drift=True
    tight = tts.synthesize_segments(
        segments=[
            {"start": 0.0, "end": 1.0, "km_text": "សួស្តីអ្នកទាំងអស់គ្នា"},
            {"start": 1.2, "end": 2.4, "km_text": "បន្ត"},
        ],
        output_wav_path=tmp_path / "dub_tight.wav",
        segments_dir=tmp_path / "segs_tight",
        max_speed=1.35,
        prevent_drift=True,
        synthesizer_fn=counting_synth,
    )
    assert tight["segments"][0]["tempo"] > 1.65
    assert tight["max_drift_sec"] == pytest.approx(0.0, abs=0.05)


def test_synthesize_edge_retries_and_falls_back_and_skips_punctuation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    edge_attempts = 0
    gemini_calls = 0

    async def failing_edge(*_args: object, **_kwargs: object) -> None:
        nonlocal edge_attempts
        edge_attempts += 1
        raise RuntimeError("close code 1006")

    def fake_gemini(text: str, out_wav: Path, sample_rate: int = 24000, **_kwargs: object) -> Path:
        nonlocal gemini_calls
        gemini_calls += 1
        return audio.write_pcm16_mono_wav(
            np.full(sample_rate // 2, 400, dtype=np.int16),
            out_wav,
            sample_rate=sample_rate,
        )

    monkeypatch.setattr(tts, "_edge_save_async", failing_edge)
    monkeypatch.setattr(tts, "_synthesize_gemini", fake_gemini)
    monkeypatch.setattr(tts, "_resolve_gemini_tts_config", lambda *_a, **_kw: {"keys": ["k"], "base_url": "", "model": ""})
    monkeypatch.setattr(tts.time, "sleep", lambda _s: None)

    out_wav = tmp_path / "fallback.wav"
    tts._synthesize_edge("សួស្តី", out_wav)
    assert edge_attempts == 3
    assert gemini_calls == 1
    assert out_wav.is_file()

    # Punctuation / emoji-only segment should produce brief silence without calling synth
    report = tts.synthesize_segments(
        segments=[{"start": 0.0, "end": 1.0, "km_text": "... 😀 ។"}],
        output_wav_path=tmp_path / "punct.wav",
        segments_dir=tmp_path / "punct_segs",
        synthesizer_fn=lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("should not call synth on unpronounceable text")
        ),
    )
    assert report["segment_count"] == 1
    assert report["segments"][0]["final_tts_duration"] == pytest.approx(0.2, abs=0.05)


def test_preview_segments_batch_cli_and_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    calls = 0

    def fake_synth(
        _text: str, wav_path: Path, sample_rate: int = 24000, **_kwargs: object
    ) -> Path:
        nonlocal calls
        calls += 1
        return audio.write_pcm16_mono_wav(
            np.full(sample_rate, 350, dtype=np.int16), wav_path, sample_rate=sample_rate
        )

    batch_file = tmp_path / "batch.json"
    batch_file.write_text(
        json.dumps(
            [
                {"index": 0, "text": "សួស្តី", "slot_duration": 0.8},
                {"index": 2, "text": "អរគុណ", "slot_duration": 1.2},
            ],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    cache_dir = tmp_path / "batch_cache"
    monkeypatch.setattr(tts, "get_tts_synthesizer", lambda _backend: fake_synth)
    monkeypatch.setattr(tts, "default_tts_cache_dir", lambda: cache_dir)

    assert preview_tts.main(["--batch-json", str(batch_file), "--json"]) == 0
    first_out = json.loads(capsys.readouterr().out)
    assert [row["index"] for row in first_out["items"]] == [0, 2]
    assert first_out["items"][0]["tempo"] == pytest.approx(1.25, abs=0.02)
    assert first_out["items"][1]["tempo"] == pytest.approx(1.0, abs=0.01)
    assert calls == 2

    # Second run hits cache immediately without invoking fake_synth
    assert preview_tts.main(["--batch-json", str(batch_file), "--json"]) == 0
    second_out = json.loads(capsys.readouterr().out)
    assert all(row["cached"] is True for row in second_out["items"])
    assert calls == 2


def test_m3_auto_assigns_edge_voices_from_speaker_genders(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen_voices: list[str] = []

    def fake_synth(
        _text: str,
        wav_path: Path,
        sample_rate: int = 24000,
        voice: str = "",
        **_kwargs: object,
    ) -> Path:
        seen_voices.append(voice)
        return audio.write_pcm16_mono_wav(
            np.full(sample_rate, 300, dtype=np.int16), wav_path, sample_rate=sample_rate
        )

    translated_json = tmp_path / "translated.json"
    translated_json.write_text(
        json.dumps(
            {
                "duration": 2.5,
                "speaker_genders": {"SPEAKER_00": "male", "SPEAKER_01": "female"},
                "segments": [
                    {"start": 0.0, "end": 1.0, "speaker": "SPEAKER_00", "km_text": "សួស្តី"},
                    {"start": 1.2, "end": 2.2, "speaker": "SPEAKER_01", "km_text": "អរគុណ"},
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr(tts, "get_tts_synthesizer", lambda _backend: fake_synth)
    reports = m3_tts.run_m3(
        translated_path=translated_json,
        output_wav_path=tmp_path / "dub.wav",
        segments_dir=tmp_path / "segs",
        backend="edge",
    )
    assert reports[0]["status"] == "ok"
    assert seen_voices == ["km-KH-PisethNeural", "km-KH-SreymomNeural"]

    # Explicit speaker_voices override takes precedence
    seen_voices.clear()
    m3_tts.run_m3(
        translated_path=translated_json,
        output_wav_path=tmp_path / "dub2.wav",
        segments_dir=tmp_path / "segs2",
        backend="edge",
        speaker_voices={"SPEAKER_00": "km-KH-SreymomNeural"},
    )
    assert seen_voices == ["km-KH-SreymomNeural", "km-KH-SreymomNeural"]


def test_synthesize_segments_differentiates_shared_edge_voices(
    tmp_path: Path,
) -> None:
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
        return audio.write_pcm16_mono_wav(
            np.full(sample_rate, 300, dtype=np.int16), wav_path, sample_rate=sample_rate
        )

    segments = [
        {"start": 0.0, "end": 1.2, "speaker": "SPEAKER_00", "km_text": "សួស្តី"},
        {"start": 1.3, "end": 2.5, "speaker": "SPEAKER_01", "km_text": "បាទ"},
        {"start": 2.6, "end": 3.8, "speaker": "SPEAKER_02", "km_text": "អរគុណ"},
        {
            "start": 3.9,
            "end": 5.0,
            "speaker": "SPEAKER_02",
            "km_text": "ជម្រាបលា",
            "pitch": -12,
            "rate": 5,
        },
    ]
    tts.synthesize_segments(
        segments=segments,
        output_wav_path=tmp_path / "dub_3spk.wav",
        segments_dir=tmp_path / "segs_3spk",
        backend="edge",
        voice="km-KH-SreymomNeural",
        speaker_voices={
            "SPEAKER_00": "km-KH-PisethNeural",
            "SPEAKER_01": "km-KH-SreymomNeural",
            "SPEAKER_02": "km-KH-PisethNeural",
        },
        synthesizer_fn=fake_synth,
    )
    # SPEAKER_00 & SPEAKER_02 share Piseth -> SPEAKER_02 gets distinct auto prosody unless manually overridden
    # Base Edge Khmer voices include the natural (+5Hz, +5%) tuning lift.
    assert seen == [
        ("km-KH-PisethNeural", 5, 5),
        ("km-KH-SreymomNeural", 5, 5),
        ("km-KH-PisethNeural", 14, 9),
        ("km-KH-PisethNeural", -7, 10),
    ]


def test_edge_voice_presets_resolve_base_voice_and_prosody(tmp_path: Path) -> None:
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
        return audio.write_pcm16_mono_wav(
            np.full(sample_rate, 300, dtype=np.int16), wav_path, sample_rate=sample_rate
        )

    assert tts.resolve_edge_voice_preset("km-KH-PisethNeural:energetic") == (
        "km-KH-PisethNeural",
        10,
        5,
    )
    assert tts.resolve_edge_voice_preset(
        "km-KH-SreymomNeural:bright", pitch_hz=3, rate_pct=-2
    ) == ("km-KH-SreymomNeural", 13, 2)

    segments = [
        {
            "start": 0.0,
            "end": 1.2,
            "speaker": "SPEAKER_00",
            "km_text": "សួស្តី",
        },
        {
            "start": 1.3,
            "end": 2.5,
            "speaker": "SPEAKER_01",
            "km_text": "បាទ",
            "pitch": 2,
            "rate": -1,
        },
    ]
    tts.synthesize_segments(
        segments=segments,
        output_wav_path=tmp_path / "dub_presets.wav",
        segments_dir=tmp_path / "segs_presets",
        backend="edge",
        voice="km-KH-SreymomNeural:bright",
        speaker_voices={"SPEAKER_01": "km-KH-PisethNeural:energetic"},
        synthesizer_fn=fake_synth,
    )
    assert seen == [
        ("km-KH-SreymomNeural", 10, 4),
        ("km-KH-PisethNeural", 12, 4),
    ]


def test_all_edge_voice_presets_are_distinct_and_natural() -> None:
    presets = tts.EDGE_VOICE_PRESETS
    assert set(presets) == {
        "km-KH-SreymomNeural:bright",
        "km-KH-PisethNeural:energetic",
    }
    assert len(set(presets.values())) == len(presets)

    for virtual_id, (base_voice, pitch_hz, rate_pct) in presets.items():
        assert virtual_id.startswith(f"{base_voice}:")
        assert base_voice in {"km-KH-SreymomNeural", "km-KH-PisethNeural"}
        # Stay inside mild, natural-sounding Edge TTS bounds.
        assert -12 <= pitch_hz <= 12, virtual_id
        assert -8 <= rate_pct <= 8, virtual_id
        assert tts.resolve_edge_voice_preset(virtual_id) == (
            base_voice,
            pitch_hz,
            rate_pct,
        )
        # Deltas must be valid signed strings accepted by edge-tts.
        assert tts._format_edge_delta(pitch_hz, "Hz") == f"{pitch_hz:+d}Hz"
        assert tts._format_edge_delta(rate_pct, "%") == f"{rate_pct:+d}%"

    # Retired preset IDs still resolve cleanly to tuned base voices for older saved sessions.
    assert tts.resolve_edge_voice_preset("km-KH-PisethNeural:narrator") == (
        "km-KH-PisethNeural",
        5,
        5,
    )
    assert tts.resolve_edge_voice_preset("km-KH-SreymomNeural:soft") == (
        "km-KH-SreymomNeural",
        5,
        5,
    )
    assert tts.resolve_edge_voice_preset("km-KH-PisethNeural:deep") == (
        "km-KH-PisethNeural",
        5,
        5,
    )
    assert tts.resolve_edge_voice_preset("km-KH-SreymomNeural:cheerful") == (
        "km-KH-SreymomNeural",
        10,
        4,
    )

    # Plain base Khmer voices apply natural (+5Hz, +5%) tuning on top of explicit offsets.
    assert tts.resolve_edge_voice_preset("km-KH-PisethNeural", 3, -2) == (
        "km-KH-PisethNeural",
        8,
        3,
    )
    # Non-Khmer / unknown Edge voice IDs pass through untouched.
    assert tts.resolve_edge_voice_preset("en-US-AriaNeural", 3, -2) == (
        "en-US-AriaNeural",
        3,
        -2,
    )


def test_edge_raw_cache_persists_partial_batch_and_skips_refetch_on_resume_or_refit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache_dir = tmp_path / "tts_cache"
    downloaded_texts: list[str] = []
    fail_third = True

    async def fake_edge_save(
        text: str,
        _voice: str,
        out_mp3: Path,
        rate_pct: int = 0,
        pitch_hz: int = 0,
    ) -> None:
        downloaded_texts.append(text)
        if fail_third and text == "អរគុណ":
            raise RuntimeError("simulated interruption on 3rd line")
        out_mp3.write_bytes(b"fake-mp3-data")

    def fake_convert(
        _src_audio: Path,
        out_wav: Path,
        sample_rate: int = 24000,
        tempo: float = 1.0,
    ) -> Path:
        dur_samples = max(1200, int(round((sample_rate * 1.4) / max(tempo, 0.5))))
        return audio.write_pcm16_mono_wav(
            np.full(dur_samples, 400, dtype=np.int16),
            out_wav,
            sample_rate=sample_rate,
        )

    monkeypatch.setattr(tts, "_edge_save_async", fake_edge_save)
    monkeypatch.setattr(tts, "convert_to_wav", fake_convert)

    segments = [
        {"start": 0.0, "end": 1.0, "km_text": "សួស្តី"},
        {"start": 1.5, "end": 2.5, "km_text": "បាទ"},
        {"start": 3.0, "end": 4.0, "km_text": "អរគុណ"},
        {"start": 4.5, "end": 5.5, "km_text": "សួស្តី"},
    ]

    # Run partial prefetch directly (3 unique lines -> 2 succeed, 3rd fails mid-batch)
    prefetch_tmp = tmp_path / "prefetch_tmp"
    prefetch_tmp.mkdir(parents=True, exist_ok=True)
    jobs = [
        (
            idx,
            seg["km_text"],
            tts.DEFAULT_EDGE_VOICE,
            0,
            0,
            tts._build_raw_cache_path(
                cache_dir,
                seg["km_text"],
                "edge",
                tts.DEFAULT_EDGE_VOICE,
                0,
                0,
                24000,
            ),
        )
        for idx, seg in enumerate(segments)
    ]
    result_map = tts._prefetch_edge_raw_wavs(jobs, prefetch_tmp, 24000)

    # First, second, and duplicate fourth line point to persisted raw WAVs; failed 3rd is absent.
    assert sorted(result_map.keys()) == [0, 1, 3]
    raw_files = list((cache_dir / "raw").glob("*.wav"))
    assert len(raw_files) == 2
    assert not list((cache_dir / "raw").glob("*.part.wav"))
    assert downloaded_texts.count("សួស្តី") == 1  # deduplicated within batch

    # Resume full synthesize_segments: lines 0, 1, 3 skip Edge download completely; only "អរគុណ" downloads.
    downloaded_texts.clear()
    fail_third = False
    report = tts.synthesize_segments(
        segments=segments,
        output_wav_path=tmp_path / "dub_resumed.wav",
        segments_dir=tmp_path / "segs_resumed",
        total_duration=6.0,
        backend="edge",
        max_speed=1.35,
        fit_gaps=False,
        cache_dir=cache_dir,
    )
    assert report["segment_count"] == 4
    assert downloaded_texts == ["អរគុណ"]
    assert len(list((cache_dir / "raw").glob("*.wav"))) == 3

    # Changing fit_gaps/max_speed misses fitted cache, yet uses raw cache with ZERO Edge calls.
    downloaded_texts.clear()
    refit_report = tts.synthesize_segments(
        segments=segments,
        output_wav_path=tmp_path / "dub_refit.wav",
        segments_dir=tmp_path / "segs_refit",
        total_duration=6.0,
        backend="edge",
        max_speed=1.20,
        fit_gaps=True,
        cache_dir=cache_dir,
    )
    assert refit_report["segment_count"] == 4
    assert downloaded_texts == []


def test_compress_internal_silences_fits_slot_with_lower_tempo(tmp_path: Path) -> None:
    sr = 24000
    t = np.arange(int(sr * 0.65), dtype=np.float32) / sr
    tone = np.clip(np.rint(12000.0 * np.sin(2.0 * np.pi * 220.0 * t)), -32768, 32767).astype(np.int16)
    pause = np.zeros(int(sr * 0.50), dtype=np.int16)
    # 0.65s speech + 0.50s pause + 0.65s speech = 1.80s total
    clip_with_pause = np.concatenate([tone, pause, tone])

    def paused_synth(
        _text: str, out_wav: Path, sample_rate: int = 24000, **_kwargs: object
    ) -> Path:
        return audio.write_pcm16_mono_wav(clip_with_pause, out_wav, sample_rate=sample_rate)

    # Slot is 1.40s: compressing internal 0.50s pause down to ~0.10s fits without heavy atempo!
    report = tts.synthesize_segments(
        segments=[{"start": 0.0, "end": 1.40, "km_text": "សួស្តី។ សុខសប្បាយទេ"}],
        output_wav_path=tmp_path / "dub_pause.wav",
        segments_dir=tmp_path / "segs_pause",
        total_duration=2.0,
        max_speed=1.35,
        synthesizer_fn=paused_synth,
    )
    seg = report["segments"][0]
    # Without pause compression, 1.80s -> 1.40s would need ~1.29x tempo; with compression it stays ~1.0x
    assert seg["tempo"] <= 1.06
    assert seg["final_tts_duration"] <= 1.45


def test_khmer_tts_normalization_strips_cjk_brackets_and_repeated_punct() -> None:
    from pipeline.khmer_text import normalize_khmer_tts_text

    assert normalize_khmer_tts_text("【សួស្តី】 មានរឿងអី???") == "សួស្តី មានរឿងអី?"
    assert normalize_khmer_tts_text("«ល្អណាស់»!!!") == "ល្អណាស់!"


def test_rubberband_tempo_filter_preserves_formants_when_available() -> None:
    expr = audio._build_tempo_filter(1.25)
    if audio._has_rubberband_filter():
        assert "rubberband=tempo=1.2500" in expr
        assert "formant=preserved" in expr
    else:
        assert "atempo=1.2500" in expr


def test_edge_voice_preset_clamps_stacked_pitch_and_rate() -> None:
    # Preset (+10Hz, +4%) + shared speaker offset (+16Hz, +6%) should clamp pitch to +16Hz.
    assert tts.resolve_edge_voice_preset(
        "km-KH-SreymomNeural:bright", pitch_hz=16, rate_pct=6
    ) == ("km-KH-SreymomNeural", 16, 10)
    assert tts.resolve_edge_voice_preset(
        "km-KH-PisethNeural:energetic", pitch_hz=0, rate_pct=50
    ) == ("km-KH-PisethNeural", 10, 50)
    assert tts.resolve_edge_voice_preset(
        "km-KH-PisethNeural", pitch_hz=-30, rate_pct=-40
    ) == ("km-KH-PisethNeural", -16, -25)


def test_edge_adaptive_rate_and_atempo_do_not_stack_into_garbled_speed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recorded_tempos: list[float] = []
    recorded_rates: list[int] = []

    async def fake_edge_save(
        _text: str,
        _voice: str,
        out_mp3: Path,
        rate_pct: int = 0,
        pitch_hz: int = 0,
    ) -> None:
        recorded_rates.append(rate_pct)
        # Encode rate inside the mock file so _decode_audio_to_wav_fast produces shorter audio when faster.
        out_mp3.write_text(str(rate_pct), encoding="utf-8")

    def fake_decode(src_audio: Path, out_wav: Path, sample_rate: int) -> Path:
        rate_pct = int(src_audio.read_text(encoding="utf-8"))
        # 2.8s base clip sped up natively by (1 + rate_pct / 100)
        dur = 2.8 / max(0.5, 1.0 + rate_pct / 100.0)
        samples = np.full(int(round(sample_rate * dur)), 600, dtype=np.int16)
        return audio.write_pcm16_mono_wav(samples, out_wav, sample_rate=sample_rate)

    orig_convert = audio.convert_to_wav

    def spy_convert(
        src_audio: Path,
        out_wav: Path,
        sample_rate: int = 24000,
        tempo: float = 1.0,
    ) -> Path:
        recorded_tempos.append(tempo)
        return orig_convert(src_audio, out_wav, sample_rate=sample_rate, tempo=tempo)

    monkeypatch.setattr(tts, "_edge_save_async", fake_edge_save)
    monkeypatch.setattr(tts, "_decode_audio_to_wav_fast", fake_decode)
    monkeypatch.setattr(tts, "convert_to_wav", spy_convert)
    monkeypatch.setattr(tts.time, "sleep", lambda _s: None)

    # 2.8s raw speech forced into a very tight 0.8s slot with another line right after.
    report = tts.synthesize_segments(
        segments=[
            {"start": 0.0, "end": 0.8, "km_text": "សួស្តីអ្នកទាំងអស់គ្នាថ្ងៃនេះសុខសប្បាយជាទេ"},
            {"start": 0.85, "end": 2.0, "km_text": "បាទ"},
        ],
        output_wav_path=tmp_path / "dub_stacked.wav",
        segments_dir=tmp_path / "segs_stacked",
        total_duration=2.5,
        backend="edge",
        max_speed=1.35,
        prevent_drift=True,
    )
    first = report["segments"][0]
    # Native Edge fast re-synth fired (+45%), and FFmpeg tempo stayed bounded (~1.35x, NOT 1.85x!).
    assert any(r >= 40 for r in recorded_rates)
    assert recorded_tempos and max(recorded_tempos) <= 1.40
    # True combined tempo is reported and capped at <= 1.96x (never ~2.7x garbled speech).
    assert 1.50 <= first["tempo"] <= 1.96


def test_stage_cue_only_segment_produces_silence_without_calling_edge(
    tmp_path: Path,
) -> None:
    report = tts.synthesize_segments(
        segments=[{"start": 0.0, "end": 1.0, "km_text": "[music] (laughs)"}],
        output_wav_path=tmp_path / "cue.wav",
        segments_dir=tmp_path / "cue_segs",
        synthesizer_fn=lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("should not synthesize non-spoken subtitle cue")
        ),
    )
    assert report["segment_count"] == 1
    assert report["segments"][0]["final_tts_duration"] == pytest.approx(0.2, abs=0.05)


def test_edge_base_voice_tuning_applied_once_never_doubled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[str, int, int]] = []

    async def fake_edge_save(
        _text: str,
        voice: str,
        out_mp3: Path,
        rate_pct: int = 0,
        pitch_hz: int = 0,
    ) -> None:
        calls.append((voice, pitch_hz, rate_pct))
        out_mp3.write_bytes(b"ok")

    def fake_decode(_src: Path, out_wav: Path, sample_rate: int) -> Path:
        return audio.write_pcm16_mono_wav(
            np.full(sample_rate // 2, 500, dtype=np.int16),
            out_wav,
            sample_rate=sample_rate,
        )

    monkeypatch.setattr(tts, "_edge_save_async", fake_edge_save)
    monkeypatch.setattr(tts, "_decode_audio_to_wav_fast", fake_decode)
    monkeypatch.setattr(tts.time, "sleep", lambda _s: None)

    tts.synthesize_preview(
        "សួស្តី",
        tmp_path / "preview_sreymom.wav",
        backend="edge",
        voice="km-KH-SreymomNeural",
        cache_dir=tmp_path / "cache",
    )
    tts.synthesize_preview(
        "សួស្តី",
        tmp_path / "preview_piseth.wav",
        backend="edge",
        voice="km-KH-PisethNeural",
        cache_dir=tmp_path / "cache",
    )
    tts.synthesize_preview(
        "សួស្តី",
        tmp_path / "preview_bright.wav",
        backend="edge",
        voice="km-KH-SreymomNeural:bright",
        cache_dir=tmp_path / "cache",
    )
    assert calls == [
        ("km-KH-SreymomNeural", 5, 5),
        ("km-KH-PisethNeural", 5, 5),
        ("km-KH-SreymomNeural", 10, 4),
    ]


def test_edge_emotion_presets_apply_in_render_and_preview(tmp_path: Path) -> None:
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
        t = np.arange(sample_rate // 2, dtype=np.float32) / sample_rate
        tone = (np.sin(2.0 * np.pi * 240.0 * t) * 8000.0).astype(np.int16)
        return audio.write_pcm16_mono_wav(tone, wav_path, sample_rate=sample_rate)

    # Render with explicit emotion presets on Edge TTS
    report = tts.synthesize_segments(
        segments=[
            {"start": 0.0, "end": 1.2, "km_text": "ឈប់ភ្លាម!", "emotion": "angry"},
            {"start": 1.5, "end": 2.8, "km_text": "សូមស្ងាត់", "emotion": "whisper"},
        ],
        output_wav_path=tmp_path / "dub_emo.wav",
        segments_dir=tmp_path / "segs_emo",
        total_duration=3.0,
        backend="edge",
        voice="km-KH-PisethNeural",
        synthesizer_fn=fake_synth,
    )
    # Base (+5Hz, +5%) + angry (+3Hz, +10%) = (+8Hz, +15%); + whisper (-2Hz, -8%) = (+3Hz, -3%)
    assert seen == [
        ("km-KH-PisethNeural", 8, 15),
        ("km-KH-PisethNeural", 3, -3),
    ]
    assert report["segments"][0]["emotion"] == "angry"
    assert report["segments"][0]["gain_db"] > 0.0
    assert report["segments"][1]["emotion"] == "whisper"
    assert report["segments"][1]["gain_db"] < -3.0

    # Preview with explicit emotion runs tone filter + gain + studio polish cleanly
    seen.clear()
    prev_wav = tmp_path / "preview_whisper.wav"
    prev = tts.synthesize_preview(
        "សូមស្ងាត់",
        prev_wav,
        backend="edge",
        voice="km-KH-SreymomNeural",
        emotion="whisper",
        synthesizer_fn=fake_synth,
    )
    assert seen == [("km-KH-SreymomNeural", 3, -3)]
    assert prev["emotion"] == "whisper"
    assert prev_wav.is_file() and prev_wav.stat().st_size > 44
