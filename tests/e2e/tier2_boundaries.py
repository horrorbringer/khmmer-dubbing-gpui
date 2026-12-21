"""Tier 2 E2E tests: Boundary, error-path, and corner cases (>= 40 tests, >= 5 per feature F1-F8)."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path
from typing import Any, Callable

from tests.e2e.helpers import (
    DEMO_SPEECH_MP4,
    TWO_SPEAKERS_MP4,
    TestResult,
    assert_audio_non_silent,
    assert_transcript_schema,
    assert_valid_mp4,
    assert_valid_wav,
    can_reach_network,
    has_vocal_model,
    make_silent_video,
    make_tone_video,
    make_tone_wav,
    make_zero_audio_video,
    run_cli,
    run_test_case,
)


def _write_km_json(
    path: Path,
    video_path: Path,
    segments: list[dict[str, Any]],
    duration: float = 3.0,
) -> Path:
    path.write_text(
        json.dumps(
            {
                "source_video": str(video_path),
                "source_language": "en",
                "target_language": "km",
                "duration": duration,
                "translator_backend": "nllb",
                "segments": segments,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return path


def _write_transcript_json(
    path: Path,
    video_path: Path,
    segments: list[dict[str, Any]],
    language: str | None = "en",
    duration: float = 3.0,
) -> Path:
    path.write_text(
        json.dumps(
            {
                "source_video": str(video_path),
                "language": language,
                "duration": duration,
                "segments": segments,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return path


# ---------------------------------------------------------------------------
# F1: CLI & Mode Boundaries
# ---------------------------------------------------------------------------

def _t2_f1_01(d: Path) -> tuple[str, dict[str, Any]]:
    res = run_cli("pipeline.run_all", [str(d / "does_not_exist.mp4")], tmp_dir=d)
    assert res.returncode == 1, f"Expected exit 1, got {res.returncode}"
    assert "Input video not found" in res.stderr
    return "Exit 1 on missing input video", {}


def _t2_f1_02(d: Path) -> tuple[str, dict[str, Any]]:
    res = run_cli("pipeline.run_all", [str(DEMO_SPEECH_MP4), "--mode", "render"], tmp_dir=d)
    assert res.returncode == 1, f"Expected exit 1, got {res.returncode}"
    assert "--translated-json is required" in res.stderr
    return "Exit 1 when --mode render lacks --translated-json", {}


def _t2_f1_03(d: Path) -> tuple[str, dict[str, Any]]:
    res = run_cli(
        "pipeline.run_all",
        [str(DEMO_SPEECH_MP4), "--mode", "render", "--translated-json", str(d / "missing.json")],
        tmp_dir=d,
    )
    assert res.returncode == 1, f"Expected exit 1, got {res.returncode}"
    assert "Translated JSON file not found" in res.stderr
    return "Exit 1 on missing --translated-json file", {}


def _t2_f1_04(d: Path) -> tuple[str, dict[str, Any]]:
    res = run_cli("pipeline.run_all", [str(DEMO_SPEECH_MP4), "--mode", "bogus"], tmp_dir=d)
    assert res.returncode == 2, f"Expected argparse exit 2, got {res.returncode}"
    return "Argparse exit 2 on invalid --mode", {}


def _t2_f1_05(d: Path) -> tuple[str, dict[str, Any]]:
    no_aud = make_zero_audio_video(d / "no_audio.mp4", duration=2.0)
    res = run_cli(
        "pipeline.run_all",
        [str(no_aud), "-o", str(d / "out.mp4"), "--asr-model", "small", "--tts-backend", "mms"],
        tmp_dir=d,
    )
    assert res.returncode == 1, f"Expected exit 1 on zero-audio full run, got {res.returncode}"
    assert "FFmpeg failed" in res.stderr or "Error:" in res.stderr
    return "Zero-audio video rejected cleanly in full mode", {}


def _t2_f1_06(d: Path) -> tuple[str, dict[str, Any]]:
    bad_sub = d / "bad.txt"
    bad_sub.write_text("not a subtitle", encoding="utf-8")
    res = run_cli(
        "pipeline.run_all",
        [str(DEMO_SPEECH_MP4), "-o", str(d / "out.mp4"), "--subtitle-input", str(bad_sub)],
        tmp_dir=d,
    )
    assert res.returncode == 1, f"Expected exit 1, got {res.returncode}"
    assert "Unsupported subtitle extension" in res.stderr
    return "Rejected unsupported --subtitle-input extension", {}


# ---------------------------------------------------------------------------
# F2: ASR Boundaries
# ---------------------------------------------------------------------------

def _t2_f2_01(d: Path) -> tuple[str, dict[str, Any]]:
    silent = make_silent_video(d / "silent.mp4", duration=3.0)
    t_json = d / "silent_t.json"
    res = run_cli("pipeline.m1_transcribe", [str(silent), "-o", str(t_json), "--model", "small", "--language", "en"], tmp_dir=d)
    assert res.returncode == 0, f"m1 silent failed: {res.stderr}"
    data = assert_transcript_schema(t_json, require_non_empty=False)
    assert data["segments"] == [], f"Expected empty segments for silent video, got {data['segments']}"
    return "Silent video produced valid empty transcript", {}


def _t2_f2_02(d: Path) -> tuple[str, dict[str, Any]]:
    short = make_tone_video(d / "short.mp4", duration=0.3, freq=440)
    t_json = d / "short_t.json"
    res = run_cli("pipeline.m1_transcribe", [str(short), "-o", str(t_json), "--model", "small", "--language", "en"], tmp_dir=d)
    assert res.returncode == 0, f"m1 0.3s clip failed: {res.stderr}"
    data = assert_transcript_schema(t_json, require_non_empty=False)
    assert 0.1 <= float(data["duration"]) <= 0.6
    return f"Ultra-short 0.3s clip duration={data['duration']}s", {}


def _t2_f2_03(d: Path) -> tuple[str, dict[str, Any]]:
    res = run_cli("pipeline.m1_transcribe", [str(DEMO_SPEECH_MP4), "--asr-backend", "invalid"], tmp_dir=d)
    assert res.returncode == 2, f"Expected argparse exit 2, got {res.returncode}"
    return "Argparse exit 2 on invalid --asr-backend", {}


def _t2_f2_04(d: Path) -> tuple[str, dict[str, Any]]:
    res = run_cli(
        "pipeline.m1_transcribe",
        [str(DEMO_SPEECH_MP4), "-o", str(d / "t.json"), "--asr-backend", "groq"],
        tmp_dir=d,
        env_overrides={"GROQ_API_KEY": "", "KHMER_DUB_ASR_API_KEY": ""},
    )
    assert res.returncode == 1, f"Expected exit 1 without Groq key, got {res.returncode}"
    assert "Groq ASR requires an API key" in res.stderr
    return "Missing Groq API key failed cleanly", {}


def _t2_f2_05(d: Path) -> tuple[str, dict[str, Any]]:
    res = run_cli("pipeline.m1_transcribe", [str(d / "missing.mp4")], tmp_dir=d)
    assert res.returncode == 1, f"Expected exit 1, got {res.returncode}"
    assert "Input video not found" in res.stderr
    return "Missing video failed cleanly in m1_transcribe", {}


# ---------------------------------------------------------------------------
# F3: Diarization & Speaker Voice Boundaries
# ---------------------------------------------------------------------------

def _t2_f3_01(d: Path) -> tuple[str, dict[str, Any]]:
    silent = make_silent_video(d / "silent.mp4", duration=3.0)
    t_json = d / "t.json"
    res = run_cli("pipeline.m1_transcribe", [str(silent), "-o", str(t_json), "--model", "small", "--language", "en", "--diarize"], tmp_dir=d)
    assert res.returncode == 0, f"m1 diarize silent failed: {res.stderr}"
    data = assert_transcript_schema(t_json, require_non_empty=False, expect_diarized=True)
    assert data["segments"] == []
    return "Diarize on silent video exited 0 with []", {}


def _t2_f3_02(d: Path) -> tuple[str, dict[str, Any]]:
    t_json = d / "t1spk.json"
    res = run_cli(
        "pipeline.m1_transcribe",
        [str(TWO_SPEAKERS_MP4), "-o", str(t_json), "--model", "small", "--language", "en", "--diarize", "--num-speakers", "1"],
        tmp_dir=d,
    )
    assert res.returncode == 0, f"m1 num-speakers=1 failed: {res.stderr}"
    data = assert_transcript_schema(t_json, require_non_empty=True, expect_diarized=True)
    speakers = {s["speaker"] for s in data["segments"]}
    assert len(speakers) <= 1, f"Expected <= 1 speaker with --num-speakers 1, got {speakers}"
    return f"Speaker cap 1 respected: {speakers}", {}


def _t2_f3_03(d: Path) -> tuple[str, dict[str, Any]]:
    res = run_cli("pipeline.run_all", [str(DEMO_SPEECH_MP4), "--speaker-voices", "{bad"], tmp_dir=d)
    assert res.returncode == 1, f"Expected exit 1, got {res.returncode}"
    return "Malformed --speaker-voices JSON rejected", {}


def _t2_f3_04(d: Path) -> tuple[str, dict[str, Any]]:
    res = run_cli("pipeline.run_all", [str(DEMO_SPEECH_MP4), "--speaker-voices", '["SPEAKER_00"]'], tmp_dir=d)
    assert res.returncode == 1, f"Expected exit 1, got {res.returncode}"
    assert "--speaker-voices must be a JSON object" in res.stderr
    return "Non-dict --speaker-voices JSON rejected", {}


def _t2_f3_05(d: Path) -> tuple[str, dict[str, Any]]:
    km_json = _write_km_json(
        d / "km.json",
        TWO_SPEAKERS_MP4,
        [
            {"start": 0.0, "end": 2.0, "speaker": "SPEAKER_00", "source_text": "One", "km_text": "មួយ។"},
            {"start": 2.5, "end": 4.5, "speaker": "SPEAKER_01", "source_text": "Two", "km_text": "ពីរ។"},
        ],
        duration=5.0,
    )
    out_wav = d / "dub.wav"
    res = run_cli(
        "pipeline.m3_tts",
        [str(km_json), "-o", str(out_wav), "--backend", "mms", "--speaker-voices", '{"SPEAKER_99":"km-KH-PisethNeural"}'],
        tmp_dir=d,
    )
    assert res.returncode == 0, f"m3 fallback failed: {res.stderr}"
    assert_valid_wav(out_wav, expected_rate=24000, expected_channels=1, require_non_silent=True)
    return "Unmatched speaker key cleanly fell back to default voice", {}


# ---------------------------------------------------------------------------
# F4: Translation Boundaries
# ---------------------------------------------------------------------------

def _t2_f4_01(d: Path) -> tuple[str, dict[str, Any]]:
    t_json = _write_transcript_json(d / "empty_t.json", DEMO_SPEECH_MP4, [], language="en", duration=3.0)
    km_json = d / "empty_km.json"
    res = run_cli("pipeline.m2_translate", [str(t_json), "-o", str(km_json), "--source-lang", "en", "--backend", "nllb"], tmp_dir=d)
    assert res.returncode == 0, f"m2 empty segments failed: {res.stderr}"
    data = json.loads(km_json.read_text(encoding="utf-8"))
    assert data["segments"] == []
    return "Empty segments translated to []", {}


def _t2_f4_02(d: Path) -> tuple[str, dict[str, Any]]:
    t_json = _write_transcript_json(
        d / "ws_t.json",
        DEMO_SPEECH_MP4,
        [{"start": 0.0, "end": 1.0, "speaker": "SPEAKER_00", "text": "   "}],
        language="en",
        duration=1.5,
    )
    km_json = d / "ws_km.json"
    res = run_cli("pipeline.m2_translate", [str(t_json), "-o", str(km_json), "--source-lang", "en", "--backend", "nllb"], tmp_dir=d)
    assert res.returncode == 0, f"m2 whitespace failed: {res.stderr}"
    data = json.loads(km_json.read_text(encoding="utf-8"))
    assert len(data["segments"]) == 1
    assert data["segments"][0]["km_text"] == ""
    return "Whitespace-only segment yielded empty km_text", {}


def _t2_f4_03(d: Path) -> tuple[str, dict[str, Any]]:
    t_json = _write_transcript_json(
        d / "null_lang.json",
        DEMO_SPEECH_MP4,
        [{"start": 0.0, "end": 1.0, "speaker": "SPEAKER_00", "text": "Hello"}],
        language=None,
        duration=1.5,
    )
    res = run_cli("pipeline.m2_translate", [str(t_json), "-o", str(d / "km.json"), "--backend", "nllb"], tmp_dir=d)
    assert res.returncode == 1, f"Expected exit 1 for auto language on nllb, got {res.returncode}"
    assert "NLLB backend requires an explicit source language" in res.stderr
    return "NLLB rejected auto/null source language", {}


def _t2_f4_04(d: Path) -> tuple[str, dict[str, Any]]:
    t_json = _write_transcript_json(
        d / "zz.json",
        DEMO_SPEECH_MP4,
        [{"start": 0.0, "end": 1.0, "speaker": "SPEAKER_00", "text": "Hello"}],
        language="zz",
        duration=1.5,
    )
    res = run_cli("pipeline.m2_translate", [str(t_json), "-o", str(d / "km.json"), "--backend", "nllb", "--source-lang", "zz"], tmp_dir=d)
    assert res.returncode == 1, f"Expected exit 1 for unknown lang 'zz', got {res.returncode}"
    assert "Unknown short language code" in res.stderr
    return "NLLB rejected unknown language code 'zz'", {}


def _t2_f4_05(d: Path) -> tuple[str, dict[str, Any]]:
    t_json = _write_transcript_json(
        d / "t.json",
        DEMO_SPEECH_MP4,
        [{"start": 0.0, "end": 1.0, "speaker": "SPEAKER_00", "text": "Hello"}],
        language="en",
        duration=1.5,
    )
    r1 = run_cli("pipeline.m2_translate", [str(t_json), "-o", str(d / "k1.json"), "--source-lang", "en", "--glossary", "[1]"], tmp_dir=d)
    assert r1.returncode == 1, f"Expected exit 1 on non-dict glossary, got {r1.returncode}"

    r2 = run_cli(
        "pipeline.m2_translate",
        [str(t_json), "-o", str(d / "k2.json"), "--source-lang", "en", "--backend", "llm"],
        tmp_dir=d,
        env_overrides={"GEMINI_API_KEY": "", "KHMER_DUB_LLM_API_KEY": "", "KHMER_DUB_LLM_CONFIG": ""},
    )
    assert r2.returncode == 1, f"Expected exit 1 on llm without API key, got {r2.returncode}"
    return "Rejected non-dict glossary and missing LLM API key", {}


# ---------------------------------------------------------------------------
# F5: TTS & Tempo Boundaries
# ---------------------------------------------------------------------------

def _t2_f5_01(d: Path) -> tuple[str, dict[str, Any]]:
    km_json = _write_km_json(d / "empty_km.json", DEMO_SPEECH_MP4, [], duration=2.0)
    out_wav = d / "empty.wav"
    res = run_cli("pipeline.m3_tts", [str(km_json), "-o", str(out_wav), "--backend", "mms"], tmp_dir=d)
    assert res.returncode == 0, f"m3 empty failed: {res.stderr}"
    info = assert_valid_wav(out_wav, expected_rate=24000, expected_channels=1, min_duration=1.9)
    assert info["peak"] == 0, f"Expected silent WAV for empty segments, got peak={info['peak']}"
    return f"Empty segments produced {info['duration']}s silent 24kHz WAV", {}


def _t2_f5_02(d: Path) -> tuple[str, dict[str, Any]]:
    km_json = _write_km_json(
        d / "punct_km.json",
        DEMO_SPEECH_MP4,
        [
            {"start": 0.0, "end": 1.0, "speaker": "SPEAKER_00", "source_text": "...", "km_text": "..."},
            {"start": 1.2, "end": 2.2, "speaker": "SPEAKER_00", "source_text": "fire", "km_text": "🔥🔥"},
        ],
        duration=2.5,
    )
    segs_dir = d / "segs"
    out_wav = d / "punct.wav"
    res = run_cli("pipeline.m3_tts", [str(km_json), "-o", str(out_wav), "--segments-dir", str(segs_dir), "--backend", "mms"], tmp_dir=d)
    assert res.returncode == 0, f"m3 punct failed: {res.stderr}"
    assert_valid_wav(out_wav, expected_rate=24000, expected_channels=1, min_duration=2.4)
    s0 = assert_valid_wav(segs_dir / "seg_0000.wav")
    assert s0["peak"] == 0, f"Expected silent fallback for punctuation-only text, got peak={s0['peak']}"
    return "Punctuation/emoji-only text handled with silent fallback", {}


def _t2_f5_03(d: Path) -> tuple[str, dict[str, Any]]:
    km_json = _write_km_json(
        d / "overlap_km.json",
        DEMO_SPEECH_MP4,
        [
            {"start": 0.0, "end": 1.0, "speaker": "SPEAKER_00", "source_text": "One", "km_text": "សួស្តី នេះជាប្រយោគទីមួយ។"},
            {"start": 0.8, "end": 1.8, "speaker": "SPEAKER_00", "source_text": "Two", "km_text": "សួស្តី នេះជាប្រយោគទីពីរ។"},
        ],
        duration=3.0,
    )
    out_wav = d / "overlap.wav"
    res = run_cli("pipeline.m3_tts", [str(km_json), "-o", str(out_wav), "--backend", "mms", "--fit-gaps"], tmp_dir=d)
    assert res.returncode == 0, f"m3 overlap failed: {res.stderr}"
    info = assert_valid_wav(out_wav, expected_rate=24000, expected_channels=1, min_duration=2.5, require_non_silent=True)
    return f"Overlapping segments assembled safely ({info['duration']}s)", {}


def _t2_f5_04(d: Path) -> tuple[str, dict[str, Any]]:
    km_json = _write_km_json(
        d / "extreme_km.json",
        DEMO_SPEECH_MP4,
        [
            {
                "start": 0.0,
                "end": 0.7,
                "speaker": "SPEAKER_00",
                "source_text": "Long",
                "km_text": "សួស្តី សូមស្វាគមន៍មកកាន់ការសាកល្បងបញ្ចូលសំឡេងជាភាសាខ្មែរដ៏វែងមួយនេះ។",
            }
        ],
        duration=0.75,
    )
    segs_low = d / "segs_05"
    segs_high = d / "segs_50"
    r1 = run_cli("pipeline.m3_tts", [str(km_json), "-o", str(d / "low.wav"), "--segments-dir", str(segs_low), "--backend", "mms", "--max-speed", "0.5"], tmp_dir=d)
    assert r1.returncode == 0, f"m3 max-speed 0.5 failed: {r1.stderr}"
    r2 = run_cli("pipeline.m3_tts", [str(km_json), "-o", str(d / "high.wav"), "--segments-dir", str(segs_high), "--backend", "mms", "--max-speed", "5.0"], tmp_dir=d)
    assert r2.returncode == 0, f"m3 max-speed 5.0 failed: {r2.stderr}"
    d1 = assert_valid_wav(segs_low / "seg_0000.wav")["duration"]
    d2 = assert_valid_wav(segs_high / "seg_0000.wav")["duration"]
    assert d2 < d1, f"Expected max-speed 5.0 ({d2}s) < 0.5 ({d1}s)"
    return f"Extreme max-speed 0.5 ({d1:.2f}s) vs 5.0 ({d2:.2f}s)", {}


def _t2_f5_05(d: Path) -> tuple[str, dict[str, Any]]:
    km_json = _write_km_json(d / "km.json", DEMO_SPEECH_MP4, [])
    res = run_cli("pipeline.m3_tts", [str(km_json), "--backend", "bogus"], tmp_dir=d)
    assert res.returncode == 2, f"Expected argparse exit 2, got {res.returncode}"
    return "Argparse exit 2 on unknown --tts-backend", {}


# ---------------------------------------------------------------------------
# F6: Merge & Volume Boundaries
# ---------------------------------------------------------------------------

def _t2_f6_01(d: Path) -> tuple[str, dict[str, Any]]:
    no_aud = make_zero_audio_video(d / "no_aud.mp4", duration=3.0)
    dub = make_tone_wav(d / "dub.wav", duration=3.0, freq=500.0)
    out_mp4 = d / "out.mp4"
    res = run_cli("pipeline.m4_merge", [str(no_aud), str(dub), "-o", str(out_mp4), "--bg-volume", "0.3", "--duck"], tmp_dir=d)
    assert res.returncode == 0, f"m4 zero-audio fallback failed: {res.stderr}"
    assert_valid_mp4(out_mp4, expected_duration=3.0, tol_sec=0.5)
    assert_audio_non_silent(out_mp4)
    return "Zero-audio video in M4 cleanly fell back to dubbed audio", {}


def _t2_f6_02(d: Path) -> tuple[str, dict[str, Any]]:
    vid = make_silent_video(d / "v.mp4", duration=2.0)
    dub = make_tone_wav(d / "a.wav", duration=2.0)
    for bad in ("-0.1", "2.1"):
        res = run_cli("pipeline.m4_merge", [str(vid), str(dub), "-o", str(d / "o.mp4"), "--bg-volume", bad], tmp_dir=d)
        assert res.returncode == 1, f"Expected exit 1 for bg_volume={bad}, got {res.returncode}"
        assert "bg_volume must be between 0.0 and 2.0" in res.stderr
    return "Rejected out-of-range --bg-volume (-0.1, 2.1)", {}


def _t2_f6_03(d: Path) -> tuple[str, dict[str, Any]]:
    vid = make_silent_video(d / "v.mp4", duration=2.0)
    dub = make_tone_wav(d / "a.wav", duration=2.0)
    for bad in ("0.05", "3.1"):
        res = run_cli("pipeline.m4_merge", [str(vid), str(dub), "-o", str(d / "o.mp4"), "--dub-volume", bad], tmp_dir=d)
        assert res.returncode == 1, f"Expected exit 1 for dub_volume={bad}, got {res.returncode}"
        assert "dub_volume must be between 0.1 and 3.0" in res.stderr
    return "Rejected out-of-range --dub-volume (0.05, 3.1)", {}


def _t2_f6_04(d: Path) -> tuple[str, dict[str, Any]]:
    vid = make_tone_video(d / "v.mp4", duration=2.0)
    dub = make_tone_wav(d / "a.wav", duration=2.0, freq=600.0)
    r1 = run_cli("pipeline.m4_merge", [str(vid), str(dub), "-o", str(d / "b1.mp4"), "--bg-volume", "0.0", "--dub-volume", "0.1"], tmp_dir=d)
    assert r1.returncode == 0, f"lower boundary failed: {r1.stderr}"
    r2 = run_cli("pipeline.m4_merge", [str(vid), str(dub), "-o", str(d / "b2.mp4"), "--bg-volume", "2.0", "--dub-volume", "3.0"], tmp_dir=d)
    assert r2.returncode == 0, f"upper boundary failed: {r2.stderr}"
    assert_valid_mp4(d / "b1.mp4", expected_duration=2.0, tol_sec=0.5)
    assert_valid_mp4(d / "b2.mp4", expected_duration=2.0, tol_sec=0.5)
    return "Exact boundary values (bg=0.0/2.0, dub=0.1/3.0) succeeded", {}


def _t2_f6_05(d: Path) -> tuple[str, dict[str, Any]]:
    vid = make_silent_video(d / "v.mp4", duration=2.0)
    res = run_cli("pipeline.m4_merge", [str(vid), str(d / "missing.wav"), "-o", str(d / "o.mp4")], tmp_dir=d)
    assert res.returncode == 1, f"Expected exit 1, got {res.returncode}"
    assert "Dubbed audio file not found" in res.stderr
    return "Missing dubbed audio rejected cleanly", {}


# ---------------------------------------------------------------------------
# F7: Vocal Removal & Cache Isolation Boundaries
# ---------------------------------------------------------------------------

def _t2_f7_01(d: Path) -> tuple[str, dict[str, Any]]:
    no_aud = make_zero_audio_video(d / "no_aud.mp4", duration=3.0)
    km_json = _write_km_json(
        d / "km.json",
        no_aud,
        [{"start": 0.2, "end": 2.2, "speaker": "SPEAKER_00", "source_text": "Hi", "km_text": "សួស្តី។"}],
        duration=3.0,
    )
    out_mp4 = d / "out.mp4"
    res = run_cli(
        "pipeline.run_all",
        [str(no_aud), "--mode", "render", "--translated-json", str(km_json), "-o", str(out_mp4), "--tts-backend", "mms", "--remove-vocals", "--bg-volume", "0.3"],
        tmp_dir=d,
    )
    assert res.returncode == 0, f"Zero-audio remove-vocals failed: {res.stderr}"
    assert_valid_mp4(out_mp4, expected_duration=3.0, tol_sec=0.5)
    assert_audio_non_silent(out_mp4)
    return "Zero-audio video skipped vocal separation cleanly", {}


def _t2_f7_02(d: Path) -> tuple[str, dict[str, Any]]:
    vid = make_silent_video(d / "v.mp4", duration=2.0)
    dub = make_tone_wav(d / "a.wav", duration=2.0)
    res = run_cli("pipeline.m4_merge", [str(vid), str(dub), "-o", str(d / "o.mp4"), "--bg-audio", str(d / "missing_bg.wav"), "--bg-volume", "0.2"], tmp_dir=d)
    assert res.returncode == 1, f"Expected exit 1, got {res.returncode}"
    assert "Background audio file not found" in res.stderr
    return "Missing --bg-audio rejected cleanly", {}


def _t2_f7_03(d: Path) -> tuple[str, dict[str, Any]]:
    vid = make_tone_video(d / "v.mp4", duration=2.5)
    km_json = _write_km_json(
        d / "km.json",
        vid,
        [{"start": 0.2, "end": 2.0, "speaker": "SPEAKER_00", "source_text": "Hi", "km_text": "សួស្តី។"}],
        duration=2.5,
    )
    resolved = vid.resolve()
    stat = resolved.stat()
    vid_key = hashlib.sha256(f"{resolved}|{stat.st_size}|{stat.st_mtime_ns}".encode("utf-8")).hexdigest()[:16]
    voc_cache_dir = d / "tmp_root" / "khmer_dub_mix_cache" / "vocals"
    voc_cache_dir.mkdir(parents=True, exist_ok=True)
    stale_wav = voc_cache_dir / f"instrumental_{vid_key}.wav"
    stale_wav.write_bytes(b"RIFF" + b"\x00" * 40)  # exactly 44 bytes

    res = run_cli(
        "pipeline.run_all",
        [str(vid), "--mode", "render", "--translated-json", str(km_json), "-o", str(d / "out.mp4"), "--tts-backend", "mms", "--remove-vocals", "--bg-volume", "0.25", "--progress-json"],
        tmp_dir=d,
        timeout_sec=300,
    )
    labels = [ev.get("label", "") for ev in res.events if ev.get("event") == "stage"]
    assert any("vocal" in lb.lower() for lb in labels), (
        f"Expected stale 44B vocal cache to be ignored and extraction triggered, got stages: {labels}"
    )
    if has_vocal_model() or can_reach_network("github.com", 443):
        assert res.returncode == 0, f"Expected regenerated instrumental to succeed: {res.stderr}"
        assert stale_wav.stat().st_size > 44, "Stale 44B cache was not replaced"
    return "Stale <=44B instrumental cache ignored (extraction triggered)", {}


def _t2_f7_04(d: Path) -> tuple[str, dict[str, Any]]:
    vid = d / "mutable_demo.mp4"
    shutil.copy2(DEMO_SPEECH_MP4, vid)
    r1 = run_cli(
        "pipeline.run_all",
        [str(vid), "--mode", "prepare", "--translated-json", str(d / "p1.json"), "--source-lang", "en", "--asr-model", "small", "--translate-backend", "nllb"],
        tmp_dir=d,
    )
    assert r1.returncode == 0, f"prepare 1 failed: {r1.stderr}"

    # Modify file size and mtime_ns
    with vid.open("ab") as fp:
        fp.write(b"\x00")
    os.utime(vid, None)

    r2 = run_cli(
        "pipeline.run_all",
        [str(vid), "--mode", "prepare", "--translated-json", str(d / "p2.json"), "--source-lang", "en", "--asr-model", "small", "--translate-backend", "nllb"],
        tmp_dir=d,
    )
    assert r2.returncode == 0, f"prepare 2 failed: {r2.stderr}"
    assert "[m1] Using cached transcript" not in r2.stderr, "ASR cache should miss after video size/mtime change"
    return "ASR cache invalidated on video size/mtime change", {}


def _t2_f7_05(d: Path) -> tuple[str, dict[str, Any]]:
    """True requirement check: prepare --diarize then prepare --diarize --remove-vocals MUST NOT reuse stale non-isolated ASR cache."""
    r1 = run_cli(
        "pipeline.run_all",
        [str(DEMO_SPEECH_MP4), "--mode", "prepare", "--translated-json", str(d / "p1.json"), "--source-lang", "en", "--asr-model", "small", "--diarize", "--translate-backend", "nllb"],
        tmp_dir=d,
    )
    assert r1.returncode == 0, f"prepare 1 failed: {r1.stderr}"

    r2 = run_cli(
        "pipeline.run_all",
        [str(DEMO_SPEECH_MP4), "--mode", "prepare", "--translated-json", str(d / "p2.json"), "--source-lang", "en", "--asr-model", "small", "--diarize", "--remove-vocals", "--translate-backend", "nllb"],
        tmp_dir=d,
        timeout_sec=300,
    )
    assert r2.returncode == 0, f"prepare 2 failed: {r2.stderr}"
    assert "[m1] Using cached transcript" not in r2.stderr, (
        "BUG DETECTED: _get_asr_cache_path ignored remove_vocals, causing --diarize --remove-vocals to hit --diarize cache!"
    )
    return "ASR cache properly isolated when remove_vocals toggles", {}


# ---------------------------------------------------------------------------
# F8: Subtitles & Blur Boundaries
# ---------------------------------------------------------------------------

def _t2_f8_01(d: Path) -> tuple[str, dict[str, Any]]:
    vid = make_silent_video(d / "v.mp4", duration=2.0)
    dub = make_tone_wav(d / "a.wav", duration=2.0)
    res = run_cli("pipeline.m4_merge", [str(vid), str(dub), "-o", str(d / "o.mp4"), "--burn-subtitles"], tmp_dir=d)
    assert res.returncode == 1, f"Expected exit 1, got {res.returncode}"
    assert "subtitle_path is required when burn_subtitles=True" in res.stderr
    return "m4_merge rejected --burn-subtitles without --subtitles", {}


def _t2_f8_02(d: Path) -> tuple[str, dict[str, Any]]:
    vid = make_silent_video(d / "v.mp4", duration=2.0)
    dub = make_tone_wav(d / "a.wav", duration=2.0)
    res = run_cli(
        "pipeline.m4_merge",
        [str(vid), str(dub), "-o", str(d / "o.mp4"), "--burn-subtitles", "--subtitles", str(d / "missing.srt")],
        tmp_dir=d,
    )
    assert res.returncode == 1, f"Expected exit 1, got {res.returncode}"
    assert "Subtitle file not found" in res.stderr
    return "m4_merge rejected missing subtitle file", {}


def _t2_f8_03(d: Path) -> tuple[str, dict[str, Any]]:
    vid = make_silent_video(d / "v.mp4", duration=2.5)
    km_json = _write_km_json(
        d / "km.json",
        vid,
        [{"start": 0.2, "end": 2.0, "speaker": "SPEAKER_00", "source_text": "Hi", "km_text": "សួស្តី។"}],
        duration=2.5,
    )
    out_mp4 = d / "clamped.mp4"
    bad_region = {"x": -0.5, "y": 1.5, "w": 2.0, "h": 0.001, "strength": 99, "mode": "weird"}
    res = run_cli(
        "pipeline.run_all",
        [str(vid), "--mode", "render", "--translated-json", str(km_json), "-o", str(out_mp4), "--tts-backend", "mms", "--blur-region", json.dumps(bad_region)],
        tmp_dir=d,
    )
    assert res.returncode == 0, f"Clamped blur-region failed: {res.stderr}"
    assert_valid_mp4(out_mp4, expected_duration=2.5, tol_sec=0.5)
    return "Out-of-bounds --blur-region clamped and rendered safely", {}


def _t2_f8_04(d: Path) -> tuple[str, dict[str, Any]]:
    vid = make_silent_video(d / "v.mp4", duration=2.5)
    km_json = _write_km_json(
        d / "km.json",
        vid,
        [{"start": 0.2, "end": 2.0, "speaker": "SPEAKER_00", "source_text": "Hi", "km_text": "សួស្តី។"}],
        duration=2.5,
    )
    out_mp4 = d / "noblur.mp4"
    res = run_cli(
        "pipeline.run_all",
        [str(vid), "--mode", "render", "--translated-json", str(km_json), "-o", str(out_mp4), "--tts-backend", "mms", "--blur-region", '{"enabled":false}'],
        tmp_dir=d,
    )
    assert res.returncode == 0, f"Disabled blur-region failed: {res.stderr}"
    assert_valid_mp4(out_mp4, expected_duration=2.5, tol_sec=0.5)
    return "Disabled --blur-region skipped safely", {}


def _t2_f8_05(d: Path) -> tuple[str, dict[str, Any]]:
    r1 = run_cli("pipeline.run_all", [str(DEMO_SPEECH_MP4), "--blur-region", "{bad"], tmp_dir=d)
    assert r1.returncode == 1, f"Expected exit 1 on malformed blur JSON, got {r1.returncode}"
    r2 = run_cli("pipeline.run_all", [str(DEMO_SPEECH_MP4), "--blur-region", "[1,2]"], tmp_dir=d)
    assert r2.returncode == 1, f"Expected exit 1 on non-dict blur JSON, got {r2.returncode}"
    assert "--blur-region must be a JSON object" in r2.stderr
    return "Invalid --blur-region JSON/non-dict rejected", {}


def _t2_f8_06(d: Path) -> tuple[str, dict[str, Any]]:
    empty_km = _write_km_json(d / "empty_km.json", DEMO_SPEECH_MP4, [], duration=2.0)
    r_srt = run_cli("pipeline.subtitles", [str(empty_km), "-o", str(d / "e.srt"), "--format", "srt"], tmp_dir=d)
    r_vtt = run_cli("pipeline.subtitles", [str(empty_km), "-o", str(d / "e.vtt"), "--format", "vtt"], tmp_dir=d)
    r_ass = run_cli("pipeline.subtitles", [str(empty_km), "-o", str(d / "e.ass"), "--format", "ass"], tmp_dir=d)
    assert r_srt.returncode == 0 and r_vtt.returncode == 0 and r_ass.returncode == 0
    assert (d / "e.srt").read_text(encoding="utf-8") == ""
    assert (d / "e.vtt").read_text(encoding="utf-8").startswith("WEBVTT")
    ass_txt = (d / "e.ass").read_text(encoding="utf-8")
    assert "[Script Info]" in ass_txt and "Dialogue:" not in ass_txt
    return "Empty segments exported cleanly to SRT/VTT/ASS", {}


def get_tier2_cases() -> list[tuple[str, str, Callable[[Path], tuple[str, dict[str, Any]]]]]:
    return [
        ("T2_F1_01", "F1", _t2_f1_01),
        ("T2_F1_02", "F1", _t2_f1_02),
        ("T2_F1_03", "F1", _t2_f1_03),
        ("T2_F1_04", "F1", _t2_f1_04),
        ("T2_F1_05", "F1", _t2_f1_05),
        ("T2_F1_06", "F1", _t2_f1_06),
        ("T2_F2_01", "F2", _t2_f2_01),
        ("T2_F2_02", "F2", _t2_f2_02),
        ("T2_F2_03", "F2", _t2_f2_03),
        ("T2_F2_04", "F2", _t2_f2_04),
        ("T2_F2_05", "F2", _t2_f2_05),
        ("T2_F3_01", "F3", _t2_f3_01),
        ("T2_F3_02", "F3", _t2_f3_02),
        ("T2_F3_03", "F3", _t2_f3_03),
        ("T2_F3_04", "F3", _t2_f3_04),
        ("T2_F3_05", "F3", _t2_f3_05),
        ("T2_F4_01", "F4", _t2_f4_01),
        ("T2_F4_02", "F4", _t2_f4_02),
        ("T2_F4_03", "F4", _t2_f4_03),
        ("T2_F4_04", "F4", _t2_f4_04),
        ("T2_F4_05", "F4", _t2_f4_05),
        ("T2_F5_01", "F5", _t2_f5_01),
        ("T2_F5_02", "F5", _t2_f5_02),
        ("T2_F5_03", "F5", _t2_f5_03),
        ("T2_F5_04", "F5", _t2_f5_04),
        ("T2_F5_05", "F5", _t2_f5_05),
        ("T2_F6_01", "F6", _t2_f6_01),
        ("T2_F6_02", "F6", _t2_f6_02),
        ("T2_F6_03", "F6", _t2_f6_03),
        ("T2_F6_04", "F6", _t2_f6_04),
        ("T2_F6_05", "F6", _t2_f6_05),
        ("T2_F7_01", "F7", _t2_f7_01),
        ("T2_F7_02", "F7", _t2_f7_02),
        ("T2_F7_03", "F7", _t2_f7_03),
        ("T2_F7_04", "F7", _t2_f7_04),
        ("T2_F7_05", "F7", _t2_f7_05),
        ("T2_F8_01", "F8", _t2_f8_01),
        ("T2_F8_02", "F8", _t2_f8_02),
        ("T2_F8_03", "F8", _t2_f8_03),
        ("T2_F8_04", "F8", _t2_f8_04),
        ("T2_F8_05", "F8", _t2_f8_05),
        ("T2_F8_06", "F8", _t2_f8_06),
    ]


def run_tier2(
    base_work_dir: Path,
    feature_filter: str | None = None,
    keep_artifacts: bool = False,
) -> list[TestResult]:
    results: list[TestResult] = []
    for name, feat, fn in get_tier2_cases():
        if feature_filter and feat != feature_filter:
            continue
        res = run_test_case(name, 2, feat, fn, base_work_dir, keep_artifacts=keep_artifacts)
        results.append(res)
    return results
