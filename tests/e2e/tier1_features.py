"""Tier 1 E2E tests: Feature coverage (>= 40 tests, >= 5 per feature F1-F8)."""

from __future__ import annotations

import asyncio
import json
import shutil
from pathlib import Path
from typing import Any, Callable

from tests.e2e.helpers import (
    DEMO_SPEECH_MP4,
    KHMER_SCRIPT_RE,
    TWO_SPEAKERS_MP4,
    SkipTest,
    TestResult,
    assert_audio_non_silent,
    assert_blur_effect,
    assert_subtitle_valid,
    assert_transcript_schema,
    assert_translated_schema,
    assert_valid_mp4,
    assert_valid_wav,
    can_reach_network,
    extract_frame_region_stats,
    has_vocal_model,
    make_gap_speech_video,
    make_patterned_video,
    make_segmented_tone_wav,
    make_silent_video,
    make_silent_wav,
    make_speech_music_video,
    make_synthetic_srt,
    make_tone_video,
    make_tone_wav,
    measure_volume_db,
    probe_media,
    run_cli,
    run_test_case,
    start_mock_openai_server,
)


def _write_sample_km_json(path: Path, video_path: Path, duration: float = 3.0) -> Path:
    km_text = (
        "សួស្តី។"
        if duration <= 4.0
        else "សួស្តី សូមស្វាគមន៍មកកាន់ការសាកល្បងបញ្ចូលសំឡេងខ្មែរ។"
    )
    payload = {
        "source_video": str(video_path),
        "source_language": "en",
        "target_language": "km",
        "duration": duration,
        "translator_backend": "nllb",
        "segments": [
            {
                "start": 0.2,
                "end": min(duration - 0.2, 2.5),
                "speaker": "SPEAKER_00",
                "source_text": "Hello welcome to the Khmer dubbing test.",
                "km_text": km_text,
            }
        ],
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def _write_two_speaker_km_json(path: Path, video_path: Path) -> Path:
    payload = {
        "source_video": str(video_path),
        "source_language": "en",
        "target_language": "km",
        "duration": 12.0,
        "translator_backend": "nllb",
        "speaker_genders": {"SPEAKER_00": "male", "SPEAKER_01": "female"},
        "speaker_pitches": {"SPEAKER_00": 120.0, "SPEAKER_01": 215.0},
        "segments": [
            {
                "start": 0.0,
                "end": 2.0,
                "speaker": "SPEAKER_00",
                "source_text": "Hello, I am the first speaker.",
                "km_text": "សួស្តី ខ្ញុំជាអ្នកនិយាយទីមួយ។",
            },
            {
                "start": 5.0,
                "end": 8.0,
                "speaker": "SPEAKER_01",
                "source_text": "Hi there, I am the second speaker.",
                "km_text": "សួស្តី ខ្ញុំជាអ្នកនិយាយទីពីរ។",
            },
        ],
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# F1: CLI & Mode Entrypoints
# ---------------------------------------------------------------------------

def _t1_f1_01(d: Path) -> tuple[str, dict[str, Any]]:
    src_dir = d / "input_dir"
    src_dir.mkdir(parents=True)
    vid = src_dir / "demo_speech.mp4"
    shutil.copy2(DEMO_SPEECH_MP4, vid)
    out_json = d / "out" / "prepared_km.json"
    res = run_cli(
        "pipeline.run_all",
        [
            str(vid),
            "--mode", "prepare",
            "--translated-json", str(out_json),
            "--source-lang", "en",
            "--asr-model", "small",
            "--translate-backend", "nllb",
        ],
        tmp_dir=d,
    )
    assert res.returncode == 0, f"prepare failed ({res.returncode}): {res.stderr}"
    data = assert_translated_schema(out_json, require_khmer=True)
    assert len(data["segments"]) >= 1, "Expected >= 1 translated segment"
    assert not list((d / "out").glob("*.mp4")), "prepare mode must not emit MP4"
    assert [p.name for p in src_dir.iterdir()] == ["demo_speech.mp4"], "Input directory was mutated"
    return f"Prepared {len(data['segments'])} segment(s)", {"elapsed_sec": round(res.elapsed_sec, 2)}


def _t1_f1_02(d: Path) -> tuple[str, dict[str, Any]]:
    km_json = _write_sample_km_json(d / "edited_km.json", DEMO_SPEECH_MP4, duration=7.0)
    out_mp4 = d / "rendered.mp4"
    res = run_cli(
        "pipeline.run_all",
        [
            str(DEMO_SPEECH_MP4),
            "--mode", "render",
            "--translated-json", str(km_json),
            "-o", str(out_mp4),
            "--tts-backend", "mms",
        ],
        tmp_dir=d,
    )
    assert res.returncode == 0, f"render failed ({res.returncode}): {res.stderr}"
    info = assert_valid_mp4(out_mp4, expected_duration=7.0, tol_sec=1.0)
    assert_audio_non_silent(out_mp4)
    return f"Rendered MP4 ({info['duration']:.2f}s)", {"elapsed_sec": round(res.elapsed_sec, 2)}


def _t1_f1_03(d: Path) -> tuple[str, dict[str, Any]]:
    srt = make_synthetic_srt(d / "in.srt", [(0.2, 2.5, "Hello welcome to Khmer dubbing.")])
    out_mp4 = d / "out_progress.mp4"
    res = run_cli(
        "pipeline.run_all",
        [
            str(DEMO_SPEECH_MP4),
            "-o", str(out_mp4),
            "--subtitle-input", str(srt),
            "--source-lang", "en",
            "--translate-backend", "nllb",
            "--tts-backend", "mms",
            "--progress-json",
        ],
        tmp_dir=d,
    )
    assert res.returncode == 0, f"run_all failed: {res.stderr}"
    non_empty_lines = [ln.strip() for ln in res.stdout.splitlines() if ln.strip()]
    assert len(non_empty_lines) >= 4, f"Expected >= 4 NDJSON lines, got {len(non_empty_lines)}"
    parsed = [json.loads(ln) for ln in non_empty_lines]
    stage_ids = [ev.get("id") for ev in parsed if ev.get("event") == "stage"]
    assert stage_ids == ["m2", "m3", "m4"], f"Unexpected stage IDs: {stage_ids}"
    done_events = [ev for ev in parsed if ev.get("event") == "done"]
    assert len(done_events) == 1, "Missing done event"
    qc = done_events[0].get("qc") or {}
    assert qc.get("status") in {"pass", "warn"}, f"Unexpected QC status: {qc}"
    return f"Events: {stage_ids} -> done (qc={qc.get('status')})", res.stage_timings


def _t1_f1_04(d: Path) -> tuple[str, dict[str, Any]]:
    wdir = d / "work"
    out_mp4 = d / "out.mp4"
    res = run_cli(
        "pipeline.run_all",
        [
            str(DEMO_SPEECH_MP4),
            "-o", str(out_mp4),
            "--work-dir", str(wdir),
            "--source-lang", "en",
            "--asr-model", "small",
            "--translate-backend", "nllb",
            "--tts-backend", "mms",
        ],
        tmp_dir=d,
    )
    assert res.returncode == 0, f"run_all failed: {res.stderr}"
    for req in ("transcript.json", "translated_km.json", "dubbed_audio.wav"):
        assert (wdir / req).is_file(), f"Missing work_dir artifact: {req}"
    assert (wdir / "tts_segments").is_dir(), "Missing work_dir/tts_segments"
    assert_valid_mp4(out_mp4, expected_duration=7.0, tol_sec=1.0)
    return "All work_dir intermediate artifacts preserved", {"elapsed_sec": round(res.elapsed_sec, 2)}


def _t1_f1_05(d: Path) -> tuple[str, dict[str, Any]]:
    t_json = d / "transcript.json"
    km_json = d / "translated_km.json"
    dub_wav = d / "dubbed.wav"
    out_mp4 = d / "final.mp4"

    r1 = run_cli("pipeline.m1_transcribe", [str(DEMO_SPEECH_MP4), "-o", str(t_json), "--model", "small", "--language", "en"], tmp_dir=d)
    assert r1.returncode == 0, f"m1 failed: {r1.stderr}"
    t_data = assert_transcript_schema(t_json)

    r2 = run_cli("pipeline.m2_translate", [str(t_json), "-o", str(km_json), "--source-lang", "en", "--backend", "nllb"], tmp_dir=d)
    assert r2.returncode == 0, f"m2 failed: {r2.stderr}"
    assert_translated_schema(km_json, expected_count=len(t_data["segments"]), require_khmer=True)

    r3 = run_cli("pipeline.m3_tts", [str(km_json), "-o", str(dub_wav), "--backend", "mms"], tmp_dir=d)
    assert r3.returncode == 0, f"m3 failed: {r3.stderr}"
    assert_valid_wav(dub_wav, expected_rate=24000, expected_channels=1, require_non_silent=True)

    r4 = run_cli("pipeline.m4_merge", [str(DEMO_SPEECH_MP4), str(dub_wav), "-o", str(out_mp4)], tmp_dir=d)
    assert r4.returncode == 0, f"m4 failed: {r4.stderr}"
    assert_valid_mp4(out_mp4, expected_duration=7.0, tol_sec=1.0)
    assert_audio_non_silent(out_mp4)
    return "Standalone M1->M2->M3->M4 chain passed", {}


def _t1_f1_06(d: Path) -> tuple[str, dict[str, Any]]:
    km_srt = make_synthetic_srt(d / "khmer.srt", [(0.2, 3.0, "សួស្តី សូមស្វាគមន៍មកកាន់ការសាកល្បង។")])
    out_mp4 = d / "sub_in.mp4"
    res = run_cli(
        "pipeline.run_all",
        [
            str(DEMO_SPEECH_MP4),
            "-o", str(out_mp4),
            "--subtitle-input", str(km_srt),
            "--tts-backend", "mms",
            "--progress-json",
        ],
        tmp_dir=d,
    )
    assert res.returncode == 0, f"subtitle-input failed: {res.stderr}"
    stage_ids = [ev.get("id") for ev in res.events if ev.get("event") == "stage"]
    assert "m1" not in stage_ids, f"M1 should be skipped when --subtitle-input is set: {stage_ids}"
    assert_valid_mp4(out_mp4, expected_duration=7.0, tol_sec=1.0)
    assert_audio_non_silent(out_mp4)
    return "Imported Khmer SRT skipping M1", {}


# ---------------------------------------------------------------------------
# F2: ASR Transcription & Gap Recovery
# ---------------------------------------------------------------------------

def _t1_f2_01(d: Path) -> tuple[str, dict[str, Any]]:
    t_json = d / "t.json"
    res = run_cli("pipeline.m1_transcribe", [str(DEMO_SPEECH_MP4), "-o", str(t_json), "--model", "small", "--language", "en"], tmp_dir=d)
    assert res.returncode == 0, f"m1 failed: {res.stderr}"
    data = assert_transcript_schema(t_json, require_non_empty=True)
    assert data["language"] == "en"
    assert data["model"] == "small"
    assert data["backend"] == "local"
    return f"Transcribed {len(data['segments'])} segment(s)", {}


def _t1_f2_02(d: Path) -> tuple[str, dict[str, Any]]:
    t_json = d / "t.json"
    res = run_cli("pipeline.m1_transcribe", [str(DEMO_SPEECH_MP4), "-o", str(t_json), "--model", "small"], tmp_dir=d)
    assert res.returncode == 0, f"m1 failed: {res.stderr}"
    data = assert_transcript_schema(t_json, require_non_empty=True)
    assert data["language"] == "en", f"Expected auto-detected 'en', got {data['language']!r}"
    assert float(data.get("language_probability") or 0.0) > 0.5
    return f"Auto-detected language={data['language']} (p={data['language_probability']})", {}


def _t1_f2_03(d: Path) -> tuple[str, dict[str, Any]]:
    t_json = d / "t.json"
    wav_out = d / "extracted_16k.wav"
    res = run_cli(
        "pipeline.m1_transcribe",
        [str(DEMO_SPEECH_MP4), "-o", str(t_json), "--audio-out", str(wav_out), "--model", "small"],
        tmp_dir=d,
    )
    assert res.returncode == 0, f"m1 failed: {res.stderr}"
    wav_info = assert_valid_wav(wav_out, expected_rate=16000, expected_channels=1, min_duration=6.5, require_non_silent=True)
    return f"16kHz mono WAV ({wav_info['duration']}s)", wav_info


def _t1_f2_04(d: Path, strict_network: bool = False) -> tuple[str, dict[str, Any]]:
    if not can_reach_network("speech.platform.bing.com", 443):
        if strict_network:
            raise AssertionError("Network unreachable for generating Chinese speech fixture via edge-tts")
        raise SkipTest("Offline: cannot synthesize Chinese Edge TTS fixture")
    zh_mp3 = d / "zh.mp3"
    zh_mp4 = d / "zh.mp4"
    try:
        import edge_tts

        async def _gen() -> None:
            comm = edge_tts.Communicate("你好，欢迎来到高棉语视频配音测试。", "zh-CN-XiaoxiaoNeural")
            await comm.save(str(zh_mp3))

        asyncio.run(_gen())
    except Exception as exc:
        if strict_network:
            raise AssertionError(f"Failed creating zh fixture: {exc}") from exc
        raise SkipTest(f"Edge TTS zh fixture unavailable: {exc}") from exc

    import subprocess
    subprocess.run(
        [
            "ffmpeg", "-y",
            "-f", "lavfi", "-i", "color=c=black:s=320x240:r=25:d=4.5",
            "-i", str(zh_mp3),
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-shortest",
            str(zh_mp4),
        ],
        capture_output=True,
        check=True,
    )
    t_json = d / "zh_t.json"
    res = run_cli("pipeline.m1_transcribe", [str(zh_mp4), "-o", str(t_json), "--model", "small", "--language", "zh"], tmp_dir=d)
    assert res.returncode == 0, f"m1 zh failed: {res.stderr}"
    data = assert_transcript_schema(t_json, require_non_empty=True)
    assert data["language"] == "zh"
    return f"Transcribed zh: {data['segments'][0]['text'][:40]}", {}


def _t1_f2_05(d: Path) -> tuple[str, dict[str, Any]]:
    gap_vid = make_gap_speech_video(d / "gap_speech.mp4", speech_source=TWO_SPEAKERS_MP4)
    t_json = d / "gap_t.json"
    res = run_cli("pipeline.m1_transcribe", [str(gap_vid), "-o", str(t_json), "--model", "small", "--language", "en"], tmp_dir=d)
    assert res.returncode == 0, f"m1 gap failed: {res.stderr}"
    data = assert_transcript_schema(t_json, require_non_empty=True)
    segs = data["segments"]
    has_early = any(float(s["start"]) < 2.5 for s in segs)
    has_late = any(float(s["end"]) > 5.7 for s in segs)
    assert has_early and has_late, f"Expected speech before and after 3.5s silence gap, got {segs}"
    return f"Recovered/kept {len(segs)} segments across 3.5s silence gap", {}


# ---------------------------------------------------------------------------
# F3: Speaker Diarization & Voice Routing
# ---------------------------------------------------------------------------

def _t1_f3_01(d: Path) -> tuple[str, dict[str, Any]]:
    t_json = d / "diarized.json"
    res = run_cli("pipeline.m1_transcribe", [str(TWO_SPEAKERS_MP4), "-o", str(t_json), "--model", "small", "--language", "en", "--diarize"], tmp_dir=d)
    assert res.returncode == 0, f"m1 diarize failed: {res.stderr}"
    data = assert_transcript_schema(t_json, require_non_empty=True, expect_diarized=True)
    speakers = {s["speaker"] for s in data["segments"]}
    assert len(speakers) >= 2, f"Expected >= 2 speakers on two_speakers.mp4, got {speakers}"
    assert isinstance(data.get("speaker_pitches"), dict) and len(data["speaker_pitches"]) >= 1
    return f"Detected speakers: {sorted(speakers)}", {}


def _t1_f3_02(d: Path) -> tuple[str, dict[str, Any]]:
    t_json = d / "diarized_2.json"
    res = run_cli("pipeline.m1_transcribe", [str(TWO_SPEAKERS_MP4), "-o", str(t_json), "--model", "small", "--language", "en", "--diarize", "--num-speakers", "2"], tmp_dir=d)
    assert res.returncode == 0, f"m1 num-speakers failed: {res.stderr}"
    data = assert_transcript_schema(t_json, require_non_empty=True, expect_diarized=True)
    speakers = {s["speaker"] for s in data["segments"]}
    assert 1 <= len(speakers) <= 2, f"Expected <= 2 speakers, got {speakers}"
    return f"Speaker count capped at {len(speakers)}: {sorted(speakers)}", {}


def _t1_f3_03(d: Path) -> tuple[str, dict[str, Any]]:
    t_json = d / "t.json"
    km_json = d / "km.json"
    r1 = run_cli("pipeline.m1_transcribe", [str(TWO_SPEAKERS_MP4), "-o", str(t_json), "--model", "small", "--language", "en", "--diarize"], tmp_dir=d)
    assert r1.returncode == 0, f"m1 failed: {r1.stderr}"
    t_data = assert_transcript_schema(t_json, expect_diarized=True)
    assert isinstance(t_data.get("speaker_pitches"), dict) and t_data["speaker_pitches"]
    assert isinstance(t_data.get("speaker_genders"), dict) and t_data["speaker_genders"]
    for g in t_data["speaker_genders"].values():
        assert g in {"male", "female"}, f"Invalid gender value: {g}"

    r2 = run_cli("pipeline.m2_translate", [str(t_json), "-o", str(km_json), "--source-lang", "en", "--backend", "nllb"], tmp_dir=d)
    assert r2.returncode == 0, f"m2 failed: {r2.stderr}"
    km_data = assert_translated_schema(km_json, expected_count=len(t_data["segments"]))
    assert km_data.get("speaker_pitches") == t_data["speaker_pitches"]
    assert km_data.get("speaker_genders") == t_data["speaker_genders"]
    return f"Propagated genders={km_data['speaker_genders']}", {}


def _t1_f3_04(d: Path) -> tuple[str, dict[str, Any]]:
    km_json = _write_two_speaker_km_json(d / "two_spk_km.json", TWO_SPEAKERS_MP4)
    out_wav = d / "dub.wav"
    sv = json.dumps({"SPEAKER_00": "km-KH-PisethNeural", "SPEAKER_01": "km-KH-SreymomNeural"})
    res = run_cli("pipeline.m3_tts", [str(km_json), "-o", str(out_wav), "--backend", "mms", "--speaker-voices", sv], tmp_dir=d)
    assert res.returncode == 0, f"m3_tts failed: {res.stderr}"
    assert_valid_wav(out_wav, expected_rate=24000, expected_channels=1, require_non_silent=True)

    if can_reach_network("speech.platform.bing.com", 443):
        edge_wav = d / "dub_edge.wav"
        r_edge = run_cli("pipeline.m3_tts", [str(km_json), "-o", str(edge_wav), "--backend", "edge", "--speaker-voices", sv], tmp_dir=d)
        assert r_edge.returncode == 0, f"m3_tts edge failed: {r_edge.stderr}"
        assert "[tts] Speaker voice mapping:" in r_edge.stderr
        assert "SPEAKER_00->km-KH-PisethNeural" in r_edge.stderr
        assert_valid_wav(edge_wav, expected_rate=24000, expected_channels=1, require_non_silent=True)
    return "Verified --speaker-voices routing", {}


def _t1_f3_05(d: Path) -> tuple[str, dict[str, Any]]:
    t_json = d / "no_diar.json"
    res = run_cli("pipeline.m1_transcribe", [str(TWO_SPEAKERS_MP4), "-o", str(t_json), "--model", "small", "--language", "en"], tmp_dir=d)
    assert res.returncode == 0, f"m1 failed: {res.stderr}"
    data = assert_transcript_schema(t_json, require_non_empty=True)
    assert "diarized" not in data, f"Expected diarized absent, got {data.get('diarized')}"
    assert all(s["speaker"] == "SPEAKER_00" for s in data["segments"])
    return "All segments defaulted to SPEAKER_00", {}


# ---------------------------------------------------------------------------
# F4: Translation Backends & Schema
# ---------------------------------------------------------------------------

def _t1_f4_01(d: Path) -> tuple[str, dict[str, Any]]:
    t_json = d / "t.json"
    shutil.copy2(DEMO_SPEECH_MP4.parent / "transcript.json", t_json)
    km_json = d / "km.json"
    res = run_cli("pipeline.m2_translate", [str(t_json), "-o", str(km_json), "--source-lang", "en", "--backend", "nllb"], tmp_dir=d)
    assert res.returncode == 0, f"m2 nllb failed: {res.stderr}"
    data = assert_translated_schema(km_json, expected_count=1, require_khmer=True)
    assert data["translator_backend"] == "nllb"
    return f"NLLB output: {data['segments'][0]['km_text'][:40]}", {}


def _t1_f4_02(d: Path) -> tuple[str, dict[str, Any]]:
    t_json = d / "t.json"
    t_json.write_text(
        json.dumps(
            {
                "source_video": str(DEMO_SPEECH_MP4),
                "language": "en",
                "duration": 5.0,
                "segments": [
                    {"start": 0.0, "end": 4.0, "speaker": "SPEAKER_00", "text": "Welcome to the pipeline test."}
                ],
            }
        ),
        encoding="utf-8",
    )
    km_json = d / "km_glossary.json"
    res = run_cli(
        "pipeline.m2_translate",
        [str(t_json), "-o", str(km_json), "--source-lang", "en", "--backend", "nllb", "--glossary", json.dumps({"pipeline": "បំពង់ពិសេស"})],
        tmp_dir=d,
    )
    assert res.returncode == 0, f"m2 glossary failed: {res.stderr}"
    data = assert_translated_schema(km_json, expected_count=1)
    assert "បំពង់ពិសេស" in data["segments"][0]["km_text"], f"Glossary missing in: {data['segments'][0]['km_text']}"
    return "Glossary term preserved in Khmer output", {}


def _t1_f4_03(d: Path) -> tuple[str, dict[str, Any]]:
    zh_t = d / "zh_t.json"
    zh_t.write_text(
        json.dumps(
            {
                "source_video": "synth_zh.mp4",
                "language": "zh",
                "duration": 4.0,
                "segments": [
                    {"start": 0.0, "end": 3.5, "speaker": "SPEAKER_00", "text": "你好，今天天气很好。"}
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    km_json = d / "zh_km.json"
    res = run_cli("pipeline.m2_translate", [str(zh_t), "-o", str(km_json), "--source-lang", "zh", "--backend", "nllb"], tmp_dir=d)
    assert res.returncode == 0, f"m2 zh->km failed: {res.stderr}"
    data = assert_translated_schema(km_json, expected_count=1, require_khmer=True)
    assert data["source_language"] == "zh"
    assert data["target_language"] == "km"
    return f"zh->km: {data['segments'][0]['km_text']}", {}


def _t1_f4_04(d: Path) -> tuple[str, dict[str, Any]]:
    t_json = d / "t.json"
    t_json.write_text(
        json.dumps(
            {
                "source_video": "mock.mp4",
                "language": "en",
                "duration": 3.0,
                "segments": [
                    {"start": 0.0, "end": 2.5, "speaker": "SPEAKER_00", "text": "Hello friend"}
                ],
            }
        ),
        encoding="utf-8",
    )
    server, _, base_url = start_mock_openai_server(lambda lines: ["សួស្តីមិត្តភក្តិ" for _ in lines])
    try:
        km_json = d / "llm_km.json"
        cfg = json.dumps({"provider": "openai", "base_url": base_url, "model": "mock-gpt", "api_key": "test-key"})
        res = run_cli(
            "pipeline.m2_translate",
            [str(t_json), "-o", str(km_json), "--source-lang", "en", "--backend", "llm", "--llm-config", cfg],
            tmp_dir=d,
        )
        assert res.returncode == 0, f"m2 llm failed: {res.stderr}"
        data = assert_translated_schema(km_json, expected_count=1, require_khmer=True)
        assert data["translator_backend"] == "llm"
        assert "សួស្តីមិត្តភក្តិ" in data["segments"][0]["km_text"]
        return "Local mock OpenAI LLM contract verified", {}
    finally:
        server.shutdown()
        server.server_close()


def _t1_f4_05(d: Path, strict_network: bool = False) -> tuple[str, dict[str, Any]]:
    if not can_reach_network("translate.googleapis.com", 443):
        if strict_network:
            raise AssertionError("Google Translate unreachable")
        raise SkipTest("Offline: translate.googleapis.com unreachable")
    t_json = d / "t.json"
    t_json.write_text(
        json.dumps(
            {
                "source_video": "net.mp4",
                "language": "en",
                "duration": 3.0,
                "segments": [{"start": 0.0, "end": 2.5, "speaker": "SPEAKER_00", "text": "Good morning."}],
            }
        ),
        encoding="utf-8",
    )
    km_json = d / "google_km.json"
    res = run_cli("pipeline.m2_translate", [str(t_json), "-o", str(km_json), "--source-lang", "en", "--backend", "google"], tmp_dir=d)
    if res.returncode != 0 and not strict_network:
        raise SkipTest(f"Google Translate transient error: {res.stderr.strip()}")
    assert res.returncode == 0, f"google translate failed: {res.stderr}"
    data = assert_translated_schema(km_json, expected_count=1, require_khmer=True)
    return f"Google Translate: {data['segments'][0]['km_text']}", {}


# ---------------------------------------------------------------------------
# F5: Khmer TTS & Tempo Fitting
# ---------------------------------------------------------------------------

def _t1_f5_01(d: Path) -> tuple[str, dict[str, Any]]:
    km_json = _write_sample_km_json(d / "km.json", DEMO_SPEECH_MP4, duration=3.5)
    out_wav = d / "dub.wav"
    res = run_cli("pipeline.m3_tts", [str(km_json), "-o", str(out_wav), "--backend", "mms"], tmp_dir=d)
    assert res.returncode == 0, f"m3_tts mms failed: {res.stderr}"
    info = assert_valid_wav(out_wav, expected_rate=24000, expected_channels=1, min_duration=3.45, require_non_silent=True)
    return f"MMS WAV {info['duration']}s (peak={info['peak']})", info


def _t1_f5_02(d: Path) -> tuple[str, dict[str, Any]]:
    km_json = d / "gap_km.json"
    km_json.write_text(
        json.dumps(
            {
                "source_video": "gap.mp4",
                "source_language": "en",
                "target_language": "km",
                "duration": 5.5,
                "translator_backend": "nllb",
                "segments": [
                    {
                        "start": 0.0,
                        "end": 1.0,
                        "speaker": "SPEAKER_00",
                        "source_text": "Medium line",
                        "km_text": "សួស្តី នេះជាការសាកល្បងខ្លីមួយ។",
                    },
                    {
                        "start": 4.2,
                        "end": 5.2,
                        "speaker": "SPEAKER_00",
                        "source_text": "Second",
                        "km_text": "ទីពីរ។",
                    },
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    segs_nofit = d / "segs_nofit"
    segs_fit = d / "segs_fit"
    r1 = run_cli("pipeline.m3_tts", [str(km_json), "-o", str(d / "nofit.wav"), "--segments-dir", str(segs_nofit), "--backend", "mms"], tmp_dir=d)
    assert r1.returncode == 0, f"m3 no-fit failed: {r1.stderr}"
    r2 = run_cli("pipeline.m3_tts", [str(km_json), "-o", str(d / "fit.wav"), "--segments-dir", str(segs_fit), "--backend", "mms", "--fit-gaps"], tmp_dir=d)
    assert r2.returncode == 0, f"m3 fit-gaps failed: {r2.stderr}"
    d1 = assert_valid_wav(segs_nofit / "seg_0000.wav")["duration"]
    d2 = assert_valid_wav(segs_fit / "seg_0000.wav")["duration"]
    assert d2 > d1 + 0.2, f"Expected --fit-gaps seg_0000 ({d2}s) > non-fit ({d1}s)"
    return f"seg_0000 duration: no-fit={d1:.2f}s -> fit-gaps={d2:.2f}s", {}


def _t1_f5_03(d: Path) -> tuple[str, dict[str, Any]]:
    km_json = d / "tight_km.json"
    km_json.write_text(
        json.dumps(
            {
                "source_video": "tight.mp4",
                "source_language": "en",
                "target_language": "km",
                "duration": 0.85,
                "translator_backend": "nllb",
                "segments": [
                    {
                        "start": 0.0,
                        "end": 0.8,
                        "speaker": "SPEAKER_00",
                        "source_text": "Very long sentence",
                        "km_text": "សួស្តី សូមស្វាគមន៍មកកាន់ការសាកល្បងបញ្ចូលសំឡេងជាភាសាខ្មែរដ៏វែងមួយនេះ។",
                    }
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    segs_slow = d / "segs_115"
    segs_fast = d / "segs_250"
    r1 = run_cli("pipeline.m3_tts", [str(km_json), "-o", str(d / "slow.wav"), "--segments-dir", str(segs_slow), "--backend", "mms", "--max-speed", "1.15"], tmp_dir=d)
    assert r1.returncode == 0, f"m3 failed: {r1.stderr}"
    r2 = run_cli("pipeline.m3_tts", [str(km_json), "-o", str(d / "fast.wav"), "--segments-dir", str(segs_fast), "--backend", "mms", "--max-speed", "2.5"], tmp_dir=d)
    assert r2.returncode == 0, f"m3 failed: {r2.stderr}"
    d_slow = assert_valid_wav(segs_slow / "seg_0000.wav")["duration"]
    d_fast = assert_valid_wav(segs_fast / "seg_0000.wav")["duration"]
    assert d_fast < d_slow, f"Expected higher --max-speed to produce shorter audio ({d_fast:.2f}s < {d_slow:.2f}s)"
    return f"max-speed 1.15 -> {d_slow:.2f}s vs 2.5 -> {d_fast:.2f}s", {}


def _t1_f5_04(d: Path, strict_network: bool = False) -> tuple[str, dict[str, Any]]:
    if not can_reach_network("speech.platform.bing.com", 443):
        if strict_network:
            raise AssertionError("Edge TTS endpoint unreachable")
        raise SkipTest("Offline: speech.platform.bing.com unreachable")
    km_json = _write_sample_km_json(d / "edge_km.json", DEMO_SPEECH_MP4, duration=3.5)
    out_wav = d / "edge.wav"
    res = run_cli("pipeline.m3_tts", [str(km_json), "-o", str(out_wav), "--backend", "edge", "--voice", "km-KH-SreymomNeural"], tmp_dir=d)
    if res.returncode != 0 and not strict_network:
        raise SkipTest(f"Edge TTS unavailable/rate-limited: {res.stderr.strip()}")
    assert res.returncode == 0, f"m3 edge failed: {res.stderr}"
    info = assert_valid_wav(out_wav, expected_rate=24000, expected_channels=1, require_non_silent=True)
    return f"Edge TTS WAV {info['duration']}s", info


def _t1_f5_05(d: Path) -> tuple[str, dict[str, Any]]:
    km_json = _write_two_speaker_km_json(d / "two.json", TWO_SPEAKERS_MP4)
    segs_dir = d / "my_segs"
    out_wav = d / "dub.wav"
    res = run_cli("pipeline.m3_tts", [str(km_json), "-o", str(out_wav), "--segments-dir", str(segs_dir), "--backend", "mms"], tmp_dir=d)
    assert res.returncode == 0, f"m3 failed: {res.stderr}"
    for name in ("seg_0000.wav", "seg_0001.wav"):
        assert_valid_wav(segs_dir / name, expected_rate=24000, expected_channels=1, require_non_silent=True)
    return "Per-segment WAVs written and validated", {}


# ---------------------------------------------------------------------------
# F6: Audio Merge, Auto-Ducking & QC
# ---------------------------------------------------------------------------

def _t1_f6_01(d: Path) -> tuple[str, dict[str, Any]]:
    vid = make_tone_video(d / "src.mp4", duration=3.0)
    dub = make_tone_wav(d / "dub.wav", duration=3.0, freq=660.0)
    out_mp4 = d / "out_replace.mp4"
    res = run_cli("pipeline.m4_merge", [str(vid), str(dub), "-o", str(out_mp4)], tmp_dir=d)
    assert res.returncode == 0, f"m4 replace failed: {res.stderr}"
    assert "[replace]" in res.stdout
    info = assert_valid_mp4(out_mp4, expected_duration=3.0, tol_sec=0.5)
    assert_audio_non_silent(out_mp4)
    return f"Replace mode valid MP4 ({info['duration']:.2f}s)", {}


def _t1_f6_02(d: Path) -> tuple[str, dict[str, Any]]:
    vid = make_tone_video(d / "src.mp4", duration=3.0, freq=330)
    dub = make_silent_wav(d / "silent_dub.wav", duration=3.0)
    out_mp4 = d / "out_mix.mp4"
    res = run_cli("pipeline.m4_merge", [str(vid), str(dub), "-o", str(out_mp4), "--bg-volume", "0.2"], tmp_dir=d)
    assert res.returncode == 0, f"m4 mix failed: {res.stderr}"
    assert "[mix(bg=0.2)]" in res.stdout
    assert_valid_mp4(out_mp4, expected_duration=3.0, tol_sec=0.5)
    assert_audio_non_silent(out_mp4)
    return "Mix mode preserved audible background audio", {}


def _t1_f6_03(d: Path) -> tuple[str, dict[str, Any]]:
    vid = make_tone_video(d / "bg_tone.mp4", duration=6.0, freq=440, amp=0.8)
    dub = make_segmented_tone_wav(d / "dub_seg.wav", duration=6.0, tone_start=1.0, tone_end=3.0, freq=1760, amp=0.5)
    out_noduck = d / "noduck.mp4"
    out_duck = d / "duck.mp4"

    r_no = run_cli("pipeline.m4_merge", [str(vid), str(dub), "-o", str(out_noduck), "--bg-volume", "0.5"], tmp_dir=d)
    assert r_no.returncode == 0, f"m4 noduck failed: {r_no.stderr}"
    r_dk = run_cli("pipeline.m4_merge", [str(vid), str(dub), "-o", str(out_duck), "--bg-volume", "0.5", "--duck"], tmp_dir=d)
    assert r_dk.returncode == 0, f"m4 duck failed: {r_dk.stderr}"
    assert "[duck+mix(bg=0.5)]" in r_dk.stdout

    mean_noduck, _ = measure_volume_db(out_noduck, start_sec=1.3, duration_sec=1.4, bandpass_hz=(440, 60))
    mean_duck, _ = measure_volume_db(out_duck, start_sec=1.3, duration_sec=1.4, bandpass_hz=(440, 60))
    assert mean_duck < mean_noduck - 3.0, (
        f"Expected ducked 440Hz BG bed ({mean_duck:.1f} dB) < unducked ({mean_noduck:.1f} dB) by >=3 dB"
    )
    return f"Ducking attenuated 440Hz BG bed: {mean_noduck:.1f} dB -> {mean_duck:.1f} dB", {}


def _t1_f6_04(d: Path) -> tuple[str, dict[str, Any]]:
    vid = make_silent_video(d / "src.mp4", duration=3.0)
    dub = make_tone_wav(d / "dub.wav", duration=3.0, freq=520.0, amp=0.15)
    out_mp4 = d / "norm.mp4"
    res = run_cli("pipeline.m4_merge", [str(vid), str(dub), "-o", str(out_mp4), "--dub-volume", "1.5", "--normalize-dub"], tmp_dir=d)
    assert res.returncode == 0, f"m4 normalize failed: {res.stderr}"
    assert_valid_mp4(out_mp4, expected_duration=3.0, tol_sec=0.5)
    mean_db, _ = assert_audio_non_silent(out_mp4)
    return f"Normalized MP4 mean={mean_db:.1f} dB", {}


def _t1_f6_05(d: Path) -> tuple[str, dict[str, Any]]:
    km_json = _write_sample_km_json(d / "km.json", DEMO_SPEECH_MP4, duration=7.0)
    out_mp4 = d / "qc.mp4"
    res = run_cli(
        "pipeline.run_all",
        [str(DEMO_SPEECH_MP4), "--mode", "render", "--translated-json", str(km_json), "-o", str(out_mp4), "--tts-backend", "mms", "--progress-json"],
        tmp_dir=d,
    )
    assert res.returncode == 0, f"run_all failed: {res.stderr}"
    done = [ev for ev in res.events if ev.get("event") == "done"]
    assert len(done) == 1
    qc = done[0]["qc"]
    assert qc["status"] in {"pass", "warn"}, f"QC failed: {qc}"
    metrics = qc["metrics"]
    assert metrics["videoStreams"] == 1 and metrics["audioStreams"] == 1
    assert float(metrics["peakDb"]) > -60.0
    return f"QC {qc['status']}: {qc.get('summary')}", metrics


# ---------------------------------------------------------------------------
# F7: Optional Vocal Removal & Cache Isolation
# ---------------------------------------------------------------------------

def _t1_f7_01(d: Path) -> tuple[str, dict[str, Any]]:
    vid = make_silent_video(d / "silent_src.mp4", duration=3.0)
    dub = make_silent_wav(d / "silent_dub.wav", duration=3.0)
    inst = make_tone_wav(d / "inst.wav", duration=3.0, freq=330.0, amp=0.5, sample_rate=44100, channels=2)
    out_mp4 = d / "ext_bg.mp4"
    res = run_cli("pipeline.m4_merge", [str(vid), str(dub), "-o", str(out_mp4), "--bg-audio", str(inst), "--bg-volume", "0.3"], tmp_dir=d)
    assert res.returncode == 0, f"m4 bg-audio failed: {res.stderr}"
    assert_valid_mp4(out_mp4, expected_duration=3.0, tol_sec=0.5)
    mean_db, _ = assert_audio_non_silent(out_mp4)
    return f"External instrumental mixed (mean={mean_db:.1f} dB)", {}


def _ensure_vocal_prereq(strict_network: bool) -> None:
    if not has_vocal_model() and not can_reach_network("github.com", 443):
        msg = "UVR-MDX-NET-Inst_HQ_3.onnx not cached and offline"
        if strict_network:
            raise AssertionError(msg)
        raise SkipTest(msg)


def _t1_f7_02(d: Path, strict_network: bool = False) -> tuple[str, dict[str, Any]]:
    _ensure_vocal_prereq(strict_network)
    src_vid = make_speech_music_video(d / "speech_music.mp4", speech_source=DEMO_SPEECH_MP4)
    km_json = _write_sample_km_json(d / "km.json", src_vid, duration=7.0)
    out_mp4 = d / "out_voc.mp4"
    res = run_cli(
        "pipeline.run_all",
        [str(src_vid), "--mode", "render", "--translated-json", str(km_json), "-o", str(out_mp4), "--tts-backend", "mms", "--bg-volume", "0.25", "--remove-vocals", "--progress-json"],
        tmp_dir=d,
        timeout_sec=300,
    )
    assert res.returncode == 0, f"remove-vocals failed: {res.stderr}"
    voc_cache = list((d / "tmp_root" / "khmer_dub_mix_cache" / "vocals").glob("instrumental_*.wav"))
    assert len(voc_cache) == 1 and voc_cache[0].stat().st_size > 44
    assert_valid_mp4(out_mp4, expected_duration=7.0, tol_sec=1.0)
    return f"Vocal separation created cache {voc_cache[0].name}", res.stage_timings


def _t1_f7_03(d: Path, strict_network: bool = False) -> tuple[str, dict[str, Any]]:
    _ensure_vocal_prereq(strict_network)
    src_vid = make_speech_music_video(d / "speech_music.mp4", speech_source=DEMO_SPEECH_MP4)
    km_json = _write_sample_km_json(d / "km.json", src_vid, duration=7.0)

    r1 = run_cli(
        "pipeline.run_all",
        [str(src_vid), "--mode", "render", "--translated-json", str(km_json), "-o", str(d / "out1.mp4"), "--tts-backend", "mms", "--bg-volume", "0.25", "--remove-vocals", "--progress-json"],
        tmp_dir=d,
        timeout_sec=300,
    )
    assert r1.returncode == 0, f"first remove-vocals failed: {r1.stderr}"
    labels1 = [ev.get("label", "") for ev in r1.events if ev.get("event") == "stage"]
    assert any("vocal" in lb.lower() for lb in labels1), f"Expected vocal removal stage on cold run: {labels1}"

    r2 = run_cli(
        "pipeline.run_all",
        [str(src_vid), "--mode", "render", "--translated-json", str(km_json), "-o", str(d / "out2.mp4"), "--tts-backend", "mms", "--bg-volume", "0.25", "--remove-vocals", "--progress-json"],
        tmp_dir=d,
        timeout_sec=180,
    )
    assert r2.returncode == 0, f"second remove-vocals failed: {r2.stderr}"
    labels2 = [ev.get("label", "") for ev in r2.events if ev.get("event") == "stage"]
    assert not any("vocal" in lb.lower() for lb in labels2), f"Warm cache run should skip vocal stage: {labels2}"
    return "Warm instrumental cache reused on second render", {}


def _t1_f7_04(d: Path) -> tuple[str, dict[str, Any]]:
    """True requirement check: --diarize then --diarize --remove-vocals MUST NOT reuse stale non-isolated ASR cache."""
    out1 = d / "prep1.json"
    out2 = d / "prep2.json"
    r1 = run_cli(
        "pipeline.run_all",
        [str(TWO_SPEAKERS_MP4), "--mode", "prepare", "--translated-json", str(out1), "--source-lang", "en", "--asr-model", "small", "--diarize", "--translate-backend", "nllb"],
        tmp_dir=d,
    )
    assert r1.returncode == 0, f"prepare 1 failed: {r1.stderr}"

    r2 = run_cli(
        "pipeline.run_all",
        [str(TWO_SPEAKERS_MP4), "--mode", "prepare", "--translated-json", str(out2), "--source-lang", "en", "--asr-model", "small", "--diarize", "--remove-vocals", "--translate-backend", "nllb"],
        tmp_dir=d,
        timeout_sec=300,
    )
    assert r2.returncode == 0, f"prepare 2 failed: {r2.stderr}"
    assert "[m1] Using cached transcript" not in r2.stderr, (
        "BUG DETECTED: run_all --diarize --remove-vocals reused stale non-isolated ASR cache from prior --diarize run!"
    )
    return "ASR cache properly isolated by remove_vocals flag", {}


def _t1_f7_05(d: Path) -> tuple[str, dict[str, Any]]:
    km_json = _write_sample_km_json(d / "km.json", DEMO_SPEECH_MP4, duration=7.0)
    out_mp4 = d / "no_bg_voc.mp4"
    res = run_cli(
        "pipeline.run_all",
        [str(DEMO_SPEECH_MP4), "--mode", "render", "--translated-json", str(km_json), "-o", str(out_mp4), "--tts-backend", "mms", "--remove-vocals", "--bg-volume", "0.0", "--progress-json"],
        tmp_dir=d,
    )
    assert res.returncode == 0, f"render failed: {res.stderr}"
    labels = [ev.get("label", "") for ev in res.events if ev.get("event") == "stage"]
    assert not any("vocal" in lb.lower() for lb in labels), f"Should skip vocal removal when bg-volume==0: {labels}"
    voc_dir = d / "tmp_root" / "khmer_dub_mix_cache" / "vocals"
    assert not voc_dir.exists() or not list(voc_dir.glob("*.wav")), "No vocal cache should be created when bg-volume==0"
    return "Skipped vocal separation cleanly when bg-volume=0.0", {}


# ---------------------------------------------------------------------------
# F8: Optional Subtitles & Blur Cover
# ---------------------------------------------------------------------------

def _t1_f8_01(d: Path) -> tuple[str, dict[str, Any]]:
    km_json = _write_sample_km_json(d / "km.json", DEMO_SPEECH_MP4, duration=7.0)
    out_mp4 = d / "subbed.mp4"
    res = run_cli(
        "pipeline.run_all",
        [str(DEMO_SPEECH_MP4), "--mode", "render", "--translated-json", str(km_json), "-o", str(out_mp4), "--tts-backend", "mms", "--export-subtitles", "srt", "--dual-subtitles"],
        tmp_dir=d,
    )
    assert res.returncode == 0, f"export srt failed: {res.stderr}"
    srt_text = assert_subtitle_valid(out_mp4.with_suffix(".srt"), "srt", min_cues=1)
    assert KHMER_SCRIPT_RE.search(srt_text) and "Hello welcome to the Khmer dubbing test." in srt_text
    return "Exported dual-language SRT", {}


def _t1_f8_02(d: Path) -> tuple[str, dict[str, Any]]:
    km_json = _write_sample_km_json(d / "km.json", DEMO_SPEECH_MP4, duration=7.0)
    r_vtt = run_cli(
        "pipeline.run_all",
        [str(DEMO_SPEECH_MP4), "--mode", "render", "--translated-json", str(km_json), "-o", str(d / "v.mp4"), "--tts-backend", "mms", "--export-subtitles", "vtt"],
        tmp_dir=d,
    )
    assert r_vtt.returncode == 0, f"vtt failed: {r_vtt.stderr}"
    assert_subtitle_valid(d / "v.vtt", "vtt", min_cues=1)

    r_ass = run_cli(
        "pipeline.run_all",
        [str(DEMO_SPEECH_MP4), "--mode", "render", "--translated-json", str(km_json), "-o", str(d / "a.mp4"), "--tts-backend", "mms", "--export-subtitles", "ass", "--subtitle-style", "karaoke"],
        tmp_dir=d,
    )
    assert r_ass.returncode == 0, f"ass failed: {r_ass.stderr}"
    ass_text = assert_subtitle_valid(d / "a.ass", "ass", min_cues=1)
    assert "\\kf" in ass_text, "Expected \\kf karaoke timing tags in ASS"
    return "Exported valid VTT and Karaoke ASS", {}


def _t1_f8_03(d: Path) -> tuple[str, dict[str, Any]]:
    src = make_patterned_video(d / "pat.mp4", duration=3.0)
    km_json = _write_sample_km_json(d / "km.json", src, duration=3.0)
    out_mp4 = d / "burned.mp4"
    res = run_cli(
        "pipeline.run_all",
        [
            str(src),
            "--mode", "render",
            "--translated-json", str(km_json),
            "-o", str(out_mp4),
            "--tts-backend", "mms",
            "--burn-subtitles",
            "--subtitle-style", "karaoke",
            "--subtitle-box",
            "--subtitle-position", "top",
            "--subtitle-font-size", "24",
        ],
        tmp_dir=d,
    )
    assert res.returncode == 0, f"burn failed: {res.stderr}"
    info = assert_valid_mp4(out_mp4, expected_duration=3.0, tol_sec=0.5)
    assert info["video_streams"][0]["codec_name"] == "h264"
    mad = assert_blur_effect(src, out_mp4, time_sec=1.0, region={"x": 0.05, "y": 0.0, "w": 0.9, "h": 0.3}, min_mean_abs_diff=0.5)
    return f"Burned top karaoke box subs (top diff={mad:.2f})", {}


def _t1_f8_04(d: Path) -> tuple[str, dict[str, Any]]:
    src = make_patterned_video(d / "pat.mp4", duration=3.0)
    km_json = _write_sample_km_json(d / "km.json", src, duration=3.0)
    out_mp4 = d / "blurred.mp4"
    region = {"enabled": True, "x": 0.0, "y": 0.78, "w": 1.0, "h": 0.18, "mode": "blur", "strength": 16}
    res = run_cli(
        "pipeline.run_all",
        [str(src), "--mode", "render", "--translated-json", str(km_json), "-o", str(out_mp4), "--tts-backend", "mms", "--blur-region", json.dumps(region)],
        tmp_dir=d,
    )
    assert res.returncode == 0, f"blur failed: {res.stderr}"
    assert_valid_mp4(out_mp4, expected_duration=3.0, tol_sec=0.5)
    mad = assert_blur_effect(src, out_mp4, time_sec=1.0, region=region, min_mean_abs_diff=1.0)
    return f"Blur region applied (MAD={mad:.2f})", {}


def _t1_f8_05(d: Path) -> tuple[str, dict[str, Any]]:
    src = make_tone_video(d / "white.mp4", duration=3.0, bg_color="white")
    km_json = _write_sample_km_json(d / "km.json", src, duration=3.0)
    out_mp4 = d / "solid.mp4"
    region = {"enabled": True, "x": 0.05, "y": 0.05, "w": 0.3, "h": 0.15, "mode": "solid"}
    res = run_cli(
        "pipeline.run_all",
        [str(src), "--mode", "render", "--translated-json", str(km_json), "-o", str(out_mp4), "--tts-backend", "mms", "--blur-region", json.dumps(region)],
        tmp_dir=d,
    )
    assert res.returncode == 0, f"solid cover failed: {res.stderr}"
    assert_valid_mp4(out_mp4, expected_duration=3.0, tol_sec=0.5)
    luma, _ = extract_frame_region_stats(out_mp4, 1.0, 0.08, 0.07, 0.2, 0.1)
    assert luma < 45.0, f"Expected dark solid cover in top-left, got mean luma={luma:.1f}"
    return f"Solid mask mean luma={luma:.1f} (<45)", {}


def get_tier1_cases(strict_network: bool = False) -> list[tuple[str, str, Callable[[Path], tuple[str, dict[str, Any]]]]]:
    return [
        ("T1_F1_01", "F1", _t1_f1_01),
        ("T1_F1_02", "F1", _t1_f1_02),
        ("T1_F1_03", "F1", _t1_f1_03),
        ("T1_F1_04", "F1", _t1_f1_04),
        ("T1_F1_05", "F1", _t1_f1_05),
        ("T1_F1_06", "F1", _t1_f1_06),
        ("T1_F2_01", "F2", _t1_f2_01),
        ("T1_F2_02", "F2", _t1_f2_02),
        ("T1_F2_03", "F2", _t1_f2_03),
        ("T1_F2_04", "F2", lambda d: _t1_f2_04(d, strict_network=strict_network)),
        ("T1_F2_05", "F2", _t1_f2_05),
        ("T1_F3_01", "F3", _t1_f3_01),
        ("T1_F3_02", "F3", _t1_f3_02),
        ("T1_F3_03", "F3", _t1_f3_03),
        ("T1_F3_04", "F3", _t1_f3_04),
        ("T1_F3_05", "F3", _t1_f3_05),
        ("T1_F4_01", "F4", _t1_f4_01),
        ("T1_F4_02", "F4", _t1_f4_02),
        ("T1_F4_03", "F4", _t1_f4_03),
        ("T1_F4_04", "F4", _t1_f4_04),
        ("T1_F4_05", "F4", lambda d: _t1_f4_05(d, strict_network=strict_network)),
        ("T1_F5_01", "F5", _t1_f5_01),
        ("T1_F5_02", "F5", _t1_f5_02),
        ("T1_F5_03", "F5", _t1_f5_03),
        ("T1_F5_04", "F5", lambda d: _t1_f5_04(d, strict_network=strict_network)),
        ("T1_F5_05", "F5", _t1_f5_05),
        ("T1_F6_01", "F6", _t1_f6_01),
        ("T1_F6_02", "F6", _t1_f6_02),
        ("T1_F6_03", "F6", _t1_f6_03),
        ("T1_F6_04", "F6", _t1_f6_04),
        ("T1_F6_05", "F6", _t1_f6_05),
        ("T1_F7_01", "F7", _t1_f7_01),
        ("T1_F7_02", "F7", lambda d: _t1_f7_02(d, strict_network=strict_network)),
        ("T1_F7_03", "F7", lambda d: _t1_f7_03(d, strict_network=strict_network)),
        ("T1_F7_04", "F7", _t1_f7_04),
        ("T1_F7_05", "F7", _t1_f7_05),
        ("T1_F8_01", "F8", _t1_f8_01),
        ("T1_F8_02", "F8", _t1_f8_02),
        ("T1_F8_03", "F8", _t1_f8_03),
        ("T1_F8_04", "F8", _t1_f8_04),
        ("T1_F8_05", "F8", _t1_f8_05),
    ]


def run_tier1(
    base_work_dir: Path,
    feature_filter: str | None = None,
    keep_artifacts: bool = False,
    strict_network: bool = False,
) -> list[TestResult]:
    results: list[TestResult] = []
    for name, feat, fn in get_tier1_cases(strict_network=strict_network):
        if feature_filter and feat != feature_filter:
            continue
        res = run_test_case(name, 1, feat, fn, base_work_dir, keep_artifacts=keep_artifacts)
        results.append(res)
    return results
