"""Tier 3 E2E tests: Cross-feature pairwise combinations (>= 8 combinations)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

from tests.e2e.helpers import (
    DEMO_SPEECH_MP4,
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
    make_patterned_video,
    make_speech_music_video,
    make_synthetic_srt,
    make_tone_video,
    make_zero_audio_video,
    run_cli,
    run_test_case,
)


def _t3_01(d: Path) -> tuple[str, dict[str, Any]]:
    """Diarize + Duck + Fit-Gaps (full)."""
    wdir = d / "work"
    out_mp4 = d / "out_t3_01.mp4"
    res = run_cli(
        "pipeline.run_all",
        [
            str(TWO_SPEAKERS_MP4),
            "-o", str(out_mp4),
            "--work-dir", str(wdir),
            "--source-lang", "en",
            "--asr-model", "small",
            "--diarize",
            "--num-speakers", "2",
            "--translate-backend", "nllb",
            "--tts-backend", "mms",
            "--bg-volume", "0.2",
            "--duck",
            "--fit-gaps",
            "--progress-json",
        ],
        tmp_dir=d,
        timeout_sec=240,
    )
    assert res.returncode == 0, f"T3_01 failed: {res.stderr}"
    done = [ev for ev in res.events if ev.get("event") == "done"]
    assert len(done) == 1
    assert done[0]["qc"]["status"] in {"pass", "warn"}
    t_data = assert_transcript_schema(wdir / "transcript.json", expect_diarized=True)
    assert len({s["speaker"] for s in t_data["segments"]}) >= 2
    assert_valid_mp4(out_mp4, expected_duration=12.0, tol_sec=1.5)
    assert_audio_non_silent(out_mp4)
    return "Diarize + Duck + Fit-Gaps full pipeline passed", res.stage_timings


def _t3_02(d: Path) -> tuple[str, dict[str, Any]]:
    """Prepare -> Edit JSON -> Render + Speaker Voices + Export SRT."""
    km_json = d / "prepared.json"
    r_prep = run_cli(
        "pipeline.run_all",
        [
            str(TWO_SPEAKERS_MP4),
            "--mode", "prepare",
            "--translated-json", str(km_json),
            "--source-lang", "en",
            "--asr-model", "small",
            "--diarize",
            "--translate-backend", "nllb",
        ],
        tmp_dir=d,
        timeout_sec=240,
    )
    assert r_prep.returncode == 0, f"T3_02 prepare failed: {r_prep.stderr}"
    payload = assert_translated_schema(km_json, require_khmer=True)
    edited_marker = "កែសម្រួលដោយដៃ សួស្តី។"
    payload["segments"][0]["km_text"] = edited_marker
    km_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    out_mp4 = d / "rendered.mp4"
    sv = json.dumps({"SPEAKER_00": "km-KH-PisethNeural", "SPEAKER_01": "km-KH-SreymomNeural"})
    r_ren = run_cli(
        "pipeline.run_all",
        [
            str(TWO_SPEAKERS_MP4),
            "--mode", "render",
            "--translated-json", str(km_json),
            "-o", str(out_mp4),
            "--tts-backend", "mms",
            "--speaker-voices", sv,
            "--export-subtitles", "srt",
        ],
        tmp_dir=d,
        timeout_sec=240,
    )
    assert r_ren.returncode == 0, f"T3_02 render failed: {r_ren.stderr}"
    assert_valid_mp4(out_mp4, expected_duration=12.0, tol_sec=1.5)
    srt_txt = assert_subtitle_valid(out_mp4.with_suffix(".srt"), "srt", min_cues=1)
    assert edited_marker in srt_txt, "Edited km_text not reflected in exported SRT"
    return "Prepare -> Edit -> Render + Speaker Voices + SRT passed", {}


def _t3_03(d: Path) -> tuple[str, dict[str, Any]]:
    """Burn Subtitles (capcut) + Dual + Blur (blur)."""
    src = make_patterned_video(d / "pat.mp4", duration=3.0)
    km_json = d / "km.json"
    km_json.write_text(
        json.dumps(
            {
                "source_video": str(src),
                "source_language": "en",
                "target_language": "km",
                "duration": 3.0,
                "translator_backend": "nllb",
                "segments": [
                    {
                        "start": 0.2,
                        "end": 2.6,
                        "speaker": "SPEAKER_00",
                        "source_text": "Dual subtitle line",
                        "km_text": "សួស្តី។",
                    }
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    out_mp4 = d / "capcut_blur.mp4"
    region = {"enabled": True, "x": 0.0, "y": 0.78, "w": 1.0, "h": 0.18, "mode": "blur", "strength": 16}
    res = run_cli(
        "pipeline.run_all",
        [
            str(src),
            "--mode", "render",
            "--translated-json", str(km_json),
            "-o", str(out_mp4),
            "--tts-backend", "mms",
            "--burn-subtitles",
            "--subtitle-style", "capcut",
            "--dual-subtitles",
            "--blur-region", json.dumps(region),
        ],
        tmp_dir=d,
    )
    assert res.returncode == 0, f"T3_03 failed: {res.stderr}"
    info = assert_valid_mp4(out_mp4, expected_duration=3.0, tol_sec=0.5)
    assert info["video_streams"][0]["codec_name"] == "h264"
    mad = assert_blur_effect(src, out_mp4, time_sec=1.0, region=region, min_mean_abs_diff=1.0)
    return f"CapCut burn + dual + blur passed (MAD={mad:.2f})", {}


def _t3_04(d: Path) -> tuple[str, dict[str, Any]]:
    """Export ASS (karaoke) + Burn + Top + Box."""
    src = make_patterned_video(d / "pat.mp4", duration=3.0)
    km_json = d / "km.json"
    km_json.write_text(
        json.dumps(
            {
                "source_video": str(src),
                "source_language": "en",
                "target_language": "km",
                "duration": 3.0,
                "translator_backend": "nllb",
                "segments": [
                    {
                        "start": 0.2,
                        "end": 2.6,
                        "speaker": "SPEAKER_00",
                        "source_text": "Top karaoke",
                        "km_text": "សួស្តី។",
                    }
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    out_mp4 = d / "karaoke_top.mp4"
    res = run_cli(
        "pipeline.run_all",
        [
            str(src),
            "--mode", "render",
            "--translated-json", str(km_json),
            "-o", str(out_mp4),
            "--tts-backend", "mms",
            "--export-subtitles", "ass",
            "--burn-subtitles",
            "--subtitle-style", "karaoke",
            "--subtitle-position", "top",
            "--subtitle-box",
            "--subtitle-font-size", "22",
            "--progress-json",
        ],
        tmp_dir=d,
    )
    assert res.returncode == 0, f"T3_04 failed: {res.stderr}"
    ass_path = out_mp4.with_suffix(".ass")
    ass_txt = assert_subtitle_valid(ass_path, "ass", min_cues=1)
    assert "\\kf" in ass_txt
    assert ",8," in ass_txt, "Expected top alignment (8) in ASS style"
    assert ",3,0,0,0,0," in ass_txt, "Expected BorderStyle=3 in ASS style"
    done = [ev for ev in res.events if ev.get("event") == "done"]
    assert done and done[0].get("subtitles_path") == str(ass_path.resolve())
    assert_valid_mp4(out_mp4, expected_duration=3.0, tol_sec=0.5)
    return "Export ASS karaoke + burn + top + box passed", {}


def _t3_05(d: Path) -> tuple[str, dict[str, Any]]:
    """Subtitle Input + Glossary + Normalize Dub + Dub Volume."""
    srt = make_synthetic_srt(d / "in.srt", [(0.2, 4.0, "Welcome to the pipeline dubbing demo.")])
    wdir = d / "work"
    out_mp4 = d / "out_gloss.mp4"
    res = run_cli(
        "pipeline.run_all",
        [
            str(DEMO_SPEECH_MP4),
            "-o", str(out_mp4),
            "--work-dir", str(wdir),
            "--subtitle-input", str(srt),
            "--source-lang", "en",
            "--translate-backend", "nllb",
            "--glossary", json.dumps({"pipeline": "បំពង់"}),
            "--tts-backend", "mms",
            "--normalize-dub",
            "--dub-volume", "1.3",
        ],
        tmp_dir=d,
    )
    assert res.returncode == 0, f"T3_05 failed: {res.stderr}"
    km_data = assert_translated_schema(wdir / "translated_km.json", expected_count=1)
    assert "បំពង់" in km_data["segments"][0]["km_text"]
    assert_valid_mp4(out_mp4, expected_duration=7.0, tol_sec=1.0)
    assert_audio_non_silent(out_mp4)
    return "Subtitle input + Glossary + Normalize + Dub volume passed", {}


def _t3_06(d: Path, strict_network: bool = False) -> tuple[str, dict[str, Any]]:
    """Vocal Removal + Duck + Subtitles Export."""
    if not has_vocal_model() and not can_reach_network("github.com", 443):
        msg = "UVR-MDX-NET-Inst_HQ_3.onnx not cached and offline"
        if strict_network:
            raise AssertionError(msg)
        raise SkipTest(msg)
    src = make_speech_music_video(d / "speech_music.mp4", speech_source=DEMO_SPEECH_MP4)
    km_json = d / "km.json"
    km_json.write_text(
        json.dumps(
            {
                "source_video": str(src),
                "source_language": "en",
                "target_language": "km",
                "duration": 7.0,
                "translator_backend": "nllb",
                "segments": [
                    {"start": 0.2, "end": 5.5, "speaker": "SPEAKER_00", "source_text": "Hello", "km_text": "សួស្តី សូមស្វាគមន៍។"}
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    out_mp4 = d / "voc_duck.mp4"
    res = run_cli(
        "pipeline.run_all",
        [
            str(src),
            "--mode", "render",
            "--translated-json", str(km_json),
            "-o", str(out_mp4),
            "--tts-backend", "mms",
            "--remove-vocals",
            "--bg-volume", "0.25",
            "--duck",
            "--export-subtitles", "srt",
        ],
        tmp_dir=d,
        timeout_sec=300,
    )
    assert res.returncode == 0, f"T3_06 failed: {res.stderr}"
    assert_valid_mp4(out_mp4, expected_duration=7.0, tol_sec=1.0)
    assert_subtitle_valid(out_mp4.with_suffix(".srt"), "srt", min_cues=1)
    return "Vocal removal + Duck + SRT export passed", {}


def _t3_07(d: Path) -> tuple[str, dict[str, Any]]:
    """Zero-Audio Video + Burn Subtitles + Blur (solid) + Mix BG Requested."""
    no_aud = make_zero_audio_video(d / "no_aud.mp4", duration=3.0, bg_color="white")
    km_json = d / "km.json"
    km_json.write_text(
        json.dumps(
            {
                "source_video": str(no_aud),
                "source_language": "en",
                "target_language": "km",
                "duration": 3.0,
                "translator_backend": "nllb",
                "segments": [
                    {"start": 0.2, "end": 2.4, "speaker": "SPEAKER_00", "source_text": "Hi", "km_text": "សួស្តី។"}
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    out_mp4 = d / "no_aud_burn_solid.mp4"
    region = {"enabled": True, "x": 0.0, "y": 0.0, "w": 0.25, "h": 0.12, "mode": "solid"}
    res = run_cli(
        "pipeline.run_all",
        [
            str(no_aud),
            "--mode", "render",
            "--translated-json", str(km_json),
            "-o", str(out_mp4),
            "--tts-backend", "mms",
            "--bg-volume", "0.2",
            "--duck",
            "--remove-vocals",
            "--burn-subtitles",
            "--blur-region", json.dumps(region),
        ],
        tmp_dir=d,
    )
    assert res.returncode == 0, f"T3_07 failed: {res.stderr}"
    assert_valid_mp4(out_mp4, expected_duration=3.0, tol_sec=0.5)
    assert_audio_non_silent(out_mp4)
    luma, _ = extract_frame_region_stats(out_mp4, 1.0, 0.02, 0.02, 0.2, 0.08)
    assert luma < 45.0, f"Expected dark solid box on zero-audio video, got luma={luma:.1f}"
    return "Zero-audio + Burn + Solid Blur + BG flags handled cleanly", {}


def _t3_08(d: Path) -> tuple[str, dict[str, Any]]:
    """Diarize + Remove-Vocals + Prepare + Progress-JSON."""
    out_json = d / "prep_voc.json"
    res = run_cli(
        "pipeline.run_all",
        [
            str(TWO_SPEAKERS_MP4),
            "--mode", "prepare",
            "--translated-json", str(out_json),
            "--source-lang", "en",
            "--asr-model", "small",
            "--diarize",
            "--remove-vocals",
            "--translate-backend", "nllb",
            "--progress-json",
        ],
        tmp_dir=d,
        timeout_sec=300,
    )
    assert res.returncode == 0, f"T3_08 failed: {res.stderr}"
    assert_translated_schema(out_json, require_khmer=True)
    prep_ev = [ev for ev in res.events if ev.get("event") == "prepared"]
    assert len(prep_ev) == 1
    return "Diarize + Remove-Vocals + Prepare + Progress-JSON passed", {}


def _t3_09(d: Path) -> tuple[str, dict[str, Any]]:
    """m3_tts --backend all with --fit-gaps + --speaker-voices."""
    km_json = d / "two_spk.json"
    km_json.write_text(
        json.dumps(
            {
                "source_video": str(TWO_SPEAKERS_MP4),
                "source_language": "en",
                "target_language": "km",
                "duration": 6.0,
                "translator_backend": "nllb",
                "segments": [
                    {"start": 0.0, "end": 2.0, "speaker": "SPEAKER_00", "source_text": "One", "km_text": "សួស្តី អ្នកទីមួយ។"},
                    {"start": 2.5, "end": 4.5, "speaker": "SPEAKER_01", "source_text": "Two", "km_text": "សួស្តី អ្នកទីពីរ។"},
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    out_base = d / "multi" / "out.wav"
    res = run_cli(
        "pipeline.m3_tts",
        [
            str(km_json),
            "-o", str(out_base),
            "--backend", "all",
            "--fit-gaps",
            "--speaker-voices", '{"SPEAKER_00":"km-KH-PisethNeural"}',
        ],
        tmp_dir=d,
        timeout_sec=180,
    )
    assert res.returncode == 0, f"T3_09 failed (expected >=1 backend ok): {res.stderr}"
    mms_wav = out_base.parent / "dubbed_mms.wav"
    assert_valid_wav(mms_wav, expected_rate=24000, expected_channels=1, require_non_silent=True)
    return "m3_tts --backend all produced valid dubbed_mms.wav", {}


def get_tier3_cases(strict_network: bool = False) -> list[tuple[str, str, Callable[[Path], tuple[str, dict[str, Any]]]]]:
    return [
        ("T3_01", "F1,F2,F3,F5,F6", _t3_01),
        ("T3_02", "F1,F3,F4,F5,F6,F8", _t3_02),
        ("T3_03", "F1,F6,F8", _t3_03),
        ("T3_04", "F1,F6,F8", _t3_04),
        ("T3_05", "F1,F4,F5,F6", _t3_05),
        ("T3_06", "F1,F6,F7,F8", lambda d: _t3_06(d, strict_network=strict_network)),
        ("T3_07", "F2,F6,F7,F8", _t3_07),
        ("T3_08", "F1,F2,F3,F7", _t3_08),
        ("T3_09", "F3,F5", _t3_09),
    ]


def run_tier3(
    base_work_dir: Path,
    feature_filter: str | None = None,
    keep_artifacts: bool = False,
    strict_network: bool = False,
) -> list[TestResult]:
    results: list[TestResult] = []
    for name, feat, fn in get_tier3_cases(strict_network=strict_network):
        if feature_filter and feature_filter not in feat.split(","):
            continue
        res = run_test_case(name, 3, feat, fn, base_work_dir, keep_artifacts=keep_artifacts)
        results.append(res)
    return results
