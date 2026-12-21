"""Tier 4 E2E tests: Real-world application workloads (Scenarios 1-4 default + Scenario 5 via --ep01/--profile-ep01)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from tests.e2e.helpers import (
    DEFAULT_EP01_PATH,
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
    can_reach_network,
    has_vocal_model,
    make_speech_music_video,
    make_subclip,
    probe_media,
    run_cli,
    run_test_case,
)


def _t4_01(d: Path) -> tuple[str, dict[str, Any]]:
    """Scenario 1: Two-speaker studio dubbing on samples/two_speakers.mp4."""
    wdir = d / "work"
    out_mp4 = d / "two_speakers_dubbed.mp4"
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
            "--bg-volume", "0.15",
            "--duck",
            "--fit-gaps",
            "--progress-json",
        ],
        tmp_dir=d,
        timeout_sec=300,
    )
    assert res.returncode == 0, f"T4_01 failed: {res.stderr}"
    t_data = assert_transcript_schema(wdir / "transcript.json", expect_diarized=True)
    speakers = {s["speaker"] for s in t_data["segments"]}
    assert len(speakers) >= 2, f"Expected >= 2 speakers, got {speakers}"
    km_data = assert_translated_schema(wdir / "translated_km.json", expected_count=len(t_data["segments"]), require_khmer=True)
    info = assert_valid_mp4(out_mp4, expected_duration=12.0, tol_sec=1.5)
    assert_audio_non_silent(out_mp4)
    done = [ev for ev in res.events if ev.get("event") == "done"]
    assert done and done[0]["qc"]["status"] in {"pass", "warn"}
    return (
        f"2-speaker studio dubbing ({info['duration']:.2f}s, speakers={sorted(speakers)}, segs={len(km_data['segments'])})",
        res.stage_timings,
    )


def _t4_02(d: Path) -> tuple[str, dict[str, Any]]:
    """Scenario 2: Single-speaker prepare -> inspect/edit -> render + dual SRT."""
    km_json = d / "demo_km.json"
    r_prep = run_cli(
        "pipeline.run_all",
        [
            str(DEMO_SPEECH_MP4),
            "--mode", "prepare",
            "--translated-json", str(km_json),
            "--source-lang", "en",
            "--asr-model", "small",
            "--translate-backend", "nllb",
            "--progress-json",
        ],
        tmp_dir=d,
        timeout_sec=180,
    )
    assert r_prep.returncode == 0, f"T4_02 prepare failed: {r_prep.stderr}"
    payload = assert_translated_schema(km_json, require_khmer=True)
    edited = "សួស្តី នេះជាការកែសម្រួលសម្រាប់ឈុតសាកល្បង។"
    payload["segments"][0]["km_text"] = edited
    km_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    out_mp4 = d / "demo_dubbed.mp4"
    r_ren = run_cli(
        "pipeline.run_all",
        [
            str(DEMO_SPEECH_MP4),
            "--mode", "render",
            "--translated-json", str(km_json),
            "-o", str(out_mp4),
            "--tts-backend", "mms",
            "--export-subtitles", "srt",
            "--dual-subtitles",
            "--progress-json",
        ],
        tmp_dir=d,
        timeout_sec=180,
    )
    assert r_ren.returncode == 0, f"T4_02 render failed: {r_ren.stderr}"
    info = assert_valid_mp4(out_mp4, expected_duration=7.0, tol_sec=1.0)
    assert_audio_non_silent(out_mp4)
    srt_txt = assert_subtitle_valid(out_mp4.with_suffix(".srt"), "srt", min_cues=1)
    assert edited in srt_txt
    return f"Prepare -> Edit -> Render + Dual SRT ({info['duration']:.2f}s)", {
        "prepare_timings": r_prep.stage_timings,
        "render_timings": r_ren.stage_timings,
    }


def _t4_03(d: Path) -> tuple[str, dict[str, Any]]:
    """Scenario 3: Full studio + CapCut burn + blur cover + ASS export."""
    wdir = d / "work"
    out_mp4 = d / "studio_capcut_blur.mp4"
    region = {"enabled": True, "x": 0.0, "y": 0.80, "w": 1.0, "h": 0.16, "mode": "blur", "strength": 16}
    res = run_cli(
        "pipeline.run_all",
        [
            str(TWO_SPEAKERS_MP4),
            "-o", str(out_mp4),
            "--work-dir", str(wdir),
            "--source-lang", "en",
            "--asr-model", "small",
            "--diarize",
            "--translate-backend", "nllb",
            "--tts-backend", "mms",
            "--bg-volume", "0.2",
            "--duck",
            "--export-subtitles", "ass",
            "--dual-subtitles",
            "--burn-subtitles",
            "--subtitle-style", "capcut",
            "--blur-region", json.dumps(region),
            "--progress-json",
        ],
        tmp_dir=d,
        timeout_sec=300,
    )
    assert res.returncode == 0, f"T4_03 failed: {res.stderr}"
    info = assert_valid_mp4(out_mp4, expected_duration=12.0, tol_sec=1.5)
    assert_audio_non_silent(out_mp4)
    ass_txt = assert_subtitle_valid(out_mp4.with_suffix(".ass"), "ass", min_cues=1)
    assert "\\fscx" in ass_txt
    assert_blur_effect(TWO_SPEAKERS_MP4, out_mp4, time_sec=2.0, region=region, min_mean_abs_diff=0.2)
    done = [ev for ev in res.events if ev.get("event") == "done"]
    assert done and done[0]["qc"]["status"] in {"pass", "warn"}
    return f"Studio + CapCut burn + blur + ASS ({info['duration']:.2f}s)", res.stage_timings


def _t4_04(d: Path, strict_network: bool = False) -> tuple[str, dict[str, Any]]:
    """Scenario 4: Speech-over-music vocal removal + duck + SRT export."""
    if not has_vocal_model() and not can_reach_network("github.com", 443):
        msg = "UVR-MDX-NET-Inst_HQ_3.onnx not cached and offline"
        if strict_network:
            raise AssertionError(msg)
        raise SkipTest(msg)

    src = make_speech_music_video(d / "speech_music.mp4", speech_source=DEMO_SPEECH_MP4)
    out_mp4 = d / "speech_music_dubbed.mp4"
    res = run_cli(
        "pipeline.run_all",
        [
            str(src),
            "-o", str(out_mp4),
            "--source-lang", "en",
            "--asr-model", "small",
            "--translate-backend", "nllb",
            "--tts-backend", "mms",
            "--remove-vocals",
            "--bg-volume", "0.25",
            "--duck",
            "--export-subtitles", "srt",
            "--progress-json",
        ],
        tmp_dir=d,
        timeout_sec=300,
    )
    assert res.returncode == 0, f"T4_04 failed: {res.stderr}"
    info = assert_valid_mp4(out_mp4, expected_duration=7.0, tol_sec=1.5)
    assert_audio_non_silent(out_mp4)
    assert_subtitle_valid(out_mp4.with_suffix(".srt"), "srt", min_cues=1)
    return f"Vocal removal + duck + SRT ({info['duration']:.2f}s)", res.stage_timings


def _slice_translated_json(
    full_json_path: Path,
    out_json_path: Path,
    clip_video_path: Path,
    start_sec: float,
    duration_sec: float,
) -> Path:
    data = json.loads(full_json_path.read_text(encoding="utf-8"))
    end_sec = start_sec + duration_sec
    sliced_segs: list[dict[str, Any]] = []
    for seg in data.get("segments", []):
        s = float(seg["start"])
        e = float(seg["end"])
        if e <= start_sec or s >= end_sec:
            continue
        ns = max(0.0, round(s - start_sec, 3))
        ne = min(duration_sec, round(e - start_sec, 3))
        if ne > ns + 0.05:
            sliced_segs.append({**seg, "start": ns, "end": ne})
    if not sliced_segs:
        sliced_segs = [
            {
                "start": 0.5,
                "end": 4.0,
                "speaker": "SPEAKER_00",
                "source_text": "Sample line",
                "km_text": "សួស្តី នេះជាការសាកល្បងលក្ខណៈពិសេស។",
            }
        ]
    sliced = {
        **data,
        "source_video": str(clip_video_path),
        "duration": duration_sec,
        "segments": sliced_segs,
    }
    out_json_path.write_text(json.dumps(sliced, ensure_ascii=False, indent=2), encoding="utf-8")
    return out_json_path


def _t4_05_ep01(
    d: Path,
    ep01_path: Path,
    profile_ep01: bool,
    strict_network: bool = False,
) -> tuple[str, dict[str, Any]]:
    """Scenario 5: Full EP01.mp4 studio workflow + optional 60s optional-features benchmark."""
    if not ep01_path.is_file():
        raise AssertionError(f"EP01.mp4 not found at {ep01_path}")
    if not can_reach_network("speech.platform.bing.com", 443):
        msg = "Edge TTS endpoint unreachable for EP01 studio config"
        if strict_network:
            raise AssertionError(msg)
        raise SkipTest(msg)

    src_info = probe_media(ep01_path)
    src_dur = float(src_info["duration"])
    wdir = d / "ep01_work"
    out_mp4 = d / "ep01_dubbed_km.mp4"

    print(f"\n  [T4_05] Running full EP01 studio workflow on {ep01_path} ({src_dur:.2f}s)...", flush=True)
    res = run_cli(
        "pipeline.run_all",
        [
            str(ep01_path),
            "-o", str(out_mp4),
            "--work-dir", str(wdir),
            "--source-lang", "zh",
            "--asr-backend", "local",
            "--asr-model", "small",
            "--diarize",
            "--translate-backend", "nllb",
            "--tts-backend", "edge",
            "--bg-volume", "0.15",
            "--duck",
            "--fit-gaps",
            "--progress-json",
        ],
        tmp_dir=d,
        timeout_sec=4200,
        stream_progress=True,
    )
    assert res.returncode == 0, f"EP01 run_all failed ({res.returncode}): {res.stderr[-1500:]}"

    t_data = assert_transcript_schema(wdir / "transcript.json", require_non_empty=True, expect_diarized=True)
    km_data = assert_translated_schema(
        wdir / "translated_km.json",
        expected_count=len(t_data["segments"]),
        require_khmer=True,
    )
    out_info = assert_valid_mp4(out_mp4, expected_duration=src_dur, tol_sec=2.0)
    mean_db, max_db = assert_audio_non_silent(out_mp4)

    metrics: dict[str, Any] = {
        "source_duration_sec": round(src_dur, 3),
        "output_duration_sec": round(out_info["duration"], 3),
        "duration_delta_sec": round(abs(out_info["duration"] - src_dur), 3),
        "segments": len(km_data["segments"]),
        "speakers": len({s["speaker"] for s in t_data["segments"]}),
        "mean_volume_db": mean_db,
        "max_volume_db": max_db,
        **res.stage_timings,
    }

    if profile_ep01:
        print("  [T4_05] Running 60s optional-features benchmark (270s..330s)...", flush=True)
        clip_60 = make_subclip(ep01_path, d / "ep01_60s.mp4", start_sec=270.0, duration_sec=60.0)
        km_60 = _slice_translated_json(
            wdir / "translated_km.json",
            d / "ep01_60s_km.json",
            clip_60,
            start_sec=270.0,
            duration_sec=60.0,
        )

        # Warm TTS cache for the 60s slice once so M4 feature timings exclude TTS variance
        r_warm = run_cli(
            "pipeline.run_all",
            [
                str(clip_60), "--mode", "render", "--translated-json", str(km_60),
                "-o", str(d / "ep01_60s_base.mp4"), "--tts-backend", "edge",
                "--bg-volume", "0.15", "--duck", "--progress-json",
            ],
            tmp_dir=d,
            timeout_sec=300,
        )
        assert r_warm.returncode == 0, f"60s base render failed: {r_warm.stderr}"

        # 1. Vocal removal 60s bench
        if has_vocal_model() or can_reach_network("github.com", 443):
            t0 = time.monotonic()
            r_voc = run_cli(
                "pipeline.run_all",
                [
                    str(clip_60), "--mode", "render", "--translated-json", str(km_60),
                    "-o", str(d / "ep01_60s_voc.mp4"), "--tts-backend", "edge",
                    "--bg-volume", "0.15", "--duck", "--remove-vocals", "--progress-json",
                ],
                tmp_dir=d,
                timeout_sec=600,
            )
            assert r_voc.returncode == 0, f"60s remove-vocals failed: {r_voc.stderr}"
            metrics["bench_60s_vocals_sec"] = r_voc.stage_timings.get("vocals_sec", round(time.monotonic() - t0, 3))
            metrics["bench_60s_vocals_total_sec"] = round(r_voc.elapsed_sec, 3)

        # 2. SRT burn 60s bench
        r_srt = run_cli(
            "pipeline.run_all",
            [
                str(clip_60), "--mode", "render", "--translated-json", str(km_60),
                "-o", str(d / "ep01_60s_srt.mp4"), "--tts-backend", "edge",
                "--bg-volume", "0.15", "--duck", "--burn-subtitles", "--progress-json",
            ],
            tmp_dir=d,
            timeout_sec=300,
        )
        assert r_srt.returncode == 0, f"60s burn SRT failed: {r_srt.stderr}"
        metrics["bench_60s_burn_srt_m4_sec"] = r_srt.stage_timings.get("m4_sec", round(r_srt.elapsed_sec, 3))

        # 3. ASS CapCut burn 60s bench
        r_ass = run_cli(
            "pipeline.run_all",
            [
                str(clip_60), "--mode", "render", "--translated-json", str(km_60),
                "-o", str(d / "ep01_60s_ass.mp4"), "--tts-backend", "edge",
                "--bg-volume", "0.15", "--duck", "--burn-subtitles", "--subtitle-style", "capcut", "--progress-json",
            ],
            tmp_dir=d,
            timeout_sec=300,
        )
        assert r_ass.returncode == 0, f"60s burn ASS failed: {r_ass.stderr}"
        metrics["bench_60s_burn_ass_m4_sec"] = r_ass.stage_timings.get("m4_sec", round(r_ass.elapsed_sec, 3))

        # 4. Blur cover 60s bench
        blur_cfg = json.dumps({"enabled": True, "x": 0.0, "y": 0.80, "w": 1.0, "h": 0.16, "mode": "blur", "strength": 16})
        r_blur = run_cli(
            "pipeline.run_all",
            [
                str(clip_60), "--mode", "render", "--translated-json", str(km_60),
                "-o", str(d / "ep01_60s_blur.mp4"), "--tts-backend", "edge",
                "--bg-volume", "0.15", "--duck", "--blur-region", blur_cfg, "--progress-json",
            ],
            tmp_dir=d,
            timeout_sec=300,
        )
        assert r_blur.returncode == 0, f"60s blur failed: {r_blur.stderr}"
        metrics["bench_60s_blur_m4_sec"] = r_blur.stage_timings.get("m4_sec", round(r_blur.elapsed_sec, 3))

    return (
        f"EP01 completed in {res.elapsed_sec:.1f}s (delta={metrics['duration_delta_sec']}s, segs={metrics['segments']})",
        metrics,
    )


def run_tier4(
    base_work_dir: Path,
    feature_filter: str | None = None,
    keep_artifacts: bool = False,
    strict_network: bool = False,
    ep01: bool = False,
    profile_ep01: bool = False,
    ep01_path: Path = DEFAULT_EP01_PATH,
) -> list[TestResult]:
    cases: list[tuple[str, str, Any]] = [
        ("T4_01", "F1,F2,F3,F4,F5,F6", _t4_01),
        ("T4_02", "F1,F2,F4,F5,F6,F8", _t4_02),
        ("T4_03", "F1,F2,F3,F4,F5,F6,F8", _t4_03),
        ("T4_04", "F1,F2,F4,F5,F6,F7,F8", lambda d: _t4_04(d, strict_network=strict_network)),
    ]
    if ep01 or profile_ep01:
        cases.append(
            (
                "T4_05",
                "F1-F8",
                lambda d: _t4_05_ep01(
                    d,
                    ep01_path=ep01_path,
                    profile_ep01=profile_ep01,
                    strict_network=strict_network,
                ),
            )
        )
    else:
        def _t4_05_gated(_d: Path) -> tuple[str, dict[str, Any]]:
            raise SkipTest("Gated behind --ep01 / --profile-ep01")

        cases.append(("T4_05", "F1-F8", _t4_05_gated))

    results: list[TestResult] = []
    for name, feat, fn in cases:
        if feature_filter and feature_filter != "F1-F8" and feature_filter not in feat.split(","):
            continue
        res = run_test_case(name, 4, feat, fn, base_work_dir, keep_artifacts=keep_artifacts)
        results.append(res)
    return results
