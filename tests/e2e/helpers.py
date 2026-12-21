"""Shared CLI runner, synthetic FFmpeg media generators, validators, and probes for E2E tests."""

from __future__ import annotations

import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import wave
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Literal

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
SAMPLES_DIR = REPO_ROOT / "samples"
DEMO_SPEECH_MP4 = SAMPLES_DIR / "demo_speech.mp4"
TWO_SPEAKERS_MP4 = SAMPLES_DIR / "two_speakers.mp4"
DEFAULT_EP01_PATH = Path("/run/media/vanny/DATA/Video/NativeDownloader/EP01/EP01.mp4")

KHMER_SCRIPT_RE = re.compile(r"[\u1780-\u17FF]")


class SkipTest(Exception):
    """Raised by a test case when an external prerequisite is cleanly unavailable."""


@dataclass
class TestResult:
    name: str
    tier: int
    feature: str
    status: Literal["PASS", "FAIL", "SKIP"]
    duration_sec: float
    details: str = ""
    metrics: dict[str, Any] = field(default_factory=dict)


@dataclass
class CliRunResult:
    returncode: int
    stdout: str
    stderr: str
    elapsed_sec: float
    events: list[dict[str, Any]] = field(default_factory=list)
    stage_timings: dict[str, Any] = field(default_factory=dict)


def _compute_stage_timings(
    timed_events: list[tuple[float, dict[str, Any]]],
    total_elapsed: float,
) -> dict[str, Any]:
    """Compute wall-clock stage durations from timestamped --progress-json events."""
    timings: dict[str, Any] = {"total_sec": round(total_elapsed, 3)}
    if not timed_events:
        return timings

    for idx, (ts, ev) in enumerate(timed_events):
        ev_type = ev.get("event")
        if ev_type == "stage":
            next_ts = timed_events[idx + 1][0] if idx + 1 < len(timed_events) else total_elapsed
            delta = round(max(0.0, next_ts - ts), 3)
            stage_id = str(ev.get("id") or "")
            label = str(ev.get("label") or "")
            if stage_id == "m4" and "vocal" in label.lower():
                timings["vocals_sec"] = round(timings.get("vocals_sec", 0.0) + delta, 3)
            elif stage_id:
                key = f"{stage_id}_sec"
                timings[key] = round(timings.get(key, 0.0) + delta, 3)
        elif ev_type == "done":
            if isinstance(ev.get("qc"), dict):
                timings["qc"] = ev["qc"]
    return timings


def run_cli(
    module: str,
    args: list[str],
    tmp_dir: Path,
    env_overrides: dict[str, str | None] | None = None,
    timeout_sec: int = 180,
    stream_progress: bool = False,
    isolate_tmp: bool = True,
) -> CliRunResult:
    """Invoke `python -m <module> ...` from REPO_ROOT with optional TMPDIR isolation."""
    cmd = [sys.executable, "-m", module, *args]
    env = os.environ.copy()
    if isolate_tmp:
        tmp_cache = Path(tmp_dir) / "tmp_root"
        tmp_cache.mkdir(parents=True, exist_ok=True)
        env["TMPDIR"] = str(tmp_cache)
        env["TEMP"] = str(tmp_cache)
        env["TMP"] = str(tmp_cache)
    if env_overrides:
        for k, v in env_overrides.items():
            if v is None:
                env.pop(k, None)
            else:
                env[k] = v

    start = time.monotonic()
    stdout_lines: list[str] = []
    stderr_lines: list[str] = []
    timed_events: list[tuple[float, dict[str, Any]]] = []
    events: list[dict[str, Any]] = []

    proc = subprocess.Popen(
        cmd,
        cwd=str(REPO_ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )

    def _read_stdout() -> None:
        assert proc.stdout is not None
        for line in proc.stdout:
            stdout_lines.append(line)
            stripped = line.strip()
            if stripped.startswith("{") and stripped.endswith("}"):
                try:
                    ev = json.loads(stripped)
                    if isinstance(ev, dict) and "event" in ev:
                        rel_ts = time.monotonic() - start
                        events.append(ev)
                        timed_events.append((rel_ts, ev))
                        if stream_progress:
                            ev_name = ev.get("event")
                            label = ev.get("label") or ev.get("output_video") or ev.get("translated_json") or ""
                            print(f"    [progress +{rel_ts:.1f}s] {ev_name}: {label}", flush=True)
                except json.JSONDecodeError:
                    pass

    def _read_stderr() -> None:
        assert proc.stderr is not None
        for line in proc.stderr:
            stderr_lines.append(line)

    t_out = threading.Thread(target=_read_stdout, daemon=True)
    t_err = threading.Thread(target=_read_stderr, daemon=True)
    t_out.start()
    t_err.start()

    try:
        returncode = proc.wait(timeout=timeout_sec)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5)
        t_out.join(timeout=2)
        t_err.join(timeout=2)
        elapsed = time.monotonic() - start
        return CliRunResult(
            returncode=-1,
            stdout="".join(stdout_lines),
            stderr="".join(stderr_lines) + f"\n[e2e] Process timed out after {timeout_sec}s",
            elapsed_sec=elapsed,
            events=events,
            stage_timings=_compute_stage_timings(timed_events, elapsed),
        )

    t_out.join(timeout=5)
    t_err.join(timeout=5)
    elapsed = time.monotonic() - start
    return CliRunResult(
        returncode=returncode,
        stdout="".join(stdout_lines),
        stderr="".join(stderr_lines),
        elapsed_sec=elapsed,
        events=events,
        stage_timings=_compute_stage_timings(timed_events, elapsed),
    )


def run_test_case(
    name: str,
    tier: int,
    feature: str,
    fn: Callable[[Path], tuple[str, dict[str, Any]] | None],
    base_work_dir: Path,
    keep_artifacts: bool = False,
) -> TestResult:
    """Execute one isolated test case with its own temp directory."""
    test_dir = Path(tempfile.mkdtemp(prefix=f"{name}_", dir=str(base_work_dir)))
    start = time.monotonic()
    try:
        ret = fn(test_dir)
        dur = round(time.monotonic() - start, 3)
        if isinstance(ret, tuple) and len(ret) == 2:
            details, metrics = ret
        else:
            details, metrics = "", {}
        res = TestResult(
            name=name,
            tier=tier,
            feature=feature,
            status="PASS",
            duration_sec=dur,
            details=str(details),
            metrics=metrics or {},
        )
    except SkipTest as exc:
        dur = round(time.monotonic() - start, 3)
        res = TestResult(
            name=name,
            tier=tier,
            feature=feature,
            status="SKIP",
            duration_sec=dur,
            details=str(exc),
        )
    except AssertionError as exc:
        dur = round(time.monotonic() - start, 3)
        res = TestResult(
            name=name,
            tier=tier,
            feature=feature,
            status="FAIL",
            duration_sec=dur,
            details=str(exc) or "Assertion failed",
        )
    except Exception as exc:
        dur = round(time.monotonic() - start, 3)
        res = TestResult(
            name=name,
            tier=tier,
            feature=feature,
            status="FAIL",
            duration_sec=dur,
            details=f"{type(exc).__name__}: {exc}",
        )
    finally:
        if not keep_artifacts:
            shutil.rmtree(test_dir, ignore_errors=True)
    print(f"  [{res.status}] {res.name} ({res.duration_sec:.2f}s) - {res.details}", flush=True)
    return res


# ---------------------------------------------------------------------------
# Synthetic FFmpeg Media Generators
# ---------------------------------------------------------------------------

def _run_ffmpeg(cmd: list[str]) -> None:
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg failed ({proc.returncode}): {proc.stderr[-500:]}")


def make_silent_video(
    out_path: Path,
    duration: float = 3.0,
    size: str = "320x240",
    bg_color: str = "navy",
) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    _run_ffmpeg(
        [
            "ffmpeg", "-y",
            "-f", "lavfi", "-i", f"color=c={bg_color}:s={size}:r=25:d={duration}",
            "-f", "lavfi", "-i", f"anullsrc=r=16000:cl=mono:d={duration}",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-shortest",
            str(out_path),
        ]
    )
    return out_path


def make_zero_audio_video(
    out_path: Path,
    duration: float = 3.0,
    size: str = "320x240",
    bg_color: str = "darkgreen",
) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    _run_ffmpeg(
        [
            "ffmpeg", "-y",
            "-f", "lavfi", "-i", f"color=c={bg_color}:s={size}:r=25:d={duration}",
            "-an",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            str(out_path),
        ]
    )
    return out_path


def make_tone_video(
    out_path: Path,
    duration: float = 3.0,
    freq: int = 440,
    amp: float = 0.4,
    size: str = "320x240",
    bg_color: str = "white",
) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    _run_ffmpeg(
        [
            "ffmpeg", "-y",
            "-f", "lavfi", "-i", f"color=c={bg_color}:s={size}:r=25:d={duration}",
            "-f", "lavfi", "-i", f"sine=frequency={freq}:sample_rate=24000:duration={duration}",
            "-af", f"volume={amp}",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-shortest",
            str(out_path),
        ]
    )
    return out_path


def make_patterned_video(
    out_path: Path,
    duration: float = 3.0,
    size: str = "320x240",
) -> Path:
    """Build a crisp high-contrast patterned video (testsrc + silent audio) for blur/burn checks."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    _run_ffmpeg(
        [
            "ffmpeg", "-y",
            "-f", "lavfi", "-i", f"testsrc=size={size}:rate=25:duration={duration}",
            "-f", "lavfi", "-i", f"anullsrc=r=16000:cl=mono:d={duration}",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-shortest",
            str(out_path),
        ]
    )
    return out_path


def make_speech_music_video(
    out_path: Path,
    speech_source: Path = DEMO_SPEECH_MP4,
    bg_freq: int = 220,
    bg_amp: float = 0.25,
) -> Path:
    """Mux speech_source video+speech with a stereo sine chord bed into out_path."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    info = probe_media(speech_source)
    dur = max(1.0, float(info["duration"]))
    _run_ffmpeg(
        [
            "ffmpeg", "-y",
            "-i", str(speech_source),
            "-f", "lavfi", "-i", f"sine=frequency={bg_freq}:sample_rate=44100:duration={dur}",
            "-f", "lavfi", "-i", f"sine=frequency={int(bg_freq * 1.5)}:sample_rate=44100:duration={dur}",
            "-filter_complex",
            (
                f"[1:a]volume={bg_amp}[b1];"
                f"[2:a]volume={bg_amp * 0.7}[b2];"
                "[b1][b2]amerge=inputs=2[bed];"
                "[0:a]aformat=channel_layouts=stereo:sample_rates=44100[sp];"
                "[sp][bed]amix=inputs=2:duration=shortest:normalize=0[aout]"
            ),
            "-map", "0:v:0",
            "-map", "[aout]",
            "-c:v", "copy",
            "-c:a", "aac", "-b:a", "192k",
            "-shortest",
            str(out_path),
        ]
    )
    return out_path


def make_gap_speech_video(
    out_path: Path,
    speech_source: Path = TWO_SPEAKERS_MP4,
) -> Path:
    """Build a synthetic clip with two speech chunks separated by a 3.5s silence gap."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    _run_ffmpeg(
        [
            "ffmpeg", "-y",
            "-i", str(speech_source),
            "-filter_complex",
            (
                "[0:v]trim=start=0:end=2.2,setpts=PTS-STARTPTS[v1];"
                "color=c=black:s=320x240:r=25:d=3.5[vg];"
                "[0:v]trim=start=5.0:end=8.5,setpts=PTS-STARTPTS[v2];"
                "[v1][vg][v2]concat=n=3:v=1:a=0[vout];"
                "[0:a]atrim=start=0:end=2.2,asetpts=PTS-STARTPTS,aresample=24000[a1];"
                "anullsrc=r=24000:cl=mono:d=3.5[ag];"
                "[0:a]atrim=start=5.0:end=8.5,asetpts=PTS-STARTPTS,aresample=24000[a2];"
                "[a1][ag][a2]concat=n=3:v=0:a=1[aout]"
            ),
            "-map", "[vout]", "-map", "[aout]",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            "-c:a", "aac",
            str(out_path),
        ]
    )
    return out_path


def make_subclip(
    src_video: Path,
    out_path: Path,
    start_sec: float,
    duration_sec: float,
) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    _run_ffmpeg(
        [
            "ffmpeg", "-y",
            "-ss", str(start_sec),
            "-t", str(duration_sec),
            "-i", str(src_video),
            "-c", "copy",
            str(out_path),
        ]
    )
    return out_path


def _fmt_srt_ts(seconds: float) -> str:
    ms = max(0, int(round(seconds * 1000)))
    h = ms // 3_600_000
    m = (ms % 3_600_000) // 60_000
    s = (ms % 60_000) // 1000
    rem = ms % 1000
    return f"{h:02d}:{m:02d}:{s:02d},{rem:03d}"


def make_synthetic_srt(
    out_path: Path,
    cues: list[tuple[float, float, str]],
) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    blocks: list[str] = []
    for idx, (start, end, text) in enumerate(cues, start=1):
        blocks.append(f"{idx}\n{_fmt_srt_ts(start)} --> {_fmt_srt_ts(end)}\n{text}")
    out_path.write_text("\n\n".join(blocks) + "\n", encoding="utf-8")
    return out_path


def make_silent_wav(
    out_path: Path,
    duration: float = 3.0,
    sample_rate: int = 24000,
    channels: int = 1,
) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n_frames = max(1, int(round(duration * sample_rate)))
    samples = np.zeros(n_frames * channels, dtype=np.int16)
    with wave.open(str(out_path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(samples.tobytes())
    return out_path


def make_tone_wav(
    out_path: Path,
    duration: float = 3.0,
    freq: float = 440.0,
    amp: float = 0.4,
    sample_rate: int = 24000,
    channels: int = 1,
) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n_frames = max(1, int(round(duration * sample_rate)))
    t = np.arange(n_frames, dtype=np.float64) / sample_rate
    mono = (np.sin(2.0 * np.pi * freq * t) * (32767.0 * amp)).astype(np.int16)
    if channels > 1:
        data = np.repeat(mono[:, None], channels, axis=1).reshape(-1)
    else:
        data = mono
    with wave.open(str(out_path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(data.tobytes())
    return out_path


def make_segmented_tone_wav(
    out_path: Path,
    duration: float = 6.0,
    tone_start: float = 1.0,
    tone_end: float = 3.0,
    freq: float = 880.0,
    amp: float = 0.5,
    sample_rate: int = 24000,
) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n_frames = max(1, int(round(duration * sample_rate)))
    data = np.zeros(n_frames, dtype=np.int16)
    i0 = max(0, int(round(tone_start * sample_rate)))
    i1 = min(n_frames, int(round(tone_end * sample_rate)))
    if i1 > i0:
        t = np.arange(i1 - i0, dtype=np.float64) / sample_rate
        data[i0:i1] = (np.sin(2.0 * np.pi * freq * t) * (32767.0 * amp)).astype(np.int16)
    with wave.open(str(out_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(data.tobytes())
    return out_path


# ---------------------------------------------------------------------------
# Validators (Opaque-Box via ffprobe / ffmpeg / JSON / wave)
# ---------------------------------------------------------------------------

def probe_media(path: Path) -> dict[str, Any]:
    assert path.is_file(), f"Media file does not exist: {path}"
    proc = subprocess.run(
        [
            "ffprobe",
            "-v", "error",
            "-show_entries", "format=duration,size,format_name",
            "-show_entries", "stream=index,codec_type,codec_name,width,height,sample_rate,channels",
            "-of", "json",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"ffprobe failed on {path}: {proc.stderr}"
    payload = json.loads(proc.stdout)
    fmt = payload.get("format") or {}
    streams = payload.get("streams") or []
    return {
        "format": fmt,
        "duration": float(fmt.get("duration") or 0.0),
        "size": int(fmt.get("size") or path.stat().st_size),
        "streams": streams,
        "video_streams": [s for s in streams if s.get("codec_type") == "video"],
        "audio_streams": [s for s in streams if s.get("codec_type") == "audio"],
        "subtitle_streams": [s for s in streams if s.get("codec_type") == "subtitle"],
    }


def assert_valid_mp4(
    path: Path,
    expected_duration: float | None = None,
    tol_sec: float = 1.5,
    require_audio: bool = True,
    require_video: bool = True,
) -> dict[str, Any]:
    assert path.is_file(), f"Output MP4 missing: {path}"
    assert path.stat().st_size > 1000, f"Output MP4 suspiciously small ({path.stat().st_size}B): {path}"
    info = probe_media(path)
    if require_video:
        assert len(info["video_streams"]) >= 1, f"No video stream in {path}"
    if require_audio:
        assert len(info["audio_streams"]) >= 1, f"No audio stream in {path}"
    if expected_duration is not None:
        delta = abs(info["duration"] - expected_duration)
        assert delta <= tol_sec, (
            f"Duration mismatch for {path.name}: got {info['duration']:.3f}s, "
            f"expected {expected_duration:.3f}s (delta={delta:.3f}s > {tol_sec:.3f}s)"
        )
    return info


def measure_volume_db(
    media_path: Path,
    start_sec: float | None = None,
    duration_sec: float | None = None,
    bandpass_hz: tuple[int, int] | None = None,
) -> tuple[float, float]:
    """Return (mean_volume_db, max_volume_db) using ffmpeg volumedetect."""
    cmd = ["ffmpeg", "-hide_banner", "-nostats"]
    if start_sec is not None:
        cmd.extend(["-ss", str(start_sec)])
    if duration_sec is not None:
        cmd.extend(["-t", str(duration_sec)])
    filters: list[str] = []
    if bandpass_hz is not None:
        center, width = bandpass_hz
        filters.append(f"bandpass=f={center}:width_type=h:w={width}")
    filters.append("volumedetect")
    cmd.extend(["-i", str(media_path), "-af", ",".join(filters), "-f", "null", "-"])
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"volumedetect failed on {media_path}: {proc.stderr}"
    m_mean = re.search(r"mean_volume:\s*([-\d.]+)\s*dB", proc.stderr)
    m_max = re.search(r"max_volume:\s*([-\d.]+)\s*dB", proc.stderr)
    mean_db = float(m_mean.group(1)) if m_mean else -91.0
    max_db = float(m_max.group(1)) if m_max else -91.0
    return mean_db, max_db


def assert_audio_non_silent(
    path: Path,
    min_mean_db: float = -55.0,
    min_max_db: float = -45.0,
) -> tuple[float, float]:
    mean_db, max_db = measure_volume_db(path)
    assert mean_db > min_mean_db and max_db > min_max_db, (
        f"Audio in {path.name} appears silent/too quiet: mean={mean_db:.1f} dB, max={max_db:.1f} dB"
    )
    return mean_db, max_db


def assert_valid_wav(
    path: Path,
    expected_rate: int = 24000,
    expected_channels: int = 1,
    min_duration: float | None = None,
    require_non_silent: bool = False,
) -> dict[str, Any]:
    assert path.is_file(), f"WAV file missing: {path}"
    assert path.stat().st_size > 44, f"WAV file is empty/header-only ({path.stat().st_size}B): {path}"
    with wave.open(str(path), "rb") as wf:
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        rate = wf.getframerate()
        nframes = wf.getnframes()
        raw = wf.readframes(nframes)
    duration = nframes / float(rate) if rate > 0 else 0.0
    assert rate == expected_rate, f"WAV sample rate {rate} != {expected_rate} ({path})"
    assert channels == expected_channels, f"WAV channels {channels} != {expected_channels} ({path})"
    assert sampwidth == 2, f"WAV sample width {sampwidth} != 2 (PCM16) ({path})"
    if min_duration is not None:
        assert duration >= min_duration, f"WAV duration {duration:.3f}s < {min_duration:.3f}s ({path})"
    pcm = np.frombuffer(raw, dtype=np.int16)
    peak = int(np.max(np.abs(pcm))) if pcm.size else 0
    if require_non_silent:
        assert peak > 100, f"WAV audio appears silent (peak={peak}): {path}"
    return {
        "rate": rate,
        "channels": channels,
        "sampwidth": sampwidth,
        "duration": round(duration, 4),
        "peak": peak,
    }


def assert_transcript_schema(
    json_path: Path,
    require_non_empty: bool = True,
    expect_diarized: bool = False,
) -> dict[str, Any]:
    assert json_path.is_file(), f"transcript.json missing: {json_path}"
    data = json.loads(json_path.read_text(encoding="utf-8"))
    assert isinstance(data, dict), "transcript.json root must be a JSON object"
    for key in ("source_video", "language", "duration", "segments"):
        assert key in data, f"transcript.json missing key '{key}'"
    segments = data["segments"]
    assert isinstance(segments, list), "transcript.json 'segments' must be a list"
    if require_non_empty:
        assert len(segments) >= 1, "transcript.json has 0 segments"
    prev_start = -0.001
    for idx, seg in enumerate(segments):
        for k in ("start", "end", "speaker", "text"):
            assert k in seg, f"segment[{idx}] missing '{k}'"
        s = float(seg["start"])
        e = float(seg["end"])
        assert s >= 0.0 and e >= s, f"segment[{idx}] invalid timestamps: {s}..{e}"
        assert s >= prev_start - 0.05, f"segment[{idx}] non-monotonic start {s} < {prev_start}"
        prev_start = s
        assert isinstance(seg["speaker"], str) and seg["speaker"], f"segment[{idx}] empty speaker"
        assert isinstance(seg["text"], str) and seg["text"].strip(), f"segment[{idx}] empty text"
    if expect_diarized:
        assert data.get("diarized") is True, f"Expected diarized=True, got {data.get('diarized')}"
    return data


def assert_translated_schema(
    json_path: Path,
    expected_count: int | None = None,
    require_khmer: bool = False,
) -> dict[str, Any]:
    assert json_path.is_file(), f"translated_km.json missing: {json_path}"
    data = json.loads(json_path.read_text(encoding="utf-8"))
    assert isinstance(data, dict), "translated_km.json root must be a JSON object"
    for key in ("source_language", "target_language", "segments"):
        assert key in data, f"translated_km.json missing key '{key}'"
    segments = data["segments"]
    assert isinstance(segments, list), "translated_km.json 'segments' must be a list"
    if expected_count is not None:
        assert len(segments) == expected_count, (
            f"translated_km.json segment count {len(segments)} != expected {expected_count}"
        )
    for idx, seg in enumerate(segments):
        for k in ("start", "end", "speaker", "source_text", "km_text"):
            assert k in seg, f"translated segment[{idx}] missing '{k}'"
        if require_khmer:
            assert KHMER_SCRIPT_RE.search(str(seg["km_text"])), (
                f"translated segment[{idx}] km_text lacks Khmer script: {seg['km_text']!r}"
            )
    return data


def assert_subtitle_valid(path: Path, fmt: str, min_cues: int = 1) -> str:
    assert path.is_file(), f"Subtitle file missing: {path}"
    text = path.read_text(encoding="utf-8")
    norm = fmt.lower().strip()
    if norm == "srt":
        matches = re.findall(r"\d{2}:\d{2}:\d{2},\d{3}\s+-->\s+\d{2}:\d{2}:\d{2},\d{3}", text)
        assert len(matches) >= min_cues, f"SRT has {len(matches)} cues (< {min_cues})"
    elif norm == "vtt":
        assert text.lstrip().startswith("WEBVTT"), "VTT missing WEBVTT header"
        matches = re.findall(r"\d{2}:\d{2}:\d{2}\.\d{3}\s+-->\s+\d{2}:\d{2}:\d{2}\.\d{3}", text)
        assert len(matches) >= min_cues, f"VTT has {len(matches)} cues (< {min_cues})"
    elif norm == "ass":
        assert "[Script Info]" in text and "[V4+ Styles]" in text and "[Events]" in text, (
            "ASS missing required sections"
        )
        matches = re.findall(r"^Dialogue:", text, flags=re.MULTILINE)
        assert len(matches) >= min_cues, f"ASS has {len(matches)} Dialogue lines (< {min_cues})"
    else:
        raise ValueError(f"Unsupported subtitle format: {fmt}")
    return text


def extract_frame_region_stats(
    video_path: Path,
    time_sec: float,
    x_frac: float,
    y_frac: float,
    w_frac: float,
    h_frac: float,
) -> tuple[float, np.ndarray]:
    """Extract cropped frame region as uint8 RGB array and return (mean_luma, array)."""
    info = probe_media(video_path)
    vs = info["video_streams"][0]
    width = int(vs["width"])
    height = int(vs["height"])
    cw = max(2, (int(width * w_frac) // 2) * 2)
    ch = max(2, (int(height * h_frac) // 2) * 2)
    cx = max(0, min(width - cw, (int(width * x_frac) // 2) * 2))
    cy = max(0, min(height - ch, (int(height * y_frac) // 2) * 2))

    proc = subprocess.run(
        [
            "ffmpeg", "-v", "error",
            "-ss", str(time_sec),
            "-i", str(video_path),
            "-frames:v", "1",
            "-vf", f"crop={cw}:{ch}:{cx}:{cy}",
            "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-",
        ],
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 0 and proc.stdout, f"Frame extract failed on {video_path}: {proc.stderr!r}"
    arr = np.frombuffer(proc.stdout, dtype=np.uint8).astype(np.float32)
    luma = float(np.mean(arr))
    return luma, arr


def assert_blur_effect(
    src_video: Path,
    out_video: Path,
    time_sec: float,
    region: dict[str, float],
    min_mean_abs_diff: float = 0.5,
) -> float:
    """Assert frames inside `region` differ measurably between source and rendered MP4."""
    _, src_arr = extract_frame_region_stats(
        src_video, time_sec, region["x"], region["y"], region["w"], region["h"]
    )
    _, out_arr = extract_frame_region_stats(
        out_video, time_sec, region["x"], region["y"], region["w"], region["h"]
    )
    n = min(src_arr.size, out_arr.size)
    assert n > 0, "Empty cropped frame buffer"
    mad = float(np.mean(np.abs(src_arr[:n] - out_arr[:n])))
    assert mad >= min_mean_abs_diff, (
        f"Expected visual modification in region {region}, got mean abs diff={mad:.3f} < {min_mean_abs_diff}"
    )
    return mad


# ---------------------------------------------------------------------------
# Environment Probes & Local Ephemeral HTTP Mock for LLM Contract
# ---------------------------------------------------------------------------

def has_api_key(env_var: str) -> bool:
    return bool(os.environ.get(env_var, "").strip())


def get_vocal_models_dir() -> Path:
    override = os.environ.get("KHMER_DUBBING_VOCAL_MODELS_DIR", "").strip()
    if override:
        return Path(override)
    base_models = os.environ.get("KHMER_DUBBING_MODELS_DIR", "").strip()
    if base_models:
        return Path(base_models).parent / "vocals"
    return Path.home() / ".cache" / "khmer-dubbing" / "vocals"


def has_vocal_model(model_filename: str = "UVR-MDX-NET-Inst_HQ_3.onnx") -> bool:
    return (get_vocal_models_dir() / model_filename).is_file()


def can_reach_network(
    host: str = "speech.platform.bing.com",
    port: int = 443,
    timeout: float = 2.5,
) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def start_mock_openai_server(
    translations_fn: Callable[[list[dict[str, Any]]], list[str]] | None = None,
) -> tuple[ThreadingHTTPServer, threading.Thread, str]:
    """Start a local ephemeral OpenAI-compatible HTTP server for offline LLM contract tests."""

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length") or "0")
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            messages = body.get("messages") or []
            user_content = str(messages[-1].get("content") or "") if messages else ""
            lines: list[dict[str, Any]] = []
            try:
                parsed_user = json.loads(user_content)
                if isinstance(parsed_user, dict) and isinstance(parsed_user.get("lines"), list):
                    lines = parsed_user["lines"]
            except json.JSONDecodeError:
                pass
            if not lines:
                marker = "Lines to translate (JSON):"
                if marker in user_content:
                    after = user_content.split(marker, 1)[1]
                    arr_start = after.find("[")
                    arr_end = after.rfind("]")
                    if arr_start != -1 and arr_end != -1:
                        try:
                            lines = json.loads(after[arr_start : arr_end + 1])
                        except json.JSONDecodeError:
                            lines = []
            if translations_fn is not None:
                km_list = translations_fn(lines)
            else:
                km_list = [f"សួស្តី កែសម្រួល {i + 1}" for i in range(max(1, len(lines)))]
            payload = {
                "id": "mock-chatcmpl-1",
                "object": "chat.completion",
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": json.dumps({"translations": km_list}, ensure_ascii=False),
                        },
                        "finish_reason": "stop",
                    }
                ],
            }
            encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread, f"http://127.0.0.1:{port}/v1"
