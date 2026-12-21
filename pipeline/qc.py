"""Post-render quality checks for the dubbed output video.

The checks are intentionally lightweight (ffprobe + one audio decode) so they
can run after every render without adding meaningful time. They never raise
for a bad render: problems are reported as ``pass``/``warn``/``fail`` checks.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

DURATION_WARN_SEC = 0.5
DURATION_FAIL_SEC = 2.0
SILENT_PEAK_DB = -60.0
QUIET_PEAK_DB = -45.0
LOUDNESS_MIN_LUFS = -24.0
LOUDNESS_MAX_LUFS = -10.0
SYNC_WARN_SEC = 0.25
SYNC_FAIL_SEC = 1.0

_STATUS_RANK = {"pass": 0, "warn": 1, "fail": 2}


def _run(cmd: list[str], timeout: float) -> subprocess.CompletedProcess[str] | None:
    """Run a media tool, returning None instead of raising on failure."""
    try:
        return subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None


def parse_ffprobe_payload(raw: str) -> tuple[float | None, int, int]:
    """Return (duration, video_stream_count, audio_stream_count) from ffprobe JSON."""
    try:
        payload = json.loads(raw)
    except (TypeError, ValueError):
        return None, 0, 0
    if not isinstance(payload, dict):
        return None, 0, 0

    duration: float | None = None
    fmt = payload.get("format")
    if isinstance(fmt, dict):
        try:
            duration = float(fmt.get("duration"))
        except (TypeError, ValueError):
            duration = None

    video_streams = 0
    audio_streams = 0
    streams = payload.get("streams")
    if isinstance(streams, list):
        for stream in streams:
            if not isinstance(stream, dict):
                continue
            codec_type = stream.get("codec_type")
            if codec_type == "video":
                video_streams += 1
            elif codec_type == "audio":
                audio_streams += 1
    return duration, video_streams, audio_streams


def parse_ebur128(stderr: str) -> tuple[float | None, float | None]:
    """Return (integrated LUFS, true peak dBFS) parsed from ffmpeg ebur128 output.

    ffmpeg prints progress lines before the final summary, so the last match is
    the measured value (the first ``I:`` can be the initial -70 LUFS frame).
    """
    integrated_matches = re.findall(r"\bI:\s*(-?\d+(?:\.\d+)?)\s*LUFS", stderr)
    peak_matches = re.findall(r"\bPeak:\s*(-?\d+(?:\.\d+)?)\s*dBFS", stderr)
    integrated = float(integrated_matches[-1]) if integrated_matches else None
    peak = float(peak_matches[-1]) if peak_matches else None
    return integrated, peak


def parse_volumedetect(stderr: str) -> float | None:
    """Return the max_volume dBFS from ffmpeg volumedetect output."""
    match = re.search(r"max_volume:\s*(-?\d+(?:\.\d+)?)\s*dB", stderr)
    return float(match.group(1)) if match else None


def _probe_media(
    path: Path, ffprobe: str
) -> tuple[float | None, int | None, int | None]:
    """Probe duration and stream counts, returning None values if unavailable."""
    proc = _run(
        [
            ffprobe,
            "-v",
            "error",
            "-show_entries",
            "format=duration:stream=codec_type",
            "-of",
            "json",
            str(path),
        ],
        timeout=60,
    )
    if proc is None or proc.returncode != 0:
        return None, None, None
    duration, video_streams, audio_streams = parse_ffprobe_payload(proc.stdout)
    return duration, video_streams, audio_streams


def _measure_loudness(path: Path, ffmpeg: str) -> tuple[float | None, float | None]:
    """Measure integrated loudness and true peak, with volumedetect as fallback."""
    proc = _run(
        [
            ffmpeg,
            "-nostdin",
            "-hide_banner",
            "-nostats",
            "-i",
            str(path),
            "-map",
            "0:a:0",
            "-af",
            "ebur128=peak=true",
            "-f",
            "null",
            "-",
        ],
        timeout=600,
    )
    if proc is not None:
        integrated, peak = parse_ebur128(proc.stderr)
        if integrated is not None or peak is not None:
            return integrated, peak

    fallback = _run(
        [
            ffmpeg,
            "-nostdin",
            "-hide_banner",
            "-nostats",
            "-i",
            str(path),
            "-map",
            "0:a:0",
            "-af",
            "volumedetect",
            "-f",
            "null",
            "-",
        ],
        timeout=600,
    )
    if fallback is not None:
        return None, parse_volumedetect(fallback.stderr)
    return None, None


def _check(check_id: str, label: str, status: str, detail: str) -> dict[str, str]:
    return {"id": check_id, "label": label, "status": status, "detail": detail}


def _duration_checks(metrics: dict[str, Any]) -> list[dict[str, str]]:
    source = metrics.get("sourceDuration")
    output = metrics.get("outputDuration")
    if source is None or output is None:
        return [
            _check(
                "duration",
                "Duration",
                "warn",
                "Could not compare durations (ffprobe unavailable or unreadable media).",
            )
        ]

    delta = abs(float(source) - float(output))
    detail = f"Source {source:.2f}s vs output {output:.2f}s (delta {delta:.2f}s)."
    if delta > DURATION_FAIL_SEC:
        return [_check("duration", "Duration", "fail", detail)]
    if delta > DURATION_WARN_SEC:
        return [_check("duration", "Duration", "warn", detail)]
    return [_check("duration", "Duration", "pass", detail)]


def _audio_checks(metrics: dict[str, Any]) -> list[dict[str, str]]:
    checks: list[dict[str, str]] = []
    peak = metrics.get("peakDb")
    if peak is None:
        checks.append(
            _check(
                "audibility",
                "Audibility",
                "warn",
                "Could not measure the dubbed audio level.",
            )
        )
    elif float(peak) <= SILENT_PEAK_DB:
        checks.append(
            _check(
                "audibility",
                "Audibility",
                "fail",
                f"Dubbed audio looks silent (peak {peak:.1f} dBFS).",
            )
        )
    elif float(peak) <= QUIET_PEAK_DB:
        checks.append(
            _check(
                "audibility",
                "Audibility",
                "warn",
                f"Dubbed audio is very quiet (peak {peak:.1f} dBFS).",
            )
        )
    else:
        checks.append(
            _check(
                "audibility",
                "Audibility",
                "pass",
                f"Dubbed audio present (peak {peak:.1f} dBFS).",
            )
        )

    integrated = metrics.get("integratedLufs")
    if integrated is not None:
        if LOUDNESS_MIN_LUFS <= float(integrated) <= LOUDNESS_MAX_LUFS:
            checks.append(
                _check(
                    "loudness",
                    "Loudness",
                    "pass",
                    f"Integrated loudness {integrated:.1f} LUFS is in the target range.",
                )
            )
        else:
            checks.append(
                _check(
                    "loudness",
                    "Loudness",
                    "warn",
                    (
                        f"Integrated loudness {integrated:.1f} LUFS is outside "
                        f"{LOUDNESS_MIN_LUFS:.0f} to {LOUDNESS_MAX_LUFS:.0f} LUFS."
                    ),
                )
            )
    return checks


def _sync_check(metrics: dict[str, Any]) -> dict[str, str] | None:
    drift = metrics.get("maxDriftSec")
    if drift is None:
        return None
    drift = float(drift)
    detail = f"Largest speech drift {drift:.2f}s."
    if drift > SYNC_FAIL_SEC:
        return _check("sync", "Sync", "fail", detail)
    if drift > SYNC_WARN_SEC:
        return _check("sync", "Sync", "warn", detail)
    return _check("sync", "Sync", "pass", detail)


def _subtitle_check(
    *, subtitles_expected: bool, subtitles_found: bool
) -> dict[str, str] | None:
    if not subtitles_expected:
        return None
    if subtitles_found:
        return _check("subtitles", "Subtitles", "pass", "Subtitle file was written.")
    return _check(
        "subtitles",
        "Subtitles",
        "fail",
        "Subtitles were requested but the file is missing.",
    )


def _build_summary(metrics: dict[str, Any]) -> str:
    parts: list[str] = []
    output_duration = metrics.get("outputDuration")
    if output_duration is not None:
        parts.append(f"{float(output_duration):.1f}s")
    integrated = metrics.get("integratedLufs")
    if integrated is not None:
        parts.append(f"{float(integrated):.1f} LUFS")
    peak = metrics.get("peakDb")
    if peak is not None:
        parts.append(f"peak {float(peak):.1f} dB")
    drift = metrics.get("maxDriftSec")
    if drift is not None:
        parts.append(f"drift {float(drift):.2f}s")
    size = metrics.get("fileSizeMb")
    if size:
        size_value = float(size)
        parts.append(
            f"{size_value:.2f} MB" if size_value < 10 else f"{size_value:.1f} MB"
        )
    return " · ".join(parts) if parts else "No metrics available"


def evaluate_render_qc(
    metrics: dict[str, Any],
    *,
    subtitles_expected: bool = False,
    subtitles_found: bool = False,
) -> dict[str, Any]:
    """Turn collected render metrics into pass/warn/fail checks."""
    exists = bool(metrics.get("outputExists"))
    file_bytes = int(metrics.get("fileBytes") or 0)
    size = float(metrics.get("fileSizeMb") or 0.0)
    checks: list[dict[str, str]] = [
        _check(
            "file",
            "Output file",
            "pass" if exists and (file_bytes > 0 or size > 0) else "fail",
            f"Output file is {size:.2f} MB." if exists else "Output file is missing.",
        )
    ]

    video_streams = metrics.get("videoStreams")
    if video_streams is None:
        checks.append(
            _check(
                "video",
                "Video stream",
                "warn",
                "Could not verify the video stream.",
            )
        )
    elif int(video_streams) > 0:
        checks.append(
            _check("video", "Video stream", "pass", "Video stream present.")
        )
    else:
        checks.append(
            _check("video", "Video stream", "fail", "No video stream found.")
        )

    audio_streams = metrics.get("audioStreams")
    if audio_streams is None:
        checks.append(
            _check(
                "audio",
                "Audio stream",
                "warn",
                "Could not verify the audio stream.",
            )
        )
    elif int(audio_streams) > 0:
        checks.append(
            _check("audio", "Audio stream", "pass", "Audio stream present.")
        )
    else:
        checks.append(
            _check("audio", "Audio stream", "fail", "No audio stream found.")
        )

    if exists and int(audio_streams or 0) > 0:
        checks.extend(_audio_checks(metrics))

    if exists:
        checks.extend(_duration_checks(metrics))
        sync_check = _sync_check(metrics)
        if sync_check is not None:
            checks.append(sync_check)

    subtitle_check = _subtitle_check(
        subtitles_expected=subtitles_expected,
        subtitles_found=subtitles_found,
    )
    if subtitle_check is not None:
        checks.append(subtitle_check)

    status = max(
        (check["status"] for check in checks),
        key=lambda value: _STATUS_RANK.get(value, 1),
    )
    return {
        "status": status,
        "summary": _build_summary(metrics),
        "checks": checks,
    }


def collect_render_qc(
    output_video: Path,
    source_video: Path | None = None,
    *,
    max_drift_sec: float | None = None,
    subtitles_path: Path | None = None,
    subtitles_expected: bool = False,
) -> dict[str, Any]:
    """Inspect a rendered video and return QC checks plus raw metrics."""
    out_path = Path(output_video)
    metrics: dict[str, Any] = {
        "outputExists": out_path.is_file(),
        "fileBytes": 0,
        "fileSizeMb": 0.0,
        "sourceDuration": None,
        "outputDuration": None,
        "durationDelta": None,
        "videoStreams": None,
        "audioStreams": None,
        "integratedLufs": None,
        "peakDb": None,
        "maxDriftSec": (
            round(float(max_drift_sec), 3) if max_drift_sec is not None else None
        ),
    }

    ffprobe = shutil.which("ffprobe")
    ffmpeg = shutil.which("ffmpeg")

    if out_path.is_file():
        metrics["fileBytes"] = out_path.stat().st_size
        metrics["fileSizeMb"] = round(metrics["fileBytes"] / (1024 * 1024), 3)
        if ffprobe:
            output_duration, video_streams, audio_streams = _probe_media(
                out_path, ffprobe
            )
            metrics["outputDuration"] = (
                round(output_duration, 3) if output_duration is not None else None
            )
            metrics["videoStreams"] = video_streams
            metrics["audioStreams"] = audio_streams

            if source_video is not None and Path(source_video).is_file():
                source_duration, _, _ = _probe_media(Path(source_video), ffprobe)
                metrics["sourceDuration"] = (
                    round(source_duration, 3)
                    if source_duration is not None
                    else None
                )

            if (
                metrics["sourceDuration"] is not None
                and metrics["outputDuration"] is not None
            ):
                metrics["durationDelta"] = round(
                    abs(
                        float(metrics["outputDuration"])
                        - float(metrics["sourceDuration"])
                    ),
                    3,
                )

        if ffmpeg and int(metrics.get("audioStreams") or 0) > 0:
            integrated, peak = _measure_loudness(out_path, ffmpeg)
            metrics["integratedLufs"] = (
                round(integrated, 3) if integrated is not None else None
            )
            metrics["peakDb"] = round(peak, 3) if peak is not None else None

    result = evaluate_render_qc(
        metrics,
        subtitles_expected=subtitles_expected,
        subtitles_found=bool(subtitles_path and Path(subtitles_path).is_file()),
    )
    result["metrics"] = metrics
    return result
