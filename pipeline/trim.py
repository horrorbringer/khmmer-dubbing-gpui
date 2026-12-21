"""Frame-accurate video cut / trim pipeline with automatic segment timestamp remapping."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from pipeline.audio import run_ffmpeg


def probe_video_info(video_path: Path) -> tuple[float, bool]:
    """Return (duration_seconds, has_audio_stream) for a media file via ffprobe."""
    resolved = video_path.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Input video not found: {resolved}")

    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        raise RuntimeError("ffprobe executable not found on PATH.")

    proc = subprocess.run(
        [
            ffprobe,
            "-v",
            "quiet",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            str(resolved),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=20,
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        raise RuntimeError(f"ffprobe failed to inspect '{resolved.name}'.")

    payload = json.loads(proc.stdout)
    streams = payload.get("streams") or []
    has_audio = any(str(s.get("codec_type") or "").lower() == "audio" for s in streams)

    raw_dur = (payload.get("format") or {}).get("duration")
    duration = 0.0
    if raw_dur is not None:
        try:
            duration = float(raw_dur)
        except (TypeError, ValueError):
            duration = 0.0
    if duration <= 0.0:
        for s in streams:
            try:
                d = float(s.get("duration") or 0.0)
                if d > duration:
                    duration = d
            except (TypeError, ValueError):
                pass
    if duration <= 0.0:
        raise RuntimeError(f"Could not determine duration for '{resolved.name}'.")
    return round(duration, 3), has_audio


def normalize_cut_ranges(
    cut_ranges: list[tuple[float, float]],
    duration: float,
    min_cut_sec: float = 0.05,
) -> list[tuple[float, float]]:
    """Clamp, sort, and merge overlapping cut ranges within [0, duration]."""
    if duration <= 0.0 or not cut_ranges:
        return []

    cleaned: list[tuple[float, float]] = []
    for raw_start, raw_end in cut_ranges:
        s = max(0.0, min(duration, float(raw_start)))
        e = max(0.0, min(duration, float(raw_end)))
        if e - s >= min_cut_sec:
            cleaned.append((s, e))

    if not cleaned:
        return []

    cleaned.sort(key=lambda item: (item[0], item[1]))
    merged: list[tuple[float, float]] = [cleaned[0]]
    for s, e in cleaned[1:]:
        prev_s, prev_e = merged[-1]
        if s <= prev_e + 0.02:
            merged[-1] = (prev_s, max(prev_e, e))
        else:
            merged.append((s, e))
    return [(round(s, 3), round(e, 3)) for s, e in merged]


def compute_keep_ranges(
    cut_ranges: list[tuple[float, float]],
    duration: float,
    min_keep_sec: float = 0.05,
) -> list[tuple[float, float]]:
    """Return the complementary video ranges to keep after removing cut_ranges."""
    if duration <= 0.0:
        raise ValueError(f"Video duration must be positive, got {duration}.")

    normalized = normalize_cut_ranges(cut_ranges, duration)
    if not normalized:
        return [(0.0, round(duration, 3))]

    keeps: list[tuple[float, float]] = []
    cursor = 0.0
    for cut_s, cut_e in normalized:
        if cut_s - cursor >= min_keep_sec:
            keeps.append((round(cursor, 3), round(cut_s, 3)))
        if cut_e > cursor:
            cursor = cut_e
    if duration - cursor >= min_keep_sec:
        keeps.append((round(cursor, 3), round(duration, 3)))

    if not keeps:
        raise ValueError("Cut ranges remove the entire video; keep at least one part.")
    return keeps


def _map_timestamp_after_cuts(
    ts: float,
    cuts: list[tuple[float, float]],
) -> float:
    """Map an original timeline timestamp into the trimmed timeline."""
    removed = 0.0
    for cut_s, cut_e in cuts:
        if ts >= cut_e:
            removed += cut_e - cut_s
        elif ts > cut_s:
            removed += ts - cut_s
            break
        else:
            break
    return max(0.0, ts - removed)


def remap_segments_after_cuts(
    segments: list[dict[str, Any]],
    cut_ranges: list[tuple[float, float]],
    duration: float | None = None,
    min_segment_sec: float = 0.1,
) -> list[dict[str, Any]]:
    """Drop cut segments and shift/clip surviving segments to match the trimmed video."""
    if not segments:
        return []

    max_end = max(
        (float(seg.get("end", 0.0)) for seg in segments),
        default=0.0,
    )
    ref_duration = max(duration or 0.0, max_end)
    cuts = normalize_cut_ranges(cut_ranges, ref_duration) if ref_duration > 0 else []
    if not cuts:
        return [dict(seg) for seg in segments]

    remapped: list[dict[str, Any]] = []
    for seg in segments:
        orig_s = max(0.0, float(seg.get("start", 0.0)))
        orig_e = max(orig_s, float(seg.get("end", orig_s)))
        new_s = round(_map_timestamp_after_cuts(orig_s, cuts), 3)
        new_e = round(_map_timestamp_after_cuts(orig_e, cuts), 3)
        if new_e - new_s < min_segment_sec:
            continue
        updated = dict(seg)
        updated["start"] = new_s
        updated["end"] = new_e
        remapped.append(updated)
    return remapped


def build_trim_video_cmd(
    video_path: Path,
    output_path: Path,
    keep_ranges: list[tuple[float, float]],
    has_audio: bool = True,
) -> list[str]:
    """Build a frame-accurate FFmpeg trim+concat command for the kept video segments."""
    if not keep_ranges:
        raise ValueError("keep_ranges must contain at least one (start, end) tuple.")

    filter_parts: list[str] = []
    concat_inputs: list[str] = []

    for idx, (start_sec, end_sec) in enumerate(keep_ranges):
        s_str = f"{float(start_sec):.3f}"
        e_str = f"{float(end_sec):.3f}"
        filter_parts.append(
            f"[0:v]trim=start={s_str}:end={e_str},setpts=PTS-STARTPTS[v{idx}]"
        )
        if has_audio:
            filter_parts.append(
                f"[0:a]atrim=start={s_str}:end={e_str},asetpts=PTS-STARTPTS[a{idx}]"
            )
            concat_inputs.append(f"[v{idx}][a{idx}]")
        else:
            concat_inputs.append(f"[v{idx}]")

    n = len(keep_ranges)
    if has_audio:
        filter_parts.append(f"{''.join(concat_inputs)}concat=n={n}:v=1:a=1[vout][aout]")
    else:
        filter_parts.append(f"{''.join(concat_inputs)}concat=n={n}:v=1:a=0[vout]")

    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(video_path),
        "-filter_complex",
        ";".join(filter_parts),
        "-map",
        "[vout]",
    ]
    if has_audio:
        cmd.extend(["-map", "[aout]"])

    cmd.extend(
        [
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "20",
            "-pix_fmt",
            "yuv420p",
        ]
    )
    if has_audio:
        cmd.extend(["-c:a", "aac", "-b:a", "192k"])
    cmd.extend(["-movflags", "+faststart", str(output_path)])
    return cmd


def cut_video_parts(
    video_path: Path,
    output_path: Path,
    cut_ranges: list[tuple[float, float]],
    translated_json: Path | None = None,
    output_json: Path | None = None,
) -> dict[str, Any]:
    """Cut unwanted time ranges out of a video and remap optional translated JSON."""
    resolved_video = video_path.resolve()
    if not resolved_video.is_file():
        raise FileNotFoundError(f"Input video not found: {resolved_video}")

    resolved_out = output_path.resolve()
    resolved_out.parent.mkdir(parents=True, exist_ok=True)

    duration, has_audio = probe_video_info(resolved_video)
    normalized_cuts = normalize_cut_ranges(cut_ranges, duration)
    if not normalized_cuts:
        raise ValueError("Provide at least one valid cut range inside the video duration.")

    keep_ranges = compute_keep_ranges(normalized_cuts, duration)
    cmd = build_trim_video_cmd(
        video_path=resolved_video,
        output_path=resolved_out,
        keep_ranges=keep_ranges,
        has_audio=has_audio,
    )
    run_ffmpeg(cmd, f"cutting {len(normalized_cuts)} part(s) from '{resolved_video.name}'")

    removed_sec = round(sum(e - s for s, e in normalized_cuts), 3)
    kept_sec = round(sum(e - s for s, e in keep_ranges), 3)

    remapped_segments: list[dict[str, Any]] | None = None
    resolved_out_json: str | None = None

    if translated_json is not None and translated_json.is_file():
        payload = json.loads(translated_json.read_text(encoding="utf-8"))
        raw_segs = payload.get("segments")
        if isinstance(raw_segs, list):
            remapped_segments = remap_segments_after_cuts(
                raw_segs, normalized_cuts, duration=duration
            )
            payload["segments"] = remapped_segments
            payload["duration"] = kept_sec
            payload["source_video"] = str(resolved_out)
            target_json = (
                output_json.resolve()
                if output_json is not None
                else resolved_out.with_suffix(".translated_km.json")
            )
            target_json.parent.mkdir(parents=True, exist_ok=True)
            target_json.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            resolved_out_json = str(target_json)

    return {
        "output_video": str(resolved_out),
        "output_json": resolved_out_json,
        "segments": remapped_segments,
        "kept_duration": kept_sec,
        "removed_duration": removed_sec,
        "cut_ranges": [[s, e] for s, e in normalized_cuts],
        "keep_ranges": [[s, e] for s, e in keep_ranges],
    }


def _parse_cuts_json(raw: str) -> list[tuple[float, float]]:
    parsed = json.loads(raw)
    if not isinstance(parsed, list):
        raise ValueError("--cuts must be a JSON array of [start, end] pairs.")
    ranges: list[tuple[float, float]] = []
    for item in parsed:
        if isinstance(item, (list, tuple)) and len(item) == 2:
            ranges.append((float(item[0]), float(item[1])))
        elif isinstance(item, dict) and "start" in item and "end" in item:
            ranges.append((float(item["start"]), float(item["end"])))
        else:
            raise ValueError(f"Invalid cut range entry: {item!r}")
    return ranges


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m pipeline.trim",
        description="Cut/remove unwanted parts from a video and remap Khmer dubbing segments.",
    )
    parser.add_argument("video", type=Path, help="Input video path.")
    parser.add_argument("-o", "--output", type=Path, required=True, help="Output trimmed MP4 path.")
    parser.add_argument(
        "--cuts",
        required=True,
        help='JSON array of [start, end] cut ranges in seconds, e.g. \'[[0, 4.5], [20, 25]]\'.',
    )
    parser.add_argument(
        "--translated-json",
        type=Path,
        default=None,
        help="Optional translated_km.json whose timestamps will be remapped after cutting.",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Optional output path for the remapped translated JSON.",
    )
    parser.add_argument(
        "--json-output",
        action="store_true",
        help="Print structured JSON result to stdout.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        cuts = _parse_cuts_json(args.cuts)
        result = cut_video_parts(
            video_path=args.video,
            output_path=args.output,
            cut_ranges=cuts,
            translated_json=args.translated_json,
            output_json=args.output_json,
        )
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if args.json_output:
        print(json.dumps(result, ensure_ascii=False))
    else:
        print(
            f"Wrote trimmed video to {result['output_video']} "
            f"(kept {result['kept_duration']}s, removed {result['removed_duration']}s)"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
