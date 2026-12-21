"""Single-action CLI to extract normalized audio waveform peaks from a media file."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

from pipeline.audio import _require_ffmpeg


def compute_peaks_from_pcm16(
    pcm_samples: np.ndarray,
    bins: int = 320,
) -> list[float]:
    """Downsample mono PCM16 audio into normalized [0.0, 1.0] amplitude peaks."""
    if bins <= 0:
        raise ValueError(f"bins must be positive, got {bins}")
    if pcm_samples.size == 0:
        return [0.0] * bins

    samples = pcm_samples.astype(np.float32)
    edges = np.linspace(0, samples.size, bins + 1, dtype=np.int64)
    peaks = np.zeros(bins, dtype=np.float32)
    for idx in range(bins):
        start, end = int(edges[idx]), int(edges[idx + 1])
        if end > start:
            peaks[idx] = float(np.max(np.abs(samples[start:end]))) / 32768.0

    max_peak = float(np.max(peaks)) if peaks.size else 0.0
    if max_peak > 1e-6:
        peaks = np.clip(peaks / max_peak, 0.0, 1.0)
    return [round(float(v), 3) for v in peaks]


def extract_video_waveform(
    media_path: Path,
    bins: int = 320,
    sample_rate: int = 8000,
) -> dict[str, Any]:
    """Decode media audio via FFmpeg to PCM16 and return normalized peak bins."""
    resolved = media_path.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Media file not found: {resolved}")

    _require_ffmpeg()
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        str(resolved),
        "-vn",
        "-af",
        "aresample=async=1:first_pts=0",
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "-f",
        "s16le",
        "pipe:1",
    ]
    proc = subprocess.run(cmd, capture_output=True, check=False)
    if proc.returncode != 0 and not proc.stdout:
        stderr_tail = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(
            f"FFmpeg failed extracting waveform from '{resolved.name}': {stderr_tail}"
        )

    raw_bytes = proc.stdout
    usable = len(raw_bytes) - (len(raw_bytes) % 2)
    if usable <= 0:
        return {
            "media": str(resolved),
            "duration": 0.0,
            "bins": bins,
            "peaks": [0.0] * bins,
        }

    pcm = np.frombuffer(raw_bytes[:usable], dtype=np.int16)
    duration = pcm.size / float(sample_rate)
    peaks = compute_peaks_from_pcm16(pcm, bins=bins)
    return {
        "media": str(resolved),
        "duration": round(duration, 3),
        "bins": bins,
        "peaks": peaks,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m pipeline.waveform",
        description="Extract downsampled audio waveform peaks for timeline visualization.",
    )
    parser.add_argument("media_path", type=Path, help="Input video or audio file.")
    parser.add_argument(
        "--bins",
        type=int,
        default=320,
        help="Number of waveform bins to return (default: 320).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print waveform JSON to stdout.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    result = extract_video_waveform(args.media_path, bins=args.bins)
    if args.json:
        print(json.dumps(result, ensure_ascii=False))
    else:
        print(
            f"Extracted {result['bins']} waveform bins ({result['duration']}s) from {result['media']}"
        )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:  # pragma: no cover
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1)
