"""Milestone 4 CLI: video + dubbed_audio.wav -> dubbed_video.mp4."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from pipeline.merge import merge_dubbed_audio


def run_m4(
    video_path: Path,
    dubbed_audio_path: Path,
    output_path: Path | None = None,
    bg_volume: float = 0.0,
    duck: bool = False,
    subtitle_path: Path | None = None,
    burn_subtitles: bool = False,
    bg_audio_path: Path | None = None,
    dub_volume: float = 1.0,
    normalize_dub: bool = False,
    subtitle_font_size: int = 20,
    subtitle_margin_v: int = 28,
    subtitle_outline: int = 2,
    subtitle_box: bool = False,
    subtitle_position: str = "bottom",
    blur_region: dict[str, Any] | list[dict[str, Any]] | None = None,
    soft_subtitle_path: Path | None = None,
) -> Path:
    """Merge dubbed audio into a video and write the output MP4."""
    resolved_video = video_path.resolve()
    resolved_audio = dubbed_audio_path.resolve()
    resolved_output = (
        output_path.resolve()
        if output_path is not None
        else resolved_video.with_name(f"{resolved_video.stem}_dubbed.mp4")
    )
    print(
        f"[merge] Muxing dubbed audio into {resolved_output.name} "
        f"(bg_volume={bg_volume:.2f}, duck={duck}, burn_subtitles={burn_subtitles})...",
        file=sys.stderr,
        flush=True,
    )
    return merge_dubbed_audio(
        video_path=resolved_video,
        dubbed_audio_path=resolved_audio,
        output_video_path=resolved_output,
        bg_volume=bg_volume,
        duck=duck,
        subtitle_path=subtitle_path.resolve() if subtitle_path is not None else None,
        burn_subtitles=burn_subtitles,
        bg_audio_path=bg_audio_path.resolve() if bg_audio_path is not None else None,
        dub_volume=dub_volume,
        normalize_dub=normalize_dub,
        subtitle_font_size=subtitle_font_size,
        subtitle_margin_v=subtitle_margin_v,
        subtitle_outline=subtitle_outline,
        subtitle_box=subtitle_box,
        subtitle_position=subtitle_position,
        blur_region=blur_region,
        soft_subtitle_path=soft_subtitle_path.resolve() if soft_subtitle_path is not None else None,
    )


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser for the Milestone 4 CLI."""
    parser = argparse.ArgumentParser(
        prog="python -m pipeline.m4_merge",
        description="Merge dubbed Khmer audio into the source video.",
    )
    parser.add_argument("video", type=Path, help="Path to the source video file.")
    parser.add_argument(
        "dubbed_audio",
        type=Path,
        help="Path to the dubbed Khmer audio WAV file.",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Path for dubbed output MP4 (default: <video>_dubbed.mp4).",
    )
    parser.add_argument(
        "--bg-volume",
        type=float,
        default=0.0,
        help="Original video audio volume (0.0 replaces audio; e.g. 0.15 keeps quiet background). Default: 0.0.",
    )
    parser.add_argument(
        "--duck",
        action="store_true",
        help="Duck original background audio when dubbed speech is active (requires --bg-volume > 0).",
    )
    parser.add_argument(
        "--subtitles",
        type=Path,
        default=None,
        help="Optional .srt or .vtt subtitle file to burn into the output video.",
    )
    parser.add_argument(
        "--burn-subtitles",
        action="store_true",
        help="Burn --subtitles into video frames (re-encodes video with libx264).",
    )
    parser.add_argument(
        "--bg-audio",
        type=Path,
        default=None,
        help="Optional pre-separated instrumental/SFX WAV to mix instead of original video audio.",
    )
    parser.add_argument(
        "--dub-volume",
        type=float,
        default=1.0,
        help="Khmer dub voice gain multiplier (0.1-3.0). Default: 1.0.",
    )
    parser.add_argument(
        "--normalize-dub",
        action="store_true",
        help="Apply FFmpeg EBU R128 loudness normalization (-16 LUFS) to dubbed speech.",
    )
    parser.add_argument(
        "--subtitle-font-size",
        type=int,
        default=20,
        help="Font size for burned subtitles. Default: 20.",
    )
    parser.add_argument(
        "--subtitle-margin-v",
        type=int,
        default=28,
        help="Bottom vertical margin for burned subtitles. Default: 28.",
    )
    parser.add_argument(
        "--subtitle-outline",
        type=int,
        default=2,
        help="Outline thickness for burned subtitles. Default: 2.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for Milestone 4."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        out_path = run_m4(
            video_path=args.video,
            dubbed_audio_path=args.dubbed_audio,
            output_path=args.output,
            bg_volume=args.bg_volume,
            duck=args.duck,
            subtitle_path=args.subtitles,
            burn_subtitles=args.burn_subtitles,
            bg_audio_path=args.bg_audio,
            dub_volume=args.dub_volume,
            normalize_dub=args.normalize_dub,
            subtitle_font_size=args.subtitle_font_size,
            subtitle_margin_v=args.subtitle_margin_v,
            subtitle_outline=args.subtitle_outline,
        )
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    mode = "replace" if args.bg_volume == 0.0 else (
        f"duck+mix(bg={args.bg_volume})" if args.duck else f"mix(bg={args.bg_volume})"
    )
    print(f"Wrote dubbed video [{mode}] to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
