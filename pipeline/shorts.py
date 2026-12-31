"""Export a dubbed video in 9:16 vertical format (TikTok / Reels / Shorts)."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

from pipeline.audio import run_ffmpeg
from pipeline.merge import (
    BUNDLED_SUBTITLE_FONTS_DIR,
    DEFAULT_SUBTITLE_FONT_NAME,
    build_blur_regions_filter_nodes,
    escape_subtitles_filter_path,
    normalize_blur_regions,
)
from pipeline.subtitles import export_subtitles


def build_vertical_short_cmd(
    video_path: Path,
    output_path: Path,
    subtitle_path: Path | None = None,
    subtitle_font_size: int = 24,
    subtitle_margin_v: int = 64,
    subtitle_box: bool = True,
    blur_region: dict[str, Any] | list[dict[str, Any]] | None = None,
    width: int = 1080,
    height: int = 1920,
) -> list[str]:
    """Build an FFmpeg command that renders a 9:16 vertical video with blurred background."""
    if width <= 0 or height <= 0:
        raise ValueError(f"width and height must be positive, got {width}x{height}.")

    # Background: fill 9:16 canvas, center-crop, blur & slightly dim.
    # Foreground: optional blur/cover mask(s) over hardcoded subs/logo, then fit cleanly inside width.
    normalized_blurs = normalize_blur_regions(blur_region)
    filter_parts = [
        "[0:v]split=2[vbg][vfg]",
        (
            f"[vbg]scale={width}:{height}:force_original_aspect_ratio=increase,"
            f"crop={width}:{height},boxblur=24:4,eq=brightness=-0.08[bg]"
        ),
    ]
    if normalized_blurs:
        filter_parts.extend(
            build_blur_regions_filter_nodes("[vfg]", "[vfg_masked]", normalized_blurs, prefix="smask")
        )
        fg_src = "[vfg_masked]"
    else:
        fg_src = "[vfg]"

    filter_parts.extend(
        [
            f"{fg_src}scale={width}:{height}:force_original_aspect_ratio=decrease[fg]",
            "[bg][fg]overlay=(W-w)/2:(H-h)/2[base]",
        ]
    )

    final_v = "[base]"
    if subtitle_path is not None:
        sub_filter = f"subtitles='{escape_subtitles_filter_path(subtitle_path)}'"
        has_bundled_font = (BUNDLED_SUBTITLE_FONTS_DIR / "KantumruyPro.ttf").is_file()
        if has_bundled_font:
            sub_filter += (
                f":fontsdir='{escape_subtitles_filter_path(BUNDLED_SUBTITLE_FONTS_DIR)}'"
            )
        if subtitle_path.suffix.lower() != ".ass":
            style_parts = [
                f"FontSize={max(12, int(subtitle_font_size))}",
                f"MarginV={max(8, int(subtitle_margin_v))}",
                "Outline=2",
            ]
            if has_bundled_font:
                style_parts.append(f"FontName={DEFAULT_SUBTITLE_FONT_NAME}")
            if subtitle_box:
                style_parts.extend(["BorderStyle=3", "BackColour=&H33000000"])
            sub_filter += f":force_style='{','.join(style_parts)}'"
        filter_parts.append(f"[base]{sub_filter}[vout]")
        final_v = "[vout]"

    filter_complex = ";".join(filter_parts)
    return [
        "ffmpeg",
        "-y",
        "-i",
        str(video_path),
        "-filter_complex",
        filter_complex,
        "-map",
        final_v,
        "-map",
        "0:a?",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "20",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-movflags",
        "+faststart",
        str(output_path),
    ]


def export_vertical_short(
    video_path: Path,
    output_path: Path,
    translated_json: Path | None = None,
    dual_subtitles: bool = False,
    subtitle_font_size: int = 24,
    subtitle_margin_v: int = 64,
    subtitle_box: bool = True,
    subtitle_style: str = "capcut",
    subtitle_config: dict[str, Any] | None = None,
    blur_region: dict[str, Any] | list[dict[str, Any]] | None = None,
    width: int = 1080,
    height: int = 1920,
) -> Path:
    """Render a 9:16 vertical short MP4 from a video and optional translated JSON."""
    resolved_video = video_path.resolve()
    if not resolved_video.is_file():
        raise FileNotFoundError(f"Input video not found: {resolved_video}")

    resolved_out = output_path.resolve()
    resolved_out.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="khmer_short_") as tmp_dir:
        sub_path: Path | None = None
        if translated_json is not None and translated_json.is_file():
            normalized_style = (subtitle_style or "capcut").strip().lower()
            if subtitle_config is not None or normalized_style != "classic":
                sub_path = Path(tmp_dir) / "short_subs.ass"
                export_subtitles(
                    translated_json_path=translated_json,
                    output_path=sub_path,
                    fmt="ass",
                    dual=dual_subtitles,
                    style=normalized_style,
                    font_size=subtitle_font_size,
                    margin_v=subtitle_margin_v,
                    box=subtitle_box,
                    play_res_x=width,
                    play_res_y=height,
                    subtitle_config=subtitle_config,
                )
            else:
                sub_path = Path(tmp_dir) / "short_subs.srt"
                export_subtitles(
                    translated_json_path=translated_json,
                    output_path=sub_path,
                    fmt="srt",
                    dual=dual_subtitles,
                )

        cmd = build_vertical_short_cmd(
            video_path=resolved_video,
            output_path=resolved_out,
            subtitle_path=sub_path,
            subtitle_font_size=subtitle_font_size,
            subtitle_margin_v=subtitle_margin_v,
            subtitle_box=subtitle_box,
            blur_region=blur_region,
            width=width,
            height=height,
        )
        run_ffmpeg(cmd, f"exporting 9:16 vertical short '{resolved_out.name}'")

    return resolved_out


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Export a 9:16 vertical short MP4 (TikTok / Reels / YouTube Shorts)."
    )
    parser.add_argument("video", type=Path, help="Input MP4 video path.")
    parser.add_argument("-o", "--output", type=Path, required=True, help="Output 9:16 MP4 path.")
    parser.add_argument(
        "--translated-json",
        type=Path,
        default=None,
        help="Optional translated_km.json to burn Khmer captions onto the vertical canvas.",
    )
    parser.add_argument("--dual-subtitles", action="store_true", help="Include source + Khmer captions.")
    parser.add_argument("--subtitle-font-size", type=int, default=24)
    parser.add_argument("--subtitle-margin-v", type=int, default=64)
    parser.add_argument("--no-subtitle-box", action="store_true")
    parser.add_argument(
        "--subtitle-style",
        default="capcut",
        choices=["classic", "softbox", "capcut", "karaoke", "bounce", "neon", "minimal", "news"],
        help="Subtitle visual style.",
    )
    parser.add_argument(
        "--subtitle-config",
        default=None,
        help="Optional JSON SubtitleConfig for full custom styling.",
    )
    parser.add_argument(
        "--blur-region",
        default=None,
        help='Optional JSON blur/cover region, e.g. \'{"x":0,"y":0.8,"w":1,"h":0.16,"mode":"blur"}\'.',
    )
    parser.add_argument("--width", type=int, default=1080)
    parser.add_argument("--height", type=int, default=1920)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        blur_region = json.loads(args.blur_region) if args.blur_region else None
        subtitle_config = json.loads(args.subtitle_config) if args.subtitle_config else None
        out = export_vertical_short(
            video_path=args.video,
            output_path=args.output,
            translated_json=args.translated_json,
            dual_subtitles=args.dual_subtitles,
            subtitle_font_size=args.subtitle_font_size,
            subtitle_margin_v=args.subtitle_margin_v,
            subtitle_box=not args.no_subtitle_box,
            subtitle_style=args.subtitle_style,
            subtitle_config=subtitle_config,
            blur_region=blur_region,
            width=args.width,
            height=args.height,
        )
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    print(f"Wrote 9:16 vertical short to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
