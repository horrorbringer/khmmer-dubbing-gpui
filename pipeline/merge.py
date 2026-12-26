"""Merge dubbed Khmer audio back into a source video using FFmpeg."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Any

from pipeline.audio import run_ffmpeg

BUNDLED_SUBTITLE_FONTS_DIR = Path(__file__).resolve().parent / "assets" / "fonts"
DEFAULT_SUBTITLE_FONT_NAME = "Kantumruy Pro"


def has_audio_stream(video_path: Path) -> bool:
    """Return True if the video file contains at least one audio stream."""
    ffprobe = shutil.which("ffprobe")
    if ffprobe is None:
        return True
    result = subprocess.run(
        [
            ffprobe,
            "-v",
            "error",
            "-select_streams",
            "a",
            "-show_entries",
            "stream=index",
            "-of",
            "csv=p=0",
            str(video_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        return False
    return bool(result.stdout.strip())


def escape_subtitles_filter_path(subtitle_path: Path) -> str:
    """Escape a subtitle file path for FFmpeg's libass subtitles filter."""
    return (
        str(subtitle_path.resolve())
        .replace("\\", "/")
        .replace(":", "\\:")
        .replace("'", "\\'")
    )


# Automatic studio vocal chain tuned for Khmer neural TTS (cuts Edge MP3 nasal/harsh
# mids around 1 kHz & 3.1 kHz, adds clean low-mid warmth and smooth high-end air so
# dubbed speech sounds fuller and more pleasant over video audio).
STUDIO_VOCAL_POLISH_FILTERS: tuple[str, ...] = (
    "highpass=f=80",
    "equalizer=f=190:t=q:w=1.1:g=2.0",
    "equalizer=f=1050:t=q:w=1.4:g=-1.8",
    "equalizer=f=3100:t=q:w=1.5:g=-1.1",
    "treble=g=1.9:f=6000:t=s:w=0.7",
    "acompressor=threshold=-16dB:ratio=1.8:attack=12:release=160:makeup=1.5dB",
    "alimiter=limit=0.95:attack=5:release=50",
)


def polish_vocal_wav(
    wav_path: Path,
    sample_rate: int = 24000,
) -> Path:
    """Apply ``STUDIO_VOCAL_POLISH_FILTERS`` in-place to a single WAV (e.g. voice preview)."""
    if not wav_path.is_file() or wav_path.stat().st_size <= 44:
        return wav_path
    if shutil.which("ffmpeg") is None:
        return wav_path

    tmp_out = wav_path.with_suffix(".polish.wav")
    try:
        cmd = [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(wav_path),
            "-af",
            ",".join(STUDIO_VOCAL_POLISH_FILTERS),
            "-acodec",
            "pcm_s16le",
            "-ar",
            str(sample_rate),
            "-ac",
            "1",
            str(tmp_out),
        ]
        run_ffmpeg(cmd, f"polishing vocal preview '{wav_path.name}'")
        if tmp_out.is_file() and tmp_out.stat().st_size > 44:
            tmp_out.replace(wav_path)
    except Exception:
        pass
    finally:
        tmp_out.unlink(missing_ok=True)
    return wav_path


def _build_dub_audio_filters(
    dub_volume: float = 1.0,
    normalize_dub: bool = False,
    studio_polish: bool = True,
) -> list[str]:
    """Build foreground dub vocal polish, loudness, and gain filters."""
    if not 0.1 <= dub_volume <= 3.0:
        raise ValueError(f"dub_volume must be between 0.1 and 3.0, got {dub_volume}.")
    filters: list[str] = []
    if studio_polish:
        filters.extend(STUDIO_VOCAL_POLISH_FILTERS)
    if normalize_dub:
        filters.append("loudnorm=I=-16:TP=-1.5:LRA=11")
    if abs(dub_volume - 1.0) > 1e-3:
        filters.append(f"volume={dub_volume:.3f}")
    return filters


def _build_mix_filter_complex(
    bg_input: str,
    bg_volume: float,
    duck: bool,
    fg_filters: list[str],
) -> str:
    """Build shared FFmpeg filter_complex graph for dub + background mixing.

    Original video audio (0:a:0) is normalized with ``aresample=async=1:first_pts=0``
    to match the exact sample clock used by ``extract_audio`` during ASR, keeping
    dubbed speech and original background audio sample-locked.
    """
    fg_chain = ",".join(fg_filters) if fg_filters else "anull"
    bg_chain = (
        f"aresample=async=1:first_pts=0,volume={bg_volume:.3f}"
        if bg_input == "0:a:0"
        else f"volume={bg_volume:.3f}"
    )
    if duck:
        return (
            f"[{bg_input}]{bg_chain}[bg];"
            f"[1:a:0]{fg_chain},aresample=async=1:first_pts=0,asplit=2[fg1][fg2];"
            "[bg][fg1]sidechaincompress=threshold=0.02:ratio=6:attack=40:release=250[ducked];"
            "[ducked][fg2]amix=inputs=2:duration=longest:dropout_transition=0:normalize=0[aout]"
        )
    return (
        f"[{bg_input}]{bg_chain}[bg];"
        f"[1:a:0]{fg_chain},aresample=async=1:first_pts=0[fg];"
        "[bg][fg]amix=inputs=2:duration=longest:dropout_transition=0:normalize=0[aout]"
    )


def build_audio_mix_cmd(
    video_path: Path,
    dubbed_audio_path: Path,
    output_wav_path: Path,
    bg_volume: float = 0.0,
    duck: bool = False,
    video_has_audio: bool = True,
    bg_audio_path: Path | None = None,
    dub_volume: float = 1.0,
    normalize_dub: bool = False,
    sample_rate: int = 24000,
) -> list[str]:
    """Build FFmpeg command to render an audio-only dub mix preview WAV."""
    if not 0.0 <= bg_volume <= 2.0:
        raise ValueError(f"bg_volume must be between 0.0 and 2.0, got {bg_volume}.")

    fg_filters = _build_dub_audio_filters(
        dub_volume=dub_volume,
        normalize_dub=normalize_dub,
    )
    use_external_bg = bg_volume > 0.0 and bg_audio_path is not None
    base = [
        "ffmpeg",
        "-y",
        "-i",
        str(video_path),
        "-i",
        str(dubbed_audio_path),
    ]
    if use_external_bg:
        base.extend(["-i", str(bg_audio_path)])

    pcm_args = [
        "-vn",
        "-acodec",
        "pcm_s16le",
        "-ar",
        str(sample_rate),
        "-ac",
        "1",
        str(output_wav_path),
    ]

    if bg_volume == 0.0 or (not video_has_audio and not use_external_bg):
        replace_filters = [*fg_filters, "aresample=async=1:first_pts=0"]
        audio_filter_args = ["-af", ",".join(replace_filters)]
        return [*base, "-map", "1:a:0", *audio_filter_args, *pcm_args]

    bg_input = "2:a:0" if use_external_bg else "0:a:0"
    filter_complex = _build_mix_filter_complex(bg_input, bg_volume, duck, fg_filters)
    return [*base, "-filter_complex", filter_complex, "-map", "[aout]", *pcm_args]


def normalize_blur_region(blur_region: dict[str, Any] | None) -> dict[str, Any] | None:
    """Validate and normalize a relative blur/solid mask region (0.0-1.0 coords)."""
    if not isinstance(blur_region, dict):
        return None
    if blur_region.get("enabled") is False:
        return None
    try:
        x = max(0.0, min(0.98, float(blur_region.get("x", 0.0))))
        y = max(0.0, min(0.98, float(blur_region.get("y", 0.80))))
        w = max(0.02, min(1.0 - x, float(blur_region.get("w", 1.0))))
        h = max(0.02, min(1.0 - y, float(blur_region.get("h", 0.16))))
    except (TypeError, ValueError):
        return None
    mode = str(blur_region.get("mode") or "blur").strip().lower()
    if mode not in {"blur", "solid"}:
        mode = "blur"
    try:
        strength = max(4, min(36, int(round(float(blur_region.get("strength", 16))))))
    except (TypeError, ValueError):
        strength = 16
    return {
        "x": round(x, 4),
        "y": round(y, 4),
        "w": round(w, 4),
        "h": round(h, 4),
        "mode": mode,
        "strength": strength,
    }


def build_blur_region_filter_nodes(
    input_label: str,
    output_label: str,
    region: dict[str, Any],
    prefix: str = "mask",
) -> list[str]:
    """Build FFmpeg filter_complex nodes that blur or cover a relative rectangle."""
    x = float(region["x"])
    y = float(region["y"])
    w = float(region["w"])
    h = float(region["h"])
    mode = str(region.get("mode") or "blur")
    strength = int(region.get("strength") or 16)

    if mode == "solid":
        return [
            (
                f"{input_label}drawbox="
                f"x=iw*{x:.4f}:y=ih*{y:.4f}:w=iw*{w:.4f}:h=ih*{h:.4f}:"
                f"color=black@0.92:t=fill{output_label}"
            )
        ]

    # Gaussian blur (gblur) safely handles any strip height/resolution without boxblur radius errors.
    sigma = max(2.0, min(24.0, strength * 0.75))
    main_lbl = f"[{prefix}_main]"
    src_lbl = f"[{prefix}_src]"
    blur_lbl = f"[{prefix}_blur]"
    return [
        f"{input_label}split=2{main_lbl}{src_lbl}",
        (
            f"{src_lbl}crop="
            f"w=max(2\\,trunc(iw*{w:.4f}/2)*2):"
            f"h=max(2\\,trunc(ih*{h:.4f}/2)*2):"
            f"x=trunc(iw*{x:.4f}/2)*2:"
            f"y=trunc(ih*{y:.4f}/2)*2,"
            f"gblur=sigma={sigma:.1f}{blur_lbl}"
        ),
        f"{main_lbl}{blur_lbl}overlay=x=trunc(W*{x:.4f}/2)*2:y=trunc(H*{y:.4f}/2)*2{output_label}",
    ]


def build_merge_cmd(
    video_path: Path,
    dubbed_audio_path: Path,
    output_video_path: Path,
    bg_volume: float = 0.0,
    duck: bool = False,
    video_has_audio: bool = True,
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
    blur_region: dict[str, Any] | None = None,
) -> list[str]:
    """Build the FFmpeg command to mux or mix dubbed audio into the source video."""
    if not 0.0 <= bg_volume <= 2.0:
        raise ValueError(f"bg_volume must be between 0.0 and 2.0, got {bg_volume}.")
    if burn_subtitles and subtitle_path is None:
        raise ValueError("subtitle_path is required when burn_subtitles=True.")

    fg_filters = _build_dub_audio_filters(
        dub_volume=dub_volume,
        normalize_dub=normalize_dub,
    )
    use_external_bg = bg_volume > 0.0 and bg_audio_path is not None
    base = [
        "ffmpeg",
        "-y",
        "-i",
        str(video_path),
        "-i",
        str(dubbed_audio_path),
    ]
    if use_external_bg:
        base.extend(["-i", str(bg_audio_path)])

    sub_filter: str | None = None
    if burn_subtitles and subtitle_path is not None:
        sub_filter = f"subtitles='{escape_subtitles_filter_path(subtitle_path)}'"
        has_bundled_font = (BUNDLED_SUBTITLE_FONTS_DIR / "KantumruyPro.ttf").is_file()
        if has_bundled_font:
            sub_filter += f":fontsdir='{escape_subtitles_filter_path(BUNDLED_SUBTITLE_FONTS_DIR)}'"
        pos = (subtitle_position or "bottom").strip().lower()
        # ASS files carry their own complete styling & CapCut/Karaoke animations.
        if subtitle_path.suffix.lower() != ".ass" and (
            has_bundled_font
            or subtitle_font_size != 20
            or subtitle_margin_v != 28
            or subtitle_outline != 2
            or subtitle_box
            or pos == "top"
        ):
            style_parts = [
                f"FontSize={max(10, int(subtitle_font_size))}",
                f"MarginV={max(0, int(subtitle_margin_v))}",
                f"Outline={max(0, int(subtitle_outline))}",
            ]
            if has_bundled_font:
                style_parts.append(f"FontName={DEFAULT_SUBTITLE_FONT_NAME}")
            if subtitle_box:
                style_parts.extend(["BorderStyle=3", "BackColour=&H26000000"])
            if pos == "top":
                style_parts.append("Alignment=6")
            style = ",".join(style_parts)
            sub_filter += f":force_style='{style}'"

    normalized_blur = normalize_blur_region(blur_region)
    reencode_video_args = [
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "20",
        "-pix_fmt",
        "yuv420p",
    ]

    if normalized_blur is not None:
        v_nodes = build_blur_region_filter_nodes("[0:v:0]", "[vmasked]", normalized_blur)
        if sub_filter is not None:
            v_nodes.append(f"[vmasked]{sub_filter}[vout]")
            v_map = "[vout]"
        else:
            v_map = "[vmasked]"

        if bg_volume == 0.0 or (not video_has_audio and not use_external_bg):
            replace_filters = [*fg_filters, "aresample=async=1:first_pts=0"]
            audio_filter_args = ["-af", ",".join(replace_filters)]
            return [
                *base,
                "-filter_complex",
                ";".join(v_nodes),
                "-map",
                v_map,
                "-map",
                "1:a:0",
                *audio_filter_args,
                *reencode_video_args,
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-avoid_negative_ts",
                "make_zero",
                "-movflags",
                "+faststart",
                str(output_video_path),
            ]

        bg_input = "2:a:0" if use_external_bg else "0:a:0"
        audio_fc = _build_mix_filter_complex(bg_input, bg_volume, duck, fg_filters)
        return [
            *base,
            "-filter_complex",
            ";".join(v_nodes) + ";" + audio_fc,
            "-map",
            v_map,
            "-map",
            "[aout]",
            *reencode_video_args,
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-avoid_negative_ts",
            "make_zero",
            "-movflags",
            "+faststart",
            str(output_video_path),
        ]

    if sub_filter is not None:
        video_args = ["-vf", sub_filter, *reencode_video_args]
    else:
        video_args = ["-c:v", "copy"]

    if bg_volume == 0.0 or (not video_has_audio and not use_external_bg):
        replace_filters = [*fg_filters, "aresample=async=1:first_pts=0"]
        audio_filter_args = ["-af", ",".join(replace_filters)]
        return [
            *base,
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            *audio_filter_args,
            *video_args,
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-avoid_negative_ts",
            "make_zero",
            "-movflags",
            "+faststart",
            str(output_video_path),
        ]

    bg_input = "2:a:0" if use_external_bg else "0:a:0"
    filter_complex = _build_mix_filter_complex(bg_input, bg_volume, duck, fg_filters)

    return [
        *base,
        "-filter_complex",
        filter_complex,
        "-map",
        "0:v:0",
        "-map",
        "[aout]",
        *video_args,
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-avoid_negative_ts",
        "make_zero",
        "-movflags",
        "+faststart",
        str(output_video_path),
    ]


def merge_dubbed_audio(
    video_path: Path,
    dubbed_audio_path: Path,
    output_video_path: Path,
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
    blur_region: dict[str, Any] | None = None,
) -> Path:
    """Mux or mix dubbed Khmer audio into a video file and return output path."""
    if not video_path.is_file():
        raise FileNotFoundError(f"Input video not found: {video_path}")
    if not dubbed_audio_path.is_file():
        raise FileNotFoundError(f"Dubbed audio file not found: {dubbed_audio_path}")
    if bg_audio_path is not None and not bg_audio_path.is_file():
        raise FileNotFoundError(f"Background audio file not found: {bg_audio_path}")
    if burn_subtitles:
        if subtitle_path is None:
            raise ValueError("subtitle_path is required when burn_subtitles=True.")
        if not subtitle_path.is_file():
            raise FileNotFoundError(f"Subtitle file not found: {subtitle_path}")

    video_has_audio = has_audio_stream(video_path) if bg_volume > 0.0 else False
    output_video_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = build_merge_cmd(
        video_path=video_path,
        dubbed_audio_path=dubbed_audio_path,
        output_video_path=output_video_path,
        bg_volume=bg_volume,
        duck=duck,
        video_has_audio=video_has_audio,
        subtitle_path=subtitle_path,
        burn_subtitles=burn_subtitles,
        bg_audio_path=bg_audio_path,
        dub_volume=dub_volume,
        normalize_dub=normalize_dub,
        subtitle_font_size=subtitle_font_size,
        subtitle_margin_v=subtitle_margin_v,
        subtitle_outline=subtitle_outline,
        subtitle_box=subtitle_box,
        subtitle_position=subtitle_position,
        blur_region=blur_region,
    )
    run_ffmpeg(cmd, f"merging '{dubbed_audio_path.name}' into '{video_path.name}'")

    if not output_video_path.is_file() or output_video_path.stat().st_size == 0:
        raise RuntimeError(
            f"FFmpeg finished without producing a valid video at: {output_video_path}"
        )
    return output_video_path


def mix_dub_audio_preview(
    video_path: Path,
    dubbed_audio_path: Path,
    output_wav_path: Path,
    bg_volume: float = 0.0,
    duck: bool = False,
    bg_audio_path: Path | None = None,
    dub_volume: float = 1.0,
    normalize_dub: bool = False,
) -> Path:
    """Render an audio-only dub mix WAV without re-encoding or muxing video frames."""
    if not video_path.is_file():
        raise FileNotFoundError(f"Input video not found: {video_path}")
    if not dubbed_audio_path.is_file():
        raise FileNotFoundError(f"Dubbed audio file not found: {dubbed_audio_path}")
    if bg_audio_path is not None and not bg_audio_path.is_file():
        raise FileNotFoundError(f"Background audio file not found: {bg_audio_path}")

    video_has_audio = has_audio_stream(video_path) if bg_volume > 0.0 else False
    output_wav_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = build_audio_mix_cmd(
        video_path=video_path,
        dubbed_audio_path=dubbed_audio_path,
        output_wav_path=output_wav_path,
        bg_volume=bg_volume,
        duck=duck,
        video_has_audio=video_has_audio,
        bg_audio_path=bg_audio_path,
        dub_volume=dub_volume,
        normalize_dub=normalize_dub,
    )
    run_ffmpeg(cmd, f"rendering audio mix preview for '{video_path.name}'")
    return output_wav_path
