"""Merge dubbed Khmer audio back into a source video using FFmpeg."""

from __future__ import annotations

import json
import math
import re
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


# Silky, transparent studio vocal chain tuned for 24 kHz Khmer neural TTS:
# - highpass 85 Hz removes low rumble; lowpass 10 kHz removes fizzy 48 kbps Edge MP3
#   top-end quantization swish for a smooth, rounded high end;
# - warm vocal body (+0.9 dB @ 220 Hz), subtle nasal/glare tame (-1.2 dB @ 950 Hz,
#   -1.0 dB @ 2.9 kHz), gentle presence (+0.6 dB @ 4.5 kHz), and light de-essing
#   to round off sharp Khmer sibilants (ស/ឆ/ច);
# - soft-knee slow-release compressor + clean true-peak ceiling.
STUDIO_VOCAL_POLISH_FILTERS: tuple[str, ...] = (
    "highpass=f=85",
    "lowpass=f=10000",
    "equalizer=f=220:t=q:w=1.2:g=0.9",
    "equalizer=f=950:t=q:w=1.4:g=-1.2",
    "equalizer=f=2900:t=q:w=1.4:g=-1.0",
    "equalizer=f=4500:t=q:w=1.6:g=0.6",
    "deesser=i=0.25:m=0.5:f=0.5:s=o",
    "acompressor=threshold=-18dB:ratio=1.5:attack=22:release=240:knee=4:makeup=1.0dB",
    "alimiter=limit=0.95:attack=5:release=50",
)

_LOUDNORM_JSON_RE = re.compile(r"\{[^{}]*\"input_i\"[^{}]*\}", re.DOTALL)


def _measure_loudnorm_stats(
    wav_path: Path,
    pre_filters: tuple[str, ...] = STUDIO_VOCAL_POLISH_FILTERS,
) -> dict[str, str] | None:
    """Run a fast pass-1 EBU R128 loudness measurement so pass-2 loudnorm uses linear=true.

    Two-pass linear loudnorm applies a single constant gain across the whole track
    instead of single-pass dynamic AGC pumping across silence gaps between lines.
    """
    if not wav_path.is_file() or wav_path.stat().st_size <= 44:
        return None
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        return None
    af = ",".join([*pre_filters, "loudnorm=I=-16:TP=-1.5:LRA=11:print_format=json"])
    try:
        proc = subprocess.run(
            [
                ffmpeg,
                "-hide_banner",
                "-nostats",
                "-i",
                str(wav_path),
                "-af",
                af,
                "-f",
                "null",
                "-",
            ],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    except Exception:
        return None
    if proc.returncode != 0:
        return None
    match = _LOUDNORM_JSON_RE.search(proc.stderr or "")
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
        input_i = float(data["input_i"])
        input_tp = float(data["input_tp"])
        input_lra = float(data["input_lra"])
        input_thresh = float(data["input_thresh"])
        target_offset = float(data["target_offset"])
    except Exception:
        return None
    if not all(
        math.isfinite(v) for v in (input_i, input_tp, input_lra, input_thresh, target_offset)
    ):
        return None
    if input_i <= -65.0 or input_i >= 0.0:
        return None
    return {
        "input_i": f"{input_i:.2f}",
        "input_tp": f"{input_tp:.2f}",
        "input_lra": f"{input_lra:.2f}",
        "input_thresh": f"{input_thresh:.2f}",
        "target_offset": f"{target_offset:.2f}",
    }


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
    loudnorm_stats: dict[str, str] | None = None,
) -> list[str]:
    """Build foreground dub vocal polish, loudness, and gain filters."""
    if not 0.1 <= dub_volume <= 3.0:
        raise ValueError(f"dub_volume must be between 0.1 and 3.0, got {dub_volume}.")
    filters: list[str] = []
    if studio_polish:
        filters.extend(STUDIO_VOCAL_POLISH_FILTERS)
    if normalize_dub:
        if loudnorm_stats:
            filters.append(
                "loudnorm=I=-16:TP=-1.5:LRA=11"
                f":measured_I={loudnorm_stats['input_i']}"
                f":measured_TP={loudnorm_stats['input_tp']}"
                f":measured_LRA={loudnorm_stats['input_lra']}"
                f":measured_thresh={loudnorm_stats['input_thresh']}"
                f":offset={loudnorm_stats['target_offset']}"
                ":linear=true"
            )
        else:
            filters.append("loudnorm=I=-16:TP=-1.5:LRA=11")
    if abs(dub_volume - 1.0) > 1e-3:
        filters.append(f"volume={dub_volume:.3f}")
    return filters


def _build_mix_filter_complex(
    bg_input: str,
    bg_volume: float,
    duck: bool,
    fg_filters: list[str],
    target_sample_rate: int = 48000,
) -> str:
    """Build shared FFmpeg filter_complex graph for dub + background mixing.

    Original video audio (0:a:0) is normalized with ``aresample=async=1:first_pts=0``
    to match the exact sample clock used by ``extract_audio`` during ASR, keeping
    dubbed speech and original background audio sample-locked. Both buses are
    locked to ``target_sample_rate`` so ``loudnorm``'s internal 192 kHz oversampling
    never leaks 96 kHz AAC into the output container.
    """
    fg_chain = ",".join(fg_filters) if fg_filters else "anull"
    # When mixing over raw unseparated video audio (0:a:0), gently carve the
    # speech-intelligibility mid-band on the background bus so original actors'
    # voices step back cleanly instead of clashing with the Khmer dub.
    raw_bg_pocket = (
        ",equalizer=f=1200:t=q:w=0.8:g=-4.5,equalizer=f=2800:t=q:w=1.0:g=-3.5"
        if bg_input == "0:a:0"
        else ""
    )
    bg_chain = (
        f"aresample={target_sample_rate}:async=1:first_pts=0,volume={bg_volume:.3f}{raw_bg_pocket}"
        if bg_input == "0:a:0"
        else f"aresample={target_sample_rate},volume={bg_volume:.3f}"
    )
    fg_sync = f"aresample={target_sample_rate}:async=1:first_pts=0"
    post_mix = "alimiter=limit=0.95:attack=5:release=50"
    if duck:
        return (
            f"[{bg_input}]{bg_chain}[bg];"
            f"[1:a:0]{fg_chain},{fg_sync},asplit=2[fg1][fg2];"
            "[bg][fg1]sidechaincompress=threshold=0.018:ratio=5:attack=25:release=650:knee=6[ducked];"
            f"[ducked][fg2]amix=inputs=2:duration=longest:dropout_transition=0:normalize=0,{post_mix}[aout]"
        )
    return (
        f"[{bg_input}]{bg_chain}[bg];"
        f"[1:a:0]{fg_chain},{fg_sync}[fg];"
        f"[bg][fg]amix=inputs=2:duration=longest:dropout_transition=0:normalize=0,{post_mix}[aout]"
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
    loudnorm_stats: dict[str, str] | None = None,
) -> list[str]:
    """Build FFmpeg command to render an audio-only dub mix preview WAV."""
    if not 0.0 <= bg_volume <= 2.0:
        raise ValueError(f"bg_volume must be between 0.0 and 2.0, got {bg_volume}.")

    fg_filters = _build_dub_audio_filters(
        dub_volume=dub_volume,
        normalize_dub=normalize_dub,
        loudnorm_stats=loudnorm_stats,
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
        replace_filters = [
            *fg_filters,
            f"aresample={sample_rate}:async=1:first_pts=0",
            "alimiter=limit=0.95:attack=5:release=50",
        ]
        audio_filter_args = ["-af", ",".join(replace_filters)]
        return [*base, "-map", "1:a:0", *audio_filter_args, *pcm_args]

    bg_input = "2:a:0" if use_external_bg else "0:a:0"
    filter_complex = _build_mix_filter_complex(
        bg_input, bg_volume, duck, fg_filters, target_sample_rate=sample_rate
    )
    return [*base, "-filter_complex", filter_complex, "-map", "[aout]", *pcm_args]


_HEX_COLOR_RE = re.compile(r"^#[0-9a-fA-F]{6}$")


def _blur_enable_clause(start_time: float | None, end_time: float | None) -> str:
    """Return FFmpeg timeline ``:enable='...'`` clause for an optional [start, end] window."""
    if start_time is not None and end_time is not None:
        return f":enable='between(t,{start_time:.3f},{end_time:.3f})'"
    if start_time is not None:
        return f":enable='gte(t,{start_time:.3f})'"
    if end_time is not None:
        return f":enable='lte(t,{end_time:.3f})'"
    return ""


def normalize_blur_region(blur_region: dict[str, Any] | None) -> dict[str, Any] | None:
    """Validate and normalize a relative blur/mosaic/box/solid mask region."""
    if not isinstance(blur_region, dict):
        return None
    if blur_region.get("enabled") is False:
        return None
    try:
        raw_x = float(blur_region.get("x", 0.0))
        raw_y = float(blur_region.get("y", 0.80))
        w = max(0.02, min(1.0, float(blur_region.get("w", 1.0))))
        h = max(0.02, min(1.0, float(blur_region.get("h", 0.16))))
        raw_angle = float(blur_region.get("angle", 0.0) or 0.0)
    except (TypeError, ValueError):
        return None
    # Wrap rotation angle cleanly into [-180, 180] degrees.
    angle = ((raw_angle + 180.0) % 360.0) - 180.0
    if abs(angle) < 0.05 or abs(abs(angle) - 180.0) < 0.05:
        angle = 0.0
    if angle == 0.0:
        x0 = max(0.0, min(0.98, raw_x))
        x1 = max(x0 + 0.02, min(1.0, raw_x + w))
        y0 = max(0.0, min(0.98, raw_y))
        y1 = max(y0 + 0.02, min(1.0, raw_y + h))
        x = x0
        y = y0
        w = max(0.02, min(1.0 - x, x1 - x0))
        h = max(0.02, min(1.0 - y, y1 - y0))
    else:
        cx = max(0.0, min(1.0, raw_x + w * 0.5))
        cy = max(0.0, min(1.0, raw_y + h * 0.5))
        x = cx - w * 0.5
        y = cy - h * 0.5

    mode = str(blur_region.get("mode") or "blur").strip().lower()
    if mode not in {"blur", "mosaic", "box", "solid"}:
        mode = "blur"

    shape = str(blur_region.get("shape") or "rect").strip().lower()
    if shape not in {"rect", "rounded", "ellipse"}:
        shape = "rect"

    try:
        strength = max(4, min(36, int(round(float(blur_region.get("strength", 16))))))
    except (TypeError, ValueError):
        strength = 16

    default_opacity = 0.92 if mode == "solid" else 1.0
    raw_opacity = blur_region.get("opacity", default_opacity)
    try:
        opacity = max(0.05, min(1.0, float(default_opacity if raw_opacity is None else raw_opacity)))
    except (TypeError, ValueError):
        opacity = default_opacity

    try:
        feather = max(0, min(40, int(round(float(blur_region.get("feather", 0) or 0)))))
    except (TypeError, ValueError):
        feather = 0

    invert = bool(blur_region.get("invert", False))

    raw_color = str(blur_region.get("color") or "#000000").strip()
    color = raw_color.lower() if _HEX_COLOR_RE.fullmatch(raw_color) else "#000000"

    start_time: float | None = None
    end_time: float | None = None
    if blur_region.get("start_time") is not None:
        try:
            st = float(blur_region["start_time"])
            if math.isfinite(st) and st >= 0.0:
                start_time = round(st, 3)
        except (TypeError, ValueError):
            pass
    if blur_region.get("end_time") is not None:
        try:
            et = float(blur_region["end_time"])
            if math.isfinite(et) and et >= 0.0:
                end_time = round(et, 3)
        except (TypeError, ValueError):
            pass
    if start_time is not None and end_time is not None and end_time <= start_time:
        end_time = None

    return {
        "x": round(x, 4),
        "y": round(y, 4),
        "w": round(w, 4),
        "h": round(h, 4),
        "angle": round(angle, 2),
        "mode": mode,
        "shape": shape,
        "strength": strength,
        "opacity": round(opacity, 3),
        "feather": feather,
        "invert": invert,
        "color": color,
        "start_time": start_time,
        "end_time": end_time,
    }


def normalize_blur_regions(
    blur_region: dict[str, Any] | list[dict[str, Any]] | None,
) -> list[dict[str, Any]]:
    """Normalize either a single blur-region dict or a list of blur-region dicts."""
    if blur_region is None:
        return []
    raw_items: list[Any]
    if isinstance(blur_region, list):
        raw_items = blur_region
    elif isinstance(blur_region, dict):
        raw_items = [blur_region]
    else:
        return []
    out: list[dict[str, Any]] = []
    for item in raw_items:
        norm = normalize_blur_region(item)
        if norm is not None:
            out.append(norm)
    return out


def build_blur_region_filter_nodes(
    input_label: str,
    output_label: str,
    region: dict[str, Any],
    prefix: str = "mask",
) -> list[str]:
    """Build FFmpeg filter_complex nodes for blur/mosaic/box/solid masks with shape, rotation,
    opacity, feathering, inversion, and optional [start_time, end_time] gating.
    """
    x = float(region["x"])
    y = float(region["y"])
    w = float(region["w"])
    h = float(region["h"])
    angle = float(region.get("angle", 0.0) or 0.0)
    mode = str(region.get("mode") or "blur")
    shape = str(region.get("shape") or "rect")
    strength = int(region.get("strength") or 16)
    opacity = max(0.05, min(1.0, float(region.get("opacity", 0.92 if mode == "solid" else 1.0))))
    feather = max(0, min(40, int(region.get("feather", 0) or 0)))
    invert = bool(region.get("invert", False))
    color = str(region.get("color") or "#000000")
    if not _HEX_COLOR_RE.fullmatch(color):
        color = "#000000"
    enable_clause = _blur_enable_clause(region.get("start_time"), region.get("end_time"))

    is_simple_rect = abs(angle) < 0.05 and shape == "rect" and feather == 0 and not invert

    # Fast zero-overhead path 1: axis-aligned solid rectangle (supports any color, opacity, and time range)
    if is_simple_rect and mode == "solid":
        return [
            (
                f"{input_label}drawbox="
                f"x=iw*{x:.4f}:y=ih*{y:.4f}:w=iw*{w:.4f}:h=ih*{h:.4f}:"
                f"color={color}@{opacity:.3f}:t=fill{enable_clause}{output_label}"
            )
        ]

    # Fast cropped path 2: axis-aligned opaque rectangular Gaussian blur (blurs only the cropped strip)
    if is_simple_rect and mode == "blur" and opacity >= 0.995:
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
            (
                f"{main_lbl}{blur_lbl}overlay="
                f"x=trunc(W*{x:.4f}/2)*2:y=trunc(H*{y:.4f}/2)*2"
                f"{enable_clause}{output_label}"
            ),
        ]

    # Unified high-speed 1-frame static alpha-mask graph:
    # Supports ANY combination of Gaussian/Mosaic/Box/Solid, Rect/Rounded/Ellipse,
    # 360° rotation, opacity (5%-100%), feathered edges, inverted mask, and time window.
    # Because the mask canvas uses trim=end_frame=1 + alphamerge=eof_action=repeat,
    # shape SDF, rotation, and feathering are computed ONCE on frame 0 instead of per frame.
    cx = x + w * 0.5
    cy = y + h * 0.5
    main_lbl = f"[{prefix}_main]"
    fxsrc_lbl = f"[{prefix}_fxsrc]"
    csrc_lbl = f"[{prefix}_csrc]"
    box_lbl = f"[{prefix}_boxsrc]"
    fx_lbl = f"[{prefix}_fx]"
    black_lbl = f"[{prefix}_black]"
    shape_lbl = f"[{prefix}_shape]"
    mask_lbl = f"[{prefix}_mask]"
    fg_lbl = f"[{prefix}_fg]"

    # 1. Effect layer [fx] in RGBA
    if mode == "solid":
        fx_chain = f"drawbox=x=0:y=0:w=iw:h=ih:color={color}@1:t=fill,format=rgba"
    elif mode == "mosaic":
        blk = max(4, min(64, strength))
        fx_chain = f"pixelize=w={blk}:h={blk},format=rgba"
    elif mode == "box":
        rad = max(2, min(36, strength))
        fx_chain = f"format=rgba,boxblur=lr='min({rad},min(w,h)/2-1)':lp=2"
    else:
        sigma = max(2.0, min(28.0, strength * 0.75))
        fx_chain = f"gblur=sigma={sigma:.1f}:steps=2,format=rgba"

    # 2. Single-frame cropped mask shape (white inside, black outside)
    if shape == "ellipse":
        shape_paint = (
            "format=gray,"
            "geq=lum='if(lte(pow((X-W/2)/(max(1,W/2)),2)+pow((Y-H/2)/(max(1,H/2)),2),1),255,0)',"
            "format=rgba"
        )
    elif shape == "rounded":
        shape_paint = (
            "format=gray,"
            "geq=lum='if(lte("
            "pow(max(abs(X-W/2)-(W/2-min(W,H)*0.22),0),2)+"
            "pow(max(abs(Y-H/2)-(H/2-min(W,H)*0.22),0),2),"
            "pow(min(W,H)*0.22,2)),255,0)',"
            "format=rgba"
        )
    else:
        shape_paint = "drawbox=x=0:y=0:w=iw:h=ih:color=white@1:t=fill,format=rgba"

    rot_suffix = ""
    if abs(angle) >= 0.05:
        ang_expr = f"{angle:.4f}*PI/180"
        rot_suffix = f",rotate={ang_expr}:ow=rotw({ang_expr}):oh=roth({ang_expr}):c=black@0"

    # 3. Full-frame grayscale mask post-processing: feather -> invert -> opacity
    mask_post = ["format=gray"]
    if feather > 0:
        mask_post.append(f"gblur=sigma={feather}:steps=2")
    if invert:
        mask_post.append("negate")
    if opacity < 0.999:
        mask_post.append(f"lut=y='round(val*{opacity:.4f})'")

    return [
        f"{input_label}split=4{main_lbl}{fxsrc_lbl}{csrc_lbl}{box_lbl}",
        f"{fxsrc_lbl}{fx_chain}{fx_lbl}",
        f"{csrc_lbl}trim=end_frame=1,setpts=PTS-STARTPTS,drawbox=x=0:y=0:w=iw:h=ih:color=black@1:t=fill,format=rgba{black_lbl}",
        (
            f"{box_lbl}trim=end_frame=1,setpts=PTS-STARTPTS,"
            f"crop=w=max(2\\,trunc(iw*{w:.4f}/2)*2):h=max(2\\,trunc(ih*{h:.4f}/2)*2):x=0:y=0,"
            f"{shape_paint}{rot_suffix}{shape_lbl}"
        ),
        (
            f"{black_lbl}{shape_lbl}overlay="
            f"x=round(W*{cx:.4f}-w/2):y=round(H*{cy:.4f}-h/2):format=auto,"
            f"{','.join(mask_post)}{mask_lbl}"
        ),
        f"{fx_lbl}{mask_lbl}alphamerge=eof_action=repeat{fg_lbl}",
        f"{main_lbl}{fg_lbl}overlay=0:0:shortest=0{enable_clause},format=yuv420p{output_label}",
    ]


def build_blur_regions_filter_nodes(
    input_label: str,
    output_label: str,
    regions: list[dict[str, Any]],
    prefix: str = "mask",
) -> list[str]:
    """Chain one or more blur/solid mask regions in order."""
    if not regions:
        return []
    if len(regions) == 1:
        return build_blur_region_filter_nodes(
            input_label, output_label, regions[0], prefix=prefix
        )
    nodes: list[str] = []
    cur_in = input_label
    for idx, region in enumerate(regions):
        cur_out = output_label if idx + 1 == len(regions) else f"[{prefix}_step{idx}]"
        nodes.extend(
            build_blur_region_filter_nodes(
                cur_in, cur_out, region, prefix=f"{prefix}{idx}"
            )
        )
        cur_in = cur_out
    return nodes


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
    blur_region: dict[str, Any] | list[dict[str, Any]] | None = None,
    loudnorm_stats: dict[str, str] | None = None,
    soft_subtitle_path: Path | None = None,
) -> list[str]:
    """Build the FFmpeg command to mux or mix dubbed audio into the source video."""
    if not 0.0 <= bg_volume <= 2.0:
        raise ValueError(f"bg_volume must be between 0.0 and 2.0, got {bg_volume}.")
    if burn_subtitles and subtitle_path is None:
        raise ValueError("subtitle_path is required when burn_subtitles=True.")

    fg_filters = _build_dub_audio_filters(
        dub_volume=dub_volume,
        normalize_dub=normalize_dub,
        loudnorm_stats=loudnorm_stats,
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
    next_input_idx = 2
    if use_external_bg:
        base.extend(["-i", str(bg_audio_path)])
        next_input_idx += 1

    soft_sub_args: list[str] = []
    if soft_subtitle_path is not None:
        base.extend(["-i", str(soft_subtitle_path)])
        sub_codec = "srt" if output_video_path.suffix.lower() == ".mkv" else "mov_text"
        soft_sub_args = [
            "-map",
            f"{next_input_idx}:0",
            "-c:s",
            sub_codec,
            "-metadata:s:s:0",
            "language=khm",
            "-metadata:s:s:0",
            "title=Khmer",
        ]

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

    normalized_blurs = normalize_blur_regions(blur_region)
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

    aac_audio_args = [
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-ar",
        "48000",
    ]
    replace_filters = [
        *fg_filters,
        "aresample=48000:async=1:first_pts=0",
        "alimiter=limit=0.95:attack=5:release=50",
    ]

    if normalized_blurs:
        v_nodes = build_blur_regions_filter_nodes("[0:v:0]", "[vmasked]", normalized_blurs)
        if sub_filter is not None:
            v_nodes.append(f"[vmasked]{sub_filter}[vout]")
            v_map = "[vout]"
        else:
            v_map = "[vmasked]"

        if bg_volume == 0.0 or (not video_has_audio and not use_external_bg):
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
                *aac_audio_args,
                *soft_sub_args,
                "-avoid_negative_ts",
                "make_zero",
                "-movflags",
                "+faststart",
                str(output_video_path),
            ]

        bg_input = "2:a:0" if use_external_bg else "0:a:0"
        audio_fc = _build_mix_filter_complex(
            bg_input, bg_volume, duck, fg_filters, target_sample_rate=48000
        )
        return [
            *base,
            "-filter_complex",
            ";".join(v_nodes) + ";" + audio_fc,
            "-map",
            v_map,
            "-map",
            "[aout]",
            *reencode_video_args,
            *aac_audio_args,
            *soft_sub_args,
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
        audio_filter_args = ["-af", ",".join(replace_filters)]
        return [
            *base,
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            *audio_filter_args,
            *video_args,
            *aac_audio_args,
            *soft_sub_args,
            "-avoid_negative_ts",
            "make_zero",
            "-movflags",
            "+faststart",
            str(output_video_path),
        ]

    bg_input = "2:a:0" if use_external_bg else "0:a:0"
    filter_complex = _build_mix_filter_complex(
        bg_input, bg_volume, duck, fg_filters, target_sample_rate=48000
    )

    return [
        *base,
        "-filter_complex",
        filter_complex,
        "-map",
        "0:v:0",
        "-map",
        "[aout]",
        *video_args,
        *aac_audio_args,
        *soft_sub_args,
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
    blur_region: dict[str, Any] | list[dict[str, Any]] | None = None,
    soft_subtitle_path: Path | None = None,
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
    if soft_subtitle_path is not None and not soft_subtitle_path.is_file():
        raise FileNotFoundError(f"Soft subtitle file not found: {soft_subtitle_path}")

    video_has_audio = has_audio_stream(video_path) if bg_volume > 0.0 else False
    loudnorm_stats = (
        _measure_loudnorm_stats(dubbed_audio_path) if normalize_dub else None
    )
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
        loudnorm_stats=loudnorm_stats,
        soft_subtitle_path=soft_subtitle_path,
    )
    run_ffmpeg(cmd, f"merging '{dubbed_audio_path.name}' into '{video_path.name}'")

    if not output_video_path.is_file() or output_video_path.stat().st_size == 0:
        raise RuntimeError(
            f"FFmpeg finished without producing a valid video at: {output_video_path}"
        )
    return output_video_path


def burn_subtitles_only(
    video_path: Path,
    output_video_path: Path,
    subtitle_path: Path,
    blur_region: dict[str, Any] | list[dict[str, Any]] | None = None,
    soft_subtitle_path: Path | None = None,
) -> Path:
    """Fast subtitle (+ optional blur) burn-in copying audio directly without re-running TTS."""
    resolved_video = video_path.resolve()
    resolved_sub = subtitle_path.resolve()
    resolved_out = output_video_path.resolve()
    if not resolved_video.is_file():
        raise FileNotFoundError(f"Input video not found: {resolved_video}")
    if not resolved_sub.is_file():
        raise FileNotFoundError(f"Subtitle file not found: {resolved_sub}")
    resolved_out.parent.mkdir(parents=True, exist_ok=True)

    sub_filter = f"subtitles='{escape_subtitles_filter_path(resolved_sub)}'"
    if (BUNDLED_SUBTITLE_FONTS_DIR / "KantumruyPro.ttf").is_file():
        sub_filter += f":fontsdir='{escape_subtitles_filter_path(BUNDLED_SUBTITLE_FONTS_DIR)}'"

    cmd = ["ffmpeg", "-y", "-i", str(resolved_video)]
    soft_args: list[str] = []
    if soft_subtitle_path is not None and soft_subtitle_path.is_file():
        cmd.extend(["-i", str(soft_subtitle_path.resolve())])
        sub_codec = "srt" if resolved_out.suffix.lower() == ".mkv" else "mov_text"
        soft_args = [
            "-map",
            "1:0",
            "-c:s",
            sub_codec,
            "-metadata:s:s:0",
            "language=khm",
            "-metadata:s:s:0",
            "title=Khmer",
        ]

    normalized_blurs = normalize_blur_regions(blur_region)
    if normalized_blurs:
        v_nodes = build_blur_regions_filter_nodes("[0:v:0]", "[vmasked]", normalized_blurs)
        v_nodes.append(f"[vmasked]{sub_filter}[vout]")
        cmd.extend(["-filter_complex", ";".join(v_nodes), "-map", "[vout]"])
    else:
        cmd.extend(["-vf", sub_filter, "-map", "0:v:0"])

    cmd.extend(
        [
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
            "copy",
            *soft_args,
            "-movflags",
            "+faststart",
            str(resolved_out),
        ]
    )
    run_ffmpeg(cmd, f"burning subtitles into '{resolved_out.name}'")
    if not resolved_out.is_file() or resolved_out.stat().st_size == 0:
        raise RuntimeError(f"FFmpeg finished without producing video at: {resolved_out}")
    return resolved_out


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
    loudnorm_stats = (
        _measure_loudnorm_stats(dubbed_audio_path) if normalize_dub else None
    )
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
        loudnorm_stats=loudnorm_stats,
    )
    run_ffmpeg(cmd, f"rendering audio mix preview for '{video_path.name}'")
    return output_wav_path
