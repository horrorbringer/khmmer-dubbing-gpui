"""Import and export subtitles (.srt / .vtt / .ass) and embedded subtitle streams."""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from pipeline.audio import run_ffmpeg

_KHMER_RE = re.compile(r"[\u1780-\u17FF]")
_TAG_RE = re.compile(r"<[^>]+>|\{[^}]+\}")
_SPEAKER_PREFIX_RE = re.compile(r"^\[?(SPEAKER_\d{1,3}|Speaker\s*\d+)\]?\s*:\s*(.+)$")
_TIMESTAMP_RANGE_RE = re.compile(
    r"(?P<start>(?:\d{1,2}:)?\d{1,2}:\d{2}[.,]\d{1,3})\s*-->\s*(?P<end>(?:\d{1,2}:)?\d{1,2}:\d{2}[.,]\d{1,3})"
)
_TEXT_SUBTITLE_CODECS = {
    "subrip",
    "srt",
    "ass",
    "ssa",
    "webvtt",
    "mov_text",
    "text",
    "utf8",
}


def contains_khmer(text: str) -> bool:
    """Return True if text contains any Khmer script characters."""
    return bool(_KHMER_RE.search(text or ""))


def parse_timestamp(raw: str) -> float:
    """Parse SRT ('00:01:05,432'), VTT ('01:05.432'), or ASS ('0:01:05.43') timecodes."""
    cleaned = raw.strip().replace(",", ".")
    parts = cleaned.split(":")
    if len(parts) == 2:
        hours = 0
        minutes = int(parts[0])
        sec_part = parts[1]
    elif len(parts) == 3:
        hours = int(parts[0])
        minutes = int(parts[1])
        sec_part = parts[2]
    else:
        raise ValueError(f"Invalid subtitle timestamp: '{raw}'")

    if "." in sec_part:
        sec_str, frac_str = sec_part.split(".", 1)
        secs = int(sec_str)
        # ASS timestamps use centiseconds (2 digits); SRT/VTT use milliseconds (3 digits).
        millis = int(frac_str.ljust(3, "0")[:3])
    else:
        secs = int(sec_part)
        millis = 0

    return round(hours * 3600 + minutes * 60 + secs + millis / 1000.0, 3)


def _clean_cue_lines(lines: list[str], default_speaker: str = "SPEAKER_00") -> tuple[str, str]:
    joined = " ".join(
        part.strip()
        for line in lines
        for part in re.sub(r"\\N|\\n", " ", line).splitlines()
        if part.strip()
    )
    no_tags = _TAG_RE.sub("", joined)
    normalized = re.sub(r"\s+", " ", no_tags).strip()
    if not normalized:
        return default_speaker, ""
    match = _SPEAKER_PREFIX_RE.match(normalized)
    if match:
        spk = match.group(1).strip().upper().replace(" ", "_")
        if spk.startswith("SPEAKER") and "_" not in spk:
            spk = f"SPEAKER_{spk[7:].zfill(2)}"
        return spk, match.group(2).strip()
    return default_speaker, normalized


def _parse_srt_or_vtt(content: str) -> list[dict[str, Any]]:
    text = content.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    blocks = re.split(r"\n{2,}", text)
    segments: list[dict[str, Any]] = []

    for block in blocks:
        lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        if not lines:
            continue
        header_upper = lines[0].upper()
        if header_upper.startswith(("WEBVTT", "NOTE", "STYLE", "REGION")):
            continue

        time_idx = -1
        match = None
        for idx, line in enumerate(lines[:3]):
            m = _TIMESTAMP_RANGE_RE.search(line)
            if m:
                time_idx = idx
                match = m
                break
        if match is None:
            continue

        start_sec = max(0.0, parse_timestamp(match.group("start")))
        end_sec = max(start_sec + 0.1, parse_timestamp(match.group("end")))
        body_lines = lines[time_idx + 1 :]
        speaker, cleaned = _clean_cue_lines(body_lines)
        if not cleaned:
            continue
        segments.append(
            {
                "start": start_sec,
                "end": end_sec,
                "speaker": speaker,
                "text": cleaned,
            }
        )

    segments.sort(key=lambda item: (float(item["start"]), float(item["end"])))
    return segments


def _parse_ass_ssa(content: str) -> list[dict[str, Any]]:
    text = content.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    fields = ["Layer", "Start", "End", "Style", "Name", "MarginL", "MarginR", "MarginV", "Effect", "Text"]
    segments: list[dict[str, Any]] = []

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if line.lower().startswith("format:") and "start" in line.lower() and "text" in line.lower():
            raw_fields = [f.strip() for f in line.split(":", 1)[1].split(",")]
            if raw_fields:
                fields = raw_fields
            continue
        if not line.lower().startswith("dialogue:"):
            continue
        payload = line.split(":", 1)[1].lstrip()
        parts = payload.split(",", maxsplit=len(fields) - 1)
        if len(parts) < len(fields):
            continue
        row = dict(zip(fields, parts))
        try:
            start_sec = max(0.0, parse_timestamp(row.get("Start", "0:00:00.00")))
            end_sec = max(start_sec + 0.1, parse_timestamp(row.get("End", "0:00:00.10")))
        except ValueError:
            continue
        actor = row.get("Name", "").strip()
        default_spk = actor if actor else "SPEAKER_00"
        speaker, cleaned = _clean_cue_lines([row.get("Text", "")], default_speaker=default_spk)
        if not cleaned:
            continue
        segments.append(
            {
                "start": start_sec,
                "end": end_sec,
                "speaker": speaker,
                "text": cleaned,
            }
        )

    segments.sort(key=lambda item: (float(item["start"]), float(item["end"])))
    return segments


def parse_subtitle_file(subtitle_path: Path) -> list[dict[str, Any]]:
    """Parse an external .srt, .vtt, or .ass/.ssa subtitle file into segments."""
    resolved = subtitle_path.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Subtitle file not found: {resolved}")

    suffix = resolved.suffix.lower()
    if suffix not in {".srt", ".vtt", ".ass", ".ssa"}:
        raise ValueError(
            f"Unsupported subtitle extension '{resolved.suffix}'. Supported: .srt, .vtt, .ass, .ssa"
        )

    raw = resolved.read_text(encoding="utf-8-sig", errors="replace")
    segments = _parse_ass_ssa(raw) if suffix in {".ass", ".ssa"} else _parse_srt_or_vtt(raw)
    if not segments:
        raise ValueError(f"No readable subtitle cues found in '{resolved.name}'.")
    return segments


def probe_subtitle_streams(video_path: Path) -> list[dict[str, Any]]:
    """List embedded subtitle streams inside a video container using ffprobe."""
    resolved = video_path.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Video file not found: {resolved}")

    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        return []

    proc = subprocess.run(
        [
            ffprobe,
            "-v",
            "quiet",
            "-print_format",
            "json",
            "-show_streams",
            "-select_streams",
            "s",
            str(resolved),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=15,
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        return []

    try:
        payload = json.loads(proc.stdout)
    except json.JSONDecodeError:
        return []

    streams: list[dict[str, Any]] = []
    for sub_idx, stream in enumerate(payload.get("streams") or []):
        codec = str(stream.get("codec_name") or "").lower()
        tags = stream.get("tags") or {}
        language = str(tags.get("language") or tags.get("LANGUAGE") or "").strip()
        title = str(tags.get("title") or tags.get("TITLE") or "").strip()
        streams.append(
            {
                "stream_index": sub_idx,
                "codec_name": codec or "unknown",
                "language": language,
                "title": title,
                "is_text": codec in _TEXT_SUBTITLE_CODECS,
            }
        )
    return streams


def probe_video_dimensions(video_path: Path) -> tuple[int, int]:
    """Return `(width, height)` of the primary video stream via ffprobe (fallback 1920x1080)."""
    resolved = video_path.resolve()
    ffprobe = shutil.which("ffprobe")
    if not ffprobe or not resolved.is_file():
        return (1920, 1080)
    try:
        proc = subprocess.run(
            [
                ffprobe,
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=width,height",
                "-of",
                "csv=s=x:p=0",
                str(resolved),
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if proc.returncode == 0:
            raw = proc.stdout.strip().splitlines()[0].strip() if proc.stdout.strip() else ""
            if "x" in raw:
                w_str, h_str = raw.split("x", 1)
                w, h = int(w_str), int(h_str)
                if w > 0 and h > 0:
                    return (w, h)
    except Exception:
        pass
    return (1920, 1080)


def extract_subtitle_stream(
    video_path: Path,
    stream_index: int,
    output_srt_path: Path,
) -> Path:
    """Extract a text-based embedded subtitle track into an .srt file."""
    resolved = video_path.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Video file not found: {resolved}")
    if stream_index < 0:
        raise ValueError(f"stream_index must be >= 0, got {stream_index}")

    out_resolved = output_srt_path.resolve()
    out_resolved.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(resolved),
        "-map",
        f"0:s:{int(stream_index)}",
        "-c:s",
        "srt",
        str(out_resolved),
    ]
    run_ffmpeg(cmd, f"extracting subtitle track #{stream_index} from '{resolved.name}'")
    return out_resolved


def format_timestamp(seconds: float, fmt: str = "srt") -> str:
    """Format seconds as SRT ('HH:MM:SS,mmm') or VTT ('HH:MM:SS.mmm')."""
    total_ms = max(0, int(round(float(seconds) * 1000)))
    hours, rem = divmod(total_ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, millis = divmod(rem, 1_000)
    sep = "," if fmt == "srt" else "."
    return f"{hours:02d}:{minutes:02d}:{secs:02d}{sep}{millis:03d}"


def build_subtitle_text(
    segments: list[dict[str, Any]],
    fmt: str = "srt",
    dual: bool = False,
) -> str:
    """Render pipeline segments into SRT or WebVTT subtitle text."""
    normalized_fmt = fmt.lower().strip()
    if normalized_fmt not in {"srt", "vtt"}:
        raise ValueError(f"Unsupported subtitle format '{fmt}'. Use 'srt' or 'vtt'.")

    cues: list[str] = []
    cue_index = 1

    for seg in segments:
        km_text = str(seg.get("km_text") or seg.get("text") or "").strip()
        source_text = str(seg.get("source_text") or "").strip()

        lines: list[str] = []
        if km_text:
            lines.append(km_text)
            if dual and source_text and source_text != km_text:
                lines.append(source_text)
        elif source_text:
            # Allow exporting transcribed M1 scripts (.srt/.vtt) before M2 translation.
            lines.append(source_text)
        if not lines:
            continue

        start_sec = max(0.0, float(seg.get("start", 0.0)))
        end_sec = max(start_sec + 0.1, float(seg.get("end", start_sec + 0.1)))
        time_line = (
            f"{format_timestamp(start_sec, normalized_fmt)} --> "
            f"{format_timestamp(end_sec, normalized_fmt)}"
        )
        body = "\n".join(lines)
        if normalized_fmt == "srt":
            cues.append(f"{cue_index}\n{time_line}\n{body}")
        else:
            cues.append(f"{time_line}\n{body}")
        cue_index += 1

    joined = "\n\n".join(cues)
    if normalized_fmt == "vtt":
        return f"WEBVTT\n\n{joined}\n" if joined else "WEBVTT\n"
    return f"{joined}\n" if joined else ""


ASS_SUBTITLE_STYLES: tuple[str, ...] = (
    "classic",
    "softbox",
    "capcut",
    "karaoke",
    "bounce",
    "neon",
    "minimal",
    "news",
)

ASS_ANIMATIONS: tuple[str, ...] = ("none", "pop", "fade", "slide", "karaoke", "bounce")

_HEX_RGB_RE = re.compile(r"^#?[0-9a-fA-F]{6}$")

SPEAKER_SUBTITLE_PALETTE: tuple[str, ...] = (
    "#ffffff",
    "#ffe04c",
    "#38bdf8",
    "#4ade80",
    "#f472b6",
    "#fb923c",
    "#c084fc",
    "#2dd4bf",
)


def hex_to_ass_color(hex_rgb: str, opacity: float = 1.0) -> str:
    """Convert '#RRGGBB' + opacity (0.0 transparent .. 1.0 opaque) into ASS '&HAABBGGRR'."""
    raw = str(hex_rgb or "#ffffff").strip()
    if not _HEX_RGB_RE.fullmatch(raw):
        raw = "#ffffff"
    digits = raw.lstrip("#")
    rr = digits[0:2].upper()
    gg = digits[2:4].upper()
    bb = digits[4:6].upper()
    op = max(0.0, min(1.0, float(opacity)))
    aa = f"{int(round((1.0 - op) * 255)):02X}"
    return f"&H{aa}{bb}{gg}{rr}"


def _style_preset_defaults(style: str, box: bool = False) -> dict[str, Any]:
    s = (style or "classic").strip().lower()
    if s == "capcut":
        return {
            "text_color": "#ffffff",
            "highlight_color": "#ffe04c",
            "outline_color": "#000000",
            "box_color": "#000000",
            "box_opacity": 0.60 if box else 0.0,
            "outline_width": 5,
            "shadow_depth": 2,
            "bold": True,
            "italic": False,
            "animation": "karaoke",
            "border_box": box,
            "blur_glow": 0,
        }
    if s == "karaoke":
        return {
            "text_color": "#ffffff",
            "highlight_color": "#ffe347",
            "outline_color": "#000000",
            "box_color": "#000000",
            "box_opacity": 0.40,
            "outline_width": 3,
            "shadow_depth": 0,
            "bold": True,
            "italic": False,
            "animation": "karaoke",
            "border_box": True,
            "blur_glow": 0,
        }
    if s == "softbox":
        return {
            "text_color": "#ffffff",
            "highlight_color": "#ffe04c",
            "outline_color": "#000000",
            "box_color": "#09090b",
            "box_opacity": 0.68,
            "outline_width": 1,
            "shadow_depth": 0,
            "bold": False,
            "italic": False,
            "animation": "fade",
            "border_box": True,
            "blur_glow": 0,
        }
    if s == "bounce":
        return {
            "text_color": "#facc15",
            "highlight_color": "#ffffff",
            "outline_color": "#000000",
            "box_color": "#000000",
            "box_opacity": 0.0,
            "outline_width": 5,
            "shadow_depth": 3,
            "bold": True,
            "italic": False,
            "animation": "bounce",
            "border_box": False,
            "blur_glow": 0,
        }
    if s == "neon":
        return {
            "text_color": "#e0f2fe",
            "highlight_color": "#38bdf8",
            "outline_color": "#0284c7",
            "box_color": "#000000",
            "box_opacity": 0.0,
            "outline_width": 3,
            "shadow_depth": 0,
            "bold": True,
            "italic": False,
            "animation": "fade",
            "border_box": False,
            "blur_glow": 3,
        }
    if s == "minimal":
        return {
            "text_color": "#f8fafc",
            "highlight_color": "#f8fafc",
            "outline_color": "#0f172a",
            "box_color": "#000000",
            "box_opacity": 0.0,
            "outline_width": 1,
            "shadow_depth": 1,
            "bold": False,
            "italic": False,
            "animation": "fade",
            "border_box": False,
            "blur_glow": 0,
        }
    if s == "news":
        return {
            "text_color": "#ffffff",
            "highlight_color": "#38bdf8",
            "outline_color": "#0f172a",
            "box_color": "#0f172a",
            "box_opacity": 0.88,
            "outline_width": 2,
            "shadow_depth": 0,
            "bold": True,
            "italic": False,
            "animation": "slide",
            "border_box": True,
            "blur_glow": 0,
        }
    # classic
    return {
        "text_color": "#ffffff",
        "highlight_color": "#ffffff",
        "outline_color": "#000000",
        "box_color": "#000000",
        "box_opacity": 0.67 if box else 0.0,
        "outline_width": 3,
        "shadow_depth": 1,
        "bold": False,
        "italic": False,
        "animation": "none",
        "border_box": box,
        "blur_glow": 0,
    }


def normalize_subtitle_config(
    raw: dict[str, Any] | None = None,
    *,
    style: str = "classic",
    font_name: str = "Kantumruy Pro",
    font_size: int = 24,
    margin_v: int = 36,
    position: str = "bottom",
    box: bool = False,
) -> dict[str, Any]:
    """Merge optional SubtitleConfig JSON with explicit defaults cleanly."""
    cfg = raw if isinstance(raw, dict) else {}
    resolved_style = str(cfg.get("style") or style or "classic").strip().lower()
    if resolved_style not in ASS_SUBTITLE_STYLES:
        resolved_style = "classic"

    resolved_box = bool(cfg["box"]) if "box" in cfg and cfg["box"] is not None else bool(box)
    preset = _style_preset_defaults(resolved_style, box=resolved_box)

    def _hex(key: str, default: str) -> str:
        val = str(cfg.get(key) or default).strip()
        return val if _HEX_RGB_RE.fullmatch(val) else default

    def _int(key: str, default: int, lo: int, hi: int) -> int:
        if key not in cfg or cfg[key] is None:
            return default
        try:
            return max(lo, min(hi, int(round(float(cfg[key])))))
        except (TypeError, ValueError):
            return default

    def _float(key: str, default: float, lo: float, hi: float) -> float:
        if key not in cfg or cfg[key] is None:
            return default
        try:
            return max(lo, min(hi, float(cfg[key])))
        except (TypeError, ValueError):
            return default

    resolved_font = str(cfg.get("font_name") or font_name or "Kantumruy Pro").strip()
    if not resolved_font:
        resolved_font = "Kantumruy Pro"

    resolved_pos = str(cfg.get("position") or position or "bottom").strip().lower()
    if resolved_pos not in {"bottom", "middle", "top", "custom"}:
        resolved_pos = "bottom"

    resolved_align = str(cfg.get("align") or "center").strip().lower()
    if resolved_align not in {"left", "center", "right"}:
        resolved_align = "center"

    resolved_anim = str(cfg.get("animation") or preset["animation"]).strip().lower()
    if resolved_anim not in ASS_ANIMATIONS:
        resolved_anim = preset["animation"]

    dual_order = str(cfg.get("dual_order") or "km_top").strip().lower()
    if dual_order not in {"km_top", "src_top"}:
        dual_order = "km_top"

    box_opacity = _float("box_opacity", float(preset["box_opacity"]), 0.0, 1.0)
    use_box = resolved_box or (box_opacity >= 0.04 and "box_opacity" in cfg) or bool(preset["border_box"])
    if "box_opacity" in cfg and box_opacity < 0.04:
        use_box = False

    return {
        "style": resolved_style,
        "font_name": resolved_font,
        "font_size": _int("font_size", int(font_size), 12, 64),
        "margin_v": _int("margin_v", int(margin_v), 4, 240),
        "position": resolved_pos,
        "align": resolved_align,
        "custom_x": _float("custom_x", 0.5, 0.05, 0.95),
        "custom_y": _float("custom_y", 0.86, 0.06, 0.96),
        "bold": bool(cfg["bold"]) if "bold" in cfg and cfg["bold"] is not None else bool(preset["bold"]),
        "italic": bool(cfg["italic"]) if "italic" in cfg and cfg["italic"] is not None else bool(preset["italic"]),
        "text_color": _hex("text_color", str(preset["text_color"])),
        "highlight_color": _hex("highlight_color", str(preset["highlight_color"])),
        "outline_color": _hex("outline_color", str(preset["outline_color"])),
        "outline_width": _int("outline_width", int(preset["outline_width"]), 0, 8),
        "shadow_depth": _int("shadow_depth", int(preset["shadow_depth"]), 0, 6),
        "box": use_box,
        "box_color": _hex("box_color", str(preset["box_color"])),
        "box_opacity": box_opacity if use_box else 0.0,
        "animation": resolved_anim,
        "max_chars_per_line": _int("max_chars_per_line", 0, 0, 80),
        "per_speaker_colors": bool(cfg.get("per_speaker_colors", False)),
        "dual_order": dual_order,
        "source_scale": _float("source_scale", 0.68, 0.45, 1.0),
        "chunk_words": _int("chunk_words", 0, 0, 8),
        "blur_glow": int(preset["blur_glow"]),
    }


def wrap_khmer_text(text: str, max_chars: int) -> str:
    """Wrap text cleanly into multiple lines without breaking Khmer coeng clusters."""
    cleaned = re.sub(r"\s+", " ", str(text or "")).strip()
    if max_chars <= 0 or len(cleaned) <= max_chars:
        return cleaned

    words = cleaned.split(" ")
    # Space-separated languages (or Khmer with spaces)
    if len(words) > 1 and max(len(w) for w in words) <= max_chars:
        lines: list[str] = []
        cur = ""
        for w in words:
            if not cur:
                cur = w
            elif len(cur) + 1 + len(w) <= max_chars:
                cur = f"{cur} {w}"
            else:
                lines.append(cur)
                cur = w
        if cur:
            lines.append(cur)
        return "\n".join(lines)

    # Space-free Khmer phrase: wrap on grapheme cluster boundaries cleanly
    clusters = _split_khmer_graphemes(cleaned)
    lines = []
    cur_line = ""
    for cl in clusters:
        if cur_line and len(cur_line) + len(cl) > max_chars:
            lines.append(cur_line.strip())
            cur_line = cl.lstrip()
        else:
            cur_line += cl
    if cur_line.strip():
        lines.append(cur_line.strip())
    return "\n".join(lines)


def _expand_viral_chunks(
    segments: list[dict[str, Any]], chunk_words: int
) -> list[dict[str, Any]]:
    """Split long cues into punchy 2-4 word/phrase short-form captions proportionally."""
    if chunk_words <= 0:
        return segments
    expanded: list[dict[str, Any]] = []
    for seg in segments:
        km = str(seg.get("km_text") or seg.get("text") or "").strip()
        src = str(seg.get("source_text") or "").strip()
        start = max(0.0, float(seg.get("start", 0.0)))
        end = max(start + 0.1, float(seg.get("end", start + 0.1)))
        if not km:
            expanded.append(seg)
            continue

        raw_tokens = km.split(" ")
        if len(raw_tokens) > 1:
            groups = [
                " ".join(raw_tokens[i : i + chunk_words])
                for i in range(0, len(raw_tokens), chunk_words)
            ]
        elif contains_khmer(km):
            clusters = _split_khmer_graphemes(km)
            step = max(4, chunk_words * 4)
            groups = [
                "".join(clusters[i : i + step])
                for i in range(0, len(clusters), step)
            ]
        else:
            groups = [km]

        if len(groups) <= 1:
            expanded.append(seg)
            continue

        dur = end - start
        weights = [max(1, len(g)) for g in groups]
        total_w = sum(weights)
        cursor = start
        for idx, (grp, w) in enumerate(zip(groups, weights)):
            nxt = end if idx == len(groups) - 1 else round(cursor + dur * (w / total_w), 3)
            nxt = max(cursor + 0.08, min(end, nxt))
            item = dict(seg)
            item["start"] = round(cursor, 3)
            item["end"] = round(nxt, 3)
            item["km_text"] = grp
            item["source_text"] = src if idx == 0 else ""
            expanded.append(item)
            cursor = nxt
    return expanded


def format_ass_timestamp(seconds: float) -> str:
    """Format seconds as ASS ('H:MM:SS.cc' centiseconds)."""
    total_cs = max(0, int(round(float(seconds) * 100)))
    hours, rem = divmod(total_cs, 360_000)
    minutes, rem = divmod(rem, 6_000)
    secs, cs = divmod(rem, 100)
    return f"{hours}:{minutes:02d}:{secs:02d}.{cs:02d}"


def _escape_ass_text(text: str) -> str:
    return (
        str(text or "")
        .replace("\\", r"\\")
        .replace("{", r"\{")
        .replace("}", r"\}")
        .replace("\r\n", r"\N")
        .replace("\n", r"\N")
    )


def _split_khmer_graphemes(token: str) -> list[str]:
    """Split a Khmer/Unicode token into base+combining clusters without breaking coengs."""
    clusters: list[str] = []
    i = 0
    n = len(token)
    while i < n:
        start = i
        i += 1
        while i < n:
            ch = token[i]
            cp = ord(ch)
            # Khmer coeng (\u17D2) attaches the following subscript consonant to the cluster.
            if cp == 0x17D2 and i + 1 < n:
                i += 2
                continue
            # Khmer dependent vowels / diacritics (\u17B4-\u17D3, \u17DD) stay attached.
            if (0x17B4 <= cp <= 0x17D3) or cp == 0x17DD or ch == "\u200b":
                i += 1
                continue
            break
        clusters.append(token[start:i])
    return clusters


def _split_karaoke_chunks(text: str) -> list[str]:
    """Split a subtitle line into highlightable word/phrase chunks for ASS \\kf karaoke."""
    cleaned = re.sub(r"\s+", " ", str(text or "")).strip()
    if not cleaned:
        return []
    raw_words = cleaned.split(" ")
    chunks: list[str] = []
    for idx, word in enumerate(raw_words):
        suffix = " " if idx < len(raw_words) - 1 else ""
        if contains_khmer(word) and len(word) > 10:
            # Break long space-free Khmer phrases into ~4-cluster visual chunks.
            clusters = _split_khmer_graphemes(word)
            step = 4
            for pos in range(0, len(clusters), step):
                part = "".join(clusters[pos : pos + step])
                if pos + step >= len(clusters):
                    part += suffix
                chunks.append(part)
        else:
            chunks.append(word + suffix)
    return [c for c in chunks if c]


def _format_karaoke_line(text: str, duration_sec: float) -> str:
    """Wrap line chunks in proportional ASS {\\kf<cs>} highlight tags."""
    chunks = _split_karaoke_chunks(text)
    if not chunks:
        return ""
    total_cs = max(10, int(round(max(0.1, duration_sec) * 100)))
    weights = [max(1, len(c.strip()) or 1) for c in chunks]
    total_weight = sum(weights)
    out_parts: list[str] = []
    used_cs = 0
    for idx, (chunk, weight) in enumerate(zip(chunks, weights)):
        if idx == len(chunks) - 1:
            cs = max(5, total_cs - used_cs)
        else:
            cs = max(5, int(round(total_cs * (weight / total_weight))))
            used_cs += cs
        out_parts.append(f"{{\\kf{cs}}}{_escape_ass_text(chunk)}")
    return "".join(out_parts)


def build_ass_subtitle_text(
    segments: list[dict[str, Any]],
    *,
    style: str = "capcut",
    dual: bool = False,
    font_name: str = "Kantumruy Pro",
    font_size: int = 24,
    margin_v: int = 36,
    position: str = "bottom",
    box: bool = False,
    play_res_x: int = 1920,
    play_res_y: int = 1080,
    subtitle_config: dict[str, Any] | None = None,
) -> str:
    """Render segments into a fully styled & animated ASS subtitle script."""
    if subtitle_config is None:
        normalized_style = (style or "capcut").strip().lower()
        if normalized_style not in ASS_SUBTITLE_STYLES:
            raise ValueError(
                f"Unsupported ASS subtitle style '{style}'. Use one of: {', '.join(ASS_SUBTITLE_STYLES)}."
            )
    cfg = normalize_subtitle_config(
        subtitle_config,
        style=style,
        font_name=font_name,
        font_size=font_size,
        margin_v=margin_v,
        position=position,
        box=box,
    )

    align_col = {"left": 0, "center": 1, "right": 2}[cfg["align"]]
    align_row = {"bottom": 1, "middle": 4, "custom": 4, "top": 7}[cfg["position"]]
    alignment = align_row + align_col

    # libass scales ASS Fontsize against OS/2 WinAscent+WinDescent (~1.488× em for Kantumruy Pro),
    # whereas GPUI/CSS sizes text by 1 em. Compensate by 1.488 so burned captions match Monitor 1:1.
    libass_em_scale = 1.488
    scaled_font = max(12, int(round(cfg["font_size"] * (play_res_y / 420.0) * libass_em_scale)))
    scaled_margin_v = max(8, int(round(cfg["margin_v"] * (play_res_y / 720.0))))
    source_font = max(10, int(round(scaled_font * cfg["source_scale"])))

    is_karaoke_anim = cfg["animation"] == "karaoke"
    if is_karaoke_anim:
        # In ASS \kf karaoke, PrimaryColour is the swept highlight and SecondaryColour is base text.
        primary_col = hex_to_ass_color(cfg["highlight_color"], 1.0)
        secondary_col = hex_to_ass_color(cfg["text_color"], 1.0)
    else:
        primary_col = hex_to_ass_color(cfg["text_color"], 1.0)
        secondary_col = hex_to_ass_color(cfg["highlight_color"], 1.0)

    outline_col = hex_to_ass_color(cfg["outline_color"], 1.0)
    if cfg["box"] and cfg["box_opacity"] > 0.02:
        border_style = 3
        back_col = hex_to_ass_color(cfg["box_color"], cfg["box_opacity"])
        # In libass BorderStyle=3, OutlineColour controls the opaque box fill color & alpha!
        box_outline_col = back_col
    else:
        border_style = 1
        back_col = hex_to_ass_color(cfg["box_color"], 0.40)
        box_outline_col = outline_col

    # Preserve exact karaoke/capcut style defaults when no custom outline override was passed
    outline_w = cfg["outline_width"]
    if (
        subtitle_config is None
        and cfg["style"] == "capcut"
        and play_res_y < 1000
    ):
        outline_w = 3
    shadow_w = cfg["shadow_depth"]
    bold_flag = -1 if cfg["bold"] else 0
    italic_flag = -1 if cfg["italic"] else 0

    header = (
        "[Script Info]\n"
        "ScriptType: v4.00+\n"
        f"PlayResX: {int(play_res_x)}\n"
        f"PlayResY: {int(play_res_y)}\n"
        "WrapStyle: 1\n"
        "ScaledBorderAndShadow: yes\n\n"
        "[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
        "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
        "Alignment, MarginL, MarginR, MarginV, Encoding\n"
        f"Style: Default,{cfg['font_name']},{scaled_font},{primary_col},{secondary_col},{box_outline_col},{back_col},"
        f"{bold_flag},{italic_flag},0,0,100,100,0,0,{border_style},{outline_w},{shadow_w},{alignment},48,48,{scaled_margin_v},1\n"
        f"Style: SubSource,{cfg['font_name']},{source_font},&H00E4E4E7,&H00E4E4E7,{box_outline_col},{back_col},"
        f"0,0,0,0,100,100,0,0,{border_style},{max(1, outline_w - 1)},{min(1, shadow_w)},{alignment},48,48,{scaled_margin_v},1\n\n"
        "[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    )

    working_segments = _expand_viral_chunks(segments, cfg["chunk_words"])

    # Assign stable per-speaker colors in order of appearance
    speaker_color_map: dict[str, str] = {}
    if cfg["per_speaker_colors"]:
        for seg in working_segments:
            spk = str(seg.get("speaker") or "SPEAKER_00")
            if spk not in speaker_color_map:
                speaker_color_map[spk] = SPEAKER_SUBTITLE_PALETTE[
                    len(speaker_color_map) % len(SPEAKER_SUBTITLE_PALETTE)
                ]

    px_x = int(round(cfg["custom_x"] * play_res_x))
    px_y = int(round(cfg["custom_y"] * play_res_y))

    events: list[str] = []
    for seg in working_segments:
        km_raw = str(seg.get("km_text") or seg.get("text") or "").strip()
        src_raw = str(seg.get("source_text") or "").strip()
        if not km_raw and not (dual and src_raw):
            continue

        if cfg["max_chars_per_line"] > 0 and km_raw:
            km_text = wrap_khmer_text(km_raw, cfg["max_chars_per_line"])
        else:
            km_text = km_raw
        source_text = src_raw

        start_sec = max(0.0, float(seg.get("start", 0.0)))
        end_sec = max(start_sec + 0.1, float(seg.get("end", start_sec + 0.1)))
        dur_sec = end_sec - start_sec
        raw_speaker = str(seg.get("speaker") or "SPEAKER_00")
        speaker = _escape_ass_text(raw_speaker)

        tags: list[str] = []
        # Position tag for dragged custom placement or slide animation
        if cfg["position"] == "custom":
            if cfg["animation"] == "slide":
                tags.append(f"\\an{alignment}\\move({px_x},{px_y + 28},{px_x},{px_y},0,180)\\fad(120,80)")
            else:
                tags.append(f"\\an{alignment}\\pos({px_x},{px_y})")
        elif cfg["animation"] == "slide":
            # Compute target position matching alignment + margin_v for smooth upward slide
            tx = int(play_res_x * (0.08 if cfg["align"] == "left" else (0.92 if cfg["align"] == "right" else 0.5)))
            if cfg["position"] == "top":
                ty = scaled_margin_v + scaled_font // 2
            elif cfg["position"] == "middle":
                ty = play_res_y // 2
            else:
                ty = max(scaled_font, play_res_y - scaled_margin_v)
            tags.append(f"\\an{alignment}\\move({tx},{ty + 28},{tx},{ty},0,180)\\fad(120,80)")

        if cfg["animation"] in {"pop", "karaoke"}:
            tags.append(r"\fscx88\fscy88\t(0,110,\fscx106\fscy106)\t(110,190,\fscx100\fscy100)")
        elif cfg["animation"] == "bounce":
            tags.append(
                r"\fscx72\fscy72\t(0,95,\fscx112\fscy112)\t(95,165,\fscx97\fscy97)\t(165,220,\fscx100\fscy100)"
            )
        elif cfg["animation"] == "fade":
            tags.append(r"\fad(140,120)")

        if cfg["blur_glow"] > 0:
            tags.append(f"\\blur{cfg['blur_glow']}")

        if cfg["per_speaker_colors"] and raw_speaker in speaker_color_map:
            spk_ass = hex_to_ass_color(speaker_color_map[raw_speaker], 1.0)
            # Inline \1c&HBBGGRR& (strip alpha byte for override tag)
            tags.append(f"\\1c&H{spk_ass[4:]}&")

        prefix_tag = "{" + "".join(tags) + "}" if tags else ""

        if km_text:
            if is_karaoke_anim:
                km_body = f"{prefix_tag}{_format_karaoke_line(km_text, dur_sec)}"
            else:
                km_body = f"{prefix_tag}{_escape_ass_text(km_text)}"
        else:
            km_body = ""

        if dual and source_text and source_text != km_raw:
            src_escaped = _escape_ass_text(source_text)
            if not km_body:
                body = f"{prefix_tag}{{\\rSubSource}}{src_escaped}"
            elif cfg["dual_order"] == "src_top":
                body = f"{prefix_tag}{{\\rSubSource}}{src_escaped}\\N{{\\rDefault}}{km_body}"
            else:
                body = f"{km_body}\\N{{\\rSubSource}}{src_escaped}"
        else:
            body = km_body

        events.append(
            f"Dialogue: 0,{format_ass_timestamp(start_sec)},{format_ass_timestamp(end_sec)},"
            f"Default,{speaker},0,0,0,,{body}"
        )

    return header + ("\n".join(events) + "\n" if events else "")


def export_subtitles(
    translated_json_path: Path,
    output_path: Path | None = None,
    fmt: str = "srt",
    dual: bool = False,
    style: str = "classic",
    font_size: int = 24,
    margin_v: int = 36,
    position: str = "bottom",
    box: bool = False,
    play_res_x: int = 1920,
    play_res_y: int = 1080,
    subtitle_config: dict[str, Any] | None = None,
) -> Path:
    """Export segments from translated_km.json (or transcript.json) to .srt/.vtt/.ass."""
    resolved_input = translated_json_path.resolve()
    if not resolved_input.is_file():
        raise FileNotFoundError(f"JSON file not found: {resolved_input}")

    normalized_fmt = fmt.lower().strip()
    if normalized_fmt not in {"srt", "vtt", "ass"}:
        raise ValueError(f"Unsupported subtitle format '{fmt}'. Use 'srt', 'vtt', or 'ass'.")

    payload = json.loads(resolved_input.read_text(encoding="utf-8"))
    segments = payload.get("segments")
    if not isinstance(segments, list):
        raise ValueError("Input JSON must contain a 'segments' list.")

    resolved_output = (
        output_path.resolve()
        if output_path is not None
        else resolved_input.with_suffix(f".{normalized_fmt}")
    )
    if normalized_fmt == "ass":
        content = build_ass_subtitle_text(
            segments,
            style=style,
            dual=dual,
            font_size=font_size,
            margin_v=margin_v,
            position=position,
            box=box,
            play_res_x=play_res_x,
            play_res_y=play_res_y,
            subtitle_config=subtitle_config,
        )
    else:
        cfg = normalize_subtitle_config(subtitle_config)
        working = _expand_viral_chunks(segments, cfg["chunk_words"])
        if cfg["max_chars_per_line"] > 0:
            wrapped = []
            for seg in working:
                item = dict(seg)
                if item.get("km_text"):
                    item["km_text"] = wrap_khmer_text(str(item["km_text"]), cfg["max_chars_per_line"])
                wrapped.append(item)
            working = wrapped
        content = build_subtitle_text(working, fmt=normalized_fmt, dual=dual)
    resolved_output.parent.mkdir(parents=True, exist_ok=True)
    resolved_output.write_text(content, encoding="utf-8")
    return resolved_output


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser for subtitle export & fast burn-only CLI."""
    parser = argparse.ArgumentParser(
        prog="python -m pipeline.subtitles",
        description="Export .srt / .vtt / .ass subtitles or quick-burn subtitles onto a video.",
    )
    parser.add_argument("input_json", type=Path, help="Path to translated_km.json.")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Output subtitle path (or output MP4 path when --burn-video is given).",
    )
    parser.add_argument(
        "--format",
        default="srt",
        choices=["srt", "vtt", "ass"],
        help="Subtitle format. Default: srt.",
    )
    parser.add_argument(
        "--style",
        default="classic",
        choices=list(ASS_SUBTITLE_STYLES),
        help="ASS style preset when --format ass or --burn-video is used.",
    )
    parser.add_argument(
        "--dual",
        action="store_true",
        help="Include both Khmer and original source text on each subtitle cue.",
    )
    parser.add_argument(
        "--subtitle-config",
        default=None,
        help="Optional JSON SubtitleConfig for full colors/fonts/position/animations.",
    )
    parser.add_argument(
        "--burn-video",
        type=Path,
        default=None,
        help="Fast burn-only mode: burn subtitles (+ optional --blur-region) directly onto this video without re-running TTS.",
    )
    parser.add_argument(
        "--blur-region",
        default=None,
        help="Optional JSON blur/cover region(s) when using --burn-video.",
    )
    parser.add_argument(
        "--soft-subtitles",
        action="store_true",
        help="Also embed a toggleable soft-subtitle CC track (mov_text) in --burn-video output.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for subtitle export and quick burn-only."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        sub_cfg = json.loads(args.subtitle_config) if args.subtitle_config else None
        if args.burn_video is not None:
            import tempfile
            from pipeline.merge import burn_subtitles_only

            blur_region = json.loads(args.blur_region) if args.blur_region else None
            out_video = (
                args.output.resolve()
                if args.output is not None
                else args.burn_video.resolve().with_name(f"{args.burn_video.stem}_subbed.mp4")
            )
            vid_w, vid_h = probe_video_dimensions(args.burn_video)
            with tempfile.TemporaryDirectory(prefix="khmer_quick_burn_") as tmp:
                ass_path = export_subtitles(
                    translated_json_path=args.input_json,
                    output_path=Path(tmp) / "styled.ass",
                    fmt="ass",
                    dual=args.dual,
                    style=args.style,
                    play_res_x=vid_w,
                    play_res_y=vid_h,
                    subtitle_config=sub_cfg,
                )
                srt_path = (
                    export_subtitles(
                        translated_json_path=args.input_json,
                        output_path=Path(tmp) / "soft.srt",
                        fmt="srt",
                        dual=args.dual,
                        subtitle_config=sub_cfg,
                    )
                    if args.soft_subtitles
                    else None
                )
                final_out = burn_subtitles_only(
                    video_path=args.burn_video,
                    output_video_path=out_video,
                    subtitle_path=ass_path,
                    blur_region=blur_region,
                    soft_subtitle_path=srt_path,
                )
            print(f"Burned subtitles to {final_out}")
            return 0

        out_path = export_subtitles(
            translated_json_path=args.input_json,
            output_path=args.output,
            fmt=args.format,
            dual=args.dual,
            style=args.style,
            subtitle_config=sub_cfg,
        )
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(f"Wrote {args.format.upper()} subtitles to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
