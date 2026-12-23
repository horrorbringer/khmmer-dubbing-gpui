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


ASS_SUBTITLE_STYLES: tuple[str, ...] = ("classic", "capcut", "karaoke")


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
        .replace("\r\n", " ")
        .replace("\n", " ")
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
) -> str:
    """Render segments into an animated CapCut / Karaoke / Classic ASS subtitle script."""
    normalized_style = (style or "capcut").strip().lower()
    if normalized_style not in ASS_SUBTITLE_STYLES:
        raise ValueError(
            f"Unsupported ASS subtitle style '{style}'. Use one of: {', '.join(ASS_SUBTITLE_STYLES)}."
        )

    pos = (position or "bottom").strip().lower()
    alignment = 8 if pos == "top" else 2
    # Scale logical UI font size (12..36) cleanly to PlayResY canvas.
    scaled_font = max(24, int(round(max(12, int(font_size)) * (play_res_y / 420.0))))
    scaled_margin_v = max(20, int(round(max(8, int(margin_v)) * (play_res_y / 720.0))))
    source_font = max(18, int(round(scaled_font * 0.68)))

    if normalized_style == "capcut":
        # Bold gold/peach highlight (&H004CE0FF) sweeping over crisp white (&H00FFFFFF), thick outline + shadow.
        primary_col = "&H004CE0FF"
        secondary_col = "&H00FFFFFF"
        outline_col = "&H00000000"
        back_col = "&H66000000"
        border_style = 3 if box else 1
        outline_w = 5 if play_res_y >= 1000 else 3
        shadow_w = 2
        bold = -1
    elif normalized_style == "karaoke":
        # High-contrast neon yellow (&H0047E3FF) over white inside a dark pill box.
        primary_col = "&H0047E3FF"
        secondary_col = "&H00FFFFFF"
        outline_col = "&H00000000"
        back_col = "&H99000000"
        border_style = 3
        outline_w = 3
        shadow_w = 0
        bold = -1
    else:
        primary_col = "&H00FFFFFF"
        secondary_col = "&H00FFFFFF"
        outline_col = "&H00000000"
        back_col = "&H55000000"
        border_style = 3 if box else 1
        outline_w = 3
        shadow_w = 1
        bold = 0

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
        f"Style: Default,{font_name},{scaled_font},{primary_col},{secondary_col},{outline_col},{back_col},"
        f"{bold},0,0,0,100,100,0,0,{border_style},{outline_w},{shadow_w},{alignment},48,48,{scaled_margin_v},1\n"
        f"Style: SubSource,{font_name},{source_font},&H00E4E4E7,&H00E4E4E7,&H00000000,&H66000000,"
        f"0,0,0,0,100,100,0,0,{border_style},{max(2, outline_w - 1)},1,{alignment},48,48,{scaled_margin_v},1\n\n"
        "[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    )

    events: list[str] = []
    pop_in_tag = r"{\fscx88\fscy88\t(0,110,\fscx106\fscy106)\t(110,190,\fscx100\fscy100)}"

    for seg in segments:
        km_text = str(seg.get("km_text") or seg.get("text") or "").strip()
        source_text = str(seg.get("source_text") or "").strip()
        if not km_text and not (dual and source_text):
            continue

        start_sec = max(0.0, float(seg.get("start", 0.0)))
        end_sec = max(start_sec + 0.1, float(seg.get("end", start_sec + 0.1)))
        dur_sec = end_sec - start_sec
        speaker = _escape_ass_text(str(seg.get("speaker") or "SPEAKER_00"))

        if normalized_style in {"capcut", "karaoke"} and km_text:
            body = f"{pop_in_tag}{_format_karaoke_line(km_text, dur_sec)}"
        else:
            body = _escape_ass_text(km_text)

        if dual and source_text and source_text != km_text:
            body = f"{body}\\N{{\\rSubSource}}{_escape_ass_text(source_text)}"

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
        )
    else:
        content = build_subtitle_text(segments, fmt=normalized_fmt, dual=dual)
    resolved_output.parent.mkdir(parents=True, exist_ok=True)
    resolved_output.write_text(content, encoding="utf-8")
    return resolved_output


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser for subtitle export CLI."""
    parser = argparse.ArgumentParser(
        prog="python -m pipeline.subtitles",
        description="Export Khmer (or dual-language) .srt / .vtt / .ass subtitles from translated_km.json.",
    )
    parser.add_argument("input_json", type=Path, help="Path to translated_km.json.")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Output subtitle path (default: <input>.srt, <input>.vtt, or <input>.ass).",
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
        help="ASS animation style when --format ass is used (classic, capcut, karaoke).",
    )
    parser.add_argument(
        "--dual",
        action="store_true",
        help="Include both Khmer and original source text on each subtitle cue.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for subtitle export."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        out_path = export_subtitles(
            translated_json_path=args.input_json,
            output_path=args.output,
            fmt=args.format,
            dual=args.dual,
            style=args.style,
        )
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(f"Wrote {args.format.upper()} subtitles to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
