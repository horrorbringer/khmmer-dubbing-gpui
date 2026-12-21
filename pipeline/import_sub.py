"""Import external or embedded subtitles (.srt/.vtt/.ass) into translated_km.json."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

from pipeline.subtitles import (
    contains_khmer,
    extract_subtitle_stream,
    parse_subtitle_file,
    probe_subtitle_streams,
)
from pipeline.translate import BACKENDS, default_llm_cache_dir, translate_transcript_data


def detect_subtitle_mode(segments: list[dict[str, Any]]) -> str:
    """Return 'khmer' if at least 40% of subtitle cues contain Khmer script."""
    non_empty = [str(s.get("text") or "").strip() for s in segments if str(s.get("text") or "").strip()]
    if not non_empty:
        return "source"
    khmer_hits = sum(1 for txt in non_empty if contains_khmer(txt))
    return "khmer" if (khmer_hits / len(non_empty)) >= 0.4 else "source"


def import_subtitle_to_json(
    subtitle_path: Path,
    output_json: Path,
    source_video: Path | None = None,
    sub_mode: str = "auto",
    translate_backend: str = "nllb",
    source_lang: str | None = None,
    glossary: dict[str, str] | None = None,
    llm_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Import .srt/.vtt/.ass cues directly as Khmer or translate source cues (skipping M1)."""
    parsed_cues = parse_subtitle_file(subtitle_path)
    normalized_mode = sub_mode.strip().lower()
    if normalized_mode == "auto":
        normalized_mode = detect_subtitle_mode(parsed_cues)
    if normalized_mode not in {"source", "khmer"}:
        raise ValueError(f"Unsupported sub_mode '{sub_mode}'. Use 'auto', 'source', or 'khmer'.")

    if normalized_mode == "khmer":
        segments = [
            {
                "start": float(seg["start"]),
                "end": float(seg["end"]),
                "speaker": str(seg.get("speaker") or "SPEAKER_00"),
                "source_text": "",
                "km_text": str(seg["text"]),
            }
            for seg in parsed_cues
        ]
        payload: dict[str, Any] = {
            "source_video": str(source_video.resolve()) if source_video else None,
            "source_subtitle": str(subtitle_path.resolve()),
            "source_language": "km",
            "target_language": "km",
            "translation_backend": "imported_khmer_subtitle",
            "segments": segments,
        }
    else:
        transcript_payload = {
            "source_video": str(source_video.resolve()) if source_video else None,
            "source_subtitle": str(subtitle_path.resolve()),
            "language": source_lang if source_lang and source_lang != "auto" else "en",
            "segments": parsed_cues,
        }
        payload = translate_transcript_data(
            transcript_payload,
            source_lang=transcript_payload["language"],
            target_lang="km",
            backend=translate_backend,
            glossary=glossary,
            llm_config=llm_config,
            cache_dir=default_llm_cache_dir() if translate_backend == "llm" else None,
        )
        if source_video:
            payload["source_video"] = str(source_video.resolve())
        payload["source_subtitle"] = str(subtitle_path.resolve())

    resolved_out = output_json.resolve()
    resolved_out.parent.mkdir(parents=True, exist_ok=True)
    resolved_out.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    return {
        "translated_json": str(resolved_out),
        "mode": normalized_mode,
        "backend": str(payload.get("translation_backend") or translate_backend),
        "source_language": str(payload.get("source_language") or "en"),
        "target_language": str(payload.get("target_language") or "km"),
        "segments": payload["segments"],
    }


def _load_optional_json(raw: str | None) -> dict[str, Any] | None:
    if not raw:
        return None
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError("Expected JSON object.")
    return data


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m pipeline.import_sub",
        description="Probe/extract embedded subtitle tracks or import .srt/.vtt/.ass into translated_km.json.",
    )
    parser.add_argument("--probe-video", type=Path, default=None, help="Probe embedded subtitle tracks.")
    parser.add_argument("--subtitle", type=Path, default=None, help="External .srt/.vtt/.ass subtitle file.")
    parser.add_argument("--video", type=Path, default=None, help="Associated video file.")
    parser.add_argument("--stream-index", type=int, default=None, help="Extract embedded subtitle stream # from --video.")
    parser.add_argument("-o", "--output", type=Path, default=None, help="Output translated_km.json path.")
    parser.add_argument("--sub-mode", default="auto", choices=["auto", "source", "khmer"])
    parser.add_argument("--translate-backend", default="nllb", choices=sorted(BACKENDS))
    parser.add_argument("--source-lang", default=None)
    parser.add_argument("--glossary-json", default=None)
    parser.add_argument("--llm-config-json", default=None)
    parser.add_argument("--json", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.probe_video is not None:
            streams = probe_subtitle_streams(args.probe_video)
            result: dict[str, Any] = {"video": str(args.probe_video.resolve()), "streams": streams}
            print(json.dumps(result, ensure_ascii=False))
            return 0

        glossary = _load_optional_json(args.glossary_json)
        llm_config = _load_optional_json(args.llm_config_json)

        if args.stream_index is not None:
            if args.video is None:
                raise ValueError("--video is required when using --stream-index.")
            out_json = args.output or args.video.with_name(f"{args.video.stem}_translated_km.json")
            with tempfile.TemporaryDirectory(prefix="khmer_sub_extract_") as tmp_dir:
                extracted_srt = Path(tmp_dir) / f"{args.video.stem}_track_{args.stream_index}.srt"
                extract_subtitle_stream(args.video, args.stream_index, extracted_srt)
                res = import_subtitle_to_json(
                    subtitle_path=extracted_srt,
                    output_json=out_json,
                    source_video=args.video,
                    sub_mode=args.sub_mode,
                    translate_backend=args.translate_backend,
                    source_lang=args.source_lang,
                    glossary={str(k): str(v) for k, v in glossary.items()} if glossary else None,
                    llm_config=llm_config,
                )
        elif args.subtitle is not None:
            base = args.video if args.video is not None else args.subtitle
            out_json = args.output or base.with_name(f"{base.stem}_translated_km.json")
            res = import_subtitle_to_json(
                subtitle_path=args.subtitle,
                output_json=out_json,
                source_video=args.video,
                sub_mode=args.sub_mode,
                translate_backend=args.translate_backend,
                source_lang=args.source_lang,
                glossary={str(k): str(v) for k, v in glossary.items()} if glossary else None,
                llm_config=llm_config,
            )
        else:
            raise ValueError("Provide --probe-video, --subtitle, or --video + --stream-index.")
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(res, ensure_ascii=False))
    else:
        print(f"Imported {len(res['segments'])} cues ({res['mode']}) -> {res['translated_json']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
