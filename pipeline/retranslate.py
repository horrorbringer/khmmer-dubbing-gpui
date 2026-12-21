"""Single-action CLI to re-translate lines in an existing translated JSON file."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from pipeline.translate import default_llm_cache_dir, retranslate_segments


def parse_indices(raw: str | None) -> list[int] | None:
    """Parse a comma-separated list of 0-based segment indices."""
    if not raw or not raw.strip():
        return None
    indices: list[int] = []
    for part in raw.split(","):
        cleaned = part.strip()
        if not cleaned:
            continue
        idx = int(cleaned)
        if idx < 0:
            raise ValueError(f"Segment index must be non-negative, got {idx}")
        indices.append(idx)
    return indices or None


def retranslate_file(
    translated_json: Path,
    backend: str = "nllb",
    source_lang: str | None = None,
    target_lang: str = "km",
    glossary: dict[str, str] | None = None,
    indices: list[int] | None = None,
    write: bool = True,
    llm_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Re-translate all or selected segments in a translated JSON file."""
    payload = json.loads(translated_json.read_text(encoding="utf-8"))
    segments = payload.get("segments", [])

    resolved_source_lang = str(source_lang or "").strip()
    if not resolved_source_lang or resolved_source_lang == "auto":
        payload_lang = str(payload.get("source_language") or "").strip()
        resolved_source_lang = (
            payload_lang if payload_lang and payload_lang != "auto" else "en"
        )

    updated_segments = retranslate_segments(
        segments=segments,
        source_lang=resolved_source_lang,
        target_lang=target_lang,
        backend=backend,
        glossary=glossary,
        indices=indices,
        llm_config=llm_config,
        cache_dir=(
            default_llm_cache_dir()
            if backend == "llm" and indices is None
            else None
        ),
    )

    payload["segments"] = updated_segments
    payload["translation_backend"] = backend
    payload["source_language"] = resolved_source_lang
    payload["target_language"] = target_lang

    if write:
        translated_json.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    return {
        "translated_json": str(translated_json),
        "backend": backend,
        "source_language": resolved_source_lang,
        "target_language": target_lang,
        "retranslated_indices": indices,
        "segments": updated_segments,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Re-translate existing script segments without re-running Whisper ASR."
    )
    parser.add_argument(
        "--translated-json",
        required=True,
        help="Path to translated_km.json.",
    )
    parser.add_argument(
        "--backend",
        default="nllb",
        choices=["mymemory", "google", "nllb", "llm"],
        help="Translation backend (default: nllb).",
    )
    parser.add_argument(
        "--llm-config",
        default=None,
        help="Optional JSON config for the 'llm' backend.",
    )
    parser.add_argument(
        "--source-lang",
        default=None,
        help="Override source language (defaults to JSON source_language or 'en').",
    )
    parser.add_argument(
        "--target-lang",
        default="km",
        help="Target language (default: km).",
    )
    parser.add_argument(
        "--glossary",
        default=None,
        help="Optional JSON object string mapping source terms to Khmer terms.",
    )
    parser.add_argument(
        "--indices",
        default=None,
        help="Optional comma-separated 0-based segment indices to re-translate.",
    )
    parser.add_argument(
        "--no-write",
        action="store_true",
        help="Do not overwrite translated JSON on disk.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print result JSON to stdout.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    glossary: dict[str, str] | None = None
    if args.glossary:
        parsed_glossary = json.loads(args.glossary)
        if not isinstance(parsed_glossary, dict):
            raise ValueError("--glossary must be a JSON object")
        glossary = {str(k): str(v) for k, v in parsed_glossary.items()}

    llm_config: dict[str, Any] | None = None
    if args.llm_config:
        parsed_llm = json.loads(args.llm_config)
        if not isinstance(parsed_llm, dict):
            raise ValueError("--llm-config must be a JSON object")
        llm_config = parsed_llm

    indices = parse_indices(args.indices)
    result = retranslate_file(
        translated_json=Path(args.translated_json),
        backend=args.backend,
        source_lang=args.source_lang,
        target_lang=args.target_lang,
        glossary=glossary,
        indices=indices,
        write=not args.no_write,
        llm_config=llm_config,
    )

    if args.json:
        print(json.dumps(result, ensure_ascii=False))
    else:
        scope = (
            f"{len(indices)} segment(s)"
            if indices is not None
            else f"all {len(result['segments'])} segment(s)"
        )
        print(f"Re-translated {scope} via {args.backend} -> {args.translated_json}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:  # pragma: no cover
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1)
