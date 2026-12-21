"""Milestone 2 CLI: transcript.json -> translated_km.json."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from pipeline.translate import BACKENDS, default_llm_cache_dir, translate_transcript_data


def run_m2(
    transcript_path: Path,
    output_path: Path | None = None,
    source_lang: str | None = None,
    target_lang: str = "km",
    backend: str = "nllb",
    glossary: dict[str, str] | None = None,
    llm_config: dict[str, object] | None = None,
    cache_dir: Path | None = None,
) -> Path:
    """Read an M1 transcript JSON file and write translated Khmer segments."""
    resolved_input = transcript_path.resolve()
    if not resolved_input.is_file():
        raise FileNotFoundError(f"Transcript file not found: {resolved_input}")

    resolved_output = (
        output_path.resolve()
        if output_path is not None
        else resolved_input.with_name("translated_km.json")
    )

    resolved_cache_dir = (
        cache_dir
        if cache_dir is not None
        else (default_llm_cache_dir() if backend == "llm" else None)
    )
    transcript_data = json.loads(resolved_input.read_text(encoding="utf-8"))
    translated_payload = translate_transcript_data(
        transcript_data,
        source_lang=source_lang,
        target_lang=target_lang,
        backend=backend,
        glossary=glossary,
        llm_config=llm_config,
        cache_dir=resolved_cache_dir,
    )

    resolved_output.parent.mkdir(parents=True, exist_ok=True)
    resolved_output.write_text(
        json.dumps(translated_payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return resolved_output


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser for the Milestone 2 CLI."""
    parser = argparse.ArgumentParser(
        prog="python -m pipeline.m2_translate",
        description="Translate transcript.json segments into Khmer (translated_km.json).",
    )
    parser.add_argument(
        "transcript",
        type=Path,
        help="Path to the M1 transcript.json file.",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Path for output JSON (default: translated_km.json next to input).",
    )
    parser.add_argument(
        "--source-lang",
        default=None,
        help="Source language code (defaults to transcript 'language' or 'auto').",
    )
    parser.add_argument(
        "--target-lang",
        default="km",
        help="Target language code. Default: km.",
    )
    parser.add_argument(
        "--backend",
        default="nllb",
        choices=sorted(BACKENDS),
        help="Translation backend (mymemory, nllb, google, llm). Default: nllb.",
    )
    parser.add_argument(
        "--glossary",
        default=None,
        help='Optional JSON object mapping source terms to fixed Khmer terms (e.g. \'{"Xiao Ming":"សៀវមីង"}\').',
    )
    parser.add_argument(
        "--llm-config",
        default=None,
        help="Optional JSON config for the 'llm' backend (provider, base_url, model, api_key, tone).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for Milestone 2."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        glossary = json.loads(args.glossary) if args.glossary else None
        if glossary is not None and not isinstance(glossary, dict):
            raise ValueError("--glossary must be a JSON object.")
        llm_config = json.loads(args.llm_config) if args.llm_config else None
        if llm_config is not None and not isinstance(llm_config, dict):
            raise ValueError("--llm-config must be a JSON object.")
        out_path = run_m2(
            transcript_path=args.transcript,
            output_path=args.output,
            source_lang=args.source_lang,
            target_lang=args.target_lang,
            backend=args.backend,
            glossary=glossary,
            llm_config=llm_config,
        )
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    data = json.loads(out_path.read_text(encoding="utf-8"))
    print(
        f"Translated {len(data['segments'])} segment(s) "
        f"[{data['source_language']} -> {data['target_language']}, backend={data['translator_backend']}] "
        f"to {out_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
