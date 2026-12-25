"""Milestone 3 CLI: translated_km.json -> Khmer speech WAVs + comparison."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from pipeline.tts import (
    DEFAULT_EDGE_VOICE,
    DEFAULT_MMS_MODEL,
    TTS_BACKENDS,
    resolve_speaker_voices_from_genders,
    synthesize_segments,
)


def run_m3(
    translated_path: Path,
    output_wav_path: Path | None = None,
    segments_dir: Path | None = None,
    backend: str = "edge",
    voice: str = DEFAULT_EDGE_VOICE,
    speaker_voices: dict[str, str] | None = None,
    mms_model: str = DEFAULT_MMS_MODEL,
    max_speed: float = 1.35,
    fit_gaps: bool = False,
    cache_dir: Path | None = None,
    source_audio: Path | None = None,
    source_is_vocals: bool = True,
    match_delivery: bool = True,
) -> list[dict[str, Any]]:
    """Generate Khmer speech WAV(s) from an M2 translated_km.json file.

    When ``match_delivery`` is on and ``source_audio`` (16 kHz mono WAV of the
    original dialogue) is given, each Khmer line follows the original actor's
    gender, intonation and energy (see :mod:`pipeline.voice_match`).
    """
    resolved_input = translated_path.resolve()
    if not resolved_input.is_file():
        raise FileNotFoundError(f"Translated JSON file not found: {resolved_input}")

    payload = json.loads(resolved_input.read_text(encoding="utf-8"))
    segments = payload.get("segments")
    if not isinstance(segments, list):
        raise ValueError("Translated JSON must contain a 'segments' list.")

    total_duration = float(payload.get("duration", 0.0) or 0.0)
    base_dir = (
        output_wav_path.resolve().parent
        if output_wav_path is not None
        else resolved_input.parent
    )

    resolved_speaker_voices = (
        resolve_speaker_voices_from_genders(
            payload.get("speaker_genders"),
            speaker_voices,
            speaker_pitches=payload.get("speaker_pitches"),
        )
        if backend in {"edge", "all"}
        else speaker_voices
    )

    def _delivery_plan_for(name: str) -> dict[int, dict[str, Any]] | None:
        if not match_delivery or source_audio is None or not Path(source_audio).is_file():
            return None
        try:
            from pipeline.voice_match import compute_delivery_plan_for_source

            return compute_delivery_plan_for_source(
                segments,
                Path(source_audio),
                resolved_speaker_voices if name == "edge" else speaker_voices,
                voice,
                backend=name,
                clean_vocals=source_is_vocals,
            )
        except Exception as exc:
            print(
                f"[tts] Voice match skipped ({exc}).",
                file=sys.stderr,
                flush=True,
            )
            return None

    if backend == "all":
        backends = sorted(TTS_BACKENDS)
        results: list[dict[str, Any]] = []
        for name in backends:
            out_wav = base_dir / f"dubbed_{name}.wav"
            seg_dir = (
                segments_dir.resolve() / name
                if segments_dir is not None
                else base_dir / f"tts_segments_{name}"
            )
            try:
                report = synthesize_segments(
                    segments=segments,
                    output_wav_path=out_wav,
                    segments_dir=seg_dir,
                    total_duration=total_duration,
                    backend=name,
                    voice=voice,
                    speaker_voices=resolved_speaker_voices if name == "edge" else speaker_voices,
                    mms_model=mms_model,
                    max_speed=max_speed,
                    fit_gaps=fit_gaps,
                    cache_dir=cache_dir,
                    delivery_plan=_delivery_plan_for(name),
                )
                results.append({"status": "ok", **report})
            except Exception as exc:
                results.append(
                    {
                        "status": "error",
                        "backend": name,
                        "error": str(exc),
                    }
                )
        return results

    resolved_output = (
        output_wav_path.resolve()
        if output_wav_path is not None
        else resolved_input.with_name("dubbed_audio.wav")
    )
    resolved_seg_dir = (
        segments_dir.resolve()
        if segments_dir is not None
        else resolved_output.parent / f"tts_segments_{backend}"
    )
    if resolved_speaker_voices and backend == "edge":
        mapped = ", ".join(
            f"{spk}->{vid}" for spk, vid in sorted(resolved_speaker_voices.items())
        )
        print(
            f"[tts] Speaker voice mapping: {mapped}",
            file=sys.stderr,
            flush=True,
        )
    print(
        f"[tts] Synthesizing {len(segments)} segment(s) with {backend} (voice={voice})...",
        file=sys.stderr,
        flush=True,
    )
    report = synthesize_segments(
        segments=segments,
        output_wav_path=resolved_output,
        segments_dir=resolved_seg_dir,
        total_duration=total_duration,
        backend=backend,
        voice=voice,
        speaker_voices=resolved_speaker_voices,
        mms_model=mms_model,
        max_speed=max_speed,
        fit_gaps=fit_gaps,
        cache_dir=cache_dir,
        delivery_plan=_delivery_plan_for(backend),
    )
    return [{"status": "ok", **report}]


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser for the Milestone 3 CLI."""
    parser = argparse.ArgumentParser(
        prog="python -m pipeline.m3_tts",
        description="Synthesize Khmer speech from translated_km.json and compare TTS models.",
    )
    parser.add_argument(
        "translated_json",
        type=Path,
        help="Path to the M2 translated_km.json file.",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Output WAV path (or directory base when --backend all). Default: dubbed_audio.wav.",
    )
    parser.add_argument(
        "--segments-dir",
        type=Path,
        default=None,
        help="Directory for per-segment WAV files.",
    )
    parser.add_argument(
        "--backend",
        default="edge",
        choices=[*sorted(TTS_BACKENDS), "all"],
        help="TTS backend to run (edge, gtts, mms, or all to benchmark all 3). Default: edge.",
    )
    parser.add_argument(
        "--voice",
        default=DEFAULT_EDGE_VOICE,
        help=f"Voice for edge backend (e.g. km-KH-SreymomNeural, km-KH-PisethNeural). Default: {DEFAULT_EDGE_VOICE}.",
    )
    parser.add_argument(
        "--speaker-voices",
        default=None,
        help='Optional JSON mapping speaker IDs to voices (e.g. \'{"SPEAKER_00":"km-KH-SreymomNeural","SPEAKER_01":"km-KH-PisethNeural"}\').',
    )
    parser.add_argument(
        "--mms-model",
        default=DEFAULT_MMS_MODEL,
        help=f"Hugging Face repo for mms backend. Default: {DEFAULT_MMS_MODEL}.",
    )
    parser.add_argument(
        "--max-speed",
        type=float,
        default=1.35,
        help="Max FFmpeg atempo speedup when TTS exceeds segment slot. Default: 1.35.",
    )
    parser.add_argument(
        "--fit-gaps",
        action="store_true",
        help="Borrow trailing silence before the next line to reduce speedups.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for Milestone 3."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        speaker_voices = (
            json.loads(args.speaker_voices) if args.speaker_voices else None
        )
        if speaker_voices is not None and not isinstance(speaker_voices, dict):
            raise ValueError("--speaker-voices must be a JSON object.")
        reports = run_m3(
            translated_path=args.translated_json,
            output_wav_path=args.output,
            segments_dir=args.segments_dir,
            backend=args.backend,
            voice=args.voice,
            speaker_voices=speaker_voices,
            mms_model=args.mms_model,
            max_speed=args.max_speed,
            fit_gaps=args.fit_gaps,
        )
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    success_count = 0
    for item in reports:
        if item["status"] == "ok":
            success_count += 1
            print(
                f"[{item['backend']}] OK: {item['segment_count']} segment(s), "
                f"duration={item['duration']}s, time={item['elapsed_sec']}s -> {item['output_wav']}"
            )
        else:
            print(
                f"[{item['backend']}] FAILED: {item['error']}",
                file=sys.stderr,
            )

    return 0 if success_count > 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
