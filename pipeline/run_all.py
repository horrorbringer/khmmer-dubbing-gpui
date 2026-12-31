"""End-to-end M1-M4 CLI orchestrator for Khmer video dubbing."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import tempfile
from pathlib import Path

from pipeline.import_sub import import_subtitle_to_json
from pipeline.m1_transcribe import run_m1
from pipeline.m2_translate import run_m2
from pipeline.m3_tts import run_m3
from pipeline.m4_merge import run_m4
from pipeline.merge import has_audio_stream
from pipeline.qc import collect_render_qc
from pipeline.subtitles import export_subtitles, probe_video_dimensions
from pipeline.transcribe import ASR_BACKENDS, resolve_asr_model
from pipeline.translate import BACKENDS as TRANSLATE_BACKENDS
from pipeline.tts import (
    DEFAULT_EDGE_VOICE,
    TTS_BACKENDS,
)
from pipeline.voice_match import delivery_source_kwargs
from pipeline.vocals import (
    extract_instrumental_from_video,
    get_cached_instrumental_path,
)


def _emit_event(
    progress_json: bool,
    event_type: str,
    **payload: object,
) -> None:
    """Print either a structured JSON line (for the UI) or readable CLI text."""
    if progress_json:
        print(json.dumps({"event": event_type, **payload}, ensure_ascii=False), flush=True)
        return
    if event_type == "stage":
        print(
            f"[{payload['step']}/{payload['total']}] {payload['label']}",
            flush=True,
        )
    elif event_type == "prepared":
        print(f"Prepared translated segments: {payload['translated_json']}", flush=True)
    elif event_type == "done":
        print(f"Dubbed video ready: {payload['output_video']}", flush=True)


ASR_CACHE_VERSION = "v13_vad_gap_rescue_asr"


def _get_asr_cache_path(
    resolved_video: Path,
    asr_model: str | None,
    source_lang: str | None,
    diarize: bool,
    num_speakers: int | None,
    asr_backend: str = "local",
    asr_base_url: str | None = None,
    remove_vocals: bool = False,
) -> Path:
    """Return persistent cache path for raw Stage 1 ASR/diarized transcript JSON."""
    stat = resolved_video.stat()
    resolved_model = resolve_asr_model(asr_backend, asr_model)
    payload = {
        "v": ASR_CACHE_VERSION,
        "video": str(resolved_video),
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "asr_backend": asr_backend,
        "asr_model": resolved_model,
        "asr_base_url": (asr_base_url or "").strip().rstrip("/"),
        "source_lang": source_lang or "auto",
        "diarize": bool(diarize),
        "num_speakers": num_speakers,
        "remove_vocals": bool(remove_vocals),
    }
    digest = hashlib.sha256(
        json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    cache_dir = Path(tempfile.gettempdir()) / "khmer_dub_mix_cache" / "asr_transcripts"
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir / f"{digest}.json"


def _run_transcribe_cached(
    resolved_video: Path,
    transcript_json: Path,
    asr_model: str | None,
    source_lang: str | None,
    diarize: bool,
    num_speakers: int | None,
    progress_json: bool,
    asr_backend: str = "local",
    asr_base_url: str | None = None,
    remove_vocals: bool = False,
    no_asr_cache: bool = False,
) -> Path:
    resolved_asr_model = resolve_asr_model(asr_backend, asr_model)
    asr_cache_path = _get_asr_cache_path(
        resolved_video=resolved_video,
        asr_model=resolved_asr_model,
        source_lang=source_lang,
        diarize=diarize,
        num_speakers=num_speakers,
        asr_backend=asr_backend,
        asr_base_url=asr_base_url,
        remove_vocals=remove_vocals,
    )

    backend_tag = "" if asr_backend == "local" else f" ({asr_backend})"
    _emit_event(
        progress_json,
        "stage",
        step=1,
        total=4,
        id="m1",
        label=f"Extracting audio, transcribing{backend_tag} & diarizing..."
        if diarize
        else f"Extracting audio & transcribing speech{backend_tag}...",
    )

    used_cache = False
    if not no_asr_cache and asr_cache_path.is_file():
        try:
            cached_payload = json.loads(asr_cache_path.read_text(encoding="utf-8"))
            if isinstance(cached_payload, dict) and isinstance(
                cached_payload.get("segments"), list
            ):
                shutil.copy2(asr_cache_path, transcript_json)
                used_cache = True
                print(
                    f"[m1] Using cached transcript ({len(cached_payload['segments'])} segment(s)) — skipping {asr_backend} ASR.",
                    file=sys.stderr,
                    flush=True,
                )
        except Exception:
            used_cache = False
    elif no_asr_cache:
        print(
            f"[m1] Bypassing ASR cache — running fresh {asr_backend} transcription.",
            file=sys.stderr,
            flush=True,
        )

    if not used_cache:
        run_m1(
            video_path=resolved_video,
            output_path=transcript_json,
            model_size=resolved_asr_model,
            language=source_lang,
            diarize=diarize,
            num_speakers=num_speakers,
            asr_backend=asr_backend,
            asr_base_url=asr_base_url,
            isolate_vocals=remove_vocals,
        )
        try:
            shutil.copy2(transcript_json, asr_cache_path)
        except Exception:
            pass
    return transcript_json


def _run_prepare(
    resolved_video: Path,
    staging_dir: Path,
    translated_out: Path,
    asr_model: str | None,
    source_lang: str | None,
    translate_backend: str,
    diarize: bool,
    num_speakers: int | None,
    glossary: dict[str, str] | None,
    progress_json: bool,
    llm_config: dict[str, object] | None = None,
    asr_backend: str = "local",
    asr_base_url: str | None = None,
    remove_vocals: bool = False,
    no_asr_cache: bool = False,
) -> Path:
    transcript_json = staging_dir / "transcript.json"
    _run_transcribe_cached(
        resolved_video=resolved_video,
        transcript_json=transcript_json,
        asr_model=asr_model,
        source_lang=source_lang,
        diarize=diarize,
        num_speakers=num_speakers,
        progress_json=progress_json,
        asr_backend=asr_backend,
        asr_base_url=asr_base_url,
        remove_vocals=remove_vocals,
        no_asr_cache=no_asr_cache,
    )

    _emit_event(
        progress_json,
        "stage",
        step=2,
        total=4,
        id="m2",
        label="Translating transcript to Khmer...",
    )
    from pipeline.translate import default_llm_cache_dir

    llm_cache_dir = default_llm_cache_dir()
    run_m2(
        transcript_path=transcript_json,
        output_path=translated_out,
        source_lang=source_lang,
        target_lang="km",
        backend=translate_backend,
        glossary=glossary,
        llm_config=llm_config,
        cache_dir=llm_cache_dir,
    )
    return translated_out


def _run_render(
    resolved_video: Path,
    translated_json: Path,
    resolved_output: Path,
    staging_dir: Path,
    tts_backend: str,
    voice: str,
    speaker_voices: dict[str, str] | None,
    bg_volume: float,
    duck: bool,
    max_speed: float,
    export_subtitles_fmt: str,
    dual_subtitles: bool,
    burn_subtitles: bool,
    remove_vocals: bool,
    dub_volume: float,
    normalize_dub: bool,
    subtitle_font_size: int,
    subtitle_margin_v: int,
    subtitle_outline: int,
    progress_json: bool,
    fit_gaps: bool = True,
    subtitle_box: bool = False,
    subtitle_position: str = "bottom",
    subtitle_style: str = "classic",
    subtitle_config: dict[str, Any] | None = None,
    soft_subtitles: bool = False,
    blur_region: dict[str, Any] | list[dict[str, Any]] | None = None,
    match_delivery: bool = True,
) -> Path:
    dubbed_wav = staging_dir / "dubbed_audio.wav"
    segments_dir = staging_dir / "tts_segments"
    tts_cache_dir = Path(tempfile.gettempdir()) / "khmer_dub_mix_cache" / "tts_segments"

    bg_audio_path: Path | None = None
    if remove_vocals and bg_volume > 0.0 and has_audio_stream(resolved_video):
        cached_bg = get_cached_instrumental_path(resolved_video)
        if not cached_bg.is_file() or cached_bg.stat().st_size <= 44:
            _emit_event(
                progress_json,
                "stage",
                step=3,
                total=4,
                id="m3",
                label="Separating vocals & background music bed...",
            )
            extract_instrumental_from_video(
                video_path=resolved_video,
                output_wav_path=cached_bg,
            )
        bg_audio_path = cached_bg

    _emit_event(
        progress_json,
        "stage",
        step=3,
        total=4,
        id="m3",
        label=f"Synthesizing Khmer speech ({tts_backend})...",
    )
    reports = run_m3(
        translated_path=translated_json,
        output_wav_path=dubbed_wav,
        segments_dir=segments_dir,
        backend=tts_backend,
        voice=voice,
        speaker_voices=speaker_voices,
        max_speed=max_speed,
        fit_gaps=fit_gaps,
        cache_dir=tts_cache_dir,
        **delivery_source_kwargs(resolved_video, match_delivery),
    )
    if not reports or reports[0].get("status") != "ok":
        raise RuntimeError(f"TTS stage failed: {reports}")

    exported_sub_path: Path | None = None
    resolved_output.parent.mkdir(parents=True, exist_ok=True)
    normalized_sub_style = (subtitle_style or "classic").strip().lower()
    vid_w, vid_h = probe_video_dimensions(resolved_video)
    if export_subtitles_fmt in {"srt", "vtt", "ass"}:
        exported_sub_path = export_subtitles(
            translated_json_path=translated_json,
            output_path=resolved_output.with_suffix(f".{export_subtitles_fmt}"),
            fmt=export_subtitles_fmt,
            dual=dual_subtitles,
            style=normalized_sub_style,
            font_size=subtitle_font_size,
            margin_v=subtitle_margin_v,
            position=subtitle_position,
            box=subtitle_box,
            play_res_x=vid_w,
            play_res_y=vid_h,
            subtitle_config=subtitle_config,
        )

    burn_sub_path = exported_sub_path
    use_ass_burn = subtitle_config is not None or normalized_sub_style != "classic"
    if burn_subtitles:
        if use_ass_burn and (
            burn_sub_path is None or burn_sub_path.suffix.lower() != ".ass"
        ):
            burn_sub_path = export_subtitles(
                translated_json_path=translated_json,
                output_path=staging_dir / "burn.ass",
                fmt="ass",
                dual=dual_subtitles,
                style=normalized_sub_style,
                font_size=subtitle_font_size,
                margin_v=subtitle_margin_v,
                position=subtitle_position,
                box=subtitle_box,
                play_res_x=vid_w,
                play_res_y=vid_h,
                subtitle_config=subtitle_config,
            )
        elif burn_sub_path is None:
            burn_sub_path = export_subtitles(
                translated_json_path=translated_json,
                output_path=staging_dir / "burn.srt",
                fmt="srt",
                dual=dual_subtitles,
                subtitle_config=subtitle_config,
            )

    soft_sub_path: Path | None = None
    if soft_subtitles:
        if exported_sub_path is not None and exported_sub_path.suffix.lower() == ".srt":
            soft_sub_path = exported_sub_path
        else:
            soft_sub_path = export_subtitles(
                translated_json_path=translated_json,
                output_path=staging_dir / "soft_cc.srt",
                fmt="srt",
                dual=dual_subtitles,
                subtitle_config=subtitle_config,
            )

    _emit_event(
        progress_json,
        "stage",
        step=4,
        total=4,
        id="m4",
        label="Merging Khmer audio & burning subtitles..."
        if burn_subtitles
        else "Merging Khmer audio into video...",
    )
    final_video = run_m4(
        video_path=resolved_video,
        dubbed_audio_path=dubbed_wav,
        output_path=resolved_output,
        bg_volume=bg_volume,
        duck=duck,
        subtitle_path=burn_sub_path,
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
        soft_subtitle_path=soft_sub_path,
    )
    done_extra: dict[str, object] = {}
    try:
        t_payload = json.loads(translated_json.read_text(encoding="utf-8"))
        if isinstance(t_payload.get("speaker_genders"), dict):
            done_extra["speaker_genders"] = t_payload["speaker_genders"]
        if isinstance(t_payload.get("speaker_pitches"), dict):
            done_extra["speaker_pitches"] = t_payload["speaker_pitches"]
    except Exception:
        pass
    _emit_event(
        progress_json,
        "done",
        output_video=str(final_video),
        subtitles_path=str(exported_sub_path) if exported_sub_path else None,
        qc=_run_render_qc(
            output_video=final_video,
            source_video=resolved_video,
            reports=reports,
            subtitles_path=exported_sub_path,
        ),
        **done_extra,
    )
    return final_video


def _run_render_qc(
    *,
    output_video: Path,
    source_video: Path,
    reports: list[dict[str, object]],
    subtitles_path: Path | None,
) -> dict[str, object]:
    """Inspect the finished render without ever failing the pipeline."""
    try:
        report = reports[0] if reports else {}
        max_drift = report.get("max_drift_sec")
        qc = collect_render_qc(
            output_video=output_video,
            source_video=source_video,
            max_drift_sec=float(max_drift) if max_drift is not None else None,
            subtitles_path=subtitles_path,
            subtitles_expected=subtitles_path is not None,
        )
        summary = str(qc.get("summary", "")).strip()
        print(f"[qc] {qc.get('status')}: {summary}".rstrip(), file=sys.stderr, flush=True)
        return qc
    except Exception as exc:  # noqa: BLE001 - QC must not break a finished render
        print(f"[qc] skipped: {exc}", file=sys.stderr, flush=True)
        return {
            "status": "warn",
            "summary": "Render check unavailable",
            "checks": [],
            "metrics": {},
        }


def run_pipeline(
    video_path: Path,
    output_path: Path | None = None,
    work_dir: Path | None = None,
    translated_json_path: Path | None = None,
    subtitle_input: Path | None = None,
    mode: str = "full",
    asr_backend: str = "local",
    asr_model: str | None = None,
    asr_base_url: str | None = None,
    source_lang: str | None = None,
    diarize: bool = False,
    num_speakers: int | None = None,
    translate_backend: str = "nllb",
    glossary: dict[str, str] | None = None,
    llm_config: dict[str, object] | None = None,
    tts_backend: str = "edge",
    voice: str = DEFAULT_EDGE_VOICE,
    speaker_voices: dict[str, str] | None = None,
    bg_volume: float = 0.0,
    duck: bool = False,
    max_speed: float = 1.35,
    fit_gaps: bool = True,
    export_subtitles_fmt: str = "none",
    dual_subtitles: bool = False,
    burn_subtitles: bool = False,
    remove_vocals: bool = False,
    dub_volume: float = 1.0,
    normalize_dub: bool = False,
    subtitle_font_size: int = 20,
    subtitle_margin_v: int = 28,
    subtitle_outline: int = 2,
    subtitle_box: bool = False,
    subtitle_position: str = "bottom",
    subtitle_style: str = "classic",
    subtitle_config: dict[str, Any] | None = None,
    soft_subtitles: bool = False,
    blur_region: dict[str, Any] | list[dict[str, Any]] | None = None,
    progress_json: bool = False,
    match_delivery: bool = True,
    no_asr_cache: bool = False,
) -> Path:
    """Run M1-M4 (full), M1 only (transcribe), M1-M2 (prepare), or M3-M4 (render)."""
    resolved_video = video_path.resolve()
    if not resolved_video.is_file():
        raise FileNotFoundError(f"Input video not found: {resolved_video}")

    resolved_output = (
        output_path.resolve()
        if output_path is not None
        else resolved_video.with_name(f"{resolved_video.stem}_dubbed_km.mp4")
    )

    def _execute(staging_dir: Path) -> Path:
        if mode == "transcribe":
            target_translated = (
                translated_json_path.resolve()
                if translated_json_path is not None
                else resolved_video.with_name(
                    f"{resolved_video.stem}_translated_km.json"
                )
            )
            transcript_json = staging_dir / "transcript.json"
            _run_transcribe_cached(
                resolved_video=resolved_video,
                transcript_json=transcript_json,
                asr_model=asr_model,
                source_lang=source_lang,
                diarize=diarize,
                num_speakers=num_speakers,
                progress_json=progress_json,
                asr_backend=asr_backend,
                asr_base_url=asr_base_url,
                remove_vocals=remove_vocals,
                no_asr_cache=no_asr_cache,
            )
            raw_transcript = json.loads(transcript_json.read_text(encoding="utf-8"))
            detected_lang = str(
                raw_transcript.get("language") or source_lang or "auto"
            ).strip()
            formatted_segments = [
                {
                    "start": float(seg.get("start", 0.0)),
                    "end": float(seg.get("end", 0.0)),
                    "speaker": str(seg.get("speaker") or "SPEAKER_00"),
                    "source_text": str(
                        seg.get("source_text") or seg.get("text") or ""
                    ).strip(),
                    "km_text": str(seg.get("km_text") or "").strip(),
                }
                for seg in raw_transcript.get("segments", [])
                if isinstance(seg, dict)
            ]
            payload: dict[str, Any] = {
                "source_video": str(resolved_video),
                "source_language": detected_lang,
                "target_language": "km",
                "duration": raw_transcript.get("duration", 0.0),
                "diarized": bool(raw_transcript.get("diarized", False)),
                "speaker_genders": raw_transcript.get("speaker_genders", {}),
                "speaker_pitches": raw_transcript.get("speaker_pitches", {}),
                "segments": formatted_segments,
            }
            target_translated.parent.mkdir(parents=True, exist_ok=True)
            target_translated.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            _emit_event(
                progress_json,
                "prepared",
                translated_json=str(target_translated),
                segments=formatted_segments,
                speaker_genders=payload.get("speaker_genders", {}),
                speaker_pitches=payload.get("speaker_pitches", {}),
            )
            return target_translated

        if mode == "prepare":
            target_translated = (
                translated_json_path.resolve()
                if translated_json_path is not None
                else resolved_video.with_name(
                    f"{resolved_video.stem}_translated_km.json"
                )
            )
            if subtitle_input is not None:
                _emit_event(
                    progress_json,
                    "stage",
                    step=2,
                    total=4,
                    id="m2",
                    label="Importing existing subtitles (skipping ASR)...",
                )
                import_subtitle_to_json(
                    subtitle_path=subtitle_input,
                    output_json=target_translated,
                    source_video=resolved_video,
                    translate_backend=translate_backend,
                    source_lang=source_lang,
                    glossary=glossary,
                    llm_config=llm_config,
                )
            else:
                _run_prepare(
                    resolved_video=resolved_video,
                    staging_dir=staging_dir,
                    translated_out=target_translated,
                    asr_model=asr_model,
                    source_lang=source_lang,
                    translate_backend=translate_backend,
                    diarize=diarize,
                    num_speakers=num_speakers,
                    glossary=glossary,
                    progress_json=progress_json,
                    llm_config=llm_config,
                    asr_backend=asr_backend,
                    asr_base_url=asr_base_url,
                    remove_vocals=remove_vocals,
                    no_asr_cache=no_asr_cache,
                )
            payload = json.loads(target_translated.read_text(encoding="utf-8"))
            _emit_event(
                progress_json,
                "prepared",
                translated_json=str(target_translated),
                segments=payload.get("segments", []),
                speaker_genders=payload.get("speaker_genders", {}),
                speaker_pitches=payload.get("speaker_pitches", {}),
            )
            return target_translated

        if mode == "render":
            if translated_json_path is None:
                raise ValueError("--translated-json is required when --mode render.")
            resolved_translated = translated_json_path.resolve()
            if not resolved_translated.is_file():
                raise FileNotFoundError(
                    f"Translated JSON file not found: {resolved_translated}"
                )
            return _run_render(
                resolved_video=resolved_video,
                translated_json=resolved_translated,
                resolved_output=resolved_output,
                staging_dir=staging_dir,
                tts_backend=tts_backend,
                voice=voice,
                speaker_voices=speaker_voices,
                bg_volume=bg_volume,
                duck=duck,
                max_speed=max_speed,
                export_subtitles_fmt=export_subtitles_fmt,
                dual_subtitles=dual_subtitles,
                burn_subtitles=burn_subtitles,
                remove_vocals=remove_vocals,
                dub_volume=dub_volume,
                normalize_dub=normalize_dub,
                subtitle_font_size=subtitle_font_size,
                subtitle_margin_v=subtitle_margin_v,
                subtitle_outline=subtitle_outline,
                progress_json=progress_json,
                fit_gaps=fit_gaps,
                subtitle_box=subtitle_box,
                subtitle_position=subtitle_position,
                subtitle_style=subtitle_style,
                subtitle_config=subtitle_config,
                soft_subtitles=soft_subtitles,
                blur_region=blur_region,
                match_delivery=match_delivery,
            )

        if mode != "full":
            raise ValueError(
                f"Unsupported mode '{mode}'. Use full, transcribe, prepare, or render."
            )

        translated_json = staging_dir / "translated_km.json"
        if subtitle_input is not None:
            _emit_event(
                progress_json,
                "stage",
                step=2,
                total=4,
                id="m2",
                label="Importing existing subtitles (skipping ASR)...",
            )
            import_subtitle_to_json(
                subtitle_path=subtitle_input,
                output_json=translated_json,
                source_video=resolved_video,
                translate_backend=translate_backend,
                source_lang=source_lang,
                glossary=glossary,
                llm_config=llm_config,
            )
        else:
            _run_prepare(
                resolved_video=resolved_video,
                staging_dir=staging_dir,
                translated_out=translated_json,
                asr_model=asr_model,
                source_lang=source_lang,
                translate_backend=translate_backend,
                diarize=diarize,
                num_speakers=num_speakers,
                glossary=glossary,
                progress_json=progress_json,
                llm_config=llm_config,
                asr_backend=asr_backend,
                asr_base_url=asr_base_url,
                remove_vocals=remove_vocals,
                no_asr_cache=no_asr_cache,
            )
        return _run_render(
            resolved_video=resolved_video,
            translated_json=translated_json,
            resolved_output=resolved_output,
            staging_dir=staging_dir,
            tts_backend=tts_backend,
            voice=voice,
            speaker_voices=speaker_voices,
            bg_volume=bg_volume,
            duck=duck,
            max_speed=max_speed,
            export_subtitles_fmt=export_subtitles_fmt,
            dual_subtitles=dual_subtitles,
            burn_subtitles=burn_subtitles,
            remove_vocals=remove_vocals,
            dub_volume=dub_volume,
            normalize_dub=normalize_dub,
            subtitle_font_size=subtitle_font_size,
            subtitle_margin_v=subtitle_margin_v,
            subtitle_outline=subtitle_outline,
            progress_json=progress_json,
            fit_gaps=fit_gaps,
            subtitle_box=subtitle_box,
            subtitle_position=subtitle_position,
            subtitle_style=subtitle_style,
            subtitle_config=subtitle_config,
            soft_subtitles=soft_subtitles,
            blur_region=blur_region,
            match_delivery=match_delivery,
        )

    if work_dir is not None:
        resolved_work = work_dir.resolve()
        resolved_work.mkdir(parents=True, exist_ok=True)
        return _execute(resolved_work)

    with tempfile.TemporaryDirectory(prefix="khmer_dub_run_") as tmp_dir:
        return _execute(Path(tmp_dir))


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser for the full M1-M4 dubbing CLI."""
    parser = argparse.ArgumentParser(
        prog="python -m pipeline.run_all",
        description="Run the complete M1-M4 Khmer video dubbing pipeline.",
    )
    parser.add_argument("video", type=Path, help="Input video file.")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Output dubbed MP4 path (default: <video>_dubbed_km.mp4).",
    )
    parser.add_argument(
        "--mode",
        default="full",
        choices=["full", "transcribe", "prepare", "render"],
        help="Pipeline mode: full (M1-M4), transcribe (M1 only), prepare (M1-M2), or render (M3-M4). Default: full.",
    )
    parser.add_argument(
        "--translated-json",
        type=Path,
        default=None,
        help="Path to translated_km.json (output for prepare, input for render).",
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=None,
        help="Optional directory to keep intermediate JSON/WAV files.",
    )
    parser.add_argument(
        "--asr-backend",
        default="local",
        choices=list(ASR_BACKENDS),
        help="ASR backend: local (faster-whisper), groq, openai, or gemini. Default: local.",
    )
    parser.add_argument(
        "--asr-model",
        default=None,
        help="ASR model name/size (default: base for local, whisper-large-v3-turbo for groq, whisper-1 for openai, gemini-2.5-flash for gemini).",
    )
    parser.add_argument(
        "--asr-base-url",
        default=None,
        help="Optional base URL override for cloud ASR backends.",
    )
    parser.add_argument("--source-lang", default=None, help="Optional source language code.")
    parser.add_argument("--diarize", action="store_true", help="Enable local speaker diarization.")
    parser.add_argument("--num-speakers", type=int, default=None, help="Optional speaker count for diarization.")
    parser.add_argument(
        "--translate-backend",
        default="nllb",
        choices=sorted(TRANSLATE_BACKENDS),
        help="Translation backend. Default: nllb.",
    )
    parser.add_argument(
        "--glossary",
        default=None,
        help="Optional JSON mapping source terms to fixed Khmer terms.",
    )
    parser.add_argument(
        "--llm-config",
        default=None,
        help="Optional JSON config for the 'llm' translation backend.",
    )
    parser.add_argument(
        "--tts-backend",
        default="edge",
        choices=sorted(TTS_BACKENDS),
        help="Khmer TTS backend. Default: edge.",
    )
    parser.add_argument("--voice", default=DEFAULT_EDGE_VOICE, help="Default Edge TTS voice.")
    parser.add_argument(
        "--speaker-voices",
        default=None,
        help="Optional JSON mapping speaker IDs to TTS voices.",
    )
    parser.add_argument("--bg-volume", type=float, default=0.0, help="Original audio volume (0.0-2.0).")
    parser.add_argument("--duck", action="store_true", help="Duck background audio during speech.")
    parser.add_argument(
        "--remove-vocals",
        action="store_true",
        help="Separate and strip original vocals before mixing background audio.",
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
        help="Apply EBU R128 loudness normalization (-16 LUFS) to dubbed speech.",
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
    parser.add_argument("--max-speed", type=float, default=1.35, help="Max TTS speedup factor.")
    parser.add_argument(
        "--fit-gaps",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Borrow trailing silence before the next line to avoid rushing TTS (default: true).",
    )
    parser.add_argument(
        "--match-delivery",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Make each Khmer line follow the original actor's gender, intonation and energy (default: true).",
    )
    parser.add_argument(
        "--export-subtitles",
        default="none",
        choices=["none", "srt", "vtt", "ass"],
        help="Optional subtitle format to export next to the output video.",
    )
    parser.add_argument(
        "--dual-subtitles",
        action="store_true",
        help="Include both Khmer and source language text in subtitles.",
    )
    parser.add_argument(
        "--burn-subtitles",
        action="store_true",
        help="Burn subtitles into the dubbed video frames.",
    )
    parser.add_argument(
        "--subtitle-box",
        action="store_true",
        help="Draw an opaque dark background box behind burned subtitles (helps cover hardcoded subs).",
    )
    parser.add_argument(
        "--subtitle-position",
        default="bottom",
        choices=["bottom", "middle", "top", "custom"],
        help="Placement for burned subtitles (bottom, middle, top, or custom). Default: bottom.",
    )
    parser.add_argument(
        "--subtitle-style",
        default="classic",
        choices=["classic", "softbox", "capcut", "karaoke", "bounce", "neon", "minimal", "news"],
        help="Subtitle style preset. Default: classic.",
    )
    parser.add_argument(
        "--subtitle-config",
        default=None,
        help="Optional JSON SubtitleConfig for full colors/fonts/animations/position.",
    )
    parser.add_argument(
        "--soft-subtitles",
        action="store_true",
        help="Embed toggleable soft CC subtitle track (mov_text) inside output MP4.",
    )
    parser.add_argument(
        "--blur-region",
        default=None,
        help='Optional JSON blur/cover region over hardcoded subtitles or logos.',
    )
    parser.add_argument(
        "--subtitle-input",
        type=Path,
        default=None,
        help="Optional external .srt/.vtt/.ass subtitle file (skips M1 Whisper ASR).",
    )
    parser.add_argument(
        "--no-asr-cache",
        action="store_true",
        help="Force fresh Stage 1 ASR transcription instead of reusing cached transcript.",
    )
    parser.add_argument(
        "--progress-json",
        action="store_true",
        help="Emit JSON lines for UI progress streaming.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for the full dubbing pipeline."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        speaker_voices = (
            json.loads(args.speaker_voices) if args.speaker_voices else None
        )
        if speaker_voices is not None and not isinstance(speaker_voices, dict):
            raise ValueError("--speaker-voices must be a JSON object.")
        glossary = json.loads(args.glossary) if args.glossary else None
        if glossary is not None and not isinstance(glossary, dict):
            raise ValueError("--glossary must be a JSON object.")
        llm_config = json.loads(args.llm_config) if args.llm_config else None
        if llm_config is not None and not isinstance(llm_config, dict):
            raise ValueError("--llm-config must be a JSON object.")
        blur_region = json.loads(args.blur_region) if args.blur_region else None
        if blur_region is not None and not isinstance(blur_region, (dict, list)):
            raise ValueError("--blur-region must be a JSON object or array of objects.")
        subtitle_config = json.loads(args.subtitle_config) if args.subtitle_config else None
        if subtitle_config is not None and not isinstance(subtitle_config, dict):
            raise ValueError("--subtitle-config must be a JSON object.")
        run_pipeline(
            video_path=args.video,
            output_path=args.output,
            work_dir=args.work_dir,
            translated_json_path=args.translated_json,
            subtitle_input=args.subtitle_input,
            mode=args.mode,
            asr_backend=args.asr_backend,
            asr_model=args.asr_model,
            asr_base_url=args.asr_base_url,
            source_lang=args.source_lang,
            diarize=args.diarize,
            num_speakers=args.num_speakers,
            translate_backend=args.translate_backend,
            glossary=glossary,
            llm_config=llm_config,
            tts_backend=args.tts_backend,
            voice=args.voice,
            speaker_voices=speaker_voices,
            bg_volume=args.bg_volume,
            duck=args.duck,
            max_speed=args.max_speed,
            fit_gaps=args.fit_gaps,
            match_delivery=args.match_delivery,
            export_subtitles_fmt=args.export_subtitles,
            dual_subtitles=args.dual_subtitles,
            burn_subtitles=args.burn_subtitles,
            remove_vocals=args.remove_vocals,
            dub_volume=args.dub_volume,
            normalize_dub=args.normalize_dub,
            subtitle_font_size=args.subtitle_font_size,
            subtitle_margin_v=args.subtitle_margin_v,
            subtitle_outline=args.subtitle_outline,
            subtitle_box=args.subtitle_box,
            subtitle_position=args.subtitle_position,
            subtitle_style=args.subtitle_style,
            subtitle_config=subtitle_config,
            soft_subtitles=args.soft_subtitles,
            blur_region=blur_region,
            progress_json=args.progress_json,
            no_asr_cache=args.no_asr_cache,
        )
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
