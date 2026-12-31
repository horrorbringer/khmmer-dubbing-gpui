use std::collections::HashMap;
use std::io::{BufRead, BufReader, Read};
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

use crate::backend::runtime::{
    app_local_data_dir, build_augmented_path, find_ffmpeg_dir, find_project_root,
    find_python_executable, python_command,
};
use crate::models::{
    BatchPreviewItemResult, CutVideoResult, DubbingOptions, EmbeddedSubtitleStream,
    FolderVideoItem, MixPreviewOptions, MixPreviewResult, PipelineEvent, PipelineResult,
    PreviewResult, RenderQc, RetranslateResult, Segment, StagePayload, SubtitleImportResult,
    UpdateInfo, UpdateProgress, WaveformResult,
};

#[cfg(target_os = "windows")]
use crate::backend::runtime::CREATE_NO_WINDOW;
#[cfg(target_os = "windows")]
use std::os::windows::process::CommandExt;

/// Stream a subprocess pipe splitting on BOTH `\n` and `\r` so `tqdm` carriage-return
/// progress updates arrive immediately instead of concatenating into one giant line.
fn stream_pipe_lines<R: Read>(mut reader: R, mut on_line: impl FnMut(String)) {
    let mut buf = [0u8; 4096];
    let mut cur: Vec<u8> = Vec::with_capacity(256);
    while let Ok(n) = reader.read(&mut buf) {
        if n == 0 {
            break;
        }
        for &b in &buf[..n] {
            if b == b'\n' || b == b'\r' {
                if !cur.is_empty() {
                    let s = String::from_utf8_lossy(&cur).into_owned();
                    cur.clear();
                    if !s.trim().is_empty() {
                        on_line(s);
                    }
                }
            } else {
                cur.push(b);
                if cur.len() > 8192 {
                    let s = String::from_utf8_lossy(&cur).into_owned();
                    cur.clear();
                    if !s.trim().is_empty() {
                        on_line(s);
                    }
                }
            }
        }
    }
    if !cur.is_empty() {
        let s = String::from_utf8_lossy(&cur).into_owned();
        if !s.trim().is_empty() {
            on_line(s);
        }
    }
}

pub fn build_pipeline_args(options: &DubbingOptions) -> Vec<String> {
    let mode = options.mode.as_deref().unwrap_or("full");
    let asr_backend = if options.asr_backend.trim().is_empty() {
        "local".to_string()
    } else {
        options.asr_backend.trim().to_string()
    };
    let mut args = vec![
        "-u".to_string(),
        "-m".to_string(),
        "pipeline.run_all".to_string(),
        options.video_path.clone(),
        "--mode".to_string(),
        mode.to_string(),
        "--asr-backend".to_string(),
        asr_backend,
        "--translate-backend".to_string(),
        options.translate_backend.clone(),
        "--tts-backend".to_string(),
        options.tts_backend.clone(),
        "--voice".to_string(),
        options.voice.clone(),
        "--bg-volume".to_string(),
        format!("{:.2}", options.bg_volume),
        "--progress-json".to_string(),
    ];

    if !options.asr_model.trim().is_empty() {
        args.push("--asr-model".to_string());
        args.push(options.asr_model.trim().to_string());
    }
    if let Some(base_url) = &options.asr_base_url {
        if !base_url.trim().is_empty() {
            args.push("--asr-base-url".to_string());
            args.push(base_url.trim().to_string());
        }
    }
    if let Some(out) = &options.output_path {
        if !out.trim().is_empty() {
            args.push("-o".to_string());
            args.push(out.clone());
        }
    }
    if let Some(tpath) = &options.translated_json_path {
        if !tpath.trim().is_empty() {
            args.push("--translated-json".to_string());
            args.push(tpath.clone());
        }
    }
    if let Some(sub_in) = &options.subtitle_input {
        if !sub_in.trim().is_empty() {
            args.push("--subtitle-input".to_string());
            args.push(sub_in.clone());
        }
    }
    if let Some(lang) = &options.source_lang {
        if !lang.trim().is_empty() && lang != "auto" {
            args.push("--source-lang".to_string());
            args.push(lang.clone());
        }
    }
    if options.diarize {
        args.push("--diarize".to_string());
        if let Some(count) = options.num_speakers {
            if count > 0 {
                args.push("--num-speakers".to_string());
                args.push(count.to_string());
            }
        }
    }
    if let Some(sv) = &options.speaker_voices {
        args.push("--speaker-voices".to_string());
        args.push(sv.to_string());
    }
    if let Some(gloss) = &options.glossary {
        args.push("--glossary".to_string());
        args.push(gloss.to_string());
    }
    if options.duck {
        args.push("--duck".to_string());
    }
    if options.remove_vocals {
        args.push("--remove-vocals".to_string());
    }
    if (options.dub_volume - 1.0).abs() > 0.001 {
        args.push("--dub-volume".to_string());
        args.push(format!("{:.2}", options.dub_volume));
    }
    if options.normalize_dub {
        args.push("--normalize-dub".to_string());
    }
    if options.fit_gaps {
        args.push("--fit-gaps".to_string());
    } else {
        args.push("--no-fit-gaps".to_string());
    }
    if options.match_delivery {
        args.push("--match-delivery".to_string());
    } else {
        args.push("--no-match-delivery".to_string());
    }
    if options.no_asr_cache {
        args.push("--no-asr-cache".to_string());
    }
    if let Some(sub_fmt) = &options.subtitle_format {
        if matches!(sub_fmt.as_str(), "srt" | "vtt" | "ass") {
            args.push("--export-subtitles".to_string());
            args.push(sub_fmt.clone());
        }
    }
    if options.dual_subtitles {
        args.push("--dual-subtitles".to_string());
    }
    if options.soft_subtitles {
        args.push("--soft-subtitles".to_string());
    }
    if let Some(ref cfg) = options.subtitle_config {
        if let Ok(serialized) = serde_json::to_string(cfg) {
            args.push("--subtitle-config".to_string());
            args.push(serialized);
        }
    }
    if options.burn_subtitles {
        args.push("--burn-subtitles".to_string());
        args.push("--subtitle-font-size".to_string());
        args.push(options.subtitle_font_size.to_string());
        args.push("--subtitle-margin-v".to_string());
        args.push(options.subtitle_margin_v.to_string());
        if options.subtitle_box {
            args.push("--subtitle-box".to_string());
        }
        if matches!(
            options.subtitle_position.as_str(),
            "top" | "middle" | "custom"
        ) {
            args.push("--subtitle-position".to_string());
            args.push(options.subtitle_position.clone());
        }
        if let Some(ref style) = options.subtitle_style {
            let trimmed = style.trim();
            if matches!(
                trimmed,
                "classic"
                    | "softbox"
                    | "capcut"
                    | "karaoke"
                    | "bounce"
                    | "neon"
                    | "minimal"
                    | "news"
            ) {
                args.push("--subtitle-style".to_string());
                args.push(trimmed.to_string());
            }
        }
    }
    if let Some(ref region) = options.blur_region {
        let active = match region {
            serde_json::Value::Array(arr) => !arr.is_empty(),
            _ => region
                .get("enabled")
                .and_then(|v| v.as_bool())
                .unwrap_or(true),
        };
        if active {
            if let Ok(serialized) = serde_json::to_string(region) {
                args.push("--blur-region".to_string());
                args.push(serialized);
            }
        }
    }
    args
}

pub fn execute_pipeline<F>(options: DubbingOptions, on_event: F) -> Result<PipelineResult, String>
where
    F: Fn(PipelineEvent) + Send + Sync + Clone + 'static,
{
    execute_pipeline_cancellable(options, None, on_event)
}

pub fn execute_pipeline_cancellable<F>(
    options: DubbingOptions,
    cancel: Option<Arc<AtomicBool>>,
    on_event: F,
) -> Result<PipelineResult, String>
where
    F: Fn(PipelineEvent) + Send + Sync + Clone + 'static,
{
    if cancel.as_ref().is_some_and(|c| c.load(Ordering::Acquire)) {
        return Err("Cancelled by user".to_string());
    }
    if let Some(out) = options.output_path.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        if let Some(parent) = Path::new(out).parent() {
            if !parent.as_os_str().is_empty() {
                let _ = std::fs::create_dir_all(parent);
            }
        }
    }

    let root = find_project_root()?;
    let python = find_python_executable(&root);
    let ffmpeg_dir = find_ffmpeg_dir(&root);
    let augmented_path = build_augmented_path(ffmpeg_dir.as_deref());
    let mode = options.mode.clone().unwrap_or_else(|| "full".to_string());
    let args = build_pipeline_args(&options);

    let mut cmd = python_command(&python);
    cmd.args(&args)
        .current_dir(&root)
        .env("PYTHONIOENCODING", "utf-8")
        .env("PYTHONUTF8", "1")
        .env("PYTHONPATH", &root)
        .env("PATH", &augmented_path)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    #[cfg(target_os = "windows")]
    cmd.creation_flags(CREATE_NO_WINDOW);

    if let Some(data_dir) = app_local_data_dir() {
        cmd.env(
            "KHMER_DUBBING_MODELS_DIR",
            data_dir.join("models").join("diarization"),
        );
    }
    if let Some(llm_cfg) = &options.llm_config {
        let serialized = serde_json::to_string(llm_cfg)
            .map_err(|e| format!("Failed to serialize LLM config: {e}"))?;
        cmd.env("KHMER_DUB_LLM_CONFIG", serialized);
    }
    if let Some(asr_cfg) = &options.asr_config {
        let serialized = serde_json::to_string(asr_cfg)
            .map_err(|e| format!("Failed to serialize ASR config: {e}"))?;
        cmd.env("KHMER_DUB_ASR_CONFIG", serialized);
    }
    if let Some(tts_cfg) = &options.tts_config {
        let serialized = serde_json::to_string(tts_cfg)
            .map_err(|e| format!("Failed to serialize TTS config: {e}"))?;
        cmd.env("KHMER_DUB_TTS_CONFIG", serialized);
    }

    let mut child = cmd
        .spawn()
        .map_err(|e| format!("Failed to start Python ({python}): {e}"))?;

    let stdout = child.stdout.take().ok_or("Failed to capture stdout")?;
    let stderr = child.stderr.take().ok_or("Failed to capture stderr")?;

    let child_handle = Arc::new(Mutex::new(child));
    let done_signal = Arc::new((Mutex::new(false), Condvar::new()));
    let watcher_handle = cancel.as_ref().map(|cancel_flag| {
        let flag = Arc::clone(cancel_flag);
        let ch = Arc::clone(&child_handle);
        let sig = Arc::clone(&done_signal);
        std::thread::spawn(move || {
            let (lock, cvar) = &*sig;
            let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
            while !*guard {
                if flag.load(Ordering::Acquire) {
                    if let Ok(mut c) = ch.lock() {
                        let _ = c.kill();
                    }
                    break;
                }
                let (next_guard, _) = cvar
                    .wait_timeout(guard, Duration::from_millis(120))
                    .unwrap_or_else(|e| e.into_inner());
                guard = next_guard;
            }
        })
    });

    let on_err_event = on_event.clone();
    let stderr_handle = std::thread::spawn(move || -> Vec<String> {
        let mut lines = Vec::new();
        stream_pipe_lines(stderr, |line| {
            on_err_event(PipelineEvent::Log(line.clone()));
            lines.push(line);
        });
        lines
    });

    let mut output_video: Option<String> = None;
    let mut translated_json: Option<String> = None;
    let mut subtitles_path: Option<String> = None;
    let mut segments: Option<Vec<Segment>> = None;
    let mut speaker_genders: Option<HashMap<String, String>> = None;
    let mut speaker_pitches: Option<HashMap<String, f64>> = None;
    let mut qc: Option<RenderQc> = None;

    for line in BufReader::new(stdout).lines().map_while(Result::ok) {
        if let Ok(val) = serde_json::from_str::<serde_json::Value>(&line) {
            match val.get("event").and_then(|v| v.as_str()) {
                Some("stage") => {
                    let payload = StagePayload {
                        step: val.get("step").and_then(|v| v.as_u64()).unwrap_or(0) as u32,
                        total: val.get("total").and_then(|v| v.as_u64()).unwrap_or(4) as u32,
                        id: val.get("id").and_then(|v| v.as_str()).unwrap_or("").to_string(),
                        label: val
                            .get("label")
                            .and_then(|v| v.as_str())
                            .unwrap_or("")
                            .to_string(),
                    };
                    on_event(PipelineEvent::Stage(payload));
                    continue;
                }
                Some("prepared") => {
                    translated_json = val
                        .get("translated_json")
                        .and_then(|v| v.as_str())
                        .map(str::to_string);
                    if let Some(s) = val.get("segments") {
                        segments = serde_json::from_value(s.clone()).ok();
                    }
                    if let Some(g) = val.get("speaker_genders") {
                        speaker_genders = serde_json::from_value(g.clone()).ok();
                    }
                    if let Some(p) = val.get("speaker_pitches") {
                        speaker_pitches = serde_json::from_value(p.clone()).ok();
                    }
                    continue;
                }
                Some("done") => {
                    output_video = val
                        .get("output_video")
                        .and_then(|v| v.as_str())
                        .map(str::to_string);
                    subtitles_path = val
                        .get("subtitles_path")
                        .and_then(|v| v.as_str())
                        .map(str::to_string);
                    if let Some(q) = val.get("qc") {
                        qc = serde_json::from_value(q.clone()).ok();
                    }
                    if let Some(g) = val.get("speaker_genders") {
                        speaker_genders = serde_json::from_value(g.clone()).ok();
                    }
                    if let Some(p) = val.get("speaker_pitches") {
                        speaker_pitches = serde_json::from_value(p.clone()).ok();
                    }
                    continue;
                }
                _ => {}
            }
        }
        on_event(PipelineEvent::Log(line));
    }

    {
        let (lock, cvar) = &*done_signal;
        if let Ok(mut finished) = lock.lock() {
            *finished = true;
            cvar.notify_all();
        }
    }
    if let Some(h) = watcher_handle {
        let _ = h.join();
    }

    let stderr_lines = stderr_handle.join().unwrap_or_default();
    let status = child_handle
        .lock()
        .map_err(|_| "Internal lock error waiting for Python process".to_string())?
        .wait()
        .map_err(|e| format!("Failed waiting for Python process: {e}"))?;

    if cancel.as_ref().is_some_and(|c| c.load(Ordering::Acquire)) {
        return Err("Cancelled by user".to_string());
    }

    if !status.success() {
        let tail = if let Some(err_idx) = stderr_lines
            .iter()
            .rposition(|line| line.trim_start().starts_with("Error:"))
        {
            stderr_lines[err_idx..].join("\n")
        } else {
            stderr_lines
                .into_iter()
                .rev()
                .take(8)
                .collect::<Vec<_>>()
                .into_iter()
                .rev()
                .collect::<Vec<_>>()
                .join("\n")
        };
        return Err(if tail.is_empty() {
            format!("Pipeline exited with status {status}")
        } else {
            tail
        });
    }

    let is_script_only = mode == "prepare" || mode == "transcribe";
    if is_script_only && translated_json.is_none() {
        return Err(format!(
            "{mode} mode finished without returning translated_json path"
        ));
    }
    if !is_script_only && output_video.is_none() {
        return Err("Pipeline finished without returning output video path".to_string());
    }

    Ok(PipelineResult {
        output_video,
        translated_json,
        subtitles_path,
        segments,
        speaker_genders,
        speaker_pitches,
        qc,
    })
}

pub fn save_translated_segments(path: &str, segments: &[Segment]) -> Result<(), String> {
    let seg_val = serde_json::to_value(segments)
        .map_err(|e| format!("Failed to serialize segments: {e}"))?;
    let mut payload = match std::fs::read_to_string(path) {
        Ok(raw) => serde_json::from_str::<serde_json::Value>(&raw)
            .unwrap_or_else(|_| serde_json::json!({})),
        Err(_) => serde_json::json!({}),
    };
    let obj = payload
        .as_object_mut()
        .ok_or_else(|| "Translated JSON root must be an object".to_string())?;
    obj.insert("segments".to_string(), seg_val);
    let serialized = serde_json::to_string_pretty(&payload)
        .map_err(|e| format!("Failed to serialize JSON: {e}"))?;
    std::fs::write(path, format!("{serialized}\n"))
        .map_err(|e| format!("Failed to write '{path}': {e}"))
}

pub fn load_translated_json(path: &str) -> Result<serde_json::Value, String> {
    let raw = std::fs::read_to_string(path).map_err(|e| format!("Failed to read '{path}': {e}"))?;
    serde_json::from_str(&raw).map_err(|e| format!("Invalid JSON in '{path}': {e}"))
}

pub fn save_project_json(path: &str, payload: &serde_json::Value) -> Result<(), String> {
    let serialized = serde_json::to_string_pretty(payload)
        .map_err(|e| format!("Failed to serialize project JSON: {e}"))?;
    std::fs::write(path, format!("{serialized}\n"))
        .map_err(|e| format!("Failed to write '{path}': {e}"))
}

pub fn export_audio_track(
    source_media_path: &str,
    output_path: &str,
    format: &str,
) -> Result<String, String> {
    let root = find_project_root()?;
    let ffmpeg_dir = find_ffmpeg_dir(&root);
    let augmented_path = build_augmented_path(ffmpeg_dir.as_deref());
    let fmt = format.trim().to_ascii_lowercase();

    let mut cmd = Command::new("ffmpeg");
    cmd.env("PATH", &augmented_path)
        .arg("-y")
        .arg("-i")
        .arg(source_media_path)
        .arg("-vn");
    if fmt == "wav" {
        cmd.args(["-acodec", "pcm_s16le", "-ar", "48000", "-ac", "2"]);
    } else {
        cmd.args(["-acodec", "libmp3lame", "-q:a", "2"]);
    }
    cmd.arg(output_path);
    #[cfg(target_os = "windows")]
    cmd.creation_flags(CREATE_NO_WINDOW);

    let output = cmd
        .output()
        .map_err(|e| format!("Failed to run FFmpeg for audio export: {e}"))?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let tail = stderr
            .lines()
            .rev()
            .take(6)
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect::<Vec<_>>()
            .join("\n");
        return Err(format!("FFmpeg audio export failed:\n{tail}"));
    }
    Ok(output_path.to_string())
}

#[allow(clippy::too_many_arguments)]
pub fn export_vertical_short(
    video_path: &str,
    output_path: &str,
    translated_json: Option<&str>,
    dual_subtitles: bool,
    subtitle_font_size: u32,
    subtitle_box: bool,
    subtitle_style: Option<&str>,
    subtitle_config: Option<&serde_json::Value>,
    blur_region: Option<&serde_json::Value>,
) -> Result<String, String> {
    let root = find_project_root()?;
    let python = find_python_executable(&root);
    let ffmpeg_dir = find_ffmpeg_dir(&root);
    let augmented_path = build_augmented_path(ffmpeg_dir.as_deref());

    let mut args = vec![
        "-u".to_string(),
        "-m".to_string(),
        "pipeline.shorts".to_string(),
        video_path.to_string(),
        "-o".to_string(),
        output_path.to_string(),
        "--subtitle-font-size".to_string(),
        subtitle_font_size.to_string(),
    ];
    if let Some(tr) = translated_json.filter(|s| !s.trim().is_empty()) {
        args.push("--translated-json".to_string());
        args.push(tr.to_string());
    }
    if dual_subtitles {
        args.push("--dual-subtitles".to_string());
    }
    if !subtitle_box {
        args.push("--no-subtitle-box".to_string());
    }
    if let Some(style) = subtitle_style.map(str::trim) {
        if matches!(
            style,
            "classic"
                | "softbox"
                | "capcut"
                | "karaoke"
                | "bounce"
                | "neon"
                | "minimal"
                | "news"
        ) {
            args.push("--subtitle-style".to_string());
            args.push(style.to_string());
        }
    }
    if let Some(cfg) = subtitle_config {
        if let Ok(serialized) = serde_json::to_string(cfg) {
            args.push("--subtitle-config".to_string());
            args.push(serialized);
        }
    }
    if let Some(region) = blur_region {
        let active = match region {
            serde_json::Value::Array(arr) => !arr.is_empty(),
            _ => region
                .get("enabled")
                .and_then(|v| v.as_bool())
                .unwrap_or(true),
        };
        if active {
            if let Ok(serialized) = serde_json::to_string(region) {
                args.push("--blur-region".to_string());
                args.push(serialized);
            }
        }
    }

    let mut cmd = python_command(&python);
    cmd.args(&args)
        .current_dir(&root)
        .env("PATH", &augmented_path)
        .env("PYTHONPATH", &root)
        .env("PYTHONUTF8", "1");
    #[cfg(target_os = "windows")]
    cmd.creation_flags(CREATE_NO_WINDOW);

    let output = cmd
        .output()
        .map_err(|e| format!("Failed to run 9:16 vertical short export: {e}"))?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let tail = stderr
            .lines()
            .rev()
            .take(8)
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect::<Vec<_>>()
            .join("\n");
        return Err(format!("9:16 vertical short export failed:\n{tail}"));
    }
    Ok(output_path.to_string())
}

pub fn cut_video_parts(
    video_path: &str,
    output_path: &str,
    cut_ranges: &[(f64, f64)],
    translated_json: Option<&str>,
) -> Result<CutVideoResult, String> {
    let root = find_project_root()?;
    let python = find_python_executable(&root);
    let ffmpeg_dir = find_ffmpeg_dir(&root);
    let augmented_path = build_augmented_path(ffmpeg_dir.as_deref());

    let cuts_json = serde_json::to_string(cut_ranges)
        .map_err(|e| format!("Failed to serialize cut ranges: {e}"))?;
    let mut args = vec![
        "-u".to_string(),
        "-m".to_string(),
        "pipeline.trim".to_string(),
        video_path.to_string(),
        "-o".to_string(),
        output_path.to_string(),
        "--cuts".to_string(),
        cuts_json,
        "--json-output".to_string(),
    ];
    if let Some(tr) = translated_json.filter(|s| !s.trim().is_empty()) {
        args.push("--translated-json".to_string());
        args.push(tr.to_string());
    }

    let mut cmd = python_command(&python);
    cmd.args(&args)
        .current_dir(&root)
        .env("PATH", &augmented_path)
        .env("PYTHONPATH", &root)
        .env("PYTHONUTF8", "1");
    #[cfg(target_os = "windows")]
    cmd.creation_flags(CREATE_NO_WINDOW);

    let output = cmd
        .output()
        .map_err(|e| format!("Failed to run video cut/trim command: {e}"))?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let tail = stderr
            .lines()
            .rev()
            .take(8)
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect::<Vec<_>>()
            .join("\n");
        return Err(format!("Video cut/trim failed:\n{tail}"));
    }

    let stdout = String::from_utf8_lossy(&output.stdout);
    let parsed: serde_json::Value = serde_json::from_str(stdout.trim())
        .map_err(|e| format!("Failed to parse trim result JSON: {e}"))?;

    Ok(CutVideoResult {
        output_video: parsed
            .get("output_video")
            .and_then(|v| v.as_str())
            .unwrap_or_default()
            .to_string(),
        output_json: parsed
            .get("output_json")
            .and_then(|v| v.as_str())
            .map(str::to_string),
        segments: parsed
            .get("segments")
            .and_then(|v| serde_json::from_value(v.clone()).ok()),
        kept_duration: parsed
            .get("kept_duration")
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0),
        removed_duration: parsed
            .get("removed_duration")
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0),
    })
}

pub fn export_subtitles_file(
    translated_json_path: &str,
    output_path: &str,
    format: &str,
    dual: bool,
    subtitle_config: Option<&serde_json::Value>,
) -> Result<String, String> {
    let root = find_project_root()?;
    let python = find_python_executable(&root);
    let mut args = vec![
        "-u".to_string(),
        "-m".to_string(),
        "pipeline.subtitles".to_string(),
        translated_json_path.to_string(),
        "-o".to_string(),
        output_path.to_string(),
        "--format".to_string(),
        format.to_string(),
    ];
    if dual {
        args.push("--dual".to_string());
    }
    if let Some(cfg) = subtitle_config {
        if let Ok(serialized) = serde_json::to_string(cfg) {
            args.push("--subtitle-config".to_string());
            args.push(serialized);
        }
    }

    let mut cmd = python_command(&python);
    cmd.args(&args)
        .current_dir(&root)
        .env("PYTHONIOENCODING", "utf-8")
        .env("PYTHONUTF8", "1")
        .env("PYTHONPATH", &root);
    #[cfg(target_os = "windows")]
    cmd.creation_flags(CREATE_NO_WINDOW);

    let out = cmd
        .output()
        .map_err(|e| format!("Failed to run subtitle export ({python}): {e}"))?;
    if !out.status.success() {
        let err = String::from_utf8_lossy(&out.stderr).trim().to_string();
        return Err(if err.is_empty() {
            format!("Subtitle export exited with status {}", out.status)
        } else {
            err
        });
    }
    Ok(output_path.to_string())
}

pub fn quick_burn_subtitles(
    video_path: &str,
    translated_json_path: &str,
    output_path: &str,
    dual: bool,
    soft_subtitles: bool,
    subtitle_config: Option<&serde_json::Value>,
    blur_region: Option<&serde_json::Value>,
) -> Result<String, String> {
    let root = find_project_root()?;
    let python = find_python_executable(&root);
    let ffmpeg_dir = find_ffmpeg_dir(&root);
    let augmented_path = build_augmented_path(ffmpeg_dir.as_deref());

    let mut args = vec![
        "-u".to_string(),
        "-m".to_string(),
        "pipeline.subtitles".to_string(),
        translated_json_path.to_string(),
        "--burn-video".to_string(),
        video_path.to_string(),
        "-o".to_string(),
        output_path.to_string(),
    ];
    if dual {
        args.push("--dual".to_string());
    }
    if soft_subtitles {
        args.push("--soft-subtitles".to_string());
    }
    if let Some(cfg) = subtitle_config {
        if let Ok(serialized) = serde_json::to_string(cfg) {
            args.push("--subtitle-config".to_string());
            args.push(serialized);
        }
    }
    if let Some(region) = blur_region {
        let active = match region {
            serde_json::Value::Array(arr) => !arr.is_empty(),
            _ => region
                .get("enabled")
                .and_then(|v| v.as_bool())
                .unwrap_or(true),
        };
        if active {
            if let Ok(serialized) = serde_json::to_string(region) {
                args.push("--blur-region".to_string());
                args.push(serialized);
            }
        }
    }

    let mut cmd = python_command(&python);
    cmd.args(&args)
        .current_dir(&root)
        .env("PATH", &augmented_path)
        .env("PYTHONIOENCODING", "utf-8")
        .env("PYTHONUTF8", "1")
        .env("PYTHONPATH", &root);
    #[cfg(target_os = "windows")]
    cmd.creation_flags(CREATE_NO_WINDOW);

    let out = cmd
        .output()
        .map_err(|e| format!("Failed to burn subtitles ({python}): {e}"))?;
    if !out.status.success() {
        let err = String::from_utf8_lossy(&out.stderr).trim().to_string();
        return Err(if err.is_empty() {
            format!("Quick subtitle burn exited with status {}", out.status)
        } else {
            err
        });
    }
    Ok(output_path.to_string())
}

pub fn preview_segment_tts(
    text: &str,
    slot_duration: f64,
    backend: &str,
    voice: &str,
    rate: Option<i32>,
    pitch: Option<i32>,
    emotion: Option<&str>,
    tts_config: Option<&serde_json::Value>,
) -> Result<PreviewResult, String> {
    let root = find_project_root()?;
    let python = find_python_executable(&root);
    let ffmpeg_dir = find_ffmpeg_dir(&root);
    let augmented_path = build_augmented_path(ffmpeg_dir.as_deref());

    let tmp_dir = std::env::temp_dir();
    if let Ok(entries) = std::fs::read_dir(&tmp_dir) {
        for entry in entries.flatten() {
            if let Some(name) = entry.file_name().to_str() {
                if name.starts_with("khmer_dubbing_preview_") && name.ends_with(".wav") {
                    let _ = std::fs::remove_file(entry.path());
                }
            }
        }
    }

    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0);
    let out_wav = tmp_dir.join(format!("khmer_dubbing_preview_{stamp}.wav"));

    let mut args = vec![
        "-u".to_string(),
        "-m".to_string(),
        "pipeline.preview_tts".to_string(),
        "--text".to_string(),
        text.to_string(),
        "-o".to_string(),
        out_wav.to_string_lossy().into_owned(),
        "--slot-duration".to_string(),
        format!("{:.3}", slot_duration.max(0.0)),
        "--backend".to_string(),
        backend.to_string(),
        "--voice".to_string(),
        voice.to_string(),
        "--json".to_string(),
    ];
    if let Some(r) = rate.filter(|v| *v != 0) {
        args.push("--rate".to_string());
        args.push(r.to_string());
    }
    if let Some(p) = pitch.filter(|v| *v != 0) {
        args.push("--pitch".to_string());
        args.push(p.to_string());
    }
    if let Some(emo) = emotion.map(str::trim).filter(|s| !s.is_empty()) {
        args.push("--emotion".to_string());
        args.push(emo.to_string());
    }

    let mut cmd = python_command(&python);
    cmd.args(&args)
        .current_dir(&root)
        .env("PYTHONIOENCODING", "utf-8")
        .env("PYTHONUTF8", "1")
        .env("PYTHONPATH", &root)
        .env("PATH", &augmented_path);
    if let Some(tts_cfg) = tts_config {
        let serialized = serde_json::to_string(tts_cfg)
            .map_err(|e| format!("Failed to serialize TTS config: {e}"))?;
        cmd.env("KHMER_DUB_TTS_CONFIG", serialized);
    }
    #[cfg(target_os = "windows")]
    cmd.creation_flags(CREATE_NO_WINDOW);

    let out = cmd
        .output()
        .map_err(|e| format!("Failed to start Python preview ({python}): {e}"))?;
    if !out.status.success() {
        let err = String::from_utf8_lossy(&out.stderr).trim().to_string();
        return Err(if err.is_empty() {
            format!("Preview exited with status {}", out.status)
        } else {
            err
        });
    }

    let stdout = String::from_utf8_lossy(&out.stdout);
    let parsed: serde_json::Value = serde_json::from_str(stdout.trim())
        .map_err(|e| format!("Invalid preview JSON: {e}"))?;

    Ok(PreviewResult {
        wav_path: parsed
            .get("output_wav")
            .and_then(|v| v.as_str())
            .map(str::to_string)
            .unwrap_or_else(|| out_wav.to_string_lossy().into_owned()),
        duration: parsed
            .get("final_tts_duration")
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0),
        tempo: parsed.get("tempo").and_then(|v| v.as_f64()).unwrap_or(1.0),
    })
}

pub fn preview_segments_batch(
    items: &[serde_json::Value],
    backend: &str,
    voice: &str,
    tts_config: Option<&serde_json::Value>,
) -> Result<Vec<BatchPreviewItemResult>, String> {
    if items.is_empty() {
        return Ok(Vec::new());
    }
    let root = find_project_root()?;
    let python = find_python_executable(&root);
    let ffmpeg_dir = find_ffmpeg_dir(&root);
    let augmented_path = build_augmented_path(ffmpeg_dir.as_deref());

    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0);
    let batch_path = std::env::temp_dir().join(format!("khmer_dub_preview_batch_{stamp}.json"));
    let serialized = serde_json::to_string(items)
        .map_err(|e| format!("Failed to serialize preview batch: {e}"))?;
    std::fs::write(&batch_path, serialized)
        .map_err(|e| format!("Failed to write preview batch JSON: {e}"))?;

    let args = vec![
        "-u".to_string(),
        "-m".to_string(),
        "pipeline.preview_tts".to_string(),
        "--batch-json".to_string(),
        batch_path.to_string_lossy().into_owned(),
        "--backend".to_string(),
        backend.to_string(),
        "--voice".to_string(),
        voice.to_string(),
        "--json".to_string(),
    ];

    let mut cmd = python_command(&python);
    cmd.args(&args)
        .current_dir(&root)
        .env("PYTHONIOENCODING", "utf-8")
        .env("PYTHONUTF8", "1")
        .env("PYTHONPATH", &root)
        .env("PATH", &augmented_path);
    if let Some(tts_cfg) = tts_config {
        let serialized = serde_json::to_string(tts_cfg)
            .map_err(|e| format!("Failed to serialize TTS config: {e}"))?;
        cmd.env("KHMER_DUB_TTS_CONFIG", serialized);
    }
    #[cfg(target_os = "windows")]
    cmd.creation_flags(CREATE_NO_WINDOW);

    let out = cmd.output();
    let _ = std::fs::remove_file(&batch_path);
    let out = out.map_err(|e| format!("Failed to run batch preview ({python}): {e}"))?;

    if !out.status.success() {
        let err = String::from_utf8_lossy(&out.stderr).trim().to_string();
        return Err(if err.is_empty() {
            format!("Batch preview exited with status {}", out.status)
        } else {
            err
        });
    }

    let stdout = String::from_utf8_lossy(&out.stdout);
    let parsed: serde_json::Value = serde_json::from_str(stdout.trim())
        .map_err(|e| format!("Invalid batch preview JSON: {e}"))?;
    let arr = parsed
        .get("items")
        .and_then(|v| v.as_array())
        .cloned()
        .unwrap_or_default();

    Ok(arr
        .into_iter()
        .filter_map(|item| {
            Some(BatchPreviewItemResult {
                index: item.get("index")?.as_u64()? as usize,
                duration: item.get("duration").and_then(|v| v.as_f64()).unwrap_or(0.0),
                tempo: item.get("tempo").and_then(|v| v.as_f64()).unwrap_or(1.0),
                cached: item.get("cached").and_then(|v| v.as_bool()).unwrap_or(false),
            })
        })
        .collect())
}

pub fn preview_dub_mix(options: &MixPreviewOptions) -> Result<MixPreviewResult, String> {
    let root = find_project_root()?;
    let python = find_python_executable(&root);
    let ffmpeg_dir = find_ffmpeg_dir(&root);
    let augmented_path = build_augmented_path(ffmpeg_dir.as_deref());

    let tmp_dir = std::env::temp_dir();
    if let Ok(entries) = std::fs::read_dir(&tmp_dir) {
        for entry in entries.flatten() {
            if let Some(name) = entry.file_name().to_str() {
                if name.starts_with("khmer_dub_mix_preview_") && name.ends_with(".wav") {
                    let _ = std::fs::remove_file(entry.path());
                }
            }
        }
    }
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0);
    let out_wav = tmp_dir.join(format!("khmer_dub_mix_preview_{stamp}.wav"));

    let mut args = vec![
        "-u".to_string(),
        "-m".to_string(),
        "pipeline.preview_mix".to_string(),
        "--video".to_string(),
        options.video_path.clone(),
        "--translated-json".to_string(),
        options.translated_json.clone(),
        "-o".to_string(),
        out_wav.to_string_lossy().into_owned(),
        "--tts-backend".to_string(),
        options.tts_backend.clone(),
        "--voice".to_string(),
        options.voice.clone(),
        "--bg-volume".to_string(),
        format!("{:.2}", options.bg_volume),
        "--dub-volume".to_string(),
        format!("{:.2}", options.dub_volume),
        "--json".to_string(),
    ];
    if let Some(sv) = &options.speaker_voices {
        args.push("--speaker-voices".to_string());
        args.push(sv.to_string());
    }
    if options.duck {
        args.push("--duck".to_string());
    }
    if options.remove_vocals {
        args.push("--remove-vocals".to_string());
    }
    if options.normalize_dub {
        args.push("--normalize-dub".to_string());
    }
    if options.fit_gaps {
        args.push("--fit-gaps".to_string());
    } else {
        args.push("--no-fit-gaps".to_string());
    }
    if options.match_delivery {
        args.push("--match-delivery".to_string());
    } else {
        args.push("--no-match-delivery".to_string());
    }

    let mut cmd = python_command(&python);
    cmd.args(&args)
        .current_dir(&root)
        .env("PYTHONIOENCODING", "utf-8")
        .env("PYTHONUTF8", "1")
        .env("PYTHONPATH", &root)
        .env("PATH", &augmented_path);
    if let Some(tts_cfg) = &options.tts_config {
        let serialized = serde_json::to_string(tts_cfg)
            .map_err(|e| format!("Failed to serialize TTS config: {e}"))?;
        cmd.env("KHMER_DUB_TTS_CONFIG", serialized);
    }
    #[cfg(target_os = "windows")]
    cmd.creation_flags(CREATE_NO_WINDOW);

    let out = cmd
        .output()
        .map_err(|e| format!("Failed to render mix preview ({python}): {e}"))?;
    if !out.status.success() {
        let err = String::from_utf8_lossy(&out.stderr).trim().to_string();
        return Err(if err.is_empty() {
            format!("Mix preview exited with status {}", out.status)
        } else {
            err
        });
    }

    let stdout = String::from_utf8_lossy(&out.stdout);
    let parsed: serde_json::Value = serde_json::from_str(stdout.trim())
        .map_err(|e| format!("Invalid mix preview JSON: {e}"))?;

    Ok(MixPreviewResult {
        output_wav: parsed
            .get("output_wav")
            .and_then(|v| v.as_str())
            .map(str::to_string)
            .unwrap_or_else(|| out_wav.to_string_lossy().into_owned()),
        duration: parsed.get("duration").and_then(|v| v.as_f64()).unwrap_or(0.0),
        segment_count: parsed
            .get("segment_count")
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as u32,
        cache_hits: parsed
            .get("cache_hits")
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as u32,
        max_drift_sec: parsed
            .get("max_drift_sec")
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0),
        tts_backend: parsed
            .get("tts_backend")
            .and_then(|v| v.as_str())
            .map(str::to_string)
            .unwrap_or_else(|| options.tts_backend.clone()),
    })
}

pub fn retranslate_segments<F>(
    translated_json: &str,
    backend: &str,
    source_lang: Option<&str>,
    glossary: Option<&serde_json::Value>,
    llm_config: Option<&serde_json::Value>,
    indices: Option<&[usize]>,
    on_log: F,
) -> Result<RetranslateResult, String>
where
    F: Fn(String) + Send + Sync + Clone + 'static,
{
    let root = find_project_root()?;
    let python = find_python_executable(&root);
    let ffmpeg_dir = find_ffmpeg_dir(&root);
    let augmented_path = build_augmented_path(ffmpeg_dir.as_deref());

    let mut args = vec![
        "-u".to_string(),
        "-m".to_string(),
        "pipeline.retranslate".to_string(),
        "--translated-json".to_string(),
        translated_json.to_string(),
        "--backend".to_string(),
        backend.to_string(),
        "--json".to_string(),
    ];

    if let Some(lang) = source_lang
        .map(str::trim)
        .filter(|s| !s.is_empty() && *s != "auto")
    {
        args.push("--source-lang".to_string());
        args.push(lang.to_string());
    }
    if let Some(glossary_val) = glossary {
        let glossary_json = serde_json::to_string(glossary_val)
            .map_err(|e| format!("Failed to serialize glossary JSON: {e}"))?;
        args.push("--glossary".to_string());
        args.push(glossary_json);
    }
    if let Some(idxs) = indices.filter(|v| !v.is_empty()) {
        let joined = idxs
            .iter()
            .map(|i| i.to_string())
            .collect::<Vec<_>>()
            .join(",");
        args.push("--indices".to_string());
        args.push(joined);
    }

    let mut cmd = python_command(&python);
    cmd.args(&args)
        .current_dir(&root)
        .env("PYTHONIOENCODING", "utf-8")
        .env("PYTHONUTF8", "1")
        .env("PYTHONPATH", &root)
        .env("PATH", &augmented_path)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    if let Some(llm_cfg) = llm_config {
        let serialized = serde_json::to_string(llm_cfg)
            .map_err(|e| format!("Failed to serialize LLM config: {e}"))?;
        cmd.env("KHMER_DUB_LLM_CONFIG", serialized);
    }
    #[cfg(target_os = "windows")]
    cmd.creation_flags(CREATE_NO_WINDOW);

    let mut child = cmd
        .spawn()
        .map_err(|e| format!("Failed to run re-translate ({python}): {e}"))?;
    let stdout = child.stdout.take().ok_or("Failed to capture stdout")?;
    let stderr = child.stderr.take().ok_or("Failed to capture stderr")?;

    let err_log = on_log.clone();
    let stderr_handle = std::thread::spawn(move || -> Vec<String> {
        let mut lines = Vec::new();
        stream_pipe_lines(stderr, |line| {
            err_log(line.clone());
            lines.push(line);
        });
        lines
    });

    let mut parsed: Option<serde_json::Value> = None;
    for line in BufReader::new(stdout).lines().map_while(Result::ok) {
        if let Ok(val) = serde_json::from_str::<serde_json::Value>(&line) {
            parsed = Some(val);
        } else {
            on_log(line);
        }
    }

    let stderr_lines = stderr_handle.join().unwrap_or_default();
    let status = child
        .wait()
        .map_err(|e| format!("Failed waiting for re-translate process: {e}"))?;
    if !status.success() {
        let tail = stderr_lines
            .into_iter()
            .rev()
            .take(8)
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect::<Vec<_>>()
            .join("\n");
        return Err(if tail.is_empty() {
            format!("Re-translate exited with status {status}")
        } else {
            tail
        });
    }

    let parsed = parsed.ok_or_else(|| "Re-translate produced no JSON output".to_string())?;
    let segments: Vec<Segment> = parsed
        .get("segments")
        .and_then(|v| serde_json::from_value(v.clone()).ok())
        .unwrap_or_default();

    Ok(RetranslateResult {
        translated_json: parsed
            .get("translated_json")
            .and_then(|v| v.as_str())
            .map(str::to_string)
            .unwrap_or_else(|| translated_json.to_string()),
        backend: parsed
            .get("backend")
            .and_then(|v| v.as_str())
            .map(str::to_string)
            .unwrap_or_else(|| backend.to_string()),
        source_language: parsed
            .get("source_language")
            .and_then(|v| v.as_str())
            .unwrap_or("en")
            .to_string(),
        target_language: parsed
            .get("target_language")
            .and_then(|v| v.as_str())
            .unwrap_or("km")
            .to_string(),
        segments,
    })
}

fn normalize_sub_mode(sub_mode: &str) -> &'static str {
    match sub_mode.trim().to_ascii_lowercase().as_str() {
        "source" | "translate" => "source",
        "khmer" => "khmer",
        _ => "auto",
    }
}

fn run_import_sub_command(
    extra_args: Vec<String>,
    sub_mode: &str,
    translate_backend: &str,
    source_lang: Option<&str>,
    glossary: Option<&serde_json::Value>,
    llm_config: Option<&serde_json::Value>,
) -> Result<SubtitleImportResult, String> {
    let root = find_project_root()?;
    let python = find_python_executable(&root);
    let ffmpeg_dir = find_ffmpeg_dir(&root);
    let augmented_path = build_augmented_path(ffmpeg_dir.as_deref());
    let resolved_sub_mode = normalize_sub_mode(sub_mode);

    let mut args = vec![
        "-u".to_string(),
        "-m".to_string(),
        "pipeline.import_sub".to_string(),
        "--sub-mode".to_string(),
        resolved_sub_mode.to_string(),
        "--translate-backend".to_string(),
        translate_backend.to_string(),
        "--json".to_string(),
    ];
    args.extend(extra_args);

    if let Some(lang) = source_lang.filter(|s| !s.trim().is_empty() && *s != "auto") {
        args.push("--source-lang".to_string());
        args.push(lang.to_string());
    }
    if let Some(gloss) = glossary {
        let serialized = serde_json::to_string(gloss)
            .map_err(|e| format!("Failed to serialize glossary: {e}"))?;
        args.push("--glossary-json".to_string());
        args.push(serialized);
    }

    let mut cmd = python_command(&python);
    cmd.args(&args)
        .current_dir(&root)
        .env("PYTHONIOENCODING", "utf-8")
        .env("PYTHONUTF8", "1")
        .env("PYTHONPATH", &root)
        .env("PATH", &augmented_path);
    if let Some(llm_cfg) = llm_config {
        let serialized = serde_json::to_string(llm_cfg)
            .map_err(|e| format!("Failed to serialize LLM config: {e}"))?;
        cmd.env("KHMER_DUB_LLM_CONFIG", serialized);
    }
    #[cfg(target_os = "windows")]
    cmd.creation_flags(CREATE_NO_WINDOW);

    let out = cmd
        .output()
        .map_err(|e| format!("Failed to import subtitles ({python}): {e}"))?;
    if !out.status.success() {
        let err = String::from_utf8_lossy(&out.stderr).trim().to_string();
        return Err(if err.is_empty() {
            format!("Subtitle import exited with status {}", out.status)
        } else {
            err
        });
    }

    let stdout = String::from_utf8_lossy(&out.stdout);
    let parsed: serde_json::Value = serde_json::from_str(stdout.trim())
        .map_err(|e| format!("Invalid subtitle import JSON: {e}"))?;
    let segments: Vec<Segment> = parsed
        .get("segments")
        .and_then(|v| serde_json::from_value(v.clone()).ok())
        .unwrap_or_default();

    Ok(SubtitleImportResult {
        translated_json: parsed
            .get("translated_json")
            .and_then(|v| v.as_str())
            .unwrap_or_default()
            .to_string(),
        mode: parsed
            .get("mode")
            .and_then(|v| v.as_str())
            .unwrap_or(resolved_sub_mode)
            .to_string(),
        backend: parsed
            .get("backend")
            .and_then(|v| v.as_str())
            .unwrap_or(translate_backend)
            .to_string(),
        source_language: parsed
            .get("source_language")
            .and_then(|v| v.as_str())
            .unwrap_or("en")
            .to_string(),
        target_language: parsed
            .get("target_language")
            .and_then(|v| v.as_str())
            .unwrap_or("km")
            .to_string(),
        segments,
    })
}

pub fn probe_video_subtitles(video_path: &str) -> Result<Vec<EmbeddedSubtitleStream>, String> {
    let root = find_project_root()?;
    let python = find_python_executable(&root);
    let ffmpeg_dir = find_ffmpeg_dir(&root);
    let augmented_path = build_augmented_path(ffmpeg_dir.as_deref());

    let mut cmd = python_command(&python);
    cmd.args([
        "-u",
        "-m",
        "pipeline.import_sub",
        "--probe-video",
        video_path,
        "--json",
    ])
    .current_dir(&root)
    .env("PYTHONIOENCODING", "utf-8")
    .env("PYTHONUTF8", "1")
    .env("PYTHONPATH", &root)
    .env("PATH", &augmented_path);
    #[cfg(target_os = "windows")]
    cmd.creation_flags(CREATE_NO_WINDOW);

    let out = cmd
        .output()
        .map_err(|e| format!("Failed to probe subtitle tracks ({python}): {e}"))?;
    if !out.status.success() {
        return Ok(Vec::new());
    }
    let stdout = String::from_utf8_lossy(&out.stdout);
    let parsed: serde_json::Value = serde_json::from_str(stdout.trim()).unwrap_or_default();
    let streams = parsed
        .get("streams")
        .and_then(|v| v.as_array())
        .map(|items| {
            items
                .iter()
                .map(|item| EmbeddedSubtitleStream {
                    stream_index: item
                        .get("stream_index")
                        .and_then(|v| v.as_u64())
                        .unwrap_or(0) as usize,
                    codec_name: item
                        .get("codec_name")
                        .and_then(|v| v.as_str())
                        .unwrap_or("unknown")
                        .to_string(),
                    language: item
                        .get("language")
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .to_string(),
                    title: item
                        .get("title")
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .to_string(),
                    is_text: item.get("is_text").and_then(|v| v.as_bool()).unwrap_or(false),
                })
                .collect()
        })
        .unwrap_or_default();
    Ok(streams)
}

pub fn import_subtitle_file(
    subtitle_path: &str,
    video_path: Option<&str>,
    sub_mode: &str,
    translate_backend: &str,
    source_lang: Option<&str>,
    glossary: Option<&serde_json::Value>,
    llm_config: Option<&serde_json::Value>,
) -> Result<SubtitleImportResult, String> {
    let mut extra = vec!["--subtitle".to_string(), subtitle_path.to_string()];
    if let Some(vp) = video_path.filter(|s| !s.trim().is_empty()) {
        extra.push("--video".to_string());
        extra.push(vp.to_string());
    }
    run_import_sub_command(
        extra,
        sub_mode,
        translate_backend,
        source_lang,
        glossary,
        llm_config,
    )
}

pub fn extract_embedded_subtitle(
    video_path: &str,
    stream_index: usize,
    sub_mode: &str,
    translate_backend: &str,
    source_lang: Option<&str>,
    glossary: Option<&serde_json::Value>,
    llm_config: Option<&serde_json::Value>,
) -> Result<SubtitleImportResult, String> {
    let extra = vec![
        "--video".to_string(),
        video_path.to_string(),
        "--stream-index".to_string(),
        stream_index.to_string(),
    ];
    run_import_sub_command(
        extra,
        sub_mode,
        translate_backend,
        source_lang,
        glossary,
        llm_config,
    )
}

pub fn extract_waveform(media_path: &str, bins: usize) -> Result<WaveformResult, String> {
    let root = find_project_root()?;
    let python = find_python_executable(&root);
    let ffmpeg_dir = find_ffmpeg_dir(&root);
    let augmented_path = build_augmented_path(ffmpeg_dir.as_deref());
    let resolved_bins = bins.clamp(40, 1200);

    let args = vec![
        "-u".to_string(),
        "-m".to_string(),
        "pipeline.waveform".to_string(),
        media_path.to_string(),
        "--bins".to_string(),
        resolved_bins.to_string(),
        "--json".to_string(),
    ];

    let mut cmd = python_command(&python);
    cmd.args(&args)
        .current_dir(&root)
        .env("PYTHONIOENCODING", "utf-8")
        .env("PYTHONUTF8", "1")
        .env("PYTHONPATH", &root)
        .env("PATH", &augmented_path);
    #[cfg(target_os = "windows")]
    cmd.creation_flags(CREATE_NO_WINDOW);

    let out = cmd
        .output()
        .map_err(|e| format!("Failed to extract waveform ({python}): {e}"))?;
    if !out.status.success() {
        let err = String::from_utf8_lossy(&out.stderr).trim().to_string();
        return Err(if err.is_empty() {
            format!("Waveform extraction exited with status {}", out.status)
        } else {
            err
        });
    }

    let stdout = String::from_utf8_lossy(&out.stdout);
    let parsed: serde_json::Value = serde_json::from_str(stdout.trim())
        .map_err(|e| format!("Invalid waveform JSON: {e}"))?;
    let peaks = parsed
        .get("peaks")
        .and_then(|v| v.as_array())
        .map(|arr| arr.iter().filter_map(|n| n.as_f64()).collect())
        .unwrap_or_default();

    Ok(WaveformResult {
        media: parsed
            .get("media")
            .and_then(|v| v.as_str())
            .unwrap_or(media_path)
            .to_string(),
        duration: parsed
            .get("duration")
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0),
        bins: parsed
            .get("bins")
            .and_then(|v| v.as_u64())
            .map(|n| n as usize)
            .unwrap_or(resolved_bins),
        peaks,
    })
}

#[allow(dead_code)]
pub fn list_folder_videos(folder_path: &str) -> Result<Vec<FolderVideoItem>, String> {
    list_folder_videos_opts(folder_path, false)
}

pub fn list_folder_videos_opts(
    folder_path: &str,
    recursive: bool,
) -> Result<Vec<FolderVideoItem>, String> {
    let dir = Path::new(folder_path);
    if !dir.is_dir() {
        return Err(format!("Folder does not exist: '{folder_path}'"));
    }

    fn walk_dir(
        root: &Path,
        current: &Path,
        recursive: bool,
        depth: usize,
        out: &mut Vec<FolderVideoItem>,
    ) -> Result<(), String> {
        let entries = std::fs::read_dir(current)
            .map_err(|e| format!("Failed to read folder '{}': {e}", current.display()))?;
        for entry in entries.flatten() {
            let path = entry.path();
            let Ok(ft) = entry.file_type() else {
                continue;
            };
            if ft.is_symlink() {
                continue;
            }
            if ft.is_dir() {
                if recursive && depth < 8 {
                    let dir_name = entry.file_name().to_string_lossy().into_owned();
                    if !dir_name.starts_with('.')
                        && !dir_name.starts_with('@')
                        && dir_name != "__pycache__"
                    {
                        let _ = walk_dir(root, &path, true, depth + 1, out);
                    }
                }
                continue;
            }
            if !ft.is_file() || !crate::models::is_supported_video_path(&path) {
                continue;
            }
            let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("");
            if stem.ends_with("_dubbed_km") || stem.ends_with("_9x16_short") {
                continue;
            }
            let name = path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("")
                .to_string();
            let size_bytes = entry.metadata().map(|m| m.len()).unwrap_or(0);
            let relative_dir = path
                .parent()
                .and_then(|p| p.strip_prefix(root).ok())
                .map(|rel| rel.to_string_lossy().replace('\\', "/"))
                .filter(|s| !s.is_empty());
            let path_str = path.to_string_lossy().into_owned();
            let sidecar_subtitle = crate::models::find_sidecar_subtitle(&path_str);
            out.push(FolderVideoItem {
                path: path_str,
                name,
                size_bytes,
                relative_dir,
                sidecar_subtitle,
            });
        }
        Ok(())
    }

    let mut videos = Vec::new();
    walk_dir(dir, dir, recursive, 0, &mut videos)?;

    videos.sort_by(|a, b| {
        crate::models::compare_episode_names(
            a.relative_dir.as_deref().unwrap_or(""),
            b.relative_dir.as_deref().unwrap_or(""),
        )
        .then_with(|| crate::models::compare_episode_names(&a.name, &b.name))
    });
    Ok(videos)
}

pub fn check_for_updates() -> Result<UpdateInfo, String> {
    let root = find_project_root()?;
    let python = find_python_executable(&root);
    let ffmpeg_dir = find_ffmpeg_dir(&root);
    let augmented_path = build_augmented_path(ffmpeg_dir.as_deref());
    let current_ver = env!("CARGO_PKG_VERSION").to_string();

    let mut cmd = python_command(&python);
    cmd.args([
        "-u",
        "-m",
        "pipeline.updater",
        "check",
        "--current-version",
        &current_ver,
        "--platform",
        crate::backend::current_platform_tag(),
        "--json",
    ])
    .current_dir(&root)
    .env("PYTHONIOENCODING", "utf-8")
    .env("PYTHONUTF8", "1")
    .env("PYTHONPATH", &root)
    .env("PATH", &augmented_path);
    #[cfg(target_os = "windows")]
    cmd.creation_flags(CREATE_NO_WINDOW);

    let out = cmd
        .output()
        .map_err(|e| format!("Failed to run update check ({python}): {e}"))?;
    if !out.status.success() {
        let err = String::from_utf8_lossy(&out.stderr).trim().to_string();
        return Err(if err.is_empty() {
            format!("Update check exited with status {}", out.status)
        } else {
            err
        });
    }

    let stdout = String::from_utf8_lossy(&out.stdout);
    let parsed: serde_json::Value = serde_json::from_str(stdout.trim())
        .map_err(|e| format!("Invalid update check JSON: {e}"))?;

    Ok(UpdateInfo {
        update_available: parsed
            .get("update_available")
            .and_then(|v| v.as_bool())
            .unwrap_or(false),
        current_version: parsed
            .get("current_version")
            .and_then(|v| v.as_str())
            .map(str::to_string)
            .unwrap_or(current_ver),
        latest_version: parsed
            .get("latest_version")
            .and_then(|v| v.as_str())
            .unwrap_or_default()
            .to_string(),
        tag_name: parsed
            .get("tag_name")
            .and_then(|v| v.as_str())
            .unwrap_or_default()
            .to_string(),
        release_url: parsed
            .get("release_url")
            .and_then(|v| v.as_str())
            .unwrap_or_default()
            .to_string(),
        download_url: parsed
            .get("download_url")
            .and_then(|v| v.as_str())
            .unwrap_or_default()
            .to_string(),
        asset_name: parsed
            .get("asset_name")
            .and_then(|v| v.as_str())
            .unwrap_or_default()
            .to_string(),
        asset_size: parsed
            .get("asset_size")
            .and_then(|v| v.as_u64())
            .unwrap_or(0),
        notes: parsed
            .get("notes")
            .and_then(|v| v.as_str())
            .unwrap_or_default()
            .to_string(),
    })
}

pub fn apply_app_update_with_progress<F>(
    download_url: &str,
    asset_name: &str,
    on_progress: F,
) -> Result<String, String>
where
    F: Fn(UpdateProgress) + Send + 'static,
{
    let root = find_project_root()?;
    let python = find_python_executable(&root);
    let ffmpeg_dir = find_ffmpeg_dir(&root);
    let augmented_path = build_augmented_path(ffmpeg_dir.as_deref());
    let root_str = root.to_string_lossy().into_owned();

    let mut args = vec![
        "-u",
        "-m",
        "pipeline.updater",
        "apply",
        "--url",
        download_url,
        "--install-dir",
        &root_str,
        "--json",
        "--progress-json",
    ];
    if !asset_name.trim().is_empty() {
        args.push("--filename");
        args.push(asset_name);
    }

    let mut cmd = python_command(&python);
    cmd.args(&args)
        .current_dir(&root)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .env("PYTHONIOENCODING", "utf-8")
        .env("PYTHONUTF8", "1")
        .env("PYTHONPATH", &root)
        .env("PATH", &augmented_path);
    #[cfg(target_os = "windows")]
    cmd.creation_flags(CREATE_NO_WINDOW);

    let mut child = cmd
        .spawn()
        .map_err(|e| format!("Failed to run updater ({python}): {e}"))?;

    let stderr = child.stderr.take();
    let err_handle = std::thread::spawn(move || -> Vec<String> {
        let mut errors = Vec::new();
        if let Some(stream) = stderr {
            for line in BufReader::new(stream).lines().map_while(Result::ok) {
                if let Some(json_str) = line.trim().strip_prefix("PROGRESS_JSON:") {
                    if let Ok(v) = serde_json::from_str::<serde_json::Value>(json_str) {
                        on_progress(UpdateProgress {
                            stage: v
                                .get("stage")
                                .and_then(|x| x.as_str())
                                .unwrap_or("download")
                                .to_string(),
                            downloaded: v.get("downloaded").and_then(|x| x.as_u64()).unwrap_or(0),
                            total: v.get("total").and_then(|x| x.as_u64()).unwrap_or(0),
                            percent: v.get("percent").and_then(|x| x.as_f64()).unwrap_or(0.0) as f32,
                            speed_bps: v.get("speed_bps").and_then(|x| x.as_u64()).unwrap_or(0),
                            message: v
                                .get("message")
                                .and_then(|x| x.as_str())
                                .unwrap_or_default()
                                .to_string(),
                        });
                        continue;
                    }
                }
                if !line.trim().is_empty() {
                    errors.push(line);
                }
            }
        }
        errors
    });

    let mut stdout_buf = String::new();
    if let Some(mut out_stream) = child.stdout.take() {
        let _ = std::io::Read::read_to_string(&mut out_stream, &mut stdout_buf);
    }

    let status = child
        .wait()
        .map_err(|e| format!("Failed waiting for updater ({python}): {e}"))?;
    let err_lines = err_handle.join().unwrap_or_default();

    if !status.success() {
        let err = err_lines.join("\n").trim().to_string();
        return Err(if err.is_empty() {
            format!("Updater exited with status {}", status)
        } else {
            err
        });
    }

    let parsed: serde_json::Value = serde_json::from_str(stdout_buf.trim())
        .map_err(|e| format!("Invalid update apply JSON: {e}"))?;
    let exe = parsed
        .get("executable")
        .and_then(|v| v.as_str())
        .map(str::to_string)
        .ok_or_else(|| "Updater did not return updated executable path".to_string())?;
    Ok(exe)
}

#[allow(dead_code)]
pub fn apply_app_update(download_url: &str, asset_name: &str) -> Result<String, String> {
    apply_app_update_with_progress(download_url, asset_name, |_| {})
}

pub fn relaunch_application(executable_path: &str) -> Result<(), String> {
    let mut cmd = Command::new(executable_path);
    if let Some(parent) = Path::new(executable_path).parent() {
        cmd.current_dir(parent);
    }
    cmd.spawn()
        .map_err(|e| format!("Failed to relaunch updated app ({executable_path}): {e}"))?;
    Ok(())
}

pub fn open_folder_in_file_manager(dir_path: &str) -> Result<(), String> {
    let target = Path::new(dir_path);
    let dir = if target.is_dir() {
        target
    } else {
        target.parent().unwrap_or(target)
    };
    if !dir.exists() {
        let _ = std::fs::create_dir_all(dir);
    }
    #[cfg(target_os = "windows")]
    {
        Command::new("explorer")
            .arg(dir)
            .spawn()
            .map_err(|e| format!("Failed to open Explorer: {e}"))?;
        return Ok(());
    }
    #[cfg(target_os = "macos")]
    {
        Command::new("open")
            .arg(dir)
            .spawn()
            .map_err(|e| format!("Failed to open Finder: {e}"))?;
        return Ok(());
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        Command::new("xdg-open")
            .arg(dir)
            .spawn()
            .map_err(|e| format!("Failed to open file manager: {e}"))?;
        Ok(())
    }
}

pub fn reveal_in_file_manager(path: &str) -> Result<(), String> {
    let target = Path::new(path);
    #[cfg(target_os = "windows")]
    {
        Command::new("explorer")
            .arg(format!("/select,{path}"))
            .spawn()
            .map_err(|e| format!("Failed to open Explorer: {e}"))?;
        return Ok(());
    }
    #[cfg(target_os = "macos")]
    {
        Command::new("open")
            .args(["-R", path])
            .spawn()
            .map_err(|e| format!("Failed to open Finder: {e}"))?;
        return Ok(());
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        let dir = if target.is_dir() {
            target
        } else {
            target.parent().unwrap_or(target)
        };
        Command::new("xdg-open")
            .arg(dir)
            .spawn()
            .map_err(|e| format!("Failed to open file manager: {e}"))?;
        Ok(())
    }
}

pub fn test_llm_provider(llm_config: &serde_json::Value) -> Result<(u64, String), String> {
    let root = find_project_root()?;
    let python = find_python_executable(&root);
    let serialized = serde_json::to_string(llm_config)
        .map_err(|e| format!("Failed to serialize LLM config: {e}"))?;

    let mut cmd = python_command(&python);
    cmd.args(["-u", "-m", "pipeline.translate", "--test-llm"])
        .current_dir(&root)
        .env("PYTHONIOENCODING", "utf-8")
        .env("PYTHONUTF8", "1")
        .env("PYTHONPATH", &root)
        .env("KHMER_DUB_LLM_CONFIG", serialized);
    #[cfg(target_os = "windows")]
    cmd.creation_flags(CREATE_NO_WINDOW);

    let out = cmd
        .output()
        .map_err(|e| format!("Failed to run provider test ({python}): {e}"))?;
    let stdout = String::from_utf8_lossy(&out.stdout).trim().to_string();
    if let Ok(parsed) = serde_json::from_str::<serde_json::Value>(&stdout) {
        if parsed.get("ok").and_then(|v| v.as_bool()) == Some(true) {
            let ms = parsed
                .get("latency_ms")
                .and_then(|v| v.as_u64())
                .unwrap_or(0);
            let sample = parsed
                .get("sample")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            return Ok((ms, sample));
        }
        if let Some(err) = parsed.get("error").and_then(|v| v.as_str()) {
            return Err(err.to_string());
        }
    }
    let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
    Err(if !stderr.is_empty() {
        stderr
    } else if !stdout.is_empty() {
        stdout
    } else {
        format!("Provider check exited with {}", out.status)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builds_expected_pipeline_cli_args() {
        let opts = DubbingOptions {
            video_path: "/tmp/in.mp4".into(),
            output_path: Some("/tmp/out.mp4".into()),
            mode: Some("prepare".into()),
            translated_json_path: None,
            subtitle_input: Some("/tmp/in.srt".into()),
            asr_backend: "local".into(),
            asr_model: "base".into(),
            asr_base_url: None,
            asr_config: None,
            source_lang: Some("zh".into()),
            diarize: true,
            num_speakers: Some(2),
            translate_backend: "nllb".into(),
            glossary: None,
            llm_config: None,
            tts_backend: "edge".into(),
            tts_config: None,
            voice: "km-KH-SreymomNeural".into(),
            speaker_voices: None,
            bg_volume: 0.15,
            duck: true,
            remove_vocals: false,
            dub_volume: 1.2,
            normalize_dub: true,
            subtitle_format: Some("srt".into()),
            dual_subtitles: true,
            burn_subtitles: true,
            subtitle_font_size: 24,
            subtitle_margin_v: 36,
            subtitle_box: false,
            subtitle_position: "bottom".into(),
            subtitle_style: Some("capcut".into()),
            subtitle_config: None,
            soft_subtitles: true,
            blur_region: None,
            fit_gaps: true,
            match_delivery: true,
            no_asr_cache: true,
        };
        let args = build_pipeline_args(&opts);
        assert!(args.contains(&"pipeline.run_all".to_string()));
        assert!(args.contains(&"--diarize".to_string()));
        assert!(args.contains(&"--duck".to_string()));
        assert!(args.contains(&"--normalize-dub".to_string()));
        assert!(args.contains(&"--burn-subtitles".to_string()));
        assert!(args.contains(&"--soft-subtitles".to_string()));
        assert!(args.contains(&"capcut".to_string()));
        assert!(args.contains(&"--subtitle-input".to_string()));
        assert!(args.contains(&"/tmp/in.srt".to_string()));
        assert!(args.contains(&"--no-asr-cache".to_string()));
    }

    #[test]
    fn scans_folder_recursively_with_sidecars_and_extra_formats() {
        let tmp = std::env::temp_dir().join(format!(
            "khmer_dub_scan_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        let s1 = tmp.join("Season 1");
        let s2 = tmp.join("Season 2");
        std::fs::create_dir_all(&s1).unwrap();
        std::fs::create_dir_all(&s2).unwrap();

        std::fs::write(tmp.join("EP00.ts"), b"v").unwrap();
        std::fs::write(s1.join("EP02.mp4"), b"v").unwrap();
        std::fs::write(s1.join("EP02.srt"), b"1\n").unwrap();
        std::fs::write(s1.join("EP02_dubbed_km.mp4"), b"v").unwrap();
        std::fs::write(s2.join("EP01.m4v"), b"v").unwrap();

        let top_only = list_folder_videos_opts(&tmp.to_string_lossy(), false).unwrap();
        assert_eq!(top_only.len(), 1);
        assert_eq!(top_only[0].name, "EP00.ts");
        assert!(top_only[0].relative_dir.is_none());

        let rec = list_folder_videos_opts(&tmp.to_string_lossy(), true).unwrap();
        assert_eq!(rec.len(), 3);
        assert_eq!(rec[0].name, "EP00.ts");
        assert_eq!(rec[1].name, "EP02.mp4");
        assert_eq!(rec[1].relative_dir.as_deref(), Some("Season 1"));
        assert!(rec[1].sidecar_subtitle.as_deref().is_some_and(|s| s.ends_with("EP02.srt")));
        assert_eq!(rec[2].name, "EP01.m4v");
        assert_eq!(rec[2].relative_dir.as_deref(), Some("Season 2"));

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
