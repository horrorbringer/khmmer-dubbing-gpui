use serde::{Deserialize, Serialize};
use std::collections::HashMap;

use crate::models::segment::Segment;

#[allow(dead_code)]
#[derive(Debug, Clone, Copy)]
pub struct StageDef {
    pub step: u32,
    pub id: &'static str,
    pub name: &'static str,
}

pub const STAGES: [StageDef; 4] = [
    StageDef {
        step: 1,
        id: "m1",
        name: "Transcribe",
    },
    StageDef {
        step: 2,
        id: "m2",
        name: "Translate",
    },
    StageDef {
        step: 3,
        id: "m3",
        name: "Khmer TTS",
    },
    StageDef {
        step: 4,
        id: "m4",
        name: "Merge",
    },
];

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DubbingOptions {
    pub video_path: String,
    pub output_path: Option<String>,
    pub mode: Option<String>,
    pub translated_json_path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub subtitle_input: Option<String>,
    pub asr_backend: String,
    pub asr_model: String,
    pub asr_base_url: Option<String>,
    pub asr_config: Option<serde_json::Value>,
    pub source_lang: Option<String>,
    pub diarize: bool,
    pub num_speakers: Option<u32>,
    pub translate_backend: String,
    pub glossary: Option<serde_json::Value>,
    pub llm_config: Option<serde_json::Value>,
    pub tts_backend: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tts_config: Option<serde_json::Value>,
    pub voice: String,
    pub speaker_voices: Option<serde_json::Value>,
    pub bg_volume: f64,
    pub duck: bool,
    pub remove_vocals: bool,
    pub dub_volume: f64,
    pub normalize_dub: bool,
    pub subtitle_format: Option<String>,
    pub dual_subtitles: bool,
    pub burn_subtitles: bool,
    pub subtitle_font_size: u32,
    pub subtitle_margin_v: u32,
    pub subtitle_box: bool,
    pub subtitle_position: String,
    pub subtitle_style: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub subtitle_config: Option<serde_json::Value>,
    #[serde(default)]
    pub soft_subtitles: bool,
    pub blur_region: Option<serde_json::Value>,
    pub fit_gaps: bool,
    #[serde(default = "default_true")]
    pub match_delivery: bool,
    #[serde(default)]
    pub no_asr_cache: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MixPreviewOptions {
    pub video_path: String,
    pub translated_json: String,
    pub tts_backend: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tts_config: Option<serde_json::Value>,
    pub voice: String,
    pub speaker_voices: Option<serde_json::Value>,
    pub bg_volume: f64,
    pub duck: bool,
    pub remove_vocals: bool,
    pub dub_volume: f64,
    pub normalize_dub: bool,
    pub fit_gaps: bool,
    #[serde(default = "default_true")]
    pub match_delivery: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RenderQcCheck {
    pub id: String,
    pub label: String,
    pub status: String,
    pub detail: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RenderQc {
    pub status: String,
    pub summary: String,
    #[serde(default)]
    pub checks: Vec<RenderQcCheck>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PipelineResult {
    pub output_video: Option<String>,
    pub translated_json: Option<String>,
    pub subtitles_path: Option<String>,
    pub segments: Option<Vec<Segment>>,
    pub speaker_genders: Option<HashMap<String, String>>,
    pub speaker_pitches: Option<HashMap<String, f64>>,
    pub qc: Option<RenderQc>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PreviewResult {
    pub wav_path: String,
    pub duration: f64,
    pub tempo: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BatchPreviewItemResult {
    pub index: usize,
    pub duration: f64,
    pub tempo: f64,
    pub cached: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RetranslateResult {
    pub translated_json: String,
    pub backend: String,
    pub source_language: String,
    pub target_language: String,
    pub segments: Vec<Segment>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct EmbeddedSubtitleStream {
    pub stream_index: usize,
    pub codec_name: String,
    pub language: String,
    pub title: String,
    pub is_text: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SubtitleImportResult {
    pub translated_json: String,
    pub mode: String,
    pub backend: String,
    pub source_language: String,
    pub target_language: String,
    pub segments: Vec<Segment>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct WaveformResult {
    pub media: String,
    pub duration: f64,
    pub bins: usize,
    pub peaks: Vec<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MixPreviewResult {
    pub output_wav: String,
    pub duration: f64,
    pub segment_count: u32,
    pub cache_hits: u32,
    pub max_drift_sec: f64,
    pub tts_backend: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CutVideoResult {
    pub output_video: String,
    pub output_json: Option<String>,
    pub segments: Option<Vec<Segment>>,
    pub kept_duration: f64,
    pub removed_duration: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct UpdateInfo {
    pub update_available: bool,
    pub current_version: String,
    pub latest_version: String,
    pub tag_name: String,
    pub release_url: String,
    pub download_url: String,
    pub asset_name: String,
    pub asset_size: u64,
    pub notes: String,
}

#[derive(Debug, Clone, Default)]
pub struct UpdateProgress {
    pub stage: String,
    pub downloaded: u64,
    pub total: u64,
    pub percent: f32,
    pub speed_bps: u64,
    pub message: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ReleaseNoteLine {
    Heading(String),
    Bullet(String),
    Text(String),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StagePayload {
    pub step: u32,
    pub total: u32,
    pub id: String,
    pub label: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct EnvStatus {
    pub python_ok: bool,
    pub python_found: bool,
    pub python_path: String,
    pub runtime_mode: String,
    pub ffmpeg_ok: bool,
    pub ffprobe_ok: bool,
    pub pipeline_ok: bool,
    pub project_root: String,
    pub missing_packages: Vec<String>,
    pub setup_hint: String,
    pub gpu_name: String,
    pub cuda_ok: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SetupEvent {
    pub step: String,
    pub message: String,
    pub done: bool,
    pub ok: bool,
}

#[derive(Debug, Clone)]
pub enum PipelineEvent {
    Log(String),
    Stage(StagePayload),
}

/// Return true if a stderr line looks like a `tqdm` progress-bar tick.
pub fn is_tqdm_progress_line(raw: &str) -> bool {
    raw.contains("%|")
        || raw.contains("s/it]")
        || raw.contains("it/s]")
        || raw.chars().any(|c| ('\u{2588}'..='\u{258F}').contains(&c))
}

/// Strip carriage-return history, ANSI escapes, and tqdm block-bar glyphs so a log
/// line is always a clean, compact single-line string safe to render in the UI.
pub fn sanitize_pipeline_log_line(raw: &str) -> String {
    let last_segment = raw
        .rsplit('\r')
        .find(|seg| !seg.trim().is_empty())
        .unwrap_or(raw);

    // Strip ANSI escape sequences (ESC [ ... letter) and Unicode block progress glyphs
    let mut cleaned = String::with_capacity(last_segment.len().min(256));
    let mut chars = last_segment.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch == '\x1b' {
            if chars.peek() == Some(&'[') {
                chars.next();
                for esc in chars.by_ref() {
                    if esc.is_ascii_alphabetic() {
                        break;
                    }
                }
            }
            continue;
        }
        if ('\u{2588}'..='\u{258F}').contains(&ch) || ch == '|' {
            cleaned.push(' ');
            continue;
        }
        if ch == '\n' || ch == '\r' || ch == '\t' {
            cleaned.push(' ');
            continue;
        }
        cleaned.push(ch);
    }

    let collapsed = cleaned.split_whitespace().collect::<Vec<_>>().join(" ");
    if collapsed.chars().count() > 160 {
        let truncated: String = collapsed.chars().take(157).collect();
        format!("{truncated}…")
    } else {
        collapsed
    }
}

pub fn parse_realtime_pipeline_log(log_line: &str) -> (Option<String>, Option<f64>) {
    let sanitized = sanitize_pipeline_log_line(log_line);
    let line = sanitized.trim();
    if line.is_empty() {
        return (None, None);
    }

    // Strip leading "[1/4] " stage banner if present
    let without_stage = if line.starts_with('[') && line.len() >= 6 && line.as_bytes()[2] == b'/' && line.as_bytes()[4] == b']' {
        line[5..].trim_start()
    } else {
        line
    };

    // Extract first "done/total" ratio if present
    let mut sub_fraction: Option<f64> = None;
    let mut counter_text = String::new();
    for token in without_stage.split_whitespace() {
        let clean = token.trim_matches(|c: char| !c.is_ascii_digit() && c != '/');
        if let Some((a, b)) = clean.split_once('/') {
            if let (Ok(done), Ok(total)) = (a.parse::<u64>(), b.parse::<u64>()) {
                if total > 0 && done <= total {
                    sub_fraction = Some(done as f64 / total as f64);
                    counter_text = format!("{done}/{total}");
                    break;
                }
            }
        }
    }

    // Also parse explicit percentage (e.g. tqdm "89% 142/161 [21:37<03:12, 10.12s/it]")
    if sub_fraction.is_none() {
        for token in without_stage.split_whitespace() {
            if let Some(num) = token.strip_suffix('%') {
                if let Ok(pct) = num.parse::<u64>() {
                    if pct <= 100 {
                        sub_fraction = Some(pct as f64 / 100.0);
                        break;
                    }
                }
            }
        }
    }

    let low = without_stage.to_ascii_lowercase();
    if is_tqdm_progress_line(log_line) {
        let pct_suffix = sub_fraction
            .map(|f| format!(" ({}%)", (f * 100.0).round() as u32))
            .unwrap_or_default();
        if !counter_text.is_empty() {
            return (
                Some(format!("Processing {counter_text}{pct_suffix}…")),
                sub_fraction,
            );
        }
        if sub_fraction.is_some() {
            return (Some(format!("Processing{pct_suffix}…")), sub_fraction);
        }
    }
    if low.contains("isolating clean vocals") || low.contains("audio_separator") {
        return (Some("Isolating vocals…".into()), Some(sub_fraction.unwrap_or(0.25)));
    }
    if low.contains("speaker diarization") || low.contains("gender-aware refinement") {
        return (
            Some("Detecting speakers & gender…".into()),
            Some(sub_fraction.unwrap_or(0.8)),
        );
    }
    if low.contains("loading whisper") || (low.contains("starting") && low.contains("transcription")) {
        return (
            Some("Transcribing speech…".into()),
            Some(sub_fraction.unwrap_or(0.45)),
        );
    }
    if low.contains("translat") || low.contains("re-translat") || low.contains("batch") {
        let label = if counter_text.is_empty() {
            "Translating to Khmer…".to_string()
        } else {
            format!("Translating {counter_text}…")
        };
        return (Some(label), sub_fraction);
    }
    if low.contains("synthesiz") || low.contains("edge") || low.contains("tts") {
        let label = if counter_text.is_empty() {
            "Generating Khmer voice…".to_string()
        } else {
            format!("Voicing {counter_text}…")
        };
        return (Some(label), sub_fraction);
    }
    if low.contains("merg") || low.contains("mux") || low.contains("burning") {
        return (
            Some("Muxing video & audio…".into()),
            Some(sub_fraction.unwrap_or(0.65)),
        );
    }
    if !counter_text.is_empty() {
        return (Some(format!("Progress {counter_text}")), sub_fraction);
    }
    (None, None)
}

pub fn compute_pipeline_progress_pct(
    current_step: u32,
    total_steps: u32,
    sub_fraction: Option<f64>,
) -> u32 {
    let safe_total = total_steps.max(1) as f64;
    if current_step == 0 {
        return 10;
    }
    let completed = (current_step - 1).min(total_steps.saturating_sub(1)) as f64;
    let within = sub_fraction
        .filter(|v| v.is_finite())
        .map(|v| v.clamp(0.08, 0.95))
        .unwrap_or(0.35);
    let pct = (((completed + within) / safe_total) * 100.0).round() as u32;
    pct.clamp(8, 97)
}

pub fn format_update_bytes(bytes: u64) -> String {
    if bytes == 0 {
        return "0 B".into();
    }
    if bytes >= 1024 * 1024 * 1024 {
        return format!("{:.2} GB", bytes as f64 / (1024.0 * 1024.0 * 1024.0));
    }
    if bytes >= 1024 * 1024 {
        return format!("{:.1} MB", bytes as f64 / (1024.0 * 1024.0));
    }
    if bytes >= 1024 {
        return format!("{} KB", (bytes as f64 / 1024.0).round() as u64);
    }
    format!("{bytes} B")
}

pub fn format_speed_bps(bps: u64) -> String {
    if bps == 0 {
        return String::new();
    }
    format!("{}/s", format_update_bytes(bps))
}

/// Convert raw GitHub release markdown notes into clean headings, bullets, and text lines.
pub fn parse_release_notes_lines(raw: &str) -> Vec<ReleaseNoteLine> {
    let mut out = Vec::new();
    for raw_line in raw.lines() {
        let trimmed = raw_line.trim();
        if trimmed.is_empty()
            || trimmed.starts_with("<!--")
            || trimmed.starts_with("---")
            || trimmed.starts_with("***")
        {
            continue;
        }
        let strip_md = |s: &str| -> String {
            s.replace("**", "")
                .replace("__", "")
                .replace('`', "")
                .trim()
                .to_string()
        };
        if let Some(rest) = trimmed.strip_prefix("### ")
            .or_else(|| trimmed.strip_prefix("## "))
            .or_else(|| trimmed.strip_prefix("# "))
        {
            let clean = strip_md(rest);
            if !clean.is_empty() {
                out.push(ReleaseNoteLine::Heading(clean));
            }
        } else if let Some(rest) = trimmed
            .strip_prefix("- ")
            .or_else(|| trimmed.strip_prefix("* "))
            .or_else(|| trimmed.strip_prefix("• "))
        {
            let clean = strip_md(rest);
            if !clean.is_empty() {
                out.push(ReleaseNoteLine::Bullet(clean));
            }
        } else {
            let clean = strip_md(trimmed);
            if !clean.is_empty() {
                out.push(ReleaseNoteLine::Text(clean));
            }
        }
    }
    out
}

pub fn should_prompt_update_modal(info: Option<&UpdateInfo>, skipped_version: &str) -> bool {
    let Some(info) = info else { return false };
    if !info.update_available {
        return false;
    }
    let latest = info.latest_version.trim().trim_start_matches(['v', 'V']);
    let skipped = skipped_version.trim().trim_start_matches(['v', 'V']);
    !latest.is_empty() && latest != skipped
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_realtime_pipeline_logs() {
        let (detail, frac) = parse_realtime_pipeline_log("[3/4] Synthesizing TTS 4/10 segments");
        assert_eq!(detail.as_deref(), Some("Voicing 4/10…"));
        assert!((frac.unwrap() - 0.4).abs() < 1e-6);
        assert_eq!(compute_pipeline_progress_pct(3, 4, frac), 60);

        let tqdm_spam = "  7%|██        | 10/161 [01:00<18:20, 7.28s/it]\r 89%|████████▉ | 142/161 [21:37<03:12, 10.12s/it]";
        let clean = sanitize_pipeline_log_line(tqdm_spam);
        assert!(!clean.contains('█'));
        assert!(clean.contains("142/161"));
        assert!(!clean.contains("10/161"));
        let (td, tf) = parse_realtime_pipeline_log(tqdm_spam);
        assert_eq!(td.as_deref(), Some("Processing 142/161 (88%)…"));
        assert!((tf.unwrap() - (142.0 / 161.0)).abs() < 1e-3);
    }

    #[test]
    fn parses_release_notes_and_formats_speed() {
        assert_eq!(format_speed_bps(0), "");
        assert_eq!(format_speed_bps(5 * 1024 * 1024), "5.0 MB/s");
        let lines = parse_release_notes_lines(
            "## What's Changed\n- **Cleaner voice** with `48 kHz` AAC\n<!-- hidden -->\nEnjoy!",
        );
        assert_eq!(
            lines,
            vec![
                ReleaseNoteLine::Heading("What's Changed".into()),
                ReleaseNoteLine::Bullet("Cleaner voice with 48 kHz AAC".into()),
                ReleaseNoteLine::Text("Enjoy!".into()),
            ]
        );
    }
}

fn default_true() -> bool {
    true
}
