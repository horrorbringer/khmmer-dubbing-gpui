use serde::{Deserialize, Serialize};
use std::cmp::Ordering;
use std::path::Path;

use crate::models::segment::get_base_name;

pub const SUPPORTED_VIDEO_EXTENSIONS: &[&str] =
    &["mp4", "mov", "mkv", "avi", "webm", "m4v", "ts", "flv", "wmv"];

pub fn is_supported_video_path(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .map(|e| e.to_ascii_lowercase())
        .is_some_and(|ext| SUPPORTED_VIDEO_EXTENSIONS.contains(&ext.as_str()))
}

fn default_true_bool() -> bool {
    true
}

fn default_batch_mode() -> String {
    "full".to_string()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct FolderVideoItem {
    pub path: String,
    pub name: String,
    pub size_bytes: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub relative_dir: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sidecar_subtitle: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum BatchItemStatus {
    Pending,
    Running,
    Done,
    Skipped,
    Error,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BatchFilter {
    #[default]
    All,
    Pending,
    Done,
    Failed,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BatchQueueItem {
    pub id: String,
    pub video_path: String,
    pub output_path: String,
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub relative_dir: Option<String>,
    pub size_bytes: Option<u64>,
    pub status: BatchItemStatus,
    #[serde(default = "default_true_bool")]
    pub enabled: bool,
    pub error: Option<String>,
    pub translated_json: Option<String>,
    pub subtitles_path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sidecar_subtitle: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub elapsed_secs: Option<u64>,
    #[serde(skip)]
    pub current_step: u32,
    #[serde(skip)]
    pub stage_label: Option<String>,
    #[serde(skip)]
    pub stage_detail: Option<String>,
    #[serde(skip)]
    pub sub_fraction: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BatchQueueState {
    #[serde(default)]
    pub items: Vec<BatchQueueItem>,
    #[serde(default = "default_batch_mode")]
    pub mode: String,
    #[serde(default)]
    pub output_dir: String,
    #[serde(default)]
    pub include_subfolders: bool,
    #[serde(default = "default_true_bool")]
    pub skip_existing: bool,
    #[serde(default = "default_true_bool")]
    pub use_sidecar_subtitles: bool,
    #[serde(default = "default_true_bool")]
    pub auto_retry: bool,
    #[serde(default = "default_true_bool")]
    pub per_episode_auto_voices: bool,
}

impl Default for BatchQueueState {
    fn default() -> Self {
        Self {
            items: Vec::new(),
            mode: default_batch_mode(),
            output_dir: String::new(),
            include_subfolders: false,
            skip_existing: true,
            use_sidecar_subtitles: true,
            auto_retry: true,
            per_episode_auto_voices: true,
        }
    }
}

/// Natural numeric-aware case-insensitive episode comparison (e.g. Ep2 < Ep10).
pub fn compare_episode_names(a: &str, b: &str) -> Ordering {
    let mut ai = a.chars().peekable();
    let mut bi = b.chars().peekable();

    loop {
        match (ai.peek(), bi.peek()) {
            (None, None) => return Ordering::Equal,
            (None, Some(_)) => return Ordering::Less,
            (Some(_), None) => return Ordering::Greater,
            (Some(&ac), Some(&bc)) if ac.is_ascii_digit() && bc.is_ascii_digit() => {
                let mut an = String::new();
                while let Some(&c) = ai.peek() {
                    if c.is_ascii_digit() {
                        an.push(c);
                        ai.next();
                    } else {
                        break;
                    }
                }
                let mut bn = String::new();
                while let Some(&c) = bi.peek() {
                    if c.is_ascii_digit() {
                        bn.push(c);
                        bi.next();
                    } else {
                        break;
                    }
                }
                let av: u128 = an.parse().unwrap_or(0);
                let bv: u128 = bn.parse().unwrap_or(0);
                match av.cmp(&bv) {
                    Ordering::Equal => continue,
                    non_eq => return non_eq,
                }
            }
            (Some(_), Some(_)) => {
                let ac = ai.next().unwrap().to_ascii_lowercase();
                let bc = bi.next().unwrap().to_ascii_lowercase();
                match ac.cmp(&bc) {
                    Ordering::Equal => continue,
                    non_eq => return non_eq,
                }
            }
        }
    }
}

pub fn format_file_size(bytes: Option<u64>) -> String {
    let Some(b) = bytes.filter(|&v| v > 0) else {
        return String::new();
    };
    if b < 1024 * 1024 {
        return format!("{} KB", ((b as f64 / 1024.0).round() as u64).max(1));
    }
    if b < 1024 * 1024 * 1024 {
        return format!("{:.1} MB", b as f64 / (1024.0 * 1024.0));
    }
    format!("{:.2} GB", b as f64 / (1024.0 * 1024.0 * 1024.0))
}

pub fn build_dub_output_path(video_path: &str, output_dir: Option<&str>) -> String {
    build_dub_output_path_with_rel(video_path, output_dir, None)
}

pub fn build_dub_output_path_with_rel(
    video_path: &str,
    output_dir: Option<&str>,
    relative_dir: Option<&str>,
) -> String {
    let base = get_base_name(video_path);
    let stem = match base.rfind('.') {
        Some(idx) if idx > 0 => &base[..idx],
        _ => base.as_str(),
    };
    if let Some(dir) = output_dir.map(str::trim).filter(|d| !d.is_empty()) {
        let sep = if dir.contains('\\') { '\\' } else { '/' };
        let clean_dir = dir.trim_end_matches(['/', '\\']);
        if let Some(rel) = relative_dir
            .map(str::trim)
            .map(|r| r.trim_matches(['/', '\\']))
            .filter(|r| !r.is_empty())
        {
            let normalized_rel = if sep == '\\' {
                rel.replace('/', "\\")
            } else {
                rel.replace('\\', "/")
            };
            return format!("{clean_dir}{sep}{normalized_rel}{sep}{stem}_dubbed_km.mp4");
        }
        return format!("{clean_dir}{sep}{stem}_dubbed_km.mp4");
    }
    match video_path.rfind('.') {
        Some(idx) if idx > video_path.rfind(['/', '\\']).unwrap_or(0) => {
            format!("{}_dubbed_km.mp4", &video_path[..idx])
        }
        _ => format!("{video_path}_dubbed_km.mp4"),
    }
}

/// Detect a matching external sidecar subtitle (`.srt`, `.ass`, `.vtt`) next to a video file.
/// Prefers exact `<stem>.(srt|ass|vtt)` and falls back to `<stem>.<lang>.(srt|ass|vtt)`.
pub fn find_sidecar_subtitle(video_path: &str) -> Option<String> {
    let path = Path::new(video_path);
    let parent = path.parent()?;
    let stem = path.file_stem()?.to_str()?;
    let stem_lower = stem.to_ascii_lowercase();

    // 1. Exact same stem in priority order (.srt > .ass > .vtt)
    for ext in ["srt", "ass", "vtt"] {
        let candidate = parent.join(format!("{stem}.{ext}"));
        if candidate.is_file() {
            return Some(candidate.to_string_lossy().into_owned());
        }
    }

    // 2. Case-insensitive scan or language-tagged sidecar (e.g. EP01.zh.srt, EP01.en.ass)
    let entries = std::fs::read_dir(parent).ok()?;
    let mut lang_matches: Vec<(u8, String)> = Vec::new();
    for entry in entries.flatten() {
        let candidate = entry.path();
        if !candidate.is_file() {
            continue;
        }
        let Some(ext) = candidate
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| e.to_ascii_lowercase())
        else {
            continue;
        };
        let ext_rank: u8 = match ext.as_str() {
            "srt" => 0,
            "ass" => 1,
            "vtt" => 2,
            _ => continue,
        };
        let Some(c_stem) = candidate
            .file_stem()
            .and_then(|s| s.to_str())
            .map(|s| s.to_ascii_lowercase())
        else {
            continue;
        };
        // Skip our own exported Khmer dubbed subtitles
        if c_stem.ends_with("_dubbed_km") || c_stem.ends_with("_km") {
            continue;
        }
        if c_stem == stem_lower {
            return Some(candidate.to_string_lossy().into_owned());
        }
        if let Some(rest) = c_stem.strip_prefix(&format!("{stem_lower}.")) {
            if !rest.is_empty() && rest.len() <= 16 && rest != "km" {
                lang_matches.push((ext_rank, candidate.to_string_lossy().into_owned()));
            }
        }
    }
    lang_matches.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    lang_matches.into_iter().next().map(|(_, p)| p)
}

/// Discover an existing prepared translated JSON file for a video episode.
pub fn find_prepared_translated_json(video_path: &str, existing: Option<&str>) -> Option<String> {
    if let Some(p) = existing.map(str::trim).filter(|s| !s.is_empty()) {
        if Path::new(p).is_file() {
            return Some(p.to_string());
        }
    }
    let path = Path::new(video_path);
    let parent = path.parent()?;
    let stem = path.file_stem()?.to_str()?;
    for suffix in ["_translated_km.json", "_translated.json"] {
        let candidate = parent.join(format!("{stem}{suffix}"));
        if candidate.is_file() {
            return Some(candidate.to_string_lossy().into_owned());
        }
    }
    None
}

/// Check if the expected output for this batch item and mode already exists on disk.
pub fn batch_item_has_existing_output(item: &BatchQueueItem, mode: &str) -> bool {
    if mode == "prepare" {
        return find_prepared_translated_json(&item.video_path, item.translated_json.as_deref())
            .is_some();
    }
    let out = Path::new(&item.output_path);
    out.is_file() && std::fs::metadata(out).map(|m| m.len() > 0).unwrap_or(false)
}

/// Heuristic to detect temporary network, rate-limit, or TTS flake errors worth a single retry.
pub fn is_transient_batch_error(err: &str) -> bool {
    let lower = err.to_ascii_lowercase();
    if lower.contains("cancelled by user")
        || lower.contains("not found")
        || lower.contains("api key")
        || lower.contains("unauthorized")
        || lower.contains("invalid argument")
    {
        return false;
    }
    const TRANSIENT_MARKERS: &[&str] = &[
        "429",
        "rate limit",
        "too many requests",
        "resource_exhausted",
        "quota",
        "timed out",
        "timeout",
        "connection reset",
        "connection refused",
        "connection aborted",
        "remotedisconnected",
        "temporary failure",
        "502",
        "503",
        "504",
        "no audio was received",
        "noaudio",
        "websocket",
        "broken pipe",
        "ssl",
    ];
    TRANSIENT_MARKERS.iter().any(|m| lower.contains(m))
}

/// Estimate remaining batch ETA in seconds based on completed episodes in the queue.
pub fn estimate_batch_eta_secs(items: &[BatchQueueItem], active_elapsed_secs: u64) -> Option<u64> {
    let mut sum = 0u64;
    let mut count = 0u64;
    for item in items {
        if item.status == BatchItemStatus::Done {
            if let Some(secs) = item.elapsed_secs.filter(|&s| s > 0) {
                sum = sum.saturating_add(secs);
                count += 1;
            }
        }
    }
    if count == 0 {
        return None;
    }
    let avg = (sum / count).max(1);
    let pending_count = items
        .iter()
        .filter(|i| i.enabled && i.status == BatchItemStatus::Pending)
        .count() as u64;
    let has_running = items.iter().any(|i| i.status == BatchItemStatus::Running);
    let current_rem = if has_running {
        avg.saturating_sub(active_elapsed_secs)
    } else {
        0
    };
    let total = pending_count.saturating_mul(avg).saturating_add(current_rem);
    (total > 0).then_some(total)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn natural_sorts_episodes() {
        let mut names = vec!["ep10.mp4", "ep2.mp4", "ep1.mp4"];
        names.sort_by(|a, b| compare_episode_names(a, b));
        assert_eq!(names, vec!["ep1.mp4", "ep2.mp4", "ep10.mp4"]);
    }

    #[test]
    fn builds_output_paths_with_optional_relative_dir() {
        assert_eq!(
            build_dub_output_path("/tmp/clip.mp4", None),
            "/tmp/clip_dubbed_km.mp4"
        );
        assert_eq!(
            build_dub_output_path("/tmp/clip.mp4", Some("/out/")),
            "/out/clip_dubbed_km.mp4"
        );
        assert_eq!(
            build_dub_output_path_with_rel("/tmp/S1/EP01.mp4", Some("/out"), Some("Season 1")),
            "/out/Season 1/EP01_dubbed_km.mp4"
        );
        assert_eq!(
            build_dub_output_path_with_rel(
                "C:\\vids\\S1\\EP01.mp4",
                Some("D:\\dubbed\\"),
                Some("Season 1/Arc A")
            ),
            "D:\\dubbed\\Season 1\\Arc A\\EP01_dubbed_km.mp4"
        );
    }

    #[test]
    fn detects_sidecar_subtitles_and_ignores_km_exports() {
        let tmp = std::env::temp_dir().join(format!(
            "khmer_dub_sidecar_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();

        let ep1 = tmp.join("EP01.mp4");
        let ep1_srt = tmp.join("EP01.srt");
        let ep2 = tmp.join("EP02.mkv");
        let ep2_zh_ass = tmp.join("EP02.zh.ass");
        let ep2_km_srt = tmp.join("EP02_dubbed_km.srt");
        std::fs::write(&ep1, b"v").unwrap();
        std::fs::write(&ep1_srt, b"1\n00:00:00,000 --> 00:00:01,000\nhi\n").unwrap();
        std::fs::write(&ep2, b"v").unwrap();
        std::fs::write(&ep2_zh_ass, b"[Script Info]\n").unwrap();
        std::fs::write(&ep2_km_srt, b"1\n").unwrap();

        assert_eq!(
            find_sidecar_subtitle(&ep1.to_string_lossy()),
            Some(ep1_srt.to_string_lossy().into_owned())
        );
        assert_eq!(
            find_sidecar_subtitle(&ep2.to_string_lossy()),
            Some(ep2_zh_ass.to_string_lossy().into_owned())
        );

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn classifies_transient_errors() {
        assert!(is_transient_batch_error("HTTP 429 Too Many Requests"));
        assert!(is_transient_batch_error("NoAudioReceived: no audio was received"));
        assert!(!is_transient_batch_error("Cancelled by user"));
        assert!(!is_transient_batch_error("Input video not found"));
        assert!(!is_transient_batch_error("Missing API key"));
    }

    #[test]
    fn estimates_eta_from_completed_items() {
        let make_item = |status: BatchItemStatus, elapsed: Option<u64>, enabled: bool| BatchQueueItem {
            id: "x".into(),
            video_path: "/tmp/a.mp4".into(),
            output_path: "/tmp/a_dubbed_km.mp4".into(),
            name: "a.mp4".into(),
            relative_dir: None,
            size_bytes: Some(100),
            status,
            enabled,
            error: None,
            translated_json: None,
            subtitles_path: None,
            sidecar_subtitle: None,
            elapsed_secs: elapsed,
            current_step: 0,
            stage_label: None,
            stage_detail: None,
            sub_fraction: None,
        };
        let items = vec![
            make_item(BatchItemStatus::Done, Some(60), true),
            make_item(BatchItemStatus::Running, None, true),
            make_item(BatchItemStatus::Pending, None, true),
            make_item(BatchItemStatus::Pending, None, false),
        ];
        // avg = 60s, 1 enabled pending (60s) + running remaining (60 - 20 = 40s) = 100s
        assert_eq!(estimate_batch_eta_secs(&items, 20), Some(100));
    }
}
