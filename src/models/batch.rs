use serde::{Deserialize, Serialize};
use std::cmp::Ordering;

use crate::models::segment::get_base_name;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct FolderVideoItem {
    pub path: String,
    pub name: String,
    pub size_bytes: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum BatchItemStatus {
    Pending,
    Running,
    Done,
    Error,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BatchQueueItem {
    pub id: String,
    pub video_path: String,
    pub output_path: String,
    pub name: String,
    pub size_bytes: Option<u64>,
    pub status: BatchItemStatus,
    pub error: Option<String>,
    pub translated_json: Option<String>,
    pub subtitles_path: Option<String>,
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
    let base = get_base_name(video_path);
    let stem = match base.rfind('.') {
        Some(idx) if idx > 0 => &base[..idx],
        _ => base.as_str(),
    };
    if let Some(dir) = output_dir.map(str::trim).filter(|d| !d.is_empty()) {
        let sep = if dir.contains('\\') { '\\' } else { '/' };
        let clean_dir = dir.trim_end_matches(['/', '\\']);
        return format!("{clean_dir}{sep}{stem}_dubbed_km.mp4");
    }
    match video_path.rfind('.') {
        Some(idx) if idx > video_path.rfind(['/', '\\']).unwrap_or(0) => {
            format!("{}_dubbed_km.mp4", &video_path[..idx])
        }
        _ => format!("{video_path}_dubbed_km.mp4"),
    }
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
    fn builds_output_paths() {
        assert_eq!(
            build_dub_output_path("/tmp/clip.mp4", None),
            "/tmp/clip_dubbed_km.mp4"
        );
        assert_eq!(
            build_dub_output_path("/tmp/clip.mp4", Some("/out/")),
            "/out/clip_dubbed_km.mp4"
        );
    }
}
