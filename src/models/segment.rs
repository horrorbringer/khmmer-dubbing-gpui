use serde::{Deserialize, Serialize};
use std::collections::HashMap;

use crate::models::speaker::matches_speaker_filter;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Segment {
    pub start: f64,
    pub end: f64,
    #[serde(default = "default_speaker")]
    pub speaker: String,
    #[serde(default, alias = "text")]
    pub source_text: String,
    #[serde(default)]
    pub km_text: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rate: Option<i32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pitch: Option<i32>,
}

fn default_speaker() -> String {
    "SPEAKER_00".to_string()
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PreviewMeta {
    pub duration: f64,
    pub tempo: f64,
}

pub fn format_timecode(seconds: f64) -> String {
    let safe = if seconds.is_finite() && seconds >= 0.0 {
        seconds
    } else {
        0.0
    };
    let mins = (safe / 60.0).floor() as u64;
    let secs = (safe % 60.0).floor() as u64;
    let tenths = ((safe * 10.0) % 10.0).floor() as u64;
    format!("{mins}:{secs:02}.{tenths}")
}

/// Zero-padded `MM:SS.t` timecode so live transport displays never change character width.
pub fn format_timecode_padded(seconds: f64) -> String {
    let safe = if seconds.is_finite() && seconds >= 0.0 {
        seconds
    } else {
        0.0
    };
    let mins = (safe / 60.0).floor() as u64;
    let secs = (safe % 60.0).floor() as u64;
    let tenths = ((safe * 10.0) % 10.0).floor() as u64;
    format!("{mins:02}:{secs:02}.{tenths}")
}

pub fn format_ruler_time(seconds: f64) -> String {
    let safe = seconds.max(0.0).round() as u64;
    let mins = safe / 60;
    let secs = safe % 60;
    format!("{mins}:{secs:02}")
}

pub fn format_elapsed_sec(seconds: u64) -> String {
    let mins = seconds / 60;
    let secs = seconds % 60;
    format!("{mins}:{secs:02}")
}

pub fn get_base_name(file_path: &str) -> String {
    if file_path.is_empty() {
        return String::new();
    }
    file_path
        .rsplit(['/', '\\'])
        .next()
        .filter(|s| !s.is_empty())
        .unwrap_or(file_path)
        .to_string()
}

pub fn get_segment_warning(
    seg: &Segment,
    preview: Option<&PreviewMeta>,
    next_seg: Option<&Segment>,
) -> Option<String> {
    let slot = seg.end - seg.start;
    if slot <= 0.15 {
        return Some("Slot too short".to_string());
    }
    if let Some(next) = next_seg {
        if seg.end > next.start + 0.05 {
            return Some("Overlaps next line".to_string());
        }
    }
    if seg.km_text.trim().is_empty() {
        return Some("Missing Khmer text".to_string());
    }
    if let Some(p) = preview {
        if p.tempo > 1.25 {
            return Some(format!("Fast TTS ({:.2}x)", p.tempo));
        }
    }
    let chars_per_sec = seg.km_text.trim().chars().count() as f64 / slot.max(0.5);
    if chars_per_sec > 26.0 {
        return Some("Text may run fast".to_string());
    }
    None
}

pub fn get_fast_line_indices(
    segments: &[Segment],
    preview_meta: &HashMap<usize, PreviewMeta>,
) -> Vec<usize> {
    let mut indices = Vec::new();
    for (i, seg) in segments.iter().enumerate() {
        let trimmed = seg.km_text.trim();
        if trimmed.is_empty() {
            continue;
        }
        let preview = preview_meta.get(&i);
        let slot = (seg.end - seg.start).max(0.5);
        let chars_per_sec = trimmed.chars().count() as f64 / slot;
        if preview.is_some_and(|p| p.tempo > 1.25) || chars_per_sec > 26.0 {
            indices.push(i);
        }
    }
    indices
}

pub fn count_timing_issues(segments: &[Segment]) -> usize {
    let mut count = 0;
    for i in 0..segments.len() {
        let seg = &segments[i];
        let next = segments.get(i + 1);
        if seg.end - seg.start <= 0.15 {
            count += 1;
        } else if let Some(n) = next {
            if seg.end > n.start + 0.05 {
                count += 1;
            }
        }
    }
    count
}

fn round3(v: f64) -> f64 {
    (v.max(0.0) * 1000.0).round() / 1000.0
}

pub fn auto_fix_timing_overlaps(
    segments: &[Segment],
    gap_sec: f64,
    min_slot_sec: f64,
) -> (Vec<Segment>, usize) {
    if segments.is_empty() {
        return (Vec::new(), 0);
    }
    let mut next = segments.to_vec();
    let mut fixed_count = 0;

    for i in 0..next.len() {
        let orig_start = next[i].start;
        let orig_end = next[i].end;

        if next[i].start < 0.0 {
            next[i].start = 0.0;
        }
        if i > 0 && next[i].start < next[i - 1].end + gap_sec {
            next[i].start = round3(next[i - 1].end + gap_sec);
        }

        let upcoming_start = next.get(i + 1).map(|u| u.start);
        if next[i].end - next[i].start <= 0.15 {
            let target_end = next[i].start + min_slot_sec;
            next[i].end = match upcoming_start {
                Some(us) => round3((next[i].start + 0.16).max(target_end.min(us - gap_sec))),
                None => round3(target_end),
            };
        }

        if let Some(us) = upcoming_start {
            if next[i].end > us + 0.05 {
                let clamped_end = round3(us - gap_sec);
                if clamped_end - next[i].start >= 0.2 {
                    next[i].end = clamped_end;
                } else {
                    next[i].end = round3(next[i].start + min_slot_sec);
                }
            }
        }

        if (next[i].start - orig_start).abs() > f64::EPSILON
            || (next[i].end - orig_end).abs() > f64::EPSILON
        {
            fixed_count += 1;
        }
    }

    (next, fixed_count)
}

pub fn count_khmer_matches(
    segments: &[Segment],
    find_text: &str,
    speaker_filter: Option<&str>,
) -> (usize, usize) {
    if find_text.is_empty() {
        return (0, 0);
    }
    let mut lines = 0;
    let mut occurrences = 0;
    for seg in segments {
        if !matches_speaker_filter(&seg.speaker, speaker_filter) {
            continue;
        }
        let hits = seg.km_text.matches(find_text).count();
        if hits > 0 {
            lines += 1;
            occurrences += hits;
        }
    }
    (lines, occurrences)
}

pub fn find_and_replace_khmer_text(
    segments: &[Segment],
    find_text: &str,
    replace_text: &str,
    speaker_filter: Option<&str>,
) -> (Vec<Segment>, usize, usize) {
    if find_text.is_empty() || find_text == replace_text {
        return (segments.to_vec(), 0, 0);
    }
    let mut replaced_lines = 0;
    let mut replaced_count = 0;
    let next = segments
        .iter()
        .map(|seg| {
            if !matches_speaker_filter(&seg.speaker, speaker_filter) {
                return seg.clone();
            }
            let hits = seg.km_text.matches(find_text).count();
            if hits == 0 {
                return seg.clone();
            }
            replaced_lines += 1;
            replaced_count += hits;
            let mut updated = seg.clone();
            updated.km_text = seg.km_text.replace(find_text, replace_text);
            updated
        })
        .collect();
    (next, replaced_lines, replaced_count)
}

pub fn split_text_near_ratio(text: &str, ratio: f64) -> (String, String) {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return (String::new(), String::new());
    }
    let chars: Vec<(usize, char)> = trimmed.char_indices().collect();
    if chars.len() < 4 {
        return (trimmed.to_string(), String::new());
    }
    let target_char = ((chars.len() as f64) * ratio)
        .round()
        .clamp(1.0, (chars.len() - 1) as f64) as usize;

    let mut best_space: Option<usize> = None;
    let mut best_dist = usize::MAX;
    for (ci, &(byte_idx, ch)) in chars.iter().enumerate() {
        if ch == ' ' {
            let dist = ci.abs_diff(target_char);
            if dist < best_dist {
                best_dist = dist;
                best_space = Some(byte_idx);
            }
        }
    }

    if let Some(byte_idx) = best_space {
        if byte_idx > 0 && byte_idx + 1 < trimmed.len() {
            return (
                trimmed[..byte_idx].trim().to_string(),
                trimmed[byte_idx + 1..].trim().to_string(),
            );
        }
    }

    let split_byte = chars[target_char].0;
    (
        trimmed[..split_byte].trim().to_string(),
        trimmed[split_byte..].trim().to_string(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn seg(start: f64, end: f64, km: &str) -> Segment {
        Segment {
            start,
            end,
            speaker: "SPEAKER_00".into(),
            source_text: "hello".into(),
            km_text: km.into(),
            rate: None,
            pitch: None,
        }
    }

    #[test]
    fn formats_timecodes() {
        assert_eq!(format_timecode(0.0), "0:00.0");
        assert_eq!(format_timecode(65.43), "1:05.4");
        assert_eq!(format_ruler_time(125.0), "2:05");
        assert_eq!(format_elapsed_sec(9), "0:09");
    }

    #[test]
    fn autofixes_overlapping_and_tiny_segments() {
        let input = vec![seg(0.0, 2.5, "ក"), seg(2.0, 2.1, "ខ"), seg(3.0, 4.0, "គ")];
        assert_eq!(count_timing_issues(&input), 2);
        let (fixed, fixed_count) = auto_fix_timing_overlaps(&input, 0.02, 0.25);
        assert!(fixed_count >= 2);
        assert_eq!(count_timing_issues(&fixed), 0);
        assert!(fixed[1].start >= fixed[0].end);
    }

    #[test]
    fn finds_and_replaces_khmer_text() {
        let input = vec![seg(0.0, 2.0, "សួស្តី មិត្តភក្តិ សួស្តី"), seg(2.5, 4.0, "ជម្រាបសួរ")];
        assert_eq!(count_khmer_matches(&input, "សួស្តី", None), (1, 2));
        let (out, lines, hits) = find_and_replace_khmer_text(&input, "សួស្តី", "សួស្ដី", None);
        assert_eq!((lines, hits), (1, 2));
        assert_eq!(out[0].km_text, "សួស្ដី មិត្តភក្តិ សួស្ដី");
    }

    #[test]
    fn splits_khmer_and_latin_safely_on_char_boundaries() {
        let (a, b) = split_text_near_ratio("សួស្តីពិភពលោក", 0.5);
        assert!(!a.is_empty() && !b.is_empty());
        assert_eq!(format!("{a}{b}"), "សួស្តីពិភពលោក");
        let (c, d) = split_text_near_ratio("hello wonderful world", 0.5);
        assert_eq!(c, "hello wonderful");
        assert_eq!(d, "world");
    }
}
