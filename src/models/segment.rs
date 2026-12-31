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
    pub voice: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rate: Option<i32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pitch: Option<i32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub emotion: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub style: Option<String>,
}

/// Curated per-line Edge TTS emotion presets: `(id, label, short_hint)`.
pub const EDGE_EMOTION_OPTIONS: &[(&str, &str, &str)] = &[
    ("", "Auto", "Follows original actor via Match Delivery"),
    ("excited", "Excited", "+3Hz, +8% pace, bright lift"),
    ("angry", "Angry", "+3Hz, +10% pace, punchy projection"),
    ("sad", "Sad / Soft", "-3Hz, -8% pace, warm & gentle"),
    ("whisper", "Whisper", "-2Hz, -8% pace, hushed intimate tone"),
    ("serious", "Serious", "-4Hz, -5% pace, calm & grounded"),
];

pub fn edge_emotion_label(id: Option<&str>) -> &'static str {
    let key = id.map(str::trim).unwrap_or("");
    EDGE_EMOTION_OPTIONS
        .iter()
        .find(|(k, _, _)| k.eq_ignore_ascii_case(key))
        .map(|(_, lbl, _)| *lbl)
        .unwrap_or("Auto")
}

pub fn edge_emotion_hint(id: Option<&str>) -> &'static str {
    let key = id.map(str::trim).unwrap_or("");
    EDGE_EMOTION_OPTIONS
        .iter()
        .find(|(k, _, _)| k.eq_ignore_ascii_case(key))
        .map(|(_, _, hint)| *hint)
        .unwrap_or("Follows original actor via Match Delivery")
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

/// Merge imported subtitle segments into existing transcribed segments while preserving
/// speaker labels (`SPEAKER_00`, `SPEAKER_01`, ...), voice tuning (`rate`/`pitch`), and `source_text`.
pub fn merge_imported_subtitle_preserving_speakers(
    existing: &[Segment],
    imported: &[Segment],
) -> (Vec<Segment>, usize) {
    if existing.is_empty() || imported.is_empty() {
        return (imported.to_vec(), 0);
    }

    let imported_has_speakers = imported
        .iter()
        .any(|s| !s.speaker.is_empty() && s.speaker != "SPEAKER_00");
    if imported_has_speakers {
        // Subtitle already carries explicit speaker tags (e.g. ASS Actor / [SPEAKER_01]:)
        return (imported.to_vec(), 0);
    }

    // Fast path: exact 1:1 cue count round-trip (exported SRT translated line-for-line).
    if existing.len() == imported.len() {
        let mut merged = existing.to_vec();
        let mut updated = 0usize;
        for (dst, src) in merged.iter_mut().zip(imported.iter()) {
            let next_km = if !src.km_text.trim().is_empty() {
                src.km_text.trim()
            } else {
                src.source_text.trim()
            };
            if !next_km.is_empty() {
                dst.km_text = next_km.to_string();
                updated += 1;
            }
        }
        return (merged, updated);
    }

    // Fallback: align each imported cue to the existing segment with greatest timestamp overlap.
    let mut merged = Vec::with_capacity(imported.len());
    let mut preserved = 0usize;
    for imp in imported {
        let mut best_match: Option<&Segment> = None;
        let mut best_overlap = 0.0_f64;
        for ex in existing {
            let ov = (imp.end.min(ex.end) - imp.start.max(ex.start)).max(0.0);
            if ov > best_overlap {
                best_overlap = ov;
                best_match = Some(ex);
            }
        }
        if best_match.is_none() {
            let imp_mid = 0.5 * (imp.start + imp.end);
            best_match = existing
                .iter()
                .min_by(|a, b| {
                    let da = (0.5 * (a.start + a.end) - imp_mid).abs();
                    let db = (0.5 * (b.start + b.end) - imp_mid).abs();
                    da.partial_cmp(&db).unwrap_or(std::cmp::Ordering::Equal)
                })
                .filter(|ex| (0.5 * (ex.start + ex.end) - imp_mid).abs() <= 1.5);
        }

        let mut seg = imp.clone();
        if let Some(ex) = best_match {
            seg.speaker = ex.speaker.clone();
            if seg.source_text.trim().is_empty() {
                seg.source_text = ex.source_text.clone();
            }
            if seg.voice.is_none() {
                seg.voice = ex.voice.clone();
            }
            if seg.rate.is_none() {
                seg.rate = ex.rate;
            }
            if seg.pitch.is_none() {
                seg.pitch = ex.pitch;
            }
            if seg.emotion.is_none() {
                seg.emotion = ex.emotion.clone();
            }
            if seg.style.is_none() {
                seg.style = ex.style.clone();
            }
            preserved += 1;
        }
        merged.push(seg);
    }
    (merged, preserved)
}

/// Shift all segment timestamps by `delta_sec` (clamped at 0.0s, preserving durations).
pub fn shift_segments_time(segments: &[Segment], delta_sec: f64) -> Vec<Segment> {
    if delta_sec.abs() < 1e-4 {
        return segments.to_vec();
    }
    segments
        .iter()
        .map(|s| {
            let dur = (s.end - s.start).max(0.15);
            let start = ((s.start + delta_sec).max(0.0) * 100.0).round() / 100.0;
            let end = ((start + dur) * 100.0).round() / 100.0;
            Segment {
                start,
                end,
                ..s.clone()
            }
        })
        .collect()
}

/// Close short flicker gaps (`<= max_gap_sec`) between consecutive subtitles cleanly.
pub fn close_subtitle_gaps(segments: &[Segment], max_gap_sec: f64) -> (Vec<Segment>, usize) {
    let mut out = segments.to_vec();
    let mut closed = 0usize;
    for i in 0..out.len().saturating_sub(1) {
        let gap = out[i + 1].start - out[i].end;
        if gap > 0.005 && gap <= max_gap_sec {
            out[i].end = out[i + 1].start;
            closed += 1;
        }
    }
    (out, closed)
}

/// Split a Unicode / Khmer string into grapheme clusters without breaking Khmer coeng subscripts.
fn split_khmer_clusters(text: &str) -> Vec<String> {
    let chars: Vec<char> = text.chars().collect();
    let mut clusters = Vec::new();
    let mut i = 0usize;
    while i < chars.len() {
        let start = i;
        i += 1;
        while i < chars.len() {
            let cp = chars[i] as u32;
            if cp == 0x17D2 && i + 1 < chars.len() {
                i += 2;
                continue;
            }
            if (0x17B4..=0x17D3).contains(&cp) || cp == 0x17DD || cp == 0x200B {
                i += 1;
                continue;
            }
            break;
        }
        clusters.push(chars[start..i].iter().collect());
    }
    clusters
}

/// Wrap text cleanly to at most `max_chars` per line without breaking Khmer coeng clusters.
pub fn wrap_khmer_subtitle_line(text: &str, max_chars: usize) -> String {
    let cleaned: String = text.split_whitespace().collect::<Vec<_>>().join(" ");
    if max_chars == 0 || cleaned.chars().count() <= max_chars {
        return cleaned;
    }
    let words: Vec<&str> = cleaned.split(' ').collect();
    if words.len() > 1 && words.iter().all(|w| w.chars().count() <= max_chars) {
        let mut lines = Vec::new();
        let mut cur = String::new();
        for w in words {
            if cur.is_empty() {
                cur.push_str(w);
            } else if cur.chars().count() + 1 + w.chars().count() <= max_chars {
                cur.push(' ');
                cur.push_str(w);
            } else {
                lines.push(cur);
                cur = w.to_string();
            }
        }
        if !cur.is_empty() {
            lines.push(cur);
        }
        return lines.join("\n");
    }

    let clusters = split_khmer_clusters(&cleaned);
    let mut lines = Vec::new();
    let mut cur = String::new();
    for cl in clusters {
        if !cur.is_empty() && cur.chars().count() + cl.chars().count() > max_chars {
            lines.push(cur.trim().to_string());
            cur = cl.trim_start().to_string();
        } else {
            cur.push_str(&cl);
        }
    }
    if !cur.trim().is_empty() {
        lines.push(cur.trim().to_string());
    }
    lines.join("\n")
}

/// Auto-format subtitles: clean whitespace, clamp minimum readable duration (`min_dur`),
/// close micro-overlaps, and apply Khmer-safe line wrapping (`max_chars`).
pub fn auto_format_subtitles(
    segments: &[Segment],
    max_chars: usize,
    min_dur: f64,
) -> (Vec<Segment>, usize) {
    let mut out = segments.to_vec();
    let mut touched = 0usize;
    let total = out.len();
    for i in 0..total {
        let next_start = out.get(i + 1).map(|n| n.start);
        let seg = &mut out[i];
        let mut changed = false;

        let wrapped = if max_chars > 0 {
            wrap_khmer_subtitle_line(&seg.km_text, max_chars)
        } else {
            seg.km_text.split_whitespace().collect::<Vec<_>>().join(" ")
        };
        if wrapped != seg.km_text {
            seg.km_text = wrapped;
            changed = true;
        }

        let target_end = (seg.start + min_dur).max(seg.end);
        let clamped_end = if let Some(ns) = next_start {
            target_end.min((ns - 0.02).max(seg.start + 0.15))
        } else {
            target_end
        };
        let rounded_end = (clamped_end * 100.0).round() / 100.0;
        if (rounded_end - seg.end).abs() > 0.01 {
            seg.end = rounded_end;
            changed = true;
        }
        if changed {
            touched += 1;
        }
    }
    (out, touched)
}

/// Prompt style for Manual Translate (Browser).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ManualTranslatePromptMode {
    /// Prioritize complete, faithful meaning and nuance without duration-based shortening pressure.
    #[default]
    FullMeaning,
    /// Preserve full meaning first while giving soft `(Xs)` dubbing slot pacing hints.
    DubbingFit,
}

/// Build a ready-to-paste browser LLM prompt for manual translation of `segments[start_idx..end_idx]`.
/// Defaults to preserving full meaning (`ManualTranslatePromptMode::FullMeaning`); `DubbingFit`
/// adds soft `(Xs)` slot pacing hints while still keeping full meaning as the top priority.
pub fn build_manual_translate_prompt(
    segments: &[Segment],
    start_idx: usize,
    end_idx: usize,
    mode: ManualTranslatePromptMode,
    glossary: &HashMap<String, String>,
) -> String {
    let lo = start_idx.min(segments.len());
    let hi = end_idx.min(segments.len());
    let mut out = match mode {
        ManualTranslatePromptMode::FullMeaning => String::from(
            "Translate each numbered dialogue line below into natural, conversational spoken Khmer (ភាសាខ្មែរ) for video dubbing.\n\
             Rules:\n\
             - Preserve the FULL meaning, details, names, numbers, and emotional tone of every line. Do NOT summarize, omit clauses, or shorten lines at the expense of meaning.\n\
             - Use natural spoken Cambodian Khmer phrasing (not stiff literal book translation), written strictly in Khmer script (never Thai/Lao), with clean Khmer punctuation (។ ? !).\n\
             - Do NOT add parenthetical English/original-language glosses or repeat names in parentheses (e.g. write \"ជេស៊ីកា!\" instead of \"ជេស៊ីកា (Jessica)!\"), because every word will be spoken aloud by TTS.\n\
             - Keep the EXACT [number] prefix on every line, one line per number.\n\
             - Return ONLY the numbered Khmer lines, with no extra commentary.\n",
        ),
        ManualTranslatePromptMode::DubbingFit => String::from(
            "Translate each numbered dialogue line below into natural, conversational spoken Khmer (ភាសាខ្មែរ) for video dubbing.\n\
             Rules:\n\
             - Preserve the FULL meaning, details, names, numbers, and emotional tone of every line. NEVER drop important details or distort meaning just to make a line shorter.\n\
             - The duration in parentheses (e.g. 2.0s) is a soft dubbing-pacing hint (roughly ~14–18 Khmer chars/sec). When two phrasings carry the exact same meaning, prefer the tighter natural spoken one — without omitting information.\n\
             - Use natural spoken Cambodian Khmer phrasing (not stiff literal book translation), written strictly in Khmer script (never Thai/Lao), with clean Khmer punctuation (។ ? !).\n\
             - Do NOT add parenthetical English/original-language glosses or repeat names in parentheses (e.g. write \"ជេស៊ីកា!\" instead of \"ជេស៊ីកា (Jessica)!\"), because every word will be spoken aloud by TTS.\n\
             - Keep the EXACT [number] prefix on every line (do NOT include the (Xs) duration in your output).\n\
             - Return ONLY the numbered Khmer lines, one line per number, with no extra commentary.\n",
        ),
    };

    // Include sorted glossary terms when configured so names/terminology stay consistent.
    if !glossary.is_empty() {
        let mut pairs: Vec<(&str, &str)> = glossary
            .iter()
            .filter_map(|(k, v)| {
                let src = k.trim();
                let dst = v.trim();
                (!src.is_empty() && !dst.is_empty()).then_some((src, dst))
            })
            .collect();
        if !pairs.is_empty() {
            pairs.sort_by(|a, b| a.0.cmp(b.0));
            out.push_str(
                "\nGlossary (use these exact Khmer translations when these terms appear):\n",
            );
            for (src, dst) in pairs {
                out.push_str(&format!("- {src} => {dst}\n"));
            }
        }
    }

    // For chunked batches (start_idx > 0), include up to 2 prior lines as unnumbered read-only
    // context so pronouns and split sentences stay consistent across batch boundaries.
    if lo > 0 && lo < hi {
        let ctx_start = lo.saturating_sub(2);
        let ctx_lines: Vec<String> = segments[ctx_start..lo]
            .iter()
            .filter_map(|seg| {
                let src = seg.source_text.trim();
                let km = seg.km_text.trim();
                if !src.is_empty() && !km.is_empty() {
                    Some(format!("- {src} => {km}"))
                } else if !src.is_empty() {
                    Some(format!("- {src}"))
                } else if !km.is_empty() {
                    Some(format!("- {km}"))
                } else {
                    None
                }
            })
            .collect();
        if !ctx_lines.is_empty() {
            out.push_str(
                "\nPrevious context (for continuity only — do NOT translate or include in output):\n",
            );
            for ln in ctx_lines {
                out.push_str(&ln);
                out.push('\n');
            }
        }
    }

    out.push('\n');
    for (offset, seg) in segments[lo..hi].iter().enumerate() {
        let num = lo + offset + 1;
        let text = if !seg.source_text.trim().is_empty() {
            seg.source_text.trim()
        } else {
            seg.km_text.trim()
        };
        match mode {
            ManualTranslatePromptMode::FullMeaning => {
                out.push_str(&format!("[{num}] {text}\n"));
            }
            ManualTranslatePromptMode::DubbingFit => {
                let dur = (seg.end - seg.start).max(0.2);
                out.push_str(&format!("[{num}] ({dur:.1}s) {text}\n"));
            }
        }
    }
    out
}

/// Parse pasted browser translation output (numbered `[1] ...` / `1. ...`, SRT, JSON, or plain lines)
/// into a `0-based segment_index -> Khmer text` map.
pub fn parse_manual_translate_reply(
    raw: &str,
    total_segments: usize,
    fallback_start_idx: usize,
) -> HashMap<usize, String> {
    let mut result = HashMap::new();
    if total_segments == 0 {
        return result;
    }

    // Strip optional markdown code fences (```...```)
    let normalized = raw.replace("\r\n", "\n").replace('\r', "\n");
    let trimmed = normalized.trim();
    if trimmed.is_empty() {
        return result;
    }
    let unfenced: String = trimmed
        .lines()
        .filter(|l| !l.trim_start().starts_with("```"))
        .collect::<Vec<_>>()
        .join("\n");
    let body = unfenced.trim();

    // 1. JSON array or {"segments": [...]}
    if body.starts_with('[') || body.starts_with('{') {
        if let Ok(val) = serde_json::from_str::<serde_json::Value>(body) {
            if let Some(arr) = val
                .as_array()
                .or_else(|| val.get("segments").and_then(|s| s.as_array()))
                .or_else(|| val.get("translations").and_then(|s| s.as_array()))
            {
                for (pos, item) in arr.iter().enumerate() {
                    if let Some(s) = item.as_str() {
                        let idx = fallback_start_idx + pos;
                        if idx < total_segments && !s.trim().is_empty() {
                            result.insert(idx, s.trim().to_string());
                        }
                    } else if let Some(obj) = item.as_object() {
                        let text = obj
                            .get("km_text")
                            .or_else(|| obj.get("text"))
                            .or_else(|| obj.get("khmer"))
                            .or_else(|| obj.get("translation"))
                            .and_then(|v| v.as_str())
                            .map(str::trim)
                            .unwrap_or("");
                        if text.is_empty() {
                            continue;
                        }
                        let idx = obj
                            .get("index")
                            .or_else(|| obj.get("id"))
                            .and_then(|v| v.as_u64())
                            .map(|n| {
                                let n = n as usize;
                                if n > 0 && n <= total_segments && obj.get("id").is_some() {
                                    n - 1
                                } else {
                                    n
                                }
                            })
                            .unwrap_or(fallback_start_idx + pos);
                        if idx < total_segments {
                            result.insert(idx, text.to_string());
                        }
                    }
                }
                if !result.is_empty() {
                    return result;
                }
            }
        }
    }

    // 2. SRT blocks pasted directly (contains " --> ")
    if body.contains(" --> ") {
        let mut cue_pos = 0usize;
        for block in body.split("\n\n") {
            let lines: Vec<&str> = block
                .lines()
                .map(str::trim)
                .filter(|l| !l.is_empty())
                .collect();
            if let Some(ts_i) = lines.iter().position(|l| l.contains(" --> ")) {
                let text = lines[ts_i + 1..].join(" ");
                let text = text.trim();
                let explicit_idx = if ts_i > 0 {
                    lines[0].parse::<usize>().ok().and_then(|n| n.checked_sub(1))
                } else {
                    None
                };
                let idx = explicit_idx.unwrap_or(fallback_start_idx + cue_pos);
                cue_pos += 1;
                if idx < total_segments && !text.is_empty() {
                    result.insert(idx, text.to_string());
                }
            }
        }
        if !result.is_empty() {
            return result;
        }
    }

    // 3. Numbered lines: "[1] text", "1. text", "1) text", "1: text", "**[1]** text"
    let mut numbered_hits = 0usize;
    let mut plain_lines: Vec<String> = Vec::new();
    for raw_line in body.lines() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        let stripped = line.trim_start_matches('*').trim_start();
        if let Some((num, rest)) = parse_numbered_prefix(stripped) {
            if num >= 1 && num <= total_segments && !rest.is_empty() {
                result.insert(num - 1, rest.to_string());
                numbered_hits += 1;
                continue;
            }
        }
        plain_lines.push(line.to_string());
    }
    if numbered_hits > 0 {
        return result;
    }

    // 4. Plain unnumbered line-by-line fallback starting at `fallback_start_idx`
    for (offset, text) in plain_lines.into_iter().enumerate() {
        let idx = fallback_start_idx + offset;
        if idx < total_segments {
            result.insert(idx, text);
        }
    }
    result
}

fn strip_optional_duration_prefix(s: &str) -> &str {
    let trimmed = s.trim();
    if let Some(after_open) = trimmed.strip_prefix('(') {
        if let Some(close) = after_open.find(')') {
            let inner = after_open[..close].trim();
            if inner.ends_with('s')
                && inner.len() <= 8
                && inner[..inner.len() - 1]
                    .chars()
                    .all(|c| c.is_ascii_digit() || c == '.')
            {
                return after_open[close + 1..].trim();
            }
        }
    }
    trimmed
}

fn parse_numbered_prefix(s: &str) -> Option<(usize, &str)> {
    // Handle "[12] text" or "[12]: (1.4s) text"
    if let Some(after_open) = s.strip_prefix('[') {
        let close = after_open.find(']')?;
        let digits = after_open[..close].trim();
        if digits.is_empty() || !digits.chars().all(|c| c.is_ascii_digit()) {
            return None;
        }
        let num = digits.parse::<usize>().ok()?;
        let rest = after_open[close + 1..]
            .trim_start_matches('*')
            .trim_start_matches([':', '.', '-', ')', ' '])
            .trim();
        return Some((num, strip_optional_duration_prefix(rest)));
    }
    // Handle "12. text", "12) text", "12: text", "12 - text"
    let digit_len = s.bytes().take_while(|b| b.is_ascii_digit()).count();
    if digit_len == 0 || digit_len > 5 {
        return None;
    }
    let num = s[..digit_len].parse::<usize>().ok()?;
    let after = s[digit_len..].trim_start_matches('*');
    let rest = if let Some(r) = after.strip_prefix('.') {
        r
    } else if let Some(r) = after.strip_prefix(')') {
        r
    } else if let Some(r) = after.strip_prefix(':') {
        r
    } else if let Some(r) = after.strip_prefix(" - ") {
        r
    } else {
        return None;
    };
    Some((num, strip_optional_duration_prefix(rest)))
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
            voice: None,
            rate: None,
            pitch: None,
            emotion: None,
            style: None,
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

    #[test]
    fn merges_imported_subtitles_preserving_speakers_and_voices() {
        let existing = vec![
            Segment {
                start: 0.0,
                end: 2.0,
                speaker: "SPEAKER_01".into(),
                source_text: "你好".into(),
                km_text: "".into(),
                voice: Some("km-KH-PisethNeural".into()),
                rate: Some(5),
                pitch: Some(-2),
                emotion: Some("whisper".into()),
                style: None,
            },
            Segment {
                start: 2.2,
                end: 4.0,
                speaker: "SPEAKER_02".into(),
                source_text: "怎么了".into(),
                km_text: "".into(),
                voice: None,
                rate: None,
                pitch: None,
                emotion: None,
                style: None,
            },
        ];
        let imported = vec![
            seg(0.0, 2.0, "សួស្តី"),
            seg(2.2, 4.0, "មានរឿងអី?"),
        ];
        let (merged, count) = merge_imported_subtitle_preserving_speakers(&existing, &imported);
        assert_eq!(count, 2);
        assert_eq!(merged[0].speaker, "SPEAKER_01");
        assert_eq!(merged[0].source_text, "你好");
        assert_eq!(merged[0].km_text, "សួស្តី");
        assert_eq!(merged[0].voice.as_deref(), Some("km-KH-PisethNeural"));
        assert_eq!(merged[0].rate, Some(5));
        assert_eq!(merged[0].emotion.as_deref(), Some("whisper"));
        assert_eq!(merged[1].speaker, "SPEAKER_02");
        assert_eq!(merged[1].km_text, "មានរឿងអី?");
    }

    #[test]
    fn parses_manual_browser_translation_formats() {
        let numbered = "```text\n[1] (1.2s) សួស្តី!\n2. មានរឿងអី?\n**[3]** (2.5s) ល្អណាស់\n```";
        let map = parse_manual_translate_reply(numbered, 5, 0);
        assert_eq!(map.get(&0).map(String::as_str), Some("សួស្តី!"));
        assert_eq!(map.get(&1).map(String::as_str), Some("មានរឿងអី?"));
        assert_eq!(map.get(&2).map(String::as_str), Some("ល្អណាស់"));

        let srt = "1\n00:00:00,000 --> 00:00:02,000\nសួស្តី\n\n2\n00:00:02,200 --> 00:00:04,000\nអរគុណ";
        let srt_map = parse_manual_translate_reply(srt, 5, 0);
        assert_eq!(srt_map.get(&0).map(String::as_str), Some("សួស្តី"));
        assert_eq!(srt_map.get(&1).map(String::as_str), Some("អរគុណ"));
    }

    #[test]
    fn builds_manual_prompt_full_meaning_and_dubbing_fit() {
        let segments = vec![
            Segment {
                start: 0.0,
                end: 1.2,
                speaker: "SPEAKER_00".into(),
                source_text: "I left the key on the kitchen table before leaving.".into(),
                km_text: "ខ្ញុំបានទុកសោលើតុផ្ទះបាយមុនពេលចេញទៅ។".into(),
                voice: None,
                rate: None,
                pitch: None,
                emotion: None,
                style: None,
            },
            Segment {
                start: 1.3,
                end: 3.1,
                speaker: "SPEAKER_00".into(),
                source_text: "Don't forget to bring it to Phnom Penh tomorrow.".into(),
                km_text: String::new(),
                voice: None,
                rate: None,
                pitch: None,
                emotion: None,
                style: None,
            },
        ];
        let mut glossary = HashMap::new();
        glossary.insert("Phnom Penh".to_string(), "ភ្នំពេញ".to_string());

        let full = build_manual_translate_prompt(
            &segments,
            0,
            2,
            ManualTranslatePromptMode::FullMeaning,
            &glossary,
        );
        assert!(full.contains("Preserve the FULL meaning"));
        assert!(full.contains("Do NOT summarize, omit clauses, or shorten"));
        assert!(full.contains("Do NOT add parenthetical English/original-language glosses"));
        assert!(full.contains("- Phnom Penh => ភ្នំពេញ"));
        assert!(full.contains("[1] I left the key on the kitchen table before leaving."));
        assert!(!full.contains("(1.2s)"));
        assert!(!full.contains("12–16"));

        let fit = build_manual_translate_prompt(
            &segments,
            1,
            2,
            ManualTranslatePromptMode::DubbingFit,
            &glossary,
        );
        assert!(fit.contains("Preserve the FULL meaning"));
        assert!(fit.contains("soft dubbing-pacing hint"));
        assert!(fit.contains("Previous context (for continuity only"));
        assert!(fit.contains("- I left the key on the kitchen table before leaving. => ខ្ញុំបានទុកសោលើតុផ្ទះបាយមុនពេលចេញទៅ។"));
        assert!(fit.contains("[2] (1.8s) Don't forget to bring it to Phnom Penh tomorrow."));
    }

    #[test]
    fn preserves_per_line_voice_and_style_roundtrip() {
        let mut s = seg(1.0, 2.5, "សួស្តី");
        s.voice = Some("km-KH-PisethNeural".into());
        s.style = Some("soft, hushed whisper".into());
        let json = serde_json::to_string(&s).unwrap();
        assert!(json.contains("\"voice\":\"km-KH-PisethNeural\""));
        assert!(json.contains("\"style\":\"soft, hushed whisper\""));
        let decoded: Segment = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded, s);

        let plain = seg(0.0, 1.0, "បាទ");
        let plain_json = serde_json::to_string(&plain).unwrap();
        assert!(!plain_json.contains("\"voice\""));
        assert!(!plain_json.contains("\"style\""));
    }

    #[test]
    fn subtitle_timing_shift_gap_close_and_khmer_wrap() {
        let items = vec![
            seg(1.0, 2.0, "សួស្តីអ្នកទាំងអស់គ្នាថ្ងៃនេះសប្បាយណាស់"),
            seg(2.18, 3.0, "សូមស្វាគមន៍"),
        ];
        let shifted = shift_segments_time(&items, -0.5);
        assert!((shifted[0].start - 0.5).abs() < 0.001);
        assert!((shifted[0].end - 1.5).abs() < 0.001);

        let (closed, n_closed) = close_subtitle_gaps(&items, 0.25);
        assert_eq!(n_closed, 1);
        assert!((closed[0].end - 2.18).abs() < 0.001);

        let wrapped = wrap_khmer_subtitle_line("សួស្តីអ្នកទាំងអស់គ្នាថ្ងៃនេះសប្បាយណាស់", 18);
        assert!(wrapped.contains('\n'));
        // Never break a line immediately before a Khmer coeng (\u17D2)
        for line in wrapped.lines() {
            assert!(!line.starts_with('\u{17D2}'));
        }
    }
}
