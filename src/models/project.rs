use serde::{Deserialize, Serialize};
use std::collections::HashMap;

use crate::models::config::{
    AsrBackend, BlurRegion, SubtitleConfig, SubtitlePosition, SubtitleStyle,
};
use crate::models::segment::Segment;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct StudioSession {
    pub id: String,
    pub name: String,
    pub updated_at: i64,
    pub video_path: String,
    pub output_path: String,
    pub translated_json_path: String,
    pub finished_video: String,
    #[serde(default)]
    pub asr_backend: AsrBackend,
    pub asr_model: String,
    pub source_lang: String,
    pub diarize: bool,
    pub num_speakers: String,
    pub translate_backend: String,
    pub tts_backend: String,
    pub tts_voice: String,
    pub speaker_voices: HashMap<String, String>,
    pub bg_volume: f64,
    pub duck: bool,
    pub remove_vocals: bool,
    pub dub_volume: f64,
    pub normalize_dub: bool,
    pub fit_gaps: bool,
    #[serde(default = "default_true")]
    pub match_delivery: bool,
    pub subtitle_format: String,
    pub dual_subtitles: bool,
    pub burn_subtitles: bool,
    pub subtitle_font_size: u32,
    pub subtitle_margin_v: u32,
    #[serde(default)]
    pub subtitle_box: bool,
    #[serde(default)]
    pub subtitle_position: SubtitlePosition,
    #[serde(default)]
    pub subtitle_style: SubtitleStyle,
    #[serde(default)]
    pub subtitle_config: SubtitleConfig,
    #[serde(default)]
    pub soft_subtitles: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct KhmerDubProjectFile {
    #[serde(default = "default_project_format")]
    pub format: String,
    #[serde(default = "default_project_version")]
    pub version: u32,
    #[serde(default)]
    pub exported_at: String,
    #[serde(default)]
    pub video_name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub video_path: Option<String>,
    pub segments: Vec<Segment>,
    #[serde(default)]
    pub speaker_voices: HashMap<String, String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tts_backend: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tts_voice: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bg_volume: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dub_volume: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub duck: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub remove_vocals: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub normalize_dub: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub burn_subtitles: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dual_subtitles: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub subtitle_font_size: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub subtitle_margin_v: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub subtitle_box: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub subtitle_position: Option<SubtitlePosition>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub subtitle_style: Option<SubtitleStyle>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub subtitle_config: Option<SubtitleConfig>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub soft_subtitles: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub diarize: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub num_speakers: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub blur_regions: Vec<BlurRegion>,
}

fn default_project_format() -> String {
    "khmer-dubbing-project".into()
}

fn default_project_version() -> u32 {
    1
}

impl KhmerDubProjectFile {
    pub fn parse_value(raw: &serde_json::Value) -> Result<Self, String> {
        let obj = raw
            .as_object()
            .ok_or_else(|| "Project file must be a JSON object.".to_string())?;
        let arr = obj
            .get("segments")
            .and_then(|v| v.as_array())
            .ok_or_else(|| "Project file is missing a valid segments array.".to_string())?;

        let mut segments = Vec::with_capacity(arr.len());
        for (idx, item) in arr.iter().enumerate() {
            let row = item.as_object();
            let start = row.and_then(|m| m.get("start")).and_then(|v| v.as_f64());
            let end = row.and_then(|m| m.get("end")).and_then(|v| v.as_f64());
            let (Some(start), Some(end)) = (start, end) else {
                return Err(format!(
                    "Segment #{} has invalid start/end timestamps.",
                    idx + 1
                ));
            };
            segments.push(Segment {
                start,
                end,
                speaker: row
                    .and_then(|m| m.get("speaker"))
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.is_empty())
                    .unwrap_or("SPEAKER_00")
                    .to_string(),
                source_text: row
                    .and_then(|m| m.get("source_text").or_else(|| m.get("text")))
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string(),
                km_text: row
                    .and_then(|m| m.get("km_text"))
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string(),
                voice: row
                    .and_then(|m| m.get("voice"))
                    .and_then(|v| v.as_str())
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_string),
                rate: row
                    .and_then(|m| m.get("rate"))
                    .and_then(|v| v.as_i64())
                    .map(|v| v as i32),
                pitch: row
                    .and_then(|m| m.get("pitch"))
                    .and_then(|v| v.as_i64())
                    .map(|v| v as i32),
                emotion: row
                    .and_then(|m| m.get("emotion"))
                    .and_then(|v| v.as_str())
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_string),
                style: row
                    .and_then(|m| m.get("style"))
                    .and_then(|v| v.as_str())
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_string),
            });
        }

        let mut parsed: Self = serde_json::from_value(raw.clone()).unwrap_or_else(|_| Self {
            format: default_project_format(),
            version: 1,
            exported_at: chrono::Utc::now().to_rfc3339(),
            video_name: String::new(),
            video_path: None,
            segments: Vec::new(),
            speaker_voices: HashMap::new(),
            tts_backend: None,
            tts_voice: None,
            bg_volume: None,
            dub_volume: None,
            duck: None,
            remove_vocals: None,
            normalize_dub: None,
            burn_subtitles: None,
            dual_subtitles: None,
            subtitle_font_size: None,
            subtitle_margin_v: None,
            subtitle_box: None,
            subtitle_position: None,
            subtitle_style: None,
            subtitle_config: None,
            soft_subtitles: None,
            diarize: None,
            num_speakers: None,
            blur_regions: Vec::new(),
        });
        parsed.segments = segments;
        Ok(parsed)
    }
}

fn default_true() -> bool {
    true
}
