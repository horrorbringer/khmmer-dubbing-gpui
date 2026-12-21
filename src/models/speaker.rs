use serde::{Deserialize, Serialize};
use std::collections::HashMap;

use crate::models::segment::Segment;

#[derive(Debug, Clone, Copy)]
pub struct EdgeVoice {
    pub id: &'static str,
    pub label: &'static str,
}

pub const EDGE_VOICES: &[EdgeVoice] = &[
    EdgeVoice {
        id: "km-KH-SreymomNeural",
        label: "Sreymom (Female)",
    },
    EdgeVoice {
        id: "km-KH-PisethNeural",
        label: "Piseth (Male)",
    },
    EdgeVoice {
        id: "km-KH-SreymomNeural:soft",
        label: "Sreymom Soft (Warm Female)",
    },
    EdgeVoice {
        id: "km-KH-SreymomNeural:bright",
        label: "Sreymom Bright (Young Female)",
    },
    EdgeVoice {
        id: "km-KH-PisethNeural:narrator",
        label: "Piseth Narrator (Deep Male)",
    },
    EdgeVoice {
        id: "km-KH-PisethNeural:energetic",
        label: "Piseth Energetic (Young Male)",
    },
];

pub const DEFAULT_KHMER_VOICE_PREVIEW_TEXT: &str =
    "សួស្តី! នេះជាសំឡេងខ្មែរសម្រាប់ការបញ្ចូលសំឡេង។";

pub fn edge_voice_label(id: &str) -> &str {
    EDGE_VOICES
        .iter()
        .find(|v| v.id == id)
        .map(|v| v.label)
        .unwrap_or(id)
}

#[derive(Debug, Clone, Copy)]
pub struct SpeakerPalette {
    pub bg_dark: u32,
    pub bg_dark_alpha: f32,
    pub bg_light: u32,
    pub bg_light_alpha: f32,
    pub border: u32,
    pub dot: u32,
    pub text_dark: u32,
    pub text_light: u32,
}

pub const SPEAKER_PALETTE: &[SpeakerPalette] = &[
    SpeakerPalette {
        bg_dark: 0x10b981,
        bg_dark_alpha: 0.22,
        bg_light: 0x10b981,
        bg_light_alpha: 0.16,
        border: 0x10b981,
        dot: 0x10b981,
        text_dark: 0xa7f3d0,
        text_light: 0x065f46,
    },
    SpeakerPalette {
        bg_dark: 0x38bdf8,
        bg_dark_alpha: 0.22,
        bg_light: 0x0ea5e9,
        bg_light_alpha: 0.15,
        border: 0x0ea5e9,
        dot: 0x38bdf8,
        text_dark: 0xbae6fd,
        text_light: 0x075985,
    },
    SpeakerPalette {
        bg_dark: 0xa855f7,
        bg_dark_alpha: 0.22,
        bg_light: 0xa855f7,
        bg_light_alpha: 0.14,
        border: 0xa855f7,
        dot: 0xa855f7,
        text_dark: 0xe9d5ff,
        text_light: 0x6b21a8,
    },
    SpeakerPalette {
        bg_dark: 0xf59e0b,
        bg_dark_alpha: 0.22,
        bg_light: 0xf59e0b,
        bg_light_alpha: 0.18,
        border: 0xf59e0b,
        dot: 0xf59e0b,
        text_dark: 0xfde68a,
        text_light: 0x92400e,
    },
];

pub fn get_speaker_palette(speaker: &str, all_speakers: &[String]) -> SpeakerPalette {
    let target = if speaker.is_empty() {
        "SPEAKER_00"
    } else {
        speaker
    };
    let idx = all_speakers
        .iter()
        .position(|s| s == target)
        .unwrap_or(0);
    SPEAKER_PALETTE[idx % SPEAKER_PALETTE.len()]
}

pub fn matches_speaker_filter(speaker: &str, speaker_filter: Option<&str>) -> bool {
    let Some(filter) = speaker_filter.filter(|f| !f.is_empty()) else {
        return true;
    };
    let resolved = if speaker.is_empty() {
        "SPEAKER_00"
    } else {
        speaker
    };
    resolved == filter
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct VoiceCastProfile {
    pub id: String,
    pub name: String,
    pub default_voice: String,
    pub speaker_voices: HashMap<String, String>,
    #[serde(default)]
    pub updated_at: i64,
}

pub fn builtin_voice_casts() -> Vec<VoiceCastProfile> {
    vec![
        VoiceCastProfile {
            id: "builtin-cdrama".into(),
            name: "C-Drama / Movie (4 Speakers)".into(),
            default_voice: "km-KH-PisethNeural".into(),
            speaker_voices: HashMap::from([
                ("SPEAKER_00".into(), "km-KH-PisethNeural".into()),
                ("SPEAKER_01".into(), "km-KH-SreymomNeural:soft".into()),
                ("SPEAKER_02".into(), "km-KH-PisethNeural:narrator".into()),
                ("SPEAKER_03".into(), "km-KH-SreymomNeural:bright".into()),
            ]),
            updated_at: 0,
        },
        VoiceCastProfile {
            id: "builtin-anime".into(),
            name: "Anime / Action (4 Speakers)".into(),
            default_voice: "km-KH-PisethNeural:energetic".into(),
            speaker_voices: HashMap::from([
                ("SPEAKER_00".into(), "km-KH-PisethNeural:energetic".into()),
                ("SPEAKER_01".into(), "km-KH-SreymomNeural:bright".into()),
                ("SPEAKER_02".into(), "km-KH-PisethNeural".into()),
                ("SPEAKER_03".into(), "km-KH-SreymomNeural".into()),
            ]),
            updated_at: 0,
        },
        VoiceCastProfile {
            id: "builtin-documentary".into(),
            name: "Documentary / Narrator".into(),
            default_voice: "km-KH-PisethNeural:narrator".into(),
            speaker_voices: HashMap::from([
                ("SPEAKER_00".into(), "km-KH-PisethNeural:narrator".into()),
                ("SPEAKER_01".into(), "km-KH-SreymomNeural:soft".into()),
            ]),
            updated_at: 0,
        },
        VoiceCastProfile {
            id: "builtin-podcast".into(),
            name: "News / Podcast (2 Hosts)".into(),
            default_voice: "km-KH-SreymomNeural".into(),
            speaker_voices: HashMap::from([
                ("SPEAKER_00".into(), "km-KH-SreymomNeural".into()),
                ("SPEAKER_01".into(), "km-KH-PisethNeural".into()),
            ]),
            updated_at: 0,
        },
    ]
}

struct GenderRoutingProfile {
    base: &'static str,
    center_hz: f64,
    deep_hz: f64,
    high_hz: f64,
    deep_preset: &'static str,
    high_preset: &'static str,
    palette: [&'static str; 3],
}

const MALE_PROFILE: GenderRoutingProfile = GenderRoutingProfile {
    base: "km-KH-PisethNeural",
    center_hz: 120.0,
    deep_hz: 112.0,
    high_hz: 135.0,
    deep_preset: "km-KH-PisethNeural:narrator",
    high_preset: "km-KH-PisethNeural:energetic",
    palette: [
        "km-KH-PisethNeural:narrator",
        "km-KH-PisethNeural",
        "km-KH-PisethNeural:energetic",
    ],
};

const FEMALE_PROFILE: GenderRoutingProfile = GenderRoutingProfile {
    base: "km-KH-SreymomNeural",
    center_hz: 210.0,
    deep_hz: 198.0,
    high_hz: 225.0,
    deep_preset: "km-KH-SreymomNeural:soft",
    high_preset: "km-KH-SreymomNeural:bright",
    palette: [
        "km-KH-SreymomNeural:soft",
        "km-KH-SreymomNeural",
        "km-KH-SreymomNeural:bright",
    ],
};

fn select_pitch_ranked_presets(
    profile: &GenderRoutingProfile,
    ranked_speakers: &[(String, Option<f64>)],
) -> Vec<&'static str> {
    let count = ranked_speakers.len();
    match count {
        0 => Vec::new(),
        1 => vec![profile.base],
        2 => {
            if let (Some(p0), Some(p1)) = (ranked_speakers[0].1, ranked_speakers[1].1) {
                let is_deep = p0 < profile.deep_hz;
                let is_high = p1 >= profile.high_hz;
                if is_deep && is_high {
                    return vec![profile.deep_preset, profile.high_preset];
                }
                if is_deep {
                    return vec![profile.deep_preset, profile.base];
                }
            }
            vec![profile.base, profile.high_preset]
        }
        _ => (0..count)
            .map(|idx| profile.palette[idx % profile.palette.len()])
            .collect(),
    }
}

pub fn resolve_speaker_voices_from_genders(
    speaker_genders: Option<&HashMap<String, String>>,
    speaker_pitches: Option<&HashMap<String, f64>>,
) -> HashMap<String, String> {
    let mut resolved = HashMap::new();
    let Some(genders) = speaker_genders else {
        return resolved;
    };

    let mut males: Vec<(String, Option<f64>)> = Vec::new();
    let mut females: Vec<(String, Option<f64>)> = Vec::new();

    for (speaker, raw_gender) in genders {
        let g = raw_gender.trim().to_ascii_lowercase();
        let pitch = speaker_pitches
            .and_then(|map| map.get(speaker).copied())
            .filter(|v| v.is_finite());
        match g.as_str() {
            "male" => males.push((speaker.clone(), pitch)),
            "female" => females.push((speaker.clone(), pitch)),
            _ => {}
        }
    }

    for (profile, mut entries) in [(&MALE_PROFILE, males), (&FEMALE_PROFILE, females)] {
        if entries.is_empty() {
            continue;
        }
        entries.sort_by(|a, b| {
            let pa = a.1.unwrap_or(profile.center_hz);
            let pb = b.1.unwrap_or(profile.center_hz);
            pa.total_cmp(&pb).then_with(|| a.0.cmp(&b.0))
        });
        let presets = select_pitch_ranked_presets(profile, &entries);
        for ((spk, _), preset) in entries.into_iter().zip(presets) {
            resolved.insert(spk, preset.to_string());
        }
    }

    resolved
}

pub fn merge_speaker_in_segments(
    segments: &[Segment],
    source_speaker: &str,
    target_speaker: &str,
) -> (Vec<Segment>, usize) {
    let src = source_speaker.trim();
    let dst = target_speaker.trim();
    if src.is_empty() || dst.is_empty() || src == dst {
        return (segments.to_vec(), 0);
    }
    let mut moved = 0;
    let next = segments
        .iter()
        .map(|seg| {
            if seg.speaker == src {
                moved += 1;
                let mut s = seg.clone();
                s.speaker = dst.to_string();
                s
            } else {
                seg.clone()
            }
        })
        .collect();
    (next, moved)
}

pub fn rename_speaker_in_segments(
    segments: &[Segment],
    old_name: &str,
    new_name: &str,
    existing_speakers: &[String],
) -> Result<(Vec<Segment>, usize, String), String> {
    let src = old_name.trim();
    let dst = new_name.trim();
    if src.is_empty() || dst.is_empty() {
        return Err("Speaker name cannot be empty.".to_string());
    }
    if src == dst {
        return Ok((segments.to_vec(), 0, dst.to_string()));
    }
    if existing_speakers.iter().any(|s| s == dst) {
        return Err(format!(
            "\"{dst}\" already exists — use Merge to combine speakers."
        ));
    }
    let mut renamed = 0;
    let next = segments
        .iter()
        .map(|seg| {
            if seg.speaker == src {
                renamed += 1;
                let mut s = seg.clone();
                s.speaker = dst.to_string();
                s
            } else {
                seg.clone()
            }
        })
        .collect();
    Ok((next, renamed, dst.to_string()))
}

pub fn get_speaker_preview_sample_text(segments: &[Segment], speaker: &str) -> String {
    for seg in segments {
        if seg.speaker == speaker {
            let cleaned = seg.km_text.trim();
            if !cleaned.is_empty() {
                return cleaned.chars().take(120).collect();
            }
        }
    }
    DEFAULT_KHMER_VOICE_PREVIEW_TEXT.to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pitch_ranks_same_gender_speakers() {
        let genders = HashMap::from([
            ("SPEAKER_00".into(), "male".into()),
            ("SPEAKER_01".into(), "male".into()),
            ("SPEAKER_02".into(), "female".into()),
        ]);
        let pitches = HashMap::from([
            ("SPEAKER_00".into(), 145.0),
            ("SPEAKER_01".into(), 100.0),
            ("SPEAKER_02".into(), 215.0),
        ]);
        let voices = resolve_speaker_voices_from_genders(Some(&genders), Some(&pitches));
        assert_eq!(voices["SPEAKER_01"], "km-KH-PisethNeural:narrator");
        assert_eq!(voices["SPEAKER_00"], "km-KH-PisethNeural:energetic");
        assert_eq!(voices["SPEAKER_02"], "km-KH-SreymomNeural");
    }
}
