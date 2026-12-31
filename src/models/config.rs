use serde::{Deserialize, Serialize};

use crate::models::speaker::EDGE_VOICES;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ThemeMode {
    Dark,
    Light,
}

impl Default for ThemeMode {
    fn default() -> Self {
        Self::Dark
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum AsrBackend {
    Local,
    Groq,
    Openai,
    Gemini,
}

impl Default for AsrBackend {
    fn default() -> Self {
        Self::Local
    }
}

impl AsrBackend {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Local => "local",
            Self::Groq => "groq",
            Self::Openai => "openai",
            Self::Gemini => "gemini",
        }
    }

    #[allow(dead_code)]
    pub fn label(&self) -> &'static str {
        match self {
            Self::Local => "Local Whisper (Offline)",
            Self::Groq => "Groq Whisper (Cloud)",
            Self::Openai => "OpenAI Whisper (Cloud)",
            Self::Gemini => "Google Gemini (Cloud)",
        }
    }

    pub const ALL: [Self; 4] = [Self::Local, Self::Groq, Self::Openai, Self::Gemini];
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AsrProviderConfig {
    pub model: String,
    pub base_url: String,
    pub api_key: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AsrCloudConfigs {
    pub groq: AsrProviderConfig,
    pub openai: AsrProviderConfig,
    pub gemini: AsrProviderConfig,
}

impl Default for AsrCloudConfigs {
    fn default() -> Self {
        Self {
            groq: AsrProviderConfig {
                model: "whisper-large-v3-turbo".into(),
                base_url: "https://api.groq.com/openai/v1".into(),
                api_key: String::new(),
            },
            openai: AsrProviderConfig {
                model: "whisper-1".into(),
                base_url: "https://api.openai.com/v1".into(),
                api_key: String::new(),
            },
            gemini: AsrProviderConfig {
                model: "gemini-2.5-flash".into(),
                base_url: "https://generativelanguage.googleapis.com/v1beta".into(),
                api_key: String::new(),
            },
        }
    }
}

impl AsrCloudConfigs {
    pub fn get(&self, backend: AsrBackend) -> Option<&AsrProviderConfig> {
        match backend {
            AsrBackend::Local => None,
            AsrBackend::Groq => Some(&self.groq),
            AsrBackend::Openai => Some(&self.openai),
            AsrBackend::Gemini => Some(&self.gemini),
        }
    }

    pub fn get_mut(&mut self, backend: AsrBackend) -> Option<&mut AsrProviderConfig> {
        match backend {
            AsrBackend::Local => None,
            AsrBackend::Groq => Some(&mut self.groq),
            AsrBackend::Openai => Some(&mut self.openai),
            AsrBackend::Gemini => Some(&mut self.gemini),
        }
    }
}

#[allow(dead_code)]
pub struct AsrLocalModelInfo {
    pub value: &'static str,
    pub label: &'static str,
    pub hint: &'static str,
}

pub const ASR_LOCAL_MODELS: &[AsrLocalModelInfo] = &[
    AsrLocalModelInfo {
        value: "tiny",
        label: "Tiny · fastest (75 MB)",
        hint: "≈8× realtime on 4 CPU threads. Rough accuracy — quick drafts only.",
    },
    AsrLocalModelInfo {
        value: "base",
        label: "Base · balanced (145 MB)",
        hint: "≈4× realtime. Fast, but weak on Khmer speech.",
    },
    AsrLocalModelInfo {
        value: "small",
        label: "Small · accurate (480 MB)",
        hint: "≈2× realtime. Best local accuracy that comfortably fits a laptop.",
    },
    AsrLocalModelInfo {
        value: "medium",
        label: "Medium · slow (1.5 GB)",
        hint: "≈4× slower than Small. Better Khmer accuracy, long waits on CPU.",
    },
];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum LlmProvider {
    Gemini,
    Openai,
    Ollama,
}

impl Default for LlmProvider {
    fn default() -> Self {
        Self::Gemini
    }
}

impl LlmProvider {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Gemini => "gemini",
            Self::Openai => "openai",
            Self::Ollama => "ollama",
        }
    }

    #[allow(dead_code)]
    pub fn label(&self) -> &'static str {
        match self {
            Self::Gemini => "Google Gemini",
            Self::Openai => "OpenAI / Compatible API",
            Self::Ollama => "Ollama (Local)",
        }
    }

    pub fn default_base_url(&self) -> &'static str {
        match self {
            Self::Gemini => "https://generativelanguage.googleapis.com/v1beta",
            Self::Openai => "https://api.openai.com/v1",
            Self::Ollama => "http://localhost:11434/v1",
        }
    }

    pub fn default_model(&self) -> &'static str {
        match self {
            Self::Gemini => "gemini-2.5-flash",
            Self::Openai => "gpt-4o-mini",
            Self::Ollama => "gemma3:4b",
        }
    }

    pub fn needs_key(&self) -> bool {
        !matches!(self, Self::Ollama)
    }

    pub const ALL: [Self; 3] = [Self::Gemini, Self::Openai, Self::Ollama];
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum LlmTone {
    Conversational,
    Casual,
    Formal,
    Concise,
}

impl Default for LlmTone {
    fn default() -> Self {
        Self::Conversational
    }
}

impl LlmTone {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Conversational => "conversational",
            Self::Casual => "casual",
            Self::Formal => "formal",
            Self::Concise => "concise",
        }
    }

    #[allow(dead_code)]
    pub fn label(&self) -> &'static str {
        match self {
            Self::Conversational => "Conversational (Natural Khmer)",
            Self::Casual => "Casual / Vlog",
            Self::Formal => "Formal / Documentary",
            Self::Concise => "Concise (Tight Dub Timing)",
        }
    }

    pub const ALL: [Self; 4] = [Self::Conversational, Self::Casual, Self::Formal, Self::Concise];
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LlmProviderEntry {
    pub provider: LlmProvider,
    pub base_url: String,
    pub model: String,
    pub api_key: String,
    #[serde(default = "default_true")]
    pub enabled: bool,
}

impl LlmProviderEntry {
    pub fn default_for(provider: LlmProvider) -> Self {
        Self {
            provider,
            base_url: provider.default_base_url().into(),
            model: provider.default_model().into(),
            api_key: String::new(),
            enabled: matches!(provider, LlmProvider::Gemini),
        }
    }

    pub fn is_configured(&self) -> bool {
        if !self.provider.needs_key() {
            !self.model.trim().is_empty() && !self.base_url.trim().is_empty()
        } else if self.provider == LlmProvider::Openai
            && !self.base_url.trim().starts_with("https://api.openai.com")
        {
            !self.model.trim().is_empty() && !self.base_url.trim().is_empty()
        } else {
            !self.api_key.trim().is_empty()
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LlmConfig {
    pub provider: LlmProvider,
    pub base_url: String,
    pub model: String,
    pub api_key: String,
    pub tone: LlmTone,
    #[serde(default = "default_llm_batch_size")]
    pub batch_size: u32,
    #[serde(default = "default_llm_min_interval_sec")]
    pub min_request_interval_sec: f64,
    #[serde(default = "default_true")]
    pub failover_enabled: bool,
    #[serde(default)]
    pub providers: Vec<LlmProviderEntry>,
}

fn default_llm_batch_size() -> u32 {
    35
}

fn default_llm_min_interval_sec() -> f64 {
    4.5
}

impl LlmConfig {
    /// Ensure all 3 distinct providers exist in `providers` and sync legacy top-level fields.
    pub fn ensure_providers(&mut self) {
        if self.providers.is_empty() {
            for prov in LlmProvider::ALL {
                let mut entry = LlmProviderEntry::default_for(prov);
                if prov == self.provider {
                    entry.base_url = self.base_url.clone();
                    entry.model = self.model.clone();
                    entry.api_key = self.api_key.clone();
                    entry.enabled = true;
                }
                self.providers.push(entry);
            }
        } else {
            for prov in LlmProvider::ALL {
                if !self.providers.iter().any(|e| e.provider == prov) {
                    self.providers.push(LlmProviderEntry::default_for(prov));
                }
            }
        }
    }

    pub fn provider_entry(&self, prov: LlmProvider) -> LlmProviderEntry {
        if let Some(found) = self.providers.iter().find(|e| e.provider == prov) {
            return found.clone();
        }
        let mut entry = LlmProviderEntry::default_for(prov);
        if prov == self.provider {
            entry.base_url = self.base_url.clone();
            entry.model = self.model.clone();
            entry.api_key = self.api_key.clone();
            entry.enabled = true;
        }
        entry
    }

    pub fn select_provider(&mut self, prov: LlmProvider) {
        self.ensure_providers();
        self.sync_active_to_entry();
        let next = self.provider_entry(prov);
        self.provider = prov;
        self.base_url = next.base_url;
        self.model = next.model;
        self.api_key = next.api_key;
        self.min_request_interval_sec = match prov {
            LlmProvider::Gemini => 4.5,
            LlmProvider::Openai | LlmProvider::Ollama => 0.0,
        };
    }

    pub fn sync_active_to_entry(&mut self) {
        self.ensure_providers();
        if let Some(entry) = self.providers.iter_mut().find(|e| e.provider == self.provider) {
            entry.base_url = self.base_url.clone();
            entry.model = self.model.clone();
            entry.api_key = self.api_key.clone();
        }
    }

    pub fn set_provider_enabled(&mut self, prov: LlmProvider, enabled: bool) {
        self.ensure_providers();
        if let Some(entry) = self.providers.iter_mut().find(|e| e.provider == prov) {
            entry.enabled = enabled;
        }
    }

    pub fn move_provider(&mut self, prov: LlmProvider, delta: isize) {
        self.ensure_providers();
        if let Some(idx) = self.providers.iter().position(|e| e.provider == prov) {
            let target = (idx as isize + delta)
                .clamp(0, (self.providers.len().saturating_sub(1)) as isize)
                as usize;
            if target != idx {
                self.providers.swap(idx, target);
            }
        }
    }

    /// Serialize one specific provider in snake_case for live connection verification.
    pub fn provider_to_python_json(&self, prov: LlmProvider) -> serde_json::Value {
        let entry = self.provider_entry(prov);
        serde_json::json!({
            "provider": entry.provider.as_str(),
            "base_url": entry.base_url,
            "model": entry.model,
            "api_key": entry.api_key,
            "tone": self.tone.as_str(),
            "batch_size": self.batch_size.clamp(1, 60),
            "min_request_interval_sec": 0.0,
        })
    }

    /// Serialize in snake_case for the Python pipeline (`KHMER_DUB_LLM_CONFIG`),
    /// including ordered enabled fallback providers when Auto-Failover is active.
    pub fn to_python_json(&self) -> serde_json::Value {
        let mut fallbacks: Vec<serde_json::Value> = Vec::new();
        if self.failover_enabled {
            for entry in &self.providers {
                if entry.provider == self.provider || !entry.enabled || !entry.is_configured() {
                    continue;
                }
                fallbacks.push(serde_json::json!({
                    "provider": entry.provider.as_str(),
                    "base_url": entry.base_url,
                    "model": entry.model,
                    "api_key": entry.api_key,
                }));
            }
        }
        serde_json::json!({
            "provider": self.provider.as_str(),
            "base_url": self.base_url,
            "model": self.model,
            "api_key": self.api_key,
            "tone": self.tone.as_str(),
            "batch_size": self.batch_size.clamp(1, 60),
            "min_request_interval_sec": self.min_request_interval_sec.clamp(0.0, 30.0),
            "fallbacks": fallbacks,
        })
    }
}

impl Default for LlmConfig {
    fn default() -> Self {
        let mut cfg = Self {
            provider: LlmProvider::Gemini,
            base_url: LlmProvider::Gemini.default_base_url().into(),
            model: LlmProvider::Gemini.default_model().into(),
            api_key: String::new(),
            tone: LlmTone::Conversational,
            batch_size: default_llm_batch_size(),
            min_request_interval_sec: default_llm_min_interval_sec(),
            failover_enabled: true,
            providers: Vec::new(),
        };
        cfg.ensure_providers();
        cfg
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SubtitleStyle {
    Classic,
    Softbox,
    Capcut,
    Karaoke,
    Bounce,
    Neon,
    Minimal,
    News,
}

impl Default for SubtitleStyle {
    fn default() -> Self {
        Self::Classic
    }
}

impl SubtitleStyle {
    pub const ALL: [Self; 8] = [
        Self::Classic,
        Self::Softbox,
        Self::Capcut,
        Self::Karaoke,
        Self::Bounce,
        Self::Neon,
        Self::Minimal,
        Self::News,
    ];

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Classic => "classic",
            Self::Softbox => "softbox",
            Self::Capcut => "capcut",
            Self::Karaoke => "karaoke",
            Self::Bounce => "bounce",
            Self::Neon => "neon",
            Self::Minimal => "minimal",
            Self::News => "news",
        }
    }

    pub fn label(&self) -> &'static str {
        match self {
            Self::Classic => "Cinema",
            Self::Softbox => "Soft Box",
            Self::Capcut => "CapCut",
            Self::Karaoke => "Karaoke",
            Self::Bounce => "Bounce",
            Self::Neon => "Neon",
            Self::Minimal => "Minimal",
            Self::News => "News Bar",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SubtitleAnimation {
    None,
    Pop,
    Fade,
    Slide,
    Karaoke,
    Bounce,
}

impl Default for SubtitleAnimation {
    fn default() -> Self {
        Self::None
    }
}

impl SubtitleAnimation {
    pub const ALL: [Self; 6] = [
        Self::None,
        Self::Pop,
        Self::Fade,
        Self::Slide,
        Self::Karaoke,
        Self::Bounce,
    ];

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Pop => "pop",
            Self::Fade => "fade",
            Self::Slide => "slide",
            Self::Karaoke => "karaoke",
            Self::Bounce => "bounce",
        }
    }

    pub fn label(&self) -> &'static str {
        match self {
            Self::None => "None",
            Self::Pop => "Pop-In",
            Self::Fade => "Fade",
            Self::Slide => "Slide Up",
            Self::Karaoke => "Karaoke",
            Self::Bounce => "Bounce",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SubtitlePosition {
    Bottom,
    Middle,
    Top,
    Custom,
}

impl Default for SubtitlePosition {
    fn default() -> Self {
        Self::Bottom
    }
}

impl SubtitlePosition {
    pub const ALL: [Self; 4] = [Self::Bottom, Self::Middle, Self::Top, Self::Custom];

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Bottom => "bottom",
            Self::Middle => "middle",
            Self::Top => "top",
            Self::Custom => "custom",
        }
    }

    pub fn label(&self) -> &'static str {
        match self {
            Self::Bottom => "Bottom",
            Self::Middle => "Middle",
            Self::Top => "Top",
            Self::Custom => "Custom",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SubtitleAlign {
    Left,
    Center,
    Right,
}

impl Default for SubtitleAlign {
    fn default() -> Self {
        Self::Center
    }
}

impl SubtitleAlign {
    pub const ALL: [Self; 3] = [Self::Left, Self::Center, Self::Right];

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Left => "left",
            Self::Center => "center",
            Self::Right => "right",
        }
    }

    pub fn label(&self) -> &'static str {
        match self {
            Self::Left => "Left",
            Self::Center => "Center",
            Self::Right => "Right",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DualSubtitleOrder {
    KmTop,
    SrcTop,
}

impl Default for DualSubtitleOrder {
    fn default() -> Self {
        Self::KmTop
    }
}

impl DualSubtitleOrder {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::KmTop => "km_top",
            Self::SrcTop => "src_top",
        }
    }
}

pub const SUBTITLE_FONTS: &[&str] = &[
    "Kantumruy Pro",
    "Noto Sans Khmer",
    "Battambang",
    "Siemreap",
    "Arial",
    "Inter",
];

pub const SUBTITLE_TEXT_COLORS: &[(&str, u32)] = &[
    ("White", 0xffffff),
    ("Gold", 0xffe04c),
    ("Yellow", 0xfacc15),
    ("Cyan", 0x38bdf8),
    ("Mint", 0x4ade80),
    ("Pink", 0xf472b6),
    ("Orange", 0xfb923c),
    ("Black", 0x000000),
];

pub const SUBTITLE_BOX_COLORS: &[(&str, u32)] = &[
    ("Black", 0x000000),
    ("Charcoal", 0x09090b),
    ("Navy", 0x0f172a),
    ("Crimson", 0x991b1b),
    ("White", 0xffffff),
];

pub const SPEAKER_SUBTITLE_COLORS: &[u32] = &[
    0xffffff, 0xffe04c, 0x38bdf8, 0x4ade80, 0xf472b6, 0xfb923c, 0xc084fc, 0x2dd4bf,
];

fn default_sub_font_name() -> String {
    "Kantumruy Pro".into()
}
fn default_half() -> f64 {
    0.5
}
fn default_sub_custom_y() -> f64 {
    0.86
}
fn default_white_color() -> BlurColor {
    BlurColor(0xffffff)
}
fn default_gold_color() -> BlurColor {
    BlurColor(0xffe04c)
}
fn default_outline_w() -> u32 {
    3
}
fn default_shadow_d() -> u32 {
    1
}
fn default_source_scale() -> f64 {
    0.68
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SubtitleConfig {
    #[serde(default = "default_sub_font_name")]
    pub font_name: String,
    #[serde(default)]
    pub bold: bool,
    #[serde(default)]
    pub italic: bool,
    #[serde(default)]
    pub align: SubtitleAlign,
    #[serde(default = "default_half")]
    pub custom_x: f64,
    #[serde(default = "default_sub_custom_y")]
    pub custom_y: f64,
    #[serde(default = "default_white_color")]
    pub text_color: BlurColor,
    #[serde(default = "default_gold_color")]
    pub highlight_color: BlurColor,
    #[serde(default)]
    pub outline_color: BlurColor,
    #[serde(default = "default_outline_w")]
    pub outline_width: u32,
    #[serde(default = "default_shadow_d")]
    pub shadow_depth: u32,
    #[serde(default)]
    pub box_color: BlurColor,
    #[serde(default)]
    pub box_opacity: f64,
    #[serde(default)]
    pub animation: SubtitleAnimation,
    #[serde(default)]
    pub max_chars_per_line: u32,
    #[serde(default)]
    pub per_speaker_colors: bool,
    #[serde(default)]
    pub dual_order: DualSubtitleOrder,
    #[serde(default = "default_source_scale")]
    pub source_scale: f64,
    #[serde(default)]
    pub chunk_words: u32,
}

impl Default for SubtitleConfig {
    fn default() -> Self {
        Self {
            font_name: default_sub_font_name(),
            bold: false,
            italic: false,
            align: SubtitleAlign::Center,
            custom_x: 0.5,
            custom_y: 0.86,
            text_color: BlurColor(0xffffff),
            highlight_color: BlurColor(0xffe04c),
            outline_color: BlurColor(0x000000),
            outline_width: 3,
            shadow_depth: 1,
            box_color: BlurColor(0x000000),
            box_opacity: 0.0,
            animation: SubtitleAnimation::None,
            max_chars_per_line: 0,
            per_speaker_colors: false,
            dual_order: DualSubtitleOrder::KmTop,
            source_scale: 0.68,
            chunk_words: 0,
        }
    }
}

impl SubtitleConfig {
    /// Returns `(font_size, margin_v, subtitle_box, config)` tuned for one of the 8 built-in presets.
    pub fn preset_bundle(style: SubtitleStyle) -> (u32, u32, bool, Self) {
        let base = Self::default();
        match style {
            SubtitleStyle::Classic => (22, 28, false, base),
            SubtitleStyle::Softbox => (
                22,
                28,
                true,
                Self {
                    box_color: BlurColor(0x09090b),
                    box_opacity: 0.68,
                    outline_width: 1,
                    shadow_depth: 0,
                    animation: SubtitleAnimation::Fade,
                    ..base
                },
            ),
            SubtitleStyle::Capcut => (
                26,
                36,
                false,
                Self {
                    bold: true,
                    text_color: BlurColor(0xffffff),
                    highlight_color: BlurColor(0xffe04c),
                    outline_color: BlurColor(0x000000),
                    outline_width: 5,
                    shadow_depth: 2,
                    box_opacity: 0.0,
                    animation: SubtitleAnimation::Karaoke,
                    ..base
                },
            ),
            SubtitleStyle::Karaoke => (
                26,
                36,
                true,
                Self {
                    bold: true,
                    text_color: BlurColor(0xffffff),
                    highlight_color: BlurColor(0xffe347),
                    outline_color: BlurColor(0x000000),
                    outline_width: 3,
                    shadow_depth: 0,
                    box_color: BlurColor(0x000000),
                    box_opacity: 0.72,
                    animation: SubtitleAnimation::Karaoke,
                    ..base
                },
            ),
            SubtitleStyle::Bounce => (
                28,
                40,
                false,
                Self {
                    bold: true,
                    text_color: BlurColor(0xfacc15),
                    highlight_color: BlurColor(0xffffff),
                    outline_color: BlurColor(0x000000),
                    outline_width: 5,
                    shadow_depth: 3,
                    box_opacity: 0.0,
                    animation: SubtitleAnimation::Bounce,
                    ..base
                },
            ),
            SubtitleStyle::Neon => (
                24,
                34,
                false,
                Self {
                    bold: true,
                    text_color: BlurColor(0xe0f2fe),
                    highlight_color: BlurColor(0x38bdf8),
                    outline_color: BlurColor(0x0284c7),
                    outline_width: 3,
                    shadow_depth: 0,
                    box_opacity: 0.0,
                    animation: SubtitleAnimation::Fade,
                    ..base
                },
            ),
            SubtitleStyle::Minimal => (
                20,
                26,
                false,
                Self {
                    text_color: BlurColor(0xf8fafc),
                    highlight_color: BlurColor(0xf8fafc),
                    outline_color: BlurColor(0x0f172a),
                    outline_width: 1,
                    shadow_depth: 1,
                    box_opacity: 0.0,
                    animation: SubtitleAnimation::Fade,
                    ..base
                },
            ),
            SubtitleStyle::News => (
                22,
                24,
                true,
                Self {
                    bold: true,
                    text_color: BlurColor(0xffffff),
                    highlight_color: BlurColor(0x38bdf8),
                    outline_color: BlurColor(0x0f172a),
                    outline_width: 2,
                    shadow_depth: 0,
                    box_color: BlurColor(0x0f172a),
                    box_opacity: 0.88,
                    animation: SubtitleAnimation::Slide,
                    ..base
                },
            ),
        }
    }

    pub fn to_python_json(
        &self,
        style: SubtitleStyle,
        font_size: u32,
        margin_v: u32,
        position: SubtitlePosition,
        subtitle_box: bool,
    ) -> serde_json::Value {
        let effective_box = subtitle_box || self.box_opacity >= 0.04;
        let effective_box_opacity = if effective_box {
            if self.box_opacity >= 0.04 {
                self.box_opacity.clamp(0.0, 1.0)
            } else {
                0.72
            }
        } else {
            0.0
        };
        serde_json::json!({
            "style": style.as_str(),
            "font_name": self.font_name,
            "font_size": font_size.clamp(12, 64),
            "margin_v": margin_v.clamp(4, 240),
            "position": position.as_str(),
            "align": self.align.as_str(),
            "custom_x": self.custom_x.clamp(0.05, 0.95),
            "custom_y": self.custom_y.clamp(0.06, 0.96),
            "bold": self.bold,
            "italic": self.italic,
            "text_color": self.text_color.to_hex(),
            "highlight_color": self.highlight_color.to_hex(),
            "outline_color": self.outline_color.to_hex(),
            "outline_width": self.outline_width.min(8),
            "shadow_depth": self.shadow_depth.min(6),
            "box": effective_box,
            "box_color": self.box_color.to_hex(),
            "box_opacity": effective_box_opacity,
            "animation": self.animation.as_str(),
            "max_chars_per_line": self.max_chars_per_line.min(80),
            "per_speaker_colors": self.per_speaker_colors,
            "dual_order": self.dual_order.as_str(),
            "source_scale": self.source_scale.clamp(0.45, 1.0),
            "chunk_words": self.chunk_words.min(8),
        })
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SubtitlePreset {
    pub id: String,
    pub name: String,
    pub style: SubtitleStyle,
    pub font_size: u32,
    pub margin_v: u32,
    pub position: SubtitlePosition,
    pub subtitle_box: bool,
    pub config: SubtitleConfig,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum BlurMode {
    Blur,
    Mosaic,
    Box,
    Solid,
}

impl Default for BlurMode {
    fn default() -> Self {
        Self::Blur
    }
}

impl BlurMode {
    pub const ALL: [Self; 4] = [Self::Blur, Self::Mosaic, Self::Box, Self::Solid];

    pub fn label(self) -> &'static str {
        match self {
            Self::Blur => "Gaussian",
            Self::Mosaic => "Mosaic",
            Self::Box => "Box",
            Self::Solid => "Solid",
        }
    }

    pub fn short_badge(self) -> &'static str {
        match self {
            Self::Blur => "BLUR",
            Self::Mosaic => "MOSAIC",
            Self::Box => "BOX",
            Self::Solid => "SOLID",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum BlurShape {
    Rect,
    Rounded,
    Ellipse,
}

impl Default for BlurShape {
    fn default() -> Self {
        Self::Rect
    }
}

impl BlurShape {
    pub const ALL: [Self; 3] = [Self::Rect, Self::Rounded, Self::Ellipse];

    pub fn label(self) -> &'static str {
        match self {
            Self::Rect => "Rect",
            Self::Rounded => "Rounded",
            Self::Ellipse => "Ellipse",
        }
    }
}

/// Copyable RGB hex color (`#RRGGBB`) used by `BlurMode::Solid`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlurColor(pub u32);

impl Default for BlurColor {
    fn default() -> Self {
        Self(0x000000)
    }
}

impl BlurColor {
    pub fn to_hex(self) -> String {
        format!("#{:06x}", self.0 & 0x00ff_ffff)
    }

    pub fn from_hex(s: &str) -> Self {
        let trimmed = s.trim().trim_start_matches('#');
        if trimmed.len() == 6 {
            if let Ok(v) = u32::from_str_radix(trimmed, 16) {
                return Self(v & 0x00ff_ffff);
            }
        }
        Self::default()
    }
}

impl Serialize for BlurColor {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(&self.to_hex())
    }
}

impl<'de> Deserialize<'de> for BlurColor {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let s = String::deserialize(deserializer)?;
        Ok(Self::from_hex(&s))
    }
}

pub const BLUR_SOLID_COLORS: &[(&str, u32)] = &[
    ("Black", 0x000000),
    ("Charcoal", 0x18181b),
    ("Navy", 0x0f172a),
    ("White", 0xffffff),
    ("Crimson", 0xdc2626),
    ("Amber", 0xeab308),
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlurResizeHandle {
    TopLeft,
    Top,
    TopRight,
    Right,
    BottomRight,
    Bottom,
    BottomLeft,
    Left,
}

impl BlurResizeHandle {
    pub const ALL: [Self; 8] = [
        Self::TopLeft,
        Self::Top,
        Self::TopRight,
        Self::Right,
        Self::BottomRight,
        Self::Bottom,
        Self::BottomLeft,
        Self::Left,
    ];

    /// Signed local coordinates `(sx, sy)` in `{-1, 0, +1}`.
    pub fn local_signs(self) -> (i8, i8) {
        match self {
            Self::TopLeft => (-1, -1),
            Self::Top => (0, -1),
            Self::TopRight => (1, -1),
            Self::Right => (1, 0),
            Self::BottomRight => (1, 1),
            Self::Bottom => (0, 1),
            Self::BottomLeft => (-1, 1),
            Self::Left => (-1, 0),
        }
    }

    pub fn is_corner(self) -> bool {
        let (sx, sy) = self.local_signs();
        sx != 0 && sy != 0
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BlurRegion {
    #[serde(default = "default_true")]
    pub enabled: bool,
    pub x: f64,
    pub y: f64,
    pub w: f64,
    pub h: f64,
    /// Rotation angle in degrees clockwise (`-180.0..=180.0`).
    #[serde(default)]
    pub angle: f64,
    #[serde(default)]
    pub mode: BlurMode,
    #[serde(default = "default_blur_strength")]
    pub strength: u32,
    /// Mask opacity in `0.05..=1.0` (1.0 = full strength / solid).
    #[serde(default = "default_blur_opacity")]
    pub opacity: f64,
    /// Mask shape (`rect`, `rounded`, `ellipse`).
    #[serde(default)]
    pub shape: BlurShape,
    /// Soft edge feather radius in pixels (`0..=40`).
    #[serde(default)]
    pub feather: u32,
    /// Blur everything OUTSIDE the mask shape instead of inside.
    #[serde(default)]
    pub invert: bool,
    /// Solid fill color (`#RRGGBB`, used in `BlurMode::Solid`).
    #[serde(default)]
    pub color: BlurColor,
    /// Optional start time in seconds (`None` = active from 0.0s).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub start_time: Option<f64>,
    /// Optional end time in seconds (`None` = active until end of video).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub end_time: Option<f64>,
}

fn default_blur_strength() -> u32 {
    16
}

fn default_blur_opacity() -> f64 {
    1.0
}

impl Default for BlurRegion {
    fn default() -> Self {
        Self {
            enabled: false,
            x: 0.0,
            y: 0.8,
            w: 1.0,
            h: 0.16,
            angle: 0.0,
            mode: BlurMode::Blur,
            strength: 16,
            opacity: 1.0,
            shape: BlurShape::Rect,
            feather: 0,
            invert: false,
            color: BlurColor::default(),
            start_time: None,
            end_time: None,
        }
    }
}

impl BlurRegion {
    /// Ready-to-edit centered blur mask inserted when the user clicks "+ Blur".
    pub fn centered_default() -> Self {
        Self {
            enabled: true,
            x: 0.28,
            y: 0.40,
            w: 0.44,
            h: 0.18,
            angle: 0.0,
            mode: BlurMode::Blur,
            strength: 16,
            opacity: 1.0,
            shape: BlurShape::Rect,
            feather: 0,
            invert: false,
            color: BlurColor::default(),
            start_time: None,
            end_time: None,
        }
    }

    pub fn from_rect(x: f64, y: f64, w: f64, h: f64) -> Self {
        Self {
            enabled: true,
            x,
            y,
            w,
            h,
            ..Self::centered_default()
        }
    }

    pub fn is_active_at(&self, time_sec: f64) -> bool {
        if !self.enabled {
            return false;
        }
        if let Some(s) = self.start_time {
            if time_sec + 0.01 < s {
                return false;
            }
        }
        if let Some(e) = self.end_time {
            if time_sec - 0.01 > e {
                return false;
            }
        }
        true
    }

    pub fn center(&self) -> (f64, f64) {
        (self.x + self.w * 0.5, self.y + self.h * 0.5)
    }

    pub fn rotated_axes(&self) -> ((f32, f32), (f32, f32)) {
        let rad = (self.angle as f32).to_radians();
        let (sin_a, cos_a) = rad.sin_cos();
        ((cos_a, sin_a), (-sin_a, cos_a))
    }
}

/// Exact `ObjectFit::Contain` content rectangle `(x, y, w, h)` of the video inside `stage`.
pub fn compute_video_content_rect(
    stage_x: f32,
    stage_y: f32,
    stage_w: f32,
    stage_h: f32,
    nat_w: u32,
    nat_h: u32,
) -> (f32, f32, f32, f32) {
    if stage_w <= 1.0 || stage_h <= 1.0 || nat_w == 0 || nat_h == 0 {
        return (stage_x, stage_y, stage_w.max(1.0), stage_h.max(1.0));
    }
    let stage_aspect = stage_w / stage_h;
    let vid_aspect = (nat_w as f32) / (nat_h as f32);
    if vid_aspect > stage_aspect {
        // Letterboxed (bars top & bottom)
        let w = stage_w;
        let h = (stage_w / vid_aspect).min(stage_h);
        (stage_x, stage_y + (stage_h - h) * 0.5, w, h)
    } else {
        // Pillarboxed (bars left & right)
        let h = stage_h;
        let w = (stage_h * vid_aspect).min(stage_w);
        (stage_x + (stage_w - w) * 0.5, stage_y, w, h)
    }
}

/// Compute the 4 rotated corner points `[TL, TR, BR, BL]` in screen pixels.
pub fn blur_region_corners_px(
    r: &BlurRegion,
    vx: f32,
    vy: f32,
    vw: f32,
    vh: f32,
) -> [(f32, f32); 4] {
    let (cx_n, cy_n) = r.center();
    let cx = vx + (cx_n as f32) * vw;
    let cy = vy + (cy_n as f32) * vh;
    let hw = (r.w as f32) * vw * 0.5;
    let hh = (r.h as f32) * vh * 0.5;
    let (ux, uy) = r.rotated_axes();
    let pt = |sx: f32, sy: f32| -> (f32, f32) {
        (
            cx + sx * hw * ux.0 + sy * hh * uy.0,
            cy + sx * hw * ux.1 + sy * hh * uy.1,
        )
    };
    [
        pt(-1.0, -1.0), // TL
        pt(1.0, -1.0),  // TR
        pt(1.0, 1.0),   // BR
        pt(-1.0, 1.0),  // BL
    ]
}

/// Compute the 8 resize handle positions plus `(stem_anchor_px, rotate_knob_px)` in screen pixels.
/// Automatically flips the rotate knob to the bottom edge if the top knob would clip past `stage_top`.
pub fn blur_region_handles_px(
    r: &BlurRegion,
    vx: f32,
    vy: f32,
    vw: f32,
    vh: f32,
    stage_top: f32,
) -> ([(BlurResizeHandle, f32, f32); 8], (f32, f32), (f32, f32)) {
    let (cx_n, cy_n) = r.center();
    let cx = vx + (cx_n as f32) * vw;
    let cy = vy + (cy_n as f32) * vh;
    let hw = (r.w as f32) * vw * 0.5;
    let hh = (r.h as f32) * vh * 0.5;
    let (ux, uy) = r.rotated_axes();
    let mut handles = [(BlurResizeHandle::TopLeft, 0.0_f32, 0.0_f32); 8];
    for (i, h) in BlurResizeHandle::ALL.iter().enumerate() {
        let (sx, sy) = h.local_signs();
        let px = cx + (sx as f32) * hw * ux.0 + (sy as f32) * hh * uy.0;
        let py = cy + (sx as f32) * hw * ux.1 + (sy as f32) * hh * uy.1;
        handles[i] = (*h, px, py);
    }

    const ROT_STEM_PX: f32 = 22.0;
    let top_mid = (cx - hh * uy.0, cy - hh * uy.1);
    let top_knob = (top_mid.0 - ROT_STEM_PX * uy.0, top_mid.1 - ROT_STEM_PX * uy.1);
    if top_knob.1 < stage_top + 10.0 {
        let bot_mid = (cx + hh * uy.0, cy + hh * uy.1);
        let bot_knob = (bot_mid.0 + ROT_STEM_PX * uy.0, bot_mid.1 + ROT_STEM_PX * uy.1);
        (handles, bot_mid, bot_knob)
    } else {
        (handles, top_mid, top_knob)
    }
}

/// Exact opposite anchor point in screen pixels kept stationary while dragging `handle`.
pub fn blur_region_opposite_anchor_px(
    r: &BlurRegion,
    handle: BlurResizeHandle,
    vx: f32,
    vy: f32,
    vw: f32,
    vh: f32,
) -> (f32, f32) {
    let (cx_n, cy_n) = r.center();
    let cx = vx + (cx_n as f32) * vw;
    let cy = vy + (cy_n as f32) * vh;
    let hw = (r.w as f32) * vw * 0.5;
    let hh = (r.h as f32) * vh * 0.5;
    let (ux, uy) = r.rotated_axes();
    let (sx, sy) = handle.local_signs();
    (
        cx - (sx as f32) * hw * ux.0 - (sy as f32) * hh * uy.0,
        cy - (sx as f32) * hw * ux.1 - (sy as f32) * hh * uy.1,
    )
}

/// Compute screen-pixel outline polygon for `r.shape` (`Rect`, `Rounded`, or `Ellipse`)
/// rotated by `r.angle`, expanded outward by `inflate_px` (useful for soft feather preview rings).
pub fn blur_region_shape_points_px(
    r: &BlurRegion,
    vx: f32,
    vy: f32,
    vw: f32,
    vh: f32,
    inflate_px: f32,
) -> Vec<(f32, f32)> {
    let (cx_n, cy_n) = r.center();
    let cx = vx + (cx_n as f32) * vw;
    let cy = vy + (cy_n as f32) * vh;
    let hw = ((r.w as f32) * vw * 0.5 + inflate_px).max(1.0);
    let hh = ((r.h as f32) * vh * 0.5 + inflate_px).max(1.0);
    let (ux, uy) = r.rotated_axes();
    let to_screen = |lx: f32, ly: f32| -> (f32, f32) {
        (
            cx + lx * ux.0 + ly * uy.0,
            cy + lx * ux.1 + ly * uy.1,
        )
    };

    match r.shape {
        BlurShape::Rect => vec![
            to_screen(-hw, -hh),
            to_screen(hw, -hh),
            to_screen(hw, hh),
            to_screen(-hw, hh),
        ],
        BlurShape::Ellipse => {
            const STEPS: usize = 40;
            let mut pts = Vec::with_capacity(STEPS);
            for i in 0..STEPS {
                let theta = (i as f32) * std::f32::consts::TAU / (STEPS as f32);
                let (s, c) = theta.sin_cos();
                pts.push(to_screen(hw * c, hh * s));
            }
            pts
        }
        BlurShape::Rounded => {
            // Matches FFmpeg rounded-rect radius `min(W, H) * 0.22` == `min(hw, hh) * 0.44`
            let rad = hw.min(hh) * 0.44;
            let ix = (hw - rad).max(0.0);
            let iy = (hh - rad).max(0.0);
            const ARC_STEPS: usize = 6;
            let corners = [
                (ix, -iy, -std::f32::consts::FRAC_PI_2, 0.0_f32),
                (ix, iy, 0.0_f32, std::f32::consts::FRAC_PI_2),
                (-ix, iy, std::f32::consts::FRAC_PI_2, std::f32::consts::PI),
                (-ix, -iy, std::f32::consts::PI, 1.5 * std::f32::consts::PI),
            ];
            let mut pts = Vec::with_capacity(corners.len() * (ARC_STEPS + 1));
            for (acx, acy, a0, a1) in corners {
                for step in 0..=ARC_STEPS {
                    let t = (step as f32) / (ARC_STEPS as f32);
                    let ang = a0 + (a1 - a0) * t;
                    let (s, c) = ang.sin_cos();
                    pts.push(to_screen(acx + rad * c, acy + rad * s));
                }
            }
            pts
        }
    }
}

/// Exact point-in-rotated-shape test in screen pixel space (`Rect`, `Rounded`, or `Ellipse`).
pub fn point_in_blur_region(
    px: f32,
    py: f32,
    r: &BlurRegion,
    vx: f32,
    vy: f32,
    vw: f32,
    vh: f32,
) -> bool {
    if vw <= 1.0 || vh <= 1.0 {
        return false;
    }
    let (cx_n, cy_n) = r.center();
    let cx = vx + (cx_n as f32) * vw;
    let cy = vy + (cy_n as f32) * vh;
    let hw = (r.w as f32) * vw * 0.5;
    let hh = (r.h as f32) * vh * 0.5;
    if hw <= 0.5 || hh <= 0.5 {
        return false;
    }
    let (ux, uy) = r.rotated_axes();
    let dx = px - cx;
    let dy = py - cy;
    let lx = dx * ux.0 + dy * ux.1;
    let ly = dx * uy.0 + dy * uy.1;
    match r.shape {
        BlurShape::Rect => lx.abs() <= hw && ly.abs() <= hh,
        BlurShape::Ellipse => {
            let nx = lx / hw;
            let ny = ly / hh;
            nx * nx + ny * ny <= 1.0
        }
        BlurShape::Rounded => {
            let rad = hw.min(hh) * 0.44;
            let qx = (lx.abs() - (hw - rad)).max(0.0);
            let qy = (ly.abs() - (hh - rad)).max(0.0);
            qx * qx + qy * qy <= rad * rad + 1e-3
        }
    }
}

/// Wrap any angle in degrees into `[-180.0, 180.0]`.
pub fn wrap_blur_angle(deg: f64) -> f64 {
    if !deg.is_finite() {
        return 0.0;
    }
    let mut a = (deg + 180.0).rem_euclid(360.0) - 180.0;
    if (a + 180.0).abs() < 1e-6 {
        a = 180.0;
    }
    (a * 10.0).round() / 10.0
}

/// Snap a raw rotation angle:
/// - `alt_bypass`: no snap (0.1° precision).
/// - `shift_15`: hard snap every 15°.
/// - default: magnetic soft-snap within ±3.5° of 0°, ±45°, ±90°, ±135°, ±180°.
pub fn snap_blur_angle(raw_deg: f64, shift_15: bool, alt_bypass: bool) -> f64 {
    let wrapped = wrap_blur_angle(raw_deg);
    if alt_bypass {
        return wrapped;
    }
    if shift_15 {
        return wrap_blur_angle((wrapped / 15.0).round() * 15.0);
    }
    const CARDINALS: [f64; 9] = [-180.0, -135.0, -90.0, -45.0, 0.0, 45.0, 90.0, 135.0, 180.0];
    for target in CARDINALS {
        if (wrapped - target).abs() <= 3.5 {
            return if target == -180.0 { 180.0 } else { target };
        }
    }
    wrapped
}

/// True opposite-anchor rotated resize. Keeps `anchor_px` fixed in screen space while dragging
/// `handle` to `mouse_px`. Holding `preserve_aspect` locks aspect ratio on corner handles.
pub fn resize_blur_region_rotated(
    initial: BlurRegion,
    handle: BlurResizeHandle,
    anchor_px: (f32, f32),
    mouse_px: (f32, f32),
    vx: f32,
    vy: f32,
    vw: f32,
    vh: f32,
    preserve_aspect: bool,
) -> BlurRegion {
    if vw <= 1.0 || vh <= 1.0 {
        return initial;
    }
    let (sx, sy) = handle.local_signs();
    let (ux, uy) = initial.rotated_axes();
    let dx = mouse_px.0 - anchor_px.0;
    let dy = mouse_px.1 - anchor_px.1;
    let proj_x = dx * ux.0 + dy * ux.1;
    let proj_y = dx * uy.0 + dy * uy.1;

    let init_w_px = (initial.w as f32) * vw;
    let init_h_px = (initial.h as f32) * vh;
    let min_w_px = (0.03 * vw).max(12.0).min(vw);
    let min_h_px = (0.03 * vh).max(12.0).min(vh);

    let mut new_w_px = if sx != 0 {
        ((sx as f32) * proj_x).clamp(min_w_px, vw)
    } else {
        init_w_px
    };
    let mut new_h_px = if sy != 0 {
        ((sy as f32) * proj_y).clamp(min_h_px, vh)
    } else {
        init_h_px
    };

    if preserve_aspect && handle.is_corner() && init_h_px > 1.0 && init_w_px > 1.0 {
        let aspect = init_w_px / init_h_px;
        let rw = new_w_px / init_w_px;
        let rh = new_h_px / init_h_px;
        if rw >= rh {
            new_h_px = (new_w_px / aspect).clamp(min_h_px, vh);
            new_w_px = (new_h_px * aspect).clamp(min_w_px, vw);
        } else {
            new_w_px = (new_h_px * aspect).clamp(min_w_px, vw);
            new_h_px = (new_w_px / aspect).clamp(min_h_px, vh);
        }
    }

    let new_cx_px = anchor_px.0
        + 0.5 * (sx as f32) * new_w_px * ux.0
        + 0.5 * (sy as f32) * new_h_px * uy.0;
    let new_cy_px = anchor_px.1
        + 0.5 * (sx as f32) * new_w_px * ux.1
        + 0.5 * (sy as f32) * new_h_px * uy.1;

    let new_w = ((new_w_px / vw) as f64).clamp(0.03, 1.0);
    let new_h = ((new_h_px / vh) as f64).clamp(0.03, 1.0);
    let new_cx = (((new_cx_px - vx) / vw) as f64).clamp(0.02, 0.98);
    let new_cy = (((new_cy_px - vy) / vh) as f64).clamp(0.02, 0.98);

    let (x, y) = if initial.angle.abs() < 0.05 {
        let cx_clamped = new_cx.clamp(new_w * 0.5, 1.0 - new_w * 0.5);
        let cy_clamped = new_cy.clamp(new_h * 0.5, 1.0 - new_h * 0.5);
        (cx_clamped - new_w * 0.5, cy_clamped - new_h * 0.5)
    } else {
        (new_cx - new_w * 0.5, new_cy - new_h * 0.5)
    };

    BlurRegion {
        x: (x * 10000.0).round() / 10000.0,
        y: (y * 10000.0).round() / 10000.0,
        w: (new_w * 10000.0).round() / 10000.0,
        h: (new_h * 10000.0).round() / 10000.0,
        ..initial
    }
}

pub struct BlurRegionPreset {
    pub key: &'static str,
    pub label: &'static str,
    pub x: f64,
    pub y: f64,
    pub w: f64,
    pub h: f64,
}

pub const BLUR_REGION_PRESETS: &[BlurRegionPreset] = &[
    BlurRegionPreset {
        key: "bottom-sub",
        label: "Bottom Sub",
        x: 0.0,
        y: 0.8,
        w: 1.0,
        h: 0.16,
    },
    BlurRegionPreset {
        key: "top-left",
        label: "Top Logo",
        x: 0.02,
        y: 0.02,
        w: 0.24,
        h: 0.1,
    },
    BlurRegionPreset {
        key: "top-right",
        label: "Top Right",
        x: 0.74,
        y: 0.02,
        w: 0.24,
        h: 0.1,
    },
    BlurRegionPreset {
        key: "center",
        label: "Center",
        x: 0.28,
        y: 0.40,
        w: 0.44,
        h: 0.18,
    },
];

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CutRange {
    pub start: f64,
    pub end: f64,
}

pub fn merge_cut_ranges(ranges: &[CutRange], duration: f64) -> Vec<CutRange> {
    let max_dur = if duration.is_finite() && duration > 0.0 {
        duration
    } else {
        f64::INFINITY
    };
    let mut cleaned: Vec<CutRange> = ranges
        .iter()
        .map(|r| CutRange {
            start: r.start.clamp(0.0, max_dur),
            end: r.end.clamp(0.0, max_dur),
        })
        .filter(|r| r.end - r.start >= 0.05)
        .collect();
    cleaned.sort_by(|a, b| a.start.total_cmp(&b.start).then_with(|| a.end.total_cmp(&b.end)));

    if cleaned.is_empty() {
        return Vec::new();
    }
    let mut merged = vec![cleaned[0]];
    for cur in cleaned.into_iter().skip(1) {
        let prev = merged.last_mut().unwrap();
        if cur.start <= prev.end + 0.02 {
            prev.end = prev.end.max(cur.end);
        } else {
            merged.push(cur);
        }
    }
    merged
        .into_iter()
        .map(|r| CutRange {
            start: (r.start * 100.0).round() / 100.0,
            end: (r.end * 100.0).round() / 100.0,
        })
        .collect()
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GlossaryEntry {
    pub id: String,
    pub source: String,
    pub target: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct StudioToolDefaults {
    #[serde(default)]
    pub asr_backend: AsrBackend,
    #[serde(default = "default_asr_model")]
    pub asr_model: String,
    #[serde(default = "default_source_lang")]
    pub source_lang: String,
    #[serde(default)]
    pub diarize: bool,
    #[serde(default)]
    pub num_speakers: String,
    #[serde(default = "default_translate_backend")]
    pub translate_backend: String,
    #[serde(default = "default_tts_backend")]
    pub tts_backend: String,
    #[serde(default = "default_tts_voice")]
    pub tts_voice: String,
    #[serde(default)]
    pub bg_volume: f64,
    #[serde(default)]
    pub duck: bool,
    #[serde(default)]
    pub remove_vocals: bool,
    #[serde(default = "default_dub_volume")]
    pub dub_volume: f64,
    #[serde(default)]
    pub normalize_dub: bool,
    #[serde(default = "default_true")]
    pub fit_gaps: bool,
    #[serde(default = "default_true")]
    pub match_delivery: bool,
    #[serde(default = "default_subtitle_format")]
    pub subtitle_format: String,
    #[serde(default)]
    pub dual_subtitles: bool,
    #[serde(default)]
    pub burn_subtitles: bool,
    #[serde(default = "default_sub_font_size")]
    pub subtitle_font_size: u32,
    #[serde(default = "default_sub_margin_v")]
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
    #[serde(default = "default_true")]
    pub show_subtitle_overlay: bool,
    #[serde(default)]
    pub dock_collapsed: bool,
}

fn default_asr_model() -> String {
    "base".into()
}
fn default_source_lang() -> String {
    "zh".into()
}
fn default_translate_backend() -> String {
    "nllb".into()
}
fn default_tts_backend() -> String {
    "edge".into()
}
fn default_tts_voice() -> String {
    EDGE_VOICES[0].id.into()
}
fn default_dub_volume() -> f64 {
    1.0
}
fn default_true() -> bool {
    true
}
fn default_subtitle_format() -> String {
    "none".into()
}
fn default_sub_font_size() -> u32 {
    20
}
fn default_sub_margin_v() -> u32 {
    28
}

impl Default for StudioToolDefaults {
    fn default() -> Self {
        Self {
            asr_backend: AsrBackend::Local,
            asr_model: default_asr_model(),
            source_lang: default_source_lang(),
            diarize: false,
            num_speakers: String::new(),
            translate_backend: default_translate_backend(),
            tts_backend: default_tts_backend(),
            tts_voice: default_tts_voice(),
            bg_volume: 0.0,
            duck: false,
            remove_vocals: false,
            dub_volume: 1.0,
            normalize_dub: false,
            fit_gaps: true,
            match_delivery: true,
            subtitle_format: default_subtitle_format(),
            dual_subtitles: false,
            burn_subtitles: false,
            subtitle_font_size: 20,
            subtitle_margin_v: 28,
            subtitle_box: false,
            subtitle_position: SubtitlePosition::Bottom,
            subtitle_style: SubtitleStyle::Classic,
            subtitle_config: SubtitleConfig::default(),
            soft_subtitles: false,
            show_subtitle_overlay: true,
            dock_collapsed: false,
        }
    }
}

pub const SOURCE_LANGUAGES: &[(&str, &str)] = &[
    ("auto", "Auto-detect"),
    ("en", "English (en)"),
    ("zh", "Chinese (zh)"),
    ("km", "Khmer (km)"),
    ("th", "Thai (th)"),
    ("ja", "Japanese (ja)"),
    ("ko", "Korean (ko)"),
    ("vi", "Vietnamese (vi)"),
    ("id", "Indonesian (id)"),
    ("ms", "Malay (ms)"),
    ("hi", "Hindi (hi)"),
    ("fr", "French (fr)"),
    ("de", "German (de)"),
    ("es", "Spanish (es)"),
    ("ru", "Russian (ru)"),
    ("ar", "Arabic (ar)"),
];

pub const TRANSLATE_BACKENDS: &[(&str, &str)] = &[
    ("nllb", "NLLB-200 (Offline)"),
    ("google", "Google Translate (Online)"),
    ("llm", "LLM Context (AI)"),
    ("mymemory", "MyMemory (Online)"),
];

pub const TTS_BACKENDS: &[(&str, &str)] = &[
    ("edge", "Edge Neural TTS (Free)"),
    ("gemini", "Gemini Neural TTS (AI · 12 Voices)"),
];

/// Normalize legacy saved TTS backend IDs (e.g. retired `gtts`/`mms`) to a supported neural engine.
pub fn normalize_tts_backend(raw: &str) -> String {
    match raw.trim().to_ascii_lowercase().as_str() {
        "gemini" => "gemini".to_string(),
        _ => "edge".to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes_retired_tts_backends_to_edge() {
        assert_eq!(normalize_tts_backend("edge"), "edge");
        assert_eq!(normalize_tts_backend("gemini"), "gemini");
        assert_eq!(normalize_tts_backend("gtts"), "edge");
        assert_eq!(normalize_tts_backend("mms"), "edge");
        assert_eq!(normalize_tts_backend(""), "edge");
    }

    #[test]
    fn merges_overlapping_cut_ranges() {
        let merged = merge_cut_ranges(
            &[
                CutRange { start: 5.0, end: 8.0 },
                CutRange { start: 0.0, end: 2.0 },
                CutRange { start: 1.99, end: 3.5 },
            ],
            10.0,
        );
        assert_eq!(
            merged,
            vec![
                CutRange { start: 0.0, end: 3.5 },
                CutRange { start: 5.0, end: 8.0 },
            ]
        );
    }

    #[test]
    fn llm_config_deserializes_legacy_json_and_exports_snake_case() {
        let legacy = r#"{"provider":"gemini","baseUrl":"https://example.test","model":"gemini-2.5-flash","apiKey":"secret","tone":"conversational"}"#;
        let cfg: LlmConfig = serde_json::from_str(legacy).expect("legacy config should parse");
        assert_eq!(cfg.batch_size, 35);
        assert!((cfg.min_request_interval_sec - 4.5).abs() < 0.001);

        let py = cfg.to_python_json();
        assert_eq!(py["api_key"], "secret");
        assert_eq!(py["base_url"], "https://example.test");
        assert_eq!(py["batch_size"], 35);
        assert_eq!(py["min_request_interval_sec"], 4.5);
    }

    #[test]
    fn llm_config_exports_enabled_fallback_providers_in_order() {
        let mut cfg = LlmConfig::default();
        cfg.api_key = "gem-key".into();
        cfg.sync_active_to_entry();
        cfg.select_provider(LlmProvider::Openai);
        cfg.api_key = "or-key".into();
        cfg.sync_active_to_entry();
        cfg.set_provider_enabled(LlmProvider::Openai, true);
        cfg.set_provider_enabled(LlmProvider::Ollama, true);
        cfg.select_provider(LlmProvider::Gemini);

        let py = cfg.to_python_json();
        let fallbacks = py["fallbacks"].as_array().expect("fallbacks array");
        assert_eq!(fallbacks.len(), 2);
        assert_eq!(fallbacks[0]["provider"], "openai");
        assert_eq!(fallbacks[1]["provider"], "ollama");
    }

    #[test]
    fn compute_video_content_rect_handles_letterbox_and_pillarbox() {
        // 16:9 video inside 400x400 square stage -> letterboxed 400x225 centered at y=87.5
        let (x, y, w, h) = compute_video_content_rect(10.0, 20.0, 400.0, 400.0, 1920, 1080);
        assert!((x - 10.0).abs() < 0.01);
        assert!((y - 107.5).abs() < 0.01);
        assert!((w - 400.0).abs() < 0.01);
        assert!((h - 225.0).abs() < 0.01);

        // 9:16 portrait video inside 800x400 wide stage -> pillarboxed 225x400 centered at x=287.5
        let (px, py, pw, ph) = compute_video_content_rect(0.0, 0.0, 800.0, 400.0, 1080, 1920);
        assert!((px - 287.5).abs() < 0.01);
        assert!((py - 0.0).abs() < 0.01);
        assert!((pw - 225.0).abs() < 0.01);
        assert!((ph - 400.0).abs() < 0.01);
    }

    #[test]
    fn rotated_blur_hit_test_and_opposite_anchor_resize() {
        // 1000x1000 video rect, 200x100 box centered at (500, 500) rotated 90° clockwise ->
        // visually becomes 100 wide x 200 tall!
        let r = BlurRegion {
            angle: 90.0,
            ..BlurRegion::from_rect(0.4, 0.45, 0.2, 0.1)
        };
        // Point (500, 590) is 90px below center -> inside rotated 200px tall box!
        assert!(point_in_blur_region(500.0, 590.0, &r, 0.0, 0.0, 1000.0, 1000.0));
        // Point (590, 500) is 90px right of center -> outside rotated 100px wide box!
        assert!(!point_in_blur_region(590.0, 500.0, &r, 0.0, 0.0, 1000.0, 1000.0));

        // Ellipse shape excludes far corner of bounding box, includes center & axis points
        let ell = BlurRegion {
            shape: BlurShape::Ellipse,
            ..BlurRegion::from_rect(0.4, 0.4, 0.2, 0.2)
        };
        assert!(point_in_blur_region(500.0, 500.0, &ell, 0.0, 0.0, 1000.0, 1000.0));
        assert!(!point_in_blur_region(405.0, 405.0, &ell, 0.0, 0.0, 1000.0, 1000.0));
        assert_eq!(blur_region_shape_points_px(&ell, 0.0, 0.0, 1000.0, 1000.0, 0.0).len(), 40);

        // Color & legacy JSON round-trip with defaults
        let legacy: BlurRegion = serde_json::from_str(
            r#"{"enabled":true,"x":0.1,"y":0.2,"w":0.3,"h":0.4,"mode":"blur","strength":16}"#,
        )
        .expect("legacy blur json should parse");
        assert!((legacy.opacity - 1.0).abs() < 0.001);
        assert_eq!(legacy.shape, BlurShape::Rect);
        assert_eq!(legacy.feather, 0);
        assert!(!legacy.invert);
        assert_eq!(legacy.color, BlurColor(0x000000));
        assert_eq!(BlurColor(0x0f172a).to_hex(), "#0f172a");
        assert_eq!(BlurColor::from_hex("#0F172A"), BlurColor(0x0f172a));

        // Active time range gating
        let timed = BlurRegion {
            start_time: Some(5.0),
            end_time: Some(10.0),
            ..BlurRegion::centered_default()
        };
        assert!(!timed.is_active_at(4.5));
        assert!(timed.is_active_at(5.0));
        assert!(timed.is_active_at(7.5));
        assert!(!timed.is_active_at(10.5));

        // Dragging local Right handle (which points DOWN at 90° CW) down by +100px
        // should keep local Left midpoint (500, 400) pinned and grow w from 0.2 -> 0.3!
        let anchor = blur_region_opposite_anchor_px(
            &r,
            BlurResizeHandle::Right,
            0.0,
            0.0,
            1000.0,
            1000.0,
        );
        assert!((anchor.0 - 500.0).abs() < 0.1);
        assert!((anchor.1 - 400.0).abs() < 0.1);

        let resized = resize_blur_region_rotated(
            r,
            BlurResizeHandle::Right,
            anchor,
            (500.0, 700.0),
            0.0,
            0.0,
            1000.0,
            1000.0,
            false,
        );
        assert!((resized.w - 0.3).abs() < 0.002);
        assert!((resized.h - 0.1).abs() < 0.002);
        let new_anchor = blur_region_opposite_anchor_px(
            &resized,
            BlurResizeHandle::Right,
            0.0,
            0.0,
            1000.0,
            1000.0,
        );
        assert!((new_anchor.0 - anchor.0).abs() < 0.5);
        assert!((new_anchor.1 - anchor.1).abs() < 0.5);
    }

    #[test]
    fn snap_blur_angle_snaps_cardinals_and_shift_15() {
        assert_eq!(snap_blur_angle(2.5, false, false), 0.0);
        assert_eq!(snap_blur_angle(-88.0, false, false), -90.0);
        assert_eq!(snap_blur_angle(43.0, false, false), 45.0);
        assert_eq!(snap_blur_angle(22.0, false, false), 22.0);
        assert_eq!(snap_blur_angle(22.0, true, false), 15.0);
        assert_eq!(snap_blur_angle(23.0, true, false), 30.0);
        assert_eq!(snap_blur_angle(2.5, false, true), 2.5);
        assert_eq!(snap_blur_angle(195.0, false, true), -165.0);
    }
}
