pub mod header;
pub mod modals;
pub mod monitor_pane;
pub mod script_pane;
pub mod timeline_dock;
pub mod widgets;

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use gpui_kit::component::input::{InputEvent, InputState};
use gpui_kit::component::notification::Notification;
use gpui_kit::component::{h_resizable, resizable_panel, v_resizable, ResizableState, WindowExt as _};
use gpui_kit::*;

use crate::backend::{self, StudioStorage};
use crate::media::{
    compute_blur_fingerprint, render_blurred_frame, AudioPreviewPlayer, VideoFrameData, VideoPlayer,
};
use crate::models::*;
use crate::theme::{apply_studio_theme, StudioPalette, StudioTokens, KHMER_FONT_FAMILY};

gpui_kit::actions!(
    studio,
    [
        PlayPause,
        UndoEdit,
        RedoEdit,
        JumpNextWarning,
        PrevLine,
        NextLine,
        SeekBack,
        SeekForward,
        PreviewActiveLine,
        FocusSearch,
        CloseOverlay,
    ]
);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MonitorMode {
    Original,
    Dubbed,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SettingsTab {
    General,
    Paths,
    Asr,
    Llm,
    Runtime,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToolsTab {
    Audio,
    Subtitles,
    Video,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LlmHealthState {
    Idle,
    Testing,
    Ready { latency_ms: u64, sample: String },
    Error(String),
}

#[allow(dead_code)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ActiveMenu {
    Project,
    Tools,
    SourceLang,
    AsrBackend,
    AsrModel,
    TranslateBackend,
    TtsBackend,
    PlaybackRate,
    MixPresets,
    SubFormat,
    SubFontSize,
    SubMargin,
    SubFont,
    SubAnimation,
    VoiceCast,
    SpeakerVoice(String),
    MergeSpeaker(String),
    RowSpeaker(usize),
    RowActions(usize),
    EmbeddedSubTrack,
}

#[derive(Debug, Clone)]
pub enum TimelineDragKind {
    Move {
        idx: usize,
        initial_start: f64,
        duration: f64,
        origin_x: f32,
        recorded_undo: bool,
    },
    TrimStart {
        idx: usize,
        initial_start: f64,
        initial_end: f64,
        origin_x: f32,
        recorded_undo: bool,
    },
    TrimEnd {
        idx: usize,
        initial_start: f64,
        initial_end: f64,
        origin_x: f32,
        recorded_undo: bool,
    },
    Scrub,
    MinimapScrub,
    MonitorScrub,
    BgVolumeSlider,
    DubVolumeSlider,
    BlurMove {
        idx: usize,
        origin_x: f32,
        origin_y: f32,
        initial_x: f64,
        initial_y: f64,
    },
    BlurResize {
        idx: usize,
        handle: BlurResizeHandle,
        anchor_px: (f32, f32),
        initial: BlurRegion,
    },
    BlurRotate {
        idx: usize,
        center_px: (f32, f32),
        start_mouse_rad: f64,
        initial_angle: f64,
    },
    BlurDraw {
        idx: usize,
        origin_norm: (f64, f64),
    },
    BlurStrengthSlider {
        idx: usize,
    },
    BlurOpacitySlider {
        idx: usize,
    },
    BlurFeatherSlider {
        idx: usize,
    },
    BlurAngleSlider {
        idx: usize,
    },
    SubtitleMove {
        origin_x: f32,
        origin_y: f32,
        initial_x: f64,
        initial_y: f64,
    },
    SubtitleSizeSlider,
    SubtitleOutlineSlider,
    SubtitleShadowSlider,
    SubtitleBoxOpacitySlider,
    SubtitleMarginSlider,
    SubtitleMaxCharsSlider,
}

#[derive(Debug, Default, Clone)]
pub struct ScriptMetricsSnapshot {
    pub rev: u64,
    pub seg_len: usize,
    pub preview_len: usize,
    pub custom_spk_len: usize,
    pub search_query: String,
    pub warnings_only: bool,
    pub speaker_filter: Option<String>,
    pub speakers: Vec<String>,
    pub speaker_counts: HashMap<String, usize>,
    pub warning_indices: Vec<usize>,
    pub filtered_rows: Vec<usize>,
    pub translated_count: usize,
    pub timing_issues: usize,
}

pub struct StudioApp {
    pub focus_handle: FocusHandle,
    pub storage: StudioStorage,
    pub theme: ThemeMode,

    // Media & paths
    pub video_path: String,
    pub output_path: String,
    pub translated_json_path: String,
    pub finished_video: String,
    pub finished_subtitles: String,

    // Pipeline & tool settings
    pub asr_backend: AsrBackend,
    pub asr_model: String,
    pub asr_cloud_configs: AsrCloudConfigs,
    pub source_lang: String,
    pub diarize: bool,
    pub num_speakers: String,
    pub translate_backend: String,
    pub tts_backend: String,
    pub tts_voice: String,
    pub bg_volume: f64,
    pub duck: bool,
    pub remove_vocals: bool,
    pub dub_volume: f64,
    pub normalize_dub: bool,
    pub fit_gaps: bool,
    pub match_delivery: bool,
    pub subtitle_format: String,
    pub dual_subtitles: bool,
    pub burn_subtitles: bool,
    pub subtitle_font_size: u32,
    pub subtitle_margin_v: u32,
    pub subtitle_box: bool,
    pub subtitle_position: SubtitlePosition,
    pub subtitle_style: SubtitleStyle,
    pub subtitle_config: SubtitleConfig,
    pub soft_subtitles: bool,
    pub show_safe_zones: bool,
    pub subtitle_presets: Vec<SubtitlePreset>,
    pub subtitle_center_snap: bool,
    pub burning_subtitles_only: bool,
    pub blur_regions: Vec<BlurRegion>,
    pub selected_blur_idx: Option<usize>,
    pub blur_draw_mode: bool,
    pub blur_center_snap: (bool, bool),
    pub show_subtitle_overlay: bool,
    pub dock_collapsed: bool,

    // Script & speakers
    pub segments: Vec<Segment>,
    pub undo_stack: Vec<Vec<Segment>>,
    pub redo_stack: Vec<Vec<Segment>>,
    pub embedded_subs: Vec<EmbeddedSubtitleStream>,
    pub selected_sub_stream: usize,
    pub importing_subs: bool,
    pub custom_speakers: Vec<String>,
    pub speaker_voices: HashMap<String, String>,
    pub speaker_voices_edited: bool,
    pub voice_profiles: Vec<VoiceCastProfile>,
    pub renaming_speaker: Option<String>,
    pub previewing_speaker: Option<String>,
    pub previewing_idx: Option<usize>,
    pub preview_all_running: bool,
    pub preview_all_stop: Arc<AtomicBool>,
    pub preview_meta: HashMap<usize, PreviewMeta>,
    pub retranslating: bool,
    pub retranslating_idx: Option<usize>,
    pub mix_preview_loading: bool,
    pub mix_preview_playing: bool,
    pub mix_preview_saved_mute: Option<bool>,
    pub last_mix_sync_at: Option<Instant>,
    pub tuning_row_idx: Option<usize>,

    // Pipeline runtime state
    pub running: bool,
    pub running_mode: Option<String>,
    pub can_retry_translate: bool,
    pub current_step: u32,
    pub status_label: String,
    pub run_started_at: Option<Instant>,
    pub run_elapsed_sec: u64,
    pub live_stage_detail: Option<String>,
    pub live_sub_fraction: Option<f64>,
    pub logs: Vec<String>,
    pub error_msg: String,
    pub render_qc: Option<RenderQc>,

    // Environment & updates
    pub env_status: Option<EnvStatus>,
    pub setup_checking: bool,
    pub setup_installing: Option<String>,
    pub setup_step: String,
    pub setup_detail: String,
    pub setup_show_logs: bool,
    pub setup_logs: Vec<String>,
    pub setup_error: String,
    pub setup_auto_prompted: bool,
    pub update_info: Option<UpdateInfo>,
    pub checking_update: bool,
    pub installing_update: bool,
    pub update_progress: Option<UpdateProgress>,
    pub update_error: String,
    pub update_ready_exe: Option<String>,
    pub skipped_update_version: String,

    // Studio UI state
    pub monitor_mode: MonitorMode,
    pub active_index: Option<usize>,
    pub search_query: String,
    pub warnings_only: bool,
    pub speaker_filter: Option<String>,
    pub show_replace_bar: bool,
    pub find_text: String,
    pub replace_text: String,
    pub show_speaker_bar: bool,
    pub active_menu: Option<ActiveMenu>,
    pub active_menu_anchor: Option<Point<Pixels>>,
    pub show_logs_drawer: bool,
    pub show_batch_drawer: bool,
    pub show_glossary_modal: bool,
    pub show_manual_translate_modal: bool,
    pub manual_translate_batch_idx: usize,
    pub manual_translate_prompt_mode: ManualTranslatePromptMode,
    pub show_settings_modal: bool,
    pub settings_tab: SettingsTab,
    pub tools_tab: ToolsTab,
    pub show_setup_wizard: bool,
    pub show_save_profile_modal: bool,
    pub show_update_modal: bool,

    // Persisted collections
    pub recent_sessions: Vec<StudioSession>,
    pub glossary_entries: Vec<GlossaryEntry>,
    pub llm_config: LlmConfig,
    pub llm_health: HashMap<LlmProvider, LlmHealthState>,

    // Batch queue
    pub batch_queue: Vec<BatchQueueItem>,
    pub batch_mode: String,
    pub batch_output_dir: String,
    pub batch_include_subfolders: bool,
    pub batch_skip_existing: bool,
    pub batch_use_sidecars: bool,
    pub batch_auto_retry: bool,
    pub batch_per_episode_auto_voices: bool,
    pub batch_filter: BatchFilter,
    pub batch_running: bool,
    pub batch_stop: Arc<AtomicBool>,
    pub batch_cancel_now: Arc<AtomicBool>,
    pub batch_started_at: Option<Instant>,
    pub batch_item_started_at: Option<Instant>,
    pub batch_item_elapsed_sec: u64,
    pub batch_active_item_id: Option<String>,

    // Native GStreamer Video / Audio
    pub video_player: VideoPlayer,
    pub audio_player: AudioPreviewPlayer,
    pub current_frame: Option<Arc<RenderImage>>,
    pub current_frame_raw: Option<VideoFrameData>,
    pub blurred_frame_cache: Option<(u64, Arc<RenderImage>)>,
    pub stale_frames: Vec<Arc<RenderImage>>,
    pub is_playing: bool,
    pub current_time: f64,
    pub video_duration: f64,
    pub playback_rate: f64,
    pub is_muted: bool,
    pub video_natural_size: (u32, u32),
    pub waveform_peaks: Vec<f64>,
    pub waveform_duration: f64,

    // Video cut/trim & timeline
    pub cut_ranges: Vec<CutRange>,
    pub pending_cut_start: Option<f64>,
    pub cutting_video: bool,
    pub px_per_sec: f32,
    pub timeline_snap: bool,
    pub timeline_follow: bool,
    pub timeline_drag: Option<TimelineDragKind>,
    pub snap_guide_time: Option<f64>,
    pub timeline_bounds: Bounds<Pixels>,
    pub timeline_viewport_bounds: Bounds<Pixels>,
    pub timeline_minimap_bounds: Bounds<Pixels>,
    pub scrubber_bounds: Bounds<Pixels>,
    pub video_stage_bounds: Bounds<Pixels>,
    pub bg_slider_bounds: Bounds<Pixels>,
    pub dub_slider_bounds: Bounds<Pixels>,
    pub blur_strength_slider_bounds: Bounds<Pixels>,
    pub blur_opacity_slider_bounds: Bounds<Pixels>,
    pub blur_feather_slider_bounds: Bounds<Pixels>,
    pub blur_angle_slider_bounds: Bounds<Pixels>,
    pub sub_size_slider_bounds: Bounds<Pixels>,
    pub sub_outline_slider_bounds: Bounds<Pixels>,
    pub sub_shadow_slider_bounds: Bounds<Pixels>,
    pub sub_box_opacity_slider_bounds: Bounds<Pixels>,
    pub sub_margin_slider_bounds: Bounds<Pixels>,
    pub sub_max_chars_slider_bounds: Bounds<Pixels>,
    pub timeline_scroll_handle: ScrollHandle,

    // Cached derived script metrics (avoids recomputing O(N) stats on 60 FPS video ticks)
    pub script_rev: u64,
    script_cache: RefCell<Option<ScriptMetricsSnapshot>>,

    // Resizable panel states
    pub outer_split: Entity<ResizableState>,
    pub top_split: Entity<ResizableState>,
    pub dock_split: Entity<ResizableState>,
    pub script_scroll_handle: UniformListScrollHandle,

    // Native GPUI text inputs
    pub search_input: Entity<InputState>,
    pub find_input: Entity<InputState>,
    pub replace_input: Entity<InputState>,
    pub active_km_input: Entity<InputState>,
    pub active_start_input: Entity<InputState>,
    pub active_end_input: Entity<InputState>,
    pub rename_speaker_input: Entity<InputState>,
    pub save_profile_input: Entity<InputState>,
    pub glossary_src_input: Entity<InputState>,
    pub glossary_dst_input: Entity<InputState>,
    pub asr_model_input: Entity<InputState>,
    pub asr_url_input: Entity<InputState>,
    pub asr_key_input: Entity<InputState>,
    pub llm_model_input: Entity<InputState>,
    pub llm_url_input: Entity<InputState>,
    pub llm_key_input: Entity<InputState>,

    _subscriptions: Vec<Subscription>,
}

impl StudioApp {
    pub fn new(window: &mut Window, cx: &mut Context<Self>) -> Self {
        let storage = StudioStorage::default();
        let theme = storage.load_theme();
        let defaults = storage.load_defaults();
        let asr_cloud_configs = storage.load_asr_cloud_configs();
        let mut llm_config = storage.load_llm_config();
        llm_config.ensure_providers();
        let glossary_entries = storage.load_glossary();
        let voice_profiles = storage.load_voice_profiles();
        let subtitle_presets = storage.load_subtitle_presets();
        let recent_sessions = storage.load_recent_sessions();
        let skipped_update_version = storage.load_skipped_update();
        let batch_state = storage.load_batch_queue();

        apply_studio_theme(theme, Some(window), cx);

        let outer_split = cx.new(|_| ResizableState::default());
        let top_split = cx.new(|_| ResizableState::default());
        let dock_split = cx.new(|_| ResizableState::default());

        let search_input = cx.new(|cx| InputState::new(window, cx).placeholder("Search script…"));
        let find_input = cx.new(|cx| InputState::new(window, cx).placeholder("Find Khmer text…"));
        let replace_input = cx.new(|cx| InputState::new(window, cx).placeholder("Replace with…"));
        let active_km_input = cx.new(|cx| InputState::new(window, cx).placeholder("Enter Khmer dub text…"));
        let active_start_input = cx.new(|cx| InputState::new(window, cx).placeholder("0.0"));
        let active_end_input = cx.new(|cx| InputState::new(window, cx).placeholder("2.0"));
        let rename_speaker_input = cx.new(|cx| InputState::new(window, cx).placeholder("Speaker name…"));
        let save_profile_input = cx.new(|cx| InputState::new(window, cx).placeholder("e.g. Drama Cast A"));
        let glossary_src_input = cx.new(|cx| InputState::new(window, cx).placeholder("Source term (e.g. Xiao Ming)"));
        let glossary_dst_input = cx.new(|cx| InputState::new(window, cx).placeholder("Khmer term (e.g. សៀវមីង)"));

        let active_cloud_asr = match defaults.asr_backend {
            AsrBackend::Local => AsrBackend::Groq,
            other => other,
        };
        let asr_cfg = asr_cloud_configs
            .get(active_cloud_asr)
            .cloned()
            .unwrap_or_else(|| AsrCloudConfigs::default().groq);

        let asr_model_input = cx.new(|cx| {
            InputState::new(window, cx)
                .placeholder("Cloud ASR model")
                .default_value(asr_cfg.model.clone())
        });
        let asr_url_input = cx.new(|cx| {
            InputState::new(window, cx)
                .placeholder("https://api.groq.com/openai/v1")
                .default_value(asr_cfg.base_url.clone())
        });
        let asr_key_input = cx.new(|cx| {
            InputState::new(window, cx)
                .placeholder("API key…")
                .masked(true)
                .default_value(asr_cfg.api_key.clone())
        });

        let llm_model_input = cx.new(|cx| {
            InputState::new(window, cx)
                .placeholder("gemini-2.5-flash")
                .default_value(llm_config.model.clone())
        });
        let llm_url_input = cx.new(|cx| {
            InputState::new(window, cx)
                .placeholder("API Base URL")
                .default_value(llm_config.base_url.clone())
        });
        let llm_key_input = cx.new(|cx| {
            InputState::new(window, cx)
                .placeholder("API key…")
                .masked(true)
                .default_value(llm_config.api_key.clone())
        });

        let mut subs = Vec::new();
        subs.push(cx.subscribe(&search_input, |this, input, ev: &InputEvent, cx| {
            if matches!(ev, InputEvent::Change) {
                this.search_query = input.read(cx).value().to_string();
                cx.notify();
            }
        }));
        subs.push(cx.subscribe(&find_input, |this, input, ev: &InputEvent, cx| {
            if matches!(ev, InputEvent::Change) {
                this.find_text = input.read(cx).value().to_string();
                cx.notify();
            }
        }));
        subs.push(cx.subscribe(&replace_input, |this, input, ev: &InputEvent, cx| {
            if matches!(ev, InputEvent::Change) {
                this.replace_text = input.read(cx).value().to_string();
                cx.notify();
            } else if matches!(ev, InputEvent::PressEnter { .. }) {
                this.replace_all_khmer(cx);
            }
        }));
        subs.push(cx.subscribe(&active_km_input, |this, input, ev: &InputEvent, cx| {
            if matches!(ev, InputEvent::Change) {
                if let Some(idx) = this.active_index {
                    let next_text = input.read(cx).value().to_string();
                    if let Some(seg) = this.segments.get_mut(idx) {
                        if seg.km_text != next_text {
                            seg.km_text = next_text;
                            this.preview_meta.remove(&idx);
                            this.mark_script_dirty();
                            cx.notify();
                        }
                    }
                }
            }
        }));
        subs.push(cx.subscribe(&active_start_input, |this, input, ev: &InputEvent, cx| {
            if matches!(ev, InputEvent::Blur | InputEvent::PressEnter { .. }) {
                if let Some(idx) = this.active_index {
                    if let Ok(val) = input.read(cx).value().trim().parse::<f64>() {
                        if let Some(seg) = this.segments.get(idx) {
                            let end = seg.end;
                            this.update_segment_timing(idx, val.max(0.0), end, true, cx);
                        }
                    }
                }
            }
        }));
        subs.push(cx.subscribe(&active_end_input, |this, input, ev: &InputEvent, cx| {
            if matches!(ev, InputEvent::Blur | InputEvent::PressEnter { .. }) {
                if let Some(idx) = this.active_index {
                    if let Ok(val) = input.read(cx).value().trim().parse::<f64>() {
                        if let Some(seg) = this.segments.get(idx) {
                            let start = seg.start;
                            this.update_segment_timing(idx, start, val.max(start + 0.1), true, cx);
                        }
                    }
                }
            }
        }));
        subs.push(cx.subscribe(&asr_model_input, |this, input, ev: &InputEvent, cx| {
            if matches!(ev, InputEvent::Change) {
                let b = this.active_cloud_asr_backend();
                if let Some(cfg) = this.asr_cloud_configs.get_mut(b) {
                    cfg.model = input.read(cx).value().to_string();
                    this.storage.save_asr_cloud_configs(&this.asr_cloud_configs);
                    cx.notify();
                }
            }
        }));
        subs.push(cx.subscribe(&asr_url_input, |this, input, ev: &InputEvent, cx| {
            if matches!(ev, InputEvent::Change) {
                let b = this.active_cloud_asr_backend();
                if let Some(cfg) = this.asr_cloud_configs.get_mut(b) {
                    cfg.base_url = input.read(cx).value().to_string();
                    this.storage.save_asr_cloud_configs(&this.asr_cloud_configs);
                    cx.notify();
                }
            }
        }));
        subs.push(cx.subscribe(&asr_key_input, |this, input, ev: &InputEvent, cx| {
            if matches!(ev, InputEvent::Change) {
                let b = this.active_cloud_asr_backend();
                if let Some(cfg) = this.asr_cloud_configs.get_mut(b) {
                    cfg.api_key = input.read(cx).value().to_string();
                    this.storage.save_asr_cloud_configs(&this.asr_cloud_configs);
                    cx.notify();
                }
            }
        }));
        subs.push(cx.subscribe(&llm_model_input, |this, input, ev: &InputEvent, cx| {
            if matches!(ev, InputEvent::Change) {
                this.llm_config.model = input.read(cx).value().to_string();
                this.llm_config.sync_active_to_entry();
                this.storage.save_llm_config(&this.llm_config);
                cx.notify();
            }
        }));
        subs.push(cx.subscribe(&llm_url_input, |this, input, ev: &InputEvent, cx| {
            if matches!(ev, InputEvent::Change) {
                this.llm_config.base_url = input.read(cx).value().to_string();
                this.llm_config.sync_active_to_entry();
                this.storage.save_llm_config(&this.llm_config);
                cx.notify();
            }
        }));
        subs.push(cx.subscribe(&llm_key_input, |this, input, ev: &InputEvent, cx| {
            if matches!(ev, InputEvent::Change) {
                this.llm_config.api_key = input.read(cx).value().to_string();
                this.llm_config.sync_active_to_entry();
                this.storage.save_llm_config(&this.llm_config);
                cx.notify();
            }
        }));

        let tts_backend = normalize_tts_backend(&defaults.tts_backend);
        let tts_voice = normalize_voice_for_backend(&defaults.tts_voice, &tts_backend);
        let mut speaker_voices = HashMap::new();
        speaker_voices.insert("SPEAKER_00".to_string(), tts_voice.clone());

        let mut app = Self {
            focus_handle: cx.focus_handle(),
            storage,
            theme,
            video_path: String::new(),
            output_path: String::new(),
            translated_json_path: String::new(),
            finished_video: String::new(),
            finished_subtitles: String::new(),
            asr_backend: defaults.asr_backend,
            asr_model: defaults.asr_model,
            asr_cloud_configs,
            source_lang: defaults.source_lang,
            diarize: defaults.diarize,
            num_speakers: defaults.num_speakers,
            translate_backend: defaults.translate_backend,
            tts_backend,
            tts_voice,
            bg_volume: defaults.bg_volume,
            duck: defaults.duck,
            remove_vocals: defaults.remove_vocals,
            dub_volume: defaults.dub_volume,
            normalize_dub: defaults.normalize_dub,
            fit_gaps: defaults.fit_gaps,
            match_delivery: defaults.match_delivery,
            subtitle_format: defaults.subtitle_format,
            dual_subtitles: defaults.dual_subtitles,
            burn_subtitles: defaults.burn_subtitles,
            subtitle_font_size: defaults.subtitle_font_size,
            subtitle_margin_v: defaults.subtitle_margin_v,
            subtitle_box: defaults.subtitle_box,
            subtitle_position: defaults.subtitle_position,
            subtitle_style: defaults.subtitle_style,
            subtitle_config: defaults.subtitle_config,
            soft_subtitles: defaults.soft_subtitles,
            show_safe_zones: false,
            subtitle_presets,
            subtitle_center_snap: false,
            burning_subtitles_only: false,
            blur_regions: Vec::new(),
            selected_blur_idx: None,
            blur_draw_mode: false,
            blur_center_snap: (false, false),
            show_subtitle_overlay: defaults.show_subtitle_overlay,
            dock_collapsed: defaults.dock_collapsed,
            segments: Vec::new(),
            undo_stack: Vec::new(),
            redo_stack: Vec::new(),
            embedded_subs: Vec::new(),
            selected_sub_stream: 0,
            importing_subs: false,
            custom_speakers: Vec::new(),
            speaker_voices,
            speaker_voices_edited: false,
            voice_profiles,
            renaming_speaker: None,
            previewing_speaker: None,
            previewing_idx: None,
            preview_all_running: false,
            preview_all_stop: Arc::new(AtomicBool::new(false)),
            preview_meta: HashMap::new(),
            retranslating: false,
            retranslating_idx: None,
            mix_preview_loading: false,
            mix_preview_playing: false,
            mix_preview_saved_mute: None,
            last_mix_sync_at: None,
            tuning_row_idx: None,
            running: false,
            running_mode: None,
            can_retry_translate: false,
            current_step: 0,
            status_label: "Ready".to_string(),
            run_started_at: None,
            run_elapsed_sec: 0,
            live_stage_detail: None,
            live_sub_fraction: None,
            logs: Vec::new(),
            error_msg: String::new(),
            render_qc: None,
            env_status: None,
            setup_checking: false,
            setup_installing: None,
            setup_step: String::new(),
            setup_detail: String::new(),
            setup_show_logs: false,
            setup_logs: Vec::new(),
            setup_error: String::new(),
            setup_auto_prompted: false,
            update_info: None,
            checking_update: false,
            installing_update: false,
            update_progress: None,
            update_error: String::new(),
            update_ready_exe: None,
            skipped_update_version,
            monitor_mode: MonitorMode::Original,
            active_index: None,
            search_query: String::new(),
            warnings_only: false,
            speaker_filter: None,
            show_replace_bar: false,
            find_text: String::new(),
            replace_text: String::new(),
            show_speaker_bar: false,
            active_menu: None,
            active_menu_anchor: None,
            show_logs_drawer: false,
            show_batch_drawer: false,
            show_glossary_modal: false,
            show_manual_translate_modal: false,
            manual_translate_batch_idx: 0,
            manual_translate_prompt_mode: ManualTranslatePromptMode::FullMeaning,
            show_settings_modal: false,
            settings_tab: SettingsTab::General,
            tools_tab: ToolsTab::Audio,
            show_setup_wizard: false,
            show_save_profile_modal: false,
            show_update_modal: false,
            recent_sessions,
            glossary_entries,
            llm_config,
            llm_health: HashMap::new(),
            batch_queue: batch_state.items,
            batch_mode: batch_state.mode,
            batch_output_dir: batch_state.output_dir,
            batch_include_subfolders: batch_state.include_subfolders,
            batch_skip_existing: batch_state.skip_existing,
            batch_use_sidecars: batch_state.use_sidecar_subtitles,
            batch_auto_retry: batch_state.auto_retry,
            batch_per_episode_auto_voices: batch_state.per_episode_auto_voices,
            batch_filter: BatchFilter::All,
            batch_running: false,
            batch_stop: Arc::new(AtomicBool::new(false)),
            batch_cancel_now: Arc::new(AtomicBool::new(false)),
            batch_started_at: None,
            batch_item_started_at: None,
            batch_item_elapsed_sec: 0,
            batch_active_item_id: None,
            video_player: VideoPlayer::new(),
            audio_player: AudioPreviewPlayer::new(),
            current_frame: None,
            current_frame_raw: None,
            blurred_frame_cache: None,
            stale_frames: Vec::new(),
            is_playing: false,
            current_time: 0.0,
            video_duration: 0.0,
            playback_rate: 1.0,
            is_muted: false,
            video_natural_size: (0, 0),
            waveform_peaks: Vec::new(),
            waveform_duration: 0.0,
            cut_ranges: Vec::new(),
            pending_cut_start: None,
            cutting_video: false,
            px_per_sec: 56.0,
            timeline_snap: true,
            timeline_follow: true,
            timeline_drag: None,
            snap_guide_time: None,
            timeline_bounds: Bounds::default(),
            timeline_viewport_bounds: Bounds::default(),
            timeline_minimap_bounds: Bounds::default(),
            scrubber_bounds: Bounds::default(),
            video_stage_bounds: Bounds::default(),
            bg_slider_bounds: Bounds::default(),
            dub_slider_bounds: Bounds::default(),
            blur_strength_slider_bounds: Bounds::default(),
            blur_opacity_slider_bounds: Bounds::default(),
            blur_feather_slider_bounds: Bounds::default(),
            blur_angle_slider_bounds: Bounds::default(),
            sub_size_slider_bounds: Bounds::default(),
            sub_outline_slider_bounds: Bounds::default(),
            sub_shadow_slider_bounds: Bounds::default(),
            sub_box_opacity_slider_bounds: Bounds::default(),
            sub_margin_slider_bounds: Bounds::default(),
            sub_max_chars_slider_bounds: Bounds::default(),
            timeline_scroll_handle: ScrollHandle::new(),
            script_rev: 1,
            script_cache: RefCell::new(None),
            outer_split,
            top_split,
            dock_split,
            script_scroll_handle: UniformListScrollHandle::new(),
            search_input,
            find_input,
            replace_input,
            active_km_input,
            active_start_input,
            active_end_input,
            rename_speaker_input,
            save_profile_input,
            glossary_src_input,
            glossary_dst_input,
            asr_model_input,
            asr_url_input,
            asr_key_input,
            llm_model_input,
            llm_url_input,
            llm_key_input,
            _subscriptions: subs,
        };

        app.recheck_environment(cx);
        app.start_media_tick_loop(cx);
        app
    }

    pub fn palette(&self) -> StudioPalette {
        StudioPalette::for_mode(self.theme)
    }

    pub fn active_cloud_asr_backend(&self) -> AsrBackend {
        match self.asr_backend {
            AsrBackend::Local => AsrBackend::Groq,
            other => other,
        }
    }

    pub fn mark_script_dirty(&mut self) {
        self.script_rev = self.script_rev.wrapping_add(1);
    }

    pub fn close_menu(&mut self) {
        self.active_menu = None;
        self.active_menu_anchor = None;
    }

    pub fn toggle_menu_at(
        &mut self,
        menu: ActiveMenu,
        anchor: Point<Pixels>,
        cx: &mut Context<Self>,
    ) {
        if self.active_menu.as_ref() == Some(&menu) {
            self.close_menu();
        } else {
            self.active_menu = Some(menu);
            self.active_menu_anchor = Some(anchor);
        }
        cx.notify();
    }

    pub fn push_toast_success(window: &mut Window, msg: impl Into<SharedString>, cx: &mut App) {
        window.push_notification(Notification::success(msg.into()), cx);
    }

    pub fn push_toast_info(window: &mut Window, msg: impl Into<SharedString>, cx: &mut App) {
        window.push_notification(Notification::info(msg.into()), cx);
    }

    pub fn script_metrics(&self) -> ScriptMetricsSnapshot {
        {
            let cache = self.script_cache.borrow();
            if let Some(snap) = cache.as_ref() {
                if snap.rev == self.script_rev
                    && snap.seg_len == self.segments.len()
                    && snap.preview_len == self.preview_meta.len()
                    && snap.custom_spk_len == self.custom_speakers.len()
                    && snap.warnings_only == self.warnings_only
                    && snap.speaker_filter == self.speaker_filter
                    && snap.search_query == self.search_query
                {
                    return snap.clone();
                }
            }
        }

        let mut set: HashSet<String> = self.custom_speakers.iter().cloned().collect();
        if self.segments.is_empty() {
            for spk in self.speaker_voices.keys() {
                if !spk.trim().is_empty() {
                    set.insert(spk.clone());
                }
            }
        }
        let mut counts = HashMap::new();
        let mut warning_indices = Vec::new();
        let mut filtered_rows = Vec::new();
        let mut translated_count = 0usize;
        let q = self.search_query.trim().to_ascii_lowercase();

        for (idx, seg) in self.segments.iter().enumerate() {
            let spk_key = if seg.speaker.is_empty() {
                "SPEAKER_00".to_string()
            } else {
                seg.speaker.clone()
            };
            set.insert(spk_key.clone());
            *counts.entry(spk_key).or_insert(0) += 1;

            if !seg.km_text.trim().is_empty() {
                translated_count += 1;
            }

            let has_warn =
                get_segment_warning(seg, self.preview_meta.get(&idx), self.segments.get(idx + 1))
                    .is_some();
            if has_warn {
                warning_indices.push(idx);
            }

            if !matches_speaker_filter(&seg.speaker, self.speaker_filter.as_deref()) {
                continue;
            }
            if self.warnings_only && !has_warn {
                continue;
            }
            if !q.is_empty() {
                let hit = seg.km_text.to_ascii_lowercase().contains(&q)
                    || seg.source_text.to_ascii_lowercase().contains(&q)
                    || seg.speaker.to_ascii_lowercase().contains(&q);
                if !hit {
                    continue;
                }
            }
            filtered_rows.push(idx);
        }

        if set.is_empty() {
            set.insert("SPEAKER_00".to_string());
        }
        let mut speakers: Vec<String> = set.into_iter().collect();
        speakers.sort();

        let snap = ScriptMetricsSnapshot {
            rev: self.script_rev,
            seg_len: self.segments.len(),
            preview_len: self.preview_meta.len(),
            custom_spk_len: self.custom_speakers.len(),
            search_query: self.search_query.clone(),
            warnings_only: self.warnings_only,
            speaker_filter: self.speaker_filter.clone(),
            speakers,
            speaker_counts: counts,
            warning_indices,
            filtered_rows,
            translated_count,
            timing_issues: count_timing_issues(&self.segments),
        };
        *self.script_cache.borrow_mut() = Some(snap.clone());
        snap
    }

    pub fn speakers(&self) -> Vec<String> {
        self.script_metrics().speakers
    }

    #[allow(dead_code)]
    pub fn speaker_line_counts(&self) -> HashMap<String, usize> {
        self.script_metrics().speaker_counts
    }

    pub fn warning_indices(&self) -> Vec<usize> {
        self.script_metrics().warning_indices
    }

    pub fn filtered_row_indices(&self) -> Vec<usize> {
        self.script_metrics().filtered_rows
    }

    pub fn step_active_segment(&mut self, delta: isize, window: &mut Window, cx: &mut Context<Self>) {
        let rows = self.filtered_row_indices();
        if rows.is_empty() {
            return;
        }
        let next_pos = match self.active_index.and_then(|idx| rows.iter().position(|&r| r == idx)) {
            Some(pos) => {
                let target = pos as isize + delta;
                target.clamp(0, (rows.len() - 1) as isize) as usize
            }
            None => {
                if delta >= 0 {
                    0
                } else {
                    rows.len() - 1
                }
            }
        };
        let target_idx = rows[next_pos];
        self.select_segment(target_idx, window, cx);
        if let Some(seg) = self.segments.get(target_idx) {
            self.seek_video(seg.start, cx);
        }
    }

    pub fn focus_script_search(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.segments.is_empty() {
            return;
        }
        self.search_input.update(cx, |inp, cx| {
            inp.focus(window, cx);
        });
    }

    pub fn handle_dropped_paths(&mut self, paths: &[PathBuf], cx: &mut Context<Self>) {
        if self.running {
            return;
        }
        // Dropping a folder imports it straight into the Batch Queue
        if let Some(dir) = paths.iter().find(|p| p.is_dir()) {
            if !self.batch_running {
                let folder_str = dir.to_string_lossy().into_owned();
                self.import_batch_folder_from_path(folder_str, true, cx);
            }
            return;
        }

        // Dropping multiple videos (or any video while Batch drawer is open) queues them
        let video_paths: Vec<&PathBuf> = paths
            .iter()
            .filter(|p| p.is_file() && is_supported_video_path(p))
            .collect();
        if video_paths.len() > 1 || (self.show_batch_drawer && !video_paths.is_empty()) {
            if !self.batch_running {
                let items: Vec<FolderVideoItem> = video_paths
                    .into_iter()
                    .map(|p| {
                        let path_str = p.to_string_lossy().into_owned();
                        FolderVideoItem {
                            name: get_base_name(&path_str),
                            size_bytes: std::fs::metadata(p).map(|m| m.len()).unwrap_or(0),
                            relative_dir: None,
                            sidecar_subtitle: find_sidecar_subtitle(&path_str),
                            path: path_str,
                        }
                    })
                    .collect();
                self.show_batch_drawer = true;
                self.enqueue_batch_videos(items, cx);
            }
            return;
        }

        for path in paths {
            let path_str = path.to_string_lossy().into_owned();
            let lower = path_str.to_ascii_lowercase();
            if lower.ends_with(".kdub.json") {
                self.import_project_from_path(path_str, cx);
                return;
            } else if lower.ends_with(".json") {
                self.load_translated_json_from_path(path_str, cx);
                return;
            } else if lower.ends_with(".srt") || lower.ends_with(".vtt") || lower.ends_with(".ass") {
                self.run_import_subtitle_file(path_str, cx);
                return;
            } else if is_supported_video_path(path) {
                self.open_video_file(path_str, cx);
                return;
            }
        }
    }

    pub fn active_video_path(&self) -> &str {
        if self.monitor_mode == MonitorMode::Dubbed && !self.finished_video.is_empty() {
            &self.finished_video
        } else {
            &self.video_path
        }
    }

    pub fn active_playback_segment(&self) -> Option<&Segment> {
        self.segments
            .iter()
            .find(|s| self.current_time >= s.start && self.current_time <= s.end)
    }

    pub fn preview_overlay_segment(&self) -> Option<&Segment> {
        if let Some(seg) = self.active_playback_segment() {
            return Some(seg);
        }
        if !self.is_playing && self.burn_subtitles {
            return self
                .segments
                .iter()
                .find(|s| !s.km_text.trim().is_empty() || !s.source_text.trim().is_empty());
        }
        None
    }

    pub fn glossary_map(&self) -> HashMap<String, String> {
        let mut map = HashMap::new();
        for e in &self.glossary_entries {
            let src = e.source.trim();
            let dst = e.target.trim();
            if !src.is_empty() && !dst.is_empty() {
                map.insert(src.to_string(), dst.to_string());
            }
        }
        map
    }

    pub fn missing_deps(&self) -> bool {
        self.env_status
            .as_ref()
            .is_some_and(|e| !e.python_ok || !e.ffmpeg_ok || !e.pipeline_ok)
    }

    pub fn live_progress_pct(&self) -> u32 {
        if self.retranslating {
            return self
                .live_sub_fraction
                .filter(|v| v.is_finite())
                .map(|v| ((v.clamp(0.08, 0.97)) * 100.0).round() as u32)
                .unwrap_or(12);
        }
        let total = match self.running_mode.as_deref() {
            Some("transcribe") => 1,
            Some("prepare") => 2,
            _ => STAGES.len() as u32,
        };
        compute_pipeline_progress_pct(self.current_step, total, self.live_sub_fraction)
    }

    fn start_media_tick_loop(&mut self, cx: &mut Context<Self>) {
        cx.spawn(async move |this, cx| {
            loop {
                let tick_ms = this
                    .read_with(cx, |app, _| {
                        if app.is_playing || app.mix_preview_playing {
                            16u64 // ~60 FPS video frame lockstep with audio clock
                        } else if app.running || app.retranslating {
                            50u64
                        } else if !app.active_video_path().is_empty() && app.current_frame.is_none() {
                            60u64 // waiting for initial preroll frame
                        } else {
                            250u64 // low-power idle check
                        }
                    })
                    .unwrap_or(250);

                cx.background_executor()
                    .timer(Duration::from_millis(tick_ms))
                    .await;

                let alive = this
                    .update(cx, |app, cx| {
                        let mut changed = false;

                        // Poll GStreamer video frame & position
                        let (pos, dur, next_frame) = app.video_player.poll_state();
                        if let Some(frame_data) = next_frame {
                            if let Some(old) = app.current_frame.replace(frame_data.image.clone()) {
                                app.stale_frames.push(old);
                            }
                            if (frame_data.width, frame_data.height) != app.video_natural_size {
                                app.video_natural_size = (frame_data.width, frame_data.height);
                            }
                            app.current_frame_raw = Some(frame_data);
                            changed = true;
                        }
                        if (pos - app.current_time).abs() > 0.02 {
                            app.current_time = pos;
                            if app.is_playing && app.timeline_follow && app.timeline_drag.is_none()
                            {
                                app.follow_playhead_in_timeline(pos);
                            }
                            changed = true;
                        }
                        if dur > 0.0 && (dur - app.video_duration).abs() > 0.05 {
                            app.video_duration = dur;
                            changed = true;
                        }
                        let gst_playing = app.video_player.is_playing();
                        if gst_playing != app.is_playing {
                            app.is_playing = gst_playing;
                            changed = true;
                        }

                        // Sync mix preview audio playing flag, drift-lock, & restore video mute on finish
                        if app.mix_preview_playing {
                            if !app.audio_player.is_playing() {
                                app.stop_mix_preview_sync();
                                changed = true;
                            } else if app.is_playing {
                                if let Some(audio_pos) = app.audio_player.position() {
                                    let drift = (audio_pos - pos).abs();
                                    let can_resync = app
                                        .last_mix_sync_at
                                        .is_none_or(|t| t.elapsed() >= Duration::from_millis(500));
                                    if drift > 0.08 && can_resync {
                                        app.audio_player.seek(pos);
                                        app.last_mix_sync_at = Some(Instant::now());
                                    }
                                }
                            }
                        }

                        // Update elapsed pipeline & batch timers
                        if let Some(started) = app.run_started_at {
                            if app.running || app.retranslating || app.batch_running {
                                let elapsed = started.elapsed().as_secs();
                                if elapsed != app.run_elapsed_sec {
                                    app.run_elapsed_sec = elapsed;
                                    changed = true;
                                }
                            }
                        }
                        if app.batch_running {
                            if let Some(item_started) = app.batch_item_started_at {
                                let elapsed = item_started.elapsed().as_secs();
                                if elapsed != app.batch_item_elapsed_sec {
                                    app.batch_item_elapsed_sec = elapsed;
                                    changed = true;
                                }
                            }
                        }

                        if changed {
                            cx.notify();
                        }
                    })
                    .is_ok();

                if !alive {
                    break;
                }
            }
        })
        .detach();
    }

    pub fn toggle_theme(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.theme = match self.theme {
            ThemeMode::Dark => ThemeMode::Light,
            ThemeMode::Light => ThemeMode::Dark,
        };
        self.storage.save_theme(self.theme);
        apply_studio_theme(self.theme, Some(window), cx);
        cx.notify();
    }

    pub fn reset_auto_speaker_voices(&mut self) {
        self.speaker_voices_edited = false;
        self.speaker_voices.clear();
        self.speaker_voices
            .insert("SPEAKER_00".to_string(), self.tts_voice.clone());
    }

    pub fn open_video_file(&mut self, path: String, cx: &mut Context<Self>) {
        if path.trim().is_empty() {
            return;
        }
        let switched_video = !self.video_path.is_empty() && self.video_path != path;
        self.video_path = path.clone();
        self.output_path = build_dub_output_path(&path, None);
        if switched_video {
            self.custom_speakers.clear();
            self.reset_auto_speaker_voices();
        }
        self.finished_video.clear();
        self.finished_subtitles.clear();
        self.render_qc = None;
        self.monitor_mode = MonitorMode::Original;
        self.cut_ranges.clear();
        self.pending_cut_start = None;
        self.current_time = 0.0;
        self.video_duration = 0.0;
        self.waveform_peaks.clear();
        self.waveform_duration = 0.0;
        self.embedded_subs.clear();
        self.error_msg.clear();
        self.status_label = format!("Loaded {}", get_base_name(&path));

        self.load_monitor_media(&path);
        self.record_recent_session();

        // Extract waveform & probe embedded subtitles asynchronously
        let media_for_wf = path.clone();
        cx.spawn(async move |this, cx| {
            let wf = cx
                .background_executor()
                .spawn(async move { backend::extract_waveform(&media_for_wf, 1200) })
                .await;
            if let Ok(res) = wf {
                let _ = this.update(cx, |app, cx| {
                    app.waveform_peaks = res.peaks;
                    app.waveform_duration = res.duration;
                    if app.video_duration <= 0.0 && res.duration > 0.0 {
                        app.video_duration = res.duration;
                    }
                    cx.notify();
                });
            }
        })
        .detach();

        let media_for_subs = path;
        cx.spawn(async move |this, cx| {
            let subs = cx
                .background_executor()
                .spawn(async move { backend::probe_video_subtitles(&media_for_subs) })
                .await;
            if let Ok(streams) = subs {
                let _ = this.update(cx, |app, cx| {
                    if let Some(first_text) = streams.iter().find(|s| s.is_text) {
                        app.selected_sub_stream = first_text.stream_index;
                    }
                    app.embedded_subs = streams;
                    cx.notify();
                });
            }
        })
        .detach();

        cx.notify();
    }

    pub fn load_monitor_media(&mut self, path: &str) {
        if let Some(old) = self.current_frame.take() {
            self.stale_frames.push(old);
        }
        self.current_frame_raw = None;
        if let Some((_, old_blur)) = self.blurred_frame_cache.take() {
            self.stale_frames.push(old_blur);
        }
        if path.trim().is_empty() {
            self.video_player.close();
            self.is_playing = false;
            return;
        }
        match self.video_player.open(path) {
            Ok(()) => {
                self.video_player.set_muted(self.is_muted);
                self.video_player.set_rate(self.playback_rate);
                self.video_duration = self.video_player.duration();
                self.current_time = 0.0;
                self.is_playing = false;
            }
            Err(e) => {
                self.error_msg = format!("Video playback error: {e}");
            }
        }
    }

    pub fn set_monitor_mode(&mut self, mode: MonitorMode, cx: &mut Context<Self>) {
        if mode == MonitorMode::Dubbed && self.finished_video.is_empty() {
            return;
        }
        if self.monitor_mode == mode {
            return;
        }
        let pos = self.current_time;
        self.monitor_mode = mode;
        let path = self.active_video_path().to_string();
        self.load_monitor_media(&path);
        if pos > 0.05 {
            self.video_player.seek(pos);
            self.current_time = pos;
        }
        cx.notify();
    }

    pub fn toggle_play_pause(&mut self, cx: &mut Context<Self>) {
        if self.active_video_path().is_empty() {
            return;
        }
        self.is_playing = self.video_player.toggle_play();
        if self.mix_preview_playing {
            if self.is_playing {
                let pos = self.video_player.position();
                self.audio_player.seek(pos);
                self.last_mix_sync_at = Some(Instant::now());
            }
            self.audio_player.set_paused(!self.is_playing);
        }
        cx.notify();
    }

    pub fn seek_video(&mut self, time: f64, cx: &mut Context<Self>) {
        let max_d = self.video_duration.max(self.waveform_duration).max(0.1);
        let clamped = time.clamp(0.0, max_d);
        self.video_player.seek(clamped);
        if self.mix_preview_playing {
            self.audio_player.seek(clamped);
            self.last_mix_sync_at = Some(Instant::now());
        }
        self.current_time = clamped;
        cx.notify();
    }

    fn stop_mix_preview_sync(&mut self) {
        self.audio_player.stop();
        self.mix_preview_playing = false;
        self.last_mix_sync_at = None;
        if let Some(prev_mute) = self.mix_preview_saved_mute.take() {
            self.is_muted = prev_mute;
            self.video_player.set_muted(prev_mute);
        }
        if self.is_playing {
            self.video_player.pause();
            self.is_playing = false;
        }
    }

    pub fn set_playback_rate(&mut self, rate: f64, cx: &mut Context<Self>) {
        self.playback_rate = rate;
        self.video_player.set_rate(rate);
        if self.mix_preview_playing {
            self.audio_player.set_rate(rate);
            self.last_mix_sync_at = Some(Instant::now());
        }
        cx.notify();
    }

    pub fn toggle_mute(&mut self, cx: &mut Context<Self>) {
        self.is_muted = !self.is_muted;
        self.video_player.set_muted(self.is_muted);
        cx.notify();
    }

    pub fn select_segment(&mut self, idx: usize, window: &mut Window, cx: &mut Context<Self>) {
        if idx >= self.segments.len() {
            return;
        }
        self.active_index = Some(idx);
        let seg = self.segments[idx].clone();
        self.active_km_input
            .update(cx, |inp, cx| inp.set_value(seg.km_text, window, cx));
        self.active_start_input
            .update(cx, |inp, cx| inp.set_value(format!("{:.1}", seg.start), window, cx));
        self.active_end_input
            .update(cx, |inp, cx| inp.set_value(format!("{:.1}", seg.end), window, cx));

        let filtered = self.filtered_row_indices();
        if let Some(pos) = filtered.iter().position(|&i| i == idx) {
            self.script_scroll_handle
                .scroll_to_item(pos, ScrollStrategy::Center);
        }
        cx.notify();
    }

    pub fn push_undo_snapshot(&mut self) {
        self.undo_stack.push(self.segments.clone());
        if self.undo_stack.len() > 60 {
            self.undo_stack.remove(0);
        }
        self.redo_stack.clear();
        self.mark_script_dirty();
    }

    pub fn undo(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.running || self.retranslating {
            return;
        }
        if let Some(prev) = self.undo_stack.pop() {
            self.redo_stack.push(self.segments.clone());
            self.segments = prev;
            self.preview_meta.clear();
            self.mark_script_dirty();
            if let Some(idx) = self.active_index {
                if idx < self.segments.len() {
                    self.select_segment(idx, window, cx);
                } else {
                    self.active_index = None;
                }
            }
            self.status_label = "Undid last edit".to_string();
            cx.notify();
        }
    }

    pub fn redo(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.running || self.retranslating {
            return;
        }
        if let Some(next) = self.redo_stack.pop() {
            self.undo_stack.push(self.segments.clone());
            self.segments = next;
            self.preview_meta.clear();
            self.mark_script_dirty();
            if let Some(idx) = self.active_index {
                if idx < self.segments.len() {
                    self.select_segment(idx, window, cx);
                } else {
                    self.active_index = None;
                }
            }
            self.status_label = "Redid edit".to_string();
            cx.notify();
        }
    }

    pub fn update_segment_timing(
        &mut self,
        idx: usize,
        start: f64,
        end: f64,
        record_history: bool,
        cx: &mut Context<Self>,
    ) {
        if idx >= self.segments.len() {
            return;
        }
        if record_history {
            self.push_undo_snapshot();
        }
        let s = (start.max(0.0) * 100.0).round() / 100.0;
        let e = (end.max(s + 0.15) * 100.0).round() / 100.0;
        self.segments[idx].start = s;
        self.segments[idx].end = e;
        self.preview_meta.remove(&idx);
        self.mark_script_dirty();
        cx.notify();
    }

    pub fn add_segment_after(&mut self, idx: usize, window: &mut Window, cx: &mut Context<Self>) {
        self.push_undo_snapshot();
        let (start, end, speaker) = if let Some(cur) = self.segments.get(idx) {
            let next_start = self.segments.get(idx + 1).map(|n| n.start);
            let s = (cur.end + 0.05).max(0.0);
            let e = match next_start {
                Some(ns) if ns > s + 0.3 => (s + 2.0).min(ns - 0.05),
                _ => s + 2.0,
            };
            (
                (s * 100.0).round() / 100.0,
                (e * 100.0).round() / 100.0,
                cur.speaker.clone(),
            )
        } else {
            (0.0, 2.0, "SPEAKER_00".to_string())
        };
        let insert_at = (idx + 1).min(self.segments.len());
        self.segments.insert(
            insert_at,
            Segment {
                start,
                end,
                speaker,
                source_text: String::new(),
                km_text: String::new(),
                voice: None,
                rate: None,
                pitch: None,
                emotion: None,
                style: None,
            },
        );
        self.preview_meta.clear();
        self.select_segment(insert_at, window, cx);
    }

    pub fn split_segment(&mut self, idx: usize, window: &mut Window, cx: &mut Context<Self>) {
        let Some(seg) = self.segments.get(idx).cloned() else {
            return;
        };
        let dur = seg.end - seg.start;
        if dur < 0.4 {
            return;
        }
        let mid = if self.current_time > seg.start + 0.18 && self.current_time < seg.end - 0.18 {
            self.current_time
        } else {
            seg.start + dur / 2.0
        };
        let mid = (mid * 100.0).round() / 100.0;
        let ratio = ((mid - seg.start) / dur).clamp(0.15, 0.85);
        let (src_a, src_b) = split_text_near_ratio(&seg.source_text, ratio);
        let (km_a, km_b) = split_text_near_ratio(&seg.km_text, ratio);

        self.push_undo_snapshot();
        self.segments[idx].end = mid;
        self.segments[idx].source_text = src_a;
        self.segments[idx].km_text = km_a;
        self.segments.insert(
            idx + 1,
            Segment {
                start: mid,
                end: seg.end,
                speaker: seg.speaker,
                source_text: src_b,
                km_text: km_b,
                voice: seg.voice,
                rate: seg.rate,
                pitch: seg.pitch,
                emotion: seg.emotion,
                style: seg.style,
            },
        );
        self.preview_meta.clear();
        self.select_segment(idx + 1, window, cx);
    }

    pub fn merge_segment_with_next(
        &mut self,
        idx: usize,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if idx + 1 >= self.segments.len() {
            return;
        }
        self.push_undo_snapshot();
        let next = self.segments.remove(idx + 1);
        let cur = &mut self.segments[idx];
        cur.end = cur.end.max(next.end);
        if !next.source_text.trim().is_empty() {
            if !cur.source_text.trim().is_empty() {
                cur.source_text.push(' ');
            }
            cur.source_text.push_str(next.source_text.trim());
        }
        if !next.km_text.trim().is_empty() {
            if !cur.km_text.trim().is_empty() {
                cur.km_text.push(' ');
            }
            cur.km_text.push_str(next.km_text.trim());
        }
        self.preview_meta.clear();
        self.select_segment(idx, window, cx);
    }

    pub fn remove_segment(&mut self, idx: usize, window: &mut Window, cx: &mut Context<Self>) {
        if self.segments.len() <= 1 || idx >= self.segments.len() {
            return;
        }
        self.push_undo_snapshot();
        self.segments.remove(idx);
        self.preview_meta.clear();
        let next_idx = idx.min(self.segments.len().saturating_sub(1));
        self.select_segment(next_idx, window, cx);
    }

    pub fn auto_fix_timing(&mut self, cx: &mut Context<Self>) {
        let (fixed, count) = auto_fix_timing_overlaps(&self.segments, 0.02, 0.25);
        if count == 0 {
            return;
        }
        self.push_undo_snapshot();
        self.segments = fixed;
        self.preview_meta.clear();
        self.status_label = format!(
            "Fixed timing on {count} line{}",
            if count == 1 { "" } else { "s" }
        );
        cx.notify();
    }

    pub fn auto_fit_warnings(&mut self, cx: &mut Context<Self>) {
        let warn_idxs = self.warning_indices();
        if warn_idxs.is_empty() {
            return;
        }
        self.push_undo_snapshot();
        let mut adjusted = 0;
        let len = self.segments.len();
        for idx in warn_idxs {
            let next_start = if idx + 1 < len {
                Some(self.segments[idx + 1].start)
            } else {
                None
            };
            let seg = &mut self.segments[idx];
            if let Some(ns) = next_start {
                let gap = ns - seg.end;
                if gap > 0.12 {
                    let expand = (gap - 0.06).min(0.8);
                    seg.end = ((seg.end + expand) * 100.0).round() / 100.0;
                    adjusted += 1;
                }
            }
        }
        self.preview_meta.clear();
        self.status_label = format!("Expanded tight slots on {adjusted} warning line(s)");
        cx.notify();
    }

    pub fn replace_all_khmer(&mut self, cx: &mut Context<Self>) {
        let (next, lines, hits) = find_and_replace_khmer_text(
            &self.segments,
            &self.find_text,
            &self.replace_text,
            self.speaker_filter.as_deref(),
        );
        if hits == 0 {
            return;
        }
        self.push_undo_snapshot();
        self.segments = next;
        self.preview_meta.clear();
        self.status_label = format!(
            "Replaced {hits} match{} in {lines} line{}",
            if hits == 1 { "" } else { "es" },
            if lines == 1 { "" } else { "s" }
        );
        cx.notify();
    }

    pub fn jump_next_warning(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let warns = self.warning_indices();
        if warns.is_empty() {
            return;
        }
        let next = match self.active_index {
            Some(cur) => warns
                .iter()
                .copied()
                .find(|&i| i > cur)
                .unwrap_or(warns[0]),
            None => warns[0],
        };
        self.select_segment(next, window, cx);
        if let Some(seg) = self.segments.get(next) {
            self.seek_video(seg.start, cx);
        }
    }

    pub fn apply_glossary_to_current(&mut self, cx: &mut Context<Self>) {
        let pairs: Vec<(String, String)> = self
            .glossary_entries
            .iter()
            .filter_map(|e| {
                let s = e.source.trim();
                let t = e.target.trim();
                if !s.is_empty() && !t.is_empty() {
                    Some((s.to_string(), t.to_string()))
                } else {
                    None
                }
            })
            .collect();
        if pairs.is_empty() || self.segments.is_empty() {
            return;
        }
        self.push_undo_snapshot();
        let mut updated = 0;
        for seg in &mut self.segments {
            let orig = seg.km_text.clone();
            let mut next = orig.clone();
            for (src, dst) in &pairs {
                next = next.replace(src.as_str(), dst.as_str());
            }
            if next != orig {
                seg.km_text = next;
                updated += 1;
            }
        }
        self.preview_meta.clear();
        self.status_label = format!("Applied glossary to {updated} line(s)");
        cx.notify();
    }

    pub fn add_speaker_returning_name(&mut self, cx: &mut Context<Self>) -> String {
        let existing = self.speakers();
        let mut n = existing.len();
        let mut candidate = format!("SPEAKER_{n:02}");
        while existing.contains(&candidate) {
            n += 1;
            candidate = format!("SPEAKER_{n:02}");
        }
        self.custom_speakers.push(candidate.clone());
        let catalog = voices_for_backend(&self.tts_backend);
        let voice_id = catalog[n % catalog.len()].id.to_string();
        self.speaker_voices.insert(candidate.clone(), voice_id);
        self.speaker_voices_edited = true;
        self.show_speaker_bar = true;
        self.mark_script_dirty();
        self.status_label = format!("Added speaker {candidate}");
        cx.notify();
        candidate
    }

    pub fn add_speaker(&mut self, cx: &mut Context<Self>) {
        let _ = self.add_speaker_returning_name(cx);
    }

    pub fn remove_unused_speaker(&mut self, spk: &str, cx: &mut Context<Self>) {
        let speakers = self.speakers();
        if speakers.len() <= 1 {
            return;
        }
        let in_use = self.segments.iter().any(|s| {
            let key = if s.speaker.is_empty() {
                "SPEAKER_00"
            } else {
                s.speaker.as_str()
            };
            key == spk
        });
        if in_use {
            return;
        }
        self.custom_speakers.retain(|s| s != spk);
        self.speaker_voices.remove(spk);
        if self.speaker_filter.as_deref() == Some(spk) {
            self.speaker_filter = None;
        }
        if self.renaming_speaker.as_deref() == Some(spk) {
            self.renaming_speaker = None;
        }
        self.mark_script_dirty();
        self.status_label = format!("Removed unused speaker {spk}");
        cx.notify();
    }

    pub fn save_studio_defaults(&mut self, cx: &mut Context<Self>) {
        let defaults = StudioToolDefaults {
            asr_backend: self.asr_backend,
            asr_model: self.asr_model.clone(),
            source_lang: self.source_lang.clone(),
            diarize: self.diarize,
            num_speakers: self.num_speakers.clone(),
            translate_backend: self.translate_backend.clone(),
            tts_backend: self.tts_backend.clone(),
            tts_voice: self.tts_voice.clone(),
            bg_volume: self.bg_volume,
            duck: self.duck,
            remove_vocals: self.remove_vocals,
            dub_volume: self.dub_volume,
            normalize_dub: self.normalize_dub,
            fit_gaps: self.fit_gaps,
            match_delivery: self.match_delivery,
            subtitle_format: self.subtitle_format.clone(),
            dual_subtitles: self.dual_subtitles,
            burn_subtitles: self.burn_subtitles,
            subtitle_font_size: self.subtitle_font_size,
            subtitle_margin_v: self.subtitle_margin_v,
            subtitle_box: self.subtitle_box,
            subtitle_position: self.subtitle_position,
            subtitle_style: self.subtitle_style,
            subtitle_config: self.subtitle_config.clone(),
            soft_subtitles: self.soft_subtitles,
            show_subtitle_overlay: self.show_subtitle_overlay,
            dock_collapsed: self.dock_collapsed,
        };
        self.storage.save_defaults(&defaults);
        self.status_label = "Saved current studio settings as default".to_string();
        cx.notify();
    }

    pub fn reset_studio_defaults(&mut self, cx: &mut Context<Self>) {
        let d = StudioToolDefaults::default();
        self.asr_backend = d.asr_backend;
        self.asr_model = d.asr_model.clone();
        self.source_lang = d.source_lang.clone();
        self.diarize = d.diarize;
        self.num_speakers = d.num_speakers.clone();
        self.translate_backend = d.translate_backend.clone();
        self.tts_backend = d.tts_backend.clone();
        self.tts_voice = d.tts_voice.clone();
        self.reset_auto_speaker_voices();
        self.bg_volume = d.bg_volume;
        self.duck = d.duck;
        self.remove_vocals = d.remove_vocals;
        self.dub_volume = d.dub_volume;
        self.normalize_dub = d.normalize_dub;
        self.fit_gaps = d.fit_gaps;
        self.match_delivery = d.match_delivery;
        self.subtitle_format = d.subtitle_format.clone();
        self.dual_subtitles = d.dual_subtitles;
        self.burn_subtitles = d.burn_subtitles;
        self.subtitle_font_size = d.subtitle_font_size;
        self.subtitle_margin_v = d.subtitle_margin_v;
        self.subtitle_box = d.subtitle_box;
        self.subtitle_position = d.subtitle_position;
        self.subtitle_style = d.subtitle_style;
        self.subtitle_config = d.subtitle_config.clone();
        self.soft_subtitles = d.soft_subtitles;
        self.show_subtitle_overlay = d.show_subtitle_overlay;
        self.dock_collapsed = d.dock_collapsed;
        self.storage.save_defaults(&d);
        self.status_label = "Reset studio settings to factory defaults".to_string();
        cx.notify();
    }

    pub fn clear_session(&mut self, cx: &mut Context<Self>) {
        self.video_player.close();
        self.audio_player.stop();
        if let Some(old) = self.current_frame.take() {
            self.stale_frames.push(old);
        }
        self.current_frame_raw = None;
        if let Some((_, old_blur)) = self.blurred_frame_cache.take() {
            self.stale_frames.push(old_blur);
        }
        self.video_path.clear();
        self.output_path.clear();
        self.translated_json_path.clear();
        self.finished_video.clear();
        self.finished_subtitles.clear();
        self.segments.clear();
        self.custom_speakers.clear();
        self.reset_auto_speaker_voices();
        self.undo_stack.clear();
        self.redo_stack.clear();
        self.preview_meta.clear();
        self.embedded_subs.clear();
        self.waveform_peaks.clear();
        self.waveform_duration = 0.0;
        self.cut_ranges.clear();
        self.pending_cut_start = None;
        self.active_index = None;
        self.current_time = 0.0;
        self.video_duration = 0.0;
        self.is_playing = false;
        self.render_qc = None;
        self.error_msg.clear();
        self.current_step = 0;
        self.status_label = "Ready".to_string();
        cx.notify();
    }

    pub fn record_recent_session(&mut self) {
        if self.video_path.trim().is_empty() && self.translated_json_path.trim().is_empty() {
            return;
        }
        let id = if !self.video_path.is_empty() {
            self.video_path.clone()
        } else {
            self.translated_json_path.clone()
        };
        let name = get_base_name(&id);
        let entry = StudioSession {
            id: id.clone(),
            name,
            updated_at: chrono::Utc::now().timestamp_millis(),
            video_path: self.video_path.clone(),
            output_path: self.output_path.clone(),
            translated_json_path: self.translated_json_path.clone(),
            finished_video: self.finished_video.clone(),
            asr_backend: self.asr_backend,
            asr_model: self.asr_model.clone(),
            source_lang: self.source_lang.clone(),
            diarize: self.diarize,
            num_speakers: self.num_speakers.clone(),
            translate_backend: self.translate_backend.clone(),
            tts_backend: self.tts_backend.clone(),
            tts_voice: self.tts_voice.clone(),
            speaker_voices: self.speaker_voices.clone(),
            bg_volume: self.bg_volume,
            duck: self.duck,
            remove_vocals: self.remove_vocals,
            dub_volume: self.dub_volume,
            normalize_dub: self.normalize_dub,
            fit_gaps: self.fit_gaps,
            match_delivery: self.match_delivery,
            subtitle_format: self.subtitle_format.clone(),
            dual_subtitles: self.dual_subtitles,
            burn_subtitles: self.burn_subtitles,
            subtitle_font_size: self.subtitle_font_size,
            subtitle_margin_v: self.subtitle_margin_v,
            subtitle_box: self.subtitle_box,
            subtitle_position: self.subtitle_position,
            subtitle_style: self.subtitle_style,
            subtitle_config: self.subtitle_config.clone(),
            soft_subtitles: self.soft_subtitles,
        };
        self.recent_sessions.retain(|s| s.id != id);
        self.recent_sessions.insert(0, entry);
        self.recent_sessions.truncate(12);
        self.storage.save_recent_sessions(&self.recent_sessions);
    }

    pub fn apply_session(&mut self, session: StudioSession, cx: &mut Context<Self>) {
        self.asr_backend = session.asr_backend;
        self.asr_model = session.asr_model;
        self.source_lang = session.source_lang;
        self.diarize = session.diarize;
        self.num_speakers = session.num_speakers;
        self.translate_backend = session.translate_backend;
        self.tts_backend = normalize_tts_backend(&session.tts_backend);
        self.tts_voice = normalize_voice_for_backend(&session.tts_voice, &self.tts_backend);
        let saved_voices: HashMap<String, String> = session
            .speaker_voices
            .into_iter()
            .map(|(k, v)| (k, normalize_voice_for_backend(&v, &self.tts_backend)))
            .collect();
        self.bg_volume = session.bg_volume;
        self.duck = session.duck;
        self.remove_vocals = session.remove_vocals;
        self.dub_volume = session.dub_volume;
        self.normalize_dub = session.normalize_dub;
        self.fit_gaps = session.fit_gaps;
        self.match_delivery = session.match_delivery;
        self.subtitle_format = session.subtitle_format;
        self.dual_subtitles = session.dual_subtitles;
        self.burn_subtitles = session.burn_subtitles;
        self.subtitle_font_size = session.subtitle_font_size;
        self.subtitle_margin_v = session.subtitle_margin_v;
        self.subtitle_box = session.subtitle_box;
        self.subtitle_position = session.subtitle_position;
        self.subtitle_style = session.subtitle_style;
        self.subtitle_config = session.subtitle_config;
        self.soft_subtitles = session.soft_subtitles;

        if !session.video_path.is_empty() {
            self.open_video_file(session.video_path, cx);
        }
        if !saved_voices.is_empty() {
            self.speaker_voices = saved_voices;
        }
        if !session.output_path.is_empty() {
            self.output_path = session.output_path;
        }
        if !session.finished_video.is_empty() && PathBuf::from(&session.finished_video).is_file() {
            self.finished_video = session.finished_video;
        }
        if !session.translated_json_path.is_empty()
            && PathBuf::from(&session.translated_json_path).is_file()
        {
            self.load_translated_json_from_path(session.translated_json_path, cx);
        }
        cx.notify();
    }

    // ---- Native Async File Dialogs ----

    pub fn pick_video(&mut self, cx: &mut Context<Self>) {
        let rx = cx.prompt_for_paths(PathPromptOptions {
            files: true,
            directories: false,
            multiple: false,
            prompt: Some("Select input video".into()),
        });
        cx.spawn(async move |this, cx| {
            if let Ok(Ok(Some(paths))) = rx.await {
                if let Some(first) = paths.into_iter().next() {
                    let path_str = first.to_string_lossy().into_owned();
                    let _ = this.update(cx, |app, cx| app.open_video_file(path_str, cx));
                }
            }
        })
        .detach();
    }

    pub fn pick_output_path(&mut self, cx: &mut Context<Self>) {
        let dir = PathBuf::from(&self.output_path)
            .parent()
            .map(PathBuf::from)
            .or_else(|| {
                PathBuf::from(&self.video_path)
                    .parent()
                    .map(PathBuf::from)
            })
            .unwrap_or_else(|| dirs::video_dir().unwrap_or_else(|| PathBuf::from(".")));
        let suggested = if !self.output_path.is_empty() {
            get_base_name(&self.output_path)
        } else {
            "dubbed_km.mp4".to_string()
        };
        let rx = cx.prompt_for_new_path(&dir, Some(&suggested));
        cx.spawn(async move |this, cx| {
            if let Ok(Ok(Some(path))) = rx.await {
                let path_str = path.to_string_lossy().into_owned();
                let _ = this.update(cx, |app, cx| {
                    app.output_path = path_str;
                    cx.notify();
                });
            }
        })
        .detach();
    }

    pub fn pick_translated_json(&mut self, cx: &mut Context<Self>) {
        let rx = cx.prompt_for_paths(PathPromptOptions {
            files: true,
            directories: false,
            multiple: false,
            prompt: Some("Load translated JSON".into()),
        });
        cx.spawn(async move |this, cx| {
            if let Ok(Ok(Some(paths))) = rx.await {
                if let Some(first) = paths.into_iter().next() {
                    let path_str = first.to_string_lossy().into_owned();
                    let _ = this.update(cx, |app, cx| {
                        app.load_translated_json_from_path(path_str, cx)
                    });
                }
            }
        })
        .detach();
    }

    pub fn load_translated_json_from_path(&mut self, path: String, cx: &mut Context<Self>) {
        match backend::load_translated_json(&path) {
            Ok(raw) => {
                let segs: Vec<Segment> = raw
                    .get("segments")
                    .and_then(|v| serde_json::from_value(v.clone()).ok())
                    .unwrap_or_default();
                let loaded_genders: Option<HashMap<String, String>> = raw
                    .get("speaker_genders")
                    .and_then(|v| serde_json::from_value(v.clone()).ok());
                let loaded_pitches: Option<HashMap<String, f64>> = raw
                    .get("speaker_pitches")
                    .and_then(|v| serde_json::from_value(v.clone()).ok());
                self.translated_json_path = path.clone();
                self.segments = segs;
                if !self.speaker_voices_edited && loaded_genders.is_some() {
                    let auto_voices = resolve_speaker_voices_for_backend(
                        loaded_genders.as_ref(),
                        loaded_pitches.as_ref(),
                        &self.tts_backend,
                    );
                    if !auto_voices.is_empty() {
                        self.speaker_voices = auto_voices;
                    }
                }
                self.undo_stack.clear();
                self.redo_stack.clear();
                self.preview_meta.clear();
                self.mark_script_dirty();
                self.active_index = None;
                self.error_msg.clear();
                self.status_label = format!(
                    "Loaded {} lines from {}",
                    self.segments.len(),
                    get_base_name(&path)
                );
                self.record_recent_session();
            }
            Err(e) => {
                self.error_msg = e;
            }
        }
        cx.notify();
    }

    pub fn pick_import_subtitle(&mut self, cx: &mut Context<Self>) {
        let rx = cx.prompt_for_paths(PathPromptOptions {
            files: true,
            directories: false,
            multiple: false,
            prompt: Some("Import subtitle (.srt, .vtt, .ass)".into()),
        });
        cx.spawn(async move |this, cx| {
            if let Ok(Ok(Some(paths))) = rx.await {
                if let Some(first) = paths.into_iter().next() {
                    let sub_path = first.to_string_lossy().into_owned();
                    let _ = this.update(cx, |app, cx| app.run_import_subtitle_file(sub_path, cx));
                }
            }
        })
        .detach();
    }

    pub fn run_import_subtitle_file(&mut self, sub_path: String, cx: &mut Context<Self>) {
        self.importing_subs = true;
        self.error_msg.clear();
        self.status_label = format!("Importing {}…", get_base_name(&sub_path));
        cx.notify();

        let video_opt = (!self.video_path.trim().is_empty()).then(|| self.video_path.clone());
        let backend_name = self.translate_backend.clone();
        let src_lang = Some(self.source_lang.clone());
        let glossary = self.glossary_json_value();
        let llm = self.llm_json_value();

        cx.spawn(async move |this, cx| {
            let res = cx
                .background_executor()
                .spawn(async move {
                    backend::import_subtitle_file(
                        &sub_path,
                        video_opt.as_deref(),
                        "auto",
                        &backend_name,
                        src_lang.as_deref(),
                        glossary.as_ref(),
                        llm.as_ref(),
                    )
                })
                .await;
            let _ = this.update(cx, |app, cx| {
                app.importing_subs = false;
                match res {
                    Ok(imported) => {
                        app.push_undo_snapshot();
                        let had_existing = !app.segments.is_empty();
                        let (next_segs, preserved_cnt) = if had_existing {
                            merge_imported_subtitle_preserving_speakers(
                                &app.segments,
                                &imported.segments,
                            )
                        } else {
                            (imported.segments, 0)
                        };

                        if had_existing && preserved_cnt > 0 && !app.translated_json_path.trim().is_empty() {
                            // Keep existing project JSON path, speaker voices, & voice profiles intact!
                            app.segments = next_segs;
                            let _ = backend::save_translated_segments(
                                &app.translated_json_path,
                                &app.segments,
                            );
                            app.status_label = format!(
                                "Imported {} translated lines (speakers & voices preserved)",
                                preserved_cnt
                            );
                        } else {
                            app.translated_json_path = imported.translated_json;
                            app.segments = next_segs;
                            app.status_label =
                                format!("Imported {} subtitle lines", app.segments.len());
                        }
                        app.preview_meta.clear();
                        app.mark_script_dirty();
                        if app.segments.iter().any(|s| !s.km_text.trim().is_empty()) {
                            app.current_step = app.current_step.max(2);
                        }
                    }
                    Err(e) => {
                        app.error_msg = e;
                    }
                }
                cx.notify();
            });
        })
        .detach();
    }

    pub fn run_import_embedded_track(&mut self, stream_index: usize, cx: &mut Context<Self>) {
        if self.video_path.trim().is_empty() {
            return;
        }
        self.importing_subs = true;
        self.error_msg.clear();
        self.status_label = format!("Extracting embedded track #{stream_index}…");
        cx.notify();

        let video = self.video_path.clone();
        let backend_name = self.translate_backend.clone();
        let src_lang = Some(self.source_lang.clone());
        let glossary = self.glossary_json_value();
        let llm = self.llm_json_value();

        cx.spawn(async move |this, cx| {
            let res = cx
                .background_executor()
                .spawn(async move {
                    backend::extract_embedded_subtitle(
                        &video,
                        stream_index,
                        "auto",
                        &backend_name,
                        src_lang.as_deref(),
                        glossary.as_ref(),
                        llm.as_ref(),
                    )
                })
                .await;
            let _ = this.update(cx, |app, cx| {
                app.importing_subs = false;
                match res {
                    Ok(imported) => {
                        app.translated_json_path = imported.translated_json;
                        app.segments = imported.segments;
                        app.preview_meta.clear();
                        app.mark_script_dirty();
                        app.status_label = format!(
                            "Imported {} lines from track #{stream_index}",
                            app.segments.len()
                        );
                    }
                    Err(e) => app.error_msg = e,
                }
                cx.notify();
            });
        })
        .detach();
    }

    // ---- Pipeline & Backend Tasks ----

    fn glossary_json_value(&self) -> Option<serde_json::Value> {
        let map = self.glossary_map();
        if map.is_empty() {
            None
        } else {
            serde_json::to_value(map).ok()
        }
    }

    pub fn has_gemini_key(&self) -> bool {
        let gem_llm = self.llm_config.provider_entry(LlmProvider::Gemini);
        if !gem_llm.api_key.trim().is_empty() {
            return true;
        }
        let llm_url = gem_llm.base_url.trim();
        if !llm_url.is_empty() && !llm_url.starts_with("https://generativelanguage.googleapis.com") {
            return true;
        }
        if !self.asr_cloud_configs.gemini.api_key.trim().is_empty() {
            return true;
        }
        std::env::var("GEMINI_API_KEY")
            .map(|v| !v.trim().is_empty())
            .unwrap_or(false)
    }

    pub fn effective_tts_config(&self) -> Option<serde_json::Value> {
        if self.tts_backend != "gemini" {
            return None;
        }
        let gem_llm = self.llm_config.provider_entry(LlmProvider::Gemini);
        let gem_asr = &self.asr_cloud_configs.gemini;
        let api_key = if !gem_llm.api_key.trim().is_empty() {
            gem_llm.api_key.trim().to_string()
        } else {
            gem_asr.api_key.trim().to_string()
        };
        let base_url = if !gem_llm.base_url.trim().is_empty() {
            gem_llm.base_url.trim().to_string()
        } else if !gem_asr.base_url.trim().is_empty() {
            gem_asr.base_url.trim().to_string()
        } else {
            LlmProvider::Gemini.default_base_url().to_string()
        };
        Some(serde_json::json!({
            "provider": "gemini",
            "base_url": base_url,
            "api_key": api_key,
        }))
    }

    pub fn switch_tts_backend(&mut self, next_backend: String) {
        if self.tts_backend == next_backend {
            return;
        }
        self.tts_backend = next_backend.clone();
        if supports_voice_picker(&next_backend) {
            self.tts_voice = map_voice_to_backend(&self.tts_voice, &next_backend);
            for voice in self.speaker_voices.values_mut() {
                *voice = map_voice_to_backend(voice, &next_backend);
            }
            for seg in &mut self.segments {
                if let Some(v) = seg.voice.as_mut() {
                    *v = map_voice_to_backend(v, &next_backend);
                }
            }
            if !self.speaker_voices.contains_key("SPEAKER_00") {
                self.speaker_voices
                    .insert("SPEAKER_00".to_string(), self.tts_voice.clone());
            }
        }
        self.preview_meta.clear();
    }

    pub fn video_content_rect(&self) -> (f32, f32, f32, f32) {
        let b = self.video_stage_bounds;
        compute_video_content_rect(
            f32::from(b.origin.x),
            f32::from(b.origin.y),
            f32::from(b.size.width),
            f32::from(b.size.height),
            self.video_natural_size.0,
            self.video_natural_size.1,
        )
    }

    pub fn display_video_frame(&self) -> Option<&Arc<RenderImage>> {
        if self.monitor_mode == MonitorMode::Original {
            self.blurred_frame_cache
                .as_ref()
                .map(|(_, img)| img)
                .or(self.current_frame.as_ref())
        } else {
            self.current_frame.as_ref()
        }
    }

    fn sync_blurred_preview_frame(&mut self) {
        if self.monitor_mode != MonitorMode::Original {
            if let Some((_, old)) = self.blurred_frame_cache.take() {
                self.stale_frames.push(old);
            }
            return;
        }
        let Some(raw) = &self.current_frame_raw else {
            if let Some((_, old)) = self.blurred_frame_cache.take() {
                self.stale_frames.push(old);
            }
            return;
        };
        let Some(fp) =
            compute_blur_fingerprint(raw.generation, &self.blur_regions, self.current_time)
        else {
            if let Some((_, old)) = self.blurred_frame_cache.take() {
                self.stale_frames.push(old);
            }
            return;
        };
        if self.blurred_frame_cache.as_ref().map(|(k, _)| *k) == Some(fp) {
            return;
        }
        if let Some(blurred) = render_blurred_frame(
            &raw.bgra,
            raw.width,
            raw.height,
            &self.blur_regions,
            self.current_time,
        ) {
            if let Some((_, old)) = self.blurred_frame_cache.replace((fp, blurred)) {
                self.stale_frames.push(old);
            }
        }
    }

    pub fn subtitle_config_payload(&self) -> serde_json::Value {
        self.subtitle_config.to_python_json(
            self.subtitle_style,
            self.subtitle_font_size,
            self.subtitle_margin_v,
            self.subtitle_position,
            self.subtitle_box,
        )
    }

    pub fn apply_subtitle_style_preset(&mut self, style: SubtitleStyle, cx: &mut Context<Self>) {
        let (sz, mg, bx, mut cfg) = SubtitleConfig::preset_bundle(style);
        // Preserve user's chosen font family, custom position, dual order, and viral chunk setting
        cfg.font_name = self.subtitle_config.font_name.clone();
        cfg.align = self.subtitle_config.align;
        cfg.custom_x = self.subtitle_config.custom_x;
        cfg.custom_y = self.subtitle_config.custom_y;
        cfg.per_speaker_colors = self.subtitle_config.per_speaker_colors;
        cfg.dual_order = self.subtitle_config.dual_order;
        cfg.source_scale = self.subtitle_config.source_scale;
        cfg.max_chars_per_line = self.subtitle_config.max_chars_per_line;
        cfg.chunk_words = self.subtitle_config.chunk_words;
        self.subtitle_style = style;
        self.subtitle_font_size = sz;
        self.subtitle_margin_v = mg;
        self.subtitle_box = bx;
        self.subtitle_config = cfg;
        cx.notify();
    }

    pub fn save_current_subtitle_preset(&mut self, cx: &mut Context<Self>) {
        let next_num = self.subtitle_presets.len() + 1;
        let name = format!("{} #{}", self.subtitle_style.label(), next_num);
        let id = format!("subpre-{}", chrono::Utc::now().timestamp_millis());
        let preset = SubtitlePreset {
            id,
            name: name.clone(),
            style: self.subtitle_style,
            font_size: self.subtitle_font_size,
            margin_v: self.subtitle_margin_v,
            position: self.subtitle_position,
            subtitle_box: self.subtitle_box,
            config: self.subtitle_config.clone(),
        };
        self.subtitle_presets.insert(0, preset);
        self.subtitle_presets.truncate(16);
        self.storage.save_subtitle_presets(&self.subtitle_presets);
        self.status_label = format!("Saved subtitle preset '{name}'");
        cx.notify();
    }

    pub fn apply_saved_subtitle_preset(&mut self, preset: &SubtitlePreset, cx: &mut Context<Self>) {
        self.subtitle_style = preset.style;
        self.subtitle_font_size = preset.font_size;
        self.subtitle_margin_v = preset.margin_v;
        self.subtitle_position = preset.position;
        self.subtitle_box = preset.subtitle_box;
        self.subtitle_config = preset.config.clone();
        self.status_label = format!("Applied subtitle preset '{}'", preset.name);
        cx.notify();
    }

    pub fn delete_subtitle_preset(&mut self, id: &str, cx: &mut Context<Self>) {
        self.subtitle_presets.retain(|p| p.id != id);
        self.storage.save_subtitle_presets(&self.subtitle_presets);
        cx.notify();
    }

    pub fn shift_all_subtitles(&mut self, delta_sec: f64, cx: &mut Context<Self>) {
        if self.segments.is_empty() || self.running {
            return;
        }
        self.push_undo_snapshot();
        self.segments = shift_segments_time(&self.segments, delta_sec);
        self.mark_script_dirty();
        self.status_label = format!(
            "Shifted {} subtitles by {:+.2}s",
            self.segments.len(),
            delta_sec
        );
        cx.notify();
    }

    pub fn close_all_subtitle_gaps(&mut self, cx: &mut Context<Self>) {
        if self.segments.is_empty() || self.running {
            return;
        }
        let (next, closed) = close_subtitle_gaps(&self.segments, 0.25);
        if closed == 0 {
            self.status_label = "No tiny subtitle gaps (<0.25s) to close".to_string();
            cx.notify();
            return;
        }
        self.push_undo_snapshot();
        self.segments = next;
        self.mark_script_dirty();
        self.status_label = format!("Closed {closed} short subtitle gaps (<0.25s)");
        cx.notify();
    }

    pub fn auto_format_all_subtitles(&mut self, cx: &mut Context<Self>) {
        if self.segments.is_empty() || self.running {
            return;
        }
        let max_chars = if self.subtitle_config.max_chars_per_line > 0 {
            self.subtitle_config.max_chars_per_line as usize
        } else {
            34
        };
        let (next, touched) = auto_format_subtitles(&self.segments, max_chars, 0.8);
        if touched == 0 {
            self.status_label = "Subtitles are already cleanly formatted".to_string();
            cx.notify();
            return;
        }
        self.push_undo_snapshot();
        self.segments = next;
        self.mark_script_dirty();
        self.status_label = format!("Formatted {touched} subtitle lines (Khmer-safe wrap)");
        cx.notify();
    }

    pub fn quick_burn_subtitles_now(&mut self, cx: &mut Context<Self>) {
        let src = if !self.finished_video.is_empty() && PathBuf::from(&self.finished_video).is_file() {
            self.finished_video.clone()
        } else {
            self.video_path.clone()
        };
        if src.trim().is_empty() || self.segments.is_empty() || self.running || self.burning_subtitles_only {
            return;
        }
        // Ensure translated JSON exists on disk for Python subtitle renderer
        let tj_path = if !self.translated_json_path.trim().is_empty() {
            let _ = backend::save_translated_segments(&self.translated_json_path, &self.segments);
            self.translated_json_path.clone()
        } else {
            let tmp = std::env::temp_dir()
                .join(format!("khmer_quick_burn_{}.json", chrono::Utc::now().timestamp_millis()))
                .to_string_lossy()
                .into_owned();
            if let Err(e) = backend::save_translated_segments(&tmp, &self.segments) {
                self.error_msg = e;
                cx.notify();
                return;
            }
            tmp
        };

        let dir = PathBuf::from(&src)
            .parent()
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("."));
        let stem = get_base_name(&src)
            .rsplit_once('.')
            .map(|(s, _)| s.to_string())
            .unwrap_or_else(|| "video".to_string());
        let suggested = format!("{stem}_subbed.mp4");
        let dual = self.dual_subtitles;
        let soft_cc = self.soft_subtitles;
        let sub_cfg = self.subtitle_config_payload();
        let blur = self.active_blur_payload();

        let rx = cx.prompt_for_new_path(&dir, Some(&suggested));
        cx.spawn(async move |this, cx| {
            if let Ok(Ok(Some(path))) = rx.await {
                let out_str = path.to_string_lossy().into_owned();
                let _ = this.update(cx, |app, cx| {
                    app.burning_subtitles_only = true;
                    app.error_msg.clear();
                    app.status_label = "Quick-burning styled subtitles onto video…".to_string();
                    cx.notify();
                });
                let res = cx
                    .background_executor()
                    .spawn(async move {
                        backend::quick_burn_subtitles(
                            &src,
                            &tj_path,
                            &out_str,
                            dual,
                            soft_cc,
                            Some(&sub_cfg),
                            blur.as_ref(),
                        )
                    })
                    .await;
                let _ = this.update(cx, |app, cx| {
                    app.burning_subtitles_only = false;
                    match res {
                        Ok(out) => {
                            app.finished_video = out.clone();
                            app.monitor_mode = MonitorMode::Dubbed;
                            app.load_monitor_media(&out);
                            app.status_label =
                                format!("Quick-burned subtitles: {}", get_base_name(&out));
                        }
                        Err(e) => app.error_msg = e,
                    }
                    cx.notify();
                });
            }
        })
        .detach();
    }

    pub fn active_blur_payload(&self) -> Option<serde_json::Value> {
        let enabled: Vec<BlurRegion> = self
            .blur_regions
            .iter()
            .copied()
            .filter(|r| r.enabled)
            .collect();
        match enabled.len() {
            0 => None,
            1 => serde_json::to_value(enabled[0]).ok(),
            _ => serde_json::to_value(enabled).ok(),
        }
    }

    pub fn insert_blur_region(&mut self, region: Option<BlurRegion>, cx: &mut Context<Self>) {
        if self.monitor_mode != MonitorMode::Original {
            self.set_monitor_mode(MonitorMode::Original, cx);
        }
        let mut next = region.unwrap_or_else(BlurRegion::centered_default);
        next.enabled = true;
        // Slightly cascade if another mask sits on the exact same spot
        let mut attempts = 0;
        while attempts < 6
            && self
                .blur_regions
                .iter()
                .any(|r| (r.x - next.x).abs() < 0.015 && (r.y - next.y).abs() < 0.015)
        {
            next.x = (next.x + 0.03).min((1.0 - next.w).max(0.0));
            next.y = (next.y + 0.03).min((1.0 - next.h).max(0.0));
            attempts += 1;
        }
        self.blur_regions.push(next);
        self.selected_blur_idx = Some(self.blur_regions.len() - 1);
        self.blur_draw_mode = false;
        self.tools_tab = ToolsTab::Video;
        cx.notify();
    }

    pub fn duplicate_blur_region(&mut self, idx: usize, cx: &mut Context<Self>) {
        let Some(src) = self.blur_regions.get(idx).copied() else {
            return;
        };
        let mut copy = src;
        copy.x = (copy.x + 0.035).min((1.0 - copy.w).max(0.0));
        copy.y = (copy.y + 0.035).min((1.0 - copy.h).max(0.0));
        copy.enabled = true;
        self.blur_regions.push(copy);
        self.selected_blur_idx = Some(self.blur_regions.len() - 1);
        self.blur_draw_mode = false;
        cx.notify();
    }

    pub fn delete_blur_region(&mut self, idx: usize, cx: &mut Context<Self>) {
        if idx >= self.blur_regions.len() {
            return;
        }
        self.blur_regions.remove(idx);
        self.timeline_drag = None;
        self.blur_center_snap = (false, false);
        self.selected_blur_idx = if self.blur_regions.is_empty() {
            None
        } else {
            Some(idx.min(self.blur_regions.len() - 1))
        };
        cx.notify();
    }

    pub fn clear_all_blur_regions(&mut self, cx: &mut Context<Self>) {
        self.blur_regions.clear();
        self.selected_blur_idx = None;
        self.blur_draw_mode = false;
        self.blur_center_snap = (false, false);
        self.timeline_drag = None;
        cx.notify();
    }

    fn llm_json_value(&self) -> Option<serde_json::Value> {
        if self.translate_backend == "llm" {
            Some(self.llm_config.to_python_json())
        } else {
            None
        }
    }

    fn effective_asr_config(&self) -> (String, Option<String>, Option<serde_json::Value>) {
        if self.asr_backend == AsrBackend::Local {
            return (self.asr_model.clone(), None, None);
        }
        let cfg = self
            .asr_cloud_configs
            .get(self.asr_backend)
            .cloned()
            .unwrap_or_else(|| AsrCloudConfigs::default().groq);
        let mut api_key = cfg.api_key.clone();
        if api_key.trim().is_empty()
            && self.asr_backend == AsrBackend::Gemini
            && self.llm_config.provider == LlmProvider::Gemini
        {
            api_key = self.llm_config.api_key.clone();
        }
        let val = serde_json::json!({
            "backend": self.asr_backend.as_str(),
            "model": cfg.model,
            "base_url": cfg.base_url,
            "api_key": api_key,
        });
        (cfg.model, Some(cfg.base_url), Some(val))
    }

    pub fn build_dubbing_options(
        &self,
        mode: &str,
        video_override: Option<String>,
        output_override: Option<String>,
    ) -> DubbingOptions {
        let (asr_model, asr_base_url, asr_config) = self.effective_asr_config();
        let num_speakers = self.num_speakers.trim().parse::<u32>().ok().filter(|&n| n > 0);
        // Only forward speaker_voices as explicit overrides when the user actually
        // edited voices (otherwise Python resolves auto-detected genders cleanly
        // and Match Delivery can fix fallback/imported subtitle genders too).
        let speaker_voices = if self.speaker_voices_edited && !self.speaker_voices.is_empty() {
            serde_json::to_value(&self.speaker_voices).ok()
        } else {
            None
        };
        let blur_region = self.active_blur_payload();
        let video_path = video_override.unwrap_or_else(|| self.video_path.clone());
        let output_path = output_override.or_else(|| {
            if self.output_path.trim().is_empty() {
                None
            } else {
                Some(self.output_path.clone())
            }
        });
        let translated_json_path = if mode == "render" && !self.translated_json_path.trim().is_empty() {
            Some(self.translated_json_path.clone())
        } else {
            None
        };
        DubbingOptions {
            video_path,
            output_path,
            mode: Some(mode.to_string()),
            translated_json_path,
            subtitle_input: None,
            asr_backend: self.asr_backend.as_str().to_string(),
            asr_model,
            asr_base_url,
            asr_config,
            source_lang: Some(self.source_lang.clone()),
            diarize: self.diarize,
            num_speakers,
            translate_backend: self.translate_backend.clone(),
            glossary: self.glossary_json_value(),
            llm_config: self.llm_json_value(),
            tts_backend: self.tts_backend.clone(),
            tts_config: self.effective_tts_config(),
            voice: self.tts_voice.clone(),
            speaker_voices,
            bg_volume: self.bg_volume,
            duck: self.duck,
            remove_vocals: self.remove_vocals,
            dub_volume: self.dub_volume,
            normalize_dub: self.normalize_dub,
            subtitle_format: if self.subtitle_format == "none" {
                None
            } else {
                Some(self.subtitle_format.clone())
            },
            dual_subtitles: self.dual_subtitles,
            burn_subtitles: self.burn_subtitles,
            subtitle_font_size: self.subtitle_font_size,
            subtitle_margin_v: self.subtitle_margin_v,
            subtitle_box: self.subtitle_box,
            subtitle_position: self.subtitle_position.as_str().to_string(),
            subtitle_style: Some(self.subtitle_style.as_str().to_string()),
            subtitle_config: Some(self.subtitle_config_payload()),
            soft_subtitles: self.soft_subtitles,
            blur_region,
            fit_gaps: self.fit_gaps,
            match_delivery: self.match_delivery,
            no_asr_cache: false,
        }
    }

    fn push_pipeline_log(&mut self, raw: String) {
        let is_prog = is_tqdm_progress_line(&raw);
        let (detail, frac) = parse_realtime_pipeline_log(&raw);
        if let Some(d) = detail {
            self.live_stage_detail = Some(d);
        }
        if let Some(f) = frac {
            self.live_sub_fraction = Some(f);
        }
        let cleaned = sanitize_pipeline_log_line(&raw);
        if cleaned.is_empty() {
            return;
        }
        if is_prog {
            let formatted = format!("[progress] {cleaned}");
            if let Some(last) = self.logs.last_mut() {
                if last.starts_with("[progress] ") {
                    *last = formatted;
                    return;
                }
            }
            self.logs.push(formatted);
        } else {
            self.logs.push(cleaned);
        }
        if self.logs.len() > 2000 {
            self.logs.drain(0..500);
        }
    }

    pub fn run_pipeline(&mut self, mode: &str, cx: &mut Context<Self>) {
        self.run_pipeline_impl(mode, false, cx);
    }

    pub fn run_pipeline_fresh(&mut self, mode: &str, cx: &mut Context<Self>) {
        self.run_pipeline_impl(mode, true, cx);
    }

    fn run_pipeline_impl(&mut self, mode: &str, force_fresh_asr: bool, cx: &mut Context<Self>) {
        if self.running || self.video_path.trim().is_empty() {
            return;
        }
        // Save edited segments back to translated_json before render
        if mode == "render" && !self.translated_json_path.trim().is_empty() && !self.segments.is_empty() {
            if let Err(e) = backend::save_translated_segments(&self.translated_json_path, &self.segments) {
                self.error_msg = e;
                cx.notify();
                return;
            }
        }

        let mut options = self.build_dubbing_options(mode, None, None);
        options.no_asr_cache = force_fresh_asr;
        let mode_owned = mode.to_string();
        self.running = true;
        self.running_mode = Some(mode_owned.clone());
        self.can_retry_translate = false;
        self.error_msg.clear();
        self.current_step = if mode == "render" { 3 } else { 1 };
        self.run_started_at = Some(Instant::now());
        self.run_elapsed_sec = 0;
        self.live_stage_detail = None;
        self.live_sub_fraction = None;
        self.status_label = match mode {
            "transcribe" => "Transcribing speech…".to_string(),
            "prepare" => "Transcribing & translating…".to_string(),
            "render" => "Rendering Khmer dub…".to_string(),
            _ => "Running full dub pipeline…".to_string(),
        };
        self.logs.push(format!("--- Starting pipeline ({mode}) ---"));
        cx.notify();

        let (tx, rx) = std::sync::mpsc::channel::<PipelineEvent>();
        let bg_task = cx.background_executor().spawn(async move {
            backend::execute_pipeline(options, move |ev| {
                let _ = tx.send(ev);
            })
        });

        cx.spawn(async move |this, cx| {
            // Poll event channel while pipeline runs
            let mut bg = Some(bg_task);
            loop {
                while let Ok(ev) = rx.try_recv() {
                    let _ = this.update(cx, |app, cx| {
                        match ev {
                            PipelineEvent::Log(line) => {
                                app.push_pipeline_log(line);
                            }
                            PipelineEvent::Stage(st) => {
                                app.current_step = st.step;
                                app.status_label = st.label;
                                app.live_stage_detail = None;
                                app.live_sub_fraction = None;
                            }
                        }
                        cx.notify();
                    });
                }

                if bg.as_ref().is_none() {
                    break;
                }
                cx.background_executor()
                    .timer(Duration::from_millis(80))
                    .await;

                // Try polling completion non-blockingly via futures-lite? Simpler: check if channel disconnected!
                match rx.try_recv() {
                    Ok(ev) => {
                        let _ = this.update(cx, |app, cx| {
                            match ev {
                                PipelineEvent::Log(line) => app.push_pipeline_log(line),
                                PipelineEvent::Stage(st) => {
                                    app.current_step = st.step;
                                    app.status_label = st.label;
                                    app.live_stage_detail = None;
                                    app.live_sub_fraction = None;
                                }
                            }
                            cx.notify();
                        });
                    }
                    Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                        let res = bg.take().unwrap().await;
                        let _ = this.update(cx, |app, cx| {
                            app.running = false;
                            app.running_mode = None;
                            app.run_started_at = None;
                            app.live_stage_detail = None;
                            app.live_sub_fraction = None;
                            match res {
                                Ok(result) => {
                                    if let Some(tj) = result.translated_json {
                                        app.translated_json_path = tj;
                                    }
                                    if let Some(segs) = result.segments {
                                        app.segments = segs;
                                        app.preview_meta.clear();
                                        app.mark_script_dirty();
                                    }
                                    if !app.speaker_voices_edited && result.speaker_genders.is_some() {
                                        let auto_voices = resolve_speaker_voices_for_backend(
                                            result.speaker_genders.as_ref(),
                                            result.speaker_pitches.as_ref(),
                                            &app.tts_backend,
                                        );
                                        if !auto_voices.is_empty() {
                                            app.speaker_voices = auto_voices;
                                        }
                                    }
                                    if let Some(subp) = result.subtitles_path {
                                        app.finished_subtitles = subp;
                                    }
                                    if let Some(qc) = result.qc {
                                        app.render_qc = Some(qc);
                                    }
                                    if let Some(out_vid) = result.output_video {
                                        app.finished_video = out_vid.clone();
                                        app.current_step = 4;
                                        app.status_label =
                                            format!("Dubbed: {}", get_base_name(&out_vid));
                                        app.set_monitor_mode(MonitorMode::Dubbed, cx);
                                    } else if mode_owned == "transcribe" {
                                        app.current_step = 1;
                                        app.status_label = format!(
                                            "Transcribed {} lines — ready to translate",
                                            app.segments.len()
                                        );
                                    } else if mode_owned == "prepare" {
                                        app.current_step = 2;
                                        app.status_label = format!(
                                            "Prepared {} lines",
                                            app.segments.len()
                                        );
                                    }
                                    app.record_recent_session();
                                }
                                Err(err) => {
                                    if app.current_step == 2 && mode_owned == "prepare" {
                                        app.can_retry_translate = true;
                                    }
                                    app.error_msg = err;
                                    app.status_label = "Pipeline failed".to_string();
                                }
                            }
                            cx.notify();
                        });
                        break;
                    }
                    Err(std::sync::mpsc::TryRecvError::Empty) => {}
                }
            }
        })
        .detach();
    }

    pub fn preview_segment(&mut self, idx: usize, cx: &mut Context<Self>) {
        let Some(seg) = self.segments.get(idx).cloned() else {
            return;
        };
        if seg.km_text.trim().is_empty() {
            return;
        }
        let voice = seg
            .voice
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .or_else(|| self.speaker_voices.get(&seg.speaker).cloned())
            .unwrap_or_else(|| self.tts_voice.clone());
        let backend_name = self.tts_backend.clone();
        let tts_config = self.effective_tts_config();
        let slot_dur = (seg.end - seg.start).max(0.1);
        self.previewing_idx = Some(idx);
        cx.notify();

        cx.spawn(async move |this, cx| {
            let res = cx
                .background_executor()
                .spawn(async move {
                    backend::preview_segment_tts(
                        &seg.km_text,
                        slot_dur,
                        &backend_name,
                        &voice,
                        seg.rate,
                        seg.pitch,
                        seg.emotion.as_deref(),
                        tts_config.as_ref(),
                    )
                })
                .await;
            let _ = this.update(cx, |app, cx| {
                app.previewing_idx = None;
                match res {
                    Ok(pr) => {
                        app.preview_meta.insert(
                            idx,
                            PreviewMeta {
                                duration: pr.duration,
                                tempo: pr.tempo,
                            },
                        );
                        app.mark_script_dirty();
                        if let Err(e) = app.audio_player.play(&pr.wav_path) {
                            app.error_msg = e;
                        }
                    }
                    Err(e) => app.error_msg = e,
                }
                cx.notify();
            });
        })
        .detach();
    }

    pub fn preview_speaker_voice(&mut self, speaker: String, cx: &mut Context<Self>) {
        let sample = get_speaker_preview_sample_text(&self.segments, &speaker);
        let voice = self
            .speaker_voices
            .get(&speaker)
            .cloned()
            .unwrap_or_else(|| self.tts_voice.clone());
        let backend_name = self.tts_backend.clone();
        let tts_config = self.effective_tts_config();
        self.previewing_speaker = Some(speaker);
        cx.notify();

        cx.spawn(async move |this, cx| {
            let res = cx
                .background_executor()
                .spawn(async move {
                    backend::preview_segment_tts(
                        &sample,
                        0.0,
                        &backend_name,
                        &voice,
                        None,
                        None,
                        None,
                        tts_config.as_ref(),
                    )
                })
                .await;
            let _ = this.update(cx, |app, cx| {
                app.previewing_speaker = None;
                match res {
                    Ok(pr) => {
                        if let Err(e) = app.audio_player.play(&pr.wav_path) {
                            app.error_msg = e;
                        }
                    }
                    Err(e) => app.error_msg = e,
                }
                cx.notify();
            });
        })
        .detach();
    }

    pub fn preview_all_segments(&mut self, cx: &mut Context<Self>) {
        if self.preview_all_running || self.segments.is_empty() {
            return;
        }
        self.preview_all_running = true;
        self.preview_all_stop.store(false, Ordering::Release);
        self.status_label = "Checking TTS speed for all lines…".to_string();
        cx.notify();

        let items: Vec<serde_json::Value> = self
            .segments
            .iter()
            .enumerate()
            .filter(|(_, s)| !s.km_text.trim().is_empty())
            .map(|(idx, s)| {
                let voice = s
                    .voice
                    .as_deref()
                    .map(str::trim)
                    .filter(|v| !v.is_empty())
                    .map(str::to_string)
                    .or_else(|| self.speaker_voices.get(&s.speaker).cloned())
                    .unwrap_or_else(|| self.tts_voice.clone());
                serde_json::json!({
                    "index": idx,
                    "text": s.km_text,
                    "slot_duration": (s.end - s.start).max(0.1),
                    "voice": voice,
                    "rate": s.rate.unwrap_or(0),
                    "pitch": s.pitch.unwrap_or(0),
                    "emotion": s.emotion.as_deref().unwrap_or(""),
                })
            })
            .collect();
        let backend_name = self.tts_backend.clone();
        let default_voice = self.tts_voice.clone();
        let tts_config = self.effective_tts_config();
        let stop_flag = Arc::clone(&self.preview_all_stop);

        cx.spawn(async move |this, cx| {
            for chunk in items.chunks(12) {
                if stop_flag.load(Ordering::Acquire) {
                    break;
                }
                let batch = chunk.to_vec();
                let b = backend_name.clone();
                let v = default_voice.clone();
                let tc = tts_config.clone();
                let res = cx
                    .background_executor()
                    .spawn(async move { backend::preview_segments_batch(&batch, &b, &v, tc.as_ref()) })
                    .await;
                let ok = this
                    .update(cx, |app, cx| match res {
                        Ok(list) => {
                            for item in list {
                                app.preview_meta.insert(
                                    item.index,
                                    PreviewMeta {
                                        duration: item.duration,
                                        tempo: item.tempo,
                                    },
                                );
                            }
                            app.mark_script_dirty();
                            cx.notify();
                        }
                        Err(e) => {
                            app.error_msg = e;
                            cx.notify();
                        }
                    })
                    .is_ok();
                if !ok {
                    break;
                }
            }
            let _ = this.update(cx, |app, cx| {
                app.preview_all_running = false;
                app.status_label = format!("Checked {} lines", app.preview_meta.len());
                cx.notify();
            });
        })
        .detach();
    }

    pub fn preview_dub_mix(&mut self, cx: &mut Context<Self>) {
        if self.mix_preview_playing {
            self.stop_mix_preview_sync();
            cx.notify();
            return;
        }
        if self.mix_preview_loading
            || self.video_path.trim().is_empty()
            || self.translated_json_path.trim().is_empty()
        {
            return;
        }
        if let Err(e) = backend::save_translated_segments(&self.translated_json_path, &self.segments) {
            self.error_msg = e;
            cx.notify();
            return;
        }
        let opts = MixPreviewOptions {
            video_path: self.video_path.clone(),
            translated_json: self.translated_json_path.clone(),
            tts_backend: self.tts_backend.clone(),
            tts_config: self.effective_tts_config(),
            voice: self.tts_voice.clone(),
            speaker_voices: if self.speaker_voices_edited && !self.speaker_voices.is_empty() {
                serde_json::to_value(&self.speaker_voices).ok()
            } else {
                None
            },
            bg_volume: self.bg_volume,
            duck: self.duck,
            remove_vocals: self.remove_vocals,
            dub_volume: self.dub_volume,
            normalize_dub: self.normalize_dub,
            fit_gaps: self.fit_gaps,
            match_delivery: self.match_delivery,
        };
        self.mix_preview_loading = true;
        self.status_label = "Rendering Khmer mix preview…".to_string();
        cx.notify();

        cx.spawn(async move |this, cx| {
            let res = cx
                .background_executor()
                .spawn(async move { backend::preview_dub_mix(&opts) })
                .await;
            let _ = this.update(cx, |app, cx| {
                app.mix_preview_loading = false;
                match res {
                    Ok(mix) => {
                        app.status_label = format!(
                            "Playing synced mix preview ({:.1}s · {} lines · max drift {:.2}s)",
                            mix.duration, mix.segment_count, mix.max_drift_sec
                        );
                        let start_at = if app.video_duration > 0.5
                            && app.current_time >= app.video_duration - 0.4
                        {
                            0.0
                        } else {
                            app.current_time
                        };
                        app.mix_preview_saved_mute = Some(app.is_muted);
                        app.is_muted = true;
                        app.video_player.set_muted(true);
                        // Preroll both pipelines to the exact target timestamp before starting
                        // them together so A/V start latency is near zero.
                        app.video_player.seek_and_preroll(start_at);
                        app.current_time = start_at;
                        match app
                            .audio_player
                            .prepare_from_with_rate(&mix.output_wav, start_at, app.playback_rate)
                            .and_then(|()| app.audio_player.start_prepared())
                        {
                            Ok(()) => {
                                app.mix_preview_playing = true;
                                app.last_mix_sync_at = Some(Instant::now());
                                app.video_player.play();
                                app.is_playing = app.video_player.is_playing();
                            }
                            Err(e) => {
                                app.stop_mix_preview_sync();
                                app.error_msg = e;
                            }
                        }
                    }
                    Err(e) => app.error_msg = e,
                }
                cx.notify();
            });
        })
        .detach();
    }

    pub fn retranslate(&mut self, indices: Option<Vec<usize>>, tone_override: Option<LlmTone>, cx: &mut Context<Self>) {
        if self.retranslating || self.running || self.translated_json_path.trim().is_empty() {
            return;
        }
        if let Err(e) = backend::save_translated_segments(&self.translated_json_path, &self.segments) {
            self.error_msg = e;
            cx.notify();
            return;
        }

        let had_khmer = self.segments.iter().any(|s| !s.km_text.trim().is_empty());
        self.retranslating = true;
        self.retranslating_idx = indices.as_ref().and_then(|v| if v.len() == 1 { Some(v[0]) } else { None });
        self.run_started_at = Some(Instant::now());
        self.run_elapsed_sec = 0;
        self.live_stage_detail = None;
        self.live_sub_fraction = None;
        self.error_msg.clear();
        self.status_label = if had_khmer {
            "Re-translating to Khmer…".to_string()
        } else {
            "Translating to Khmer…".to_string()
        };
        cx.notify();

        let tj = self.translated_json_path.clone();
        let backend_name = self.translate_backend.clone();
        let src_lang = Some(self.source_lang.clone());
        let glossary = self.glossary_json_value();
        let llm = if backend_name == "llm" {
            let mut cfg = self.llm_config.clone();
            if let Some(t) = tone_override {
                cfg.tone = t;
            }
            Some(cfg.to_python_json())
        } else {
            None
        };

        let (tx, rx) = std::sync::mpsc::channel::<String>();
        let bg_task = cx.background_executor().spawn(async move {
            backend::retranslate_segments(
                &tj,
                &backend_name,
                src_lang.as_deref(),
                glossary.as_ref(),
                llm.as_ref(),
                indices.as_deref(),
                move |line| {
                    let _ = tx.send(line);
                },
            )
        });

        cx.spawn(async move |this, cx| {
            let mut bg = Some(bg_task);
            loop {
                while let Ok(line) = rx.try_recv() {
                    let _ = this.update(cx, |app, cx| {
                        app.push_pipeline_log(line);
                        cx.notify();
                    });
                }
                if bg.is_none() {
                    break;
                }
                cx.background_executor()
                    .timer(Duration::from_millis(80))
                    .await;
                match rx.try_recv() {
                    Ok(line) => {
                        let _ = this.update(cx, |app, cx| {
                            app.push_pipeline_log(line);
                            cx.notify();
                        });
                    }
                    Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                        let res = bg.take().unwrap().await;
                        let _ = this.update(cx, |app, cx| {
                            app.retranslating = false;
                            app.retranslating_idx = None;
                            app.run_started_at = None;
                            app.live_stage_detail = None;
                            app.live_sub_fraction = None;
                            match res {
                                Ok(rt) => {
                                    app.push_undo_snapshot();
                                    app.segments = rt.segments;
                                    app.preview_meta.clear();
                                    app.mark_script_dirty();
                                    app.current_step = app.current_step.max(2);
                                    app.status_label = if had_khmer {
                                        format!("Re-translated via {}", rt.backend)
                                    } else {
                                        format!(
                                            "Translated {} lines via {}",
                                            app.segments.len(),
                                            rt.backend
                                        )
                                    };
                                }
                                Err(e) => app.error_msg = e,
                            }
                            cx.notify();
                        });
                        break;
                    }
                    Err(std::sync::mpsc::TryRecvError::Empty) => {}
                }
            }
        })
        .detach();
    }

    pub fn manual_translate_range(&self) -> (usize, usize) {
        const BATCH: usize = 50;
        let total = self.segments.len();
        if total == 0 || self.manual_translate_batch_idx == 0 {
            return (0, total);
        }
        let start = (self.manual_translate_batch_idx - 1) * BATCH;
        if start >= total {
            return (0, total);
        }
        (start, (start + BATCH).min(total))
    }

    pub fn copy_manual_translate_prompt(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.segments.is_empty() {
            return;
        }
        let (start, end) = self.manual_translate_range();
        let glossary = self.glossary_map();
        let prompt = build_manual_translate_prompt(
            &self.segments,
            start,
            end,
            self.manual_translate_prompt_mode,
            &glossary,
        );
        cx.write_to_clipboard(ClipboardItem::new_string(prompt));
        let count = end.saturating_sub(start);
        let mode_label = match self.manual_translate_prompt_mode {
            ManualTranslatePromptMode::FullMeaning => "Full Meaning",
            ManualTranslatePromptMode::DubbingFit => "Timing-Aware",
        };
        self.status_label = format!(
            "Copied lines {}–{} ({} lines, {}) for ChatGPT / Gemini",
            start + 1,
            end,
            count,
            mode_label
        );
        Self::push_toast_success(
            window,
            format!(
                "Copied lines {}–{} ({}) — paste into ChatGPT, Gemini, or Claude",
                start + 1,
                end,
                mode_label
            ),
            cx,
        );
        cx.notify();
    }

    pub fn apply_manual_translation_from_clipboard(
        &mut self,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if self.segments.is_empty() {
            return;
        }
        let Some(raw) = cx.read_from_clipboard().and_then(|item| item.text()) else {
            Self::push_toast_info(
                window,
                "Clipboard is empty — copy the translated Khmer reply first",
                cx,
            );
            return;
        };
        let (start, _) = self.manual_translate_range();
        let parsed = parse_manual_translate_reply(&raw, self.segments.len(), start);
        if parsed.is_empty() {
            Self::push_toast_info(
                window,
                "Could not find translated lines in clipboard (expected [1] ..., SRT, or JSON)",
                cx,
            );
            return;
        }
        self.push_undo_snapshot();
        let mut applied = 0usize;
        for (idx, km) in parsed {
            if let Some(seg) = self.segments.get_mut(idx) {
                if !km.trim().is_empty() {
                    seg.km_text = km.trim().to_string();
                    self.preview_meta.remove(&idx);
                    applied += 1;
                }
            }
        }
        if applied == 0 {
            Self::push_toast_info(window, "No non-empty Khmer lines were found to apply", cx);
            return;
        }
        if !self.translated_json_path.trim().is_empty() {
            let _ = backend::save_translated_segments(&self.translated_json_path, &self.segments);
        }
        self.mark_script_dirty();
        self.current_step = self.current_step.max(2);
        self.status_label = format!(
            "Applied {} translated lines (speakers & voices preserved)",
            applied
        );
        Self::push_toast_success(
            window,
            format!("Applied {applied} Khmer lines — all speakers & voice profiles preserved"),
            cx,
        );
        cx.notify();
    }

    pub fn export_subtitles_now(&mut self, format: &str, cx: &mut Context<Self>) {
        if self.segments.is_empty() {
            return;
        }
        let tj = if !self.translated_json_path.trim().is_empty() {
            let _ = backend::save_translated_segments(&self.translated_json_path, &self.segments);
            self.translated_json_path.clone()
        } else {
            let tmp = std::env::temp_dir()
                .join(format!("khmer_sub_export_{}.json", chrono::Utc::now().timestamp_millis()))
                .to_string_lossy()
                .into_owned();
            if let Err(e) = backend::save_translated_segments(&tmp, &self.segments) {
                self.error_msg = e;
                cx.notify();
                return;
            }
            tmp
        };
        let dir = PathBuf::from(&self.video_path)
            .parent()
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("."));
        let stem = get_base_name(&self.video_path)
            .rsplit_once('.')
            .map(|(s, _)| s.to_string())
            .unwrap_or_else(|| "subtitles".to_string());
        let suggested = format!("{stem}_km.{format}");
        let fmt = format.to_string();
        let dual = self.dual_subtitles;
        let sub_cfg = self.subtitle_config_payload();
        let rx = cx.prompt_for_new_path(&dir, Some(&suggested));

        cx.spawn(async move |this, cx| {
            if let Ok(Ok(Some(path))) = rx.await {
                let out_str = path.to_string_lossy().into_owned();
                let res = cx
                    .background_executor()
                    .spawn(async move {
                        backend::export_subtitles_file(&tj, &out_str, &fmt, dual, Some(&sub_cfg))
                    })
                    .await;
                let _ = this.update(cx, |app, cx| {
                    match res {
                        Ok(out) => {
                            app.finished_subtitles = out.clone();
                            app.status_label = format!("Exported {}", get_base_name(&out));
                        }
                        Err(e) => app.error_msg = e,
                    }
                    cx.notify();
                });
            }
        })
        .detach();
    }

    pub fn export_audio_now(&mut self, format: &str, cx: &mut Context<Self>) {
        let src = if !self.finished_video.is_empty() {
            self.finished_video.clone()
        } else {
            self.video_path.clone()
        };
        if src.trim().is_empty() {
            return;
        }
        let dir = PathBuf::from(&src)
            .parent()
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("."));
        let stem = get_base_name(&src)
            .rsplit_once('.')
            .map(|(s, _)| s.to_string())
            .unwrap_or_else(|| "audio".to_string());
        let suggested = format!("{stem}.{format}");
        let fmt = format.to_string();
        let rx = cx.prompt_for_new_path(&dir, Some(&suggested));

        cx.spawn(async move |this, cx| {
            if let Ok(Ok(Some(path))) = rx.await {
                let out_str = path.to_string_lossy().into_owned();
                let res = cx
                    .background_executor()
                    .spawn(async move { backend::export_audio_track(&src, &out_str, &fmt) })
                    .await;
                let _ = this.update(cx, |app, cx| {
                    match res {
                        Ok(out) => app.status_label = format!("Exported {}", get_base_name(&out)),
                        Err(e) => app.error_msg = e,
                    }
                    cx.notify();
                });
            }
        })
        .detach();
    }

    pub fn export_vertical_short_now(&mut self, cx: &mut Context<Self>) {
        let src = if !self.finished_video.is_empty() {
            self.finished_video.clone()
        } else {
            self.video_path.clone()
        };
        if src.trim().is_empty() {
            return;
        }
        let dir = PathBuf::from(&src)
            .parent()
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("."));
        let stem = get_base_name(&src)
            .rsplit_once('.')
            .map(|(s, _)| s.to_string())
            .unwrap_or_else(|| "short".to_string());
        let suggested = format!("{stem}_9x16_short.mp4");
        let attach_subs = !( !self.finished_video.is_empty() && self.burn_subtitles )
            && !self.segments.is_empty()
            && !self.translated_json_path.trim().is_empty();
        if attach_subs {
            let _ = backend::save_translated_segments(&self.translated_json_path, &self.segments);
        }
        let tj = if attach_subs {
            Some(self.translated_json_path.clone())
        } else {
            None
        };
        let dual = self.dual_subtitles;
        let font_size = self.subtitle_font_size;
        let sub_box = self.subtitle_style == SubtitleStyle::Karaoke || self.subtitle_box;
        let style = if self.subtitle_style == SubtitleStyle::Classic {
            "capcut".to_string()
        } else {
            self.subtitle_style.as_str().to_string()
        };
        let sub_cfg = self.subtitle_config_payload();
        let blur = self.active_blur_payload();

        let rx = cx.prompt_for_new_path(&dir, Some(&suggested));
        cx.spawn(async move |this, cx| {
            if let Ok(Ok(Some(path))) = rx.await {
                let out_str = path.to_string_lossy().into_owned();
                let _ = this.update(cx, |app, cx| {
                    app.status_label = "Exporting 9:16 vertical short…".to_string();
                    cx.notify();
                });
                let res = cx
                    .background_executor()
                    .spawn(async move {
                        backend::export_vertical_short(
                            &src,
                            &out_str,
                            tj.as_deref(),
                            dual,
                            font_size,
                            sub_box,
                            Some(&style),
                            Some(&sub_cfg),
                            blur.as_ref(),
                        )
                    })
                    .await;
                let _ = this.update(cx, |app, cx| {
                    match res {
                        Ok(out) => app.status_label = format!("Exported 9:16: {}", get_base_name(&out)),
                        Err(e) => app.error_msg = e,
                    }
                    cx.notify();
                });
            }
        })
        .detach();
    }

    pub fn export_project_file(&mut self, cx: &mut Context<Self>) {
        if self.segments.is_empty() {
            return;
        }
        let dir = PathBuf::from(&self.video_path)
            .parent()
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("."));
        let stem = get_base_name(&self.video_path)
            .rsplit_once('.')
            .map(|(s, _)| s.to_string())
            .unwrap_or_else(|| "khmer_project".to_string());
        let suggested = format!("{stem}.kdub.json");
        let payload = KhmerDubProjectFile {
            format: "khmer-dubbing-project".into(),
            version: 1,
            exported_at: chrono::Utc::now().to_rfc3339(),
            video_name: get_base_name(&self.video_path),
            video_path: (!self.video_path.is_empty()).then(|| self.video_path.clone()),
            segments: self.segments.clone(),
            speaker_voices: self.speaker_voices.clone(),
            tts_backend: Some(self.tts_backend.clone()),
            tts_voice: Some(self.tts_voice.clone()),
            bg_volume: Some(self.bg_volume),
            dub_volume: Some(self.dub_volume),
            duck: Some(self.duck),
            remove_vocals: Some(self.remove_vocals),
            normalize_dub: Some(self.normalize_dub),
            burn_subtitles: Some(self.burn_subtitles),
            dual_subtitles: Some(self.dual_subtitles),
            subtitle_font_size: Some(self.subtitle_font_size),
            subtitle_margin_v: Some(self.subtitle_margin_v),
            subtitle_box: Some(self.subtitle_box),
            subtitle_position: Some(self.subtitle_position),
            subtitle_style: Some(self.subtitle_style),
            subtitle_config: Some(self.subtitle_config.clone()),
            soft_subtitles: Some(self.soft_subtitles),
            diarize: Some(self.diarize),
            num_speakers: Some(self.num_speakers.clone()),
            blur_regions: self.blur_regions.clone(),
        };
        let rx = cx.prompt_for_new_path(&dir, Some(&suggested));
        cx.spawn(async move |this, cx| {
            if let Ok(Ok(Some(path))) = rx.await {
                let p_str = path.to_string_lossy().into_owned();
                let res = serde_json::to_value(&payload)
                    .map_err(|e| e.to_string())
                    .and_then(|v| backend::save_project_json(&p_str, &v));
                let _ = this.update(cx, |app, cx| {
                    match res {
                        Ok(()) => app.status_label = format!("Exported {}", get_base_name(&p_str)),
                        Err(e) => app.error_msg = e,
                    }
                    cx.notify();
                });
            }
        })
        .detach();
    }

    pub fn import_project_from_path(&mut self, path_str: String, cx: &mut Context<Self>) {
        match backend::load_translated_json(&path_str)
            .and_then(|raw| KhmerDubProjectFile::parse_value(&raw))
        {
            Ok(proj) => {
                if !self.segments.is_empty() {
                    self.push_undo_snapshot();
                }
                self.segments = proj.segments;
                if let Some(b) = proj.tts_backend {
                    self.tts_backend = normalize_tts_backend(&b);
                }
                if let Some(v) = proj.tts_voice {
                    self.tts_voice = normalize_voice_for_backend(&v, &self.tts_backend);
                }
                if !proj.speaker_voices.is_empty() {
                    self.speaker_voices = proj
                        .speaker_voices
                        .into_iter()
                        .map(|(k, v)| (k, normalize_voice_for_backend(&v, &self.tts_backend)))
                        .collect();
                    self.speaker_voices_edited = true;
                }
                if let Some(v) = proj.bg_volume {
                    self.bg_volume = v;
                }
                if let Some(v) = proj.dub_volume {
                    self.dub_volume = v;
                }
                if let Some(v) = proj.duck {
                    self.duck = v;
                }
                if let Some(v) = proj.remove_vocals {
                    self.remove_vocals = v;
                }
                if let Some(v) = proj.normalize_dub {
                    self.normalize_dub = v;
                }
                if let Some(v) = proj.burn_subtitles {
                    self.burn_subtitles = v;
                }
                if let Some(v) = proj.dual_subtitles {
                    self.dual_subtitles = v;
                }
                if let Some(v) = proj.subtitle_font_size {
                    self.subtitle_font_size = v;
                }
                if let Some(v) = proj.subtitle_margin_v {
                    self.subtitle_margin_v = v;
                }
                if let Some(v) = proj.subtitle_box {
                    self.subtitle_box = v;
                }
                if let Some(v) = proj.subtitle_position {
                    self.subtitle_position = v;
                }
                if let Some(v) = proj.subtitle_style {
                    self.subtitle_style = v;
                }
                if let Some(v) = proj.subtitle_config {
                    self.subtitle_config = v;
                }
                if let Some(v) = proj.soft_subtitles {
                    self.soft_subtitles = v;
                }
                if let Some(v) = proj.diarize {
                    self.diarize = v;
                }
                if let Some(v) = proj.num_speakers {
                    self.num_speakers = v;
                }
                if !proj.blur_regions.is_empty() {
                    self.blur_regions = proj.blur_regions;
                    self.selected_blur_idx = Some(0);
                }
                self.speaker_filter = None;
                self.preview_meta.clear();
                self.error_msg.clear();
                self.mark_script_dirty();
                self.status_label = format!(
                    "Imported {} lines from {}",
                    self.segments.len(),
                    get_base_name(&path_str)
                );
            }
            Err(e) => self.error_msg = e,
        }
        cx.notify();
    }

    pub fn import_project_file(&mut self, cx: &mut Context<Self>) {
        let rx = cx.prompt_for_paths(PathPromptOptions {
            files: true,
            directories: false,
            multiple: false,
            prompt: Some("Import Khmer Dubbing Project (.kdub.json)".into()),
        });
        cx.spawn(async move |this, cx| {
            if let Ok(Ok(Some(paths))) = rx.await {
                if let Some(first) = paths.into_iter().next() {
                    let path_str = first.to_string_lossy().into_owned();
                    let _ = this.update(cx, |app, cx| {
                        app.import_project_from_path(path_str, cx);
                    });
                }
            }
        })
        .detach();
    }

    // ---- Video Cut / Trim ----

    pub fn mark_cut_start(&mut self, cx: &mut Context<Self>) {
        if self.video_path.trim().is_empty() || self.running || self.cutting_video {
            return;
        }
        let t = (self.current_time * 100.0).round() / 100.0;
        self.pending_cut_start = Some(t);
        self.status_label = format!("Cut start marked at {}", format_timecode(t));
        cx.notify();
    }

    pub fn mark_cut_end(&mut self, cx: &mut Context<Self>) {
        let Some(p_start) = self.pending_cut_start else {
            return;
        };
        let start = p_start.min(self.current_time);
        let end = p_start.max(self.current_time);
        if end - start < 0.1 {
            return;
        }
        let total_dur = self.video_duration.max(self.waveform_duration).max(end);
        let mut next = self.cut_ranges.clone();
        next.push(CutRange { start, end });
        self.cut_ranges = merge_cut_ranges(&next, total_dur);
        self.pending_cut_start = None;
        self.status_label = format!(
            "Marked cut {} – {}",
            format_timecode(start),
            format_timecode(end)
        );
        cx.notify();
    }

    pub fn cut_intro(&mut self, cx: &mut Context<Self>) {
        if self.video_path.trim().is_empty() || self.current_time < 0.2 {
            return;
        }
        let total_dur = self.video_duration.max(self.waveform_duration).max(self.current_time);
        let mut next = self.cut_ranges.clone();
        next.push(CutRange {
            start: 0.0,
            end: self.current_time,
        });
        self.cut_ranges = merge_cut_ranges(&next, total_dur);
        self.pending_cut_start = None;
        cx.notify();
    }

    pub fn cut_outro(&mut self, cx: &mut Context<Self>) {
        let total_dur = self.video_duration.max(self.waveform_duration);
        if self.video_path.trim().is_empty() || total_dur - self.current_time < 0.2 {
            return;
        }
        let mut next = self.cut_ranges.clone();
        next.push(CutRange {
            start: self.current_time,
            end: total_dur,
        });
        self.cut_ranges = merge_cut_ranges(&next, total_dur);
        self.pending_cut_start = None;
        cx.notify();
    }

    pub fn apply_cuts(&mut self, cx: &mut Context<Self>) {
        if self.video_path.trim().is_empty()
            || self.cut_ranges.is_empty()
            || self.running
            || self.cutting_video
        {
            return;
        }
        let src = self.video_path.clone();
        let dir = PathBuf::from(&src)
            .parent()
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("."));
        let stem = get_base_name(&src)
            .rsplit_once('.')
            .map(|(s, _)| s.to_string())
            .unwrap_or_else(|| "video".to_string());
        let suggested = format!("{stem}_trimmed.mp4");
        let ranges: Vec<(f64, f64)> = self.cut_ranges.iter().map(|r| (r.start, r.end)).collect();
        let has_subs = !self.segments.is_empty() && !self.translated_json_path.trim().is_empty();
        if has_subs {
            let _ = backend::save_translated_segments(&self.translated_json_path, &self.segments);
        }
        let tj = has_subs.then(|| self.translated_json_path.clone());
        let rx = cx.prompt_for_new_path(&dir, Some(&suggested));

        cx.spawn(async move |this, cx| {
            if let Ok(Ok(Some(path))) = rx.await {
                let out_str = path.to_string_lossy().into_owned();
                let _ = this.update(cx, |app, cx| {
                    app.cutting_video = true;
                    app.status_label = format!("Cutting {} part(s) from video…", ranges.len());
                    cx.notify();
                });
                let res = cx
                    .background_executor()
                    .spawn(async move {
                        backend::cut_video_parts(&src, &out_str, &ranges, tj.as_deref())
                    })
                    .await;
                let _ = this.update(cx, |app, cx| {
                    app.cutting_video = false;
                    match res {
                        Ok(cut) => {
                            if let Some(oj) = cut.output_json {
                                app.translated_json_path = oj;
                            }
                            if let Some(segs) = cut.segments {
                                app.push_undo_snapshot();
                                app.segments = segs;
                            }
                            let msg = format!(
                                "Trimmed video (-{:.1}s, kept {:.1}s)",
                                cut.removed_duration, cut.kept_duration
                            );
                            app.open_video_file(cut.output_video, cx);
                            app.status_label = msg;
                        }
                        Err(e) => app.error_msg = e,
                    }
                    cx.notify();
                });
            }
        })
        .detach();
    }

    // ---- Batch Queue ----

    pub fn save_batch_queue_state(&self) {
        let state = BatchQueueState {
            items: self.batch_queue.clone(),
            mode: self.batch_mode.clone(),
            output_dir: self.batch_output_dir.clone(),
            include_subfolders: self.batch_include_subfolders,
            skip_existing: self.batch_skip_existing,
            use_sidecar_subtitles: self.batch_use_sidecars,
            auto_retry: self.batch_auto_retry,
            per_episode_auto_voices: self.batch_per_episode_auto_voices,
        };
        self.storage.save_batch_queue(&state);
    }

    pub fn rebuild_batch_output_paths(&mut self) {
        let out_dir = (!self.batch_output_dir.trim().is_empty())
            .then(|| self.batch_output_dir.as_str());
        for item in &mut self.batch_queue {
            item.output_path = build_dub_output_path_with_rel(
                &item.video_path,
                out_dir,
                item.relative_dir.as_deref(),
            );
        }
    }

    pub fn sync_batch_existing_statuses(&mut self) {
        let mode = self.batch_mode.clone();
        let skip = self.batch_skip_existing;
        for item in &mut self.batch_queue {
            if item.translated_json.is_none() {
                item.translated_json = find_prepared_translated_json(&item.video_path, None);
            }
            match item.status {
                BatchItemStatus::Pending if skip && batch_item_has_existing_output(item, &mode) => {
                    item.status = BatchItemStatus::Skipped;
                    item.error = None;
                }
                BatchItemStatus::Skipped
                    if !skip || !batch_item_has_existing_output(item, &mode) =>
                {
                    item.status = BatchItemStatus::Pending;
                }
                _ => {}
            }
        }
    }

    pub fn set_batch_mode(&mut self, mode: &str, cx: &mut Context<Self>) {
        if self.batch_running {
            return;
        }
        self.batch_mode = mode.to_string();
        self.sync_batch_existing_statuses();
        self.save_batch_queue_state();
        cx.notify();
    }

    pub fn move_batch_item(&mut self, id: &str, delta: isize, cx: &mut Context<Self>) {
        if self.batch_running {
            return;
        }
        let Some(pos) = self.batch_queue.iter().position(|x| x.id == id) else {
            return;
        };
        let target = pos as isize + delta;
        if target < 0 || (target as usize) >= self.batch_queue.len() {
            return;
        }
        self.batch_queue.swap(pos, target as usize);
        self.save_batch_queue_state();
        cx.notify();
    }

    pub fn toggle_batch_item_enabled(&mut self, id: &str, cx: &mut Context<Self>) {
        if let Some(item) = self.batch_queue.iter_mut().find(|x| x.id == id) {
            if item.status == BatchItemStatus::Running {
                return;
            }
            item.enabled = !item.enabled;
            self.save_batch_queue_state();
            cx.notify();
        }
    }

    pub fn open_batch_output_folder(&mut self, cx: &mut Context<Self>) {
        let target = if !self.batch_output_dir.trim().is_empty() {
            self.batch_output_dir.clone()
        } else if let Some(first) = self.batch_queue.first() {
            first.output_path.clone()
        } else {
            return;
        };
        if let Err(e) = backend::open_folder_in_file_manager(&target) {
            self.error_msg = e;
            cx.notify();
        }
    }

    fn build_batch_dubbing_options(
        &self,
        mode: &str,
        item: &BatchQueueItem,
    ) -> Result<DubbingOptions, String> {
        let mut opts = self.build_dubbing_options(
            mode,
            Some(item.video_path.clone()),
            Some(item.output_path.clone()),
        );
        // Prevent single-editor SPEAKER_00 overrides from leaking across different episodes
        if self.batch_per_episode_auto_voices {
            opts.speaker_voices = None;
        }
        if mode == "render" {
            let prepared = find_prepared_translated_json(
                &item.video_path,
                item.translated_json.as_deref(),
            )
            .ok_or_else(|| {
                format!(
                    "No prepared script (*_translated_km.json) found for '{}' — run Prepare (M1–M2) first.",
                    item.name
                )
            })?;
            opts.translated_json_path = Some(prepared);
        } else {
            opts.translated_json_path = None;
            if self.batch_use_sidecars {
                let sidecar = item
                    .sidecar_subtitle
                    .as_deref()
                    .filter(|p| std::path::Path::new(p).is_file())
                    .map(str::to_string)
                    .or_else(|| find_sidecar_subtitle(&item.video_path));
                opts.subtitle_input = sidecar;
            }
        }
        Ok(opts)
    }

    pub fn import_batch_folder_from_path(
        &mut self,
        folder_str: String,
        open_drawer: bool,
        cx: &mut Context<Self>,
    ) {
        let recursive = self.batch_include_subfolders;
        if open_drawer {
            self.show_batch_drawer = true;
            cx.notify();
        }
        cx.spawn(async move |this, cx| {
            let res = cx
                .background_executor()
                .spawn(async move { backend::list_folder_videos_opts(&folder_str, recursive) })
                .await;
            let _ = this.update(cx, |app, cx| {
                match res {
                    Ok(videos) => app.enqueue_batch_videos(videos, cx),
                    Err(e) => app.error_msg = e,
                }
                cx.notify();
            });
        })
        .detach();
    }

    pub fn import_batch_folder(&mut self, cx: &mut Context<Self>) {
        let rx = cx.prompt_for_paths(PathPromptOptions {
            files: false,
            directories: true,
            multiple: false,
            prompt: Some("Select folder of videos".into()),
        });
        cx.spawn(async move |this, cx| {
            if let Ok(Ok(Some(paths))) = rx.await {
                if let Some(folder) = paths.into_iter().next() {
                    let folder_str = folder.to_string_lossy().into_owned();
                    let _ = this.update(cx, |app, cx| {
                        app.import_batch_folder_from_path(folder_str, false, cx);
                    });
                }
            }
        })
        .detach();
    }

    pub fn add_batch_videos(&mut self, cx: &mut Context<Self>) {
        let rx = cx.prompt_for_paths(PathPromptOptions {
            files: true,
            directories: false,
            multiple: true,
            prompt: Some("Add video files to batch queue".into()),
        });
        cx.spawn(async move |this, cx| {
            if let Ok(Ok(Some(paths))) = rx.await {
                let items: Vec<FolderVideoItem> = paths
                    .into_iter()
                    .filter(|p| p.is_file() && is_supported_video_path(p))
                    .map(|p| {
                        let path_str = p.to_string_lossy().into_owned();
                        FolderVideoItem {
                            name: get_base_name(&path_str),
                            size_bytes: std::fs::metadata(&p).map(|m| m.len()).unwrap_or(0),
                            relative_dir: None,
                            sidecar_subtitle: find_sidecar_subtitle(&path_str),
                            path: path_str,
                        }
                    })
                    .collect();
                let _ = this.update(cx, |app, cx| app.enqueue_batch_videos(items, cx));
            }
        })
        .detach();
    }

    fn enqueue_batch_videos(&mut self, videos: Vec<FolderVideoItem>, cx: &mut Context<Self>) {
        let existing: HashSet<String> = self
            .batch_queue
            .iter()
            .map(|i| i.video_path.clone())
            .collect();
        let out_dir =
            (!self.batch_output_dir.trim().is_empty()).then(|| self.batch_output_dir.as_str());
        let mode = self.batch_mode.clone();
        let skip_existing = self.batch_skip_existing;
        let had_items = !self.batch_queue.is_empty();

        for v in videos {
            if existing.contains(&v.path) {
                continue;
            }
            let out = build_dub_output_path_with_rel(&v.path, out_dir, v.relative_dir.as_deref());
            let prepared = find_prepared_translated_json(&v.path, None);
            let sidecar = v.sidecar_subtitle.or_else(|| find_sidecar_subtitle(&v.path));
            let mut item = BatchQueueItem {
                id: format!(
                    "ep-{}-{}",
                    chrono::Utc::now().timestamp_millis(),
                    self.batch_queue.len()
                ),
                video_path: v.path,
                output_path: out,
                name: v.name,
                relative_dir: v.relative_dir,
                size_bytes: Some(v.size_bytes),
                status: BatchItemStatus::Pending,
                enabled: true,
                error: None,
                translated_json: prepared,
                subtitles_path: None,
                sidecar_subtitle: sidecar,
                elapsed_secs: None,
                current_step: 0,
                stage_label: None,
                stage_detail: None,
                sub_fraction: None,
            };
            if skip_existing && batch_item_has_existing_output(&item, &mode) {
                item.status = BatchItemStatus::Skipped;
            }
            self.batch_queue.push(item);
        }
        // Only auto-sort when importing into a fresh queue so manual Up/Down order is preserved
        if !had_items {
            self.batch_queue.sort_by(|a, b| {
                compare_episode_names(
                    a.relative_dir.as_deref().unwrap_or(""),
                    b.relative_dir.as_deref().unwrap_or(""),
                )
                .then_with(|| compare_episode_names(&a.name, &b.name))
            });
        }
        self.save_batch_queue_state();
        cx.notify();
    }

    pub fn pick_batch_output_dir(&mut self, cx: &mut Context<Self>) {
        let rx = cx.prompt_for_paths(PathPromptOptions {
            files: false,
            directories: true,
            multiple: false,
            prompt: Some("Choose batch output folder".into()),
        });
        cx.spawn(async move |this, cx| {
            if let Ok(Ok(Some(paths))) = rx.await {
                if let Some(dir) = paths.into_iter().next() {
                    let dir_str = dir.to_string_lossy().into_owned();
                    let _ = this.update(cx, |app, cx| {
                        app.batch_output_dir = dir_str;
                        app.rebuild_batch_output_paths();
                        app.sync_batch_existing_statuses();
                        app.save_batch_queue_state();
                        cx.notify();
                    });
                }
            }
        })
        .detach();
    }

    pub fn cancel_batch_now(&mut self, cx: &mut Context<Self>) {
        if !self.batch_running {
            return;
        }
        self.batch_stop.store(true, Ordering::Release);
        self.batch_cancel_now.store(true, Ordering::Release);
        self.status_label = "Cancelling current batch episode…".to_string();
        self.logs
            .push("[batch] Cancelling active episode immediately…".to_string());
        cx.notify();
    }

    pub fn start_batch(&mut self, cx: &mut Context<Self>) {
        if self.batch_running || self.running {
            return;
        }
        self.sync_batch_existing_statuses();
        let runnable = self
            .batch_queue
            .iter()
            .filter(|i| i.enabled && i.status == BatchItemStatus::Pending)
            .count();
        if runnable == 0 {
            self.save_batch_queue_state();
            cx.notify();
            return;
        }

        self.batch_running = true;
        self.batch_stop.store(false, Ordering::Release);
        self.batch_cancel_now.store(false, Ordering::Release);
        self.batch_started_at = Some(Instant::now());
        self.batch_item_started_at = None;
        self.batch_item_elapsed_sec = 0;
        self.batch_active_item_id = None;
        self.run_started_at = Some(Instant::now());
        self.run_elapsed_sec = 0;
        self.live_stage_detail = None;
        self.live_sub_fraction = None;
        self.error_msg.clear();

        let stop_flag = Arc::clone(&self.batch_stop);
        let cancel_now_flag = Arc::clone(&self.batch_cancel_now);
        let mode = self.batch_mode.clone();
        self.logs.push(format!(
            "=== Starting batch queue ({runnable} episode(s), mode: {mode}) ==="
        ));
        self.save_batch_queue_state();
        cx.notify();

        cx.spawn(async move |this, cx| {
            let mut processed_in_run: usize = 0;
            loop {
                if stop_flag.load(Ordering::Acquire) || cancel_now_flag.load(Ordering::Acquire) {
                    break;
                }

                // Pick the next enabled Pending episode, handling Skip Existing & option building
                enum NextBatchAction {
                    Run {
                        item_id: String,
                        item_name: String,
                        ep_index: usize,
                        total_count: usize,
                        opts: DubbingOptions,
                        auto_retry: bool,
                    },
                    Continue,
                    Finish,
                }

                let action = this
                    .update(cx, |app, cx| {
                        let Some(idx) = app
                            .batch_queue
                            .iter()
                            .position(|i| i.enabled && i.status == BatchItemStatus::Pending)
                        else {
                            return NextBatchAction::Finish;
                        };

                        if app.batch_skip_existing
                            && batch_item_has_existing_output(&app.batch_queue[idx], &mode)
                        {
                            app.batch_queue[idx].status = BatchItemStatus::Skipped;
                            app.batch_queue[idx].error = None;
                            app.save_batch_queue_state();
                            cx.notify();
                            return NextBatchAction::Continue;
                        }

                        let total_count = app.batch_queue.len();
                        let item_snapshot = app.batch_queue[idx].clone();
                        let opts = match app.build_batch_dubbing_options(&mode, &item_snapshot) {
                            Ok(o) => o,
                            Err(err) => {
                                app.batch_queue[idx].status = BatchItemStatus::Error;
                                app.batch_queue[idx].error = Some(err.clone());
                                app.logs.push(format!(
                                    "[batch] Skipped '{}': {err}",
                                    item_snapshot.name
                                ));
                                app.save_batch_queue_state();
                                cx.notify();
                                return NextBatchAction::Continue;
                            }
                        };

                        let init_step = if mode == "render" { 3 } else { 1 };
                        let init_label = match mode.as_str() {
                            "prepare" => "Transcribing & translating…".to_string(),
                            "render" => "Synthesizing Khmer speech…".to_string(),
                            _ => "Starting pipeline…".to_string(),
                        };

                        app.batch_queue[idx].status = BatchItemStatus::Running;
                        app.batch_queue[idx].error = None;
                        app.batch_queue[idx].current_step = init_step;
                        app.batch_queue[idx].stage_label = Some(init_label);
                        app.batch_queue[idx].stage_detail = None;
                        app.batch_queue[idx].sub_fraction = None;

                        app.batch_active_item_id = Some(item_snapshot.id.clone());
                        app.batch_item_started_at = Some(Instant::now());
                        app.batch_item_elapsed_sec = 0;
                        app.current_step = init_step;
                        app.live_stage_detail = None;
                        app.live_sub_fraction = None;
                        app.status_label = format!(
                            "Batch [{}/{}]: {}",
                            idx + 1,
                            total_count,
                            item_snapshot.name
                        );

                        if let Some(ref sub) = opts.subtitle_input {
                            app.logs.push(format!(
                                "--- Batch [{}/{}]: {} (using sidecar {}) ---",
                                idx + 1,
                                total_count,
                                item_snapshot.name,
                                get_base_name(sub)
                            ));
                        } else {
                            app.logs.push(format!(
                                "--- Batch [{}/{}]: {} ---",
                                idx + 1,
                                total_count,
                                item_snapshot.name
                            ));
                        }
                        cx.notify();

                        NextBatchAction::Run {
                            item_id: item_snapshot.id,
                            item_name: item_snapshot.name,
                            ep_index: idx + 1,
                            total_count,
                            opts,
                            auto_retry: app.batch_auto_retry,
                        }
                    })
                    .unwrap_or(NextBatchAction::Finish);

                let (item_id, item_name, ep_index, total_count, opts, auto_retry) = match action {
                    NextBatchAction::Run {
                        item_id,
                        item_name,
                        ep_index,
                        total_count,
                        opts,
                        auto_retry,
                    } => (item_id, item_name, ep_index, total_count, opts, auto_retry),
                    NextBatchAction::Continue => continue,
                    NextBatchAction::Finish => break,
                };

                let item_started = Instant::now();
                let mut final_res: Result<PipelineResult, String> =
                    Err("Batch run interrupted".to_string());
                let max_attempts: usize = if auto_retry { 2 } else { 1 };

                for attempt in 0..max_attempts {
                    if cancel_now_flag.load(Ordering::Acquire) {
                        final_res = Err("Cancelled by user".to_string());
                        break;
                    }
                    let (tx, rx) = std::sync::mpsc::channel::<PipelineEvent>();
                    let opts_attempt = opts.clone();
                    let cancel_for_bg = Arc::clone(&cancel_now_flag);
                    let mut bg = Some(cx.background_executor().spawn(async move {
                        backend::execute_pipeline_cancellable(
                            opts_attempt,
                            Some(cancel_for_bg),
                            move |ev| {
                                let _ = tx.send(ev);
                            },
                        )
                    }));

                    let attempt_res = loop {
                        let mut drained = Vec::new();
                        let mut disconnected = false;
                        loop {
                            match rx.try_recv() {
                                Ok(ev) => drained.push(ev),
                                Err(std::sync::mpsc::TryRecvError::Empty) => break,
                                Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                                    disconnected = true;
                                    break;
                                }
                            }
                        }

                        if !drained.is_empty() {
                            let item_id_ev = item_id.clone();
                            let item_name_ev = item_name.clone();
                            let alive = this
                                .update(cx, |app, cx| {
                                    for ev in drained {
                                        match ev {
                                            PipelineEvent::Log(line) => {
                                                app.push_pipeline_log(line);
                                                if let Some(it) = app
                                                    .batch_queue
                                                    .iter_mut()
                                                    .find(|i| i.id == item_id_ev)
                                                {
                                                    it.stage_detail = app.live_stage_detail.clone();
                                                    it.sub_fraction = app.live_sub_fraction;
                                                }
                                            }
                                            PipelineEvent::Stage(st) => {
                                                app.current_step = st.step;
                                                app.status_label = format!(
                                                    "Batch [{ep_index}/{total_count}] {item_name_ev} — {}",
                                                    st.label
                                                );
                                                app.live_stage_detail = None;
                                                app.live_sub_fraction = None;
                                                if let Some(it) = app
                                                    .batch_queue
                                                    .iter_mut()
                                                    .find(|i| i.id == item_id_ev)
                                                {
                                                    it.current_step = st.step;
                                                    it.stage_label = Some(st.label);
                                                    it.stage_detail = None;
                                                    it.sub_fraction = None;
                                                }
                                            }
                                        }
                                    }
                                    cx.notify();
                                })
                                .is_ok();
                            if !alive {
                                cancel_now_flag.store(true, Ordering::Release);
                                break Err("Window closed".to_string());
                            }
                        }

                        if disconnected {
                            break bg.take().unwrap().await;
                        }

                        cx.background_executor()
                            .timer(Duration::from_millis(80))
                            .await;
                    };

                    match attempt_res {
                        Ok(r) => {
                            final_res = Ok(r);
                            break;
                        }
                        Err(e) => {
                            let can_retry = attempt + 1 < max_attempts
                                && !cancel_now_flag.load(Ordering::Acquire)
                                && !stop_flag.load(Ordering::Acquire)
                                && is_transient_batch_error(&e);
                            if can_retry {
                                let item_id_r = item_id.clone();
                                let item_name_r = item_name.clone();
                                let err_preview = e.lines().next().unwrap_or(&e).to_string();
                                let _ = this.update(cx, |app, cx| {
                                    app.logs.push(format!(
                                        "[batch] Transient error on '{item_name_r}' ({err_preview}) — retrying once in 4s…"
                                    ));
                                    if let Some(it) =
                                        app.batch_queue.iter_mut().find(|i| i.id == item_id_r)
                                    {
                                        it.stage_label =
                                            Some("Transient error — retrying in 4s…".to_string());
                                        it.stage_detail = None;
                                        it.sub_fraction = None;
                                    }
                                    cx.notify();
                                });
                                for _ in 0..20 {
                                    if cancel_now_flag.load(Ordering::Acquire)
                                        || stop_flag.load(Ordering::Acquire)
                                    {
                                        break;
                                    }
                                    cx.background_executor()
                                        .timer(Duration::from_millis(200))
                                        .await;
                                }
                                continue;
                            }
                            final_res = Err(e);
                            break;
                        }
                    }
                }

                let item_elapsed = item_started.elapsed().as_secs().max(1);
                let cancelled = cancel_now_flag.load(Ordering::Acquire);
                processed_in_run += 1;

                let alive = this
                    .update(cx, |app, cx| {
                        app.batch_active_item_id = None;
                        app.batch_item_started_at = None;
                        app.batch_item_elapsed_sec = 0;
                        if let Some(item) = app.batch_queue.iter_mut().find(|i| i.id == item_id) {
                            item.stage_label = None;
                            item.stage_detail = None;
                            item.sub_fraction = None;
                            if cancelled {
                                item.status = BatchItemStatus::Pending;
                                item.error = None;
                                item.current_step = 0;
                            } else {
                                match final_res {
                                    Ok(r) => {
                                        item.status = BatchItemStatus::Done;
                                        item.error = None;
                                        item.current_step = 4;
                                        item.elapsed_secs = Some(item_elapsed);
                                        if r.translated_json.is_some() {
                                            item.translated_json = r.translated_json;
                                        }
                                        if r.subtitles_path.is_some() {
                                            item.subtitles_path = r.subtitles_path;
                                        }
                                        if let Some(v) = r.output_video {
                                            item.output_path = v;
                                        }
                                        app.logs.push(format!(
                                            "[batch] Done '{}' in {}",
                                            item.name,
                                            format_elapsed_sec(item_elapsed)
                                        ));
                                    }
                                    Err(e) => {
                                        item.status = BatchItemStatus::Error;
                                        item.error = Some(e.clone());
                                        item.elapsed_secs = Some(item_elapsed);
                                        app.logs.push(format!(
                                            "[batch] Failed '{}': {e}",
                                            item.name
                                        ));
                                    }
                                }
                            }
                        }
                        app.save_batch_queue_state();
                        cx.notify();
                    })
                    .is_ok();
                if !alive || cancelled {
                    break;
                }
            }

            let _ = this.update(cx, |app, cx| {
                let total_elapsed = app
                    .batch_started_at
                    .map(|t| t.elapsed().as_secs())
                    .unwrap_or(0);
                let cancelled = cancel_now_flag.load(Ordering::Acquire);
                let stopped = stop_flag.load(Ordering::Acquire);
                let done_cnt = app
                    .batch_queue
                    .iter()
                    .filter(|i| i.status == BatchItemStatus::Done)
                    .count();
                let err_cnt = app
                    .batch_queue
                    .iter()
                    .filter(|i| i.status == BatchItemStatus::Error)
                    .count();

                app.batch_running = false;
                app.batch_active_item_id = None;
                app.batch_started_at = None;
                app.batch_item_started_at = None;
                app.batch_item_elapsed_sec = 0;
                app.run_started_at = None;
                app.live_stage_detail = None;
                app.live_sub_fraction = None;

                app.status_label = if cancelled {
                    "Batch cancelled".to_string()
                } else if stopped {
                    format!("Batch paused ({done_cnt} done · {err_cnt} failed)")
                } else if err_cnt > 0 {
                    format!(
                        "Batch done: {done_cnt} done · {err_cnt} failed ({})",
                        format_elapsed_sec(total_elapsed)
                    )
                } else if processed_in_run > 0 {
                    format!(
                        "Batch finished: {done_cnt} done ({})",
                        format_elapsed_sec(total_elapsed)
                    )
                } else {
                    "Batch queue finished".to_string()
                };
                app.logs.push(format!("=== {} ===", app.status_label));
                app.save_batch_queue_state();
                cx.notify();
            });
        })
        .detach();
    }

    // ---- Runtime & Updates ----

    pub fn recheck_environment(&mut self, cx: &mut Context<Self>) {
        self.setup_checking = true;
        cx.notify();
        cx.spawn(async move |this, cx| {
            let status = cx
                .background_executor()
                .spawn(async move { backend::inspect_environment() })
                .await;
            let _ = this.update(cx, |app, cx| {
                app.setup_checking = false;
                let missing = !status.python_ok
                    || !status.ffmpeg_ok
                    || !status.ffprobe_ok
                    || !status.pipeline_ok;
                let needs_sync = status.pipeline_ok
                    && backend::requirements_sync_needed(
                        std::path::Path::new(&status.project_root),
                        &status.python_path,
                        &status.runtime_mode,
                    );
                let can_auto_bootstrap =
                    status.pipeline_ok && status.runtime_mode != "bundled";
                app.env_status = Some(status);
                if (missing || needs_sync) && !app.setup_auto_prompted {
                    app.setup_auto_prompted = true;
                    app.show_setup_wizard = true;
                    if can_auto_bootstrap && app.setup_installing.is_none() {
                        app.install_python_deps(cx);
                    }
                }
                cx.notify();
            });
        })
        .detach();
    }

    pub fn install_python_deps(&mut self, cx: &mut Context<Self>) {
        if self.setup_installing.is_some() {
            return;
        }
        self.setup_installing = Some("python".into());
        self.setup_step = "venv".into();
        self.setup_detail = "Preparing standalone Python 3.12 environment…".into();
        self.setup_error.clear();
        self.setup_logs.clear();
        self.setup_logs
            .push("Starting Python environment & package installation…".into());
        cx.notify();

        let (tx, rx) = std::sync::mpsc::channel::<SetupEvent>();
        let bg = cx.background_executor().spawn(async move {
            backend::install_python_dependencies(move |ev| {
                let _ = tx.send(ev);
            })
        });

        cx.spawn(async move |this, cx| {
            let mut task = Some(bg);
            loop {
                let mut batch = Vec::new();
                while let Ok(ev) = rx.try_recv() {
                    batch.push(ev);
                }
                if !batch.is_empty() {
                    let _ = this.update(cx, |app, cx| {
                        for ev in batch {
                            if !ev.step.is_empty() {
                                app.setup_step = ev.step;
                            }
                            let cleaned = sanitize_pipeline_log_line(&ev.message);
                            if !cleaned.is_empty() {
                                app.setup_detail = cleaned.clone();
                                app.setup_logs.push(cleaned);
                            }
                        }
                        cx.notify();
                    });
                }
                cx.background_executor()
                    .timer(Duration::from_millis(80))
                    .await;
                if matches!(rx.try_recv(), Err(std::sync::mpsc::TryRecvError::Disconnected)) {
                    let res = task.take().unwrap().await;
                    let _ = this.update(cx, |app, cx| {
                        app.setup_installing = None;
                        match res {
                            Ok(status) => {
                                let ready = status.pipeline_ok
                                    && status.python_ok
                                    && status.ffmpeg_ok
                                    && status.ffprobe_ok;
                                app.setup_step = "complete".into();
                                app.env_status = Some(status);
                                if ready {
                                    app.show_setup_wizard = false;
                                    app.status_label =
                                        "Runtime ready — dependencies configured automatically"
                                            .into();
                                    if app.update_info.is_none() {
                                        app.check_updates(cx);
                                    }
                                }
                            }
                            Err(e) => {
                                app.setup_error = e;
                                app.setup_show_logs = true;
                            }
                        }
                        cx.notify();
                    });
                    break;
                }
            }
        })
        .detach();
    }

    pub fn install_cuda(&mut self, cx: &mut Context<Self>) {
        if self.setup_installing.is_some() {
            return;
        }
        self.setup_installing = Some("cuda".into());
        self.setup_step = "cuda".into();
        self.setup_detail = "Downloading PyTorch CUDA & ONNX GPU runtime…".into();
        self.setup_error.clear();
        self.setup_logs.clear();
        self.setup_logs
            .push("Installing PyTorch CUDA runtime & onnxruntime-gpu…".into());
        cx.notify();

        let (tx, rx) = std::sync::mpsc::channel::<SetupEvent>();
        let bg = cx.background_executor().spawn(async move {
            backend::install_cuda_runtime(move |ev| {
                let _ = tx.send(ev);
            })
        });

        cx.spawn(async move |this, cx| {
            let mut task = Some(bg);
            loop {
                let mut batch = Vec::new();
                while let Ok(ev) = rx.try_recv() {
                    batch.push(ev);
                }
                if !batch.is_empty() {
                    let _ = this.update(cx, |app, cx| {
                        for ev in batch {
                            if !ev.step.is_empty() {
                                app.setup_step = ev.step;
                            }
                            let cleaned = sanitize_pipeline_log_line(&ev.message);
                            if !cleaned.is_empty() {
                                app.setup_detail = cleaned.clone();
                                app.setup_logs.push(cleaned);
                            }
                        }
                        cx.notify();
                    });
                }
                cx.background_executor()
                    .timer(Duration::from_millis(80))
                    .await;
                if matches!(rx.try_recv(), Err(std::sync::mpsc::TryRecvError::Disconnected)) {
                    let res = task.take().unwrap().await;
                    let _ = this.update(cx, |app, cx| {
                        app.setup_installing = None;
                        match res {
                            Ok(status) => {
                                app.setup_step = "complete".into();
                                app.env_status = Some(status);
                            }
                            Err(e) => {
                                app.setup_error = e;
                                app.setup_show_logs = true;
                            }
                        }
                        cx.notify();
                    });
                    break;
                }
            }
        })
        .detach();
    }

    pub fn check_updates(&mut self, cx: &mut Context<Self>) {
        if self.checking_update {
            return;
        }
        self.checking_update = true;
        cx.notify();
        cx.spawn(async move |this, cx| {
            let res = cx
                .background_executor()
                .spawn(async move { backend::check_for_updates() })
                .await;
            let _ = this.update(cx, |app, cx| {
                app.checking_update = false;
                match res {
                    Ok(info) => {
                        let prompt = should_prompt_update_modal(Some(&info), &app.skipped_update_version);
                        app.update_info = Some(info);
                        if prompt {
                            app.show_update_modal = true;
                        }
                    }
                    Err(e) => app.error_msg = e,
                }
                cx.notify();
            });
        })
        .detach();
    }

    pub fn install_update(&mut self, cx: &mut Context<Self>) {
        if self.installing_update {
            return;
        }
        let Some(info) = self.update_info.clone() else {
            return;
        };
        if info.download_url.is_empty() {
            return;
        }
        self.installing_update = true;
        self.update_error.clear();
        self.update_ready_exe = None;
        self.update_progress = Some(UpdateProgress {
            stage: "download".into(),
            downloaded: 0,
            total: info.asset_size,
            percent: 0.0,
            speed_bps: 0,
            message: format!("Connecting to download v{}…", info.latest_version),
        });
        self.status_label = format!("Downloading update v{}…", info.latest_version);
        cx.notify();

        let dl_url = info.download_url.clone();
        let asset_name = info.asset_name.clone();
        let latest_ver = info.latest_version.clone();
        let expected_total = info.asset_size;

        let (tx, rx) = std::sync::mpsc::channel::<UpdateProgress>();
        let bg = cx.background_executor().spawn(async move {
            backend::apply_app_update_with_progress(&dl_url, &asset_name, move |ev| {
                let _ = tx.send(ev);
            })
        });

        cx.spawn(async move |this, cx| {
            let mut task = Some(bg);
            loop {
                let mut latest_ev: Option<UpdateProgress> = None;
                while let Ok(ev) = rx.try_recv() {
                    latest_ev = Some(ev);
                }
                if let Some(mut ev) = latest_ev {
                    if ev.total == 0 && expected_total > 0 && ev.stage == "download" {
                        ev.total = expected_total;
                    }
                    let pct_u = ev.percent.round().clamp(0.0, 100.0) as u32;
                    let stage_msg = ev.message.clone();
                    let _ = this.update(cx, |app, cx| {
                        app.update_progress = Some(ev);
                        app.status_label = format!("{stage_msg} ({pct_u}%)");
                        cx.notify();
                    });
                }
                cx.background_executor()
                    .timer(Duration::from_millis(80))
                    .await;
                if matches!(rx.try_recv(), Err(std::sync::mpsc::TryRecvError::Disconnected)) {
                    let res = task.take().unwrap().await;
                    let _ = this.update(cx, |app, cx| {
                        app.installing_update = false;
                        match res {
                            Ok(exe_path) => {
                                app.update_progress = Some(UpdateProgress {
                                    stage: "done".into(),
                                    downloaded: expected_total,
                                    total: expected_total,
                                    percent: 100.0,
                                    speed_bps: 0,
                                    message: format!("v{latest_ver} installed — ready to restart"),
                                });
                                app.update_ready_exe = Some(exe_path);
                                app.status_label = format!(
                                    "Update v{latest_ver} installed — click Restart Now to finish"
                                );
                            }
                            Err(e) => {
                                app.update_progress = None;
                                app.update_error = e;
                                app.status_label = "Update failed".into();
                            }
                        }
                        cx.notify();
                    });
                    break;
                }
            }
        })
        .detach();
    }

    pub fn sync_cloud_asr_inputs(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let b = self.active_cloud_asr_backend();
        if let Some(cfg) = self.asr_cloud_configs.get(b).cloned() {
            self.asr_model_input
                .update(cx, |i, cx| i.set_value(cfg.model, window, cx));
            self.asr_url_input
                .update(cx, |i, cx| i.set_value(cfg.base_url, window, cx));
            self.asr_key_input
                .update(cx, |i, cx| i.set_value(cfg.api_key, window, cx));
        }
    }

    pub fn sync_llm_inputs(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.llm_config.ensure_providers();
        let cfg = self.llm_config.clone();
        self.llm_model_input
            .update(cx, |i, cx| i.set_value(cfg.model, window, cx));
        self.llm_url_input
            .update(cx, |i, cx| i.set_value(cfg.base_url, window, cx));
        self.llm_key_input
            .update(cx, |i, cx| i.set_value(cfg.api_key, window, cx));
    }

    pub fn verify_llm_provider(&mut self, prov: LlmProvider, cx: &mut Context<Self>) {
        self.llm_config.sync_active_to_entry();
        let entry = self.llm_config.provider_entry(prov);
        if !entry.is_configured() {
            self.llm_health
                .insert(prov, LlmHealthState::Error("API key required".into()));
            cx.notify();
            return;
        }
        self.llm_health.insert(prov, LlmHealthState::Testing);
        cx.notify();

        let payload = self.llm_config.provider_to_python_json(prov);
        cx.spawn(async move |this, cx| {
            let res = cx
                .background_executor()
                .spawn(async move { backend::test_llm_provider(&payload) })
                .await;
            let _ = this.update(cx, |app, cx| {
                match res {
                    Ok((latency_ms, sample)) => {
                        app.llm_health
                            .insert(prov, LlmHealthState::Ready { latency_ms, sample });
                    }
                    Err(e) => {
                        app.llm_health.insert(prov, LlmHealthState::Error(e));
                    }
                }
                cx.notify();
            });
        })
        .detach();
    }

    pub fn verify_all_llm_providers(&mut self, cx: &mut Context<Self>) {
        self.llm_config.sync_active_to_entry();
        let targets: Vec<LlmProvider> = self
            .llm_config
            .providers
            .iter()
            .filter(|e| e.enabled && e.is_configured())
            .map(|e| e.provider)
            .collect();
        if targets.is_empty() {
            let active = self.llm_config.provider;
            self.verify_llm_provider(active, cx);
            return;
        }
        for prov in targets {
            self.verify_llm_provider(prov, cx);
        }
    }
}

impl Focusable for StudioApp {
    fn focus_handle(&self, _cx: &App) -> FocusHandle {
        self.focus_handle.clone()
    }
}

impl Render for StudioApp {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        // Recompute live real-pixel blur preview only when video frame or blur settings changed
        self.sync_blurred_preview_frame();

        // Drop replaced GPU video textures cleanly on render so VRAM stays constant
        for old_img in self.stale_frames.drain(..) {
            let _ = window.drop_image(old_img);
        }

        let p = self.palette();
        let dock_collapsed = self.dock_collapsed;

        let top_workspace = h_resizable("studio-top-split")
            .with_state(&self.top_split)
            .child(
                resizable_panel()
                    .size(px(420.0))
                    .size_range(px(300.0)..px(680.0))
                    .child(self.render_monitor_pane(&p, window, cx)),
            )
            .child(
                resizable_panel()
                    .child(self.render_script_pane(&p, window, cx)),
            );

        let workspace_body: AnyElement = if dock_collapsed {
            div()
                .flex_1()
                .min_h_0()
                .flex()
                .flex_col()
                .gap(px(StudioTokens::WORKSPACE_PAD))
                .p(px(StudioTokens::WORKSPACE_PAD))
                .child(div().flex_1().min_h_0().child(top_workspace))
                .child(
                    div()
                        .h(px(StudioTokens::BAR_H))
                        .flex_shrink_0()
                        .child(self.render_timeline_dock(&p, window, cx)),
                )
                .into_any_element()
        } else {
            div()
                .flex_1()
                .min_h_0()
                .p(px(StudioTokens::WORKSPACE_PAD))
                .child(
                    v_resizable("studio-outer-split")
                        .with_state(&self.outer_split)
                        .child(resizable_panel().child(top_workspace))
                        .child(
                            resizable_panel()
                                .size(px(220.0))
                                .size_range(px(172.0)..px(480.0))
                                .child(self.render_timeline_dock(&p, window, cx)),
                        ),
                )
                .into_any_element()
        };

        div()
            .id("studio-root")
            .key_context("Studio")
            .track_focus(&self.focus_handle)
            .on_action(cx.listener(|this, _: &PlayPause, _, cx| {
                this.toggle_play_pause(cx);
            }))
            .on_action(cx.listener(|this, _: &UndoEdit, window, cx| {
                this.undo(window, cx);
            }))
            .on_action(cx.listener(|this, _: &RedoEdit, window, cx| {
                this.redo(window, cx);
            }))
            .on_action(cx.listener(|this, _: &JumpNextWarning, window, cx| {
                this.jump_next_warning(window, cx);
            }))
            .on_action(cx.listener(|this, _: &PrevLine, window, cx| {
                this.step_active_segment(-1, window, cx);
            }))
            .on_action(cx.listener(|this, _: &NextLine, window, cx| {
                this.step_active_segment(1, window, cx);
            }))
            .on_action(cx.listener(|this, _: &SeekBack, _, cx| {
                let target = (this.current_time - 2.0).max(0.0);
                this.seek_video(target, cx);
            }))
            .on_action(cx.listener(|this, _: &SeekForward, _, cx| {
                let dur = this.video_duration.max(this.waveform_duration).max(0.1);
                let target = (this.current_time + 2.0).min(dur);
                this.seek_video(target, cx);
            }))
            .on_action(cx.listener(|this, _: &PreviewActiveLine, _, cx| {
                if let Some(idx) = this.active_index {
                    this.preview_segment(idx, cx);
                }
            }))
            .on_action(cx.listener(|this, _: &FocusSearch, window, cx| {
                this.focus_script_search(window, cx);
            }))
            .on_action(cx.listener(|this, _: &CloseOverlay, _, cx| {
                this.close_menu();
                this.tuning_row_idx = None;
                this.blur_draw_mode = false;
                this.selected_blur_idx = None;
                this.show_settings_modal = false;
                this.show_glossary_modal = false;
                this.show_batch_drawer = false;
                this.show_logs_drawer = false;
                this.show_save_profile_modal = false;
                this.show_update_modal = false;
                if this.setup_installing.is_none() {
                    this.show_setup_wizard = false;
                }
                cx.notify();
            }))
            .on_drop(cx.listener(|this, paths: &ExternalPaths, _window, cx| {
                this.handle_dropped_paths(paths.paths(), cx);
            }))
            .on_mouse_move(cx.listener(|this, ev: &MouseMoveEvent, _, cx| {
                this.handle_global_mouse_move(ev, cx);
            }))
            .on_mouse_up(
                MouseButton::Left,
                cx.listener(|this, _ev: &MouseUpEvent, _, cx| {
                    if let Some(drag) = this.timeline_drag.take() {
                        if let TimelineDragKind::BlurDraw { idx, origin_norm } = drag {
                            if let Some(r) = this.blur_regions.get_mut(idx) {
                                if r.w < 0.03 && r.h < 0.03 {
                                    // Single click in draw mode: drop a sensible default box around click
                                    let dw = 0.30_f64;
                                    let dh = 0.14_f64;
                                    r.w = dw;
                                    r.h = dh;
                                    r.x = (origin_norm.0 - dw * 0.5).clamp(0.0, 1.0 - dw);
                                    r.y = (origin_norm.1 - dh * 0.5).clamp(0.0, 1.0 - dh);
                                }
                            }
                            this.blur_draw_mode = false;
                        }
                        this.snap_guide_time = None;
                        this.blur_center_snap = (false, false);
                        this.subtitle_center_snap = false;
                        cx.notify();
                    }
                }),
            )
            .size_full()
            .flex()
            .flex_col()
            .bg(p.bg_root)
            .text_color(p.text_main)
            .font_family(KHMER_FONT_FAMILY)
            .relative()
            .overflow_hidden()
            .child(self.render_header(&p, window, cx))
            .child(self.render_banners(&p, cx))
            .child(workspace_body)
            .children(self.render_active_menu_overlay(&p, window, cx))
            .children(self.render_overlays(&p, window, cx))
    }
}
