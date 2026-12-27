use gpui_kit::assets::IconName;
use gpui_kit::component::input::Input;
use gpui_kit::component::Sizable as _;
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;

use crate::models::*;
use crate::theme::{color_with_alpha, StudioPalette, StudioTokens, MONO_FONT_FAMILY};
use crate::ui::widgets::{
    studio_bar, studio_btn, studio_btn_icon, studio_icon_btn_svg, studio_select, studio_svg,
    studio_tag, toolbar_sep, with_action_tooltip, with_tooltip, with_tooltip_str, PillVariant,
};
use crate::ui::{ActiveMenu, JumpNextWarning, RedoEdit, SettingsTab, StudioApp, UndoEdit};

impl StudioApp {
    pub fn render_script_pane(
        &self,
        p: &StudioPalette,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        let metrics = self.script_metrics();
        let speakers = &metrics.speakers;
        let speaker_counts = &metrics.speaker_counts;
        let warning_indices = &metrics.warning_indices;
        let timing_issues = metrics.timing_issues;
        let filtered_rows = &metrics.filtered_rows;
        let translated_count = metrics.translated_count;

        let src_lang_label = match self.source_lang.as_str() {
            "auto" => "Auto",
            code => SOURCE_LANGUAGES
                .iter()
                .find(|(id, _)| *id == code)
                .map(|(_, l)| l.split(" (").next().unwrap_or(*l))
                .unwrap_or("Auto"),
        };
        let asr_short_label = match self.asr_backend {
            AsrBackend::Local => format!("Whisper · {}", self.asr_model),
            AsrBackend::Groq => "Groq ASR".to_string(),
            AsrBackend::Openai => "OpenAI ASR".to_string(),
            AsrBackend::Gemini => "Gemini ASR".to_string(),
        };
        let translate_short_label = match self.translate_backend.as_str() {
            "nllb" => "NLLB",
            "google" => "Google",
            "llm" => "LLM",
            "mymemory" => "MyMemory",
            other => other,
        };
        let tts_short_label = match self.tts_backend.as_str() {
            "gemini" => "Gemini TTS",
            _ => "Edge TTS",
        };
        let tts_needs_key = self.tts_backend == "gemini" && !self.has_gemini_key();

        let asr_needs_key = self.asr_backend != AsrBackend::Local
            && self
                .asr_cloud_configs
                .get(self.asr_backend)
                .map(|c| c.api_key.trim().is_empty())
                .unwrap_or(true)
            && !(self.asr_backend == AsrBackend::Gemini
                && self.llm_config.provider == LlmProvider::Gemini
                && !self.llm_config.api_key.trim().is_empty());

        let llm_needs_key = self.translate_backend == "llm"
            && self.llm_config.provider.needs_key()
            && self.llm_config.api_key.trim().is_empty();

        let has_video = !self.video_path.trim().is_empty();
        let has_segments = !self.segments.is_empty();
        let has_text_embedded_subs = self.embedded_subs.iter().any(|s| s.is_text);
        let is_filtered = !self.search_query.trim().is_empty()
            || self.warnings_only
            || self.speaker_filter.is_some();
        let has_history = !self.undo_stack.is_empty() || !self.redo_stack.is_empty();

        div()
            .size_full()
            .flex()
            .flex_col()
            .bg(p.bg_panel)
            .border_1()
            .border_color(p.border)
            .rounded(px(StudioTokens::RADIUS_LG))
            .overflow_hidden()
            // 1. UNIFIED PIPELINE BAR (Adobe docked 34px panel header)
            .child(
                div()
                    .min_h(px(StudioTokens::BAR_H))
                    .px(px(10.0))
                    .py(px(4.0))
                    .flex_shrink_0()
                    .bg(p.bg_elevated)
                    .border_b_1()
                    .border_color(p.border)
                    .flex()
                    .items_center()
                    .justify_between()
                    .flex_wrap()
                    .gap(px(6.0))
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .flex_wrap()
                            .gap(px(2.0))
                            .child(with_tooltip(
                                studio_select(
                                    "eng-src-lang",
                                    src_lang_label,
                                    self.active_menu == Some(ActiveMenu::SourceLang),
                                    self.running,
                                    p,
                                )
                                .on_click(cx.listener(|this, ev: &ClickEvent, _, cx| {
                                    this.toggle_menu_at(ActiveMenu::SourceLang, ev.position(), cx);
                                })),
                                "Source speech language",
                            ))
                            .child(toolbar_sep(p))
                            .child(with_tooltip(
                                studio_select(
                                    "eng-asr-backend",
                                    asr_short_label,
                                    self.active_menu == Some(ActiveMenu::AsrBackend),
                                    self.running,
                                    p,
                                )
                                .on_click(cx.listener(|this, ev: &ClickEvent, _, cx| {
                                    this.toggle_menu_at(ActiveMenu::AsrBackend, ev.position(), cx);
                                })),
                                "Speech recognition (ASR) engine & model",
                            ))
                            .when(self.asr_backend != AsrBackend::Local, |d| {
                                d.child(
                                    studio_btn(
                                        "eng-asr-cfg",
                                        if asr_needs_key { "Set Key" } else { "Key" },
                                        if asr_needs_key {
                                            PillVariant::WarningGhost
                                        } else {
                                            PillVariant::Subtle
                                        },
                                        false,
                                        p,
                                    )
                                    .on_click(cx.listener(|this, _, window, cx| {
                                        this.settings_tab = SettingsTab::Asr;
                                        this.sync_cloud_asr_inputs(window, cx);
                                        this.show_settings_modal = true;
                                        cx.notify();
                                    })),
                                )
                            })
                            .child(toolbar_sep(p))
                            .child(with_tooltip(
                                studio_select(
                                    "eng-translate",
                                    translate_short_label,
                                    self.active_menu == Some(ActiveMenu::TranslateBackend),
                                    self.running,
                                    p,
                                )
                                .on_click(cx.listener(|this, ev: &ClickEvent, _, cx| {
                                    this.toggle_menu_at(
                                        ActiveMenu::TranslateBackend,
                                        ev.position(),
                                        cx,
                                    );
                                })),
                                "Khmer translation backend",
                            ))
                            .when(self.translate_backend == "llm", |d| {
                                d.child(
                                    studio_btn(
                                        "eng-llm-cfg",
                                        if llm_needs_key { "Set Key" } else { "Config" },
                                        if llm_needs_key {
                                            PillVariant::WarningGhost
                                        } else {
                                            PillVariant::Subtle
                                        },
                                        false,
                                        p,
                                    )
                                    .on_click(cx.listener(|this, _, window, cx| {
                                        this.settings_tab = SettingsTab::Llm;
                                        this.sync_llm_inputs(window, cx);
                                        this.show_settings_modal = true;
                                        cx.notify();
                                    })),
                                )
                            })
                            .child(toolbar_sep(p))
                            .child(with_tooltip(
                                studio_select(
                                    "tb-tts-backend",
                                    tts_short_label,
                                    self.active_menu == Some(ActiveMenu::TtsBackend),
                                    self.running,
                                    p,
                                )
                                .on_click(cx.listener(|this, ev: &ClickEvent, _, cx| {
                                    this.toggle_menu_at(ActiveMenu::TtsBackend, ev.position(), cx);
                                })),
                                "Khmer Text-to-Speech (TTS) engine",
                            ))
                            .when(tts_needs_key, |d| {
                                d.child(
                                    studio_btn(
                                        "tb-tts-key",
                                        "Set Key",
                                        PillVariant::WarningGhost,
                                        false,
                                        p,
                                    )
                                    .on_click(cx.listener(|this, _, window, cx| {
                                        this.settings_tab = SettingsTab::Llm;
                                        this.llm_config.select_provider(LlmProvider::Gemini);
                                        this.sync_llm_inputs(window, cx);
                                        this.show_settings_modal = true;
                                        cx.notify();
                                    })),
                                )
                            }),
                    )
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(4.0))
                            .child({
                                let label = if speakers.len() > 1 {
                                    format!("Voices ({})", speakers.len())
                                } else {
                                    "Voices".to_string()
                                };
                                with_tooltip(
                                    studio_btn(
                                        "tb-voices-bar",
                                        label,
                                        if self.show_speaker_bar {
                                            PillVariant::PrimaryGhost
                                        } else {
                                            PillVariant::Subtle
                                        },
                                        false,
                                        p,
                                    )
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.show_speaker_bar = !this.show_speaker_bar;
                                        cx.notify();
                                    })),
                                    "Manage speakers & Khmer voice cast (works with or without Detect Speakers)",
                                )
                            })
                            .when(has_video, |d| {
                                d.child(
                                    studio_btn(
                                        "eng-auto-dub",
                                        if self.running && self.running_mode.as_deref() == Some("full") {
                                            "Dubbing…"
                                        } else {
                                            "Auto-Dub"
                                        },
                                        PillVariant::Default,
                                        self.running || self.retranslating,
                                        p,
                                    )
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.run_pipeline("full", cx);
                                    })),
                                )
                            })
                            .when(!has_segments && self.can_retry_translate && has_video, |d| {
                                d.child(
                                    studio_btn(
                                        "eng-retry-translate",
                                        "Retry Translate",
                                        PillVariant::Primary,
                                        self.running,
                                        p,
                                    )
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.run_pipeline("prepare", cx);
                                    })),
                                )
                            })
                            .child(with_tooltip(
                                studio_select(
                                    "tb-tools-menu",
                                    "Tools",
                                    self.active_menu == Some(ActiveMenu::Tools),
                                    self.running,
                                    p,
                                )
                                .on_click(cx.listener(|this, ev: &ClickEvent, _, cx| {
                                    this.toggle_menu_at(ActiveMenu::Tools, ev.position(), cx);
                                })),
                                "Glossary, batch timing fixes, line tools & exports",
                            )),
                    ),
            )
            // 2. SCRIPT FILTER & EDIT BAR (only when lines are loaded)
            .when(has_segments, |d| {
                d.child(
                    div()
                        .px(px(10.0))
                        .py(px(6.0))
                        .flex_shrink_0()
                        .border_b_1()
                        .border_color(p.border)
                        .flex()
                        .items_center()
                        .justify_between()
                        .flex_wrap()
                        .gap(px(6.0))
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .flex_wrap()
                                .gap(px(6.0))
                                .child(
                                    div()
                                        .w(px(200.0))
                                        .child(Input::new(&self.search_input).xsmall().cleanable(true)),
                                )
                                .child(
                                    studio_btn(
                                        "tb-replace",
                                        "Replace",
                                        if self.show_replace_bar {
                                            PillVariant::PrimaryGhost
                                        } else {
                                            PillVariant::Subtle
                                        },
                                        false,
                                        p,
                                    )
                                    .on_click(cx.listener(|this, _, window, cx| {
                                        this.show_replace_bar = !this.show_replace_bar;
                                        if this.show_replace_bar
                                            && this.find_text.is_empty()
                                            && !this.search_query.trim().is_empty()
                                        {
                                            let q = this.search_query.trim().to_string();
                                            this.find_text = q.clone();
                                            this.find_input
                                                .update(cx, |i, cx| i.set_value(q, window, cx));
                                        }
                                        cx.notify();
                                    })),
                                )
                                .when(!warning_indices.is_empty(), |row| {
                                    let warn_n = warning_indices.len();
                                    let warn_label = if warn_n == 1 {
                                        "1 warning".to_string()
                                    } else {
                                        format!("{warn_n} warnings")
                                    };
                                    row.child(
                                        div()
                                            .id("tb-warnings")
                                            .h(px(26.0))
                                            .px(px(8.0))
                                            .rounded(px(6.0))
                                            .cursor_pointer()
                                            .border_1()
                                            .border_color(if self.warnings_only {
                                                p.error_border
                                            } else {
                                                p.warning_border
                                            })
                                            .bg(if self.warnings_only {
                                                p.error_bg
                                            } else {
                                                p.warning_bg
                                            })
                                            .text_xs()
                                            .font_weight(FontWeight::MEDIUM)
                                            .text_color(if self.warnings_only {
                                                p.error
                                            } else {
                                                p.warning
                                            })
                                            .flex()
                                            .items_center()
                                            .gap(px(5.0))
                                            .on_click(cx.listener(|this, _, _, cx| {
                                                this.warnings_only = !this.warnings_only;
                                                cx.notify();
                                            }))
                                            .child(
                                                div()
                                                    .size(px(6.0))
                                                    .rounded(px(999.0))
                                                    .bg(if self.warnings_only {
                                                        p.error
                                                    } else {
                                                        p.warning
                                                    }),
                                            )
                                            .child(warn_label),
                                    )
                                    .child(with_action_tooltip(
                                        studio_icon_btn_svg(
                                            "tb-jump-warn",
                                            IconName::ArrowDown,
                                            PillVariant::Subtle,
                                            false,
                                            p,
                                        )
                                        .on_click(cx.listener(|this, _, window, cx| {
                                            this.jump_next_warning(window, cx);
                                        })),
                                        "Jump to next warning line",
                                        JumpNextWarning,
                                        Some("Studio"),
                                    ))
                                })
                                .when(timing_issues > 0, |row| {
                                    row.child(
                                        studio_btn(
                                            "tb-fix-timing",
                                            format!("Fix Timing ({timing_issues})"),
                                            PillVariant::PrimaryGhost,
                                            self.running,
                                            p,
                                        )
                                        .on_click(cx.listener(|this, _, _, cx| {
                                            this.auto_fix_timing(cx);
                                        })),
                                    )
                                })
                                .when_some(self.speaker_filter.clone(), |row, spk| {
                                    let cnt = speaker_counts.get(&spk).copied().unwrap_or(0);
                                    row.child(
                                        studio_btn(
                                            "tb-clear-spk-filter",
                                            format!("{spk} ({cnt}) ✕"),
                                            PillVariant::PrimaryGhost,
                                            false,
                                            p,
                                        )
                                        .on_click(cx.listener(|this, _, _, cx| {
                                            this.speaker_filter = None;
                                            cx.notify();
                                        })),
                                    )
                                }),
                        )
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .gap(px(4.0))
                                .when(is_filtered, |row| {
                                    row.child(
                                        div()
                                            .px(px(4.0))
                                            .text_size(px(11.0))
                                            .text_color(p.text_dim)
                                            .whitespace_nowrap()
                                            .child(format!(
                                                "{}/{} shown",
                                                filtered_rows.len(),
                                                self.segments.len()
                                            )),
                                    )
                                })
                                .when(has_history, |row| {
                                    row.child(with_action_tooltip(
                                        studio_icon_btn_svg(
                                            "tb-undo",
                                            IconName::Undo2,
                                            PillVariant::Subtle,
                                            self.running
                                                || self.retranslating
                                                || self.undo_stack.is_empty(),
                                            p,
                                        )
                                        .on_click(cx.listener(|this, _, window, cx| {
                                            this.undo(window, cx);
                                        })),
                                        "Undo edit",
                                        UndoEdit,
                                        Some("Studio"),
                                    ))
                                    .child(with_action_tooltip(
                                        studio_icon_btn_svg(
                                            "tb-redo",
                                            IconName::Redo2,
                                            PillVariant::Subtle,
                                            self.running
                                                || self.retranslating
                                                || self.redo_stack.is_empty(),
                                            p,
                                        )
                                        .on_click(cx.listener(|this, _, window, cx| {
                                            this.redo(window, cx);
                                        })),
                                        "Redo edit",
                                        RedoEdit,
                                        Some("Studio"),
                                    ))
                                }),
                        ),
                )
            })
            // 3. COLLAPSIBLE FIND & REPLACE BAR
            .when(self.show_replace_bar && has_segments, |d| {
                let (lines, hits) = count_khmer_matches(
                    &self.segments,
                    &self.find_text,
                    self.speaker_filter.as_deref(),
                );
                d.child(
                    div()
                        .px(px(12.0))
                        .py(px(6.0))
                        .flex_shrink_0()
                        .border_b_1()
                        .border_color(p.border)
                        .bg(p.bg_panel)
                        .flex()
                        .items_center()
                        .justify_between()
                        .gap(px(8.0))
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .flex_wrap()
                                .gap(px(6.0))
                                .child(
                                    div()
                                        .w(px(175.0))
                                        .child(Input::new(&self.find_input).xsmall().cleanable(true)),
                                )
                                .child(
                                    div().w(px(175.0)).child(
                                        Input::new(&self.replace_input).xsmall().cleanable(true),
                                    ),
                                )
                                .child(
                                    studio_btn(
                                        "fr-replace-all",
                                        if hits > 0 {
                                            format!("Replace All ({hits})")
                                        } else {
                                            "Replace All".to_string()
                                        },
                                        PillVariant::Primary,
                                        self.running
                                            || self.find_text.is_empty()
                                            || self.find_text == self.replace_text
                                            || hits == 0,
                                        p,
                                    )
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.replace_all_khmer(cx);
                                    })),
                                )
                                .child(
                                    div()
                                        .text_size(px(11.5))
                                        .text_color(p.text_dim)
                                        .child(if !self.find_text.is_empty() {
                                            format!("{hits} match(es) in {lines} line(s)")
                                        } else {
                                            "Ctrl+Z to undo".to_string()
                                        }),
                                ),
                        )
                        .child(
                            studio_btn("fr-close", "Close", PillVariant::Subtle, false, p)
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.show_replace_bar = false;
                                    cx.notify();
                                })),
                        ),
                )
            })
            // 4. COLLAPSIBLE SPEAKER & VOICE CAST BAR (works regardless of Detect Speakers or TTS engine)
            .when(self.show_speaker_bar, |d| {
                d.child(self.render_speaker_bar(speakers, speaker_counts, p, cx))
            })
            // 5. EMBEDDED SUBTITLE TRACK BANNER
            .when(has_text_embedded_subs && !has_segments && !self.running, |d| {
                let text_tracks: Vec<_> = self
                    .embedded_subs
                    .iter()
                    .filter(|s| s.is_text)
                    .collect();
                let selected_label = text_tracks
                    .iter()
                    .find(|s| s.stream_index == self.selected_sub_stream)
                    .or_else(|| text_tracks.first())
                    .map(|s| {
                        format!(
                            "#{} {} ({})",
                            s.stream_index,
                            if s.language.is_empty() { "und" } else { &s.language },
                            s.codec_name
                        )
                    })
                    .unwrap_or_default();
                let target_idx = self.selected_sub_stream;
                d.child(
                    div()
                        .px(px(12.0))
                        .py(px(6.0))
                        .flex_shrink_0()
                        .border_b_1()
                        .border_color(p.info_border)
                        .bg(p.info_bg)
                        .flex()
                        .items_center()
                        .gap(px(8.0))
                        .child(
                            div()
                                .text_size(px(11.5))
                                .text_color(p.text_main)
                                .child(format!(
                                    "Found {} embedded subtitle track(s):",
                                    text_tracks.len()
                                )),
                        )
                        .child(
                            studio_select(
                                "emb-sub-track",
                                selected_label,
                                self.active_menu == Some(ActiveMenu::EmbeddedSubTrack),
                                self.importing_subs,
                                p,
                            )
                            .on_click(cx.listener(|this, ev: &ClickEvent, _, cx| {
                                this.toggle_menu_at(
                                    ActiveMenu::EmbeddedSubTrack,
                                    ev.position(),
                                    cx,
                                );
                            })),
                        )
                        .child(
                            studio_btn(
                                "emb-sub-import",
                                if self.importing_subs {
                                    "Importing…"
                                } else {
                                    "Import Track (Skip ASR)"
                                },
                                PillVariant::Primary,
                                self.importing_subs,
                                p,
                            )
                            .on_click(cx.listener(move |this, _, _, cx| {
                                this.run_import_embedded_track(target_idx, cx);
                            })),
                        ),
                )
            })
            // 6. LIVE PIPELINE / TRANSLATION PROGRESS BANNER
            .when((self.running || self.retranslating) && has_segments, |d| {
                let pct = self.live_progress_pct();
                let step = if self.retranslating {
                    2
                } else {
                    self.current_step.max(1)
                };
                let detail = self
                    .live_stage_detail
                    .as_deref()
                    .unwrap_or(&self.status_label);
                d.child(
                    div()
                        .px(px(12.0))
                        .py(px(6.0))
                        .flex_shrink_0()
                        .border_b_1()
                        .border_color(p.primary_border)
                        .bg(p.primary_bg)
                        .flex()
                        .items_center()
                        .gap(px(10.0))
                        .child(
                            div()
                                .flex_1()
                                .min_w_0()
                                .overflow_hidden()
                                .text_ellipsis()
                                .whitespace_nowrap()
                                .text_size(px(11.5))
                                .font_weight(FontWeight::MEDIUM)
                                .text_color(p.primary)
                                .child(format!(
                                    "Stage {}/{} · {} · {}",
                                    step,
                                    STAGES.len(),
                                    detail,
                                    format_elapsed_sec(self.run_elapsed_sec)
                                )),
                        )
                        .child(
                            div()
                                .flex_1()
                                .max_w(px(220.0))
                                .ml_auto()
                                .child(studio_bar(pct as f32 / 100.0, p.primary, p.border_bright, 5.0)),
                        )
                        .child(
                            div()
                                .text_size(px(11.0))
                                .text_color(p.primary)
                                .child(format!("{pct}%")),
                        ),
                )
            })
            // 7. TABLE COLUMN HEADER (only when segments exist)
            .when(has_segments, |d| {
                d.child(
                    div()
                        .px(px(12.0))
                        .py(px(5.0))
                        .flex_shrink_0()
                        .border_b_1()
                        .border_color(p.border)
                        .bg(p.bg_elevated)
                        .flex()
                        .items_center()
                        .gap(px(8.0))
                        .text_size(px(10.5))
                        .font_weight(FontWeight::SEMIBOLD)
                        .text_color(p.text_dim)
                        .child(div().w(px(34.0)).child("#"))
                        .child(div().w(px(108.0)).child("START / END"))
                        .child(div().w(px(124.0)).child("SPEAKER"))
                        .child(div().flex_1().child("DUB TEXT (KHMER)"))
                        .child(div().w(px(90.0)).text_right().child("AUDIO")),
                )
            })
            // 8. VIRTUALIZED SCRIPT LIST OR EMPTY STATE
            .child(self.render_script_list(filtered_rows, speakers, p, window, cx))
            // 9. FOOTER LEGEND
            .when(has_segments, |d| {
                let ready_count = translated_count.saturating_sub(warning_indices.len());
                let warn_count = warning_indices.len();
                d.child(
                    div()
                        .h(px(30.0))
                        .px(px(12.0))
                        .flex_shrink_0()
                        .border_t_1()
                        .border_color(p.border)
                        .bg(p.bg_elevated)
                        .flex()
                        .items_center()
                        .justify_between()
                        .text_size(px(11.0))
                        .text_color(p.text_dim)
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .gap(px(14.0))
                                .child(
                                    div()
                                        .flex()
                                        .items_center()
                                        .gap(px(5.0))
                                        .child(
                                            div().size(px(7.0)).rounded(px(999.0)).bg(p.success),
                                        )
                                        .child(format!("Ready ({ready_count})")),
                                )
                                .child(
                                    div()
                                        .id("footer-warn-jump")
                                        .flex()
                                        .items_center()
                                        .gap(px(5.0))
                                        .when(warn_count > 0, |el| {
                                            el.cursor_pointer().text_color(p.error).on_click(
                                                cx.listener(|this, _, window, cx| {
                                                    this.jump_next_warning(window, cx);
                                                }),
                                            )
                                        })
                                        .child(div().size(px(7.0)).rounded(px(999.0)).bg(
                                            if warn_count > 0 {
                                                p.error
                                            } else {
                                                p.border_bright
                                            },
                                        ))
                                        .child(format!("Needs attention ({warn_count})")),
                                ),
                        )
                        .child(format!(
                            "Showing {}/{} lines · {} speaker{}",
                            filtered_rows.len(),
                            self.segments.len(),
                            speakers.len(),
                            if speakers.len() == 1 { "" } else { "s" }
                        )),
                )
            })
    }

    fn render_speaker_bar(
        &self,
        speakers: &[String],
        counts: &std::collections::HashMap<String, usize>,
        p: &StudioPalette,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        let mut chips = div().flex().items_center().flex_wrap().gap(px(6.0));
        for spk in speakers {
            let pal = get_speaker_palette(spk, speakers);
            let voice = self
                .speaker_voices
                .get(spk)
                .map(|s| s.as_str())
                .unwrap_or(&self.tts_voice);
            let v_label = voice_label(voice);
            let cnt = counts.get(spk).copied().unwrap_or(0);
            let is_filtered = self.speaker_filter.as_deref() == Some(spk.as_str());
            let is_renaming = self.renaming_speaker.as_deref() == Some(spk.as_str());
            let is_previewing = self.previewing_speaker.as_deref() == Some(spk.as_str());

            let spk_for_filter = spk.clone();
            let spk_for_voice = spk.clone();
            let spk_for_prev = spk.clone();
            let spk_for_ren = spk.clone();
            let spk_for_merge = spk.clone();
            let spk_for_del = spk.clone();

            let mut chip = div()
                .px(px(7.0))
                .py(px(3.0))
                .rounded(px(6.0))
                .border_1()
                .border_color(if is_filtered {
                    p.primary
                } else {
                    color_with_alpha(pal.border, 0.55)
                })
                .bg(if p.is_dark {
                    color_with_alpha(pal.bg_dark, pal.bg_dark_alpha)
                } else {
                    color_with_alpha(pal.bg_light, pal.bg_light_alpha)
                })
                .flex()
                .items_center()
                .gap(px(5.0))
                .child(div().size(px(7.0)).rounded(px(999.0)).bg(rgb(pal.dot)));

            if is_renaming {
                let old = spk.clone();
                chip = chip
                    .child(
                        div()
                            .w(px(110.0))
                            .child(Input::new(&self.rename_speaker_input).xsmall()),
                    )
                    .child(with_tooltip(
                        studio_icon_btn_svg(
                            SharedString::from(format!("spk-ren-ok-{spk}")),
                            IconName::Check,
                            PillVariant::Primary,
                            false,
                            p,
                        )
                        .h(px(22.0))
                        .min_w(px(22.0))
                        .on_click(cx.listener(move |this, _, window, cx| {
                            let new_name = this.rename_speaker_input.read(cx).value().to_string();
                            let existing = this.speakers();
                            match rename_speaker_in_segments(&this.segments, &old, &new_name, &existing) {
                                Ok((next_segs, _, dst)) => {
                                    this.push_undo_snapshot();
                                    this.segments = next_segs;
                                    if let Some(v) = this.speaker_voices.remove(&old) {
                                        this.speaker_voices.insert(dst.clone(), v);
                                    }
                                    for cs in &mut this.custom_speakers {
                                        if cs == &old {
                                            *cs = dst.clone();
                                        }
                                    }
                                    if this.speaker_filter.as_deref() == Some(old.as_str()) {
                                        this.speaker_filter = Some(dst.clone());
                                    }
                                    this.renaming_speaker = None;
                                    this.mark_script_dirty();
                                    let msg = format!("Renamed {old} → {dst}");
                                    this.status_label = msg.clone();
                                    StudioApp::push_toast_success(window, msg, cx);
                                }
                                Err(e) => this.error_msg = e,
                            }
                            cx.notify();
                        })),
                        "Save speaker name",
                    ))
                    .child(with_tooltip(
                        studio_icon_btn_svg(
                            SharedString::from(format!("spk-ren-cancel-{spk}")),
                            IconName::X,
                            PillVariant::Subtle,
                            false,
                            p,
                        )
                        .h(px(22.0))
                        .min_w(px(22.0))
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.renaming_speaker = None;
                            cx.notify();
                        })),
                        "Cancel rename",
                    ));
            } else {
                chip = chip
                    .child(
                        div()
                            .id(SharedString::from(format!("spk-flt-{spk}")))
                            .cursor_pointer()
                            .text_size(px(11.5))
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_color(p.text_main)
                            .on_click(cx.listener(move |this, _, _, cx| {
                                this.speaker_filter =
                                    if this.speaker_filter.as_deref() == Some(spk_for_filter.as_str()) {
                                        None
                                    } else {
                                        Some(spk_for_filter.clone())
                                    };
                                cx.notify();
                            }))
                            .child(format!("{spk} ({cnt})")),
                    )
                    .when(supports_voice_picker(&self.tts_backend), |d| {
                        d.child(
                            studio_btn(
                                SharedString::from(format!("spk-voice-{spk}")),
                                v_label,
                                PillVariant::Default,
                                self.running,
                                p,
                            )
                            .h(px(22.0))
                            .child(studio_svg(IconName::ChevronDown, 11.0).text_color(p.text_dim))
                            .on_click(cx.listener(move |this, ev: &ClickEvent, _, cx| {
                                this.toggle_menu_at(
                                    ActiveMenu::SpeakerVoice(spk_for_voice.clone()),
                                    ev.position(),
                                    cx,
                                );
                            })),
                        )
                        .child(with_tooltip(
                            studio_icon_btn_svg(
                                SharedString::from(format!("spk-prev-{spk}")),
                                if is_previewing {
                                    IconName::LoaderCircle
                                } else {
                                    IconName::Play
                                },
                                PillVariant::PrimaryGhost,
                                self.running || is_previewing,
                                p,
                            )
                            .h(px(22.0))
                            .min_w(px(22.0))
                            .on_click(cx.listener(move |this, _, _, cx| {
                                this.preview_speaker_voice(spk_for_prev.clone(), cx);
                            })),
                            "Preview Khmer voice sample",
                        ))
                    })
                    .child(with_tooltip(
                        studio_icon_btn_svg(
                            SharedString::from(format!("spk-ren-{spk}")),
                            IconName::Pencil,
                            PillVariant::Subtle,
                            self.running,
                            p,
                        )
                        .h(px(22.0))
                        .min_w(px(22.0))
                        .on_click(cx.listener(move |this, _, window, cx| {
                            this.renaming_speaker = Some(spk_for_ren.clone());
                            this.rename_speaker_input
                                .update(cx, |i, cx| i.set_value(spk_for_ren.clone(), window, cx));
                            cx.notify();
                        })),
                        "Rename speaker",
                    ))
                    .when(speakers.len() > 1, |d| {
                        d.child(with_tooltip(
                            studio_icon_btn_svg(
                                SharedString::from(format!("spk-mrg-{spk}")),
                                IconName::GitMerge,
                                PillVariant::Subtle,
                                self.running,
                                p,
                            )
                            .h(px(22.0))
                            .min_w(px(22.0))
                            .on_click(cx.listener(move |this, ev: &ClickEvent, _, cx| {
                                this.toggle_menu_at(
                                    ActiveMenu::MergeSpeaker(spk_for_merge.clone()),
                                    ev.position(),
                                    cx,
                                );
                            })),
                            "Merge speaker into another",
                        ))
                    })
                    .when(cnt == 0 && speakers.len() > 1, |d| {
                        d.child(with_tooltip(
                            studio_icon_btn_svg(
                                SharedString::from(format!("spk-del-{spk}")),
                                IconName::X,
                                PillVariant::Subtle,
                                self.running,
                                p,
                            )
                            .h(px(22.0))
                            .min_w(px(22.0))
                            .on_click(cx.listener(move |this, _, _, cx| {
                                this.remove_unused_speaker(&spk_for_del, cx);
                            })),
                            "Remove unused speaker",
                        ))
                    });
            }

            chips = chips.child(chip);
        }

        div()
            .px(px(12.0))
            .py(px(6.0))
            .flex_shrink_0()
            .border_b_1()
            .border_color(p.border)
            .bg(p.bg_panel)
            .flex()
            .items_center()
            .justify_between()
            .flex_wrap()
            .gap(px(8.0))
            .child(chips)
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(5.0))
                    .child(
                        studio_btn(
                            "spk-cast-menu",
                            if self.voice_profiles.is_empty() {
                                "Cast".to_string()
                            } else {
                                format!("Cast ({})", self.voice_profiles.len())
                            },
                            PillVariant::Default,
                            self.running,
                            p,
                        )
                        .child(studio_svg(IconName::ChevronDown, 11.5).text_color(p.text_dim))
                        .on_click(cx.listener(|this, ev: &ClickEvent, _, cx| {
                            this.toggle_menu_at(ActiveMenu::VoiceCast, ev.position(), cx);
                        })),
                    )
                    .child(
                        studio_btn_icon(
                            "spk-add-btn",
                            IconName::Plus,
                            "Speaker",
                            PillVariant::Default,
                            self.running,
                            p,
                        )
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.add_speaker(cx);
                        })),
                    ),
            )
    }

    fn render_script_list(
        &self,
        filtered_rows: &[usize],
        speakers: &[String],
        p: &StudioPalette,
        _window: &mut Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        if self.segments.is_empty() {
            let has_video = !self.video_path.trim().is_empty();
            return div()
                .flex_1()
                .min_h_0()
                .w_full()
                .overflow_hidden()
                .flex()
                .flex_col()
                .items_center()
                .justify_center()
                .gap(px(10.0))
                .p(px(24.0))
                .when(self.running, |d| {
                    let pct = self.live_progress_pct();
                    let last_log = self
                        .logs
                        .last()
                        .map(|s| sanitize_pipeline_log_line(s))
                        .filter(|s| !s.is_empty())
                        .unwrap_or_else(|| "Running Python pipeline…".into());
                    d.child(
                        div()
                            .max_w(px(520.0))
                            .overflow_hidden()
                            .text_ellipsis()
                            .whitespace_nowrap()
                            .text_size(px(15.0))
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_color(p.primary)
                            .child(format!(
                                "Stage {}/{} · {}",
                                self.current_step.max(1),
                                STAGES.len(),
                                self.live_stage_detail
                                    .as_deref()
                                    .unwrap_or(&self.status_label)
                            )),
                    )
                    .child(
                        div()
                            .w(px(300.0))
                            .flex()
                            .items_center()
                            .gap(px(8.0))
                            .child(
                                div()
                                    .flex_1()
                                    .child(studio_bar(pct as f32 / 100.0, p.primary, p.border_bright, 6.0)),
                            )
                            .child(
                                div()
                                    .font_family(MONO_FONT_FAMILY)
                                    .text_size(px(11.0))
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .text_color(p.primary)
                                    .child(format!("{pct}%")),
                            ),
                    )
                    .child(
                        div()
                            .max_w(px(540.0))
                            .overflow_hidden()
                            .text_ellipsis()
                            .whitespace_nowrap()
                            .font_family(MONO_FONT_FAMILY)
                            .text_size(px(11.0))
                            .text_color(p.text_dim)
                            .child(last_log),
                    )
                    .child(
                        studio_btn("empty-open-logs", "View Live Logs", PillVariant::Default, false, p)
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.show_logs_drawer = true;
                                cx.notify();
                            })),
                    )
                })
                .when(!self.running, |d| {
                    d.child(
                        div()
                            .text_size(px(14.0))
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_color(p.text_main)
                            .child(if has_video {
                                "Video loaded — ready to transcribe"
                            } else {
                                "No Khmer script loaded yet"
                            }),
                    )
                    .child(
                        div()
                            .text_size(px(12.0))
                            .text_color(p.text_dim)
                            .child("Transcribe speech (M1), review lines, then translate to Khmer (M2) — or load JSON / SRT."),
                    )
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(8.0))
                            .mt(px(4.0))
                            .when(!has_video, |row| {
                                row.child(
                                    studio_btn("empty-pick-vid", "Open Video", PillVariant::Primary, false, p)
                                        .on_click(cx.listener(|this, _, _, cx| {
                                            this.pick_video(cx);
                                        })),
                                )
                            })
                            .when(has_video, |row| {
                                row.child(
                                    studio_btn(
                                        "empty-transcribe",
                                        "Transcribe (M1)",
                                        PillVariant::Primary,
                                        false,
                                        p,
                                    )
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.run_pipeline("transcribe", cx);
                                    })),
                                )
                            })
                            .child(
                                studio_btn("empty-load-json", "Load JSON", PillVariant::Default, false, p)
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.pick_translated_json(cx);
                                    })),
                            )
                            .child(
                                studio_btn("empty-import-sub", "Import Subtitle", PillVariant::Default, false, p)
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.pick_import_subtitle(cx);
                                    })),
                            ),
                    )
                })
                .into_any_element();
        }

        if filtered_rows.is_empty() {
            return div()
                .flex_1()
                .min_h_0()
                .flex()
                .flex_col()
                .items_center()
                .justify_center()
                .gap(px(8.0))
                .child(
                    div()
                        .text_size(px(13.0))
                        .text_color(p.text_muted)
                        .child("No script lines match the current filter."),
                )
                .child(
                    studio_btn("empty-reset-flt", "Reset Filters", PillVariant::PrimaryGhost, false, p)
                        .on_click(cx.listener(|this, _, window, cx| {
                            this.search_query.clear();
                            this.warnings_only = false;
                            this.speaker_filter = None;
                            this.search_input
                                .update(cx, |i, cx| i.set_value("", window, cx));
                            cx.notify();
                        })),
                )
                .into_any_element();
        }

        let rows_owned = filtered_rows.to_vec();
        let speakers_owned = speakers.to_vec();
        let row_count = rows_owned.len();
        let p_copy = *p;

        div()
            .flex_1()
            .min_h_0()
            .w_full()
            .overflow_hidden()
            .child(
                uniform_list(
                    "script-uniform-list",
                    row_count,
                    cx.processor(move |this, range: std::ops::Range<usize>, _window, cx| {
                        range
                            .map(|vis_idx| {
                                let idx = rows_owned[vis_idx];
                                this.render_script_row(idx, &speakers_owned, &p_copy, cx)
                            })
                            .collect::<Vec<_>>()
                    }),
                )
                .size_full()
                .track_scroll(&self.script_scroll_handle),
            )
            .into_any_element()
    }

    fn render_script_row(
        &self,
        idx: usize,
        speakers: &[String],
        p: &StudioPalette,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let Some(seg) = self.segments.get(idx) else {
            return div().into_any_element();
        };
        let next_seg = self.segments.get(idx + 1);
        let preview = self.preview_meta.get(&idx);
        let warning = get_segment_warning(seg, preview, next_seg);
        let slot_dur = (seg.end - seg.start).max(0.0);
        let is_active = self.active_index == Some(idx);
        let is_playing_here =
            self.current_time >= seg.start && self.current_time <= seg.end && self.video_duration > 0.0;
        let speaker_key = if seg.speaker.is_empty() {
            "SPEAKER_00"
        } else {
            seg.speaker.as_str()
        };
        let pal = get_speaker_palette(speaker_key, speakers);
        let line_voice_override = seg
            .voice
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let spk_voice = line_voice_override
            .or_else(|| self.speaker_voices.get(speaker_key).map(|s| s.as_str()))
            .unwrap_or(&self.tts_voice);
        let voice_caption = if line_voice_override.is_some() {
            format!("★ {}", voice_label(spk_voice))
        } else {
            voice_label(spk_voice).to_string()
        };
        let rate = seg.rate.unwrap_or(0);
        let pitch = seg.pitch.unwrap_or(0);
        let emotion = seg.emotion.as_deref().map(str::trim).filter(|s| !s.is_empty());
        let has_tuning =
            line_voice_override.is_some() || rate != 0 || pitch != 0 || emotion.is_some();
        let is_preview_loading = self.previewing_idx == Some(idx);
        let is_retrans_loading = self.retranslating_idx == Some(idx);
        let start_val = seg.start;

        let row_bg = if is_active {
            p.primary_bg
        } else if is_playing_here {
            p.info_bg
        } else if idx % 2 == 1 {
            if p.is_dark {
                color_with_alpha(0xffffff, 0.018)
            } else {
                color_with_alpha(0x000000, 0.018)
            }
        } else {
            p.bg_panel
        };

        let dot_color = if warning.is_some() {
            p.warning
        } else if preview.is_some() {
            p.success
        } else {
            p.border_bright
        };

        div()
            .id(SharedString::from(format!("script-row-{idx}")))
            .w_full()
            .h(px(76.0))
            .px(px(12.0))
            .py(px(5.0))
            .bg(row_bg)
            .border_b_1()
            .border_color(p.border)
            .when(is_active, |d| d.border_l_2().border_color(p.primary))
            .hover(|s| s.bg(if is_active { p.primary_bg } else { p.bg_hover }))
            .flex()
            .items_center()
            .gap(px(8.0))
            .on_click(cx.listener(move |this, _, window, cx| {
                this.select_segment(idx, window, cx);
            }))
            // Col 1: Index + Status dot
            .child(
                div()
                    .w(px(34.0))
                    .flex_shrink_0()
                    .flex()
                    .items_center()
                    .gap(px(5.0))
                    .child(div().size(px(6.5)).rounded(px(999.0)).bg(dot_color))
                    .child(
                        div()
                            .font_family(MONO_FONT_FAMILY)
                            .text_size(px(11.0))
                            .text_color(p.text_muted)
                            .child(format!("{}", idx + 1)),
                    ),
            )
            // Col 2: Start / End + Slot Duration + Seek
            .child(
                div()
                    .w(px(108.0))
                    .flex_shrink_0()
                    .flex()
                    .flex_col()
                    .gap(px(3.0))
                    .child(if is_active {
                        div()
                            .flex()
                            .items_center()
                            .gap(px(3.0))
                            .child(
                                div()
                                    .flex_1()
                                    .child(Input::new(&self.active_start_input).xsmall()),
                            )
                            .child(
                                div()
                                    .flex_1()
                                    .child(Input::new(&self.active_end_input).xsmall()),
                            )
                            .into_any_element()
                    } else {
                        div()
                            .font_family(MONO_FONT_FAMILY)
                            .text_size(px(11.0))
                            .text_color(p.text_main)
                            .child(format!("{:.1}s – {:.1}s", seg.start, seg.end))
                            .into_any_element()
                    })
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .justify_between()
                            .child(
                                div()
                                    .font_family(MONO_FONT_FAMILY)
                                    .text_size(px(10.0))
                                    .text_color(p.text_dim)
                                    .child(format!("{slot_dur:.1}s")),
                            )
                            .child(with_tooltip(
                                studio_icon_btn_svg(
                                    SharedString::from(format!("row-seek-{idx}")),
                                    IconName::Crosshair,
                                    PillVariant::Subtle,
                                    false,
                                    p,
                                )
                                .h(px(18.0))
                                .min_w(px(18.0))
                                .px(px(3.0))
                                .on_click(cx.listener(move |this, _, _, cx| {
                                    this.seek_video(start_val, cx);
                                })),
                                "Seek video to line start",
                            )),
                    ),
            )
            // Col 3: Speaker selector + Voice label (clean dot-accented Adobe tag)
            .child(
                div()
                    .w(px(124.0))
                    .flex_shrink_0()
                    .flex()
                    .flex_col()
                    .gap(px(2.0))
                    .min_w_0()
                    .child(
                        div()
                            .id(SharedString::from(format!("row-spk-{idx}")))
                            .h(px(22.0))
                            .px(px(6.0))
                            .rounded(px(StudioTokens::RADIUS_SM))
                            .cursor_pointer()
                            .hover(|s| s.bg(p.bg_hover))
                            .flex()
                            .items_center()
                            .justify_between()
                            .gap(px(4.0))
                            .on_click(cx.listener(move |this, ev: &ClickEvent, _, cx| {
                                if !this.running {
                                    this.toggle_menu_at(
                                        ActiveMenu::RowSpeaker(idx),
                                        ev.position(),
                                        cx,
                                    );
                                }
                            }))
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .gap(px(5.0))
                                    .min_w_0()
                                    .child(
                                        div()
                                            .size(px(6.0))
                                            .rounded(px(999.0))
                                            .bg(rgb(pal.dot))
                                            .flex_shrink_0(),
                                    )
                                    .child(
                                        div()
                                            .text_size(px(11.5))
                                            .font_weight(FontWeight::MEDIUM)
                                            .text_color(p.text_main)
                                            .overflow_hidden()
                                            .text_ellipsis()
                                            .whitespace_nowrap()
                                            .child(speaker_key.to_string()),
                                    ),
                            )
                            .child(studio_svg(IconName::ChevronDown, 10.5).text_color(p.text_dim)),
                    )
                    .child({
                        let spk_for_voice_click = speaker_key.to_string();
                        let can_pick_voice =
                            supports_voice_picker(&self.tts_backend) && !self.running;
                        div()
                            .id(SharedString::from(format!("row-voice-{idx}")))
                            .pl(px(6.0))
                            .pr(px(4.0))
                            .rounded(px(3.0))
                            .text_size(px(10.0))
                            .text_color(p.text_dim)
                            .overflow_hidden()
                            .text_ellipsis()
                            .whitespace_nowrap()
                            .when(can_pick_voice, |d| {
                                d.cursor_pointer()
                                    .hover(|s| s.bg(p.bg_hover).text_color(p.primary))
                                    .on_click(cx.listener(move |this, ev: &ClickEvent, _, cx| {
                                        this.toggle_menu_at(
                                            ActiveMenu::SpeakerVoice(spk_for_voice_click.clone()),
                                            ev.position(),
                                            cx,
                                        );
                                    }))
                            })
                            .child(voice_caption)
                    }),
            )
            // Col 4: Source text + Borderless Khmer text (Input only when selected)
            .child(
                div()
                    .flex_1()
                    .min_w_0()
                    .flex()
                    .flex_col()
                    .gap(px(2.0))
                    .when(!seg.source_text.is_empty(), |d| {
                        d.child(
                            div()
                                .text_size(px(10.5))
                                .text_color(p.text_dim)
                                .overflow_hidden()
                                .text_ellipsis()
                                .whitespace_nowrap()
                                .child(seg.source_text.clone()),
                        )
                    })
                    .child(if is_active {
                        div()
                            .w_full()
                            .child(Input::new(&self.active_km_input).xsmall())
                            .into_any_element()
                    } else {
                        div()
                            .w_full()
                            .py(px(2.0))
                            .text_size(px(13.0))
                            .text_color(if seg.km_text.trim().is_empty() {
                                p.text_dim
                            } else {
                                p.text_main
                            })
                            .overflow_hidden()
                            .text_ellipsis()
                            .whitespace_nowrap()
                            .child(if seg.km_text.trim().is_empty() {
                                "Click to enter Khmer dub text…".to_string()
                            } else {
                                seg.km_text.clone()
                            })
                            .into_any_element()
                    })
                    .when(warning.is_some() || preview.is_some(), |d| {
                        d.child(
                            div()
                                .flex()
                                .items_center()
                                .gap(px(4.0))
                                .when_some(warning, |row, w| {
                                    row.child(studio_tag(w, p.warning, p.warning_bg, p.warning_border))
                                })
                                .when_some(preview, |row, pr| {
                                    let txt = if pr.tempo > 1.0 {
                                        format!("TTS {:.2}s ({:.2}x)", pr.duration, pr.tempo)
                                    } else {
                                        format!("TTS {:.2}s", pr.duration)
                                    };
                                    row.child(studio_tag(txt, p.success, p.success_bg, p.success_border))
                                }),
                        )
                    }),
            )
            // Col 5: Clean borderless Audio Preview, Rate/Pitch tuning, Row Actions
            .child(
                div()
                    .w(px(90.0))
                    .flex_shrink_0()
                    .flex()
                    .items_center()
                    .justify_end()
                    .gap(px(2.0))
                    .child(with_tooltip(
                        studio_icon_btn_svg(
                            SharedString::from(format!("row-prev-{idx}")),
                            if is_preview_loading {
                                IconName::LoaderCircle
                            } else {
                                IconName::Play
                            },
                            if is_active || is_preview_loading {
                                PillVariant::PrimaryGhost
                            } else {
                                PillVariant::Subtle
                            },
                            self.running
                                || self.retranslating
                                || is_preview_loading
                                || seg.km_text.trim().is_empty(),
                            p,
                        )
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.preview_segment(idx, cx);
                        })),
                        "Preview Khmer TTS (Ctrl+Enter)",
                    ))
                    .child(with_tooltip_str(
                        studio_icon_btn_svg(
                            SharedString::from(format!("row-tune-{idx}")),
                            IconName::SlidersHorizontal,
                            if has_tuning || self.tuning_row_idx == Some(idx) {
                                PillVariant::PrimaryGhost
                            } else {
                                PillVariant::Subtle
                            },
                            self.running,
                            p,
                        )
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.tuning_row_idx = if this.tuning_row_idx == Some(idx) {
                                None
                            } else {
                                Some(idx)
                            };
                            cx.notify();
                        })),
                        if let Some(emo) = emotion {
                            format!("Tune emotion ({}) / speed / pitch", edge_emotion_label(Some(emo)))
                        } else {
                            "Tune line emotion, speed & pitch".to_string()
                        },
                    ))
                    .child(with_tooltip(
                        studio_icon_btn_svg(
                            SharedString::from(format!("row-more-{idx}")),
                            if is_retrans_loading {
                                IconName::LoaderCircle
                            } else {
                                IconName::EllipsisVertical
                            },
                            PillVariant::Subtle,
                            self.running || self.retranslating,
                            p,
                        )
                        .on_click(cx.listener(move |this, ev: &ClickEvent, _, cx| {
                            this.toggle_menu_at(ActiveMenu::RowActions(idx), ev.position(), cx);
                        })),
                        "More line actions",
                    )),
            )
            .into_any_element()
    }

    #[allow(dead_code)]
    pub fn toggle_menu(&mut self, menu: ActiveMenu, cx: &mut Context<Self>) {
        if self.active_menu.as_ref() == Some(&menu) {
            self.close_menu();
        } else {
            self.active_menu = Some(menu);
            self.active_menu_anchor = None;
        }
        cx.notify();
    }
}
