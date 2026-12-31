use gpui_kit::assets::IconName;
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;

use crate::assets::STUDIO_LOGO_MARK_PATH;
use crate::models::{format_elapsed_sec, get_base_name, ThemeMode};
use crate::theme::{StudioPalette, StudioTokens, MONO_FONT_FAMILY};
use crate::ui::widgets::{
    menu_row_icon, studio_btn_icon, studio_icon_btn_svg, studio_select, studio_tag, toolbar_sep,
    with_tooltip, PillVariant,
};
use crate::ui::{ActiveMenu, SettingsTab, StudioApp};

impl StudioApp {
    pub fn render_header(
        &self,
        p: &StudioPalette,
        _window: &mut Window,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        let active_ep = self
            .batch_queue
            .iter()
            .position(|i| i.video_path == self.video_path);

        let file_subtitle = if !self.video_path.is_empty() {
            get_base_name(&self.video_path)
        } else if !self.translated_json_path.is_empty() {
            get_base_name(&self.translated_json_path)
        } else {
            "No video loaded".to_string()
        };

        let is_busy = self.running || self.retranslating || self.batch_running;
        let has_err = !self.error_msg.is_empty() && !is_busy;
        let (pill_fg, pill_bg, pill_border) = if is_busy {
            (p.primary, p.primary_bg, p.primary_border)
        } else if has_err {
            (p.error, p.error_bg, p.error_border)
        } else {
            (p.success, p.success_bg, p.success_border)
        };

        let pill_elapsed: Option<String> =
            if (self.running && self.current_step > 0) || self.retranslating || self.batch_running {
                Some(format_elapsed_sec(self.run_elapsed_sec))
            } else {
                None
            };
        let pill_text = if self.batch_running {
            if let Some(ref detail) = self.live_stage_detail {
                format!("M{} · {} — {detail}", self.current_step.max(1), self.status_label)
            } else {
                format!("M{} · {}", self.current_step.max(1), self.status_label)
            }
        } else if self.running && self.current_step > 0 {
            format!(
                "M{} · {}",
                self.current_step,
                self.live_stage_detail
                    .as_deref()
                    .unwrap_or(&self.status_label),
            )
        } else if self.retranslating {
            self.live_stage_detail
                .clone()
                .unwrap_or_else(|| self.status_label.clone())
        } else if has_err {
            "Error — view logs".to_string()
        } else {
            self.status_label.clone()
        };

        let has_video = !self.video_path.trim().is_empty();
        let has_segments = !self.segments.is_empty();
        let missing_deps = self.missing_deps();

        div()
            .h(px(StudioTokens::HEADER_H))
            .flex_shrink_0()
            .px(px(12.0))
            .bg(p.bg_elevated)
            .border_b_1()
            .border_color(p.border)
            .flex()
            .items_center()
            .justify_between()
            .gap(px(12.0))
            // Left: Adobe-style App Mark + Workspace Title + File + Status Indicator
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(8.0))
                    .min_w_0()
                    .child(
                        div()
                            .size(px(24.0))
                            .rounded(px(StudioTokens::RADIUS_SM))
                            .bg(p.primary_bg)
                            .border_1()
                            .border_color(p.primary_border)
                            .flex_shrink_0()
                            .flex()
                            .items_center()
                            .justify_center()
                            .child(
                                svg()
                                    .path(STUDIO_LOGO_MARK_PATH)
                                    .size(px(16.0))
                                    .text_color(p.primary),
                            ),
                    )
                    .child(
                        div()
                            .text_size(px(12.5))
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_color(p.text_main)
                            .whitespace_nowrap()
                            .child("Khmer Dub Studio"),
                    )
                    .child(toolbar_sep(p))
                    .child(
                        div()
                            .max_w(px(210.0))
                            .overflow_hidden()
                            .text_ellipsis()
                            .whitespace_nowrap()
                            .font_family(MONO_FONT_FAMILY)
                            .text_size(px(11.0))
                            .text_color(p.text_muted)
                            .child(file_subtitle),
                    )
                    .child(with_tooltip(
                        div()
                            .id("hdr-status-pill")
                            .cursor_pointer()
                            .h(px(22.0))
                            .px(px(8.0))
                            .max_w(px(320.0))
                            .rounded(px(StudioTokens::RADIUS_SM))
                            .border_1()
                            .border_color(if is_busy || has_err {
                                pill_border
                            } else {
                                gpui_kit::transparent_black()
                            })
                            .bg(if is_busy || has_err {
                                pill_bg
                            } else {
                                p.bg_panel
                            })
                            .text_color(if is_busy || has_err {
                                pill_fg
                            } else {
                                p.text_muted
                            })
                            .text_size(px(11.0))
                            .font_weight(FontWeight::MEDIUM)
                            .overflow_hidden()
                            .flex()
                            .items_center()
                            .gap(px(6.0))
                            .hover(|s| s.bg(p.bg_hover))
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.show_logs_drawer = !this.show_logs_drawer;
                                cx.notify();
                            }))
                            .child(
                                div()
                                    .size(px(6.0))
                                    .rounded(px(999.0))
                                    .bg(pill_fg)
                                    .flex_shrink_0(),
                            )
                            .child(
                                div()
                                    .min_w_0()
                                    .overflow_hidden()
                                    .text_ellipsis()
                                    .whitespace_nowrap()
                                    .child(pill_text),
                            )
                            .when_some(pill_elapsed, |d, elapsed| {
                                d.child(
                                    div()
                                        .flex_shrink_0()
                                        .font_family(MONO_FONT_FAMILY)
                                        .text_size(px(10.5))
                                        .opacity(0.85)
                                        .child(elapsed),
                                )
                            }),
                        "Toggle live pipeline logs",
                    ))
                    .when_some(active_ep, |d, ep_idx| {
                        d.child(
                            div()
                                .id("hdr-ep-tag")
                                .cursor_pointer()
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.show_batch_drawer = true;
                                    cx.notify();
                                }))
                                .child(studio_tag(
                                    format!("Ep {}/{}", ep_idx + 1, self.batch_queue.len()),
                                    p.cyan,
                                    p.cyan_bg,
                                    p.info_border,
                                )),
                        )
                    }),
            )
            // Right: Clean Adobe Action Toolbar
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(3.0))
                    .flex_shrink_0()
                    .child(with_tooltip(
                        studio_btn_icon(
                            "hdr-open-video",
                            IconName::FolderOpen,
                            if has_video { "Change Video" } else { "Open Video" },
                            if has_video {
                                PillVariant::Subtle
                            } else {
                                PillVariant::Primary
                            },
                            self.running,
                            p,
                        )
                        .on_click(cx.listener(|this, _, _, cx| {
                            if !this.running {
                                this.pick_video(cx);
                            }
                        })),
                        "Open a source video (or drag & drop anywhere)",
                    ))
                    .child(with_tooltip(
                        studio_select(
                            "hdr-project-menu",
                            "Project",
                            self.active_menu == Some(ActiveMenu::Project),
                            self.running,
                            p,
                        )
                        .on_click(cx.listener(|this, ev: &ClickEvent, _, cx| {
                            if !this.running {
                                this.toggle_menu_at(ActiveMenu::Project, ev.position(), cx);
                            }
                        })),
                        "Import/export projects, JSON scripts, subtitles & recent sessions",
                    ))
                    .child(with_tooltip(
                        studio_btn_icon(
                            "hdr-batch-btn",
                            if self.batch_running {
                                IconName::LoaderCircle
                            } else {
                                IconName::Layers
                            },
                            if self.batch_queue.is_empty() {
                                "Batch".to_string()
                            } else if self.batch_running {
                                let done = self
                                    .batch_queue
                                    .iter()
                                    .filter(|i| {
                                        matches!(
                                            i.status,
                                            crate::models::BatchItemStatus::Done
                                                | crate::models::BatchItemStatus::Skipped
                                        )
                                    })
                                    .count();
                                format!("Batch {done}/{}", self.batch_queue.len())
                            } else {
                                format!("Batch ({})", self.batch_queue.len())
                            },
                            if self.show_batch_drawer || self.batch_running {
                                PillVariant::PrimaryGhost
                            } else {
                                PillVariant::Subtle
                            },
                            false,
                            p,
                        )
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.show_batch_drawer = !this.show_batch_drawer;
                            cx.notify();
                        })),
                        "Batch dub multiple videos in a queue",
                    ))
                    .child(with_tooltip(
                        studio_btn_icon(
                            "hdr-logs-btn",
                            IconName::Terminal,
                            if (self.running || self.batch_running) && !self.show_logs_drawer {
                                "Logs •"
                            } else {
                                "Logs"
                            },
                            if self.show_logs_drawer {
                                PillVariant::PrimaryGhost
                            } else {
                                PillVariant::Subtle
                            },
                            false,
                            p,
                        )
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.show_logs_drawer = !this.show_logs_drawer;
                            cx.notify();
                        })),
                        "Show Python & FFmpeg console output",
                    ))
                    .child(toolbar_sep(p))
                    .child(with_tooltip(
                        studio_icon_btn_svg(
                            "hdr-theme-toggle",
                            if self.theme == ThemeMode::Dark {
                                IconName::Sun
                            } else {
                                IconName::Moon
                            },
                            PillVariant::Subtle,
                            false,
                            p,
                        )
                        .on_click(cx.listener(|this, _, window, cx| {
                            this.toggle_theme(window, cx);
                        })),
                        if self.theme == ThemeMode::Dark {
                            "Switch to Light Theme"
                        } else {
                            "Switch to Dark Theme"
                        },
                    ))
                    .child(with_tooltip(
                        studio_icon_btn_svg(
                            "hdr-settings-btn",
                            IconName::Settings,
                            if missing_deps {
                                PillVariant::DangerGhost
                            } else if self.show_settings_modal {
                                PillVariant::PrimaryGhost
                            } else {
                                PillVariant::Subtle
                            },
                            false,
                            p,
                        )
                        .on_click(cx.listener(|this, _, window, cx| {
                            this.settings_tab = SettingsTab::General;
                            this.sync_cloud_asr_inputs(window, cx);
                            this.sync_llm_inputs(window, cx);
                            this.show_settings_modal = true;
                            cx.notify();
                        })),
                        if missing_deps {
                            "Settings (runtime dependencies need attention)"
                        } else {
                            "Studio Settings (Paths, ASR, LLM, Runtime)"
                        },
                    ))
                    .when(
                        self.update_info.as_ref().is_some_and(|u| u.update_available),
                        |d| {
                            let ver = self
                                .update_info
                                .as_ref()
                                .map(|u| u.latest_version.clone())
                                .unwrap_or_default();
                            let (icon, label, variant) = if self.update_ready_exe.is_some() {
                                (
                                    IconName::RefreshCw,
                                    format!("Restart v{ver}"),
                                    PillVariant::SuccessGhost,
                                )
                            } else if self.installing_update {
                                let pct = self
                                    .update_progress
                                    .as_ref()
                                    .map(|pr| pr.percent.round().clamp(0.0, 100.0) as u32)
                                    .unwrap_or(0);
                                (
                                    IconName::LoaderCircle,
                                    format!("Updating {pct}%"),
                                    PillVariant::PrimaryGhost,
                                )
                            } else {
                                (
                                    IconName::Download,
                                    format!("Update v{ver}"),
                                    PillVariant::PrimaryGhost,
                                )
                            };
                            d.child(
                                studio_btn_icon(
                                    "hdr-update-btn",
                                    icon,
                                    label,
                                    variant,
                                    false,
                                    p,
                                )
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.show_update_modal = true;
                                    cx.notify();
                                })),
                            )
                        },
                    )
                    .when(has_video, |d| {
                        let has_khmer = self
                            .segments
                            .iter()
                            .any(|s| !s.km_text.trim().is_empty());
                        let cta_busy = self.running || self.retranslating;
                        let (cta_icon, cta_label) = if self.running {
                            (IconName::LoaderCircle, "Working…")
                        } else if self.retranslating {
                            (IconName::LoaderCircle, "Translating…")
                        } else if !has_segments {
                            (IconName::Sparkles, "Transcribe")
                        } else if !has_khmer {
                            (IconName::Languages, "Translate")
                        } else {
                            (IconName::Download, "Export Dub")
                        };
                        d.child(toolbar_sep(p)).child(
                            studio_btn_icon(
                                "hdr-primary-cta",
                                cta_icon,
                                cta_label,
                                PillVariant::Primary,
                                cta_busy,
                                p,
                            )
                            .on_click(cx.listener(move |this, _, _, cx| {
                                if this.running || this.retranslating {
                                    return;
                                }
                                if this.segments.is_empty() {
                                    this.run_pipeline("transcribe", cx);
                                } else if !this
                                    .segments
                                    .iter()
                                    .any(|s| !s.km_text.trim().is_empty())
                                {
                                    this.retranslate(None, None, cx);
                                } else {
                                    this.run_pipeline("render", cx);
                                }
                            })),
                        )
                    }),
            )
    }

    pub fn render_banners(
        &self,
        p: &StudioPalette,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        let mut container = div().flex().flex_col();

        if self.missing_deps() {
            if let Some(env) = &self.env_status {
                let mut msg = String::from("Runtime check: ");
                if !env.pipeline_ok {
                    msg.push_str("pipeline/run_all.py missing. ");
                }
                if !env.python_ok {
                    msg.push_str(&format!(
                        "Python dependencies missing for '{}'. ",
                        env.python_path
                    ));
                }
                if !env.ffmpeg_ok {
                    msg.push_str("FFmpeg not found on PATH.");
                }
                container = container.child(
                    div()
                        .px(px(16.0))
                        .py(px(6.0))
                        .bg(p.warning_bg)
                        .border_b_1()
                        .border_color(p.warning_border)
                        .flex()
                        .items_center()
                        .justify_between()
                        .gap(px(10.0))
                        .child(
                            div()
                                .text_size(px(12.0))
                                .text_color(p.warning)
                                .child(msg),
                        )
                        .child(
                            studio_btn_icon(
                                "banner-setup-wizard",
                                if self.setup_installing.is_some() {
                                    IconName::LoaderCircle
                                } else {
                                    IconName::Download
                                },
                                if self.setup_installing.is_some() {
                                    "View Download…"
                                } else {
                                    "Download Runtime"
                                },
                                PillVariant::PrimaryGhost,
                                false,
                                p,
                            )
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.show_setup_wizard = true;
                                cx.notify();
                            })),
                        ),
                );
            }
        }

        if !self.error_msg.is_empty() {
            container = container.child(
                div()
                    .px(px(16.0))
                    .py(px(6.0))
                    .bg(p.error_bg)
                    .border_b_1()
                    .border_color(p.error_border)
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap(px(10.0))
                    .child(
                        div()
                            .flex_1()
                            .min_w_0()
                            .text_size(px(12.0))
                            .text_color(p.error)
                            .child(self.error_msg.clone()),
                    )
                    .child(with_tooltip(
                        studio_icon_btn_svg(
                            "banner-dismiss-err",
                            IconName::X,
                            PillVariant::DangerGhost,
                            false,
                            p,
                        )
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.error_msg.clear();
                            cx.notify();
                        })),
                        "Dismiss error",
                    )),
            );
        }

        container
    }

    pub fn render_project_menu_card(
        &self,
        p: &StudioPalette,
        cx: &mut Context<Self>,
    ) -> Div {
        let mut card = div()
            .w(px(260.0))
            .bg(p.bg_panel)
            .border_1()
            .border_color(p.border_bright)
            .rounded(px(8.0))
            .p(px(6.0))
            .shadow_lg()
            .flex()
            .flex_col()
            .gap(px(2.0));

        card = card
            .child(
                menu_row_icon("pm-load-json", Some(IconName::FileText), "Load translated JSON…", false, self.running, false, p)
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.close_menu();
                        this.pick_translated_json(cx);
                    })),
            )
            .child(
                menu_row_icon(
                    "pm-import-sub",
                    Some(IconName::Captions),
                    "Import subtitle (.srt/.vtt)…",
                    false,
                    self.running || self.importing_subs,
                    false,
                    p,
                )
                .on_click(cx.listener(|this, _, _, cx| {
                    this.close_menu();
                    this.pick_import_subtitle(cx);
                })),
            )
            .child(
                menu_row_icon("pm-batch", Some(IconName::Layers), "Batch / folder import…", false, false, false, p).on_click(
                    cx.listener(|this, _, _, cx| {
                        this.close_menu();
                        this.show_batch_drawer = true;
                        cx.notify();
                    }),
                ),
            )
            .child(div().h(px(1.0)).my(px(4.0)).bg(p.border))
            .child(
                menu_row_icon(
                    "pm-export-proj",
                    Some(IconName::Upload),
                    "Export Project (.kdub.json)",
                    false,
                    self.running || self.segments.is_empty(),
                    false,
                    p,
                )
                .on_click(cx.listener(|this, _, _, cx| {
                    this.close_menu();
                    this.export_project_file(cx);
                })),
            )
            .child(
                menu_row_icon("pm-import-proj", Some(IconName::FolderInput), "Import Project (.kdub.json)", false, self.running, false, p)
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.close_menu();
                        this.import_project_file(cx);
                    })),
            )
            .child(div().h(px(1.0)).my(px(4.0)).bg(p.border))
            .child(
                menu_row_icon(
                    "pm-new",
                    Some(IconName::Trash),
                    "New workspace",
                    false,
                    self.running || (self.video_path.is_empty() && self.translated_json_path.is_empty()),
                    true,
                    p,
                )
                .on_click(cx.listener(|this, _, _, cx| {
                    this.close_menu();
                    this.clear_session(cx);
                })),
            );

        if !self.recent_sessions.is_empty() {
            card = card.child(div().h(px(1.0)).my(px(4.0)).bg(p.border)).child(
                div()
                    .px(px(8.0))
                    .py(px(3.0))
                    .text_size(px(10.5))
                    .text_color(p.text_dim)
                    .font_weight(FontWeight::SEMIBOLD)
                    .child("RECENT PROJECTS"),
            );
            for (idx, sess) in self.recent_sessions.iter().take(5).enumerate() {
                let s_clone = sess.clone();
                let is_done = !sess.finished_video.is_empty();
                card = card.child(
                    menu_row_icon(
                        SharedString::from(format!("pm-recent-{idx}")),
                        Some(if is_done { IconName::CircleCheck } else { IconName::Film }),
                        sess.name.clone(),
                        false,
                        self.running,
                        false,
                        p,
                    )
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.close_menu();
                        this.apply_session(s_clone.clone(), cx);
                    })),
                );
            }
        }

        card
    }
}
