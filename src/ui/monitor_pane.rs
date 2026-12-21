use gpui_kit::assets::IconName;
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;

use crate::backend;
use crate::models::{
    format_elapsed_sec, format_timecode, BlurMode, SubtitlePosition, SubtitleStyle, STAGES,
};
use crate::theme::{color_with_alpha, neutral_overlay, StudioPalette, MONO_FONT_FAMILY};
use crate::ui::widgets::{
    studio_bar, studio_icon_btn, studio_icon_btn_svg, studio_segment_item, studio_svg, studio_tag,
    with_action_tooltip, with_tooltip, PillVariant,
};
use crate::ui::{MonitorMode, PlayPause, StudioApp, TimelineDragKind};

impl StudioApp {
    pub fn render_monitor_pane(
        &self,
        p: &StudioPalette,
        _window: &mut Window,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        let has_video = !self.active_video_path().is_empty();
        let has_finished = !self.finished_video.is_empty();
        let duration = self.video_duration.max(self.waveform_duration).max(0.1);
        let pct = (self.current_time / duration).clamp(0.0, 1.0) as f32;

        div()
            .size_full()
            .flex()
            .flex_col()
            .bg(p.bg_panel)
            .border_1()
            .border_color(p.border)
            .rounded(px(10.0))
            .overflow_hidden()
            // Top bar: Original / Dubbed toggle + Subtitle Overlay + Reveal
            .child(
                div()
                    .h(px(40.0))
                    .px(px(12.0))
                    .flex_shrink_0()
                    .border_b_1()
                    .border_color(p.border)
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap(px(8.0))
                    .child(
                        div()
                            .p(px(2.0))
                            .rounded(px(7.0))
                            .bg(p.bg_segmented)
                            .border_1()
                            .border_color(p.border)
                            .flex()
                            .items_center()
                            .gap(px(2.0))
                            .child(
                                studio_segment_item(
                                    "mon-orig",
                                    "Original",
                                    self.monitor_mode == MonitorMode::Original,
                                    false,
                                    p,
                                )
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.set_monitor_mode(MonitorMode::Original, cx);
                                })),
                            )
                            .child(
                                studio_segment_item(
                                    "mon-dub",
                                    if has_finished { "Dubbed ✓" } else { "Dubbed" },
                                    self.monitor_mode == MonitorMode::Dubbed,
                                    !has_finished,
                                    p,
                                )
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.set_monitor_mode(MonitorMode::Dubbed, cx);
                                })),
                            ),
                    )
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(4.0))
                            .child(with_tooltip(
                                studio_icon_btn_svg(
                                    "mon-sub-overlay",
                                    IconName::Captions,
                                    if self.show_subtitle_overlay {
                                        PillVariant::PrimaryGhost
                                    } else {
                                        PillVariant::Default
                                    },
                                    false,
                                    p,
                                )
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.show_subtitle_overlay = !this.show_subtitle_overlay;
                                    cx.notify();
                                })),
                                if self.show_subtitle_overlay {
                                    "Hide subtitle preview overlay"
                                } else {
                                    "Show subtitle preview overlay"
                                },
                            ))
                            .child(with_tooltip(
                                studio_icon_btn_svg(
                                    "mon-reveal",
                                    IconName::ExternalLink,
                                    PillVariant::Default,
                                    !has_video,
                                    p,
                                )
                                .on_click(cx.listener(|this, _, _, cx| {
                                    let target = this.active_video_path().to_string();
                                    if !target.is_empty() {
                                        if let Err(e) = backend::reveal_in_file_manager(&target) {
                                            this.error_msg = e;
                                            cx.notify();
                                        }
                                    }
                                })),
                                "Reveal video in file manager",
                            )),
                    ),
            )
            // Video Stage with GStreamer RenderImage + Blur Mask + Live Khmer Subtitle Overlay
            .child(self.render_video_stage(p, cx))
            // Transport bar
            .child(
                div()
                    .px(px(10.0))
                    .py(px(6.0))
                    .flex_shrink_0()
                    .border_t_1()
                    .border_color(p.border)
                    .bg(p.bg_elevated)
                    .flex()
                    .flex_col()
                    .gap(px(5.0))
                    // Interactive scrubber track (click & drag)
                    .child(
                        div()
                            .id("mon-scrubber")
                            .h(px(16.0))
                            .w_full()
                            .flex()
                            .items_center()
                            .when(has_video, |d| d.cursor_pointer())
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(|this, ev: &MouseDownEvent, _, cx| {
                                    if this.active_video_path().is_empty() {
                                        return;
                                    }
                                    let b = this.scrubber_bounds;
                                    let w = f32::from(b.size.width).max(1.0);
                                    let rel = ((f32::from(ev.position.x - b.origin.x)) / w)
                                        .clamp(0.0, 1.0) as f64;
                                    let dur = this.video_duration.max(this.waveform_duration).max(0.1);
                                    this.seek_video(rel * dur, cx);
                                    this.timeline_drag = Some(TimelineDragKind::MonitorScrub);
                                }),
                            )
                            .child(
                                div()
                                    .relative()
                                    .w_full()
                                    .child(studio_bar(pct, p.primary, p.border_bright, 4.0))
                                    .when(has_video, |d| {
                                        d.child(
                                            div()
                                                .absolute()
                                                .top(px(-3.5))
                                                .left(relative(pct))
                                                .ml(px(-5.5))
                                                .size(px(11.0))
                                                .rounded(px(999.0))
                                                .bg(p.text_main)
                                                .border_1()
                                                .border_color(p.bg_root),
                                        )
                                    })
                                    .child(
                                        canvas(
                                            {
                                                let entity = cx.entity().downgrade();
                                                move |bounds, _window, cx| {
                                                    if let Some(app) = entity.upgrade() {
                                                        app.update(cx, |this, _| {
                                                            this.scrubber_bounds = bounds;
                                                        });
                                                    }
                                                }
                                            },
                                            |_, _, _, _| {},
                                        )
                                        .absolute()
                                        .inset_0(),
                                    ),
                            ),
                    )
                    // Play / Timecode / Speed / Mute
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .justify_between()
                            .gap(px(6.0))
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .gap(px(6.0))
                                    .child(with_action_tooltip(
                                        studio_icon_btn_svg(
                                            "mon-play-pause",
                                            if self.is_playing {
                                                IconName::Pause
                                            } else {
                                                IconName::Play
                                            },
                                            PillVariant::Default,
                                            !has_video,
                                            p,
                                        )
                                        .on_click(cx.listener(|this, _, _, cx| {
                                            this.toggle_play_pause(cx);
                                        })),
                                        if self.is_playing { "Pause" } else { "Play" },
                                        PlayPause,
                                        Some("Studio"),
                                    ))
                                    .child(
                                        div()
                                            .font_family(MONO_FONT_FAMILY)
                                            .text_size(px(11.0))
                                            .text_color(p.text_muted)
                                            .whitespace_nowrap()
                                            .child(format!(
                                                "{} / {}",
                                                format_timecode(self.current_time),
                                                format_timecode(self.video_duration)
                                            )),
                                    ),
                            )
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .gap(px(4.0))
                                    .child(with_tooltip(
                                        studio_icon_btn(
                                            "mon-rate",
                                            format!("{}x", self.playback_rate),
                                            if (self.playback_rate - 1.0).abs() > 0.01 {
                                                PillVariant::PrimaryGhost
                                            } else {
                                                PillVariant::Default
                                            },
                                            !has_video,
                                            p,
                                        )
                                        .font_family(MONO_FONT_FAMILY)
                                        .on_click(cx.listener(|this, _, _, cx| {
                                            let next = if this.playback_rate < 0.9 {
                                                1.0
                                            } else if this.playback_rate < 1.15 {
                                                1.25
                                            } else if this.playback_rate < 1.4 {
                                                1.5
                                            } else {
                                                0.75
                                            };
                                            this.set_playback_rate(next, cx);
                                        })),
                                        "Cycle playback speed (0.75x – 1.5x)",
                                    ))
                                    .child(with_tooltip(
                                        studio_icon_btn_svg(
                                            "mon-mute",
                                            if self.is_muted {
                                                IconName::VolumeX
                                            } else {
                                                IconName::Volume2
                                            },
                                            if self.is_muted {
                                                PillVariant::DangerGhost
                                            } else {
                                                PillVariant::Default
                                            },
                                            !has_video,
                                            p,
                                        )
                                        .on_click(cx.listener(|this, _, _, cx| {
                                            this.toggle_mute(cx);
                                        })),
                                        if self.is_muted { "Unmute audio" } else { "Mute audio" },
                                    )),
                            ),
                    ),
            )
            // Render QC Card (when finished video exists)
            .when_some(
                self.render_qc
                    .as_ref()
                    .filter(|_| !self.finished_video.is_empty()),
                |d, qc| {
                    let (dot_color, title) = match qc.status.as_str() {
                        "pass" => (p.success, "Render check passed"),
                        "warn" => (p.warning, "Render check: review"),
                        _ => (p.error, "Render check failed"),
                    };
                    let mut qc_box = div()
                        .px(px(10.0))
                        .py(px(6.0))
                        .border_t_1()
                        .border_color(p.border)
                        .bg(p.bg_panel)
                        .flex()
                        .flex_col()
                        .gap(px(4.0))
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .gap(px(6.0))
                                .child(div().size(px(7.0)).rounded(px(999.0)).bg(dot_color))
                                .child(
                                    div()
                                        .text_size(px(11.5))
                                        .font_weight(FontWeight::SEMIBOLD)
                                        .text_color(p.text_main)
                                        .child(title),
                                )
                                .child(
                                    div()
                                        .flex_1()
                                        .min_w_0()
                                        .overflow_hidden()
                                        .text_ellipsis()
                                        .whitespace_nowrap()
                                        .text_size(px(11.0))
                                        .text_color(p.text_muted)
                                        .child(qc.summary.clone()),
                                ),
                        );

                    let issues: Vec<_> =
                        qc.checks.iter().filter(|c| c.status != "pass").collect();
                    if !issues.is_empty() {
                        let mut row = div().flex().flex_wrap().gap(px(4.0));
                        for chk in issues {
                            let (fg, bg, brd) = if chk.status == "warn" {
                                (p.warning, p.warning_bg, p.warning_border)
                            } else {
                                (p.error, p.error_bg, p.error_border)
                            };
                            row = row.child(studio_tag(chk.label.clone(), fg, bg, brd));
                        }
                        qc_box = qc_box.child(row);
                    }
                    d.child(qc_box)
                },
            )
            // 4-Stage Interactive Pipeline Stepper
            .child(self.render_stage_stepper(p, cx))
    }

    fn render_video_stage(
        &self,
        p: &StudioPalette,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let has_video = !self.active_video_path().is_empty();
        if !has_video {
            return div()
                .flex_1()
                .min_h_0()
                .p(px(10.0))
                .bg(p.bg_panel)
                .child(
                    div()
                        .id("empty-video-stage")
                        .size_full()
                        .rounded(px(8.0))
                        .border_1()
                        .border_dashed()
                        .border_color(p.border_bright)
                        .bg(p.bg_elevated)
                        .cursor_pointer()
                        .hover(|s| s.border_color(p.primary).bg(p.primary_bg))
                        .flex()
                        .flex_col()
                        .items_center()
                        .justify_center()
                        .gap(px(6.0))
                        .on_click(cx.listener(|this, _, _, cx| {
                            if !this.running {
                                this.pick_video(cx);
                            }
                        }))
                        .child(
                            div()
                                .size(px(42.0))
                                .rounded(px(12.0))
                                .bg(p.primary_bg)
                                .border_1()
                                .border_color(p.primary_border)
                                .flex()
                                .items_center()
                                .justify_center()
                                .child(studio_svg(IconName::Clapperboard, 20.0).text_color(p.primary)),
                        )
                        .child(
                            div()
                                .text_size(px(13.0))
                                .font_weight(FontWeight::MEDIUM)
                                .text_color(p.text_main)
                                .child("Drop a video here or click to browse"),
                        )
                        .child(
                            div()
                                .text_size(px(11.0))
                                .text_color(p.text_dim)
                                .child("MP4 · MOV · MKV · AVI · WebM · SRT · JSON"),
                        ),
                )
                .into_any_element();
        }

        let overlay_seg = if self.show_subtitle_overlay
            && !(self.monitor_mode == MonitorMode::Dubbed && self.burn_subtitles)
        {
            self.preview_overlay_segment().cloned()
        } else {
            None
        };

        let mut stage = div()
            .id("video-stage")
            .flex_1()
            .min_h_0()
            .bg(p.bg_stage)
            .relative()
            .flex()
            .items_center()
            .justify_center()
            .overflow_hidden()
            .cursor_pointer()
            .on_click(cx.listener(|this, _, _, cx| {
                this.toggle_play_pause(cx);
            }));

        if let Some(frame) = &self.current_frame {
            stage = stage.child(
                img(frame.clone())
                    .size_full()
                    .object_fit(ObjectFit::Contain),
            );
        } else {
            stage = stage.child(
                div()
                    .text_size(px(12.0))
                    .text_color(p.text_dim)
                    .child("Loading video frame…"),
            );
        }

        // WYSIWYG Blur / Solid Mask Overlay
        if self.blur_region.enabled && self.monitor_mode == MonitorMode::Original {
            let r = self.blur_region;
            let mask_bg = match r.mode {
                BlurMode::Blur => neutral_overlay(0.45),
                BlurMode::Solid => neutral_overlay(0.92),
            };
            let badge = match r.mode {
                BlurMode::Blur => format!("BLUR ({})", r.strength),
                BlurMode::Solid => "SOLID MASK".to_string(),
            };
            stage = stage.child(
                div()
                    .absolute()
                    .left(relative(r.x as f32))
                    .top(relative(r.y as f32))
                    .w(relative(r.w as f32))
                    .h(relative(r.h as f32))
                    .bg(mask_bg)
                    .border_1()
                    .border_dashed()
                    .border_color(color_with_alpha(0xfab283, 0.85))
                    .rounded(px(3.0))
                    .child(
                        div()
                            .px(px(4.0))
                            .py(px(1.0))
                            .bg(neutral_overlay(0.75))
                            .text_size(px(9.0))
                            .text_color(rgb(0xfab283))
                            .child(badge),
                    ),
            );
        }

        // Live WYSIWYG Khmer & Dual Subtitle Overlay
        if let Some(seg) = overlay_seg {
            let margin_px = ((self.subtitle_margin_v as f32) * 0.45).clamp(6.0, 64.0);
            let km_font = ((self.subtitle_font_size as f32) * 0.65).clamp(11.0, 26.0);
            let src_font = (km_font * 0.78).max(10.0);

            let mut sub_wrap = div()
                .absolute()
                .left(px(12.0))
                .right(px(12.0))
                .flex()
                .flex_col()
                .items_center()
                .gap(px(3.0));
            sub_wrap = match self.subtitle_position {
                SubtitlePosition::Top => sub_wrap.top(px(margin_px)),
                SubtitlePosition::Bottom => sub_wrap.bottom(px(margin_px)),
            };

            if !seg.km_text.trim().is_empty() {
                let km_pill = match self.subtitle_style {
                    SubtitleStyle::Capcut => div()
                        .px(px(8.0))
                        .py(px(2.0))
                        .rounded(px(4.0))
                        .bg(neutral_overlay(0.35))
                        .text_size(px(km_font))
                        .font_weight(FontWeight::BOLD)
                        .text_color(rgb(0xffe04c))
                        .text_center()
                        .child(seg.km_text.clone()),
                    SubtitleStyle::Karaoke => div()
                        .px(px(10.0))
                        .py(px(3.0))
                        .rounded(px(7.0))
                        .bg(neutral_overlay(0.80))
                        .border_1()
                        .border_color(color_with_alpha(0xffe347, 0.45))
                        .text_size(px(km_font))
                        .font_weight(FontWeight::BOLD)
                        .text_color(rgb(0xffe347))
                        .text_center()
                        .child(seg.km_text.clone()),
                    SubtitleStyle::Classic => {
                        let bg = if self.burn_subtitles && !self.subtitle_box {
                            neutral_overlay(0.42)
                        } else {
                            neutral_overlay(0.82)
                        };
                        div()
                            .px(px(9.0))
                            .py(px(3.0))
                            .rounded(px(5.0))
                            .bg(bg)
                            .border_1()
                            .border_color(color_with_alpha(0xffffff, 0.14))
                            .text_size(px(km_font))
                            .font_weight(FontWeight::MEDIUM)
                            .text_color(rgb(0xffffff))
                            .text_center()
                            .child(seg.km_text.clone())
                    }
                };
                sub_wrap = sub_wrap.child(km_pill);
            }

            if self.dual_subtitles && !seg.source_text.trim().is_empty() {
                sub_wrap = sub_wrap.child(
                    div()
                        .px(px(7.0))
                        .py(px(2.0))
                        .rounded(px(4.0))
                        .bg(neutral_overlay(0.70))
                        .text_size(px(src_font))
                        .text_color(rgb(0xe5e7eb))
                        .text_center()
                        .child(seg.source_text.clone()),
                );
            }

            stage = stage.child(sub_wrap);
        }

        stage.into_any_element()
    }

    fn render_stage_stepper(
        &self,
        p: &StudioPalette,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        let metrics = self.script_metrics();
        let speakers_len = metrics.speakers.len();
        let translated_count = metrics.translated_count;

        let mut grid = div()
            .px(px(8.0))
            .py(px(7.0))
            .flex_shrink_0()
            .border_t_1()
            .border_color(p.border)
            .bg(p.bg_panel)
            .grid()
            .grid_cols(4)
            .gap(px(5.0));

        for s in STAGES {
            let is_error = !self.error_msg.is_empty()
                && !self.running
                && ((s.step == 2 && self.can_retry_translate) || self.current_step == s.step);
            let is_done = !is_error
                && (!self.finished_video.is_empty()
                    || self.current_step > s.step
                    || (self.current_step == s.step
                        && !self.running
                        && s.step == 2
                        && !self.segments.is_empty()));
            let is_active =
                (self.current_step == s.step && self.running) || (s.step == 2 && self.retranslating);

            let meta = if is_active {
                self.live_stage_detail
                    .clone()
                    .unwrap_or_else(|| format!("{}…", format_elapsed_sec(self.run_elapsed_sec)))
            } else if is_error {
                if s.step == 2 && self.can_retry_translate {
                    "Retry".to_string()
                } else {
                    "Failed".to_string()
                }
            } else {
                match s.step {
                    1 => {
                        if !self.segments.is_empty() {
                            format!("{} lines", self.segments.len())
                        } else if !self.video_path.is_empty() {
                            "Transcribe".to_string()
                        } else {
                            "Open video".to_string()
                        }
                    }
                    2 => {
                        if !self.segments.is_empty() {
                            format!("{}/{} km", translated_count, self.segments.len())
                        } else {
                            "Translate".to_string()
                        }
                    }
                    3 => {
                        if !self.finished_video.is_empty() {
                            format!("{speakers_len} voice ✓")
                        } else if !self.segments.is_empty() {
                            format!("{speakers_len} voice")
                        } else {
                            "Khmer TTS".to_string()
                        }
                    }
                    _ => {
                        if !self.finished_video.is_empty() {
                            "Dubbed ✓".to_string()
                        } else if !self.segments.is_empty() {
                            "Export".to_string()
                        } else {
                            "Render".to_string()
                        }
                    }
                }
            };

            let (border, bg, fg, badge_bg, badge_fg) = if is_error {
                (p.error_border, p.error_bg, p.error, p.error, rgb(0xffffff).into())
            } else if is_active {
                (p.primary, p.primary_bg, p.primary, p.primary, p.primary_fg)
            } else if is_done {
                (p.success_border, p.success_bg, p.success, p.success, rgb(0x0a0a0a).into())
            } else {
                (p.border, p.bg_elevated, p.text_dim, p.border, p.text_muted)
            };

            let badge_content: AnyElement = if is_error {
                studio_svg(IconName::TriangleAlert, 9.5)
                    .text_color(badge_fg)
                    .into_any_element()
            } else if is_active {
                studio_svg(IconName::RefreshCw, 9.5)
                    .text_color(badge_fg)
                    .into_any_element()
            } else if is_done {
                studio_svg(IconName::Check, 10.0)
                    .text_color(badge_fg)
                    .into_any_element()
            } else {
                div()
                    .font_family(MONO_FONT_FAMILY)
                    .child(s.step.to_string())
                    .into_any_element()
            };

            let title = match s.step {
                1 => "Transcribe",
                3 => "Voice",
                _ => s.name,
            };

            let step_num = s.step;
            grid = grid.child(
                div()
                    .id(SharedString::from(format!("stage-pill-{step_num}")))
                    .cursor_pointer()
                    .px(px(6.0))
                    .py(px(5.0))
                    .rounded(px(7.0))
                    .border_1()
                    .border_color(border)
                    .bg(bg)
                    .hover(|st| st.border_color(p.border_bright))
                    .flex()
                    .flex_col()
                    .gap(px(2.0))
                    .min_w_0()
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.handle_stage_pill_click(step_num, cx);
                    }))
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(4.0))
                            .min_w_0()
                            .child(
                                div()
                                    .size(px(15.0))
                                    .rounded(px(999.0))
                                    .bg(badge_bg)
                                    .text_color(badge_fg)
                                    .text_size(px(9.5))
                                    .font_weight(FontWeight::BOLD)
                                    .flex()
                                    .items_center()
                                    .justify_center()
                                    .flex_shrink_0()
                                    .child(badge_content),
                            )
                            .child(
                                div()
                                    .text_size(px(11.0))
                                    .font_weight(FontWeight::MEDIUM)
                                    .text_color(fg)
                                    .overflow_hidden()
                                    .text_ellipsis()
                                    .whitespace_nowrap()
                                    .child(title),
                            ),
                    )
                    .child(
                        div()
                            .pl(px(19.0))
                            .text_size(px(9.5))
                            .text_color(p.text_dim)
                            .overflow_hidden()
                            .text_ellipsis()
                            .whitespace_nowrap()
                            .child(meta),
                    ),
            );
        }

        grid
    }

    fn handle_stage_pill_click(&mut self, step: u32, cx: &mut Context<Self>) {
        if self.running || self.retranslating {
            return;
        }
        match step {
            1 => {
                if self.video_path.trim().is_empty() {
                    self.pick_video(cx);
                } else {
                    self.run_pipeline("prepare", cx);
                }
            }
            2 => {
                if self.can_retry_translate {
                    self.run_pipeline("prepare", cx);
                } else if !self.segments.is_empty() && !self.translated_json_path.is_empty() {
                    self.retranslate(None, None, cx);
                }
            }
            3 => {
                if !self.segments.is_empty() {
                    self.show_speaker_bar = true;
                    cx.notify();
                }
            }
            4 => {
                if !self.finished_video.is_empty() {
                    self.set_monitor_mode(MonitorMode::Dubbed, cx);
                } else if !self.segments.is_empty() && !self.video_path.trim().is_empty() {
                    self.run_pipeline("render", cx);
                }
            }
            _ => {}
        }
    }
}
