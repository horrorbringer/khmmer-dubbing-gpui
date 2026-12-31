use gpui_kit::assets::IconName;
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;

use crate::backend;
use crate::models::{
    blur_region_corners_px, blur_region_handles_px, blur_region_opposite_anchor_px,
    blur_region_shape_points_px, compute_video_content_rect, format_timecode_padded,
    point_in_blur_region, wrap_khmer_subtitle_line, BlurMode, BlurRegion, BlurShape,
    DualSubtitleOrder, SubtitleAlign, SubtitleAnimation, SubtitlePosition, SubtitleStyle,
    SPEAKER_SUBTITLE_COLORS,
};
use crate::theme::{
    color_with_alpha, neutral_overlay, StudioPalette, StudioTokens, MONO_FONT_FAMILY,
};
use crate::ui::widgets::{
    panel_tab_btn, studio_bar, studio_btn_icon, studio_icon_btn, studio_icon_btn_svg, studio_svg,
    studio_tag, with_action_tooltip, with_tooltip, PillVariant,
};
use crate::ui::{MonitorMode, PlayPause, SeekBack, SeekForward, StudioApp, TimelineDragKind};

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
            .rounded(px(StudioTokens::RADIUS_LG))
            .overflow_hidden()
            // Top bar: Adobe Panel Tabs (Original | Dubbed) + Subtitle Overlay + Reveal
            .child(
                div()
                    .h(px(StudioTokens::BAR_H))
                    .px(px(8.0))
                    .flex_shrink_0()
                    .bg(p.bg_elevated)
                    .border_b_1()
                    .border_color(p.border)
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap(px(8.0))
                    .child(
                        div()
                            .h_full()
                            .flex()
                            .items_center()
                            .gap(px(2.0))
                            .child(
                                panel_tab_btn(
                                    "mon-orig",
                                    "Original",
                                    self.monitor_mode == MonitorMode::Original,
                                    false,
                                    false,
                                    p,
                                )
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.set_monitor_mode(MonitorMode::Original, cx);
                                })),
                            )
                            .child(
                                panel_tab_btn(
                                    "mon-dub",
                                    "Dubbed",
                                    self.monitor_mode == MonitorMode::Dubbed,
                                    !has_finished,
                                    has_finished,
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
                            .when(self.video_natural_size.0 > 0 && self.video_natural_size.1 > 0, |d| {
                                d.child(
                                    div()
                                        .px(px(4.0))
                                        .font_family(MONO_FONT_FAMILY)
                                        .text_size(px(10.0))
                                        .text_color(p.text_dim)
                                        .whitespace_nowrap()
                                        .child(format!(
                                            "{}×{}",
                                            self.video_natural_size.0, self.video_natural_size.1
                                        )),
                                )
                            })
                            .when(has_video, |d| {
                                let enabled_blurs =
                                    self.blur_regions.iter().filter(|r| r.enabled).count();
                                let blur_label = if enabled_blurs > 0 {
                                    format!("Blur ({enabled_blurs})")
                                } else {
                                    "Blur".to_string()
                                };
                                d.child(with_tooltip(
                                    studio_btn_icon(
                                        "mon-add-blur",
                                        IconName::Plus,
                                        blur_label,
                                        if enabled_blurs > 0 {
                                            PillVariant::PrimaryGhost
                                        } else {
                                            PillVariant::Subtle
                                        },
                                        self.running,
                                        p,
                                    )
                                    .h(px(23.0))
                                    .px(px(7.0))
                                    .text_size(px(10.5))
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        if !this.running {
                                            this.insert_blur_region(None, cx);
                                        }
                                    })),
                                    "Insert draggable, resizable, rotatable blur mask on video",
                                ))
                                .child(with_tooltip(
                                    studio_icon_btn_svg(
                                        "mon-draw-blur",
                                        IconName::Crosshair,
                                        if self.blur_draw_mode {
                                            PillVariant::Primary
                                        } else {
                                            PillVariant::Subtle
                                        },
                                        self.running,
                                        p,
                                    )
                                    .h(px(23.0))
                                    .min_w(px(23.0))
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        if !this.running {
                                            this.blur_draw_mode = !this.blur_draw_mode;
                                            if this.blur_draw_mode
                                                && this.monitor_mode != MonitorMode::Original
                                            {
                                                this.set_monitor_mode(MonitorMode::Original, cx);
                                            }
                                            if this.blur_draw_mode {
                                                this.tools_tab = crate::ui::ToolsTab::Video;
                                            }
                                            cx.notify();
                                        }
                                    })),
                                    if self.blur_draw_mode {
                                        "Cancel blur draw mode (Esc)"
                                    } else {
                                        "Draw blur box directly on video (click & drag)"
                                    },
                                ))
                            })
                            .child(with_tooltip(
                                studio_icon_btn_svg(
                                    "mon-sub-overlay",
                                    IconName::Captions,
                                    if self.show_subtitle_overlay {
                                        PillVariant::PrimaryGhost
                                    } else {
                                        PillVariant::Subtle
                                    },
                                    false,
                                    p,
                                )
                                .h(px(23.0))
                                .min_w(px(23.0))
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
                                    "mon-safe-zones",
                                    IconName::Square,
                                    if self.show_safe_zones {
                                        PillVariant::PrimaryGhost
                                    } else {
                                        PillVariant::Subtle
                                    },
                                    !has_video,
                                    p,
                                )
                                .h(px(23.0))
                                .min_w(px(23.0))
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.show_safe_zones = !this.show_safe_zones;
                                    cx.notify();
                                })),
                                if self.show_safe_zones {
                                    "Hide safe-zone & TikTok/Reels guides"
                                } else {
                                    "Show safe-zone & TikTok/Reels guides"
                                },
                            ))
                            .child(with_tooltip(
                                studio_icon_btn_svg(
                                    "mon-reveal",
                                    IconName::ExternalLink,
                                    PillVariant::Subtle,
                                    !has_video,
                                    p,
                                )
                                .h(px(23.0))
                                .min_w(px(23.0))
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
            // Transport bar (Premiere-style monitor transport deck)
            .child(
                div()
                    .px(px(12.0))
                    .py(px(7.0))
                    .flex_shrink_0()
                    .border_t_1()
                    .border_color(p.border)
                    .bg(p.bg_panel)
                    .flex()
                    .flex_col()
                    .gap(px(6.0))
                    // Interactive scrubber track (click & drag, inset so thumb never clips)
                    .child(
                        div()
                            .id("mon-scrubber")
                            .h(px(16.0))
                            .w_full()
                            .px(px(5.0))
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
                                    .child(studio_bar(pct, p.primary, p.border_bright, 3.5))
                                    .when(has_video, |d| {
                                        d.child(
                                            div()
                                                .absolute()
                                                .top(px(-3.75))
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
                    // Transport controls: Timecode | Rewind / Play / Forward | Speed & Mute
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .justify_between()
                            .gap(px(6.0))
                            .child(
                                div()
                                    .w(px(136.0))
                                    .min_w(px(136.0))
                                    .max_w(px(136.0))
                                    .flex_shrink_0()
                                    .overflow_hidden()
                                    .flex()
                                    .items_center()
                                    .gap(px(4.0))
                                    .child(
                                        div()
                                            .w(px(58.0))
                                            .min_w(px(58.0))
                                            .max_w(px(58.0))
                                            .flex_shrink_0()
                                            .overflow_hidden()
                                            .flex()
                                            .justify_end()
                                            .font_family(MONO_FONT_FAMILY)
                                            .text_size(px(11.0))
                                            .font_weight(FontWeight::SEMIBOLD)
                                            .text_color(p.primary)
                                            .whitespace_nowrap()
                                            .child(format_timecode_padded(self.current_time)),
                                    )
                                    .child(
                                        div()
                                            .w(px(72.0))
                                            .min_w(px(72.0))
                                            .max_w(px(72.0))
                                            .flex_shrink_0()
                                            .overflow_hidden()
                                            .font_family(MONO_FONT_FAMILY)
                                            .text_size(px(10.5))
                                            .text_color(p.text_dim)
                                            .whitespace_nowrap()
                                            .child(format!("/ {}", format_timecode_padded(self.video_duration))),
                                    ),
                            )
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .gap(px(2.0))
                                    .child(with_action_tooltip(
                                        studio_icon_btn_svg(
                                            "mon-seek-back",
                                            IconName::Rewind,
                                            PillVariant::Subtle,
                                            !has_video,
                                            p,
                                        )
                                        .h(px(24.0))
                                        .min_w(px(24.0))
                                        .on_click(cx.listener(|this, _, _, cx| {
                                            let target = (this.current_time - 2.0).max(0.0);
                                            this.seek_video(target, cx);
                                        })),
                                        "Step back 2s",
                                        SeekBack,
                                        Some("Studio"),
                                    ))
                                    .child(with_action_tooltip(
                                        studio_icon_btn_svg(
                                            "mon-play-pause",
                                            if self.is_playing {
                                                IconName::Pause
                                            } else {
                                                IconName::Play
                                            },
                                            if self.is_playing {
                                                PillVariant::PrimaryGhost
                                            } else {
                                                PillVariant::Default
                                            },
                                            !has_video,
                                            p,
                                        )
                                        .h(px(25.0))
                                        .min_w(px(28.0))
                                        .on_click(cx.listener(|this, _, _, cx| {
                                            this.toggle_play_pause(cx);
                                        })),
                                        if self.is_playing { "Pause" } else { "Play" },
                                        PlayPause,
                                        Some("Studio"),
                                    ))
                                    .child(with_action_tooltip(
                                        studio_icon_btn_svg(
                                            "mon-seek-fwd",
                                            IconName::FastForward,
                                            PillVariant::Subtle,
                                            !has_video,
                                            p,
                                        )
                                        .h(px(24.0))
                                        .min_w(px(24.0))
                                        .on_click(cx.listener(|this, _, _, cx| {
                                            let dur = this.video_duration.max(this.waveform_duration).max(0.1);
                                            let target = (this.current_time + 2.0).min(dur);
                                            this.seek_video(target, cx);
                                        })),
                                        "Step forward 2s",
                                        SeekForward,
                                        Some("Studio"),
                                    )),
                            )
                            .child(
                                div()
                                    .w(px(72.0))
                                    .flex_shrink_0()
                                    .flex()
                                    .items_center()
                                    .justify_end()
                                    .gap(px(3.0))
                                    .child(with_tooltip(
                                        studio_icon_btn(
                                            "mon-rate",
                                            format!("{}x", self.playback_rate),
                                            if (self.playback_rate - 1.0).abs() > 0.01 {
                                                PillVariant::PrimaryGhost
                                            } else {
                                                PillVariant::Subtle
                                            },
                                            !has_video,
                                            p,
                                        )
                                        .min_w(px(36.0))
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
                                                PillVariant::Subtle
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
            self.preview_overlay_segment().cloned().or_else(|| {
                if self.tools_tab == crate::ui::ToolsTab::Subtitles && self.burn_subtitles {
                    Some(crate::models::Segment {
                        start: 0.0,
                        end: 2.0,
                        speaker: "SPEAKER_00".into(),
                        source_text: "Sample caption preview".into(),
                        km_text: "សួស្តី! នេះជាឧទាហរណ៍អក្សររត់ខ្មែរ".into(),
                        voice: None,
                        rate: None,
                        pitch: None,
                        emotion: None,
                        style: None,
                    })
                } else {
                    None
                }
            })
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
            .when(self.blur_draw_mode && self.monitor_mode == MonitorMode::Original, |d| {
                d.cursor_crosshair()
            })
            .when(!(self.blur_draw_mode && self.monitor_mode == MonitorMode::Original), |d| {
                d.cursor_pointer()
            })
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(|this, ev: &MouseDownEvent, _, cx| {
                    if this.monitor_mode != MonitorMode::Original || this.running {
                        this.toggle_play_pause(cx);
                        return;
                    }
                    let mx = f32::from(ev.position.x);
                    let my = f32::from(ev.position.y);
                    let (vx, vy, vw, vh) = this.video_content_rect();
                    let stage_top = f32::from(this.video_stage_bounds.origin.y);

                    // 1. Draw mode: click-and-drag directly on video to create a new blur mask
                    if this.blur_draw_mode && vw > 1.0 && vh > 1.0 {
                        let nx = ((mx - vx) / vw).clamp(0.0, 1.0) as f64;
                        let ny = ((my - vy) / vh).clamp(0.0, 1.0) as f64;
                        let region = BlurRegion::from_rect(nx, ny, 0.01, 0.01);
                        this.blur_regions.push(region);
                        let idx = this.blur_regions.len() - 1;
                        this.selected_blur_idx = Some(idx);
                        this.tools_tab = crate::ui::ToolsTab::Video;
                        this.timeline_drag = Some(TimelineDragKind::BlurDraw {
                            idx,
                            origin_norm: (nx, ny),
                        });
                        cx.notify();
                        return;
                    }

                    // 2. Selected mask transform handles (Rotate knob, then 8 Resize handles)
                    if let Some(sel_idx) = this.selected_blur_idx {
                        if let Some(sel_region) =
                            this.blur_regions.get(sel_idx).copied().filter(|r| r.enabled)
                        {
                            let (handles, _stem, rot_knob) =
                                blur_region_handles_px(&sel_region, vx, vy, vw, vh, stage_top);

                            // Check rotate knob first (generous 14px radius; double-click resets to 0°)
                            let rdx = mx - rot_knob.0;
                            let rdy = my - rot_knob.1;
                            if rdx * rdx + rdy * rdy <= 14.0 * 14.0 {
                                if ev.click_count >= 2 {
                                    if let Some(m) = this.blur_regions.get_mut(sel_idx) {
                                        m.angle = 0.0;
                                    }
                                    cx.notify();
                                    return;
                                }
                                let (cx_n, cy_n) = sel_region.center();
                                let center_px = (vx + (cx_n as f32) * vw, vy + (cy_n as f32) * vh);
                                let start_mouse_rad =
                                    ((my - center_px.1) as f64).atan2((mx - center_px.0) as f64);
                                this.timeline_drag = Some(TimelineDragKind::BlurRotate {
                                    idx: sel_idx,
                                    center_px,
                                    start_mouse_rad,
                                    initial_angle: sel_region.angle,
                                });
                                cx.notify();
                                return;
                            }

                            // Check corner handles first, then edge handles (11px hit radius)
                            let mut hit_handle = None;
                            let mut best_dist_sq = 11.5_f32 * 11.5_f32;
                            for &(h, hx, hy) in handles.iter().filter(|(h, _, _)| h.is_corner()) {
                                let d2 = (mx - hx).powi(2) + (my - hy).powi(2);
                                if d2 <= best_dist_sq {
                                    best_dist_sq = d2;
                                    hit_handle = Some(h);
                                }
                            }
                            if hit_handle.is_none() {
                                for &(h, hx, hy) in
                                    handles.iter().filter(|(h, _, _)| !h.is_corner())
                                {
                                    let d2 = (mx - hx).powi(2) + (my - hy).powi(2);
                                    if d2 <= best_dist_sq {
                                        best_dist_sq = d2;
                                        hit_handle = Some(h);
                                    }
                                }
                            }
                            if let Some(handle) = hit_handle {
                                let anchor_px = blur_region_opposite_anchor_px(
                                    &sel_region,
                                    handle,
                                    vx,
                                    vy,
                                    vw,
                                    vh,
                                );
                                this.timeline_drag = Some(TimelineDragKind::BlurResize {
                                    idx: sel_idx,
                                    handle,
                                    anchor_px,
                                    initial: sel_region,
                                });
                                cx.notify();
                                return;
                            }
                        }
                    }

                    // 3. Hit-test inside any enabled blur mask (topmost first) -> select & drag move
                    let now_t = this.current_time;
                    for idx in (0..this.blur_regions.len()).rev() {
                        let r = this.blur_regions[idx];
                        let visible = r.is_active_at(now_t) || this.selected_blur_idx == Some(idx);
                        if r.enabled && visible && point_in_blur_region(mx, my, &r, vx, vy, vw, vh) {
                            this.selected_blur_idx = Some(idx);
                            this.tools_tab = crate::ui::ToolsTab::Video;
                            this.timeline_drag = Some(TimelineDragKind::BlurMove {
                                idx,
                                origin_x: mx,
                                origin_y: my,
                                initial_x: r.x,
                                initial_y: r.y,
                            });
                            cx.notify();
                            return;
                        }
                    }

                    // 4. Clicked empty video area: deselect active mask or toggle play/pause
                    if this.selected_blur_idx.is_some() {
                        this.selected_blur_idx = None;
                        cx.notify();
                    } else {
                        this.toggle_play_pause(cx);
                    }
                }),
            );

        if let Some(frame) = self.display_video_frame() {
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

        // Live Interactive & Draggable WYSIWYG Subtitle Overlay (aligned to exact video content rect!)
        if let Some(seg) = overlay_seg {
            let sx = f32::from(self.video_stage_bounds.origin.x);
            let sy = f32::from(self.video_stage_bounds.origin.y);
            let sw = f32::from(self.video_stage_bounds.size.width);
            let sh = f32::from(self.video_stage_bounds.size.height);
            let (vx, vy, vw, vh) = if sw > 20.0 && sh > 20.0 {
                compute_video_content_rect(
                    sx,
                    sy,
                    sw,
                    sh,
                    self.video_natural_size.0,
                    self.video_natural_size.1,
                )
            } else {
                (0.0, 0.0, 640.0, 360.0)
            };
            let local_vx = (vx - sx).max(0.0);
            let local_vy = (vy - sy).max(0.0);

            let cfg = &self.subtitle_config;
            // Exact 1:1 WYSIWYG em-size ratio (font_size / 420.0 of video height) matching libass burn-in
            let km_font = ((self.subtitle_font_size as f32) * (vh / 420.0))
                .clamp(6.0, (vh * 0.28).max(24.0));
            let src_font = (km_font * (cfg.source_scale as f32)).max(6.0);
            let margin_px = ((self.subtitle_margin_v as f32) * (vh / 720.0)).clamp(4.0, vh * 0.45);

            // Resolve speaker color when per_speaker_colors is active
            let spk_color_u32 = if cfg.per_speaker_colors {
                let mut seen: Vec<&str> = Vec::new();
                for s in &self.segments {
                    if !seen.contains(&s.speaker.as_str()) {
                        seen.push(s.speaker.as_str());
                    }
                }
                let spk_idx = seen
                    .iter()
                    .position(|&s| s == seg.speaker.as_str())
                    .unwrap_or(0);
                Some(SPEAKER_SUBTITLE_COLORS[spk_idx % SPEAKER_SUBTITLE_COLORS.len()])
            } else {
                None
            };

            let primary_text_u32 = if let Some(sc) = spk_color_u32 {
                sc
            } else if cfg.animation == SubtitleAnimation::Karaoke
                || matches!(self.subtitle_style, SubtitleStyle::Capcut | SubtitleStyle::Karaoke)
            {
                cfg.highlight_color.0
            } else {
                cfg.text_color.0
            };

            let effective_box = self.subtitle_box || cfg.box_opacity >= 0.04;
            let box_alpha = if effective_box {
                if cfg.box_opacity >= 0.04 {
                    cfg.box_opacity as f32
                } else {
                    0.72
                }
            } else {
                0.0
            };
            let bg_col = if box_alpha > 0.02 {
                color_with_alpha(cfg.box_color.0, box_alpha)
            } else if cfg.outline_width > 0 || cfg.shadow_depth > 0 {
                // Soft readability halo matching ASS outline/shadow when box is off
                color_with_alpha(cfg.outline_color.0, 0.34)
            } else {
                transparent_black()
            };
            let border_col = if self.subtitle_style == SubtitleStyle::Neon {
                color_with_alpha(cfg.outline_color.0, 0.85)
            } else if box_alpha > 0.02 {
                color_with_alpha(cfg.outline_color.0, 0.35)
            } else if cfg.outline_width >= 2 {
                color_with_alpha(cfg.outline_color.0, 0.50)
            } else {
                transparent_black()
            };

            let km_display = if cfg.max_chars_per_line > 0 {
                wrap_khmer_subtitle_line(&seg.km_text, cfg.max_chars_per_line as usize)
            } else {
                seg.km_text.trim().to_string()
            };
            let src_display = seg.source_text.trim().to_string();

            let align_text = |el: Div| -> Div {
                match cfg.align {
                    SubtitleAlign::Left => el.text_left(),
                    SubtitleAlign::Center => el.text_center(),
                    SubtitleAlign::Right => el.text_right(),
                }
            };

            let make_km_pill = |text: String| -> Div {
                let mut pill = align_text(
                    div()
                        .px(px(if effective_box { 10.0 } else { 7.0 }))
                        .py(px(if effective_box { 4.0 } else { 2.0 }))
                        .rounded(px(if self.subtitle_style == SubtitleStyle::Karaoke {
                            8.0
                        } else {
                            5.0
                        }))
                        .bg(bg_col)
                        .border_1()
                        .border_color(border_col)
                        .font_family(cfg.font_name.clone())
                        .text_size(px(km_font))
                        .font_weight(if cfg.bold {
                            FontWeight::BOLD
                        } else {
                            FontWeight::MEDIUM
                        })
                        .text_color(rgb(primary_text_u32)),
                );
                if cfg.italic {
                    pill = pill.italic();
                }
                pill.child(text)
            };

            let make_src_pill = |text: String| -> Div {
                align_text(
                    div()
                        .px(px(7.0))
                        .py(px(2.0))
                        .rounded(px(4.0))
                        .bg(if box_alpha > 0.02 {
                            color_with_alpha(cfg.box_color.0, (box_alpha * 0.85).max(0.45))
                        } else {
                            neutral_overlay(0.62)
                        })
                        .font_family(cfg.font_name.clone())
                        .text_size(px(src_font))
                        .text_color(rgb(0xe5e7eb)),
                )
                .child(text)
            };

            let is_dragging_sub = matches!(
                self.timeline_drag,
                Some(TimelineDragKind::SubtitleMove { .. })
            );

            let mut sub_box = div()
                .id("mon-sub-drag")
                .flex()
                .flex_col()
                .map(|d| match cfg.align {
                    SubtitleAlign::Left => d.items_start(),
                    SubtitleAlign::Center => d.items_center(),
                    SubtitleAlign::Right => d.items_end(),
                })
                .gap(px(3.0))
                .max_w(px((vw * 0.90).max(120.0)))
                .when(
                    !self.running && !self.blur_draw_mode && self.selected_blur_idx.is_none(),
                    |d| d.cursor_grab(),
                )
                .when(is_dragging_sub, |d| {
                    d.rounded(px(6.0))
                        .border_1()
                        .border_dashed()
                        .border_color(rgb(0xffe04c))
                        .p(px(2.0))
                })
                .on_mouse_down(
                    MouseButton::Left,
                    cx.listener(|this, ev: &MouseDownEvent, _, cx| {
                        if this.running
                            || this.blur_draw_mode
                            || this.selected_blur_idx.is_some()
                        {
                            return;
                        }
                        cx.stop_propagation();
                        if ev.click_count >= 2 {
                            // Double-click subtitle to snap horizontally to center
                            this.subtitle_config.custom_x = 0.5;
                            cx.notify();
                            return;
                        }
                        let init_x = match this.subtitle_position {
                            SubtitlePosition::Custom => this.subtitle_config.custom_x,
                            _ => match this.subtitle_config.align {
                                SubtitleAlign::Left => 0.22,
                                SubtitleAlign::Center => 0.5,
                                SubtitleAlign::Right => 0.78,
                            },
                        };
                        let init_y = match this.subtitle_position {
                            SubtitlePosition::Custom => this.subtitle_config.custom_y,
                            SubtitlePosition::Top => 0.14,
                            SubtitlePosition::Middle => 0.50,
                            SubtitlePosition::Bottom => 0.86,
                        };
                        this.subtitle_position = SubtitlePosition::Custom;
                        this.subtitle_config.custom_x = init_x;
                        this.subtitle_config.custom_y = init_y;
                        this.timeline_drag = Some(TimelineDragKind::SubtitleMove {
                            origin_x: f32::from(ev.position.x),
                            origin_y: f32::from(ev.position.y),
                            initial_x: init_x,
                            initial_y: init_y,
                        });
                        cx.notify();
                    }),
                );

            let has_km = !km_display.is_empty();
            let has_src = self.dual_subtitles && !src_display.is_empty() && src_display != km_display;
            if has_src && cfg.dual_order == DualSubtitleOrder::SrcTop {
                sub_box = sub_box.child(make_src_pill(src_display));
                if has_km {
                    sub_box = sub_box.child(make_km_pill(km_display));
                }
            } else {
                if has_km {
                    sub_box = sub_box.child(make_km_pill(km_display));
                }
                if has_src {
                    sub_box = sub_box.child(make_src_pill(src_display));
                }
            }

            if is_dragging_sub {
                sub_box = sub_box.child(
                    div()
                        .px(px(6.0))
                        .py(px(1.5))
                        .rounded(px(4.0))
                        .bg(neutral_overlay(0.84))
                        .font_family(MONO_FONT_FAMILY)
                        .text_size(px(9.5))
                        .text_color(rgb(0xffe04c))
                        .child(format!(
                            "X {:.0}% · Y {:.0}% (double-click: center)",
                            cfg.custom_x * 100.0,
                            cfg.custom_y * 100.0
                        )),
                );
            }

            // Position wrapper inside the exact video content rectangle
            let positioned = match self.subtitle_position {
                SubtitlePosition::Top => div()
                    .absolute()
                    .left(px(local_vx + 10.0))
                    .w(px((vw - 20.0).max(80.0)))
                    .top(px(local_vy + margin_px))
                    .flex()
                    .map(|d| match cfg.align {
                        SubtitleAlign::Left => d.justify_start(),
                        SubtitleAlign::Center => d.justify_center(),
                        SubtitleAlign::Right => d.justify_end(),
                    })
                    .child(sub_box),
                SubtitlePosition::Middle => div()
                    .absolute()
                    .left(px(local_vx + 10.0))
                    .w(px((vw - 20.0).max(80.0)))
                    .top(px(local_vy + vh * 0.44))
                    .flex()
                    .map(|d| match cfg.align {
                        SubtitleAlign::Left => d.justify_start(),
                        SubtitleAlign::Center => d.justify_center(),
                        SubtitleAlign::Right => d.justify_end(),
                    })
                    .child(sub_box),
                SubtitlePosition::Bottom => div()
                    .absolute()
                    .left(px(local_vx + 10.0))
                    .w(px((vw - 20.0).max(80.0)))
                    .bottom(px((sh - (local_vy + vh)).max(0.0) + margin_px))
                    .flex()
                    .map(|d| match cfg.align {
                        SubtitleAlign::Left => d.justify_start(),
                        SubtitleAlign::Center => d.justify_center(),
                        SubtitleAlign::Right => d.justify_end(),
                    })
                    .child(sub_box),
                SubtitlePosition::Custom => {
                    let est_w = (vw * 0.65).clamp(120.0, vw * 0.90);
                    let target_cx = local_vx + (cfg.custom_x as f32) * vw;
                    let left_px = (target_cx - est_w * 0.5).clamp(
                        local_vx + 4.0,
                        (local_vx + vw - est_w - 4.0).max(local_vx + 4.0),
                    );
                    let top_px = (local_vy + (cfg.custom_y as f32) * vh - km_font * 0.85)
                        .clamp(local_vy + 4.0, (local_vy + vh - 28.0).max(local_vy + 4.0));
                    div()
                        .absolute()
                        .left(px(left_px))
                        .w(px(est_w))
                        .top(px(top_px))
                        .flex()
                        .map(|d| match cfg.align {
                            SubtitleAlign::Left => d.justify_start(),
                            SubtitleAlign::Center => d.justify_center(),
                            SubtitleAlign::Right => d.justify_end(),
                        })
                        .child(sub_box)
                }
            };

            stage = stage.child(positioned);
        }

        // Interactive GPU Blur / Cover Masks Canvas + Safe-Zone Guides + Stage Bounds Measurer
        let show_masks = self.monitor_mode == MonitorMode::Original;
        let blur_regions_snap = self.blur_regions.clone();
        let selected_blur_idx = self.selected_blur_idx;
        let nat_size = self.video_natural_size;
        let center_snap = self.blur_center_snap;
        let sub_center_snap = self.subtitle_center_snap;
        let show_safe_zones = self.show_safe_zones;
        let draw_mode_active = self.blur_draw_mode;
        let current_t = self.current_time;
        let primary_color = p.primary;

        stage = stage.child(
            canvas(
                {
                    let entity = cx.entity().downgrade();
                    move |bounds, _window, cx| {
                        if let Some(app) = entity.upgrade() {
                            app.update(cx, |this, _| {
                                this.video_stage_bounds = bounds;
                            });
                        }
                    }
                },
                move |bounds, _, window, _cx| {
                    let sx = f32::from(bounds.origin.x);
                    let sy = f32::from(bounds.origin.y);
                    let sw = f32::from(bounds.size.width);
                    let sh = f32::from(bounds.size.height);
                    let (vx, vy, vw, vh) =
                        compute_video_content_rect(sx, sy, sw, sh, nat_size.0, nat_size.1);

                    // Safe-zone guide overlay (16:9 action/title safe + 9:16 TikTok/Reels button zones)
                    if show_safe_zones && vw > 16.0 && vh > 16.0 {
                        let mut action_pb = PathBuilder::stroke(px(1.0))
                            .dash_array(&[px(5.0), px(4.0)]);
                        action_pb.add_polygon(
                            &[
                                point(px(vx + vw * 0.05), px(vy + vh * 0.05)),
                                point(px(vx + vw * 0.95), px(vy + vh * 0.05)),
                                point(px(vx + vw * 0.95), px(vy + vh * 0.95)),
                                point(px(vx + vw * 0.05), px(vy + vh * 0.95)),
                            ],
                            true,
                        );
                        if let Ok(path) = action_pb.build() {
                            window.paint_path(path, color_with_alpha(0x38bdf8, 0.50));
                        }

                        let mut title_pb = PathBuilder::stroke(px(1.0))
                            .dash_array(&[px(4.0), px(4.0)]);
                        title_pb.add_polygon(
                            &[
                                point(px(vx + vw * 0.10), px(vy + vh * 0.10)),
                                point(px(vx + vw * 0.90), px(vy + vh * 0.10)),
                                point(px(vx + vw * 0.90), px(vy + vh * 0.88)),
                                point(px(vx + vw * 0.10), px(vy + vh * 0.88)),
                            ],
                            true,
                        );
                        if let Ok(path) = title_pb.build() {
                            window.paint_path(path, color_with_alpha(0xfacc15, 0.55));
                        }

                        // Portrait / vertical video TikTok & Reels UI exclusion zones
                        if vh > vw * 1.1 {
                            let mut reels_bot = PathBuilder::fill();
                            reels_bot.add_polygon(
                                &[
                                    point(px(vx), px(vy + vh * 0.78)),
                                    point(px(vx + vw), px(vy + vh * 0.78)),
                                    point(px(vx + vw), px(vy + vh)),
                                    point(px(vx), px(vy + vh)),
                                ],
                                true,
                            );
                            if let Ok(path) = reels_bot.build() {
                                window.paint_path(path, color_with_alpha(0xf87171, 0.14));
                            }
                            let mut reels_right = PathBuilder::fill();
                            reels_right.add_polygon(
                                &[
                                    point(px(vx + vw * 0.85), px(vy + vh * 0.45)),
                                    point(px(vx + vw), px(vy + vh * 0.45)),
                                    point(px(vx + vw), px(vy + vh * 0.78)),
                                    point(px(vx + vw * 0.85), px(vy + vh * 0.78)),
                                ],
                                true,
                            );
                            if let Ok(path) = reels_right.build() {
                                window.paint_path(path, color_with_alpha(0xf87171, 0.14));
                            }
                        }
                    }

                    // Subtitle horizontal center snap guide while dragging subtitle on video
                    if sub_center_snap && vw > 4.0 && vh > 4.0 {
                        let cx_line = vx + vw * 0.5;
                        let mut pb = PathBuilder::stroke(px(1.2))
                            .dash_array(&[px(4.0), px(3.0)]);
                        pb.move_to(point(px(cx_line), px(vy)));
                        pb.line_to(point(px(cx_line), px(vy + vh)));
                        if let Ok(path) = pb.build() {
                            window.paint_path(path, color_with_alpha(0xffe04c, 0.90));
                        }
                    }

                    if !show_masks {
                        return;
                    }

                    // Draw subtle Cobalt video frame border while Draw Mode is active
                    if draw_mode_active && vw > 4.0 && vh > 4.0 {
                        let mut frame_path = PathBuilder::stroke(px(1.5))
                            .dash_array(&[px(6.0), px(4.0)]);
                        frame_path.add_polygon(
                            &[
                                point(px(vx + 1.0), px(vy + 1.0)),
                                point(px(vx + vw - 1.0), px(vy + 1.0)),
                                point(px(vx + vw - 1.0), px(vy + vh - 1.0)),
                                point(px(vx + 1.0), px(vy + vh - 1.0)),
                            ],
                            true,
                        );
                        if let Ok(path) = frame_path.build() {
                            window.paint_path(path, color_with_alpha(0x3b82f6, 0.75));
                        }
                    }

                    // Center alignment snap guide hairlines while dragging
                    if center_snap.0 && vw > 4.0 && vh > 4.0 {
                        let cx_line = vx + vw * 0.5;
                        let mut pb = PathBuilder::stroke(px(1.0)).dash_array(&[px(4.0), px(3.0)]);
                        pb.move_to(point(px(cx_line), px(vy)));
                        pb.line_to(point(px(cx_line), px(vy + vh)));
                        if let Ok(path) = pb.build() {
                            window.paint_path(path, color_with_alpha(0x38bdf8, 0.90));
                        }
                    }
                    if center_snap.1 && vw > 4.0 && vh > 4.0 {
                        let cy_line = vy + vh * 0.5;
                        let mut pb = PathBuilder::stroke(px(1.0)).dash_array(&[px(4.0), px(3.0)]);
                        pb.move_to(point(px(vx), px(cy_line)));
                        pb.line_to(point(px(vx + vw), px(cy_line)));
                        if let Ok(path) = pb.build() {
                            window.paint_path(path, color_with_alpha(0x38bdf8, 0.90));
                        }
                    }

                    // Paint each enabled blur mask (unselected first, selected last so gizmo stays on top)
                    let mut draw_order: Vec<usize> = (0..blur_regions_snap.len())
                        .filter(|&i| blur_regions_snap[i].enabled && Some(i) != selected_blur_idx)
                        .collect();
                    if let Some(si) = selected_blur_idx {
                        if blur_regions_snap.get(si).map(|r| r.enabled).unwrap_or(false) {
                            draw_order.push(si);
                        }
                    }

                    for idx in draw_order {
                        let r = blur_regions_snap[idx];
                        let is_selected = Some(idx) == selected_blur_idx;
                        let in_time = r.is_active_at(current_t);
                        if !in_time && !is_selected {
                            continue;
                        }

                        let shape_pts_raw = blur_region_shape_points_px(&r, vx, vy, vw, vh, 0.0);
                        let shape_pts: Vec<Point<Pixels>> = shape_pts_raw
                            .iter()
                            .map(|&(px_x, px_y)| point(px(px_x), px(px_y)))
                            .collect();
                        let corners = blur_region_corners_px(&r, vx, vy, vw, vh);
                        let rect_pts = [
                            point(px(corners[0].0), px(corners[0].1)),
                            point(px(corners[1].0), px(corners[1].1)),
                            point(px(corners[2].0), px(corners[2].1)),
                            point(px(corners[3].0), px(corners[3].1)),
                        ];

                        // The video pixels underneath already render the real live blur/mosaic/box/solid/feather/opacity!
                        // Draw only clean Adobe/CapCut selection outline & transform gizmo (zero stripes or fake tint).
                        if is_selected && r.invert {
                            let mut inv_frame = PathBuilder::stroke(px(1.5))
                                .dash_array(&[px(6.0), px(4.0)]);
                            inv_frame.add_polygon(
                                &[
                                    point(px(vx + 1.5), px(vy + 1.5)),
                                    point(px(vx + vw - 1.5), px(vy + 1.5)),
                                    point(px(vx + vw - 1.5), px(vy + vh - 1.5)),
                                    point(px(vx + 1.5), px(vy + vh - 1.5)),
                                ],
                                true,
                            );
                            if let Ok(path) = inv_frame.build() {
                                window.paint_path(path, color_with_alpha(0x38bdf8, 0.65));
                            }
                        }

                        // Outer subtle contrast halo + crisp shape outline
                        let mut halo_pb =
                            PathBuilder::stroke(px(if is_selected { 2.8 } else { 1.8 }));
                        halo_pb.add_polygon(&shape_pts, true);
                        if let Ok(path) = halo_pb.build() {
                            window.paint_path(
                                path,
                                color_with_alpha(0x000000, if is_selected { 0.50 } else { 0.30 }),
                            );
                        }

                        let mut border_pb = if is_selected && in_time {
                            PathBuilder::stroke(px(1.6))
                        } else {
                            PathBuilder::stroke(px(1.15)).dash_array(&[px(5.0), px(4.0)])
                        };
                        border_pb.add_polygon(&shape_pts, true);
                        if let Ok(path) = border_pb.build() {
                            let border_col = if is_selected {
                                if in_time {
                                    primary_color
                                } else {
                                    color_with_alpha(0x94a3b8, 0.85)
                                }
                            } else {
                                color_with_alpha(0xffffff, 0.52)
                            };
                            window.paint_path(path, border_col);
                        }

                        // 4. Selected transform gizmo: subtle bounding box (for non-rect) + rotation knob + 8 handles
                        if is_selected {
                            if r.shape != BlurShape::Rect {
                                let mut bbox_pb = PathBuilder::stroke(px(1.0))
                                    .dash_array(&[px(3.0), px(3.0)]);
                                bbox_pb.add_polygon(&rect_pts, true);
                                if let Ok(path) = bbox_pb.build() {
                                    window.paint_path(path, color_with_alpha(0x60a5fa, 0.65));
                                }
                            }

                            let (handles, stem_base, rot_knob) =
                                blur_region_handles_px(&r, vx, vy, vw, vh, sy);

                            // Rotation stem line
                            let mut stem_shadow = PathBuilder::stroke(px(3.0));
                            stem_shadow.move_to(point(px(stem_base.0), px(stem_base.1)));
                            stem_shadow.line_to(point(px(rot_knob.0), px(rot_knob.1)));
                            if let Ok(path) = stem_shadow.build() {
                                window.paint_path(path, color_with_alpha(0x000000, 0.5));
                            }
                            let mut stem_pb = PathBuilder::stroke(px(1.5));
                            stem_pb.move_to(point(px(stem_base.0), px(stem_base.1)));
                            stem_pb.line_to(point(px(rot_knob.0), px(rot_knob.1)));
                            if let Ok(path) = stem_pb.build() {
                                window.paint_path(path, primary_color);
                            }

                            // Rotation knob
                            let r_rad = 6.5_f32;
                            window.paint_quad(PaintQuad {
                                bounds: Bounds::new(
                                    point(px(rot_knob.0 - r_rad), px(rot_knob.1 - r_rad)),
                                    size(px(r_rad * 2.0), px(r_rad * 2.0)),
                                ),
                                corner_radii: Corners::all(px(999.0)),
                                background: primary_color.into(),
                                border_widths: Edges::all(px(1.75)),
                                border_color: rgb(0xffffff).into(),
                                border_style: BorderStyle::Solid,
                            });
                            window.paint_quad(PaintQuad {
                                bounds: Bounds::new(
                                    point(px(rot_knob.0 - 1.5), px(rot_knob.1 - 1.5)),
                                    size(px(3.0), px(3.0)),
                                ),
                                corner_radii: Corners::all(px(999.0)),
                                background: rgb(0xffffff).into(),
                                border_widths: Edges::all(px(0.0)),
                                border_color: transparent_black(),
                                border_style: BorderStyle::Solid,
                            });

                            // 8 Resize handles
                            for (h, hx, hy) in handles {
                                let (half, radius, bw) = if h.is_corner() {
                                    (4.5_f32, 2.0_f32, 1.75_f32)
                                } else {
                                    (3.75_f32, 999.0_f32, 1.5_f32)
                                };
                                window.paint_quad(PaintQuad {
                                    bounds: Bounds::new(
                                        point(px(hx - half), px(hy - half)),
                                        size(px(half * 2.0), px(half * 2.0)),
                                    ),
                                    corner_radii: Corners::all(px(radius)),
                                    background: rgb(0xffffff).into(),
                                    border_widths: Edges::all(px(bw)),
                                    border_color: primary_color.into(),
                                    border_style: BorderStyle::Solid,
                                });
                            }
                        }
                    }
                },
            )
            .absolute()
            .inset_0(),
        );

        // Live floating HUD pill near the selected blur mask
        if show_masks {
            if let Some(sel_idx) = self.selected_blur_idx {
                if let Some(r) = self.blur_regions.get(sel_idx).copied().filter(|r| r.enabled) {
                    let sx = f32::from(self.video_stage_bounds.origin.x);
                    let sy = f32::from(self.video_stage_bounds.origin.y);
                    let sw = f32::from(self.video_stage_bounds.size.width);
                    let sh = f32::from(self.video_stage_bounds.size.height);
                    if sw > 20.0 && sh > 20.0 {
                        let (vx, vy, vw, vh) =
                            compute_video_content_rect(sx, sy, sw, sh, nat_size.0, nat_size.1);
                        let corners = blur_region_corners_px(&r, vx, vy, vw, vh);
                        let min_x = corners.iter().map(|c| c.0).fold(f32::INFINITY, f32::min);
                        let max_y = corners.iter().map(|c| c.1).fold(f32::NEG_INFINITY, f32::max);
                        let min_y = corners.iter().map(|c| c.1).fold(f32::INFINITY, f32::min);

                        let local_x = (min_x - sx).clamp(6.0, (sw - 190.0).max(6.0));
                        let prefer_below = max_y - sy + 8.0;
                        let local_y = if prefer_below + 22.0 < sh {
                            prefer_below
                        } else {
                            (min_y - sy - 26.0).clamp(6.0, (sh - 24.0).max(6.0))
                        };

                        let hud_text = match &self.timeline_drag {
                            Some(TimelineDragKind::BlurRotate { .. }) => {
                                format!("{:+.1}°  (Shift: 15° snap)", r.angle)
                            }
                            Some(TimelineDragKind::BlurOpacitySlider { .. }) => {
                                format!("OPACITY {}%", (r.opacity * 100.0).round() as u32)
                            }
                            Some(TimelineDragKind::BlurFeatherSlider { .. }) => {
                                if r.feather == 0 {
                                    "FEATHER Hard".to_string()
                                } else {
                                    format!("FEATHER {} px", r.feather)
                                }
                            }
                            Some(TimelineDragKind::BlurStrengthSlider { .. }) => {
                                format!("{} {} px", r.mode.short_badge(), r.strength)
                            }
                            Some(TimelineDragKind::BlurResize { .. })
                            | Some(TimelineDragKind::BlurDraw { .. }) => {
                                if nat_size.0 > 0 && nat_size.1 > 0 {
                                    let pw = (r.w * nat_size.0 as f64).round() as u32;
                                    let ph = (r.h * nat_size.1 as f64).round() as u32;
                                    format!(
                                        "{:.0}% × {:.0}%  ({}×{}px)",
                                        r.w * 100.0,
                                        r.h * 100.0,
                                        pw,
                                        ph
                                    )
                                } else {
                                    format!("{:.0}% × {:.0}%", r.w * 100.0, r.h * 100.0)
                                }
                            }
                            _ => {
                                let mut parts = vec![format!("#{}", sel_idx + 1)];
                                match r.mode {
                                    BlurMode::Solid => parts.push("SOLID".to_string()),
                                    other => {
                                        parts.push(format!("{} {}", other.short_badge(), r.strength))
                                    }
                                }
                                let op_i = (r.opacity * 100.0).round() as u32;
                                if op_i < 100 {
                                    parts.push(format!("{op_i}%"));
                                }
                                if r.angle.abs() >= 0.05 {
                                    parts.push(format!("{:+.1}°", r.angle));
                                }
                                if r.invert {
                                    parts.push("INV".to_string());
                                }
                                if !r.is_active_at(current_t) {
                                    parts.push("OUTSIDE TIME".to_string());
                                }
                                parts.join(" · ")
                            }
                        };

                        stage = stage.child(
                            div()
                                .absolute()
                                .left(px(local_x))
                                .top(px(local_y))
                                .px(px(7.0))
                                .py(px(2.0))
                                .rounded(px(5.0))
                                .bg(neutral_overlay(0.84))
                                .border_1()
                                .border_color(color_with_alpha(0x3b82f6, 0.70))
                                .font_family(MONO_FONT_FAMILY)
                                .text_size(px(10.0))
                                .font_weight(FontWeight::MEDIUM)
                                .text_color(rgb(0xf8fafc))
                                .whitespace_nowrap()
                                .child(hud_text),
                        );
                    }
                }
            }

            // Draw-mode helper banner at top center of video stage
            if self.blur_draw_mode {
                stage = stage.child(
                    div()
                        .absolute()
                        .top(px(8.0))
                        .left(px(0.0))
                        .right(px(0.0))
                        .flex()
                        .justify_center()
                        .child(
                            div()
                                .px(px(10.0))
                                .py(px(4.0))
                                .rounded(px(999.0))
                                .bg(neutral_overlay(0.84))
                                .border_1()
                                .border_color(p.primary)
                                .flex()
                                .items_center()
                                .gap(px(6.0))
                                .child(
                                    studio_svg(IconName::Crosshair, 12.0).text_color(p.primary),
                                )
                                .child(
                                    div()
                                        .text_size(px(10.5))
                                        .font_weight(FontWeight::MEDIUM)
                                        .text_color(rgb(0xf8fafc))
                                        .child("Drag on video to draw blur · Shift: square · Esc: cancel"),
                                ),
                        ),
                );
            }
        }

        stage.into_any_element()
    }
}
