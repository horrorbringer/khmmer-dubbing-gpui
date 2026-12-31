use gpui_kit::assets::IconName;
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;

use crate::backend;
use crate::models::{
    blur_region_corners_px, blur_region_handles_px, blur_region_opposite_anchor_px,
    blur_region_shape_points_px, compute_video_content_rect, format_timecode_padded,
    point_in_blur_region, BlurMode, BlurRegion, BlurShape, SubtitlePosition, SubtitleStyle,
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

        // Live WYSIWYG Khmer & Dual Subtitle Overlay (below blur transform gizmo)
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

        // Interactive GPU Blur / Cover Masks Canvas + Stage Bounds Measurer
        let show_masks = self.monitor_mode == MonitorMode::Original;
        let blur_regions_snap = self.blur_regions.clone();
        let selected_blur_idx = self.selected_blur_idx;
        let nat_size = self.video_natural_size;
        let center_snap = self.blur_center_snap;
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
                    if !show_masks {
                        return;
                    }
                    let sx = f32::from(bounds.origin.x);
                    let sy = f32::from(bounds.origin.y);
                    let sw = f32::from(bounds.size.width);
                    let sh = f32::from(bounds.size.height);
                    let (vx, vy, vw, vh) =
                        compute_video_content_rect(sx, sy, sw, sh, nat_size.0, nat_size.1);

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

                        let eff_op = (r.opacity as f32).clamp(0.05, 1.0)
                            * if in_time { 1.0 } else { 0.24 };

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

                        // Optional soft outer feather preview rings
                        if r.feather > 0 && !r.invert {
                            let feather_px = (r.feather as f32 * 0.65).min(24.0);
                            for (scale, ring_alpha) in [(1.0_f32, 0.14_f32), (0.5_f32, 0.22_f32)] {
                                let ring_pts: Vec<Point<Pixels>> = blur_region_shape_points_px(
                                    &r,
                                    vx,
                                    vy,
                                    vw,
                                    vh,
                                    feather_px * scale,
                                )
                                .into_iter()
                                .map(|(x, y)| point(px(x), px(y)))
                                .collect();
                                let mut ring_pb = PathBuilder::fill();
                                ring_pb.add_polygon(&ring_pts, true);
                                if let Ok(path) = ring_pb.build() {
                                    let tint = if r.mode == BlurMode::Solid {
                                        r.color.0
                                    } else {
                                        0x0b1220
                                    };
                                    window.paint_path(
                                        path,
                                        color_with_alpha(tint, ring_alpha * eff_op),
                                    );
                                }
                            }
                        }

                        if r.invert {
                            // Inverted mask: highlight the video border (outside gets blurred) and keep inside clear
                            let mut inv_frame = PathBuilder::stroke(px(3.0))
                                .dash_array(&[px(8.0), px(4.0)]);
                            inv_frame.add_polygon(
                                &[
                                    point(px(vx + 2.0), px(vy + 2.0)),
                                    point(px(vx + vw - 2.0), px(vy + 2.0)),
                                    point(px(vx + vw - 2.0), px(vy + vh - 2.0)),
                                    point(px(vx + 2.0), px(vy + vh - 2.0)),
                                ],
                                true,
                            );
                            if let Ok(path) = inv_frame.build() {
                                window.paint_path(
                                    path,
                                    color_with_alpha(0x38bdf8, 0.55 * eff_op),
                                );
                            }
                            let mut inner_tint = PathBuilder::fill();
                            inner_tint.add_polygon(&shape_pts, true);
                            if let Ok(path) = inner_tint.build() {
                                window.paint_path(
                                    path,
                                    color_with_alpha(0x38bdf8, 0.08 * eff_op),
                                );
                            }
                        } else {
                            // 1. Interior fill scaled by live Opacity & Style
                            let mut fill_pb = PathBuilder::fill();
                            fill_pb.add_polygon(&shape_pts, true);
                            if let Ok(path) = fill_pb.build() {
                                let fill_col = match r.mode {
                                    BlurMode::Blur => color_with_alpha(0x0b1220, 0.44 * eff_op),
                                    BlurMode::Box => color_with_alpha(0x111827, 0.58 * eff_op),
                                    BlurMode::Mosaic => color_with_alpha(0x0f172a, 0.36 * eff_op),
                                    BlurMode::Solid => color_with_alpha(r.color.0, eff_op),
                                };
                                window.paint_path(path, fill_col);
                            }

                            // 2. Style-specific texture overlay inside the rotated shape
                            let (cx_n, cy_n) = r.center();
                            let cx_p = vx + (cx_n as f32) * vw;
                            let cy_p = vy + (cy_n as f32) * vh;
                            let hw = (r.w as f32) * vw * 0.5;
                            let hh = (r.h as f32) * vh * 0.5;
                            let (ux, uy) = r.rotated_axes();

                            match r.mode {
                                BlurMode::Blur | BlurMode::Box => {
                                    let sheen_alpha = if r.mode == BlurMode::Box {
                                        0.18 * eff_op
                                    } else {
                                        0.13 * eff_op
                                    };
                                    let mut sheen_pb = PathBuilder::fill();
                                    sheen_pb.add_polygon(&shape_pts, true);
                                    if let Ok(path) = sheen_pb.build() {
                                        window.paint_path(
                                            path,
                                            color_with_alpha(0xffffff, sheen_alpha),
                                        );
                                    }

                                    // Clipped diagonal frosted lines (cleanly clipped to Rect/Rounded/Ellipse)
                                    let span = hw + hh;
                                    if hw > 6.0 && hh > 6.0 && span > 12.0 {
                                        let step = (span / 10.0).clamp(10.0, 22.0);
                                        let mut hatch = PathBuilder::stroke(px(1.0));
                                        let mut c = -span + step;
                                        let mut drew_any = false;
                                        while c < span - 1.0 {
                                            let lx0 = (-hw).max(c - hh);
                                            let lx1 = hw.min(c + hh);
                                            if lx1 > lx0 + 1.5 {
                                                // For Ellipse, solve exact intersection with (lx/hw)^2 + ((c-lx)/hh)^2 <= 1
                                                let (s0, s1) = if r.shape == BlurShape::Ellipse {
                                                    let a_q =
                                                        1.0 / (hw * hw) + 1.0 / (hh * hh);
                                                    let b_q = -2.0 * c / (hh * hh);
                                                    let c_q = (c * c) / (hh * hh) - 1.0;
                                                    let disc = b_q * b_q - 4.0 * a_q * c_q;
                                                    if disc <= 0.0 {
                                                        (0.0, 0.0)
                                                    } else {
                                                        let sq = disc.sqrt();
                                                        (
                                                            ((-b_q - sq) / (2.0 * a_q)).max(lx0),
                                                            ((-b_q + sq) / (2.0 * a_q)).min(lx1),
                                                        )
                                                    }
                                                } else {
                                                    (lx0, lx1)
                                                };
                                                if s1 > s0 + 1.5 {
                                                    let ly0 = c - s0;
                                                    let ly1 = c - s1;
                                                    let ax = cx_p + s0 * ux.0 + ly0 * uy.0;
                                                    let ay = cy_p + s0 * ux.1 + ly0 * uy.1;
                                                    let bx = cx_p + s1 * ux.0 + ly1 * uy.0;
                                                    let by = cy_p + s1 * ux.1 + ly1 * uy.1;
                                                    hatch.move_to(point(px(ax), px(ay)));
                                                    hatch.line_to(point(px(bx), px(by)));
                                                    drew_any = true;
                                                }
                                            }
                                            c += step;
                                        }
                                        if drew_any {
                                            if let Ok(path) = hatch.build() {
                                                window.paint_path(
                                                    path,
                                                    color_with_alpha(0xffffff, 0.16 * eff_op),
                                                );
                                            }
                                        }
                                    }
                                }
                                BlurMode::Mosaic => {
                                    // Crisp rotated mosaic pixel-block checkerboard preview
                                    let min_cell = ((hw * 2.0).max(hh * 2.0) / 14.0).max(7.0);
                                    let cell = (r.strength as f32 * 0.85).max(min_cell).min(30.0);
                                    let cols = ((hw * 2.0) / cell).ceil() as i32;
                                    let rows = ((hh * 2.0) / cell).ceil() as i32;
                                    for gy in 0..rows.min(18) {
                                        for gx in 0..cols.min(18) {
                                            if (gx + gy) % 2 != 0 {
                                                continue;
                                            }
                                            let x0 = -hw + (gx as f32) * cell;
                                            let y0 = -hh + (gy as f32) * cell;
                                            let x1 = (x0 + cell).min(hw);
                                            let y1 = (y0 + cell).min(hh);
                                            let mx_l = (x0 + x1) * 0.5;
                                            let my_l = (y0 + y1) * 0.5;
                                            let inside = match r.shape {
                                                BlurShape::Rect => true,
                                                BlurShape::Ellipse => {
                                                    (mx_l / hw).powi(2) + (my_l / hh).powi(2)
                                                        <= 0.96
                                                }
                                                BlurShape::Rounded => {
                                                    let rad = hw.min(hh) * 0.44;
                                                    let qx = (mx_l.abs() - (hw - rad)).max(0.0);
                                                    let qy = (my_l.abs() - (hh - rad)).max(0.0);
                                                    qx * qx + qy * qy <= rad * rad
                                                }
                                            };
                                            if !inside {
                                                continue;
                                            }
                                            let tp = |lx: f32, ly: f32| {
                                                point(
                                                    px(cx_p + lx * ux.0 + ly * uy.0),
                                                    px(cy_p + lx * ux.1 + ly * uy.1),
                                                )
                                            };
                                            let mut tile = PathBuilder::fill();
                                            tile.add_polygon(
                                                &[tp(x0, y0), tp(x1, y0), tp(x1, y1), tp(x0, y1)],
                                                true,
                                            );
                                            if let Ok(path) = tile.build() {
                                                window.paint_path(
                                                    path,
                                                    color_with_alpha(0xffffff, 0.22 * eff_op),
                                                );
                                            }
                                        }
                                    }
                                }
                                BlurMode::Solid => {}
                            }
                        }

                        // 3. Outer contrast halo + crisp shape border
                        let mut halo_pb =
                            PathBuilder::stroke(px(if is_selected { 3.0 } else { 2.2 }));
                        halo_pb.add_polygon(&shape_pts, true);
                        if let Ok(path) = halo_pb.build() {
                            window.paint_path(path, color_with_alpha(0x000000, 0.55));
                        }

                        let mut border_pb = if is_selected && in_time {
                            PathBuilder::stroke(px(1.75))
                        } else {
                            PathBuilder::stroke(px(1.4)).dash_array(&[px(5.0), px(3.0)])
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
                                color_with_alpha(0xfab283, 0.90)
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
