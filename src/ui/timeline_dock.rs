use std::sync::atomic::Ordering;

use gpui_kit::assets::IconName;
use gpui_kit::component::{h_resizable, resizable_panel};
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;

use crate::models::*;
use crate::theme::{color_with_alpha, StudioPalette, MONO_FONT_FAMILY};
use crate::ui::widgets::{
    studio_btn, studio_btn_icon, studio_icon_btn_svg, studio_segment_item, studio_select,
    studio_tag, studio_toggle, toolbar_sep, with_tooltip, PillVariant,
};
use crate::ui::{ActiveMenu, StudioApp, TimelineDragKind, ToolsTab};

impl StudioApp {
    pub fn total_timeline_duration(&self) -> f64 {
        let max_seg_end = self
            .segments
            .iter()
            .map(|s| s.end)
            .fold(0.0_f64, f64::max);
        self.video_duration
            .max(self.waveform_duration)
            .max(max_seg_end + 2.0)
            .max(16.0)
    }

    pub fn handle_global_mouse_move(&mut self, ev: &MouseMoveEvent, cx: &mut Context<Self>) {
        let Some(drag) = self.timeline_drag.clone() else {
            return;
        };
        let total_dur = self.total_timeline_duration();
        let px_per_sec = self.px_per_sec.max(20.0) as f64;
        let alt_bypass = ev.modifiers.alt;

        match drag {
            TimelineDragKind::Scrub => {
                let b = this_bounds_or_zero(self.timeline_bounds);
                let rel_x = f32::from(ev.position.x - b.origin.x).max(0.0) as f64;
                let t = (rel_x / px_per_sec).clamp(0.0, total_dur);
                self.seek_video((t * 100.0).round() / 100.0, cx);
            }
            TimelineDragKind::MonitorScrub => {
                let b = self.scrubber_bounds;
                let w = f32::from(b.size.width).max(1.0);
                let rel = ((f32::from(ev.position.x - b.origin.x)) / w).clamp(0.0, 1.0) as f64;
                let dur = self.video_duration.max(self.waveform_duration).max(0.1);
                self.seek_video(rel * dur, cx);
            }
            TimelineDragKind::Move {
                idx,
                initial_start,
                duration,
                origin_x,
                recorded_undo,
            } => {
                let dx = f32::from(ev.position.x) - origin_x;
                let dt = dx as f64 / px_per_sec;
                let raw_start = (initial_start + dt).clamp(0.0, (total_dur - duration).max(0.0));
                let (snapped, guide) = self.snap_candidate_time(raw_start, idx, alt_bypass);
                let safe_start = snapped.clamp(0.0, (total_dur - duration).max(0.0));
                let safe_end = ((safe_start + duration) * 100.0).round() / 100.0;
                self.snap_guide_time = guide;
                if !recorded_undo {
                    self.timeline_drag = Some(TimelineDragKind::Move {
                        idx,
                        initial_start,
                        duration,
                        origin_x,
                        recorded_undo: true,
                    });
                }
                self.update_segment_timing(idx, safe_start, safe_end, !recorded_undo, cx);
            }
            TimelineDragKind::TrimStart {
                idx,
                initial_start,
                initial_end,
                origin_x,
                recorded_undo,
            } => {
                let dx = f32::from(ev.position.x) - origin_x;
                let dt = dx as f64 / px_per_sec;
                let raw = (initial_start + dt).clamp(0.0, (initial_end - 0.2).max(0.0));
                let (snapped, guide) = self.snap_candidate_time(raw, idx, alt_bypass);
                let safe_start = snapped.clamp(0.0, (initial_end - 0.2).max(0.0));
                self.snap_guide_time = guide;
                if !recorded_undo {
                    self.timeline_drag = Some(TimelineDragKind::TrimStart {
                        idx,
                        initial_start,
                        initial_end,
                        origin_x,
                        recorded_undo: true,
                    });
                }
                self.update_segment_timing(idx, safe_start, initial_end, !recorded_undo, cx);
            }
            TimelineDragKind::TrimEnd {
                idx,
                initial_start,
                initial_end,
                origin_x,
                recorded_undo,
            } => {
                let dx = f32::from(ev.position.x) - origin_x;
                let dt = dx as f64 / px_per_sec;
                let raw = (initial_end + dt).clamp(initial_start + 0.2, total_dur);
                let (snapped, guide) = self.snap_candidate_time(raw, idx, alt_bypass);
                let safe_end = snapped.clamp(initial_start + 0.2, total_dur);
                self.snap_guide_time = guide;
                if !recorded_undo {
                    self.timeline_drag = Some(TimelineDragKind::TrimEnd {
                        idx,
                        initial_start,
                        initial_end,
                        origin_x,
                        recorded_undo: true,
                    });
                }
                self.update_segment_timing(idx, initial_start, safe_end, !recorded_undo, cx);
            }
            TimelineDragKind::BgVolumeSlider => {
                let b = self.bg_slider_bounds;
                let w = f32::from(b.size.width).max(1.0);
                let rel = ((f32::from(ev.position.x - b.origin.x)) / w).clamp(0.0, 1.0) as f64;
                let next = ((rel * 0.50) * 100.0).round() / 100.0;
                if (self.bg_volume - next).abs() > 0.0001 {
                    self.bg_volume = next;
                    cx.notify();
                }
            }
            TimelineDragKind::DubVolumeSlider => {
                let b = self.dub_slider_bounds;
                let w = f32::from(b.size.width).max(1.0);
                let rel = ((f32::from(ev.position.x - b.origin.x)) / w).clamp(0.0, 1.0) as f64;
                let next = ((0.5 + rel * 1.5) * 20.0).round() / 20.0;
                if (self.dub_volume - next).abs() > 0.0001 {
                    self.dub_volume = next;
                    cx.notify();
                }
            }
        }
    }

    fn snap_candidate_time(
        &self,
        raw_time: f64,
        idx: usize,
        alt_bypass: bool,
    ) -> (f64, Option<f64>) {
        let rounded = (raw_time * 10.0).round() / 10.0;
        if alt_bypass {
            return (rounded, None);
        }
        let threshold = (10.0 / self.px_per_sec.max(20.0) as f64).min(0.2);
        let mut targets = vec![self.current_time];
        if idx > 0 {
            if let Some(prev) = self.segments.get(idx - 1) {
                targets.push(prev.end);
                targets.push(((prev.end + 0.05) * 100.0).round() / 100.0);
            }
        }
        if let Some(nxt) = self.segments.get(idx + 1) {
            targets.push(nxt.start);
            targets.push(((nxt.start - 0.05).max(0.0) * 100.0).round() / 100.0);
        }
        let mut best: Option<f64> = None;
        let mut best_dist = threshold;
        for t in targets {
            let d = (raw_time - t).abs();
            if d <= best_dist {
                best_dist = d;
                best = Some(t);
            }
        }
        match best {
            Some(t) => (((t * 100.0).round() / 100.0), Some(t)),
            None => (rounded, None),
        }
    }

    fn nudge_active_segment(&mut self, delta: f64, cx: &mut Context<Self>) {
        if self.running {
            return;
        }
        let Some(idx) = self.active_index else {
            return;
        };
        let Some(seg) = self.segments.get(idx) else {
            return;
        };
        let next_start = ((seg.start + delta).max(0.0) * 100.0).round() / 100.0;
        let dur = (seg.end - seg.start).max(0.2);
        let next_end = ((next_start + dur) * 100.0).round() / 100.0;
        self.update_segment_timing(idx, next_start, next_end, true, cx);
        self.seek_video(next_start, cx);
    }

    pub fn render_timeline_dock(
        &self,
        p: &StudioPalette,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        if self.dock_collapsed {
            return div()
                .size_full()
                .px(px(12.0))
                .bg(p.bg_panel)
                .border_1()
                .border_color(p.border)
                .rounded(px(10.0))
                .flex()
                .items_center()
                .justify_between()
                .child(
                    div()
                        .flex()
                        .items_center()
                        .gap(px(8.0))
                        .child(
                            div()
                                .text_size(px(11.0))
                                .font_weight(FontWeight::SEMIBOLD)
                                .text_color(p.text_dim)
                                .child("STUDIO MIX & TIMELINE"),
                        )
                        .child(
                            div()
                                .text_size(px(11.0))
                                .text_color(p.text_muted)
                                .child(format!(
                                    "{} · {} lines",
                                    format_timecode(self.current_time),
                                    self.segments.len()
                                )),
                        ),
                )
                .child(
                    studio_btn_icon(
                        "dock-expand",
                        IconName::PanelBottomOpen,
                        "Expand Timeline",
                        PillVariant::Default,
                        false,
                        p,
                    )
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.dock_collapsed = false;
                        cx.notify();
                    })),
                )
                .into_any_element();
        }

        h_resizable("studio-dock-split")
            .with_state(&self.dock_split)
            .child(
                resizable_panel()
                    .size(px(312.0))
                    .size_range(px(230.0)..px(460.0))
                    .child(self.render_tools_panel(p, cx)),
            )
            .child(
                resizable_panel()
                    .child(self.render_timeline_panel(p, window, cx)),
            )
            .into_any_element()
    }

    fn render_tools_panel(
        &self,
        p: &StudioPalette,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        let subs_active =
            self.subtitle_format != "none" || self.dual_subtitles || self.burn_subtitles;
        let video_active = !self.cut_ranges.is_empty() || self.blur_region.enabled;

        div()
            .size_full()
            .bg(p.bg_panel)
            .border_1()
            .border_color(p.border)
            .rounded(px(10.0))
            .overflow_hidden()
            .flex()
            .flex_col()
            // Clean Header
            .child(
                div()
                    .h(px(36.0))
                    .px(px(12.0))
                    .flex_shrink_0()
                    .border_b_1()
                    .border_color(p.border)
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap(px(6.0))
                    .child(
                        div()
                            .text_size(px(10.5))
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_color(p.text_dim)
                            .child("STUDIO MIX"),
                    )
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(2.0))
                            .child(with_tooltip(
                                studio_btn("tools-save-def", "Save", PillVariant::Subtle, self.running, p)
                                    .h(px(22.0))
                                    .px(px(7.0))
                                    .on_click(cx.listener(|this, _, window, cx| {
                                        this.save_studio_defaults(cx);
                                        StudioApp::push_toast_success(
                                            window,
                                            "Saved current mix & subtitle settings as defaults",
                                            cx,
                                        );
                                    })),
                                "Save current mix & subtitle settings as defaults",
                            ))
                            .child(with_tooltip(
                                studio_btn("tools-reset-def", "Reset", PillVariant::Subtle, self.running, p)
                                    .h(px(22.0))
                                    .px(px(7.0))
                                    .on_click(cx.listener(|this, _, window, cx| {
                                        this.reset_studio_defaults(cx);
                                        StudioApp::push_toast_info(
                                            window,
                                            "Reset studio settings to factory defaults",
                                            cx,
                                        );
                                    })),
                                "Reset mix & subtitle settings to defaults",
                            )),
                    ),
            )
            // Segmented Inspector Tabs (Audio | Subtitles | Video)
            .child(
                div()
                    .px(px(10.0))
                    .py(px(7.0))
                    .flex_shrink_0()
                    .border_b_1()
                    .border_color(p.border)
                    .child(
                        div()
                            .w_full()
                            .p(px(2.0))
                            .rounded(px(7.0))
                            .bg(p.bg_segmented)
                            .border_1()
                            .border_color(p.border)
                            .grid()
                            .grid_cols(3)
                            .gap(px(2.0))
                            .child(inspector_tab_btn(
                                "tab-tools-audio",
                                "Audio",
                                self.tools_tab == ToolsTab::Audio,
                                false,
                                p,
                            ).on_click(cx.listener(|this, _, _, cx| {
                                this.tools_tab = ToolsTab::Audio;
                                cx.notify();
                            })))
                            .child(inspector_tab_btn(
                                "tab-tools-subs",
                                "Subtitles",
                                self.tools_tab == ToolsTab::Subtitles,
                                subs_active,
                                p,
                            ).on_click(cx.listener(|this, _, _, cx| {
                                this.tools_tab = ToolsTab::Subtitles;
                                cx.notify();
                            })))
                            .child(inspector_tab_btn(
                                "tab-tools-video",
                                "Video",
                                self.tools_tab == ToolsTab::Video,
                                video_active,
                                p,
                            ).on_click(cx.listener(|this, _, _, cx| {
                                this.tools_tab = ToolsTab::Video;
                                cx.notify();
                            }))),
                    ),
            )
            // Inspector Content Area
            .child(
                div()
                    .id("tools-scroll")
                    .flex_1()
                    .min_h_0()
                    .overflow_y_scroll()
                    .flex()
                    .flex_col()
                    .child(match self.tools_tab {
                        ToolsTab::Audio => self.render_audio_tools_tab(p, cx).into_any_element(),
                        ToolsTab::Subtitles => {
                            self.render_subtitles_tools_tab(p, cx).into_any_element()
                        }
                        ToolsTab::Video => self.render_video_tools_tab(p, cx).into_any_element(),
                    }),
            )
    }

    fn render_audio_tools_tab(
        &self,
        p: &StudioPalette,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        let is_voice_only = self.bg_volume <= 0.001;
        let is_music_bed = self.bg_volume > 0.001 && self.remove_vocals;
        let is_balanced = self.bg_volume > 0.001 && !self.remove_vocals && self.duck;

        let bg_pct = (self.bg_volume / 0.50).clamp(0.0, 1.0) as f32;
        let dub_pct = ((self.dub_volume - 0.5) / 1.5).clamp(0.0, 1.0) as f32;
        let dub_is_default = (self.dub_volume - 1.0).abs() < 0.01;

        div()
            .flex()
            .flex_col()
            // 1. Quick Mix Preset
            .child(
                div()
                    .px(px(12.0))
                    .py(px(10.0))
                    .border_b_1()
                    .border_color(p.border)
                    .flex()
                    .flex_col()
                    .gap(px(6.0))
                    .child(inspector_section_label("MIX PRESET", p))
                    .child(
                        div()
                            .w_full()
                            .p(px(2.0))
                            .rounded(px(7.0))
                            .bg(p.bg_segmented)
                            .border_1()
                            .border_color(p.border)
                            .grid()
                            .grid_cols(3)
                            .gap(px(2.0))
                            .child(
                                studio_segment_item(
                                    "preset-voice-only",
                                    "Voice Only",
                                    is_voice_only,
                                    self.running,
                                    p,
                                )
                                .on_click(cx.listener(|this, _, _, cx| {
                                    if !this.running {
                                        this.bg_volume = 0.0;
                                        this.duck = false;
                                        this.remove_vocals = false;
                                        cx.notify();
                                    }
                                })),
                            )
                            .child(
                                studio_segment_item(
                                    "preset-balanced",
                                    "Balanced",
                                    is_balanced,
                                    self.running,
                                    p,
                                )
                                .on_click(cx.listener(|this, _, _, cx| {
                                    if !this.running {
                                        this.bg_volume = 0.15;
                                        this.remove_vocals = false;
                                        this.duck = true;
                                        cx.notify();
                                    }
                                })),
                            )
                            .child(
                                studio_segment_item(
                                    "preset-music-bed",
                                    "Music Bed",
                                    is_music_bed,
                                    self.running,
                                    p,
                                )
                                .on_click(cx.listener(|this, _, _, cx| {
                                    if !this.running {
                                        this.bg_volume = 0.25;
                                        this.remove_vocals = true;
                                        this.duck = true;
                                        cx.notify();
                                    }
                                })),
                            ),
                    ),
            )
            // 2. Precision Levels (Interactive click-and-drag faders)
            .child(
                div()
                    .px(px(12.0))
                    .py(px(10.0))
                    .border_b_1()
                    .border_color(p.border)
                    .flex()
                    .flex_col()
                    .gap(px(10.0))
                    .child(inspector_section_label("LEVELS", p))
                    // Original Audio fader
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .gap(px(4.0))
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .justify_between()
                                    .child(
                                        div()
                                            .text_size(px(11.5))
                                            .font_weight(FontWeight::MEDIUM)
                                            .text_color(p.text_main)
                                            .child("Original Audio"),
                                    )
                                    .child(
                                        div()
                                            .id("bg-vol-reset")
                                            .cursor_pointer()
                                            .text_size(px(11.0))
                                            .font_weight(FontWeight::SEMIBOLD)
                                            .text_color(if self.bg_volume > 0.001 {
                                                p.primary
                                            } else {
                                                p.text_dim
                                            })
                                            .on_click(cx.listener(|this, _, _, cx| {
                                                if !this.running {
                                                    this.bg_volume = 0.0;
                                                    cx.notify();
                                                }
                                            }))
                                            .child(format!(
                                                "{}%",
                                                (self.bg_volume * 100.0).round() as u32
                                            )),
                                    ),
                            )
                            .child(
                                div()
                                    .id("bg-vol-slider")
                                    .h(px(18.0))
                                    .w_full()
                                    .flex()
                                    .items_center()
                                    .when(!self.running, |d| d.cursor_pointer())
                                    .when(self.running, |d| d.opacity(0.45))
                                    .on_mouse_down(
                                        MouseButton::Left,
                                        cx.listener(|this, ev: &MouseDownEvent, _, cx| {
                                            if this.running {
                                                return;
                                            }
                                            let b = this.bg_slider_bounds;
                                            let w = f32::from(b.size.width).max(1.0);
                                            let rel = ((f32::from(ev.position.x - b.origin.x)) / w)
                                                .clamp(0.0, 1.0)
                                                as f64;
                                            this.bg_volume = ((rel * 0.50) * 100.0).round() / 100.0;
                                            this.timeline_drag =
                                                Some(TimelineDragKind::BgVolumeSlider);
                                            cx.notify();
                                        }),
                                    )
                                    .child(
                                        div()
                                            .relative()
                                            .w_full()
                                            .h(px(4.0))
                                            .rounded(px(999.0))
                                            .bg(p.border_bright)
                                            .child(
                                                div()
                                                    .h_full()
                                                    .w(relative(bg_pct))
                                                    .rounded(px(999.0))
                                                    .bg(p.primary),
                                            )
                                            .child(
                                                div()
                                                    .absolute()
                                                    .top(px(-4.0))
                                                    .left(relative(bg_pct))
                                                    .ml(px(-6.0))
                                                    .size(px(12.0))
                                                    .rounded(px(999.0))
                                                    .bg(p.text_main)
                                                    .border_1()
                                                    .border_color(p.bg_root),
                                            )
                                            .child(
                                                canvas(
                                                    {
                                                        let entity = cx.entity().downgrade();
                                                        move |bounds, _window, cx| {
                                                            if let Some(app) = entity.upgrade() {
                                                                app.update(cx, |this, _| {
                                                                    this.bg_slider_bounds = bounds;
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
                            ),
                    )
                    // Khmer Dub Gain fader
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .gap(px(4.0))
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .justify_between()
                                    .child(
                                        div()
                                            .text_size(px(11.5))
                                            .font_weight(FontWeight::MEDIUM)
                                            .text_color(p.text_main)
                                            .child("Khmer Dub Gain"),
                                    )
                                    .child(
                                        div()
                                            .id("dub-vol-reset")
                                            .cursor_pointer()
                                            .text_size(px(11.0))
                                            .font_weight(FontWeight::SEMIBOLD)
                                            .text_color(if !dub_is_default {
                                                p.primary
                                            } else {
                                                p.text_dim
                                            })
                                            .on_click(cx.listener(|this, _, _, cx| {
                                                if !this.running {
                                                    this.dub_volume = 1.0;
                                                    cx.notify();
                                                }
                                            }))
                                            .child(format!("{:.2}x", self.dub_volume)),
                                    ),
                            )
                            .child(
                                div()
                                    .id("dub-vol-slider")
                                    .h(px(18.0))
                                    .w_full()
                                    .flex()
                                    .items_center()
                                    .when(!self.running, |d| d.cursor_pointer())
                                    .when(self.running, |d| d.opacity(0.45))
                                    .on_mouse_down(
                                        MouseButton::Left,
                                        cx.listener(|this, ev: &MouseDownEvent, _, cx| {
                                            if this.running {
                                                return;
                                            }
                                            let b = this.dub_slider_bounds;
                                            let w = f32::from(b.size.width).max(1.0);
                                            let rel = ((f32::from(ev.position.x - b.origin.x)) / w)
                                                .clamp(0.0, 1.0)
                                                as f64;
                                            this.dub_volume =
                                                ((0.5 + rel * 1.5) * 20.0).round() / 20.0;
                                            this.timeline_drag =
                                                Some(TimelineDragKind::DubVolumeSlider);
                                            cx.notify();
                                        }),
                                    )
                                    .child(
                                        div()
                                            .relative()
                                            .w_full()
                                            .h(px(4.0))
                                            .rounded(px(999.0))
                                            .bg(p.border_bright)
                                            // Unity 1.0x reference tick at 33.3%
                                            .child(
                                                div()
                                                    .absolute()
                                                    .top(px(-2.0))
                                                    .left(relative(1.0 / 3.0))
                                                    .w(px(1.5))
                                                    .h(px(8.0))
                                                    .bg(p.text_dim),
                                            )
                                            .child(
                                                div()
                                                    .h_full()
                                                    .w(relative(dub_pct))
                                                    .rounded(px(999.0))
                                                    .bg(p.primary),
                                            )
                                            .child(
                                                div()
                                                    .absolute()
                                                    .top(px(-4.0))
                                                    .left(relative(dub_pct))
                                                    .ml(px(-6.0))
                                                    .size(px(12.0))
                                                    .rounded(px(999.0))
                                                    .bg(p.text_main)
                                                    .border_1()
                                                    .border_color(p.bg_root),
                                            )
                                            .child(
                                                canvas(
                                                    {
                                                        let entity = cx.entity().downgrade();
                                                        move |bounds, _window, cx| {
                                                            if let Some(app) = entity.upgrade() {
                                                                app.update(cx, |this, _| {
                                                                    this.dub_slider_bounds = bounds;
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
                            ),
                    ),
            )
            // 3. Audio Processing Toggles
            .child(
                div()
                    .px(px(12.0))
                    .py(px(10.0))
                    .border_b_1()
                    .border_color(p.border)
                    .flex()
                    .flex_col()
                    .gap(px(8.0))
                    .child(inspector_section_label("PROCESSING", p))
                    .child(inspector_toggle_row(
                        "Auto-Duck",
                        "Lower original during Khmer speech",
                        studio_toggle("tog-duck", self.bg_volume > 0.0 && self.duck, self.running, p)
                            .on_click(cx.listener(|this, _, _, cx| {
                                if !this.running {
                                    let next = !(this.bg_volume > 0.0 && this.duck);
                                    if next && this.bg_volume == 0.0 {
                                        this.bg_volume = 0.15;
                                    }
                                    this.duck = next;
                                    cx.notify();
                                }
                            })),
                        p,
                    ))
                    .child(inspector_toggle_row(
                        "Mute Source Vocals",
                        "Keep background music & SFX bed",
                        studio_toggle(
                            "tog-vocals",
                            self.bg_volume > 0.0 && self.remove_vocals,
                            self.running,
                            p,
                        )
                        .on_click(cx.listener(|this, _, _, cx| {
                            if !this.running {
                                let next = !(this.bg_volume > 0.0 && this.remove_vocals);
                                if next && this.bg_volume == 0.0 {
                                    this.bg_volume = 0.25;
                                }
                                this.remove_vocals = next;
                                cx.notify();
                            }
                        })),
                        p,
                    ))
                    .child(inspector_toggle_row(
                        "Normalize Loudness",
                        "Even out voice volume levels",
                        studio_toggle("tog-norm", self.normalize_dub, self.running, p).on_click(
                            cx.listener(|this, _, _, cx| {
                                if !this.running {
                                    this.normalize_dub = !this.normalize_dub;
                                    cx.notify();
                                }
                            }),
                        ),
                        p,
                    ))
                    .child(inspector_toggle_row(
                        "Fit Tight Gaps",
                        "Borrow trailing silence to keep natural pace",
                        studio_toggle("tog-gaps", self.fit_gaps, self.running, p).on_click(
                            cx.listener(|this, _, _, cx| {
                                if !this.running {
                                    this.fit_gaps = !this.fit_gaps;
                                    cx.notify();
                                }
                            }),
                        ),
                        p,
                    )),
            )
            // 4. Speaker Detection
            .child(
                div()
                    .px(px(12.0))
                    .py(px(10.0))
                    .flex()
                    .flex_col()
                    .gap(px(8.0))
                    .child(inspector_section_label("SPEAKERS", p))
                    .child(inspector_toggle_row(
                        "Detect Speakers",
                        "Separate voices during transcription",
                        studio_toggle("tog-diarize", self.diarize, self.running, p).on_click(
                            cx.listener(|this, _, _, cx| {
                                if !this.running {
                                    this.diarize = !this.diarize;
                                    cx.notify();
                                }
                            }),
                        ),
                        p,
                    ))
                    .when(self.diarize, |d| {
                        let mut seg = div()
                            .w_full()
                            .p(px(2.0))
                            .rounded(px(7.0))
                            .bg(p.bg_segmented)
                            .border_1()
                            .border_color(p.border)
                            .grid()
                            .grid_cols(4)
                            .gap(px(2.0));
                        for (val, lbl) in [("", "Auto"), ("2", "2"), ("3", "3"), ("4", "4")] {
                            let active = self.num_speakers == val;
                            let v_str = val.to_string();
                            seg = seg.child(
                                studio_segment_item(
                                    SharedString::from(format!("diar-{lbl}")),
                                    lbl,
                                    active,
                                    self.running,
                                    p,
                                )
                                .on_click(cx.listener(move |this, _, _, cx| {
                                    if !this.running {
                                        this.num_speakers = v_str.clone();
                                        cx.notify();
                                    }
                                })),
                            );
                        }
                        d.child(seg)
                    }),
            )
    }

    fn render_subtitles_tools_tab(
        &self,
        p: &StudioPalette,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        div()
            .flex()
            .flex_col()
            // 1. Export file format
            .child(
                div()
                    .px(px(12.0))
                    .py(px(10.0))
                    .border_b_1()
                    .border_color(p.border)
                    .flex()
                    .flex_col()
                    .gap(px(8.0))
                    .child(inspector_section_label("SUBTITLE FILE", p))
                    .child(
                        div()
                            .w_full()
                            .p(px(2.0))
                            .rounded(px(7.0))
                            .bg(p.bg_segmented)
                            .border_1()
                            .border_color(p.border)
                            .grid()
                            .grid_cols(3)
                            .gap(px(2.0))
                            .child(
                                studio_segment_item(
                                    "sub-fmt-none",
                                    "Off",
                                    self.subtitle_format == "none",
                                    self.running,
                                    p,
                                )
                                .on_click(cx.listener(|this, _, _, cx| {
                                    if !this.running {
                                        this.subtitle_format = "none".into();
                                        cx.notify();
                                    }
                                })),
                            )
                            .child(
                                studio_segment_item(
                                    "sub-fmt-srt",
                                    ".SRT",
                                    self.subtitle_format == "srt",
                                    self.running,
                                    p,
                                )
                                .on_click(cx.listener(|this, _, _, cx| {
                                    if !this.running {
                                        this.subtitle_format = "srt".into();
                                        cx.notify();
                                    }
                                })),
                            )
                            .child(
                                studio_segment_item(
                                    "sub-fmt-vtt",
                                    ".VTT",
                                    self.subtitle_format == "vtt",
                                    self.running,
                                    p,
                                )
                                .on_click(cx.listener(|this, _, _, cx| {
                                    if !this.running {
                                        this.subtitle_format = "vtt".into();
                                        cx.notify();
                                    }
                                })),
                            ),
                    )
                    .child(inspector_toggle_row(
                        "Dual Language",
                        "Include source text alongside Khmer",
                        studio_toggle("sub-dual-btn", self.dual_subtitles, self.running, p)
                            .on_click(cx.listener(|this, _, _, cx| {
                                if !this.running {
                                    this.dual_subtitles = !this.dual_subtitles;
                                    cx.notify();
                                }
                            })),
                        p,
                    )),
            )
            // 2. Burn-in Styling
            .child(
                div()
                    .px(px(12.0))
                    .py(px(10.0))
                    .flex()
                    .flex_col()
                    .gap(px(8.0))
                    .child(inspector_section_label("BURN-IN OVERLAY", p))
                    .child(inspector_toggle_row(
                        "Burn into Video",
                        "Hardcode styled Khmer captions on export",
                        studio_toggle("tog-burn", self.burn_subtitles, self.running, p).on_click(
                            cx.listener(|this, _, _, cx| {
                                if !this.running {
                                    this.burn_subtitles = !this.burn_subtitles;
                                    cx.notify();
                                }
                            }),
                        ),
                        p,
                    ))
                    .when(self.burn_subtitles, |d| {
                        let presets = [
                            ("Cinema", 20u32, 28u32, SubtitlePosition::Bottom, false, SubtitleStyle::Classic),
                            ("Mask", 20, 28, SubtitlePosition::Bottom, true, SubtitleStyle::Classic),
                            ("Top", 20, 16, SubtitlePosition::Top, true, SubtitleStyle::Classic),
                            ("CapCut", 24, 36, SubtitlePosition::Bottom, false, SubtitleStyle::Capcut),
                            ("Karaoke", 24, 36, SubtitlePosition::Bottom, true, SubtitleStyle::Karaoke),
                        ];
                        let mut prow = div().flex().flex_wrap().gap(px(4.0));
                        for (lbl, sz, mg, pos, bx, st) in presets {
                            let active = self.subtitle_style == st
                                && (st != SubtitleStyle::Classic
                                    || (self.subtitle_font_size == sz
                                        && self.subtitle_margin_v == mg
                                        && self.subtitle_position == pos
                                        && self.subtitle_box == bx));
                            prow = prow.child(
                                studio_btn(
                                    SharedString::from(format!("sub-pre-{lbl}")),
                                    lbl,
                                    if active {
                                        PillVariant::PrimaryGhost
                                    } else {
                                        PillVariant::Default
                                    },
                                    self.running,
                                    p,
                                )
                                .h(px(23.0))
                                .on_click(cx.listener(move |this, _, _, cx| {
                                    if !this.running {
                                        this.subtitle_font_size = sz;
                                        this.subtitle_margin_v = mg;
                                        this.subtitle_position = pos;
                                        this.subtitle_box = bx;
                                        this.subtitle_style = st;
                                        cx.notify();
                                    }
                                })),
                            );
                        }
                        d.child(prow)
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .justify_between()
                                    .gap(px(8.0))
                                    .child(
                                        div()
                                            .flex()
                                            .items_center()
                                            .gap(px(4.0))
                                            .child(
                                                div()
                                                    .text_size(px(11.0))
                                                    .text_color(p.text_muted)
                                                    .child("Size"),
                                            )
                                            .child(
                                                studio_select(
                                                    "sub-sz-btn",
                                                    format!("{} px", self.subtitle_font_size),
                                                    self.active_menu == Some(ActiveMenu::SubFontSize),
                                                    self.running,
                                                    p,
                                                )
                                                .on_click(cx.listener(|this, ev: &ClickEvent, _, cx| {
                                                    this.toggle_menu_at(
                                                        ActiveMenu::SubFontSize,
                                                        ev.position(),
                                                        cx,
                                                    );
                                                })),
                                            ),
                                    )
                                    .child(
                                        div()
                                            .flex()
                                            .items_center()
                                            .gap(px(4.0))
                                            .child(
                                                div()
                                                    .text_size(px(11.0))
                                                    .text_color(p.text_muted)
                                                    .child("Margin"),
                                            )
                                            .child(
                                                studio_select(
                                                    "sub-mg-btn",
                                                    format!("{} px", self.subtitle_margin_v),
                                                    self.active_menu == Some(ActiveMenu::SubMargin),
                                                    self.running,
                                                    p,
                                                )
                                                .on_click(cx.listener(|this, ev: &ClickEvent, _, cx| {
                                                    this.toggle_menu_at(
                                                        ActiveMenu::SubMargin,
                                                        ev.position(),
                                                        cx,
                                                    );
                                                })),
                                            ),
                                    ),
                            )
                            .child(
                                div()
                                    .w_full()
                                    .p(px(2.0))
                                    .rounded(px(7.0))
                                    .bg(p.bg_segmented)
                                    .border_1()
                                    .border_color(p.border)
                                    .grid()
                                    .grid_cols(2)
                                    .gap(px(2.0))
                                    .child(
                                        studio_segment_item(
                                            "sub-pos-bottom",
                                            "Bottom",
                                            self.subtitle_position == SubtitlePosition::Bottom,
                                            self.running,
                                            p,
                                        )
                                        .on_click(cx.listener(|this, _, _, cx| {
                                            if !this.running {
                                                this.subtitle_position = SubtitlePosition::Bottom;
                                                cx.notify();
                                            }
                                        })),
                                    )
                                    .child(
                                        studio_segment_item(
                                            "sub-pos-top",
                                            "Top",
                                            self.subtitle_position == SubtitlePosition::Top,
                                            self.running,
                                            p,
                                        )
                                        .on_click(cx.listener(|this, _, _, cx| {
                                            if !this.running {
                                                this.subtitle_position = SubtitlePosition::Top;
                                                cx.notify();
                                            }
                                        })),
                                    ),
                            )
                            .child(inspector_toggle_row(
                                "Opaque Backdrop",
                                "Dark box behind caption text",
                                studio_toggle("sub-box-btn", self.subtitle_box, self.running, p)
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        if !this.running {
                                            this.subtitle_box = !this.subtitle_box;
                                            cx.notify();
                                        }
                                    })),
                                p,
                            ))
                    }),
            )
    }

    fn render_video_tools_tab(
        &self,
        p: &StudioPalette,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        let has_video = !self.video_path.trim().is_empty();
        let total_cut_sec: f64 = self
            .cut_ranges
            .iter()
            .map(|r| (r.end - r.start).max(0.0))
            .sum();

        div()
            .flex()
            .flex_col()
            // 1. Trim & Cut
            .child(
                div()
                    .px(px(12.0))
                    .py(px(10.0))
                    .border_b_1()
                    .border_color(p.border)
                    .flex()
                    .flex_col()
                    .gap(px(8.0))
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .justify_between()
                            .child(inspector_section_label("TRIM & CUT", p))
                            .when(!self.cut_ranges.is_empty(), |d| {
                                d.child(studio_tag(
                                    format!("-{total_cut_sec:.1}s"),
                                    p.error,
                                    p.error_bg,
                                    p.error_border,
                                ))
                            }),
                    )
                    .child(
                        div()
                            .grid()
                            .grid_cols(2)
                            .gap(px(5.0))
                            .child(
                                studio_btn(
                                    "cut-in",
                                    match self.pending_cut_start {
                                        Some(s) => format!("In {}", format_timecode(s)),
                                        None => "Mark In".to_string(),
                                    },
                                    if self.pending_cut_start.is_some() {
                                        PillVariant::PrimaryGhost
                                    } else {
                                        PillVariant::Default
                                    },
                                    self.running || self.cutting_video || !has_video,
                                    p,
                                )
                                .h(px(25.0))
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.mark_cut_start(cx);
                                })),
                            )
                            .child(
                                studio_btn(
                                    "cut-out",
                                    "Mark Out",
                                    PillVariant::Default,
                                    self.running
                                        || self.cutting_video
                                        || !has_video
                                        || self.pending_cut_start.is_none(),
                                    p,
                                )
                                .h(px(25.0))
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.mark_cut_end(cx);
                                })),
                            )
                            .child(
                                studio_btn(
                                    "cut-intro",
                                    "Cut Intro",
                                    PillVariant::Default,
                                    self.running
                                        || self.cutting_video
                                        || !has_video
                                        || self.current_time < 0.2,
                                    p,
                                )
                                .h(px(25.0))
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.cut_intro(cx);
                                })),
                            )
                            .child(
                                studio_btn(
                                    "cut-outro",
                                    "Cut Outro",
                                    PillVariant::Default,
                                    self.running
                                        || self.cutting_video
                                        || !has_video
                                        || self.video_duration.max(self.waveform_duration)
                                            - self.current_time
                                            < 0.2,
                                    p,
                                )
                                .h(px(25.0))
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.cut_outro(cx);
                                })),
                            ),
                    )
                    .when(!self.cut_ranges.is_empty(), |d| {
                        let mut chips = div().flex().flex_wrap().gap(px(4.0));
                        for (i, r) in self.cut_ranges.iter().enumerate() {
                            chips = chips.child(
                                studio_btn(
                                    SharedString::from(format!("rm-cut-{i}")),
                                    format!(
                                        "{}–{} ✕",
                                        format_timecode(r.start),
                                        format_timecode(r.end)
                                    ),
                                    PillVariant::DangerGhost,
                                    self.running || self.cutting_video,
                                    p,
                                )
                                .h(px(21.0))
                                .on_click(cx.listener(move |this, _, _, cx| {
                                    if i < this.cut_ranges.len() {
                                        this.cut_ranges.remove(i);
                                        cx.notify();
                                    }
                                })),
                            );
                        }
                        d.child(chips).child(
                            div()
                                .flex()
                                .gap(px(5.0))
                                .child(
                                    studio_btn(
                                        "apply-cuts",
                                        if self.cutting_video {
                                            "Cutting…".to_string()
                                        } else {
                                            format!("Apply Cuts ({})", self.cut_ranges.len())
                                        },
                                        PillVariant::Danger,
                                        self.running || self.cutting_video || !has_video,
                                        p,
                                    )
                                    .flex_1()
                                    .h(px(25.0))
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.apply_cuts(cx);
                                    })),
                                )
                                .child(
                                    studio_btn(
                                        "clear-cuts",
                                        "Clear",
                                        PillVariant::Subtle,
                                        self.running || self.cutting_video,
                                        p,
                                    )
                                    .h(px(25.0))
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.cut_ranges.clear();
                                        this.pending_cut_start = None;
                                        cx.notify();
                                    })),
                                ),
                        )
                    }),
            )
            // 2. Blur / Cover Mask
            .child(
                div()
                    .px(px(12.0))
                    .py(px(10.0))
                    .flex()
                    .flex_col()
                    .gap(px(8.0))
                    .child(inspector_section_label("COVER MASK", p))
                    .child(inspector_toggle_row(
                        "Hide Subtitles / Logo",
                        "Mask baked-in captions or watermark",
                        studio_toggle("tog-blur", self.blur_region.enabled, self.running, p)
                            .on_click(cx.listener(|this, _, _, cx| {
                                if !this.running {
                                    this.blur_region.enabled = !this.blur_region.enabled;
                                    cx.notify();
                                }
                            })),
                        p,
                    ))
                    .when(self.blur_region.enabled, |d| {
                        let mut presets_row = div()
                            .w_full()
                            .p(px(2.0))
                            .rounded(px(7.0))
                            .bg(p.bg_segmented)
                            .border_1()
                            .border_color(p.border)
                            .grid()
                            .grid_cols(3)
                            .gap(px(2.0));
                        for pre in BLUR_REGION_PRESETS {
                            let (x, y, w, h) = (pre.x, pre.y, pre.w, pre.h);
                            let active = (self.blur_region.x - x).abs() < 0.02
                                && (self.blur_region.y - y).abs() < 0.02
                                && (self.blur_region.w - w).abs() < 0.02
                                && (self.blur_region.h - h).abs() < 0.02;
                            presets_row = presets_row.child(
                                studio_segment_item(
                                    SharedString::from(format!("blur-pre-{}", pre.key)),
                                    pre.label,
                                    active,
                                    self.running,
                                    p,
                                )
                                .on_click(cx.listener(move |this, _, _, cx| {
                                    if !this.running {
                                        this.blur_region.x = x;
                                        this.blur_region.y = y;
                                        this.blur_region.w = w;
                                        this.blur_region.h = h;
                                        cx.notify();
                                    }
                                })),
                            );
                        }
                        d.child(presets_row).child(
                            div()
                                .w_full()
                                .p(px(2.0))
                                .rounded(px(7.0))
                                .bg(p.bg_segmented)
                                .border_1()
                                .border_color(p.border)
                                .grid()
                                .grid_cols(2)
                                .gap(px(2.0))
                                .child(
                                    studio_segment_item(
                                        "blur-mode-blur",
                                        "Gaussian Blur",
                                        self.blur_region.mode == BlurMode::Blur,
                                        self.running,
                                        p,
                                    )
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        if !this.running {
                                            this.blur_region.mode = BlurMode::Blur;
                                            cx.notify();
                                        }
                                    })),
                                )
                                .child(
                                    studio_segment_item(
                                        "blur-mode-solid",
                                        "Solid Bar",
                                        self.blur_region.mode == BlurMode::Solid,
                                        self.running,
                                        p,
                                    )
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        if !this.running {
                                            this.blur_region.mode = BlurMode::Solid;
                                            cx.notify();
                                        }
                                    })),
                                ),
                        )
                    }),
            )
    }

    fn render_timeline_panel(
        &self,
        p: &StudioPalette,
        _window: &mut Window,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        let total_dur = self.total_timeline_duration();
        let px_per_sec = self.px_per_sec.clamp(20.0, 160.0);
        let track_width = ((total_dur as f32) * px_per_sec).ceil().max(640.0);
        let playhead_x = (self.current_time as f32) * px_per_sec;
        let speakers = self.script_metrics().speakers;
        let has_segments = !self.segments.is_empty();
        let has_video = !self.video_path.trim().is_empty();

        // Viewport culling window (with overscan so scrolling feels seamless)
        let scroll_x = (-f32::from(self.timeline_scroll_handle.offset().x)).max(0.0);
        let viewport_w = f32::from(self.timeline_viewport_bounds.size.width).max(1100.0);
        let overscan = 240.0_f32;
        let vis_left = (scroll_x - overscan).max(0.0);
        let vis_right = (scroll_x + viewport_w + overscan).min(track_width);

        let tick_step: usize = if px_per_sec >= 85.0 {
            1
        } else if px_per_sec >= 45.0 {
            2
        } else if px_per_sec >= 24.0 {
            5
        } else {
            10
        };

        let peaks = self.waveform_peaks.clone();
        let wf_color = p.waveform;
        let grid_color = p.border;
        let ruler_text = p.text_dim;

        let mut clips_lane = div()
            .relative()
            .w(px(track_width))
            .h(px(62.0))
            .bg(p.bg_elevated)
            .border_y_1()
            .border_color(p.border);

        if self.segments.is_empty() {
            clips_lane = clips_lane.child(
                div()
                    .size_full()
                    .flex()
                    .items_center()
                    .px(px(14.0))
                    .text_size(px(12.0))
                    .text_color(p.text_dim)
                    .child("Run \"Create Transcript\" or load JSON to populate interactive timeline clips"),
            );
        } else {
            for (idx, seg) in self.segments.iter().enumerate() {
                let left = (seg.start.max(0.0) as f32) * px_per_sec;
                let width = (((seg.end - seg.start).max(0.0) as f32) * px_per_sec).max(24.0);
                // Cull clips outside visible horizontal scroll window (always keep active clip mounted)
                let is_active = self.active_index == Some(idx);
                if !is_active && (left + width < vis_left || left > vis_right) {
                    continue;
                }
                let pal = get_speaker_palette(&seg.speaker, &speakers);
                let preview = self.preview_meta.get(&idx);
                let warn = get_segment_warning(seg, preview, self.segments.get(idx + 1));

                let clip_bg = if p.is_dark {
                    color_with_alpha(pal.bg_dark, pal.bg_dark_alpha)
                } else {
                    color_with_alpha(pal.bg_light, pal.bg_light_alpha)
                };
                let clip_border: Hsla = if is_active {
                    p.primary
                } else if warn.is_some() {
                    p.warning
                } else {
                    rgb(pal.border).into()
                };
                let clip_text: Hsla = if p.is_dark {
                    rgb(pal.text_dark).into()
                } else {
                    rgb(pal.text_light).into()
                };

                let label = if !seg.km_text.trim().is_empty() {
                    seg.km_text.trim().to_string()
                } else if !seg.source_text.trim().is_empty() {
                    seg.source_text.trim().to_string()
                } else {
                    format!("Line {}", idx + 1)
                };

                let start_s = seg.start;
                let end_s = seg.end;
                let dur_s = (end_s - start_s).max(0.2);

                clips_lane = clips_lane.child(
                    div()
                        .id(SharedString::from(format!("tl-clip-{idx}")))
                        .absolute()
                        .left(px(left))
                        .top(px(7.0))
                        .w(px(width))
                        .h(px(46.0))
                        .rounded(px(6.0))
                        .bg(clip_bg)
                        .border_1()
                        .border_color(clip_border)
                        .text_color(clip_text)
                        .overflow_hidden()
                        .cursor_grab()
                        .flex()
                        .items_center()
                        .justify_between()
                        .on_mouse_down(
                            MouseButton::Left,
                            cx.listener(move |this, ev: &MouseDownEvent, window, cx| {
                                cx.stop_propagation();
                                this.select_segment(idx, window, cx);
                                this.seek_video(start_s, cx);
                                if !this.running {
                                    this.timeline_drag = Some(TimelineDragKind::Move {
                                        idx,
                                        initial_start: start_s,
                                        duration: dur_s,
                                        origin_x: f32::from(ev.position.x),
                                        recorded_undo: false,
                                    });
                                }
                            }),
                        )
                        // Left trim handle
                        .child(
                            div()
                                .id(SharedString::from(format!("tl-trim-l-{idx}")))
                                .w(px(6.0))
                                .h_full()
                                .flex_shrink_0()
                                .cursor_col_resize()
                                .hover(|s| s.bg(color_with_alpha(0xffffff, 0.25)))
                                .on_mouse_down(
                                    MouseButton::Left,
                                    cx.listener(move |this, ev: &MouseDownEvent, _, cx| {
                                        cx.stop_propagation();
                                        if !this.running {
                                            this.timeline_drag = Some(TimelineDragKind::TrimStart {
                                                idx,
                                                initial_start: start_s,
                                                initial_end: end_s,
                                                origin_x: f32::from(ev.position.x),
                                                recorded_undo: false,
                                            });
                                        }
                                    }),
                                ),
                        )
                        // Clip body text
                        .child(
                            div()
                                .flex_1()
                                .min_w_0()
                                .px(px(3.0))
                                .flex()
                                .items_center()
                                .gap(px(4.0))
                                .when(width >= 58.0, |d| {
                                    d.child(
                                        div()
                                            .font_family(MONO_FONT_FAMILY)
                                            .text_size(px(9.5))
                                            .opacity(0.75)
                                            .child(format!("#{}", idx + 1)),
                                    )
                                })
                                .child(
                                    div()
                                        .flex_1()
                                        .min_w_0()
                                        .overflow_hidden()
                                        .text_ellipsis()
                                        .whitespace_nowrap()
                                        .text_size(px(11.5))
                                        .font_weight(FontWeight::MEDIUM)
                                        .child(label),
                                )
                                .when_some(
                                    preview.filter(|pr| width >= 88.0 && pr.tempo > 1.05),
                                    |d, pr| {
                                        d.child(
                                            div()
                                                .px(px(3.0))
                                                .rounded(px(3.0))
                                                .bg(color_with_alpha(0x000000, 0.35))
                                                .font_family(MONO_FONT_FAMILY)
                                                .text_size(px(9.5))
                                                .child(format!("{:.1}x", pr.tempo)),
                                        )
                                    },
                                ),
                        )
                        // Right trim handle
                        .child(
                            div()
                                .id(SharedString::from(format!("tl-trim-r-{idx}")))
                                .w(px(6.0))
                                .h_full()
                                .flex_shrink_0()
                                .cursor_col_resize()
                                .hover(|s| s.bg(color_with_alpha(0xffffff, 0.25)))
                                .on_mouse_down(
                                    MouseButton::Left,
                                    cx.listener(move |this, ev: &MouseDownEvent, _, cx| {
                                        cx.stop_propagation();
                                        if !this.running {
                                            this.timeline_drag = Some(TimelineDragKind::TrimEnd {
                                                idx,
                                                initial_start: start_s,
                                                initial_end: end_s,
                                                origin_x: f32::from(ev.position.x),
                                                recorded_undo: false,
                                            });
                                        }
                                    }),
                                ),
                        ),
                );
            }
        }

        // Ruler ticks row (viewport-culled)
        let mut ruler = div()
            .relative()
            .w(px(track_width))
            .h(px(22.0))
            .border_b_1()
            .border_color(p.border)
            .bg(p.bg_elevated);
        let first_tick = (((vis_left / px_per_sec).floor() as usize) / tick_step) * tick_step;
        let mut t = first_tick;
        while (t as f64) <= total_dur {
            let x = (t as f32) * px_per_sec;
            if x > vis_right {
                break;
            }
            ruler = ruler.child(
                div()
                    .absolute()
                    .left(px(x + 3.0))
                    .top(px(4.0))
                    .font_family(MONO_FONT_FAMILY)
                    .text_size(px(10.0))
                    .text_color(ruler_text)
                    .child(format_ruler_time(t as f64)),
            );
            t += tick_step;
        }

        // GPU-painted Waveform canvas (viewport-culled)
        let wf_canvas = canvas(
            |_bounds, _window, _cx| {},
            move |bounds, _, window, _cx| {
                let w = f32::from(bounds.size.width).max(1.0);
                let h = f32::from(bounds.size.height).max(1.0);
                // Grid lines (culled to visible horizontal range)
                let mut gt = first_tick;
                while (gt as f64) <= total_dur {
                    let rx = (gt as f32) * px_per_sec;
                    if rx > vis_right {
                        break;
                    }
                    let gx = bounds.origin.x + px(rx);
                    window.paint_quad(fill(
                        Bounds::new(point(gx, bounds.origin.y), size(px(1.0), bounds.size.height)),
                        color_with_alpha(0x71717a, 0.16),
                    ));
                    gt += tick_step;
                }
                if peaks.is_empty() {
                    return;
                }
                let bar_step = 3.0_f32;
                let bar_width = 2.0_f32;
                let bar_count = ((w / bar_step).floor() as usize).max(1);
                let start_i = ((vis_left / bar_step).floor() as usize).min(bar_count);
                let end_i = ((vis_right / bar_step).ceil() as usize).min(bar_count);
                let mid_y = f32::from(bounds.origin.y) + h / 2.0;
                let max_h = (h * 0.84).max(4.0);
                for i in start_i..end_i {
                    let from = (i * peaks.len()) / bar_count;
                    let to = (((i + 1) * peaks.len()) / bar_count).max(from + 1).min(peaks.len());
                    let mut peak = 0.0_f64;
                    for &v in &peaks[from..to] {
                        if v > peak {
                            peak = v;
                        }
                    }
                    let bh = ((peak.clamp(0.0, 1.0) as f32) * max_h).max(2.0);
                    let bx = f32::from(bounds.origin.x) + (i as f32) * bar_step;
                    let by = mid_y - bh / 2.0;
                    window.paint_quad(fill(
                        Bounds::new(point(px(bx), px(by)), size(px(bar_width), px(bh))),
                        wf_color,
                    ));
                }
            },
        )
        .w(px(track_width))
        .h(px(58.0));

        // Main timeline canvas stack (ruler + clips + waveform + cut overlays + playhead)
        let mut track_stack = div()
            .id("timeline-track-canvas")
            .relative()
            .w(px(track_width))
            .min_h(px(144.0))
            .flex()
            .flex_col()
            .cursor_pointer()
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(|this, ev: &MouseDownEvent, _, cx| {
                    let b = this.timeline_bounds;
                    let rel_x = f32::from(ev.position.x - b.origin.x).max(0.0) as f64;
                    let t = (rel_x / this.px_per_sec.max(20.0) as f64)
                        .clamp(0.0, this.total_timeline_duration());
                    this.seek_video((t * 100.0).round() / 100.0, cx);
                    this.timeline_drag = Some(TimelineDragKind::Scrub);
                }),
            )
            .child(ruler)
            .child(clips_lane)
            .child(
                div()
                    .w(px(track_width))
                    .h(px(58.0))
                    .bg(p.bg_panel)
                    .border_b_1()
                    .border_color(grid_color)
                    .child(wf_canvas),
            )
            // Capture bounds for mouse-to-time mapping
            .child(
                canvas(
                    {
                        let entity = cx.entity().downgrade();
                        move |bounds, _window, cx| {
                            if let Some(app) = entity.upgrade() {
                                app.update(cx, |this, _| {
                                    this.timeline_bounds = bounds;
                                });
                            }
                        }
                    },
                    |_, _, _, _| {},
                )
                .absolute()
                .inset_0(),
            );

        // Cut range overlays
        for r in &self.cut_ranges {
            let x = (r.start as f32) * px_per_sec;
            let w = (((r.end - r.start).max(0.05)) as f32) * px_per_sec;
            track_stack = track_stack.child(
                div()
                    .absolute()
                    .left(px(x))
                    .top_0()
                    .bottom_0()
                    .w(px(w))
                    .bg(p.cut_fill)
                    .border_x_1()
                    .border_color(p.cut_border),
            );
        }

        // Pending cut-in marker
        if let Some(in_t) = self.pending_cut_start {
            track_stack = track_stack.child(
                div()
                    .absolute()
                    .left(px((in_t as f32) * px_per_sec))
                    .top_0()
                    .bottom_0()
                    .w(px(2.0))
                    .bg(p.cut_pending),
            );
        }

        // Magnetic snap guide line
        if let Some(snap_t) = self.snap_guide_time {
            track_stack = track_stack.child(
                div()
                    .absolute()
                    .left(px((snap_t as f32) * px_per_sec))
                    .top_0()
                    .bottom_0()
                    .w(px(1.5))
                    .bg(p.cyan),
            );
        }

        // Red Playhead line + cap
        track_stack = track_stack.child(
            div()
                .absolute()
                .left(px(playhead_x))
                .top_0()
                .bottom_0()
                .w(px(2.0))
                .bg(p.playhead)
                .child(
                    div()
                        .absolute()
                        .top_0()
                        .left(px(-4.0))
                        .size(px(10.0))
                        .rounded_b(px(3.0))
                        .bg(p.playhead),
                ),
        );

        div()
            .size_full()
            .bg(p.bg_panel)
            .border_1()
            .border_color(p.border)
            .rounded(px(10.0))
            .overflow_hidden()
            .flex()
            .flex_col()
            // Timeline toolbar
            .child(
                div()
                    .h(px(36.0))
                    .px(px(10.0))
                    .flex_shrink_0()
                    .border_b_1()
                    .border_color(p.border)
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap(px(6.0))
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(3.0))
                            .child(with_tooltip(
                                studio_icon_btn_svg(
                                    "tl-collapse",
                                    IconName::PanelBottomClose,
                                    PillVariant::Subtle,
                                    false,
                                    p,
                                )
                                .h(px(22.0))
                                .min_w(px(22.0))
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.dock_collapsed = true;
                                    cx.notify();
                                })),
                                "Collapse timeline dock",
                            ))
                            .child(
                                div()
                                    .px(px(4.0))
                                    .font_family(MONO_FONT_FAMILY)
                                    .text_size(px(11.0))
                                    .font_weight(FontWeight::MEDIUM)
                                    .text_color(p.text_main)
                                    .child(format_timecode(self.current_time)),
                            )
                            .child(toolbar_sep(p))
                            .child(with_tooltip(
                                studio_icon_btn_svg(
                                    "tl-zoom-out",
                                    IconName::ZoomOut,
                                    PillVariant::Subtle,
                                    false,
                                    p,
                                )
                                .h(px(22.0))
                                .min_w(px(22.0))
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.px_per_sec = (this.px_per_sec * 0.8).clamp(20.0, 160.0);
                                    cx.notify();
                                })),
                                "Zoom out timeline (Ctrl+Scroll)",
                            ))
                            .child(with_tooltip(
                                studio_icon_btn_svg(
                                    "tl-zoom-in",
                                    IconName::ZoomIn,
                                    PillVariant::Subtle,
                                    false,
                                    p,
                                )
                                .h(px(22.0))
                                .min_w(px(22.0))
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.px_per_sec = (this.px_per_sec * 1.25).clamp(20.0, 160.0);
                                    cx.notify();
                                })),
                                "Zoom in timeline (Ctrl+Scroll)",
                            ))
                            .child(with_tooltip(
                                studio_btn_icon(
                                    "tl-zoom-fit",
                                    IconName::Maximize2,
                                    "Fit",
                                    PillVariant::Subtle,
                                    false,
                                    p,
                                )
                                .h(px(22.0))
                                .px(px(7.0))
                                .on_click(cx.listener(|this, _, _, cx| {
                                    let dur = this.total_timeline_duration().max(1.0) as f32;
                                    let avail =
                                        f32::from(this.timeline_viewport_bounds.size.width)
                                            .max(480.0)
                                            - 24.0;
                                    this.px_per_sec = (avail / dur).clamp(20.0, 160.0);
                                    cx.notify();
                                })),
                                "Fit entire timeline duration to viewport",
                            ))
                            .when(self.active_index.is_some(), |d| {
                                d.child(toolbar_sep(p))
                                    .child(with_tooltip(
                                        studio_btn(
                                            "tl-nudge-l",
                                            "-0.1s",
                                            PillVariant::Subtle,
                                            self.running,
                                            p,
                                        )
                                        .font_family(MONO_FONT_FAMILY)
                                        .h(px(22.0))
                                        .px(px(7.0))
                                        .on_click(cx.listener(|this, _, _, cx| {
                                            this.nudge_active_segment(-0.1, cx);
                                        })),
                                        "Nudge active clip earlier by 0.1s",
                                    ))
                                    .child(with_tooltip(
                                        studio_btn(
                                            "tl-nudge-r",
                                            "+0.1s",
                                            PillVariant::Subtle,
                                            self.running,
                                            p,
                                        )
                                        .font_family(MONO_FONT_FAMILY)
                                        .h(px(22.0))
                                        .px(px(7.0))
                                        .on_click(cx.listener(|this, _, _, cx| {
                                            this.nudge_active_segment(0.1, cx);
                                        })),
                                        "Nudge active clip later by 0.1s",
                                    ))
                                    .child(with_tooltip(
                                        studio_btn_icon(
                                            "tl-split",
                                            IconName::Scissors,
                                            "Split",
                                            PillVariant::Subtle,
                                            self.running,
                                            p,
                                        )
                                        .h(px(22.0))
                                        .px(px(7.0))
                                        .on_click(cx.listener(|this, _, window, cx| {
                                            if let Some(idx) = this.active_index {
                                                this.split_segment(idx, window, cx);
                                            }
                                        })),
                                        "Split active clip at playhead or midpoint",
                                    ))
                            }),
                    )
                    .when(has_segments, |d| {
                        let check_label = if self.preview_meta.is_empty() {
                            "Check All".to_string()
                        } else {
                            format!("Check All ({}/{})", self.preview_meta.len(), self.segments.len())
                        };
                        d.child(
                            div()
                                .flex()
                                .items_center()
                                .gap(px(5.0))
                                .child(if self.preview_all_running {
                                    studio_btn_icon(
                                        "tl-stop-prev-all",
                                        IconName::Square,
                                        "Stop Check",
                                        PillVariant::DangerGhost,
                                        false,
                                        p,
                                    )
                                    .h(px(23.0))
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.preview_all_stop.store(true, Ordering::Release);
                                        cx.notify();
                                    }))
                                } else {
                                    studio_btn(
                                        "tl-prev-all",
                                        check_label,
                                        PillVariant::Subtle,
                                        self.running,
                                        p,
                                    )
                                    .h(px(23.0))
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.preview_all_segments(cx);
                                    }))
                                })
                                .child(
                                    studio_btn_icon(
                                        "tl-prev-mix",
                                        if self.mix_preview_loading {
                                            IconName::LoaderCircle
                                        } else if self.mix_preview_playing {
                                            IconName::Square
                                        } else {
                                            IconName::Play
                                        },
                                        if self.mix_preview_loading {
                                            "Mixing…"
                                        } else if self.mix_preview_playing {
                                            "Stop Mix"
                                        } else {
                                            "Mix Preview"
                                        },
                                        if self.mix_preview_playing {
                                            PillVariant::PrimaryGhost
                                        } else {
                                            PillVariant::Default
                                        },
                                        self.running
                                            || !has_video
                                            || self.translated_json_path.is_empty(),
                                        p,
                                    )
                                    .h(px(23.0))
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.preview_dub_mix(cx);
                                    })),
                                )
                                .child(
                                    studio_btn_icon(
                                        "tl-render-dub",
                                        IconName::Download,
                                        "Render Dub",
                                        PillVariant::Primary,
                                        self.running || !has_video,
                                        p,
                                    )
                                    .h(px(23.0))
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.run_pipeline("render", cx);
                                    })),
                                ),
                        )
                    }),
            )
            // Horizontally scrollable track container (viewport measured + Ctrl/Alt+Wheel zoom)
            .child(
                div()
                    .relative()
                    .flex_1()
                    .min_h_0()
                    .w_full()
                    .child(
                        canvas(
                            {
                                let entity = cx.entity().downgrade();
                                move |bounds, _window, cx| {
                                    if let Some(app) = entity.upgrade() {
                                        app.update(cx, |this, _| {
                                            this.timeline_viewport_bounds = bounds;
                                        });
                                    }
                                }
                            },
                            |_, _, _, _| {},
                        )
                        .absolute()
                        .inset_0(),
                    )
                    .child(
                        div()
                            .id("timeline-track-scroller")
                            .size_full()
                            .overflow_x_scroll()
                            .track_scroll(&self.timeline_scroll_handle)
                            .on_scroll(cx.listener(|this, ev: &ScrollEvent, _, cx| {
                                if ev.modifiers.control || ev.modifiers.alt || ev.modifiers.platform {
                                    let dy = match ev.delta {
                                        ScrollDelta::Pixels(pt) => f32::from(pt.y),
                                        ScrollDelta::Lines(pt) => pt.y * 24.0,
                                    };
                                    if dy.abs() > 0.1 {
                                        let factor = if dy > 0.0 { 1.15 } else { 0.87 };
                                        this.px_per_sec =
                                            (this.px_per_sec * factor).clamp(20.0, 160.0);
                                        cx.notify();
                                    }
                                }
                            }))
                            .child(track_stack),
                    ),
            )
    }
}

fn this_bounds_or_zero(b: Bounds<Pixels>) -> Bounds<Pixels> {
    b
}

fn inspector_section_label(title: &'static str, p: &StudioPalette) -> Div {
    div()
        .text_size(px(10.0))
        .font_weight(FontWeight::SEMIBOLD)
        .text_color(p.text_dim)
        .child(title)
}

fn inspector_tab_btn(
    id: impl Into<ElementId>,
    label: &'static str,
    active: bool,
    has_indicator: bool,
    p: &StudioPalette,
) -> Stateful<Div> {
    div()
        .id(id)
        .h(px(23.0))
        .px(px(6.0))
        .rounded(px(5.0))
        .cursor_pointer()
        .bg(if active {
            p.bg_panel
        } else {
            gpui_kit::transparent_black()
        })
        .when(active, |d| d.border_1().border_color(p.border))
        .text_size(px(11.0))
        .font_weight(if active {
            FontWeight::SEMIBOLD
        } else {
            FontWeight::MEDIUM
        })
        .text_color(if active { p.text_main } else { p.text_muted })
        .flex()
        .items_center()
        .justify_center()
        .gap(px(5.0))
        .child(label)
        .when(has_indicator, |d| {
            d.child(div().size(px(5.0)).rounded(px(999.0)).bg(p.primary))
        })
}

fn inspector_toggle_row(
    title: &'static str,
    subtitle: &'static str,
    toggle: Stateful<Div>,
    p: &StudioPalette,
) -> Div {
    div()
        .flex()
        .items_center()
        .justify_between()
        .gap(px(10.0))
        .child(
            div()
                .flex_1()
                .min_w_0()
                .flex()
                .flex_col()
                .child(
                    div()
                        .text_size(px(11.5))
                        .font_weight(FontWeight::MEDIUM)
                        .text_color(p.text_main)
                        .child(title),
                )
                .child(
                    div()
                        .text_size(px(10.0))
                        .text_color(p.text_dim)
                        .overflow_hidden()
                        .text_ellipsis()
                        .whitespace_nowrap()
                        .child(subtitle),
                ),
        )
        .child(toggle)
}
